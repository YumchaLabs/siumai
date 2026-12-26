use std::sync::Arc;

use async_trait::async_trait;
use futures_util::Stream;
use http::header::ACCEPT;
use http::{Method, StatusCode};
use serde::Deserialize;
use siumai_core::stream::established_stream;
use siumai_core::{
    CallOptions, ContentPart, Error, ErrorContext, ErrorKind, LanguageModel, LanguageRequest,
    LanguageResponse, LanguageStream, LanguageStreamDecoder, MessageRole, Model, ModelDescriptor,
    ModelFamily, ModelId, ModelOperation, ProviderOptionError, PublicDiagnosticText,
};
use siumai_protocol_anthropic::messages::{
    MessagesStreamDecoder, decode_response_with_mode,
    encode_request_for_scope_with_resolver_and_rules, resolve_effective_reasoning,
};
use siumai_transport::{
    RequestBody, RequestPlan, TransportLimits, TransportResponse, TransportStreamResponse,
};

use crate::http::{
    CapturedResponse, accept_header, contextualize_terminal_error, model_error_context,
    public_provider_identifier,
};
use crate::sse::SseFrames;

use crate::anthropic_compatible::profile::MessagesRequestRequirements;
use crate::anthropic_compatible::projection::MessagesRequestProjectionContext;
use crate::anthropic_compatible::provider::ProviderRuntime;

/// Lightweight language-model handle sharing one configured provider runtime.
#[derive(Clone)]
pub struct AnthropicCompatibleLanguageModel {
    runtime: Arc<ProviderRuntime>,
    descriptor: ModelDescriptor,
}

impl AnthropicCompatibleLanguageModel {
    pub(crate) fn new(runtime: Arc<ProviderRuntime>, model: ModelId) -> Self {
        let descriptor = ModelDescriptor::from_scope(
            runtime.scope.clone(),
            model,
            ModelFamily::Language,
            runtime.instance_id.clone(),
        );
        Self {
            runtime,
            descriptor,
        }
    }

    fn prepare_plan(
        &self,
        mut request: LanguageRequest,
        options: &CallOptions,
        stream: bool,
    ) -> Result<RequestPlan, Error> {
        let mut call_options = self
            .runtime
            .merge_options_for(self, options)
            .map_err(option_error)?;
        if options.tools_disabled() {
            self.suppress_tools(&mut request)?;
        }
        let (thinking, effort) = resolve_effective_reasoning(
            request.generation.reasoning,
            call_options.thinking(),
            call_options.output_effort(),
        )?;
        call_options.set_reasoning(thinking, effort);
        let requirements = self.runtime.profile.request_policy().prepare(
            self.model_id(),
            &request,
            &mut call_options,
        )?;
        if options.tools_disabled() {
            call_options.suppress_tools();
        }
        let protocol_options = call_options.clone().into_protocol(stream);
        let mut body = encode_request_for_scope_with_resolver_and_rules(
            &self.runtime.scope,
            self.model_id(),
            &request,
            &protocol_options,
            self.runtime.profile.annotation_resolver().as_ref(),
            self.runtime.profile.encoding_rules(),
        )
        .map_err(Error::from)?;
        call_options
            .apply_raw_body_overlay(&mut body)
            .map_err(option_error)?;
        self.request_plan(body, stream, &requirements)
    }

    fn suppress_tools(&self, request: &mut LanguageRequest) -> Result<(), Error> {
        request.tools.clear();
        request.tool_choice = None;

        let resolver = self.runtime.profile.annotation_resolver();
        let mut messages = Vec::with_capacity(request.messages.len());
        for mut message in request.messages.drain(..) {
            if message.role() == MessageRole::System && !message.content().is_empty() {
                let content = message.content_mut();
                for part in std::mem::take(content) {
                    if matches!(part.content(), ContentPart::Text { text } if text.is_empty())
                        && resolver
                            .resolve_content(part.annotations())
                            .map_err(Error::from)?
                            .tool_change()
                            .is_some()
                    {
                        continue;
                    }
                    content.push(part);
                }
                if content.is_empty() {
                    continue;
                }
            }
            messages.push(message);
        }
        request.messages = messages;
        Ok(())
    }

    fn request_plan(
        &self,
        body: serde_json::Value,
        stream: bool,
        requirements: &MessagesRequestRequirements,
    ) -> Result<RequestPlan, Error> {
        let beta_header = self.runtime.profile.beta_header(requirements)?;
        let context = MessagesRequestProjectionContext::new(
            self.model_id(),
            stream,
            self.runtime.profile.api_version(),
            self.runtime.profile.messages_target(),
            beta_header.as_deref(),
        );
        let projected = self
            .runtime
            .profile
            .request_projection()
            .project(&context, body)?;
        let (target, body, headers) = projected.into_parts();

        let headers = headers
            .try_insert(ACCEPT, accept_header(stream))
            .map_err(request_build_error)?;
        RequestPlan::new(Method::POST, target)
            .with_headers(headers)
            .with_body(RequestBody::json(&body).map_err(request_build_error)?)
            .with_replay_safety(self.runtime.replay_safety.clone())
            .map_err(request_build_error)
    }

    fn contextualize(&self, operation: ModelOperation, error: Error) -> Error {
        error.with_context(self.error_context(operation))
    }

    fn error_context(&self, operation: ModelOperation) -> ErrorContext {
        model_error_context(operation, &self.descriptor)
    }
}

impl std::fmt::Debug for AnthropicCompatibleLanguageModel {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("AnthropicCompatibleLanguageModel")
            .field("descriptor", &self.descriptor)
            .field("runtime", &"shared")
            .finish()
    }
}

impl Model for AnthropicCompatibleLanguageModel {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }
}

#[async_trait]
impl LanguageModel for AnthropicCompatibleLanguageModel {
    fn supports_tool_suppression(&self) -> bool {
        true
    }

    fn structured_output_schema_rules(&self) -> siumai_core::StructuredOutputSchemaRules {
        siumai_core::StructuredOutputSchemaRules::closed_object()
    }

    async fn generate(
        &self,
        request: LanguageRequest,
        options: CallOptions,
    ) -> Result<LanguageResponse, Error> {
        let operation = ModelOperation::Generate;
        let options = options
            .resolve_deadline()
            .map_err(Error::from)
            .map_err(|error| self.contextualize(operation, error))?;
        let plan = self
            .prepare_plan(request, &options, false)
            .map_err(|error| self.contextualize(operation, error))?;
        let response = self
            .runtime
            .transport
            .execute(plan, options)
            .await
            .map_err(|error| self.contextualize(operation, error))?;
        if !response.status().is_success() {
            return Err(self.contextualize(operation, response_error(response)));
        }
        let response = decode_response_with_mode(
            response.body(),
            &self.runtime.scope,
            self.model_id(),
            self.runtime.profile.decode_mode(),
        )
        .map_err(Error::from)
        .map_err(|error| self.contextualize(operation, error))?;
        Ok(response)
    }

    async fn stream(
        &self,
        request: LanguageRequest,
        options: CallOptions,
    ) -> Result<LanguageStream, Error> {
        let operation = ModelOperation::Stream;
        let options = options
            .resolve_deadline()
            .map_err(Error::from)
            .map_err(|error| self.contextualize(operation, error))?;
        let plan = self
            .prepare_plan(request, &options, true)
            .map_err(|error| self.contextualize(operation, error))?;
        let cancellation = options.cancellation().clone();
        let response = self
            .runtime
            .transport
            .execute_stream(plan, options)
            .await
            .map_err(|error| self.contextualize(operation, error))?;
        if !response.status().is_success() {
            let error = stream_response_error(response).await;
            return Err(self.contextualize(operation, error));
        }
        let (status, headers, body) = response.into_parts();
        let diagnostics = headers.diagnostics().with_status(status.as_u16());
        let decoder = MessagesStreamDecoder::new(
            self.runtime.scope.as_ref().clone(),
            self.model_id().clone(),
        )
        .with_decode_mode(self.runtime.profile.decode_mode())
        .with_response_diagnostics(diagnostics);
        Ok(decode_sse_stream(
            cancellation,
            body,
            self.runtime.transport.limits().clone(),
            decoder,
            self.error_context(operation),
        ))
    }
}

fn decode_sse_stream<S, B>(
    cancellation: siumai_core::Cancellation,
    body: S,
    limits: TransportLimits,
    mut protocol: MessagesStreamDecoder,
    context: ErrorContext,
) -> LanguageStream
where
    S: Stream<Item = Result<B, Error>> + Send + 'static,
    B: AsRef<[u8]> + Send + 'static,
{
    established_stream(cancellation, move |_| {
        async_stream::try_stream! {
            let mut framing = SseFrames::new(Box::pin(body), &limits, "provider returned an invalid Anthropic Messages SSE stream");
            let with_context = |error: Error| error.with_context(context.clone());
            let mut held_terminal = None;
            let mut done_after_terminal = false;
            while let Some(frames) = framing.next_batch().await.map_err(with_context)? {
                let mut pending_events = Vec::new();
                for frame in frames {
                    if held_terminal.is_some() {
                        let trimmed = frame.data().trim();
                        if trimmed.is_empty() {
                            continue;
                        }
                        if trimmed == "[DONE]" && !done_after_terminal {
                            done_after_terminal = true;
                            continue;
                        }
                        Err(Error::new(
                            ErrorKind::Protocol,
                            "Anthropic Messages stream emitted an SSE frame after terminal settlement",
                        )
                        .with_context(context.clone()))?;
                    }
                    let events = protocol
                        .decode(frame.data())
                        .map_err(|error| error.with_context(context.clone()))?;
                    let terminal_position = events
                        .iter()
                        .position(|event| event.terminal().is_some());
                    if terminal_position.is_some_and(|index| index + 1 != events.len()) {
                        Err(Error::new(
                            ErrorKind::Protocol,
                            "Anthropic Messages stream decoder emitted events after terminal settlement",
                        )
                        .with_context(context.clone()))?;
                    }
                    for mut event in events {
                        contextualize_terminal_error(&mut event, &context);
                        if event.terminal().is_some() {
                            held_terminal = Some(event);
                        } else {
                            pending_events.push(event);
                        }
                    }
                }
                for event in pending_events {
                    yield event;
                }
                if !framing.has_pending_event() && let Some(event) = held_terminal.take() {
                    framing.finish().map_err(with_context)?;
                    yield event;
                    return;
                }
            }
            if let Some(event) = held_terminal.take() {
                yield event;
                return;
            }
            let events = protocol
                .finish()
                .map_err(|error| error.with_context(context.clone()))?;
            for mut event in events {
                contextualize_terminal_error(&mut event, &context);
                let terminal = event.terminal().is_some();
                yield event;
                if terminal {
                    return;
                }
            }
        }
    })
}

#[cfg(test)]
#[tokio::test(start_paused = true)]
async fn terminal_drains_only_the_buffered_sse_tail() {
    use futures_util::{StreamExt, stream};
    use siumai_core::{
        Cancellation, LanguageStreamEvent, ProviderId, ProviderScope, StreamTerminal,
    };

    const MESSAGE: &str = concat!(
        "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_stream\",",
        "\"type\":\"message\",\"role\":\"assistant\",\"model\":\"fixture\",\"usage\":{\"input_tokens\":1}}}\n\n",
        "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":0}}\n\n",
        "data: {\"type\":\"message_stop\"}\n\n",
    );
    for (suffix, continuation, succeeds) in [
        ("", "", true),
        (": keep-", "alive\n\n", true),
        ("data: {\"type\":\"message_", "stop\"}\n\n", false),
    ] {
        let scope = ProviderScope::new(ProviderId::new("test-compatible").unwrap());
        let decoder = MessagesStreamDecoder::new(scope, ModelId::new("fixture").unwrap());
        let body = stream::iter([Ok(format!("{MESSAGE}{suffix}")), Ok(continuation.into())])
            .chain(stream::pending());
        let events = tokio::time::timeout(
            std::time::Duration::from_secs(1),
            decode_sse_stream(
                Cancellation::new(),
                body,
                TransportLimits::default(),
                decoder,
                ErrorContext::default(),
            )
            .collect::<Vec<_>>(),
        )
        .await
        .expect("terminal settlement must not wait for HTTP EOF");
        let terminals = events
            .iter()
            .filter_map(LanguageStreamEvent::terminal)
            .collect::<Vec<_>>();
        match terminals.as_slice() {
            [StreamTerminal::Completed { .. }] if succeeds => {}
            [StreamTerminal::Failed { error, .. }] if !succeeds => {
                assert_eq!(error.kind(), ErrorKind::Protocol);
                assert!(error.to_string().contains("after terminal settlement"));
            }
            other => panic!("unexpected terminals: {other:?}"),
        }
    }
}

#[cfg(test)]
#[tokio::test(start_paused = true)]
async fn terminal_tolerates_single_trailing_done_and_keepalive_across_chunk_boundaries() {
    use futures_util::{StreamExt, stream};
    use siumai_core::{
        Cancellation, LanguageStreamEvent, ProviderId, ProviderScope, StreamTerminal,
    };

    const MESSAGE: &str = concat!(
        "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_stream\",",
        "\"type\":\"message\",\"role\":\"assistant\",\"model\":\"fixture\",\"usage\":{\"input_tokens\":1}}}\n\n",
        "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":0}}\n\n",
        "data: {\"type\":\"message_stop\"}\n\n",
    );

    for (chunks, succeeds) in [
        (vec![format!("{MESSAGE}data: [DONE]\n\n")], true),
        (vec![format!("{MESSAGE}data: \n\n")], true),
        (vec![format!("{MESSAGE}data:   \n\ndata: [DONE]\n\n")], true),
        (
            vec![format!("{MESSAGE}data: [DO"), "NE]\n\n".to_string()],
            true,
        ),
        (
            vec![MESSAGE.to_string(), "data: [DONE]\n\n".to_string()],
            true,
        ),
        (
            vec![format!("{MESSAGE}data: [DONE]\n\ndata: [DONE]\n\n")],
            false,
        ),
        (
            vec![
                format!("{MESSAGE}data: [DONE]\n\ndata: [DO"),
                "NE]\n\n".to_string(),
            ],
            false,
        ),
        (
            vec![format!(
                "{MESSAGE}data: [DONE]\n\ndata: {{\"type\":\"ping\"}}\n\n"
            )],
            false,
        ),
    ] {
        let scope = ProviderScope::new(ProviderId::new("test-compatible").unwrap());
        let decoder = MessagesStreamDecoder::new(scope, ModelId::new("fixture").unwrap());
        let body = stream::iter(chunks.into_iter().map(Ok)).chain(stream::pending());
        let events = tokio::time::timeout(
            std::time::Duration::from_secs(1),
            decode_sse_stream(
                Cancellation::new(),
                body,
                TransportLimits::default(),
                decoder,
                ErrorContext::default(),
            )
            .collect::<Vec<_>>(),
        )
        .await
        .expect("terminal settlement must not wait for HTTP EOF");
        let terminals = events
            .iter()
            .filter_map(LanguageStreamEvent::terminal)
            .collect::<Vec<_>>();
        match terminals.as_slice() {
            [StreamTerminal::Completed { .. }] if succeeds => {}
            [StreamTerminal::Failed { error, .. }] if !succeeds => {
                assert_eq!(error.kind(), ErrorKind::Protocol);
                assert!(error.to_string().contains("after terminal settlement"));
            }
            other => panic!("unexpected terminals for succeeds={succeeds}: {other:?}"),
        }
    }
}

fn option_error(source: ProviderOptionError) -> Error {
    Error::new(
        ErrorKind::InvalidInput,
        "provider options are invalid for Anthropic Messages",
    )
    .with_source(source)
}

fn request_build_error(source: siumai_transport::RequestBuildError) -> Error {
    Error::new(
        ErrorKind::InvalidInput,
        "Anthropic Messages request violates the transport contract",
    )
    .with_source(source)
}

const REJECTED: &str = "provider rejected the Anthropic Messages request";

fn response_error(response: TransportResponse) -> Error {
    provider_status_error(CapturedResponse::from_response(response), REJECTED)
}

async fn stream_response_error(response: TransportStreamResponse) -> Error {
    match CapturedResponse::from_stream(response).await {
        Ok(response) => provider_status_error(response, REJECTED),
        Err(error) => error,
    }
}

#[derive(Deserialize)]
struct ErrorEnvelope {
    #[serde(default)]
    error: Option<ErrorBody>,
    #[serde(default)]
    request_id: Option<String>,
}

#[derive(Deserialize)]
struct ErrorBody {
    #[serde(rename = "type")]
    kind: Option<String>,
}

pub(super) fn provider_status_error(response: CapturedResponse, message: &'static str) -> Error {
    let envelope = serde_json::from_slice::<ErrorEnvelope>(response.body()).ok();
    let provider_type = envelope
        .as_ref()
        .and_then(|envelope| envelope.error.as_ref())
        .and_then(|error| error.kind.as_deref())
        .and_then(public_provider_identifier);
    let kind = classify_http_error(
        response.status(),
        provider_type.as_ref().map(PublicDiagnosticText::as_str),
    );
    let body_request_id = envelope
        .as_ref()
        .and_then(|envelope| envelope.request_id.as_deref())
        .and_then(public_provider_identifier);
    let mut diagnostics = response.diagnostics();
    if let Some(provider_type) = provider_type {
        diagnostics = diagnostics.with_provider_type(provider_type);
    }
    if diagnostics.request_id().is_none()
        && let Some(request_id) = body_request_id
    {
        diagnostics = diagnostics.with_request_id(request_id);
    }
    response.into_error(kind, message, diagnostics)
}

fn classify_http_error(status: StatusCode, provider_type: Option<&str>) -> ErrorKind {
    match provider_type {
        Some("authentication_error") => return ErrorKind::Authentication,
        Some("billing_error") => return ErrorKind::QuotaExceeded,
        Some("permission_error") => return ErrorKind::Authorization,
        Some("rate_limit_error") => return ErrorKind::RateLimited,
        Some("invalid_request_error" | "not_found_error") => return ErrorKind::InvalidInput,
        Some("request_too_large") => return ErrorKind::LimitExceeded,
        Some("timeout_error") => return ErrorKind::Timeout,
        Some("api_error" | "overloaded_error") => return ErrorKind::Unavailable,
        _ => {}
    }
    match status.as_u16() {
        400 | 404 | 405 | 409 | 422 => ErrorKind::InvalidInput,
        401 => ErrorKind::Authentication,
        402 => ErrorKind::QuotaExceeded,
        403 => ErrorKind::Authorization,
        408 | 504 => ErrorKind::Timeout,
        413 => ErrorKind::LimitExceeded,
        429 => ErrorKind::RateLimited,
        500..=599 => ErrorKind::Unavailable,
        _ => ErrorKind::Provider,
    }
}
