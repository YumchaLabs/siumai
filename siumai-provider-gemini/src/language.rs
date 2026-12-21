use std::sync::Arc;

use async_trait::async_trait;
use futures::StreamExt;
use http::Method;
use http::header::{ACCEPT, HeaderName, HeaderValue};
use serde::Deserialize;
use serde_json::Value;
use siumai_core::stream::established_stream;
use siumai_core::{
    CallOptions, Error, ErrorContext, ErrorKind, LanguageModel, LanguageRequest, LanguageResponse,
    LanguageStream, LanguageStreamDecoder, LanguageStreamEvent, Model, ModelDescriptor,
    ModelFamily, ModelId, ModelOperation, PartialLanguageOutput, ProviderOptionError,
    ProviderOptionSelection, ProviderOptions, StreamTerminal,
};
use siumai_protocol_gemini::interactions::{
    DecodedInteraction, InteractionLanguageConfig, InteractionStorage, InteractionThinkingLevel,
    InteractionThinkingSummaries, InteractionsStreamDecoder, STABLE_V1_LANGUAGE_TARGET,
    decode_language_response, encode_language_request_with_tools,
};
use siumai_protocol_gemini::partial_output;
use siumai_transport::framing::SseDecoder;
use siumai_transport::{
    ReplaySafety, RequestBody, RequestHeaders, RequestPlan, RequestTarget, TransportByteStream,
};

use crate::http::{
    response_diagnostics, response_error, response_request_id, sse_error, stream_response_error,
};
use crate::models::{
    GEMINI_3_5_FLASH, GEMINI_3_5_FLASH_LITE, GEMINI_3_6_FLASH, GEMINI_3_7_FLASH, GEMINI_3_8_FLASH,
    GEMINI_4_ARGON, GEMINI_4_CARBON, GEMINI_4_HYDROGEN, GEMINI_4_NEON, GEMINI_HELIUM,
};
use crate::options::{
    GeminiInteractionStorage, GeminiInteractionsHostedTool, GeminiInteractionsOptions,
    GeminiInteractionsServiceTier, GeminiThinkingLevel, GeminiThinkingSummaries,
    validate_interactions_tools,
};
use crate::provider::ProviderRuntime;

/// Lightweight stable-v1 Gemini Interactions language handle.
#[derive(Clone)]
pub struct GeminiLanguageModel {
    runtime: Arc<ProviderRuntime>,
    descriptor: ModelDescriptor,
}

impl GeminiLanguageModel {
    pub(crate) fn new(runtime: Arc<ProviderRuntime>, model: ModelId) -> Self {
        let descriptor = ModelDescriptor::from_scope(
            runtime.interactions_scope.clone(),
            model,
            ModelFamily::Language,
            runtime.instance_id.clone(),
        );
        Self {
            runtime,
            descriptor,
        }
    }

    fn options(&self, call: &CallOptions) -> Result<InteractionCallOptions, Error> {
        let selection = call.provider_options_for(self).map_err(option_error)?;
        merge_options(
            &self.runtime.interactions_defaults,
            &selection,
            call.tools_disabled(),
        )
        .map_err(option_error)
    }

    fn plan(
        &self,
        mut request: LanguageRequest,
        options: &InteractionCallOptions,
        stream: bool,
        tools_disabled: bool,
    ) -> Result<RequestPlan, Error> {
        if tools_disabled {
            request.tools.clear();
            request.tool_choice = None;
        }
        let config = protocol_config(options)?;
        if self
            .descriptor
            .scope()
            .replay_domain()
            .is_some_and(|domain| domain.audience().is_official())
        {
            let level = options
                .thinking_level
                .map(GeminiThinkingLevel::as_str)
                .or(request.generation.reasoning.map(|level| level.as_str()));
            let supported = match self.model_id().as_str() {
                GEMINI_4_ARGON | GEMINI_4_CARBON | GEMINI_3_8_FLASH | GEMINI_3_7_FLASH => {
                    !matches!(level, Some("minimal" | "xhigh"))
                }
                GEMINI_4_HYDROGEN | GEMINI_4_NEON => level != Some("minimal"),
                GEMINI_3_6_FLASH | GEMINI_3_5_FLASH | GEMINI_3_5_FLASH_LITE => {
                    level != Some("xhigh")
                }
                GEMINI_HELIUM => true,
                _ => true,
            };
            if !supported {
                return Err(Error::unsupported(
                    "the selected Gemini Interactions model does not support this thinking level",
                ));
            }
        }
        let hosted_tools = if tools_disabled {
            &[]
        } else {
            options.hosted_tools.as_deref().unwrap_or_default()
        };
        let body = encode_language_request_with_tools(
            &request,
            self.model_id(),
            self.descriptor.scope(),
            &config,
            hosted_tools,
            stream,
        )?;
        let accept = if stream {
            HeaderValue::from_static("text/event-stream")
        } else {
            HeaderValue::from_static("application/json")
        };
        let headers = RequestHeaders::new()
            .try_insert(ACCEPT, accept)
            .map_err(request_build_error)?;
        RequestPlan::new(
            Method::POST,
            RequestTarget::new(STABLE_V1_LANGUAGE_TARGET).map_err(request_build_error)?,
        )
        .with_headers(headers)
        .with_body(RequestBody::json(&body).map_err(request_build_error)?)
        .with_replay_safety(ReplaySafety::Never)
        .map_err(request_build_error)
    }

    fn contextualize(&self, operation: ModelOperation, error: Error) -> Error {
        error.with_context(ErrorContext {
            operation: Some(operation),
            provider: Some(self.provider_id().clone()),
            route: None,
            model: Some(self.model_id().clone()),
        })
    }

    /// Execute one direct Interactions call while retaining the complete native resource.
    /// Use this method to start background work and obtain the ID for [`Self::get_interaction`].
    pub async fn generate_native(
        &self,
        request: LanguageRequest,
        options: CallOptions,
    ) -> Result<DecodedInteraction, Error> {
        self.create_interaction(request, options, true).await
    }

    async fn create_interaction(
        &self,
        request: LanguageRequest,
        options: CallOptions,
        allow_background: bool,
    ) -> Result<DecodedInteraction, Error> {
        let operation = ModelOperation::Generate;
        let options = options
            .resolve_deadline()
            .map_err(Error::from)
            .map_err(|error| self.contextualize(operation, error))?;
        let provider_options = self
            .options(&options)
            .map_err(|error| self.contextualize(operation, error))?;
        let background = provider_options.background == Some(true);
        if background && !allow_background {
            return Err(self.contextualize(
                operation,
                Error::unsupported(
                    "Gemini background submission requires generate_native or streaming",
                ),
            ));
        }
        let plan = self
            .plan(request, &provider_options, false, options.tools_disabled())
            .map_err(|error| self.contextualize(operation, error))?;
        let response = self
            .runtime
            .transport
            .execute(plan, options)
            .await
            .map_err(|error| self.contextualize(operation, error))?;
        if !response.status().is_success() {
            return Err(self.contextualize(
                operation,
                response_error(
                    response,
                    "Gemini rejected the Interactions language request",
                ),
            ));
        }
        let (_, headers, body) = response.into_parts();
        let decoded = decode_language_response(&body, self.descriptor.scope(), self.model_id())
            .map_err(|error| self.contextualize(operation, error))?;
        if background && decoded.id().is_none() {
            return Err(self.contextualize(
                operation,
                Error::protocol_violation("Gemini background interaction omitted its ID"),
            ));
        }
        Ok(decoded.map_canonical(|canonical| with_response_context(canonical, &headers)))
    }

    /// Retrieve a stored or background interaction by its provider-assigned ID.
    pub async fn get_interaction(
        &self,
        interaction_id: impl AsRef<str>,
        options: CallOptions,
    ) -> Result<DecodedInteraction, Error> {
        self.resource_interaction(interaction_id.as_ref(), Method::GET, options)
            .await
    }

    /// Cancel a running stored or background interaction.
    pub async fn cancel_interaction(
        &self,
        interaction_id: impl AsRef<str>,
        options: CallOptions,
    ) -> Result<DecodedInteraction, Error> {
        self.resource_interaction(interaction_id.as_ref(), Method::POST, options)
            .await
    }

    async fn resource_interaction(
        &self,
        interaction_id: &str,
        method: Method,
        options: CallOptions,
    ) -> Result<DecodedInteraction, Error> {
        if !siumai_protocol_gemini::interactions::valid_interaction_id(interaction_id) {
            return Err(self.contextualize(
                ModelOperation::Generate,
                Error::invalid_input("Gemini interaction ID must be non-empty and bounded"),
            ));
        }
        let operation = ModelOperation::Generate;
        let options = options
            .resolve_deadline()
            .map_err(Error::from)
            .map_err(|error| self.contextualize(operation, error))?;
        let target = RequestTarget::new(STABLE_V1_LANGUAGE_TARGET)
            .and_then(|target| target.with_opaque_path_segment(interaction_id))
            .and_then(|target| {
                if method == Method::POST {
                    target.with_opaque_path_segment("cancel")
                } else {
                    Ok(target)
                }
            })
            .map_err(request_build_error)
            .map_err(|error| self.contextualize(operation, error))?;
        let headers = RequestHeaders::new()
            .try_insert(ACCEPT, HeaderValue::from_static("application/json"))
            .map_err(request_build_error)
            .map_err(|error| self.contextualize(operation, error))?;
        let replay_safety = if method == Method::GET {
            ReplaySafety::SemanticallyIdempotent
        } else {
            ReplaySafety::Never
        };
        let plan = RequestPlan::new(method, target)
            .with_headers(headers)
            .with_replay_safety(replay_safety)
            .map_err(request_build_error)
            .map_err(|error| self.contextualize(operation, error))?;
        let response = self
            .runtime
            .transport
            .execute(plan, options)
            .await
            .map_err(|error| self.contextualize(operation, error))?;
        if !response.status().is_success() {
            return Err(self.contextualize(
                operation,
                response_error(response, "Gemini rejected the interaction resource request"),
            ));
        }
        let (_, headers, body) = response.into_parts();
        let decoded = decode_language_response(&body, self.descriptor.scope(), self.model_id())
            .map_err(|error| self.contextualize(operation, error))?;
        if decoded.id() != Some(interaction_id) {
            return Err(self.contextualize(
                operation,
                Error::protocol_violation("Gemini returned a different interaction ID"),
            ));
        }
        Ok(decoded.map_canonical(|canonical| with_response_context(canonical, &headers)))
    }
}

impl std::fmt::Debug for GeminiLanguageModel {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("GeminiLanguageModel")
            .field("descriptor", &self.descriptor)
            .finish()
    }
}

impl Model for GeminiLanguageModel {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }
}

#[async_trait]
impl LanguageModel for GeminiLanguageModel {
    fn supports_tool_suppression(&self) -> bool {
        true
    }

    fn structured_output_schema_rules(&self) -> siumai_core::StructuredOutputSchemaRules {
        siumai_core::StructuredOutputSchemaRules::const_as_enum()
    }

    async fn generate(
        &self,
        request: LanguageRequest,
        options: CallOptions,
    ) -> Result<LanguageResponse, Error> {
        let operation = ModelOperation::Generate;
        self.create_interaction(request, options, false)
            .await?
            .into_result()
            .map_err(|error| self.contextualize_call_error(operation, error))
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
        let provider_options = self
            .options(&options)
            .map_err(|error| self.contextualize(operation, error))?;
        let plan = self
            .plan(request, &provider_options, true, options.tools_disabled())
            .map_err(|error| self.contextualize(operation, error))?;
        let cancellation = options.cancellation().clone();
        let response = self
            .runtime
            .transport
            .execute_stream(plan, options)
            .await
            .map_err(|error| self.contextualize(operation, error))?;
        if !response.status().is_success() {
            return Err(self.contextualize(
                operation,
                stream_response_error(response, "Gemini rejected the Interactions language stream")
                    .await,
            ));
        }
        let status = response.status();
        let headers = response.headers().clone();
        let diagnostics = response_diagnostics(status, &headers);
        let body = response.into_body();
        let mut decoder = InteractionsStreamDecoder::new(
            self.descriptor.scope().clone(),
            self.model_id().clone(),
        );
        decoder.set_response_diagnostics(diagnostics);
        let context = ErrorContext {
            operation: Some(operation),
            provider: Some(self.provider_id().clone()),
            route: None,
            model: Some(self.model_id().clone()),
        };
        Ok(decode_sse_stream(
            cancellation,
            body,
            self.runtime.transport.limits().clone(),
            decoder,
            headers,
            context,
        ))
    }
}

impl GeminiLanguageModel {
    fn contextualize_call_error(&self, operation: ModelOperation, error: Error) -> Error {
        self.contextualize(operation, error)
    }
}

pub(crate) fn decode_sse_stream<D>(
    cancellation: siumai_core::Cancellation,
    body: TransportByteStream,
    limits: siumai_transport::TransportLimits,
    protocol: D,
    headers: siumai_transport::ResponseHeaders,
    context: ErrorContext,
) -> LanguageStream
where
    D: LanguageStreamDecoder<ProtocolFrame = str> + Send + 'static,
{
    decode_sse_events(
        cancellation,
        body,
        limits,
        protocol,
        context,
        move |event| {
            attach_response_context(event, &headers);
        },
    )
}

fn decode_sse_events<D>(
    cancellation: siumai_core::Cancellation,
    body: impl futures::Stream<Item = Result<bytes::Bytes, Error>> + Send + Unpin + 'static,
    limits: siumai_transport::TransportLimits,
    protocol: D,
    context: ErrorContext,
    attach_headers: impl FnOnce(&mut LanguageStreamEvent) + Send + 'static,
) -> LanguageStream
where
    D: LanguageStreamDecoder<ProtocolFrame = str> + Send + 'static,
{
    established_stream(cancellation, move |_| {
        async_stream::stream! {
            let mut terminal = None;
            let read_error = {
                let events = read_sse_events(body, limits, protocol, &mut terminal);
                futures::pin_mut!(events);
                loop {
                    match events.next().await {
                        Some(Ok(event)) => yield Ok(event),
                        Some(Err(error)) => break Some(error),
                        None => break None,
                    }
                }
            };
            let terminal = match (terminal, read_error) {
                (Some(terminal @ StreamTerminal::Cancelled { .. }), _) | (Some(terminal), None) => {
                    terminal
                }
                (terminal, Some(error)) => {
                    yield Err(error
                        .with_context(context)
                        .with_optional_partial(terminal.and_then(settled_partial)));
                    return;
                }
                (None, None) => return,
            };
            let terminal = match terminal {
                StreamTerminal::Failed { error, partial } => StreamTerminal::Failed {
                    error: error.with_context(context),
                    partial,
                },
                other => other,
            };
            let mut event = LanguageStreamEvent::Terminal(terminal);
            attach_headers(&mut event);
            yield Ok(event);
        }
    })
}

fn read_sse_events<D>(
    mut body: impl futures::Stream<Item = Result<bytes::Bytes, Error>> + Send + Unpin,
    limits: siumai_transport::TransportLimits,
    mut protocol: D,
    terminal: &mut Option<StreamTerminal>,
) -> impl futures::Stream<Item = Result<LanguageStreamEvent, Error>>
where
    D: LanguageStreamDecoder<ProtocolFrame = str> + Send,
{
    async_stream::try_stream! {
        const POST_DONE_TAIL_TIMEOUT: std::time::Duration = std::time::Duration::from_millis(50);

        let mut framing = SseDecoder::new(&limits);
        let mut settled_with_done = false;
        loop {
            let next_chunk = if settled_with_done && !framing.has_pending_event() {
                match tokio::time::timeout(POST_DONE_TAIL_TIMEOUT, body.next()).await {
                    Ok(chunk) => chunk,
                    Err(_) => break,
                }
            } else {
                body.next().await
            };
            let Some(chunk) = next_chunk else { break };
            let chunk = chunk?;
            // A framing failure on a later line must preserve earlier frames in this chunk.
            for line in chunk.split_inclusive(|byte| matches!(byte, b'\r' | b'\n')) {
                for frame in framing.push(line).map_err(sse_error)? {
                    for event in protocol.decode(frame.data())? {
                        if let Some(event) = buffer_terminal(terminal, event)? {
                            yield event;
                        }
                    }
                    if terminal.is_some() && frame.data().trim() == "[DONE]" {
                        settled_with_done = true;
                    }
                }
            }
        }
        framing.finish().map_err(sse_error)?;
        for event in protocol.finish()? {
            if let Some(event) = buffer_terminal(terminal, event)? {
                yield event;
            }
        }
    }
}

fn buffer_terminal(
    terminal: &mut Option<StreamTerminal>,
    event: LanguageStreamEvent,
) -> Result<Option<LanguageStreamEvent>, Error> {
    if terminal.is_some() {
        return Err(Error::new(
            ErrorKind::Protocol,
            "Gemini stream decoder emitted events after terminal settlement",
        ));
    }
    match event {
        LanguageStreamEvent::Terminal(event) => {
            *terminal = Some(event);
            Ok(None)
        }
        event => Ok(Some(event)),
    }
}

fn settled_partial(terminal: StreamTerminal) -> Option<PartialLanguageOutput> {
    match terminal {
        StreamTerminal::Completed { response } => {
            partial_output(response.content(), response.usage())
                .or_else(|| PartialLanguageOutput::new(Vec::new(), response.usage().clone()).ok())
        }
        StreamTerminal::Failed { mut error, partial } => partial.or_else(|| error.take_partial()),
        _ => None,
    }
}

pub(crate) fn with_response_context(
    response: LanguageResponse,
    headers: &siumai_transport::ResponseHeaders,
) -> LanguageResponse {
    let mut provider = response.provider_metadata().clone();
    if let Some(request_id) = response_request_id(headers) {
        provider.insert("google.request_id".to_string(), Value::String(request_id));
    }
    if let Some(service_tier) = response_header(headers, "x-gemini-service-tier") {
        provider.insert(
            "google.service_tier".to_string(),
            Value::String(service_tier),
        );
    }
    response.with_provider_metadata(provider)
}

fn attach_response_context(
    event: &mut LanguageStreamEvent,
    headers: &siumai_transport::ResponseHeaders,
) {
    let response = match event {
        LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }) => response,
        _ => return,
    };
    **response = with_response_context(response.as_ref().clone(), headers);
}

fn response_header(
    headers: &siumai_transport::ResponseHeaders,
    name: &'static str,
) -> Option<String> {
    headers
        .get(&HeaderName::from_static(name))
        .and_then(|value| value.to_str().ok())
        .filter(|value| !value.is_empty() && value.len() <= 4 * 1024)
        .map(ToOwned::to_owned)
}

fn protocol_config(options: &InteractionCallOptions) -> Result<InteractionLanguageConfig, Error> {
    let storage = match options.storage {
        Some(GeminiInteractionStorage::Enabled) => InteractionStorage::Enabled,
        None if options.background == Some(true) => InteractionStorage::Enabled,
        _ => InteractionStorage::Disabled,
    };
    let mut config = InteractionLanguageConfig::new().with_storage(storage);
    if let Some(previous_interaction_id) = options.previous_interaction_id.as_deref() {
        config = config.with_previous_interaction_id(previous_interaction_id)?;
    }
    if let Some(background) = options.background {
        config = config.with_background(background);
    }
    if let Some(level) = options.thinking_level {
        config = config.with_thinking_level(match level {
            GeminiThinkingLevel::Minimal => InteractionThinkingLevel::Minimal,
            GeminiThinkingLevel::Low => InteractionThinkingLevel::Low,
            GeminiThinkingLevel::Medium => InteractionThinkingLevel::Medium,
            GeminiThinkingLevel::High => InteractionThinkingLevel::High,
            GeminiThinkingLevel::XHigh => InteractionThinkingLevel::XHigh,
        });
    }
    if let Some(summaries) = options.thinking_summaries {
        config = config.with_thinking_summaries(match summaries {
            GeminiThinkingSummaries::Auto => InteractionThinkingSummaries::Auto,
            GeminiThinkingSummaries::None => InteractionThinkingSummaries::None,
        });
    }
    if let Some(tier) = options.service_tier {
        config = config.with_service_tier(tier);
    }
    Ok(config)
}

#[derive(Default, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct InteractionCallOptions {
    storage: Option<GeminiInteractionStorage>,
    previous_interaction_id: Option<String>,
    background: Option<bool>,
    thinking_level: Option<GeminiThinkingLevel>,
    thinking_summaries: Option<GeminiThinkingSummaries>,
    service_tier: Option<GeminiInteractionsServiceTier>,
    hosted_tools: Option<Vec<GeminiInteractionsHostedTool>>,
}

fn merge_options(
    defaults: &GeminiInteractionsOptions,
    selection: &ProviderOptionSelection<'_>,
    tools_disabled: bool,
) -> Result<InteractionCallOptions, ProviderOptionError> {
    let mut merged = InteractionCallOptions {
        storage: defaults.storage,
        previous_interaction_id: defaults.previous_interaction_id.clone(),
        background: defaults.background,
        thinking_level: defaults.thinking_level,
        thinking_summaries: defaults.thinking_summaries,
        ..Default::default()
    };
    for options in selection.typed() {
        let value = decode_options(options)?;
        validate_interactions_tools(value.hosted_tools.as_deref().unwrap_or_default())?;
        merged.storage = value.storage.or(merged.storage);
        merged.previous_interaction_id = value
            .previous_interaction_id
            .or(merged.previous_interaction_id);
        merged.background = value.background.or(merged.background);
        merged.thinking_level = value.thinking_level.or(merged.thinking_level);
        merged.thinking_summaries = value.thinking_summaries.or(merged.thinking_summaries);
        merged.service_tier = value.service_tier.or(merged.service_tier);
        merged.hosted_tools = value.hosted_tools.or(merged.hosted_tools);
    }
    if crate::options::has_raw_language_options(selection, tools_disabled) {
        return Err(ProviderOptionError::Rejected {
            path: "$".to_string(),
            reason: "Gemini Interactions language generation only accepts typed provider options"
                .to_string(),
        });
    }
    Ok(merged)
}

fn decode_options(
    options: &ProviderOptions,
) -> Result<InteractionCallOptions, ProviderOptionError> {
    serde_json::from_value(Value::Object(options.value().clone())).map_err(|_| {
        ProviderOptionError::Rejected {
            path: "google".to_string(),
            reason: "options do not match the Gemini Interactions language schema".to_string(),
        }
    })
}

fn option_error(source: ProviderOptionError) -> Error {
    Error::new(
        ErrorKind::InvalidInput,
        "provider options are invalid for Gemini Interactions language generation",
    )
    .with_source(source)
}

fn request_build_error(source: siumai_transport::RequestBuildError) -> Error {
    Error::new(
        ErrorKind::InvalidInput,
        "Gemini Interactions language request violates the transport contract",
    )
    .with_source(source)
}

#[cfg(test)]
mod tests {
    use crate::request_target;
    use futures::StreamExt;
    use siumai_core::{
        CallOptions, ContentPart, LanguageModel, Message, ProviderOptions, ReplayDomain,
        ReplayDomainId, ToolSpec,
    };
    use siumai_transport::EndpointConfig;
    use wiremock::matchers::{body_json, body_partial_json, body_string_contains, header, method};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use super::*;
    use crate::{GeminiCredential, GeminiProvider};

    fn provider(base_url: String) -> GeminiProvider {
        GeminiProvider::builder(GeminiCredential::api_key("test-key"))
            .with_endpoint(EndpointConfig::local_explicit(base_url).unwrap())
            .with_replay_domain(ReplayDomain::custom(
                ReplayDomainId::new("gemini-language-test").unwrap(),
            ))
            .build()
            .unwrap()
    }

    #[tokio::test]
    async fn stored_interaction_can_continue_in_background_and_be_polled_or_cancelled() {
        use crate::GeminiInteractionStatus;
        use serde_json::json;

        let server = MockServer::start().await;
        let id = "interaction/next";
        Mock::given(method("POST"))
            .and(request_target("/v1/interactions"))
            .and(body_partial_json(json!({
                "previous_interaction_id": "interaction-first", "background": true, "store": true,
            })))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_bytes(json!({"id": id, "status": "in_progress"}).to_string()),
            )
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("GET"))
            .and(request_target("/v1/interactions/interaction%2Fnext"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_bytes(json!({
                "id": id, "status": "completed",
                "steps": [{"type": "model_output", "content": [{"type": "text", "text": "done"}]}],
            }).to_string()),
            )
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(request_target("/v1/interactions/interaction%2Fnext/cancel"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_bytes(json!({"id": id, "status": "cancelled"}).to_string()),
            )
            .expect(1)
            .mount(&server)
            .await;
        let model = provider(server.uri()).language(GEMINI_4_NEON).unwrap();
        let typed = GeminiInteractionsOptions::new()
            .with_previous_interaction_id("interaction-first")
            .with_background(true);
        let call = CallOptions::default()
            .with_provider_options_for(&model, &typed)
            .unwrap();
        let request = LanguageRequest::new(vec![Message::user("And what happens next?")]);
        assert_eq!(
            model
                .generate(request.clone(), call.clone())
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::Unsupported
        );
        let started = model.generate_native(request, call).await.unwrap();
        assert_eq!(started.id(), Some(id));
        assert_eq!(started.status(), GeminiInteractionStatus::InProgress);
        assert!(!started.is_terminal());
        let completed = model
            .get_interaction(started.id().unwrap(), CallOptions::default())
            .await
            .unwrap();
        assert_eq!(completed.status(), GeminiInteractionStatus::Completed);
        let response = completed.into_result().unwrap();
        assert_eq!(response.id(), Some(id));
        assert_eq!(response.provider_metadata()["google.interaction_id"], id);
        assert_eq!(
            response.provider_metadata()["google.interaction_status"],
            "completed"
        );
        let cancelled = model
            .cancel_interaction(id, CallOptions::default())
            .await
            .unwrap();
        assert_eq!(cancelled.status(), GeminiInteractionStatus::Cancelled);
        assert!(cancelled.is_terminal());
        assert_eq!(
            cancelled.into_result().unwrap_err().kind(),
            ErrorKind::Cancelled
        );
        server.verify().await;
    }

    #[tokio::test]
    async fn interaction_options_reject_blank_ids_and_background_without_storage() {
        let model = provider("http://127.0.0.1:9".to_string())
            .language(GEMINI_4_NEON)
            .unwrap();
        for id in ["", "  ", "\t", ".."] {
            let options = GeminiInteractionsOptions::new().with_previous_interaction_id(id);
            assert!(
                CallOptions::default()
                    .with_provider_options_for(&model, &options)
                    .is_err()
            );
        }
        assert_eq!(
            model
                .get_interaction("  ", CallOptions::default())
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
        let call = CallOptions::default()
            .with_provider_options_for(
                &model,
                &GeminiInteractionsOptions::new().with_background(true),
            )
            .unwrap()
            .with_provider_options_for(
                &model,
                &GeminiInteractionsOptions::new().with_storage(GeminiInteractionStorage::Disabled),
            )
            .unwrap();
        let result = model
            .generate_native(LanguageRequest::new(vec![Message::user("hello")]), call)
            .await;
        assert_eq!(result.unwrap_err().kind(), ErrorKind::InvalidInput);
    }

    #[tokio::test]
    async fn typed_service_tier_thinking_and_hosted_tools_share_one_interaction() {
        use crate::{
            GeminiInteractionsControls, GeminiInteractionsHostedTool, GeminiInteractionsSearchType,
        };
        use serde_json::json;

        let server = MockServer::start().await;
        let provider = provider(server.uri());
        let model = provider.language(GEMINI_4_HYDROGEN).unwrap();
        let tools = vec![
            GeminiInteractionsHostedTool::GoogleSearch {
                search_types: vec![GeminiInteractionsSearchType::WebSearch],
            },
            GeminiInteractionsHostedTool::GoogleMaps {
                latitude: Some(37.5),
                longitude: Some(-122.5),
                enable_widget: Some(true),
            },
            GeminiInteractionsHostedTool::CodeExecution {},
            GeminiInteractionsHostedTool::UrlContext {},
        ];
        let controls = GeminiInteractionsControls::new()
            .with_service_tier(GeminiInteractionsServiceTier::Priority)
            .with_hosted_tools(tools);
        let thinking = GeminiInteractionsOptions::new()
            .with_thinking_level(GeminiThinkingLevel::XHigh)
            .with_thinking_summaries(GeminiThinkingSummaries::None);
        let call = CallOptions::default()
            .with_provider_options_for(&model, &thinking)
            .unwrap()
            .with_provider_options_for(&model, &controls)
            .unwrap();
        let body = json!({
            "model": GEMINI_4_HYDROGEN,
            "input": [{"type":"user_input", "content":[{"type":"text", "text":"hello"}]}],
            "store": false,
            "service_tier": "priority",
            "generation_config": {"thinking_level":"xhigh", "thinking_summaries":"none"},
        });
        let mut enabled = body.clone();
        enabled["tools"] = json!([
            {"type":"google_search", "search_types":["web_search"]},
            {"type":"google_maps", "latitude":37.5, "longitude":-122.5, "enable_widget":true},
            {"type":"code_execution"},
            {"type":"url_context"},
        ]);
        let request = LanguageRequest::new(vec![Message::user("hello")]);
        for (options, expected) in [
            (call.clone(), enabled),
            (call.with_tools_disabled(true), body),
        ] {
            let mock = Mock::given(method("POST"))
                .and(request_target("/v1/interactions"))
                .and(body_json(expected))
                .respond_with(
                    ResponseTemplate::new(200).set_body_bytes(
                        json!({"id":"fixture", "status":"completed", "steps":[
                            {"type":"model_output", "content":[{"type":"text", "text":"hello"}]}
                        ]})
                        .to_string(),
                    ),
                )
                .expect(1)
                .mount_as_scoped(&server)
                .await;
            model.generate(request.clone(), options).await.unwrap();
            drop(mock);
        }
        for tools in [
            vec![GeminiInteractionsHostedTool::GoogleMaps {
                latitude: Some(f64::NAN),
                longitude: None,
                enable_widget: None,
            }],
            vec![
                GeminiInteractionsHostedTool::UrlContext {},
                GeminiInteractionsHostedTool::UrlContext {},
            ],
        ] {
            let controls = GeminiInteractionsControls::new().with_hosted_tools(tools);
            assert!(
                CallOptions::default()
                    .with_provider_options_for(&model, &controls)
                    .is_err()
            );
        }
    }

    #[tokio::test]
    async fn file_search_runs_alone_or_with_functions_and_rejects_web_tools() {
        use crate::GeminiInteractionsControls;
        use serde_json::json;

        let server = MockServer::start().await;
        let model = provider(server.uri()).language(GEMINI_4_HYDROGEN).unwrap();
        let file_search = GeminiInteractionsHostedTool::FileSearch {
            file_search_store_names: vec!["fileSearchStores/fixture-store".into()],
            top_k: Some(3),
            metadata_filter: None,
        };
        let request = LanguageRequest::new(vec![Message::user("hello")]);
        let function = ToolSpec::new("lookup", None, json!({"type":"object"})).unwrap();
        let controls =
            GeminiInteractionsControls::new().with_hosted_tools(vec![file_search.clone()]);
        let options = CallOptions::default()
            .with_provider_options_for(&model, &controls)
            .unwrap();
        for (request, count) in [(request.clone(), 1), (request.with_tools([function]), 2)] {
            let response = Mock::given(method("POST"))
                .and(request_target("/v1/interactions"))
                .and(body_string_contains(r#""type":"file_search""#))
                .respond_with(
                    ResponseTemplate::new(200)
                        .set_body_bytes(json!({"status":"completed", "steps":[{"type":"model_output", "content":[{"type":"text","text":"hello"}]}]}).to_string()),
                )
                .expect(1)
                .mount_as_scoped(&server)
                .await;
            let provider_options = model.options(&options).unwrap();
            let plan = model
                .plan(request.clone(), &provider_options, false, false)
                .unwrap();
            let RequestBody::Bytes { data, .. } = plan.body() else {
                panic!("expected JSON body")
            };
            let wire: Value = serde_json::from_slice(data).unwrap();
            let tools = wire["tools"].as_array().unwrap();
            assert_eq!(tools.len(), count);
            assert!(tools.iter().any(|tool| tool["type"] == "file_search"));
            assert_eq!(
                tools.iter().any(|tool| tool["type"] == "function"),
                count == 2
            );
            model.generate(request, options.clone()).await.unwrap();
            drop(response);
        }
        for conflicting in [
            GeminiInteractionsHostedTool::GoogleSearch {
                search_types: Vec::new(),
            },
            GeminiInteractionsHostedTool::UrlContext {},
        ] {
            let tools = vec![file_search.clone(), conflicting];
            let controls = GeminiInteractionsControls::new().with_hosted_tools(tools.clone());
            assert!(
                CallOptions::default()
                    .with_provider_options_for(&model, &controls)
                    .is_err()
            );
            let options = InteractionCallOptions {
                hosted_tools: Some(tools),
                ..Default::default()
            };
            let error = model
                .plan(
                    LanguageRequest::new(vec![Message::user("hello")]),
                    &options,
                    false,
                    false,
                )
                .unwrap_err();
            assert_eq!(error.kind(), ErrorKind::InvalidInput);
            assert!(error.message().contains("File Search"));
        }
    }

    #[test]
    fn official_forwarding_aliases_use_target_thinking_levels_and_preserve_wire_ids() {
        let official = GeminiProvider::builder(GeminiCredential::api_key("fixture"))
            .build()
            .unwrap();
        let custom = provider("http://127.0.0.1:9".into());
        let request = LanguageRequest::new(vec![Message::user("fixture")]);
        for (id, rejected) in [
            (GEMINI_3_7_FLASH, GeminiThinkingLevel::Minimal),
            (GEMINI_3_5_FLASH, GeminiThinkingLevel::XHigh),
        ] {
            let options = InteractionCallOptions {
                thinking_level: Some(rejected),
                ..Default::default()
            };
            let model = official.language(id).unwrap();
            assert_eq!(
                model
                    .plan(request.clone(), &options, false, false)
                    .unwrap_err()
                    .kind(),
                ErrorKind::Unsupported
            );
            assert!(
                custom
                    .language(id)
                    .unwrap()
                    .plan(request.clone(), &options, false, false)
                    .is_ok()
            );
            let options = InteractionCallOptions {
                thinking_level: Some(GeminiThinkingLevel::Low),
                ..Default::default()
            };
            let plan = model.plan(request.clone(), &options, false, false).unwrap();
            let RequestBody::Bytes { data, .. } = plan.body() else {
                panic!("expected JSON body")
            };
            let wire: Value = serde_json::from_slice(data).unwrap();
            assert_eq!(wire["model"], id);
            assert_eq!(wire["generation_config"]["thinking_level"], "low");
        }
    }

    #[test]
    fn official_thinking_levels_are_checked_for_exact_model_ids() {
        let provider = GeminiProvider::builder(GeminiCredential::api_key("fixture"))
            .build()
            .unwrap();
        let request = LanguageRequest::new(vec![Message::user("fixture")]);
        let options = InteractionCallOptions {
            thinking_level: Some(GeminiThinkingLevel::XHigh),
            ..Default::default()
        };
        for (model, valid) in [
            (GEMINI_4_CARBON, false),
            (GEMINI_4_NEON, true),
            ("gemini-future-next", true),
        ] {
            assert_eq!(
                provider
                    .language(model)
                    .unwrap()
                    .plan(request.clone(), &options, false, false)
                    .is_ok(),
                valid
            );
        }
    }

    #[tokio::test]
    async fn direct_and_stream_paths_share_the_interactions_contract() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(request_target("/v1/interactions"))
            .and(header("x-goog-api-key", "test-key"))
            .and(header("accept", "application/json"))
            .and(body_string_contains(r#""store":false"#))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "application/json")
                    .set_body_bytes(
                        serde_json::json!({
                            "id": "interaction-direct",
                            "status": "completed",
                            "model": "gemini-3.6-flash",
                            "steps": [{
                                "type": "model_output",
                                "content": [{"type": "text", "text": "hello"}]
                            }],
                            "usage": {"total_input_tokens": 2, "total_output_tokens": 1}
                        })
                        .to_string(),
                    ),
            )
            .expect(2)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(request_target("/v1/interactions"))
            .and(header("accept", "text/event-stream"))
            .and(body_string_contains(r#""stream":true"#))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_bytes(
                        [
                            serde_json::json!({
                                "event_type": "interaction.created",
                                "interaction": {
                                    "id": "interaction-stream",
                                    "status": "in_progress",
                                    "model": "gemini-3.6-flash"
                                }
                            }),
                            serde_json::json!({
                                "event_type": "step.start",
                                "index": 0,
                                "step": {"type": "model_output"}
                            }),
                            serde_json::json!({
                                "event_type": "step.delta",
                                "index": 0,
                                "delta": {"type": "text", "text": "hello"}
                            }),
                            serde_json::json!({"event_type": "step.stop", "index": 0}),
                            serde_json::json!({
                                "event_type": "interaction.completed",
                                "interaction": {
                                    "id": "interaction-stream",
                                    "status": "completed",
                                    "model": "gemini-3.6-flash",
                                    "usage": {"total_input_tokens": 2, "total_output_tokens": 1}
                                }
                            }),
                        ]
                        .into_iter()
                        .map(|value| format!("data: {value}\n\n"))
                        .collect::<String>(),
                    ),
            )
            .expect(1)
            .mount(&server)
            .await;
        let provider = provider(server.uri());
        let model = provider.language("gemini-3.6-flash").unwrap();
        let options =
            GeminiInteractionsOptions::new().with_thinking_summaries(GeminiThinkingSummaries::Auto);
        let call = CallOptions::default()
            .with_provider_options_for(&model, &options)
            .unwrap();
        let request = LanguageRequest::new(vec![Message::user("hello")]);

        let native = model
            .generate_native(request.clone(), call.clone())
            .await
            .unwrap();
        assert_eq!(native.native()["id"], "interaction-direct");
        let response = model.generate(request.clone(), call.clone()).await.unwrap();
        assert!(matches!(
            &response.content()[0],
            ContentPart::Text { text } if text == "hello"
        ));

        let events = model
            .stream(request, call)
            .await
            .unwrap()
            .collect::<Vec<_>>()
            .await;
        let terminals = events
            .iter()
            .filter_map(LanguageStreamEvent::terminal)
            .collect::<Vec<_>>();
        assert_eq!(terminals.len(), 1);
        let StreamTerminal::Completed { response } = terminals[0] else {
            panic!("expected a completed Gemini stream");
        };
        assert!(matches!(
            &response.content()[0],
            ContentPart::Text { text } if text == "hello"
        ));
        server.verify().await;
    }

    #[tokio::test]
    async fn buffered_interaction_replays_native_steps_and_local_result() {
        assert_mixed_tool_history_replay(false).await;
    }

    #[tokio::test]
    async fn streamed_interaction_replays_native_steps_and_local_result() {
        assert_mixed_tool_history_replay(true).await;
    }

    async fn assert_mixed_tool_history_replay(stream: bool) {
        use crate::GeminiInteractionsControls;
        use serde_json::json;
        use siumai_core::{ToolOutcome, ToolResult};

        let server = MockServer::start().await;
        let model = provider(server.uri()).language(GEMINI_3_8_FLASH).unwrap();
        let controls = GeminiInteractionsControls::new().with_hosted_tools(vec![
            GeminiInteractionsHostedTool::GoogleSearch {
                search_types: Vec::new(),
            },
        ]);
        let options = CallOptions::default()
            .with_provider_options_for(&model, &controls)
            .unwrap();
        let user = Message::user("Find a museum");
        let user_input =
            json!({"type":"user_input", "content":[{"type":"text", "text":"Find a museum"}]});
        let function = ToolSpec::new("lookup", None, json!({"type":"object"})).unwrap();
        let native_call = json!({"type":"google_search_call", "id":"search-1", "signature":"search-signature",
            "search_type":"web_search", "arguments":{"queries":["museum"]}});
        let native_result = json!({"type":"google_search_result", "call_id":"search-1",
            "result":[{"url":"https://example.com/museum", "title":"Museum"}]});
        let function_call = json!({"type":"function_call", "id":"local-1", "name":"lookup", "arguments":{"name":"museum"}});
        let interaction = json!({"status":"requires_action", "steps":[native_call, native_result, function_call]});
        let (accept, reply) = if stream {
            let frames = [
                json!({"event_type":"step.start", "index":0,
                    "step":{"type":"google_search_call", "id":"search-1", "signature":"initial-signature"}}),
                json!({"event_type":"step.delta", "index":0, "delta":native_call}),
                json!({"event_type":"step.stop", "index":0}),
                json!({"event_type":"step.start", "index":1, "step":native_result}),
                json!({"event_type":"step.stop", "index":1}),
                json!({"event_type":"step.start", "index":2, "step":function_call}),
                json!({"event_type":"step.stop", "index":2}),
                json!({"event_type":"interaction.completed", "interaction":interaction}),
            ];
            (
                "text/event-stream",
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_bytes(
                        frames
                            .into_iter()
                            .map(|frame| format!("data: {frame}\n\n"))
                            .collect::<String>(),
                    ),
            )
        } else {
            (
                "application/json",
                ResponseTemplate::new(200).set_body_json(interaction),
            )
        };
        let first_turn = Mock::given(method("POST"))
            .and(request_target("/v1/interactions"))
            .and(header("accept", accept))
            .and(body_partial_json(
                json!({"input":[user_input], "store":false}),
            ))
            .respond_with(reply)
            .expect(1)
            .mount_as_scoped(&server)
            .await;
        let request = LanguageRequest::new(vec![user.clone()]).with_tools([function.clone()]);
        let response = if stream {
            let events = model
                .stream(request, options.clone())
                .await
                .unwrap()
                .collect::<Vec<_>>()
                .await;
            let mut terminals = events.into_iter().filter_map(|event| match event {
                LanguageStreamEvent::Terminal(terminal) => Some(terminal),
                _ => None,
            });
            let terminal = terminals.next();
            let Some(StreamTerminal::Completed { response }) = terminal else {
                panic!("expected one completed Gemini stream, got {terminal:?}");
            };
            assert!(terminals.next().is_none());
            *response
        } else {
            model.generate(request, options.clone()).await.unwrap()
        };
        drop(first_turn);

        let calls: Vec<_> = response
            .content()
            .iter()
            .filter_map(|part| match part {
                ContentPart::ToolCall(call) => Some(call),
                _ => None,
            })
            .collect();
        let [call] = calls.as_slice() else {
            panic!("expected only the caller-executed function call");
        };
        let history = response.project_assistant_history().into_message().unwrap();
        let value = json!({"hours":"9-5"});
        let result = Message::tool_result(ToolResult {
            call_id: call.id().to_owned(),
            name: call.name().to_owned(),
            outcome: ToolOutcome::Success {
                value: value.clone(),
            },
        });
        Mock::given(method("POST"))
            .and(request_target("/v1/interactions"))
            .and(header("accept", "application/json"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "status":"completed", "steps":[{"type":"model_output", "content":[{"type":"text", "text":"Museum hours: 9-5"}]}]
            })))
            .expect(1)
            .mount(&server)
            .await;
        let response = model
            .generate(
                LanguageRequest::new(vec![user, history, result]).with_tools([function]),
                options,
            )
            .await
            .unwrap();
        assert_eq!(response.output_text().as_deref(), Some("Museum hours: 9-5"));
        let requests = server.received_requests().await.unwrap();
        let [_, follow_up] = requests.as_slice() else {
            panic!("expected two Interactions requests");
        };
        let body: Value = serde_json::from_slice(&follow_up.body).unwrap();
        assert_eq!(
            body["input"],
            json!([user_input, native_call, native_result, function_call,
                {"type":"function_result", "call_id":"local-1", "name":"lookup", "result":value, "is_error":false}
            ])
        );
        server.verify().await;
    }

    #[tokio::test]
    async fn generate_and_stream_project_google_search_and_maps_citations() {
        use serde_json::json;

        let server = MockServer::start().await;
        let model = provider(server.uri()).language(GEMINI_3_8_FLASH).unwrap();
        let request = LanguageRequest::new(vec![Message::user("Find a museum")]);
        let url = json!({"type":"url_citation", "url":"https://example.com/reference", "title":"Museum guide", "start_index":0, "end_index":5});
        let place = json!({"type":"place_citation", "url":"https://maps.example.com/museum", "place_id":"fixture-place-id", "place_name":"Museum", "start_index":6, "end_index":12});
        let steps = json!([{"type":"model_output", "content":[
            {"type":"text", "text":"Visit Museum", "annotations":[url, place]}
        ]}]);
        Mock::given(method("POST"))
            .and(request_target("/v1/interactions"))
            .and(header("accept", "application/json"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_bytes(json!({"status":"completed", "steps":steps}).to_string()),
            )
            .expect(1)
            .mount(&server)
            .await;
        let response = model
            .generate(request.clone(), CallOptions::default())
            .await
            .unwrap();
        assert_eq!(response.output_text().as_deref(), Some("Visit Museum"));
        let citations = response
            .content()
            .iter()
            .filter_map(|part| match part {
                ContentPart::Citation(citation) => Some(citation),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(citations.len(), 2);
        assert_eq!(citations[0].title.as_deref(), Some("Museum guide"));
        assert_eq!(citations[0].url(), Some("https://example.com/reference"));
        assert_eq!((citations[0].start, citations[0].end), (Some(0), Some(5)));
        assert_eq!(citations[1].title.as_deref(), Some("Museum"));
        assert_eq!(citations[1].url(), Some("https://maps.example.com/museum"));
        assert_eq!((citations[1].start, citations[1].end), (Some(6), Some(12)));
        assert_eq!(
            citations[1].provider["google.interactions.annotation"]["place_id"],
            "fixture-place-id"
        );
        server.verify().await;

        for terminal_steps in [false, true] {
            let mut completed = json!({"status":"completed"});
            if terminal_steps {
                completed["steps"] = steps.clone();
            }
            let frames = [
                json!({"event_type":"step.start", "index":0, "step":{"type":"model_output"}}),
                json!({"event_type":"step.delta", "index":0, "delta":{"type":"text","text":"Visit "}}),
                json!({"event_type":"step.delta", "index":0, "delta":{"type":"text_annotation_delta","annotations":[url]}}),
                json!({"event_type":"step.delta", "index":0, "delta":{"type":"text","text":"Museum"}}),
                json!({"event_type":"step.delta", "index":0, "delta":{"type":"text_annotation_delta","annotations":[place]}}),
                json!({"event_type":"step.stop", "index":0}),
                json!({"event_type":"interaction.completed", "interaction":completed}),
            ];
            let stream = Mock::given(method("POST"))
                .and(request_target("/v1/interactions"))
                .and(header("accept", "text/event-stream"))
                .respond_with(
                    ResponseTemplate::new(200)
                        .insert_header("content-type", "text/event-stream")
                        .set_body_bytes(
                            frames
                                .into_iter()
                                .map(|frame| format!("data: {frame}\n\n"))
                                .collect::<String>(),
                        ),
                )
                .expect(1)
                .mount_as_scoped(&server)
                .await;
            let events = model
                .stream(request.clone(), CallOptions::default())
                .await
                .unwrap()
                .collect::<Vec<_>>()
                .await;
            let streamed = events
                .iter()
                .filter_map(|event| match event {
                    LanguageStreamEvent::Citation(citation) => Some(citation),
                    _ => None,
                })
                .collect::<Vec<_>>();
            assert_eq!(streamed, citations);
            let terminals = events
                .iter()
                .filter_map(LanguageStreamEvent::terminal)
                .collect::<Vec<_>>();
            let [StreamTerminal::Completed { response: terminal }] = terminals.as_slice() else {
                panic!("expected one completed stream, got {terminals:?}");
            };
            assert_eq!(terminal.content(), response.content());
            drop(stream);
        }
    }

    #[tokio::test]
    async fn stream_rejects_frames_after_terminal_in_one_sse_batch() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(request_target("/v1/interactions"))
            .and(header("accept", "text/event-stream"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_bytes(
                        [
                            serde_json::json!({
                                "event_type": "interaction.created",
                                "interaction": {
                                    "id": "interaction-stream",
                                    "status": "in_progress",
                                    "model": "gemini-3.6-flash"
                                }
                            }),
                            serde_json::json!({
                                "event_type": "step.start",
                                "index": 0,
                                "step": {"type": "model_output"}
                            }),
                            serde_json::json!({
                                "event_type": "step.delta",
                                "index": 0,
                                "delta": {"type": "text", "text": "hello"}
                            }),
                            serde_json::json!({"event_type": "step.stop", "index": 0}),
                            serde_json::json!({
                                "event_type": "interaction.completed",
                                "interaction": {
                                    "id": "interaction-stream",
                                    "status": "completed",
                                    "model": "gemini-3.6-flash"
                                }
                            }),
                            serde_json::json!({
                                "event_type": "interaction.completed",
                                "interaction": {
                                    "id": "interaction-stream",
                                    "status": "completed",
                                    "model": "gemini-3.6-flash"
                                }
                            }),
                        ]
                        .into_iter()
                        .map(|value| format!("data: {value}\n\n"))
                        .collect::<String>(),
                    ),
            )
            .expect(1)
            .mount(&server)
            .await;

        let model = provider(server.uri()).language("gemini-3.6-flash").unwrap();
        let events = model
            .stream(
                LanguageRequest::new(vec![Message::user("hello")]),
                CallOptions::default(),
            )
            .await
            .unwrap()
            .collect::<Vec<_>>()
            .await;

        let terminals = events
            .iter()
            .filter_map(LanguageStreamEvent::terminal)
            .collect::<Vec<_>>();
        assert_eq!(terminals.len(), 1);
        match terminals[0] {
            StreamTerminal::Failed { error, partial } => {
                assert_eq!(error.kind(), ErrorKind::Protocol);
                assert_eq!(
                    partial.as_ref().unwrap().output_text().as_deref(),
                    Some("hello")
                );
            }
            other => panic!("expected a failed terminal, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn truncated_http_tail_does_not_make_settled_interactions_replayable() {
        use serde_json::json;
        use siumai_core::{FallbackLanguageModel, FallbackPolicy};
        use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
        use tokio::net::TcpListener;

        let fallback_server = MockServer::start().await;
        Mock::given(method("POST"))
            .respond_with(ResponseTemplate::new(503))
            .expect(0)
            .mount(&fallback_server)
            .await;
        let fallback = provider(fallback_server.uri())
            .language("fallback-model")
            .unwrap();
        for (status, details) in [
            (
                "completed",
                json!({
                    "steps": [{"type":"model_output", "content":[{"type":"text", "text":"settled"}]}],
                    "usage": {"total_tokens":7}
                }),
            ),
            ("failed", json!({"usage":{"total_tokens":0}})),
            ("cancelled", json!({})),
        ] {
            let created = json!({"event_type":"interaction.created", "interaction":{}});
            let mut interaction = details;
            interaction["status"] = json!(status);
            let terminal =
                json!({"event_type":format!("interaction.{status}"), "interaction":interaction});
            let sse = format!("data: {created}\n\ndata: {terminal}\n\n");
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let endpoint = format!("http://{}", listener.local_addr().unwrap());
            let server = tokio::spawn(async move {
                let mut socket = BufReader::new(listener.accept().await.unwrap().0);
                let mut head = String::new();
                while !head.ends_with("\r\n\r\n") {
                    assert_ne!(socket.read_line(&mut head).await.unwrap(), 0);
                }
                let request_bytes: usize = head
                    .lines()
                    .find_map(|line| {
                        let (name, value) = line.split_once(':')?;
                        name.eq_ignore_ascii_case("content-length")
                            .then_some(value.trim())
                    })
                    .unwrap()
                    .parse()
                    .unwrap();
                socket
                    .read_exact(&mut vec![0; request_bytes])
                    .await
                    .unwrap();
                let response = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{sse}",
                    sse.len() + 1,
                );
                socket.write_all(response.as_bytes()).await.unwrap();
                socket.shutdown().await.unwrap();
            });
            let primary = provider(endpoint).language("primary-model").unwrap();
            let model = FallbackLanguageModel::builder(primary)
                .fallback(fallback.clone())
                .policy(
                    FallbackPolicy::default()
                        .fail_over_on_pre_output_stream_errors(true)
                        .fail_over_on_uncertain_failures(true),
                )
                .build()
                .unwrap();
            let events = model
                .stream(
                    LanguageRequest::new(vec![Message::user("hello")]),
                    CallOptions::default()
                        .with_timeout(std::time::Duration::from_secs(10))
                        .unwrap(),
                )
                .await
                .unwrap()
                .collect::<Vec<_>>()
                .await;
            server.await.unwrap();
            let [
                LanguageStreamEvent::Started { .. },
                LanguageStreamEvent::Terminal(terminal),
            ] = events.as_slice()
            else {
                panic!("expected one preamble and one {status} settlement, got {events:?}");
            };
            match (status, terminal) {
                ("cancelled", StreamTerminal::Cancelled { .. }) => {}
                ("completed" | "failed", StreamTerminal::Failed { error, partial }) => {
                    assert_eq!(error.kind(), ErrorKind::Transport);
                    let partial = partial.as_ref().unwrap();
                    assert_eq!(error.partial(), Some(partial));
                    let (text, tokens) = if status == "completed" {
                        (Some("settled"), 7)
                    } else {
                        (None, 0)
                    };
                    assert_eq!(partial.output_text().as_deref(), text);
                    assert_eq!(partial.usage().total_tokens_opt(), Some(tokens));
                }
                _ => panic!("unexpected {status} settlement: {terminal:?}"),
            }
        }
        fallback_server.verify().await;
    }

    #[tokio::test]
    async fn post_terminal_validation_is_independent_of_transport_chunking() {
        use bytes::Bytes;
        use siumai_core::{Cancellation, ProviderId, ProviderScope};

        let prefix = concat!(
            "data: {\"event_type\":\"interaction.created\",\"interaction\":{\"model\":\"future-model\"}}\n\n",
            "data: {\"event_type\":\"interaction.completed\",\"interaction\":{\"status\":\"completed\",",
            "\"steps\":[{\"type\":\"model_output\",\"content\":[{\"type\":\"text\",\"text\":\"hello\"}]}],",
            "\"usage\":{\"total_tokens\":7}}}\n\n",
        );
        let done = "event: done\ndata: [DONE]\n\n";
        for (trailing, expected) in [
            (done.to_owned(), None),
            (done.repeat(2), Some(ErrorKind::ProtocolViolation)),
            (
                format!("{done}data: {{\"event_type\":\"step.stop\",\"index\":0}}\n\n"),
                Some(ErrorKind::Protocol),
            ),
            (done.trim_end().to_owned(), Some(ErrorKind::Protocol)),
        ] {
            let stream_bytes = Bytes::from(format!("{prefix}{trailing}"));
            let partitions = [
                vec![stream_bytes.clone()],
                vec![
                    stream_bytes.slice(..prefix.len()),
                    stream_bytes.slice(prefix.len()..),
                ],
                (0..stream_bytes.len())
                    .map(|index| stream_bytes.slice(index..index + 1))
                    .collect(),
            ];
            for chunks in partitions {
                let chunk_count = chunks.len();
                let decoder = InteractionsStreamDecoder::new(
                    ProviderScope::new(ProviderId::new("google").unwrap()),
                    ModelId::new("future-model").unwrap(),
                );
                let events = decode_sse_events(
                    Cancellation::new(),
                    futures::stream::iter(chunks.into_iter().map(Ok)),
                    siumai_transport::TransportLimits::default(),
                    decoder,
                    ErrorContext::default(),
                    |_| {},
                )
                .collect::<Vec<_>>()
                .await;
                let [
                    LanguageStreamEvent::Started { .. },
                    LanguageStreamEvent::Terminal(terminal),
                ] = events.as_slice()
                else {
                    panic!(
                        "expected a preamble and a terminal with {chunk_count} chunks, got {events:?}"
                    );
                };
                match (terminal, expected) {
                    (StreamTerminal::Completed { response }, None) => {
                        assert_eq!(response.output_text().as_deref(), Some("hello"));
                        assert_eq!(response.usage().total_tokens_opt(), Some(7));
                    }
                    (StreamTerminal::Failed { error, partial }, Some(kind)) => {
                        assert_eq!(error.kind(), kind);
                        let partial = partial.as_ref().unwrap();
                        assert_eq!(partial.output_text().as_deref(), Some("hello"));
                        assert_eq!(partial.usage().total_tokens_opt(), Some(7));
                    }
                    (terminal, _) => {
                        panic!("unexpected terminal with {chunk_count} chunks: {terminal:?}")
                    }
                }
            }
        }
    }

    #[test]
    fn typed_options_and_tool_schema_stay_provider_owned() {
        let options = ProviderOptions::typed(
            &GeminiInteractionsOptions::new()
                .with_storage(GeminiInteractionStorage::Enabled)
                .with_thinking_level(GeminiThinkingLevel::High),
        )
        .unwrap();
        assert_eq!(options.namespace().as_str(), "google");
        assert!(ToolSpec::new("lookup", None, serde_json::json!({"type": "object"})).is_ok());
    }

    #[tokio::test]
    async fn interactions_sse_settles_after_done_without_waiting_for_http_eof() {
        let completed = concat!(
            "data: {\"event_type\":\"interaction.created\",\"interaction\":{\"model\":\"future-model\"}}\n\n",
            "data: {\"event_type\":\"step.start\",\"index\":0,\"step\":{\"type\":\"model_output\"}}\n\n",
            "data: {\"event_type\":\"step.delta\",\"index\":0,\"delta\":{\"type\":\"text\",\"text\":\"hello\"}}\n\n",
            "data: {\"event_type\":\"step.stop\",\"index\":0}\n\n",
            "data: {\"event_type\":\"interaction.completed\",\"interaction\":{\"status\":\"completed\"}}\n\n",
            "event: done\ndata: [DONE]\n\n"
        );
        let body =
            futures::stream::once(
                async move { Ok(bytes::Bytes::from_static(completed.as_bytes())) },
            )
            .chain(futures::stream::pending());
        let decoder = InteractionsStreamDecoder::new(
            siumai_core::ProviderScope::new(siumai_core::ProviderId::new("google").unwrap()),
            ModelId::new("future-model").unwrap(),
        );
        let mut stream = decode_sse_events(
            siumai_core::Cancellation::new(),
            Box::pin(body),
            siumai_transport::TransportLimits::default(),
            decoder,
            ErrorContext::default(),
            |_| {},
        );
        let events = tokio::time::timeout(std::time::Duration::from_secs(1), async {
            let mut collected = Vec::new();
            while let Some(event) = stream.next().await {
                collected.push(event);
            }
            collected
        })
        .await
        .expect("Interactions SSE must settle once terminal and [DONE] arrive");
        assert!(events.iter().any(|event| matches!(
            event,
            LanguageStreamEvent::Terminal(StreamTerminal::Completed { response })
                if response.output_text().as_deref() == Some("hello")
        )));
    }

    #[tokio::test]
    async fn gemini_helium_accepts_all_thinking_levels_and_video_processing() {
        let official = GeminiProvider::builder(GeminiCredential::api_key("test-key"))
            .build()
            .unwrap();
        let helium = official.language(GEMINI_HELIUM).unwrap();
        for level in [
            GeminiThinkingLevel::Minimal,
            GeminiThinkingLevel::Low,
            GeminiThinkingLevel::Medium,
            GeminiThinkingLevel::High,
            GeminiThinkingLevel::XHigh,
        ] {
            let options = GeminiInteractionsOptions::new().with_thinking_level(level);
            let call = CallOptions::default()
                .with_provider_options_for(&helium, &options)
                .unwrap();
            let merged = helium.options(&call).unwrap();
            let request = LanguageRequest::new(vec![Message::user("hello")]);
            assert!(helium.plan(request, &merged, false, false).is_ok());
        }

        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(request_target("/v1/interactions"))
            .and(body_json(serde_json::json!({
                "model": GEMINI_HELIUM,
                "input": [{
                    "type": "user_input",
                    "content": [
                        {
                            "type": "video",
                            "mime_type": "video/mp4",
                            "uri": "https://example.com/clip.mp4",
                            "processing": "auto"
                        },
                        {"type": "text", "text": "Summarize"}
                    ]
                }],
                "store": false
            })))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "application/json")
                    .set_body_bytes(
                        serde_json::json!({
                            "id": "inter-helium-1",
                            "model": GEMINI_HELIUM,
                            "status": "completed",
                            "steps": [{
                                "type": "model_output",
                                "content": [{"type": "text", "text": "ok"}]
                            }]
                        })
                        .to_string(),
                    ),
            )
            .expect(1)
            .mount(&server)
            .await;

        let model = provider(server.uri()).language(GEMINI_HELIUM).unwrap();
        let video = siumai_core::MessagePart::from(ContentPart::Media(siumai_core::MediaPart {
            media_type: "video/mp4".to_string(),
            data: siumai_core::MediaData::Url("https://example.com/clip.mp4".to_string()),
            name: None,
        }))
        .with_provider_annotation(&crate::GeminiInteractionsVideoProcessing::auto())
        .unwrap();
        let request = LanguageRequest::new(vec![Message::new(
            siumai_core::MessageRole::User,
            [video, siumai_core::MessagePart::text("Summarize")],
        )]);
        let response = model
            .generate(request, CallOptions::default())
            .await
            .unwrap();
        assert_eq!(response.output_text().as_deref(), Some("ok"));
        server.verify().await;
    }
}
