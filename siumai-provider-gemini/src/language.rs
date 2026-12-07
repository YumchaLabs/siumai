use std::sync::Arc;

use async_trait::async_trait;
use futures::StreamExt;
use http::Method;
use http::header::{ACCEPT, HeaderName, HeaderValue};
use serde::Deserialize;
use serde_json::Value;
use siumai_core::stream::established_stream;
use siumai_core::{
    CallOptions, Error, ErrorContext, ErrorKind, LanguageCallError, LanguageModel, LanguageRequest,
    LanguageResponse, LanguageStream, LanguageStreamDecoder, LanguageStreamEvent, Model,
    ModelDescriptor, ModelFamily, ModelId, ModelOperation, ProviderOptionError,
    ProviderOptionSelection, ProviderOptions, StreamTerminal,
};
use siumai_protocol_gemini::interactions::{
    DecodedInteraction, InteractionLanguageConfig, InteractionStorage, InteractionThinkingLevel,
    InteractionThinkingSummaries, InteractionsStreamDecoder, STABLE_V1_LANGUAGE_TARGET,
    decode_language_response, encode_language_request_with_tools,
};
use siumai_transport::framing::SseDecoder;
use siumai_transport::{
    ReplaySafety, RequestBody, RequestHeaders, RequestPlan, RequestTarget, TransportByteStream,
};

use crate::http::{
    response_diagnostics, response_error, response_request_id, sse_error, stream_response_error,
};
use crate::models::{
    GEMINI_3_5_FLASH, GEMINI_3_5_FLASH_LITE, GEMINI_3_6_FLASH, GEMINI_3_7_FLASH, GEMINI_3_8_FLASH,
    GEMINI_4_ARGON, GEMINI_4_CARBON, GEMINI_4_HYDROGEN, GEMINI_4_NEON,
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
        let config = protocol_config(options);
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
    pub async fn generate_native(
        &self,
        request: LanguageRequest,
        options: CallOptions,
    ) -> Result<DecodedInteraction, Error> {
        let operation = ModelOperation::Generate;
        let options = options
            .resolve_deadline()
            .map_err(Error::from)
            .map_err(|error| self.contextualize(operation, error))?;
        let provider_options = self
            .options(&options)
            .map_err(|error| self.contextualize(operation, error))?;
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
        decode_language_response(&body, self.descriptor.scope(), self.model_id())
            .map(|decoded| {
                decoded.map_canonical(|canonical| with_response_context(canonical, &headers))
            })
            .map_err(|error| self.contextualize(operation, error))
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

    async fn generate(
        &self,
        request: LanguageRequest,
        options: CallOptions,
    ) -> Result<LanguageResponse, LanguageCallError> {
        let operation = ModelOperation::Generate;
        let options = options
            .resolve_deadline()
            .map_err(Error::from)
            .map_err(|error| self.contextualize(operation, error))?;
        self.generate_native(request, options)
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
    fn contextualize_call_error(
        &self,
        operation: ModelOperation,
        error: LanguageCallError,
    ) -> LanguageCallError {
        let (error, partial) = error.into_parts();
        LanguageCallError::new(self.contextualize(operation, error), partial)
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
    mut protocol: D,
    context: ErrorContext,
    attach_headers: impl FnOnce(&mut LanguageStreamEvent) + Send + 'static,
) -> LanguageStream
where
    D: LanguageStreamDecoder<ProtocolFrame = str> + Send + 'static,
{
    established_stream(cancellation, move |_| {
        async_stream::try_stream! {
            let mut body = body;
            let mut framing = SseDecoder::new(&limits);
            let mut terminal = None;
            let mut hold_terminal = |event: LanguageStreamEvent| {
                if terminal.is_some() {
                    return Err(Error::new(
                        ErrorKind::Protocol,
                        "Gemini stream decoder emitted events after terminal settlement",
                    )
                    .with_context(context.clone()));
                }
                if event.terminal().is_some() {
                    terminal = Some(event);
                    Ok(None)
                } else {
                    Ok(Some(event))
                }
            };
            while let Some(chunk) = body.next().await {
                let chunk = chunk.map_err(|error| error.with_context(context.clone()))?;
                // A framing failure on a later line must preserve earlier frames in this chunk.
                for line in chunk.split_inclusive(|byte| matches!(byte, b'\r' | b'\n')) {
                    let frames = framing
                        .push(line)
                        .map_err(|source| sse_error(source).with_context(context.clone()))?;
                    for frame in frames {
                        let events = protocol
                            .decode(frame.data())
                            .map_err(|error| error.with_context(context.clone()))?;
                        for event in events {
                            if let Some(event) = hold_terminal(event)? {
                                yield event;
                            }
                        }
                    }
                }
            }
            // Interactions may send a [DONE] frame after the terminal lifecycle event.
            framing
                .finish()
                .map_err(|source| sse_error(source).with_context(context.clone()))?;
            let events = protocol
                .finish()
                .map_err(|error| error.with_context(context.clone()))?;
            for event in events {
                if let Some(event) = hold_terminal(event)? {
                    yield event;
                }
            }
            if let Some(mut event) = terminal {
                contextualize_terminal_error(&mut event, &context);
                attach_headers(&mut event);
                yield event;
            }
        }
    })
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

fn contextualize_terminal_error(event: &mut LanguageStreamEvent, context: &ErrorContext) {
    let LanguageStreamEvent::Terminal(StreamTerminal::Failed { error, .. }) = event else {
        return;
    };
    let original = std::mem::replace(
        error,
        Error::new(
            ErrorKind::Internal,
            "stream error context replacement failed",
        ),
    );
    *error = original.with_context(context.clone());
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

fn protocol_config(options: &InteractionCallOptions) -> InteractionLanguageConfig {
    let mut config =
        InteractionLanguageConfig::new().with_storage(match options.storage.unwrap_or_default() {
            GeminiInteractionStorage::Disabled => InteractionStorage::Disabled,
            GeminiInteractionStorage::Enabled => InteractionStorage::Enabled,
        });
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
    config
}

#[derive(Default, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct InteractionCallOptions {
    storage: Option<GeminiInteractionStorage>,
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
        thinking_level: defaults.thinking_level,
        thinking_summaries: defaults.thinking_summaries,
        ..Default::default()
    };
    for options in selection.typed() {
        let value = decode_options(options)?;
        validate_interactions_tools(value.hosted_tools.as_deref().unwrap_or_default())?;
        merged.storage = value.storage.or(merged.storage);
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
    use futures::StreamExt;
    use siumai_core::{
        CallOptions, ContentPart, LanguageModel, Message, ProviderOptions, ReplayDomain,
        ReplayDomainId, ToolSpec,
    };
    use siumai_transport::EndpointConfig;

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
    async fn typed_service_tier_thinking_and_hosted_tools_share_one_interaction() {
        use crate::{
            GeminiInteractionsControls, GeminiInteractionsHostedTool, GeminiInteractionsSearchType,
        };
        use serde_json::json;

        let mut server = mockito::Server::new_async().await;
        let provider = provider(server.url());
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
            let mock = server
                .mock("POST", "/v1/interactions")
                .match_body(mockito::Matcher::Json(expected))
                .with_status(200)
                .with_body(
                    json!({"id":"fixture", "status":"completed", "steps":[
                        {"type":"model_output", "content":[{"type":"text", "text":"hello"}]}
                    ]})
                    .to_string(),
                )
                .create_async()
                .await;
            model.generate(request.clone(), options).await.unwrap();
            mock.assert_async().await;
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

        let mut server = mockito::Server::new_async().await;
        let model = provider(server.url()).language(GEMINI_4_HYDROGEN).unwrap();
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
            let response = server.mock("POST", "/v1/interactions")
                .match_body(mockito::Matcher::Regex(r#""type":"file_search""#.to_owned()))
                .with_status(200)
                .with_body(json!({"status":"completed", "steps":[{"type":"model_output", "content":[{"type":"text","text":"hello"}]}]}).to_string())
                .create_async().await;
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
            response.assert_async().await;
            response.remove_async().await;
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
        let mut server = mockito::Server::new_async().await;
        let direct = server
            .mock("POST", "/v1/interactions")
            .match_header("x-goog-api-key", "test-key")
            .match_header("accept", "application/json")
            .match_body(mockito::Matcher::Regex("\\\"store\\\":false".to_string()))
            .with_status(200)
            .with_header("content-type", "application/json")
            .with_body(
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
            )
            .expect(2)
            .create_async()
            .await;
        let stream = server
            .mock("POST", "/v1/interactions")
            .match_header("accept", "text/event-stream")
            .match_body(mockito::Matcher::Regex("\\\"stream\\\":true".to_string()))
            .with_status(200)
            .with_header("content-type", "text/event-stream")
            .with_body(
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
            )
            .create_async()
            .await;
        let provider = provider(server.url());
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
        direct.assert_async().await;
        stream.assert_async().await;
    }

    #[tokio::test]
    async fn generate_and_stream_project_google_search_and_maps_citations() {
        use serde_json::json;

        let mut server = mockito::Server::new_async().await;
        let model = provider(server.url()).language(GEMINI_3_8_FLASH).unwrap();
        let request = LanguageRequest::new(vec![Message::user("Find a museum")]);
        let url = json!({"type":"url_citation", "url":"https://example.com/reference", "title":"Museum guide", "start_index":0, "end_index":5});
        let place = json!({"type":"place_citation", "url":"https://maps.example.com/museum", "place_id":"fixture-place-id", "place_name":"Museum", "start_index":6, "end_index":12});
        let steps = json!([{"type":"model_output", "content":[
            {"type":"text", "text":"Visit Museum", "annotations":[url, place]}
        ]}]);
        let direct = server
            .mock("POST", "/v1/interactions")
            .match_header("accept", "application/json")
            .with_status(200)
            .with_body(json!({"status":"completed", "steps":steps}).to_string())
            .create_async()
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
        direct.assert_async().await;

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
            let stream = server
                .mock("POST", "/v1/interactions")
                .match_header("accept", "text/event-stream")
                .with_status(200)
                .with_header("content-type", "text/event-stream")
                .with_body(
                    frames
                        .into_iter()
                        .map(|frame| format!("data: {frame}\n\n"))
                        .collect::<String>(),
                )
                .create_async()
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
            stream.assert_async().await;
            stream.remove_async().await;
        }
    }

    #[tokio::test]
    async fn stream_rejects_frames_after_terminal_in_one_sse_batch() {
        let mut server = mockito::Server::new_async().await;
        server
            .mock("POST", "/v1/interactions")
            .match_header("accept", "text/event-stream")
            .with_status(200)
            .with_header("content-type", "text/event-stream")
            .with_body(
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
            )
            .create_async()
            .await;

        let model = provider(server.url()).language("gemini-3.6-flash").unwrap();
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
            StreamTerminal::Failed { error, .. } => assert_eq!(error.kind(), ErrorKind::Protocol),
            other => panic!("expected a failed terminal, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn post_terminal_validation_is_independent_of_transport_chunking() {
        use bytes::Bytes;
        use siumai_core::{Cancellation, ProviderId, ProviderScope};

        let prefix = concat!(
            "data: {\"event_type\":\"interaction.created\",\"interaction\":{\"model\":\"future-model\"}}\n\n",
            "data: {\"event_type\":\"step.start\",\"index\":0,\"step\":{\"type\":\"model_output\"}}\n\n",
            "data: {\"event_type\":\"step.delta\",\"index\":0,\"delta\":{\"type\":\"text\",\"text\":\"hello\"}}\n\n",
            "data: {\"event_type\":\"step.stop\",\"index\":0}\n\n",
            "data: {\"event_type\":\"interaction.completed\",\"interaction\":{\"status\":\"completed\"}}\n\n",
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
                let terminals: Vec<_> = events
                    .iter()
                    .filter_map(LanguageStreamEvent::terminal)
                    .collect();
                assert_eq!(terminals.len(), 1);
                match (terminals[0], expected) {
                    (StreamTerminal::Completed { response }, None) => {
                        assert_eq!(response.output_text().as_deref(), Some("hello"));
                    }
                    (StreamTerminal::Failed { error, .. }, Some(kind)) => {
                        assert_eq!(error.kind(), kind);
                    }
                    (terminal, _) => {
                        panic!("unexpected terminal with {chunk_count} chunks: {terminal:?}")
                    }
                }
                assert!(events.iter().any(|event| matches!(event,
                    LanguageStreamEvent::TextDelta { delta, .. } if delta == "hello"
                )));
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
}
