use std::fmt;
use std::sync::Arc;

use async_trait::async_trait;
use http::Method;
use http::header::{ACCEPT, HeaderValue};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use siumai_core::{
    CallOptions, Error, ErrorContext, ErrorKind, LanguageCallError, LanguageModel, LanguageRequest,
    LanguageResponse, LanguageStream, LanguageStreamDecoder, Model, ModelDescriptor, ModelFamily,
    ModelId, ModelOperation, ProviderOptionError, ProviderOptionSelection, ProviderOptions,
    TypedProviderOptions,
};
use siumai_protocol_gemini::generate_content::{
    DecodedGenerateContent, GenerateContentLanguageConfig, GenerateContentStreamDecoder,
    GenerateContentThinkingConfig, LEGACY_STABLE_V1_GENERATE_CONTENT_TARGET,
    LEGACY_STABLE_V1_STREAM_GENERATE_CONTENT_TARGET, decode_language_response,
    encode_language_request,
};
use siumai_transport::{
    ProviderTransport, ReplaySafety, RequestBody, RequestBuildError, RequestHeaders, RequestPlan,
    RequestTarget,
};

use crate::http::{response_diagnostics, response_error, stream_response_error};
use crate::language::{decode_sse_stream, with_response_context};
use crate::profile::GENERATE_CONTENT_API_MODE_ID;
use crate::provider::ProviderRuntime;

/// Provider API mode identifier for the stable-v1 Generate Content compatibility surface.
pub const GEMINI_GENERATE_CONTENT_API_MODE_ID: &str = GENERATE_CONTENT_API_MODE_ID;

/// Thinking level accepted by the Generate Content API.
pub use siumai_protocol_gemini::generate_content::GenerateContentThinkingLevel as GeminiGenerateContentThinkingLevel;

/// Service tier accepted by the Generate Content API.
pub use siumai_protocol_gemini::generate_content::GenerateContentServiceTier as GeminiGenerateContentServiceTier;

/// Provider-owned thinking controls for Generate Content.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct GeminiGenerateContentThinking {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub include_thoughts: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub level: Option<GeminiGenerateContentThinkingLevel>,
}

impl GeminiGenerateContentThinking {
    pub const fn new() -> Self {
        Self {
            include_thoughts: None,
            budget: None,
            level: None,
        }
    }

    pub const fn with_include_thoughts(mut self, include_thoughts: bool) -> Self {
        self.include_thoughts = Some(include_thoughts);
        self
    }

    pub const fn with_budget(mut self, budget: i32) -> Self {
        self.budget = Some(budget);
        self
    }

    pub const fn with_level(mut self, level: GeminiGenerateContentThinkingLevel) -> Self {
        self.level = Some(level);
        self
    }

    pub(crate) fn protocol_config(self) -> GenerateContentThinkingConfig {
        let mut config = GenerateContentThinkingConfig::new();
        if let Some(include) = self.include_thoughts {
            config = config.with_include_thoughts(include);
        }
        if let Some(budget) = self.budget {
            config = config.with_budget(budget);
        }
        if let Some(level) = self.level {
            config = config.with_level(level);
        }
        config
    }
}

/// Provider-owned options for the explicit Generate Content language mode.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct GeminiGenerateContentOptions {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub service_tier: Option<GeminiGenerateContentServiceTier>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub store: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking: Option<GeminiGenerateContentThinking>,
}

impl GeminiGenerateContentOptions {
    pub const fn new() -> Self {
        Self {
            service_tier: None,
            store: None,
            top_k: None,
            thinking: None,
        }
    }

    pub const fn with_service_tier(mut self, tier: GeminiGenerateContentServiceTier) -> Self {
        self.service_tier = Some(tier);
        self
    }

    pub const fn with_store(mut self, store: bool) -> Self {
        self.store = Some(store);
        self
    }

    pub const fn with_top_k(mut self, top_k: u32) -> Self {
        self.top_k = Some(top_k);
        self
    }

    pub const fn with_thinking(mut self, thinking: GeminiGenerateContentThinking) -> Self {
        self.thinking = Some(thinking);
        self
    }
}

impl TypedProviderOptions for GeminiGenerateContentOptions {
    const NAMESPACE: &'static str = "google";
    const MODEL_FAMILY: ModelFamily = ModelFamily::Language;
    const API_MODE: Option<&'static str> = Some(GENERATE_CONTENT_API_MODE_ID);
}

/// Lightweight handle for the stable-v1 Generate Content language mode.
#[derive(Clone)]
pub struct GeminiGenerateContentModel {
    runtime: GenerateContentRuntime,
    descriptor: ModelDescriptor,
}

#[derive(Clone)]
enum GenerateContentRuntime {
    Developer(Arc<ProviderRuntime>),
    #[cfg(feature = "vertex")]
    Vertex(ProviderTransport),
}

impl GeminiGenerateContentModel {
    pub(crate) fn new(runtime: Arc<ProviderRuntime>, model: ModelId) -> Self {
        let descriptor = ModelDescriptor::from_scope(
            runtime.generate_content_scope.clone(),
            model,
            ModelFamily::Language,
            runtime.instance_id.clone(),
        );
        Self {
            runtime: GenerateContentRuntime::Developer(runtime),
            descriptor,
        }
    }

    #[cfg(feature = "vertex")]
    pub(crate) fn new_vertex(transport: ProviderTransport, descriptor: ModelDescriptor) -> Self {
        Self {
            runtime: GenerateContentRuntime::Vertex(transport),
            descriptor,
        }
    }

    fn transport(&self) -> &ProviderTransport {
        match &self.runtime {
            GenerateContentRuntime::Developer(runtime) => &runtime.transport,
            #[cfg(feature = "vertex")]
            GenerateContentRuntime::Vertex(transport) => transport,
        }
    }

    fn options(&self, call: &CallOptions) -> Result<GeminiGenerateContentOptions, Error> {
        let selection = call.provider_options_for(self).map_err(option_error)?;
        let defaults = match &self.runtime {
            GenerateContentRuntime::Developer(runtime) => &runtime.generate_content_defaults,
            #[cfg(feature = "vertex")]
            GenerateContentRuntime::Vertex(_) => const { &GeminiGenerateContentOptions::new() },
        };
        merge_options(defaults, &selection, call.tools_disabled()).map_err(option_error)
    }

    fn plan(
        &self,
        mut request: LanguageRequest,
        options: &GeminiGenerateContentOptions,
        stream: bool,
        tools_disabled: bool,
    ) -> Result<RequestPlan, Error> {
        if tools_disabled {
            request.tools.clear();
            request.tool_choice = None;
        }
        let config = protocol_config(options);
        let model = self.model_id();
        let scope = self.descriptor.scope();
        let (body, target) = match &self.runtime {
            GenerateContentRuntime::Developer(_) => (
                encode_language_request(&request, model, scope, &config)?,
                generate_content_target(model, stream)?,
            ),
            #[cfg(feature = "vertex")]
            GenerateContentRuntime::Vertex(_) => (
                crate::vertex::encode_vertex_language_request(request, model, scope, &config)?,
                crate::vertex::language_target(model, stream).map_err(request_build_error)?,
            ),
        };
        let accept = if stream {
            HeaderValue::from_static("text/event-stream")
        } else {
            HeaderValue::from_static("application/json")
        };
        let headers = RequestHeaders::new()
            .try_insert(ACCEPT, accept)
            .map_err(request_build_error)?;
        RequestPlan::new(Method::POST, target)
            .with_headers(headers)
            .with_body(RequestBody::json(&body).map_err(request_build_error)?)
            .with_replay_safety(ReplaySafety::Never)
            .map_err(request_build_error)
    }

    /// Execute a direct Generate Content call while retaining its native JSON response.
    pub async fn generate_native(
        &self,
        request: LanguageRequest,
        options: CallOptions,
    ) -> Result<DecodedGenerateContent, Error> {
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
            .transport()
            .execute(plan, options)
            .await
            .map_err(|error| self.contextualize(operation, error))?;
        if !response.status().is_success() {
            return Err(self.contextualize(
                operation,
                response_error(response, "Gemini rejected the Generate Content request"),
            ));
        }
        let (_, headers, body) = response.into_parts();
        decode_language_response(&body, self.descriptor.scope(), self.model_id())
            .map(|decoded| {
                decoded.map_canonical(|canonical| with_response_context(canonical, &headers))
            })
            .map_err(|error| self.contextualize(operation, error))
    }

    fn contextualize(&self, operation: ModelOperation, error: Error) -> Error {
        error.with_context(ErrorContext {
            operation: Some(operation),
            provider: Some(self.provider_id().clone()),
            route: None,
            model: Some(self.model_id().clone()),
        })
    }

    fn contextualize_call_error(
        &self,
        operation: ModelOperation,
        error: LanguageCallError,
    ) -> LanguageCallError {
        let (error, partial) = error.into_parts();
        LanguageCallError::new(self.contextualize(operation, error), partial)
    }
}

impl fmt::Debug for GeminiGenerateContentModel {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GeminiGenerateContentModel")
            .field("descriptor", &self.descriptor)
            .finish()
    }
}

impl Model for GeminiGenerateContentModel {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }
}

#[async_trait]
impl LanguageModel for GeminiGenerateContentModel {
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
            .transport()
            .execute_stream(plan, options)
            .await
            .map_err(|error| self.contextualize(operation, error))?;
        if !response.status().is_success() {
            return Err(self.contextualize(
                operation,
                stream_response_error(response, "Gemini rejected the Generate Content stream")
                    .await,
            ));
        }
        let status = response.status();
        let headers = response.headers().clone();
        let diagnostics = response_diagnostics(status, &headers);
        let body = response.into_body();
        let mut decoder = GenerateContentStreamDecoder::new(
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
            self.transport().limits().clone(),
            decoder,
            headers,
            context,
        ))
    }
}

fn generate_content_target(model: &ModelId, stream: bool) -> Result<RequestTarget, Error> {
    let encoded = urlencoding::encode(model.as_str());
    let template = if stream {
        LEGACY_STABLE_V1_STREAM_GENERATE_CONTENT_TARGET
    } else {
        LEGACY_STABLE_V1_GENERATE_CONTENT_TARGET
    };
    RequestTarget::new(template.replace("{model}", encoded.as_ref())).map_err(request_build_error)
}

fn protocol_config(options: &GeminiGenerateContentOptions) -> GenerateContentLanguageConfig {
    let mut config = GenerateContentLanguageConfig::new();
    if let Some(tier) = options.service_tier {
        config = config.with_service_tier(tier);
    }
    if let Some(store) = options.store {
        config = config.with_store(store);
    }
    if let Some(top_k) = options.top_k {
        config = config.with_top_k(top_k);
    }
    if let Some(thinking) = options.thinking {
        config = config.with_thinking(thinking.protocol_config());
    }
    config
}

fn merge_options(
    defaults: &GeminiGenerateContentOptions,
    selection: &ProviderOptionSelection<'_>,
    tools_disabled: bool,
) -> Result<GeminiGenerateContentOptions, ProviderOptionError> {
    let mut merged = defaults.clone();
    for options in selection.typed() {
        let value = decode_options(options)?;
        value.validate()?;
        if value.service_tier.is_some() {
            merged.service_tier = value.service_tier;
        }
        if value.store.is_some() {
            merged.store = value.store;
        }
        if value.top_k.is_some() {
            merged.top_k = value.top_k;
        }
        if value.thinking.is_some() {
            merged.thinking = value.thinking;
        }
    }
    if crate::options::has_raw_language_options(selection, tools_disabled) {
        return Err(ProviderOptionError::Rejected {
            path: "$".to_string(),
            reason: "Gemini Generate Content only accepts typed provider options".to_string(),
        });
    }
    merged.validate()?;
    Ok(merged)
}

fn decode_options(
    options: &ProviderOptions,
) -> Result<GeminiGenerateContentOptions, ProviderOptionError> {
    let body = Value::Object(options.value().clone());
    #[cfg(feature = "vertex")]
    if options.namespace().as_str() == crate::vertex::VERTEX_GEMINI_PROVIDER_ID {
        return crate::vertex::decode_language_options(body);
    }
    serde_json::from_value(body).map_err(|_| ProviderOptionError::Rejected {
        path: "google".to_string(),
        reason: "options do not match the Gemini Generate Content language schema".to_string(),
    })
}

fn option_error(source: ProviderOptionError) -> Error {
    Error::new(
        ErrorKind::InvalidInput,
        "provider options are invalid for Gemini Generate Content language generation",
    )
    .with_source(source)
}

fn request_build_error(source: RequestBuildError) -> Error {
    Error::new(
        ErrorKind::InvalidInput,
        "Gemini Generate Content language request violates the transport contract",
    )
    .with_source(source)
}

#[cfg(test)]
mod tests {
    use futures::StreamExt;
    use siumai_core::{
        CallOptions, ContentPart, LanguageModel, LanguageStreamEvent, Message, ReplayDomain,
        ReplayDomainId, StreamTerminal,
    };
    use siumai_transport::EndpointConfig;

    use super::*;
    use crate::{GeminiCredential, GeminiProvider};

    fn provider(base_url: String) -> GeminiProvider {
        GeminiProvider::builder(GeminiCredential::api_key("test-key"))
            .with_endpoint(EndpointConfig::local_explicit(base_url).unwrap())
            .with_replay_domain(ReplayDomain::custom(
                ReplayDomainId::new("gemini-generate-content-test").unwrap(),
            ))
            .build()
            .unwrap()
    }

    #[tokio::test]
    async fn generate_and_stream_replay_each_image_with_its_original_signature() {
        use serde_json::json;

        let mut server = mockito::Server::new_async().await;
        let model = provider(server.url())
            .generate_content("gemini-3.6-flash")
            .unwrap();
        let media = json!({"mimeType": "image/png", "data": "aW1hZ2U="});
        let signed = json!({"inlineData": media, "thoughtSignature": "c2ln"});
        let model_turn = json!({"role": "model", "parts": [
            {"inlineData": media}, signed,
        ]});
        let native = json!({
            "candidates": [{"content": model_turn, "finishReason": "STOP"}]
        });
        let user_turn = json!({"role": "user", "parts": [{"text": "draw"}]});
        let direct = server
            .mock("POST", "/v1/models/gemini-3.6-flash:generateContent")
            .match_body(mockito::Matcher::Json(json!({"contents": [user_turn]})))
            .with_header("content-type", "application/json")
            .with_body(native.to_string())
            .create_async()
            .await;
        let stream = server
            .mock("POST", "/v1/models/gemini-3.6-flash:streamGenerateContent")
            .match_query("alt=sse")
            .match_body(mockito::Matcher::Json(json!({"contents": [user_turn]})))
            .with_header("content-type", "text/event-stream")
            .with_body(format!("data: {native}\n\n"))
            .create_async()
            .await;
        let replay = server
            .mock("POST", "/v1/models/gemini-3.6-flash:generateContent")
            .match_body(mockito::Matcher::Json(json!({
                "contents": [user_turn, model_turn, {"role": "user", "parts": [{"text": "continue"}]}]
            })))
            .with_header("content-type", "application/json")
            .with_body(json!({"candidates": [{
                "content": {"role": "model", "parts": [{"text": "ok"}]}, "finishReason": "STOP"
            }]}).to_string())
            .expect(2)
            .create_async().await;

        let request = LanguageRequest::new(vec![Message::user("draw")]);
        let generated = model
            .generate(request.clone(), CallOptions::default())
            .await
            .unwrap();
        let events = model
            .stream(request, CallOptions::default())
            .await
            .unwrap()
            .collect::<Vec<_>>()
            .await;
        let Some(StreamTerminal::Completed { response: streamed }) =
            events.last().and_then(LanguageStreamEvent::terminal)
        else {
            panic!("expected a completed Generate Content stream");
        };
        for response in [&generated, streamed] {
            assert!(matches!(response.content(), [
                ContentPart::Media(first), ContentPart::Media(second), ContentPart::ProviderOpaque(item)
            ] if first == second && item.data() == &signed
                && item.provenance().matches_replay_target(model.descriptor().scope())));
            let history = response.project_assistant_history().into_message().unwrap();
            model
                .generate(
                    LanguageRequest::new(vec![
                        Message::user("draw"),
                        history,
                        Message::user("continue"),
                    ]),
                    CallOptions::default(),
                )
                .await
                .unwrap();
        }
        direct.assert_async().await;
        stream.assert_async().await;
        replay.assert_async().await;
    }

    #[tokio::test]
    async fn generate_content_omits_tools_and_choice_when_disabled() {
        use serde_json::json;
        use siumai_core::{ToolChoice, ToolSpec};

        let mut server = mockito::Server::new_async().await;
        let direct = server
            .mock("POST", "/v1/models/gemini-3.6-flash:generateContent")
            .match_body(mockito::Matcher::Json(json!({
                "contents": [{"role": "user", "parts": [{"text": "hello"}]}],
                "serviceTier": "priority"
            })))
            .with_status(200)
            .with_header("content-type", "application/json")
            .with_body(
                json!({
                    "responseId": "generate-no-tools",
                    "candidates": [{
                        "index": 0,
                        "content": {"role": "model", "parts": [{"text": "ok"}]},
                        "finishReason": "STOP"
                    }]
                })
                .to_string(),
            )
            .create_async()
            .await;
        let provider = provider(server.url());
        let model = provider.generate_content("gemini-3.6-flash").unwrap();
        assert!(model.supports_tool_suppression());
        let options = GeminiGenerateContentOptions::new()
            .with_service_tier(GeminiGenerateContentServiceTier::Priority);
        let call = CallOptions::default()
            .with_tools_disabled(true)
            .with_provider_options_for(&model, &options)
            .unwrap()
            .with_raw_provider_options_for(
                &model,
                json!({
                    "tools": [{"googleSearch": {}}, {"codeExecution": {}}, {"urlContext": {}}],
                    "file_search": {"fileSearchStoreNames": ["fileSearchStores/test"]},
                    "tool_config": {"functionCallingConfig": {"mode": "ANY"}}
                }),
            )
            .unwrap();
        let request = LanguageRequest::new(vec![Message::user("hello")])
            .with_tools([ToolSpec::new("lookup", None, json!({"type": "object"})).unwrap()])
            .with_tool_choice(ToolChoice::Named {
                name: "lookup".to_string(),
            });
        let response = model.generate(request, call).await.unwrap();
        assert_eq!(response.output_text().as_deref(), Some("ok"));
        direct.assert_async().await;
    }

    #[tokio::test]
    async fn explicit_mode_uses_stable_v1_direct_and_stream_targets() {
        let mut server = mockito::Server::new_async().await;
        let direct = server
            .mock("POST", "/v1/models/gemini-3.6-flash:generateContent")
            .match_header("x-goog-api-key", "test-key")
            .match_header("accept", "application/json")
            .match_body(mockito::Matcher::Regex(
                "\\\"serviceTier\\\":\\\"priority\\\"".to_string(),
            ))
            .with_status(200)
            .with_header("content-type", "application/json")
            .with_body(
                serde_json::json!({
                    "responseId": "generate-direct",
                    "modelVersion": "gemini-3.6-flash",
                    "candidates": [{
                        "index": 0,
                        "content": {"role": "model", "parts": [{"text": "hello"}]},
                        "finishReason": "STOP"
                    }],
                    "usageMetadata": {
                        "promptTokenCount": 2,
                        "candidatesTokenCount": 1,
                        "totalTokenCount": 3
                    }
                })
                .to_string(),
            )
            .create_async()
            .await;
        let stream = server
            .mock("POST", "/v1/models/gemini-3.6-flash:streamGenerateContent")
            .match_query("alt=sse")
            .match_header("accept", "text/event-stream")
            .with_status(200)
            .with_header("content-type", "text/event-stream")
            .with_body(
                [
                    serde_json::json!({
                        "responseId": "generate-stream",
                        "modelVersion": "gemini-3.6-flash",
                        "candidates": [{
                            "index": 0,
                            "content": {"role": "model", "parts": [{"text": "hello"}]},
                            "finishReason": "STOP"
                        }]
                    }),
                    serde_json::json!({
                        "responseId": "generate-stream",
                        "usageMetadata": {
                            "promptTokenCount": 2,
                            "candidatesTokenCount": 1,
                            "totalTokenCount": 3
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
        let model = provider.generate_content("gemini-3.6-flash").unwrap();
        assert_eq!(model.descriptor().api_mode(), Some("generate-content"));
        assert_eq!(
            provider
                .language("gemini-3.6-flash")
                .unwrap()
                .descriptor()
                .api_mode(),
            Some("interactions")
        );
        let options = GeminiGenerateContentOptions::new()
            .with_service_tier(GeminiGenerateContentServiceTier::Priority);
        let call = CallOptions::default()
            .with_provider_options_for(&model, &options)
            .unwrap();
        let request = LanguageRequest::new(vec![Message::user("hello")]);

        let native = model
            .generate_native(request.clone(), call.clone())
            .await
            .unwrap();
        assert_eq!(native.native()["responseId"], "generate-direct");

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
            panic!("expected a completed Generate Content stream");
        };
        assert!(matches!(
            &response.content()[0],
            ContentPart::Text { text } if text == "hello"
        ));
        direct.assert_async().await;
        stream.assert_async().await;
    }
}
