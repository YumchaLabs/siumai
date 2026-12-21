use std::fmt;
use std::sync::Arc;

use async_trait::async_trait;
use http::Method;
use http::header::{ACCEPT, HeaderValue};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use siumai_core::{
    CallOptions, Error, ErrorContext, ErrorKind, LanguageModel, LanguageRequest, LanguageResponse,
    LanguageStream, LanguageStreamDecoder, Model, ModelDescriptor, ModelFamily, ModelId,
    ModelOperation, ProviderOptionError, ProviderOptionSelection, ProviderOptions,
    TypedProviderOptions,
};
use siumai_protocol_gemini::generate_content::{
    DecodedGenerateContent, GenerateContentLanguageConfig, GenerateContentStreamDecoder,
    GenerateContentThinkingConfig, LEGACY_STABLE_V1_GENERATE_CONTENT_TARGET,
    LEGACY_STABLE_V1_STREAM_GENERATE_CONTENT_TARGET, decode_language_response,
    encode_language_request, valid_developer_cached_content_name, valid_vertex_cached_content_name,
    validate_hosted_tools, validate_safety_settings,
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
pub use siumai_protocol_gemini::generate_content::{
    GenerateContentCacheControl as GeminiGenerateContentCacheControl,
    GenerateContentCacheControlMode as GeminiGenerateContentCacheControlMode,
    GenerateContentGoogleSearchConfig as GeminiGenerateContentGoogleSearchConfig,
    GenerateContentHarmBlockMethod as GeminiGenerateContentHarmBlockMethod,
    GenerateContentHarmBlockThreshold as GeminiGenerateContentHarmBlockThreshold,
    GenerateContentHarmCategory as GeminiGenerateContentHarmCategory,
    GenerateContentHostedTool as GeminiGenerateContentHostedTool,
    GenerateContentMediaProcessing as GeminiGenerateContentMediaProcessing,
    GenerateContentMediaProcessingMode as GeminiGenerateContentMediaProcessingMode,
    GenerateContentMediaResolution as GeminiGenerateContentMediaResolution,
    GenerateContentPhishBlockThreshold as GeminiGenerateContentPhishBlockThreshold,
    GenerateContentSafetySetting as GeminiGenerateContentSafetySetting,
    GenerateContentSearchTypes as GeminiGenerateContentSearchTypes,
};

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
///
/// Nonempty hosted tool and safety setting lists replace earlier lists of the
/// same kind when defaults and call-specific options are combined.
/// Model-specific availability of hosted tools remains subject to the API.
/// The wire fields were verified on 2026-12-06 against the Gemini Developer API
/// [v1](https://generativelanguage.googleapis.com/$discovery/rest?version=v1) and
/// [v1beta](https://generativelanguage.googleapis.com/$discovery/rest?version=v1beta)
/// discovery documents and the [tool combination guide](https://ai.google.dev/gemini-api/docs/generate-content/tool-combination).
#[derive(Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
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
    /// Inherit provider defaults with `None`. Set an empty list to clear them for this call.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hosted_tools: Option<Vec<GeminiGenerateContentHostedTool>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub safety_settings: Vec<GeminiGenerateContentSafetySetting>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub media_resolution: Option<GeminiGenerateContentMediaResolution>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached_content: Option<String>,
}

impl GeminiGenerateContentOptions {
    pub const fn new() -> Self {
        Self {
            service_tier: None,
            store: None,
            top_k: None,
            thinking: None,
            hosted_tools: None,
            safety_settings: Vec::new(),
            media_resolution: None,
            cached_content: None,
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

    pub fn with_google_search(self) -> Self {
        self.with_hosted_tool(GeminiGenerateContentHostedTool::google_search())
    }

    /// Enable Google Search with the selected Developer API result types.
    pub fn with_google_search_types(self, search_types: GeminiGenerateContentSearchTypes) -> Self {
        self.with_hosted_tool(GeminiGenerateContentHostedTool::GoogleSearch(
            GeminiGenerateContentGoogleSearchConfig::SearchTypes { search_types },
        ))
    }

    pub fn with_code_execution(self) -> Self {
        self.with_hosted_tool(GeminiGenerateContentHostedTool::CodeExecution {})
    }

    pub fn with_url_context(self) -> Self {
        self.with_hosted_tool(GeminiGenerateContentHostedTool::UrlContext {})
    }

    pub fn with_hosted_tool(mut self, tool: GeminiGenerateContentHostedTool) -> Self {
        self.hosted_tools.get_or_insert_with(Vec::new).push(tool);
        self
    }

    /// Override default hosted tools with the supplied list, which may be empty.
    pub fn with_hosted_tools(
        mut self,
        tools: impl IntoIterator<Item = GeminiGenerateContentHostedTool>,
    ) -> Self {
        self.hosted_tools = Some(tools.into_iter().collect());
        self
    }

    pub fn with_safety_setting(mut self, setting: GeminiGenerateContentSafetySetting) -> Self {
        self.safety_settings.push(setting);
        self
    }

    pub const fn with_media_resolution(
        mut self,
        resolution: GeminiGenerateContentMediaResolution,
    ) -> Self {
        self.media_resolution = Some(resolution);
        self
    }

    /// Reference a Developer API `cachedContents/{id}` resource via v1beta.
    /// Use [`Self::with_hosted_tools`] with an empty list to clear hosted tool defaults.
    /// Tool-disabled calls omit the reference because a cache may contain tools.
    pub fn with_cached_content(mut self, name: impl Into<String>) -> Self {
        self.cached_content = Some(name.into());
        self
    }

    pub(crate) fn validate_for_platform(&self, vertex: bool) -> Result<(), ProviderOptionError> {
        validate_controls(
            self.top_k,
            self.thinking,
            self.hosted_tools.as_deref().unwrap_or_default(),
            &self.safety_settings,
            self.cached_content.as_deref(),
            vertex,
        )
    }
}

impl fmt::Debug for GeminiGenerateContentOptions {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GeminiGenerateContentOptions")
            .field("service_tier", &self.service_tier)
            .field("store", &self.store)
            .field("top_k", &self.top_k)
            .field("thinking", &self.thinking)
            .field("hosted_tools", &self.hosted_tools)
            .field("safety_settings", &self.safety_settings)
            .field("media_resolution", &self.media_resolution)
            .field("cached_content_present", &self.cached_content.is_some())
            .finish()
    }
}

impl TypedProviderOptions for GeminiGenerateContentOptions {
    const NAMESPACE: &'static str = "google";
    const MODEL_FAMILY: ModelFamily = ModelFamily::Language;
    const API_MODE: Option<&'static str> = Some(GENERATE_CONTENT_API_MODE_ID);

    fn validate(&self) -> Result<(), ProviderOptionError> {
        self.validate_for_platform(false)
    }
}

/// Additional request-level controls for Gemini Generate Content calls.
///
/// Bind these controls through [`siumai_core::CallOptions::with_provider_options_for`].
/// Keeping this struct separate and `#[non_exhaustive]` preserves 0.12.x compatibility
/// for [`GeminiGenerateContentOptions`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
#[non_exhaustive]
pub struct GeminiGenerateContentControls {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_control: Option<GeminiGenerateContentCacheControl>,
}

impl GeminiGenerateContentControls {
    pub const fn new() -> Self {
        Self {
            cache_control: None,
        }
    }

    pub const fn with_cache_control(mut self, control: GeminiGenerateContentCacheControl) -> Self {
        self.cache_control = Some(control);
        self
    }
}

impl TypedProviderOptions for GeminiGenerateContentControls {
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
    Vertex {
        transport: ProviderTransport,
        defaults: Arc<GeminiGenerateContentOptions>,
    },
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
    pub(crate) fn new_vertex(
        transport: ProviderTransport,
        descriptor: ModelDescriptor,
        defaults: Arc<GeminiGenerateContentOptions>,
    ) -> Self {
        Self {
            runtime: GenerateContentRuntime::Vertex {
                transport,
                defaults,
            },
            descriptor,
        }
    }

    fn transport(&self) -> &ProviderTransport {
        match &self.runtime {
            GenerateContentRuntime::Developer(runtime) => &runtime.transport,
            #[cfg(feature = "vertex")]
            GenerateContentRuntime::Vertex { transport, .. } => transport,
        }
    }

    fn options(&self, call: &CallOptions) -> Result<GenerateContentCallOptions, Error> {
        let selection = call.provider_options_for(self).map_err(option_error)?;
        let (defaults, vertex) = match &self.runtime {
            GenerateContentRuntime::Developer(runtime) => {
                (&runtime.generate_content_defaults, false)
            }
            #[cfg(feature = "vertex")]
            GenerateContentRuntime::Vertex { defaults, .. } => (defaults.as_ref(), true),
        };
        merge_options(defaults, &selection, call.tools_disabled(), vertex).map_err(option_error)
    }

    fn plan(
        &self,
        mut request: LanguageRequest,
        options: GenerateContentCallOptions,
        stream: bool,
        tools_disabled: bool,
    ) -> Result<RequestPlan, Error> {
        if tools_disabled {
            request.tools.clear();
            request.tool_choice = None;
        }
        let config = protocol_config(options).with_tools_disabled(tools_disabled);
        let model = self.model_id();
        let scope = self.descriptor.scope();
        let (body, target) = match &self.runtime {
            GenerateContentRuntime::Developer(_) => {
                let body = encode_language_request(&request, model, scope, &config)?;
                let uses_v1beta = body.get("cachedContent").is_some()
                    || body.get("cacheControl").is_some()
                    || has_media_processing(&body);
                let target = generate_content_target(model, stream, uses_v1beta)?;
                (body, target)
            }
            #[cfg(feature = "vertex")]
            GenerateContentRuntime::Vertex { .. } => (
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
            .plan(request, provider_options, false, options.tools_disabled())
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

    fn contextualize_call_error(&self, operation: ModelOperation, error: Error) -> Error {
        self.contextualize(operation, error)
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

    fn structured_output_schema_rules(&self) -> siumai_core::StructuredOutputSchemaRules {
        siumai_core::StructuredOutputSchemaRules::const_as_enum()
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
            .plan(request, provider_options, true, options.tools_disabled())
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

fn generate_content_target(
    model: &ModelId,
    stream: bool,
    cached: bool,
) -> Result<RequestTarget, Error> {
    let encoded = urlencoding::encode(model.as_str());
    let template = match (cached, stream) {
        (false, false) => LEGACY_STABLE_V1_GENERATE_CONTENT_TARGET,
        (false, true) => LEGACY_STABLE_V1_STREAM_GENERATE_CONTENT_TARGET,
        (true, false) => "v1beta/models/{model}:generateContent",
        (true, true) => "v1beta/models/{model}:streamGenerateContent?alt=sse",
    };
    RequestTarget::new(template.replace("{model}", encoded.as_ref())).map_err(request_build_error)
}

fn has_media_processing(body: &Value) -> bool {
    body.get("contents")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|content| content.get("parts").and_then(Value::as_array))
        .flatten()
        .any(|part| part.get("mediaProcessing").is_some())
}

#[derive(Debug, Default)]
pub(crate) struct GenerateContentCallOptions {
    pub(crate) options: GeminiGenerateContentOptions,
    pub(crate) cache_control: Option<GeminiGenerateContentCacheControl>,
}

#[derive(Default, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct GenerateContentOptionsWire {
    #[serde(default)]
    service_tier: Option<GeminiGenerateContentServiceTier>,
    #[serde(default)]
    store: Option<bool>,
    #[serde(default)]
    top_k: Option<u32>,
    #[serde(default)]
    thinking: Option<GeminiGenerateContentThinking>,
    #[serde(default)]
    hosted_tools: Option<Vec<GeminiGenerateContentHostedTool>>,
    #[serde(default)]
    safety_settings: Vec<GeminiGenerateContentSafetySetting>,
    #[serde(default)]
    media_resolution: Option<GeminiGenerateContentMediaResolution>,
    #[serde(default)]
    cached_content: Option<String>,
    #[serde(default)]
    cache_control: Option<GeminiGenerateContentCacheControl>,
}

fn protocol_config(call: GenerateContentCallOptions) -> GenerateContentLanguageConfig {
    let options = call.options;
    let mut config = GenerateContentLanguageConfig::new()
        .with_hosted_tools(options.hosted_tools.unwrap_or_default())
        .with_safety_settings(options.safety_settings);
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
    if let Some(resolution) = options.media_resolution {
        config = config.with_media_resolution(resolution);
    }
    if let Some(name) = options.cached_content {
        config = config.with_cached_content(name);
    }
    if let Some(cache_control) = call.cache_control {
        config = config.with_cache_control(cache_control);
    }
    config
}

fn merge_options(
    defaults: &GeminiGenerateContentOptions,
    selection: &ProviderOptionSelection<'_>,
    tools_disabled: bool,
    vertex: bool,
) -> Result<GenerateContentCallOptions, ProviderOptionError> {
    let mut merged = GenerateContentCallOptions {
        options: defaults.clone(),
        cache_control: None,
    };
    for options in selection.typed() {
        let value = decode_options(options)?;
        if value.options.service_tier.is_some() {
            merged.options.service_tier = value.options.service_tier;
        }
        if value.options.store.is_some() {
            merged.options.store = value.options.store;
        }
        if value.options.top_k.is_some() {
            merged.options.top_k = value.options.top_k;
        }
        if value.options.thinking.is_some() {
            merged.options.thinking = value.options.thinking;
        }
        if value.options.hosted_tools.is_some() {
            merged.options.hosted_tools = value.options.hosted_tools;
        }
        if !value.options.safety_settings.is_empty() {
            merged.options.safety_settings = value.options.safety_settings;
        }
        if value.options.media_resolution.is_some() {
            merged.options.media_resolution = value.options.media_resolution;
        }
        if value.options.cached_content.is_some() {
            merged.options.cached_content = value.options.cached_content;
        }
        if value.cache_control.is_some() {
            merged.cache_control = value.cache_control;
        }
    }
    if crate::options::has_raw_language_options(selection, tools_disabled) {
        return Err(ProviderOptionError::Rejected {
            path: "$".to_string(),
            reason: "Gemini Generate Content only accepts typed provider options".to_string(),
        });
    }
    merged.options.validate_for_platform(vertex)?;
    Ok(merged)
}

fn rejected(path: &str, reason: &str) -> ProviderOptionError {
    ProviderOptionError::Rejected {
        path: path.to_owned(),
        reason: reason.to_owned(),
    }
}

pub(crate) fn validate_controls(
    top_k: Option<u32>,
    thinking: Option<GeminiGenerateContentThinking>,
    hosted_tools: &[GeminiGenerateContentHostedTool],
    safety_settings: &[GeminiGenerateContentSafetySetting],
    cached_content: Option<&str>,
    vertex: bool,
) -> Result<(), ProviderOptionError> {
    if top_k.is_some_and(|value| value > i32::MAX as u32) {
        return Err(rejected(
            "topK",
            "Gemini top-k exceeds the API integer range",
        ));
    }
    if let Some(thinking) = thinking {
        thinking
            .protocol_config()
            .validate()
            .map_err(|error| rejected("thinking", error.message()))?;
    }
    validate_platform_hosted_tools(hosted_tools, vertex)
        .map_err(|error| rejected("hostedTools", error.message()))?;
    validate_safety_settings(safety_settings)
        .map_err(|error| rejected("safetySettings", error.message()))?;
    if vertex
        && safety_settings
            .iter()
            .any(|setting| setting.category == GeminiGenerateContentHarmCategory::CivicIntegrity)
    {
        return Err(rejected(
            "safetySettings",
            "Vertex Gemini retired the CivicIntegrity harm category",
        ));
    }
    if !vertex
        && safety_settings
            .iter()
            .any(|setting| setting.method.is_some())
    {
        return Err(rejected(
            "safetySettings",
            "Safety blocking methods require Vertex Gemini",
        ));
    }
    if let Some(name) = cached_content {
        if vertex && !valid_vertex_cached_content_name(name) {
            return Err(rejected(
                "cachedContent",
                "Vertex cached content must be a valid projects/{project}/locations/{location}/cachedContents/{id} name",
            ));
        }
        if !vertex && !valid_developer_cached_content_name(name) {
            return Err(rejected(
                "cachedContent",
                "Gemini cached content must be a valid cachedContents/{id} name",
            ));
        }
    }
    Ok(())
}

pub(crate) fn validate_platform_hosted_tools(
    tools: &[GeminiGenerateContentHostedTool],
    vertex: bool,
) -> Result<(), Error> {
    use GeminiGenerateContentGoogleSearchConfig::BlockingConfidence;
    use GeminiGenerateContentHostedTool::{CodeExecution, GoogleSearch, UrlContext};

    validate_hosted_tools(tools)?;
    let Some(search) = tools.iter().find_map(|tool| match tool {
        GoogleSearch(config) => Some(config),
        _ => None,
    }) else {
        return Ok(());
    };
    if matches!(search, BlockingConfidence { .. }) && !vertex {
        return Err(Error::invalid_input(
            "Google Search blocking confidence requires Vertex Gemini",
        ));
    }
    if vertex
        && tools
            .iter()
            .any(|tool| matches!(tool, CodeExecution {} | UrlContext {}))
    {
        return Err(Error::unsupported(
            "Vertex v1 Google Search cannot be combined with Code Execution or URL Context",
        ));
    }
    Ok(())
}

fn decode_options(
    options: &ProviderOptions,
) -> Result<GenerateContentCallOptions, ProviderOptionError> {
    let body = Value::Object(options.value().clone());
    #[cfg(feature = "vertex")]
    if options.namespace().as_str() == crate::vertex::VERTEX_GEMINI_PROVIDER_ID {
        return crate::vertex::decode_language_options(body);
    }
    let wire: GenerateContentOptionsWire =
        serde_json::from_value(body).map_err(|_| ProviderOptionError::Rejected {
            path: "google".to_string(),
            reason: "options do not match the Gemini Generate Content language schema".to_string(),
        })?;
    Ok(GenerateContentCallOptions {
        options: GeminiGenerateContentOptions {
            service_tier: wire.service_tier,
            store: wire.store,
            top_k: wire.top_k,
            thinking: wire.thinking,
            hosted_tools: wire.hosted_tools,
            safety_settings: wire.safety_settings,
            media_resolution: wire.media_resolution,
            cached_content: wire.cached_content,
        },
        cache_control: wire.cache_control,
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
    use crate::request_target;
    use futures::StreamExt;
    use serde_json::json;
    use siumai_core::{
        CallOptions, ContentPart, LanguageModel, LanguageStreamEvent, Message, ReplayDomain,
        ReplayDomainId, StreamTerminal,
    };
    use siumai_transport::EndpointConfig;
    use wiremock::matchers::{body_json, body_string_contains, header, method};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use super::*;
    use crate::{GeminiCredential, GeminiProvider, GeminiProviderBuilder};

    fn provider_builder(base_url: String) -> GeminiProviderBuilder {
        GeminiProvider::builder(GeminiCredential::api_key("test-key"))
            .with_endpoint(EndpointConfig::local_explicit(base_url).unwrap())
            .with_replay_domain(ReplayDomain::custom(
                ReplayDomainId::new("gemini-generate-content-test").unwrap(),
            ))
    }

    fn provider(base_url: String) -> GeminiProvider {
        provider_builder(base_url).build().unwrap()
    }

    #[tokio::test]
    async fn generate_and_stream_replay_each_image_with_its_original_signature() {
        let server = MockServer::start().await;
        let model = provider(server.uri())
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
        Mock::given(method("POST"))
            .and(request_target(
                "/v1/models/gemini-3.6-flash:generateContent",
            ))
            .and(body_json(json!({"contents": [user_turn]})))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "application/json")
                    .set_body_bytes(native.to_string()),
            )
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(request_target(
                "/v1/models/gemini-3.6-flash:streamGenerateContent?alt=sse",
            ))
            .and(body_json(json!({"contents": [user_turn]})))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_bytes(format!("data: {native}\n\n")),
            )
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(request_target("/v1/models/gemini-3.6-flash:generateContent"))
            .and(body_json(json!({
                "contents": [user_turn, model_turn, {"role": "user", "parts": [{"text": "continue"}]}]
            })))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "application/json")
                    .set_body_bytes(json!({"candidates": [{
                "content": {"role": "model", "parts": [{"text": "ok"}]}, "finishReason": "STOP"
            }]}).to_string()),
            )
            .expect(2)
            .mount(&server)
            .await;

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
        server.verify().await;
    }

    #[tokio::test]
    async fn generate_content_omits_tools_and_choice_when_disabled() {
        use siumai_core::{ToolChoice, ToolSpec};

        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(request_target(
                "/v1/models/gemini-3.6-flash:generateContent",
            ))
            .and(body_json(json!({
                "contents": [{"role": "user", "parts": [{"text": "hello"}]}],
                "serviceTier": "priority"
            })))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "application/json")
                    .set_body_bytes(
                        json!({
                            "responseId": "generate-no-tools",
                            "candidates": [{
                                "index": 0,
                                "content": {"role": "model", "parts": [{"text": "ok"}]},
                                "finishReason": "STOP"
                            }]
                        })
                        .to_string(),
                    ),
            )
            .expect(1)
            .mount(&server)
            .await;
        let provider = provider_builder(server.uri())
            .with_generate_content_defaults(
                GeminiGenerateContentOptions::new()
                    .with_google_search()
                    .with_code_execution(),
            )
            .build()
            .unwrap();
        let model = provider.generate_content("gemini-3.6-flash").unwrap();
        assert!(model.supports_tool_suppression());
        let options = GeminiGenerateContentOptions::new()
            .with_service_tier(GeminiGenerateContentServiceTier::Priority)
            .with_url_context()
            .with_hosted_tool(GeminiGenerateContentHostedTool::GoogleMaps {
                enable_widget: None,
            })
            .with_cached_content("cachedContents/contains-tools");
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
        server.verify().await;
    }

    #[tokio::test]
    async fn developer_defaults_and_call_options_reach_the_v1_wire() {
        use siumai_core::ToolSpec;
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(request_target("/v1/models/future-model:generateContent"))
            .and(body_json(json!({
                "contents":[{"role":"user","parts":[{"text":"hello"}]}],
                "tools":[{"functionDeclarations":[{"name":"local","parametersJsonSchema":{"type":"object"}}]},{"googleSearch":{"searchTypes":{"webSearch":{},"imageSearch":{}}}}],
                "toolConfig":{"includeServerSideToolInvocations":true},
                "generationConfig":{"topK":20,"mediaResolution":"MEDIA_RESOLUTION_MEDIUM"},
                "safetySettings":[{"category":"HARM_CATEGORY_HARASSMENT","threshold":"BLOCK_ONLY_HIGH"}]
            })))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_bytes(r#"{"candidates":[{"finishReason":"STOP","content":{"parts":[{"text":"ok"}]}}]}"#),
            )
            .expect(1)
            .mount(&server)
            .await;
        let provider = provider_builder(server.uri())
            .with_generate_content_defaults(
                GeminiGenerateContentOptions::new()
                    .with_code_execution()
                    .with_top_k(20),
            )
            .build()
            .unwrap();
        let model = provider.generate_content("future-model").unwrap();
        let options = GeminiGenerateContentOptions::new()
            .with_google_search_types(GeminiGenerateContentSearchTypes::WebAndImage)
            .with_safety_setting(GeminiGenerateContentSafetySetting::new(
                GeminiGenerateContentHarmCategory::Harassment,
                GeminiGenerateContentHarmBlockThreshold::BlockOnlyHigh,
            ))
            .with_media_resolution(GeminiGenerateContentMediaResolution::Medium);
        let call = CallOptions::default()
            .with_provider_options_for(&model, &options)
            .unwrap();
        let request = LanguageRequest::new(vec![Message::user("hello")])
            .with_tools([ToolSpec::new("local", None, json!({"type":"object"})).unwrap()]);
        assert_eq!(
            model
                .generate(request, call)
                .await
                .unwrap()
                .output_text()
                .as_deref(),
            Some("ok")
        );
        server.verify().await;
    }

    #[tokio::test]
    async fn developer_cache_references_use_v1beta_after_clearing_default_tools() {
        let server = MockServer::start().await;
        let body = json!({"contents":[{"role":"user","parts":[{"text":"question"}]}],"cachedContent":"cachedContents/example"});
        let native = json!({"candidates":[{"index":0,"finishReason":"STOP","content":{"parts":[{"text":"answer"}]}}],"usageMetadata":{"cachedContentTokenCount":12}});
        Mock::given(method("POST"))
            .and(request_target(
                "/v1beta/models/future-model:generateContent",
            ))
            .and(body_json(body.clone()))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(native.to_string()))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(request_target(
                "/v1beta/models/future-model:streamGenerateContent?alt=sse",
            ))
            .and(body_json(body))
            .respond_with(ResponseTemplate::new(200).set_body_bytes(format!("data: {native}\n\n")))
            .expect(1)
            .mount(&server)
            .await;
        let model = provider_builder(server.uri())
            .with_generate_content_defaults(
                GeminiGenerateContentOptions::new().with_google_search(),
            )
            .build()
            .unwrap()
            .generate_content("future-model")
            .unwrap();
        let options =
            GeminiGenerateContentOptions::new().with_cached_content("cachedContents/example");
        let request = LanguageRequest::new(vec![Message::user("question")]);
        let inherited = CallOptions::default()
            .with_provider_options_for(&model, &options)
            .unwrap();
        let error = model
            .generate(request.clone(), inherited)
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
        assert!(
            error
                .message()
                .contains("cached content cannot be combined")
        );

        let call = CallOptions::default()
            .with_provider_options_for(&model, &options.with_hosted_tools([]))
            .unwrap();
        let response = model.generate(request.clone(), call.clone()).await.unwrap();
        assert_eq!(
            response.usage().cache_read_tokens,
            siumai_core::UsageValue::Known(12)
        );
        let events = model
            .stream(request, call)
            .await
            .unwrap()
            .collect::<Vec<_>>()
            .await;
        assert!(
            matches!(events.last().and_then(LanguageStreamEvent::terminal), Some(StreamTerminal::Completed { response: streamed }) if streamed.as_ref() == &response)
        );
        server.verify().await;
    }

    #[test]
    fn developer_typed_validation_rejects_invalid_controls_and_redacts_cache_reference() {
        let setting = GeminiGenerateContentSafetySetting::new(
            GeminiGenerateContentHarmCategory::HateSpeech,
            GeminiGenerateContentHarmBlockThreshold::Off,
        );
        for (options, field) in [
            (
                GeminiGenerateContentOptions::new()
                    .with_google_search()
                    .with_google_search(),
                "hostedTools",
            ),
            (
                GeminiGenerateContentOptions::new().with_hosted_tool(
                    GeminiGenerateContentHostedTool::GoogleSearch(
                        GeminiGenerateContentGoogleSearchConfig::BlockingConfidence {
                            blocking_confidence:
                                GeminiGenerateContentPhishBlockThreshold::BlockHighAndAbove,
                        },
                    ),
                ),
                "hostedTools",
            ),
            (
                GeminiGenerateContentOptions::new()
                    .with_safety_setting(setting)
                    .with_safety_setting(setting),
                "safetySettings",
            ),
            (
                GeminiGenerateContentOptions::new().with_safety_setting(
                    setting.with_method(GeminiGenerateContentHarmBlockMethod::Severity),
                ),
                "safetySettings",
            ),
            (
                GeminiGenerateContentOptions::new()
                    .with_thinking(GeminiGenerateContentThinking::new().with_budget(-2)),
                "thinking",
            ),
            (
                GeminiGenerateContentOptions::new().with_top_k(u32::MAX),
                "topK",
            ),
            (
                GeminiGenerateContentOptions::new().with_cached_content(
                    "projects/my-project/locations/global/cachedContents/sentinel",
                ),
                "cachedContent",
            ),
            (
                GeminiGenerateContentOptions::new()
                    .with_cached_content("cachedContents/sentinel%2Fbad"),
                "cachedContent",
            ),
        ] {
            let error = ProviderOptions::typed(&options).unwrap_err();
            assert!(matches!(&error, ProviderOptionError::Rejected { path, .. } if path == field));
            assert!(!format!("{error:?} {options:?}").contains("sentinel"));
        }
    }

    #[tokio::test]
    async fn explicit_mode_uses_stable_v1_direct_and_stream_targets() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(request_target(
                "/v1/models/gemini-3.6-flash:generateContent",
            ))
            .and(header("x-goog-api-key", "test-key"))
            .and(header("accept", "application/json"))
            .and(body_string_contains(r#""serviceTier":"priority""#))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "application/json")
                    .set_body_bytes(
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
                    ),
            )
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(request_target(
                "/v1/models/gemini-3.6-flash:streamGenerateContent?alt=sse",
            ))
            .and(header("accept", "text/event-stream"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_bytes(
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
                    ),
            )
            .expect(1)
            .mount(&server)
            .await;
        let provider = provider(server.uri());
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
        server.verify().await;
    }

    #[tokio::test]
    async fn cache_control_and_video_media_processing_route_to_v1beta() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(request_target(
                "/v1beta/models/gemini-helium:generateContent",
            ))
            .and(body_json(json!({
                "contents": [{
                    "role": "user",
                    "parts": [
                        {
                            "fileData": {
                                "mimeType": "video/mp4",
                                "fileUri": "https://example.com/clip.mp4"
                            },
                            "mediaProcessing": "AUTO"
                        },
                        {"text": "Describe the clip"}
                    ]
                }],
                "cacheControl": {"mode": "OFF"}
            })))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "application/json")
                    .set_body_bytes(
                        json!({
                            "candidates": [{
                                "content": {"role": "model", "parts": [{"text": "done"}]},
                                "finishReason": "STOP"
                            }]
                        })
                        .to_string(),
                    ),
            )
            .expect(1)
            .mount(&server)
            .await;

        let model = provider(server.uri())
            .generate_content(crate::GEMINI_HELIUM)
            .unwrap();
        let controls = GeminiGenerateContentControls::new()
            .with_cache_control(GeminiGenerateContentCacheControl::off());
        let call = CallOptions::default()
            .with_provider_options_for(&model, &controls)
            .unwrap();
        let video = siumai_core::MessagePart::from(ContentPart::Media(siumai_core::MediaPart {
            media_type: "video/mp4".to_string(),
            data: siumai_core::MediaData::Url("https://example.com/clip.mp4".to_string()),
            name: None,
        }))
        .with_provider_annotation(&GeminiGenerateContentMediaProcessing::auto())
        .unwrap();
        let request = LanguageRequest::new(vec![Message::new(
            siumai_core::MessageRole::User,
            [video, siumai_core::MessagePart::text("Describe the clip")],
        )]);
        let response = model.generate(request, call).await.unwrap();
        assert_eq!(response.output_text().as_deref(), Some("done"));

        // Non-video parts must reject mediaProcessing before transport.
        let invalid_text = siumai_core::MessagePart::text("not video")
            .with_provider_annotation(&GeminiGenerateContentMediaProcessing::agentic())
            .unwrap();
        let error = model
            .generate(
                LanguageRequest::new(vec![Message::new(
                    siumai_core::MessageRole::User,
                    [invalid_text],
                )]),
                CallOptions::default(),
            )
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
        server.verify().await;
    }
}
