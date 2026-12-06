use std::fmt;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use siumai_core::{
    Error, ErrorKind, LanguageRequest, ModelFamily, ModelId, ProviderOptionError, ProviderScope,
    ReasoningEffort, TypedProviderOptions,
};
use siumai_protocol_gemini::generate_content::{
    GenerateContentLanguageConfig, encode_language_request,
};
use siumai_transport::{RequestBuildError, RequestTarget};

use crate::generate_content::validate_controls;
use crate::{
    GEMINI_GENERATE_CONTENT_API_MODE_ID, GeminiGenerateContentGoogleSearchConfig,
    GeminiGenerateContentHostedTool, GeminiGenerateContentMediaResolution,
    GeminiGenerateContentOptions, GeminiGenerateContentPhishBlockThreshold,
    GeminiGenerateContentSafetySetting, GeminiGenerateContentSearchTypes,
    GeminiGenerateContentThinking,
};

use super::{endpoint::model_target, profile::VERTEX_GEMINI_PROVIDER_ID};

/// Vertex-specific options for the Generate Content language model.
#[derive(Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct VertexGeminiGenerateContentOptions {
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

impl VertexGeminiGenerateContentOptions {
    pub const fn new() -> Self {
        Self {
            top_k: None,
            thinking: None,
            hosted_tools: None,
            safety_settings: Vec::new(),
            media_resolution: None,
            cached_content: None,
        }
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

    /// Enable Google Search with the selected result types on Vertex v1.
    pub fn with_google_search_types(self, search_types: GeminiGenerateContentSearchTypes) -> Self {
        self.with_hosted_tool(GeminiGenerateContentHostedTool::GoogleSearch(
            GeminiGenerateContentGoogleSearchConfig::SearchTypes { search_types },
        ))
    }

    /// Enable Vertex Google Search with a minimum confidence for blocking risky links.
    pub fn with_google_search_blocking_confidence(
        self,
        blocking_confidence: GeminiGenerateContentPhishBlockThreshold,
    ) -> Self {
        self.with_hosted_tool(GeminiGenerateContentHostedTool::GoogleSearch(
            GeminiGenerateContentGoogleSearchConfig::BlockingConfidence {
                blocking_confidence,
            },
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

    /// Reference a Vertex `projects/{project}/locations/{location}/cachedContents/{id}` resource.
    /// Use [`Self::with_hosted_tools`] with an empty list to clear hosted tool defaults.
    /// Tool-disabled calls omit the reference because a cache may contain tools.
    pub fn with_cached_content(mut self, name: impl Into<String>) -> Self {
        self.cached_content = Some(name.into());
        self
    }

    pub(crate) fn into_shared(self) -> GeminiGenerateContentOptions {
        GeminiGenerateContentOptions {
            top_k: self.top_k,
            thinking: self.thinking,
            hosted_tools: self.hosted_tools,
            safety_settings: self.safety_settings,
            media_resolution: self.media_resolution,
            cached_content: self.cached_content,
            ..GeminiGenerateContentOptions::default()
        }
    }
}

impl fmt::Debug for VertexGeminiGenerateContentOptions {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("VertexGeminiGenerateContentOptions")
            .field("top_k", &self.top_k)
            .field("thinking", &self.thinking)
            .field("hosted_tools", &self.hosted_tools)
            .field("safety_settings", &self.safety_settings)
            .field("media_resolution", &self.media_resolution)
            .field("cached_content_present", &self.cached_content.is_some())
            .finish()
    }
}

impl TypedProviderOptions for VertexGeminiGenerateContentOptions {
    const NAMESPACE: &'static str = VERTEX_GEMINI_PROVIDER_ID;
    const MODEL_FAMILY: ModelFamily = ModelFamily::Language;
    const API_MODE: Option<&'static str> = Some(GEMINI_GENERATE_CONTENT_API_MODE_ID);

    fn validate(&self) -> Result<(), ProviderOptionError> {
        validate_controls(
            self.top_k,
            self.thinking,
            self.hosted_tools.as_deref().unwrap_or_default(),
            &self.safety_settings,
            self.cached_content.as_deref(),
            true,
        )
    }
}

pub(crate) fn decode_language_options(
    body: Value,
) -> Result<GeminiGenerateContentOptions, ProviderOptionError> {
    let options: VertexGeminiGenerateContentOptions =
        serde_json::from_value(body).map_err(|_| ProviderOptionError::Rejected {
            path: VERTEX_GEMINI_PROVIDER_ID.to_owned(),
            reason: "options do not match the Vertex Generate Content language schema".to_owned(),
        })?;
    options.validate()?;
    Ok(options.into_shared())
}

pub(crate) fn language_target(
    model: &ModelId,
    stream: bool,
) -> Result<RequestTarget, RequestBuildError> {
    let action = if stream {
        "streamGenerateContent?alt=sse"
    } else {
        "generateContent"
    };
    model_target(model, action)
}

/// Project the shared, validated Generate Content request onto the Vertex v1
/// schema, including its additional thinking level and repeated output format.
pub(crate) fn encode_vertex_language_request(
    mut request: LanguageRequest,
    model: &ModelId,
    scope: &ProviderScope,
    config: &GenerateContentLanguageConfig,
) -> Result<Value, Error> {
    if !request.tools.is_empty()
        && config
            .hosted_tools()
            .iter()
            .any(|tool| matches!(tool, GeminiGenerateContentHostedTool::GoogleSearch(_)))
    {
        return Err(Error::unsupported(
            "Vertex v1 Google Search cannot be combined with function declarations",
        ));
    }
    if request.tools.iter().any(|tool| {
        let name = tool.name().as_bytes();
        name.len() > 64
            || !name
                .first()
                .is_some_and(|byte| byte.is_ascii_alphabetic() || *byte == b'_')
    }) {
        return Err(Error::invalid_input(
            "Vertex function names must start with a letter or underscore and be at most 64 characters",
        ));
    }
    let xhigh = request.generation.reasoning == Some(ReasoningEffort::XHigh);
    if xhigh {
        request.generation.reasoning = Some(ReasoningEffort::High);
    }
    let mut body = encode_language_request(&request, model, scope, config)?;
    if xhigh {
        let level = body
            .pointer_mut("/generationConfig/thinkingConfig/thinkingLevel")
            .ok_or_else(|| {
                Error::new(ErrorKind::Internal, "Gemini encoder omitted thinking level")
            })?;
        *level = Value::String("XHIGH".to_owned());
    }
    if let Some(format) = body.pointer_mut("/generationConfig/responseFormat") {
        *format = Value::Array(vec![format.take()]);
    }
    Ok(body)
}
