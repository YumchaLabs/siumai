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

use crate::{
    GEMINI_GENERATE_CONTENT_API_MODE_ID, GeminiGenerateContentOptions,
    GeminiGenerateContentThinking,
};

use super::{endpoint::model_target, profile::VERTEX_GEMINI_PROVIDER_ID};

/// Vertex-specific options for the Generate Content language model.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct VertexGeminiGenerateContentOptions {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking: Option<GeminiGenerateContentThinking>,
}

impl VertexGeminiGenerateContentOptions {
    pub const fn new() -> Self {
        Self {
            top_k: None,
            thinking: None,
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
}

impl TypedProviderOptions for VertexGeminiGenerateContentOptions {
    const NAMESPACE: &'static str = VERTEX_GEMINI_PROVIDER_ID;
    const MODEL_FAMILY: ModelFamily = ModelFamily::Language;
    const API_MODE: Option<&'static str> = Some(GEMINI_GENERATE_CONTENT_API_MODE_ID);

    fn validate(&self) -> Result<(), ProviderOptionError> {
        if let Some(thinking) = self.thinking {
            thinking.protocol_config().validate().map_err(|error| {
                ProviderOptionError::Rejected {
                    path: "thinking".to_owned(),
                    reason: error.message().to_owned(),
                }
            })?;
        }
        Ok(())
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
    Ok(GeminiGenerateContentOptions {
        top_k: options.top_k,
        thinking: options.thinking,
        ..GeminiGenerateContentOptions::default()
    })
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
    if let Some(tools) = body.get_mut("tools").and_then(Value::as_array_mut) {
        for tool in tools {
            if let Some(declarations) = tool
                .get_mut("functionDeclarations")
                .and_then(Value::as_array_mut)
            {
                for declaration in declarations.iter_mut().filter_map(Value::as_object_mut) {
                    if let Some(schema) = declaration.remove("parameters") {
                        declaration.insert("parametersJsonSchema".to_owned(), schema);
                    }
                }
            }
        }
    }
    Ok(body)
}
