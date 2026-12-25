//! Native v2 Chat options. See <https://docs.cohere.com/v2/reference/chat>.

use std::{collections::BTreeMap, fmt};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use siumai_core::{
    LanguageResponse, MessageAnnotationTarget, ModelFamily, ProviderAnnotationError,
    ProviderOptionError, TypedProviderAnnotation, TypedProviderOptions,
};

use super::super::chat_limits::{validate_output_schema, validate_tool_plan};

/// Native thinking configuration. An omitted budget leaves the limit to Cohere.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase", deny_unknown_fields)]
pub enum CohereThinking {
    Enabled {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        token_budget: Option<u32>,
    },
    Disabled,
}

/// The safety instruction selected for a supported Cohere model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum CohereSafetyMode {
    Contextual,
    Strict,
    Off,
}

/// Citation generation mode for Cohere v2 Chat document grounding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
#[non_exhaustive]
pub enum CohereCitationMode {
    Enabled,
    Disabled,
    Fast,
    Accurate,
    Off,
}

/// Options controlling how Cohere generates citations for grounded responses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CohereCitationOptions {
    pub mode: CohereCitationMode,
}

impl CohereCitationOptions {
    pub const fn new(mode: CohereCitationMode) -> Self {
        Self { mode }
    }
}

/// A document that the model can use as grounding context.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[serde(untagged, deny_unknown_fields)]
pub enum CohereDocument {
    Text(String),
    Data {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        data: BTreeMap<String, Value>,
    },
}

impl fmt::Debug for CohereDocument {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("CohereDocument(<redacted>)")
    }
}

/// Native response format. JSON mode without a schema still requires a prompt
/// asking the model to produce JSON. JSON mode cannot be combined with documents
/// or tool declarations.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum CohereResponseFormat {
    Text,
    JsonObject {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        json_schema: Option<Value>,
    },
}

impl fmt::Debug for CohereResponseFormat {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Text => formatter.write_str("Text"),
            Self::JsonObject { json_schema } => formatter
                .debug_struct("JsonObject")
                .field("has_schema", &json_schema.is_some())
                .finish(),
        }
    }
}

/// Typed options for one native v2 Chat call.
///
/// Bind these options using [`siumai_core::CallOptions::with_provider_options_for`].
/// All fields preserve omission. Set `thinking` for an explicit thinking budget;
/// portable reasoning effort only selects the enabled/disabled state.
#[derive(Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase", deny_unknown_fields)]
pub struct CohereChatOptions {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thinking: Option<CohereThinking>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub k: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none", alias = "frequency_penalty")]
    pub frequency_penalty: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none", alias = "presence_penalty")]
    pub presence_penalty: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none", alias = "safety_mode")]
    pub safety_mode: Option<CohereSafetyMode>,
    #[serde(skip_serializing_if = "Option::is_none", alias = "citation_options")]
    pub citation_options: Option<CohereCitationOptions>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub documents: Option<Vec<CohereDocument>>,
    #[serde(skip_serializing_if = "Option::is_none", alias = "response_format")]
    pub response_format: Option<CohereResponseFormat>,
    /// Experimental schema-constrained tool calling.
    #[serde(skip_serializing_if = "Option::is_none", alias = "strict_tools")]
    pub strict_tools: Option<bool>,
    /// Include token log probabilities in Cohere response metadata.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<bool>,
    /// Request processing priority between `0` (highest) and `999`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub priority: Option<u32>,
}

impl fmt::Debug for CohereChatOptions {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CohereChatOptions")
            .field("thinking", &self.thinking)
            .field("k", &self.k)
            .field("frequency_penalty", &self.frequency_penalty)
            .field("presence_penalty", &self.presence_penalty)
            .field("safety_mode", &self.safety_mode)
            .field("citation_options", &self.citation_options)
            .field("document_count", &self.documents.as_ref().map(Vec::len))
            .field("response_format", &self.response_format)
            .field("strict_tools", &self.strict_tools)
            .field("logprobs", &self.logprobs)
            .field("priority", &self.priority)
            .finish()
    }
}

impl CohereChatOptions {
    pub fn new() -> Self {
        Self::default()
    }

    pub const fn with_thinking(mut self, thinking: CohereThinking) -> Self {
        self.thinking = Some(thinking);
        self
    }

    pub const fn with_k(mut self, k: u32) -> Self {
        self.k = Some(k);
        self
    }

    pub const fn with_frequency_penalty(mut self, value: f64) -> Self {
        self.frequency_penalty = Some(value);
        self
    }

    pub const fn with_presence_penalty(mut self, value: f64) -> Self {
        self.presence_penalty = Some(value);
        self
    }

    pub const fn with_safety_mode(mut self, value: CohereSafetyMode) -> Self {
        self.safety_mode = Some(value);
        self
    }

    pub const fn with_citation_options(mut self, value: CohereCitationOptions) -> Self {
        self.citation_options = Some(value);
        self
    }

    pub const fn with_citation_mode(mut self, mode: CohereCitationMode) -> Self {
        self.citation_options = Some(CohereCitationOptions::new(mode));
        self
    }

    pub fn with_documents(mut self, documents: Vec<CohereDocument>) -> Self {
        self.documents = Some(documents);
        self
    }

    pub fn with_response_format(mut self, format: CohereResponseFormat) -> Self {
        self.response_format = Some(format);
        self
    }

    pub const fn with_strict_tools(mut self, value: bool) -> Self {
        self.strict_tools = Some(value);
        self
    }

    pub const fn with_logprobs(mut self, enabled: bool) -> Self {
        self.logprobs = Some(enabled);
        self
    }

    pub const fn with_priority(mut self, priority: u32) -> Self {
        self.priority = Some(priority);
        self
    }
}

impl TypedProviderOptions for CohereChatOptions {
    const NAMESPACE: &'static str = "cohere";
    const MODEL_FAMILY: ModelFamily = ModelFamily::Language;
    const API_MODE: Option<&'static str> = Some(super::super::profile::CHAT_API_MODE_ID);

    fn validate(&self) -> Result<(), ProviderOptionError> {
        if let Some(CohereThinking::Enabled {
            token_budget: Some(0),
        }) = self.thinking
        {
            return Err(rejected("thinking.token_budget", "must be positive"));
        }
        if self.k.is_some_and(|value| value > 500) {
            return Err(rejected("k", "must be between 0 and 500"));
        }
        for (path, value) in [
            ("frequencyPenalty", self.frequency_penalty),
            ("presencePenalty", self.presence_penalty),
        ] {
            if value.is_some_and(|value| !(0.0..=1.0).contains(&value)) {
                return Err(rejected(path, "must be between 0 and 1"));
            }
        }
        if self.priority.is_some_and(|priority| priority > 999) {
            return Err(rejected("priority", "must be between 0 and 999"));
        }
        if let Some(CohereResponseFormat::JsonObject {
            json_schema: Some(schema),
        }) = &self.response_format
        {
            validate_output_schema(schema)
                .map_err(|reason| rejected("responseFormat.json_schema", reason))?;
        }
        Ok(())
    }
}

fn rejected(path: &str, reason: &str) -> ProviderOptionError {
    ProviderOptionError::Rejected {
        path: path.to_owned(),
        reason: reason.to_owned(),
    }
}

/// Cohere's native assistant `tool_plan`, distinct from `thinking` content.
///
/// Use this annotation on an assistant message to retain an explicit tool plan
/// in conversation history with the tool calls it describes. Generated plans are also available through
/// [`Self::from_response`] and are streamed as reasoning deltas.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CohereToolPlan {
    pub tool_plan: String,
}

impl CohereToolPlan {
    pub fn new(plan: impl Into<String>) -> Self {
        Self {
            tool_plan: plan.into(),
        }
    }

    /// Recover the native plan from a Cohere Chat response for explicit replay.
    pub fn from_response(response: &LanguageResponse) -> Option<Self> {
        response
            .provider_metadata()
            .get("cohere")?
            .get("tool_plan")?
            .as_str()
            .map(Self::new)
    }
}

impl fmt::Debug for CohereToolPlan {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CohereToolPlan")
            .field("utf8_bytes", &self.tool_plan.len())
            .finish()
    }
}

impl TypedProviderAnnotation for CohereToolPlan {
    type Target = MessageAnnotationTarget;

    const NAMESPACE: &'static str = "cohere";
    const API_MODE: Option<&'static str> = Some(super::super::profile::CHAT_API_MODE_ID);

    fn validate(&self) -> Result<(), ProviderAnnotationError> {
        validate_tool_plan(self.tool_plan.len()).map_err(|reason| {
            ProviderAnnotationError::Rejected {
                path: "tool_plan".to_owned(),
                reason: reason.to_owned(),
            }
        })
    }
}
