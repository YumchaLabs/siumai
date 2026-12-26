use std::fmt;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use siumai_core::{ModelFamily, ProviderOptionError, ReasoningEffort, TypedProviderOptions};

use super::super::chat::{invalid_option, valid_option_text};
use super::agent::AGENT_API_MODE_ID;

const MAX_AGENT_TOOLS: usize = 32;
const MAX_AGENT_MODELS: usize = 16;
const MAX_AGENT_SKILLS: usize = 16;
const MAX_AGENT_TOOLS_BYTES: usize = 32 * 1024;
const MAX_AGENT_SKILLS_BYTES: usize = 32 * 1024;

/// Reasoning configuration for Perplexity Agent API (`/v1/agent`).
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PerplexityAgentReasoning {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub effort: Option<ReasoningEffort>,
}

/// Per-call options for the Perplexity Agent API (`POST /v1/agent`).
///
/// Bind these to a model handle with `CallOptions::with_provider_options_for`.
#[derive(Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PerplexityAgentOptions {
    /// Top-level Agent API instructions.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub instructions: Option<String>,
    /// Native Agent API tools (for example `{"type":"web_search"}` or `{"type":"fetch_url"}`).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<Value>,
    /// Fallback model list for Agent API routing.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub models: Vec<String>,
    /// Maximum number of agentic steps.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_steps: Option<u32>,
    /// Maximum number of native tool calls.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_tool_calls: Option<u32>,
    /// Continue a conversation from an earlier Agent API response ID.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub previous_response_id: Option<String>,
    /// Allow later retrieval of the response.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub store: Option<bool>,
    /// Preferred response language as an ISO 639-1 language code.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub language_preference: Option<String>,
    /// Agent API reasoning configuration.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<PerplexityAgentReasoning>,
    /// Agent API skill descriptors (`builtin` or `inline`).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub skills: Vec<Value>,
}

impl fmt::Debug for PerplexityAgentOptions {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PerplexityAgentOptions")
            .field("has_instructions", &self.instructions.is_some())
            .field("native_tools", &self.tools.len())
            .field("models", &self.models.len())
            .field("max_steps", &self.max_steps)
            .field("max_tool_calls", &self.max_tool_calls)
            .field("store", &self.store)
            .field("reasoning", &self.reasoning)
            .field("skills", &self.skills.len())
            .finish_non_exhaustive()
    }
}

impl TypedProviderOptions for PerplexityAgentOptions {
    const NAMESPACE: &'static str = "perplexity";
    const MODEL_FAMILY: ModelFamily = ModelFamily::Language;
    const API_MODE: Option<&'static str> = Some(AGENT_API_MODE_ID);

    fn validate(&self) -> Result<(), ProviderOptionError> {
        if self.max_steps == Some(0) {
            return Err(invalid_option("max_steps", "max_steps must be at least 1"));
        }
        if self.models.len() > MAX_AGENT_MODELS {
            return Err(invalid_option(
                "models",
                "at most 16 fallback models are supported",
            ));
        }
        if self
            .models
            .iter()
            .any(|model| model.len() > 256 || !valid_option_text(model))
        {
            return Err(invalid_option(
                "models",
                "model identifiers must be bounded nonempty strings without control characters",
            ));
        }
        if self
            .previous_response_id
            .as_deref()
            .is_some_and(|id| id.len() > 256 || !valid_option_text(id))
        {
            return Err(invalid_option(
                "previous_response_id",
                "expected a bounded nonempty response identifier",
            ));
        }
        if self.language_preference.as_deref().is_some_and(|lang| {
            lang.is_empty()
                || lang.len() > 32
                || !lang
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-')
        }) {
            return Err(invalid_option(
                "language_preference",
                "expected a bounded ASCII language tag",
            ));
        }
        if let Some(reasoning) = self.reasoning {
            validate_agent_effort(reasoning.effort)?;
        }
        validate_json_object_list(&self.tools, "tools", MAX_AGENT_TOOLS, MAX_AGENT_TOOLS_BYTES)?;
        validate_json_object_list(
            &self.skills,
            "skills",
            MAX_AGENT_SKILLS,
            MAX_AGENT_SKILLS_BYTES,
        )?;
        Ok(())
    }
}

pub(super) fn validate_agent_effort(
    effort: Option<ReasoningEffort>,
) -> Result<(), ProviderOptionError> {
    if effort.is_some_and(|effort| {
        !matches!(
            effort,
            ReasoningEffort::Minimal
                | ReasoningEffort::Low
                | ReasoningEffort::Medium
                | ReasoningEffort::High
                | ReasoningEffort::XHigh
        )
    }) {
        return Err(invalid_option(
            "reasoning.effort",
            "expected minimal, low, medium, high, or xhigh",
        ));
    }
    Ok(())
}

fn validate_json_object_list(
    items: &[Value],
    path: &'static str,
    max_items: usize,
    max_bytes: usize,
) -> Result<(), ProviderOptionError> {
    if items.len() > max_items {
        return Err(invalid_option(path, "list exceeds its maximum entry limit"));
    }
    let mut total_bytes = 0usize;
    for item in items {
        let Some(object) = item.as_object() else {
            return Err(invalid_option(path, "each entry must be a JSON object"));
        };
        let has_type = object
            .get("type")
            .and_then(Value::as_str)
            .is_some_and(valid_option_text);
        if !has_type {
            return Err(invalid_option(
                path,
                "each entry must declare a nonempty string `type`",
            ));
        }
        let encoded = serde_json::to_vec(item)
            .map_err(|_| invalid_option(path, "entry could not be serialized"))?;
        total_bytes = total_bytes.saturating_add(encoded.len());
        if total_bytes > max_bytes {
            return Err(invalid_option(path, "entries exceed the total byte limit"));
        }
    }
    Ok(())
}
