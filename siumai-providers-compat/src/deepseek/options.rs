//! DeepSeek-owned language-model options.

use std::fmt;

use serde::{Deserialize, Serialize};
use siumai_core::{ModelFamily, ProviderOptionError, TypedProviderOptions};
use siumai_protocol_anthropic::messages::API_MODE_ID as MESSAGES_API_MODE_ID;
pub use siumai_protocol_anthropic::messages::OutputEffort as DeepSeekMessagesEffort;
use siumai_protocol_openai::chat_completions::API_MODE_ID as CHAT_API_MODE_ID;
use siumai_protocol_openai::responses::API_MODE_ID as RESPONSES_API_MODE_ID;

use crate::internal::language_codec::{
    blank_or_control, rejected, validate_top_logprobs, validate_user,
};

/// DeepSeek thinking mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DeepSeekThinkingType {
    Enabled,
    Disabled,
}

/// DeepSeek `thinking` request object.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeepSeekThinkingConfig {
    #[serde(rename = "type")]
    pub kind: DeepSeekThinkingType,
}

impl DeepSeekThinkingConfig {
    pub const fn enabled() -> Self {
        Self {
            kind: DeepSeekThinkingType::Enabled,
        }
    }

    pub const fn disabled() -> Self {
        Self {
            kind: DeepSeekThinkingType::Disabled,
        }
    }
}

/// DeepSeek reasoning effort.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[non_exhaustive]
pub enum DeepSeekReasoningEffort {
    None,
    Low,
    High,
    Max,
}

impl DeepSeekReasoningEffort {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Low => "low",
            Self::High => "high",
            Self::Max => "max",
        }
    }
}

/// Provider-owned options for DeepSeek Chat Completions.
#[derive(Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub struct DeepSeekChatOptions {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thinking: Option<DeepSeekThinkingConfig>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<DeepSeekReasoningEffort>,
    /// Request DeepSeek's beta-only strict function-tool declaration.
    ///
    /// Stable Chat handles reject `true` before transport submission. A dedicated beta handle must
    /// own endpoint selection and recursive schema validation before this option can be emitted.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub strict_tools: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_logprobs: Option<u8>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub user_id: Option<String>,
}

impl fmt::Debug for DeepSeekChatOptions {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("DeepSeekChatOptions")
            .field("thinking", &self.thinking)
            .field("reasoning_effort", &self.reasoning_effort)
            .field("strict_tools", &self.strict_tools)
            .field("logprobs", &self.logprobs)
            .field("top_logprobs", &self.top_logprobs)
            .field("user_id", &self.user_id.as_ref().map(|_| "[REDACTED]"))
            .finish()
    }
}

impl DeepSeekChatOptions {
    pub const fn new() -> Self {
        Self {
            thinking: None,
            reasoning_effort: None,
            strict_tools: None,
            logprobs: None,
            top_logprobs: None,
            user_id: None,
        }
    }

    pub const fn with_thinking(mut self, thinking: DeepSeekThinkingConfig) -> Self {
        self.thinking = Some(thinking);
        self
    }

    pub const fn with_thinking_enabled(self) -> Self {
        self.with_thinking(DeepSeekThinkingConfig::enabled())
    }

    pub const fn with_thinking_disabled(self) -> Self {
        self.with_thinking(DeepSeekThinkingConfig::disabled())
    }

    pub const fn with_reasoning_effort(mut self, effort: DeepSeekReasoningEffort) -> Self {
        self.reasoning_effort = Some(effort);
        self
    }

    pub const fn with_strict_tools(mut self, enabled: bool) -> Self {
        self.strict_tools = Some(enabled);
        self
    }

    pub const fn with_logprobs(mut self, enabled: bool) -> Self {
        self.logprobs = Some(enabled);
        self
    }

    pub const fn with_top_logprobs(mut self, count: u8) -> Self {
        self.top_logprobs = Some(count);
        self
    }

    pub fn with_user_id(mut self, id: impl Into<String>) -> Self {
        self.user_id = Some(id.into());
        self
    }
}

impl TypedProviderOptions for DeepSeekChatOptions {
    const NAMESPACE: &'static str = "deepseek";
    const MODEL_FAMILY: ModelFamily = ModelFamily::Language;
    const API_MODE: Option<&'static str> = Some(CHAT_API_MODE_ID);

    fn validate(&self) -> Result<(), ProviderOptionError> {
        if let (Some(thinking), Some(effort)) = (self.thinking, self.reasoning_effort)
            && (thinking.kind == DeepSeekThinkingType::Disabled)
                != (effort == DeepSeekReasoningEffort::None)
        {
            return Err(rejected(
                "reasoning_effort",
                "conflicts with the selected thinking mode",
            ));
        }
        validate_top_logprobs(
            self.top_logprobs.map(u32::from),
            20,
            "must be between zero and 20",
        )?;
        if self.top_logprobs.is_some() && self.logprobs != Some(true) {
            return Err(rejected("top_logprobs", "requires logprobs=true"));
        }
        if self
            .user_id
            .as_deref()
            .is_some_and(|id| id.len() > 512 || blank_or_control(id))
        {
            return Err(rejected(
                "user_id",
                "must be non-empty, at most 512 UTF-8 bytes, and contain no control characters",
            ));
        }
        Ok(())
    }
}

/// Thinking controls for DeepSeek's Anthropic-compatible Messages API.
/// DeepSeek treats `adaptive` as enabled and does not use a thinking-token budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
#[non_exhaustive]
pub enum DeepSeekMessagesThinking {
    Adaptive,
    Disabled,
}

/// Provider-owned controls for DeepSeek Messages.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeepSeekMessagesOptions {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub thinking: Option<DeepSeekMessagesThinking>,
    /// Encoded as `output_config.effort` on a Messages request.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output_effort: Option<DeepSeekMessagesEffort>,
}

impl DeepSeekMessagesOptions {
    pub fn new() -> Self {
        Self::default()
    }

    pub const fn with_thinking(mut self, thinking: DeepSeekMessagesThinking) -> Self {
        self.thinking = Some(thinking);
        self
    }

    pub const fn with_output_effort(mut self, effort: DeepSeekMessagesEffort) -> Self {
        self.output_effort = Some(effort);
        self
    }
}

impl TypedProviderOptions for DeepSeekMessagesOptions {
    const NAMESPACE: &'static str = "deepseek";
    const MODEL_FAMILY: ModelFamily = ModelFamily::Language;
    const API_MODE: Option<&'static str> = Some(MESSAGES_API_MODE_ID);

    fn validate(&self) -> Result<(), ProviderOptionError> {
        if self.thinking == Some(DeepSeekMessagesThinking::Disabled) && self.output_effort.is_some()
        {
            return Err(rejected(
                "output_effort",
                "cannot be set when thinking is disabled",
            ));
        }
        Ok(())
    }
}

/// Provider-owned options for DeepSeek's Responses API.
#[derive(Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields, rename_all = "snake_case")]
pub struct DeepSeekResponsesOptions {
    /// Controls thinking through `reasoning.effort`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<DeepSeekReasoningEffort>,
    /// Number of most likely tokens returned at each output token position.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_logprobs: Option<u8>,
    /// Caller identity used by DeepSeek's documented isolation controls.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub user: Option<String>,
    /// Provider-executed tools supported by DeepSeek Responses.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub native_tools: Vec<DeepSeekResponsesTool>,
}

impl fmt::Debug for DeepSeekResponsesOptions {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("DeepSeekResponsesOptions")
            .field("reasoning_effort", &self.reasoning_effort)
            .field("top_logprobs", &self.top_logprobs)
            .field("user", &self.user.as_ref().map(|_| "[REDACTED]"))
            .field("native_tools", &self.native_tools)
            .finish()
    }
}

/// Provider-executed tools documented by DeepSeek Responses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum DeepSeekResponsesTool {
    WebSearch,
    ApplyPatch,
}

impl DeepSeekResponsesTool {
    pub(crate) fn as_wire_value(self) -> serde_json::Value {
        match self {
            Self::WebSearch => serde_json::json!({"type": "web_search"}),
            Self::ApplyPatch => serde_json::json!({
                "type": "custom",
                "name": "apply_patch"
            }),
        }
    }
}

impl DeepSeekResponsesOptions {
    pub const fn new() -> Self {
        Self {
            reasoning_effort: None,
            top_logprobs: None,
            user: None,
            native_tools: Vec::new(),
        }
    }

    pub const fn with_reasoning_effort(mut self, effort: DeepSeekReasoningEffort) -> Self {
        self.reasoning_effort = Some(effort);
        self
    }

    pub const fn with_top_logprobs(mut self, count: u8) -> Self {
        self.top_logprobs = Some(count);
        self
    }

    pub fn with_user(mut self, user: impl Into<String>) -> Self {
        self.user = Some(user.into());
        self
    }

    pub fn with_native_tool(mut self, tool: DeepSeekResponsesTool) -> Self {
        self.native_tools.push(tool);
        self
    }

    pub fn with_web_search(self) -> Self {
        self.with_native_tool(DeepSeekResponsesTool::WebSearch)
    }

    pub fn with_apply_patch(self) -> Self {
        self.with_native_tool(DeepSeekResponsesTool::ApplyPatch)
    }
}

impl TypedProviderOptions for DeepSeekResponsesOptions {
    const NAMESPACE: &'static str = "deepseek";
    const MODEL_FAMILY: ModelFamily = ModelFamily::Language;
    const API_MODE: Option<&'static str> = Some(RESPONSES_API_MODE_ID);

    fn validate(&self) -> Result<(), ProviderOptionError> {
        validate_top_logprobs(
            self.top_logprobs.map(u32::from),
            20,
            "must be between zero and 20",
        )?;
        validate_user(self.user.as_deref())?;
        if self.user.as_ref().is_some_and(|user| user.len() > 512) {
            return Err(rejected("user", "must not exceed 512 UTF-8 bytes"));
        }
        let unique = self
            .native_tools
            .iter()
            .copied()
            .collect::<std::collections::BTreeSet<_>>();
        if unique.len() != self.native_tools.len() {
            return Err(rejected("native_tools", "must not contain duplicate tools"));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use siumai_core::{ApiModeId, ProviderOptions};

    #[test]
    fn chat_options_use_the_deepseek_wire_shape() {
        let options = DeepSeekChatOptions::new()
            .with_thinking_enabled()
            .with_reasoning_effort(DeepSeekReasoningEffort::High)
            .with_strict_tools(true);
        let value = serde_json::to_value(options).expect("serialize options");

        assert_eq!(
            value,
            serde_json::json!({
                "thinking": {"type": "enabled"},
                "reasoning_effort": "high",
                "strict_tools": true
            })
        );
    }

    #[test]
    fn contradictory_chat_reasoning_is_rejected_before_erasure() {
        let options = DeepSeekChatOptions::new()
            .with_thinking_disabled()
            .with_reasoning_effort(DeepSeekReasoningEffort::High);
        assert!(ProviderOptions::typed(&options).is_err());
    }

    #[test]
    fn responses_options_are_bounded_and_use_the_responses_mode() {
        let options = DeepSeekResponsesOptions::new()
            .with_reasoning_effort(DeepSeekReasoningEffort::Max)
            .with_top_logprobs(20)
            .with_user("tenant-1")
            .with_web_search()
            .with_apply_patch();
        let options = ProviderOptions::typed(&options).expect("valid options");

        assert_eq!(options.api_mode().map(ApiModeId::as_str), Some("responses"));
        assert_eq!(options.value()["reasoning_effort"], "max");
        assert_eq!(options.value()["top_logprobs"], 20);
        assert_eq!(options.value()["user"], "tenant-1");
        assert_eq!(options.value()["native_tools"][0], "web_search");
        assert_eq!(options.value()["native_tools"][1], "apply_patch");
        assert!(
            ProviderOptions::typed(&DeepSeekResponsesOptions::new().with_top_logprobs(21)).is_err()
        );
    }
}
