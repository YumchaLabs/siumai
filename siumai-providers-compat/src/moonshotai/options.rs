//! Moonshot AI provider options for the Kimi Chat Completions surface.
//!
//! These typed option structs are owned by this branded provider crate and serialize into the
//! `providerOptions["moonshotai"]` namespace.

use std::fmt;

use serde::{Deserialize, Serialize};
use siumai_core::{ModelFamily, ProviderOptionError, TypedProviderOptions};
use siumai_protocol_openai::chat_completions::API_MODE_ID;

use crate::internal::language_codec::rejected;

/// Kimi K3 reasoning effort.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum KimiReasoningEffort {
    Low,
    High,
    Max,
}

impl KimiReasoningEffort {
    pub(super) const fn as_str(self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::High => "high",
            Self::Max => "max",
        }
    }
}

/// Thinking mode supported by current Kimi K2.x models.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum KimiThinkingMode {
    Enabled,
    Disabled,
}

/// Historical reasoning retention supported by current Kimi K2.x models.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum KimiThinkingRetention {
    All,
}

/// Current Kimi K2.x thinking configuration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase", deny_unknown_fields)]
pub enum KimiThinking {
    Enabled {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        keep: Option<KimiThinkingRetention>,
    },
    Disabled {},
}

impl KimiThinking {
    pub const fn enabled() -> Self {
        Self::Enabled { keep: None }
    }

    pub const fn enabled_with_preserved_history() -> Self {
        Self::Enabled {
            keep: Some(KimiThinkingRetention::All),
        }
    }

    pub const fn disabled() -> Self {
        Self::Disabled {}
    }

    pub const fn mode(&self) -> KimiThinkingMode {
        match self {
            Self::Enabled { .. } => KimiThinkingMode::Enabled,
            Self::Disabled {} => KimiThinkingMode::Disabled,
        }
    }

    pub const fn retention(&self) -> Option<KimiThinkingRetention> {
        match self {
            Self::Enabled { keep } => *keep,
            Self::Disabled {} => None,
        }
    }
}

/// Retention period for Kimi's implicit prompt cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum KimiPromptCacheTtl {
    #[serde(rename = "5m")]
    FiveMinutes,
    #[serde(rename = "1h")]
    OneHour,
}

/// Prompt-cache configuration for Kimi K3 Chat Completions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "lowercase", deny_unknown_fields)]
pub enum KimiPromptCacheOptions {
    Implicit {
        #[serde(skip_serializing_if = "Option::is_none")]
        ttl: Option<KimiPromptCacheTtl>,
    },
}

impl KimiPromptCacheOptions {
    pub const fn implicit(ttl: Option<KimiPromptCacheTtl>) -> Self {
        Self::Implicit { ttl }
    }
}

/// Static output content used as a Kimi generation prediction.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase", deny_unknown_fields)]
pub enum KimiPrediction {
    Content { content: KimiPredictionContent },
}

impl KimiPrediction {
    pub fn text(text: impl Into<String>) -> Self {
        Self::Content {
            content: KimiPredictionContent::Text(text.into()),
        }
    }
}

/// Text or a sequence of text parts to predict.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum KimiPredictionContent {
    Text(String),
    Parts(Vec<KimiPredictionPart>),
}

impl fmt::Debug for KimiPredictionContent {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("KimiPredictionContent([REDACTED])")
    }
}

/// A text part in a static prediction.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "lowercase", deny_unknown_fields)]
pub enum KimiPredictionPart {
    Text { text: String },
}

impl fmt::Debug for KimiPredictionPart {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("KimiPredictionPart([REDACTED])")
    }
}

/// Typed options for the current Kimi Chat Completions profile.
#[derive(Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct KimiLanguageOptions {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<KimiReasoningEffort>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking: Option<KimiThinking>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_cache_key: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_cache_options: Option<KimiPromptCacheOptions>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prediction: Option<KimiPrediction>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub safety_identifier: Option<String>,
    /// Override the strict flag on a supplied structured-output schema.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub strict_json_schema: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub logprobs: Option<bool>,
    /// Number of alternatives per token, from zero through 20. Requires `logprobs: true`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top_logprobs: Option<u8>,
}

impl fmt::Debug for KimiLanguageOptions {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("KimiLanguageOptions")
            .field("reasoning_effort", &self.reasoning_effort)
            .field("thinking", &self.thinking)
            .field(
                "prompt_cache_key",
                &self.prompt_cache_key.as_ref().map(|_| "[REDACTED]"),
            )
            .field("prompt_cache_options", &self.prompt_cache_options)
            .field("prediction", &self.prediction)
            .field(
                "safety_identifier",
                &self.safety_identifier.as_ref().map(|_| "[REDACTED]"),
            )
            .field("strict_json_schema", &self.strict_json_schema)
            .field("logprobs", &self.logprobs)
            .field("top_logprobs", &self.top_logprobs)
            .finish()
    }
}

impl KimiLanguageOptions {
    pub fn new() -> Self {
        Self::default()
    }

    pub const fn with_reasoning_effort(mut self, effort: KimiReasoningEffort) -> Self {
        self.reasoning_effort = Some(effort);
        self
    }

    pub fn with_thinking(mut self, thinking: KimiThinking) -> Self {
        self.thinking = Some(thinking);
        self
    }

    pub fn with_prompt_cache_key(mut self, key: impl Into<String>) -> Self {
        self.prompt_cache_key = Some(key.into());
        self
    }

    pub const fn with_prompt_cache_options(mut self, options: KimiPromptCacheOptions) -> Self {
        self.prompt_cache_options = Some(options);
        self
    }

    pub fn with_prediction(mut self, prediction: KimiPrediction) -> Self {
        self.prediction = Some(prediction);
        self
    }

    pub fn with_safety_identifier(mut self, identifier: impl Into<String>) -> Self {
        self.safety_identifier = Some(identifier.into());
        self
    }

    pub const fn with_strict_json_schema(mut self, strict: bool) -> Self {
        self.strict_json_schema = Some(strict);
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
}

impl TypedProviderOptions for KimiLanguageOptions {
    const NAMESPACE: &'static str = "moonshotai";
    const MODEL_FAMILY: ModelFamily = ModelFamily::Language;
    const API_MODE: Option<&'static str> = Some(API_MODE_ID);

    fn validate(&self) -> Result<(), ProviderOptionError> {
        if self.thinking.is_some() && self.reasoning_effort.is_some() {
            return Err(rejected(
                "thinking",
                "cannot be combined with reasoning_effort",
            ));
        }
        if let Some(count) = self.top_logprobs {
            if count > 20 {
                return Err(rejected("top_logprobs", "must be between zero and 20"));
            }
            if self.logprobs != Some(true) {
                return Err(rejected("top_logprobs", "requires logprobs=true"));
            }
        }
        if let Some(KimiPrediction::Content { content }) = &self.prediction {
            let empty = match content {
                KimiPredictionContent::Text(text) => text.is_empty(),
                KimiPredictionContent::Parts(parts) => parts.is_empty()
                    || parts.iter().all(
                        |part| matches!(part, KimiPredictionPart::Text { text } if text.is_empty()),
                    ),
            };
            if empty {
                return Err(rejected("prediction.content", "must contain text"));
            }
        }
        for (path, value) in [
            ("prompt_cache_key", self.prompt_cache_key.as_deref()),
            ("safety_identifier", self.safety_identifier.as_deref()),
        ] {
            if value
                .is_some_and(|value| value.trim().is_empty() || value.chars().any(char::is_control))
            {
                return Err(rejected(
                    path,
                    "must not be empty or contain control characters",
                ));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use siumai_core::ProviderOptions;

    #[test]
    fn current_kimi_options_use_the_moonshotai_namespace_and_wire_names() {
        let options = ProviderOptions::typed(
            &KimiLanguageOptions::new()
                .with_reasoning_effort(KimiReasoningEffort::High)
                .with_prompt_cache_options(KimiPromptCacheOptions::implicit(Some(
                    KimiPromptCacheTtl::OneHour,
                )))
                .with_prompt_cache_key("session-42")
                .with_safety_identifier("user-hash"),
        )
        .unwrap();

        assert_eq!(options.namespace().as_str(), "moonshotai");
        assert_eq!(
            options.value(),
            &serde_json::json!({
                "reasoning_effort": "high",
                "prompt_cache_options": {"mode": "implicit", "ttl": "1h"},
                "prompt_cache_key": "session-42",
                "safety_identifier": "user-hash"
            })
            .as_object()
            .unwrap()
            .clone()
        );
    }

    #[test]
    fn current_kimi_options_reject_empty_cache_and_safety_ids() {
        assert!(
            ProviderOptions::typed(&KimiLanguageOptions::new().with_prompt_cache_key("  "))
                .is_err()
        );
        assert!(
            ProviderOptions::typed(&KimiLanguageOptions::new().with_safety_identifier("")).is_err()
        );
        assert!(
            serde_json::from_value::<KimiLanguageOptions>(serde_json::json!({
                "thinking": {"type": "disabled", "keep": "all"}
            }))
            .is_err()
        );
    }
}
