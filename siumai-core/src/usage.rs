//! Provider-neutral usage accounting that preserves unknown values.

use std::collections::BTreeMap;
use std::fmt;

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// A usage count that distinguishes an absent value from a known zero.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum UsageValue {
    /// The provider did not report this usage dimension.
    #[default]
    Unknown,
    /// The provider reported an explicit non-negative count (including zero).
    Known(u64),
}

impl UsageValue {
    /// Construct a known usage count.
    pub const fn known(value: u64) -> Self {
        Self::Known(value)
    }

    /// Return `true` if this count is [`Self::Unknown`].
    pub const fn is_unknown(&self) -> bool {
        matches!(self, Self::Unknown)
    }

    /// Extract the known count as `Some(n)`, or `None` when unknown.
    pub const fn value(self) -> Option<u64> {
        match self {
            Self::Unknown => None,
            Self::Known(value) => Some(value),
        }
    }

    /// Add two values without inventing a count for an unknown operand.
    pub const fn checked_add(self, other: Self) -> Self {
        match (self, other) {
            (Self::Known(left), Self::Known(right)) => match left.checked_add(right) {
                Some(value) => Self::Known(value),
                None => Self::Unknown,
            },
            _ => Self::Unknown,
        }
    }
}

impl From<u64> for UsageValue {
    fn from(value: u64) -> Self {
        Self::Known(value)
    }
}

impl From<Option<u64>> for UsageValue {
    fn from(value: Option<u64>) -> Self {
        value.map_or(Self::Unknown, Self::Known)
    }
}

/// Stable usage dimensions plus provider-owned details.
#[derive(Clone, Default, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Usage {
    /// Total input (prompt) tokens reported by the provider.
    pub input_tokens: UsageValue,
    /// Total output (completion) tokens reported by the provider.
    pub output_tokens: UsageValue,
    /// Combined total tokens reported by the provider.
    pub total_tokens: UsageValue,
    /// Output tokens spent on internal reasoning/thinking, if reported separately.
    pub reasoning_tokens: UsageValue,
    /// Input tokens served from a provider prompt cache.
    pub cache_read_tokens: UsageValue,
    /// Input tokens written into a provider prompt cache.
    pub cache_write_tokens: UsageValue,
    /// Audio input tokens, if reported by multimodal models.
    pub audio_input_tokens: UsageValue,
    /// Audio output tokens, if reported by multimodal models.
    pub audio_output_tokens: UsageValue,
    /// Tokens spent on provider-side orchestration or hosted tool calls.
    pub orchestration_tokens: UsageValue,
    /// Non-cached input tokens when cleanly established by the protocol codec.
    #[serde(default, skip_serializing_if = "UsageValue::is_unknown")]
    pub no_cache_input_tokens: UsageValue,
    /// Non-reasoning text output tokens when cleanly established by the protocol codec.
    #[serde(default, skip_serializing_if = "UsageValue::is_unknown")]
    pub text_output_tokens: UsageValue,
    /// Additional provider-specific usage metrics preserved as JSON values.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub provider: BTreeMap<String, Value>,
}

impl fmt::Debug for Usage {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Usage")
            .field("input_tokens", &self.input_tokens)
            .field("output_tokens", &self.output_tokens)
            .field("total_tokens", &self.total_tokens)
            .field("reasoning_tokens", &self.reasoning_tokens)
            .field("cache_read_tokens", &self.cache_read_tokens)
            .field("cache_write_tokens", &self.cache_write_tokens)
            .field("audio_input_tokens", &self.audio_input_tokens)
            .field("audio_output_tokens", &self.audio_output_tokens)
            .field("orchestration_tokens", &self.orchestration_tokens)
            .field("no_cache_input_tokens", &self.no_cache_input_tokens)
            .field("text_output_tokens", &self.text_output_tokens)
            .field("provider_entries", &self.provider.len())
            .finish()
    }
}

impl Usage {
    /// Merge cumulative stream or terminal counts without regressing a dimension.
    /// Provider-specific fields stay with the reporting boundary.
    pub(crate) fn reconcile_token_snapshot(&mut self, snapshot: &Self) {
        self.merge_token_counts(snapshot, |existing, incoming| {
            existing.value().max(incoming.value()).into()
        });
    }

    pub(crate) fn reconcile_token_delta(&mut self, delta: &Self) {
        self.merge_token_counts(delta, |existing, incoming| {
            match (existing.value(), incoming.value()) {
                (Some(left), Some(right)) => left.checked_add(right).into(),
                (None, Some(_)) => incoming,
                (_, None) => existing,
            }
        });
    }

    fn merge_token_counts(
        &mut self,
        incoming: &Self,
        merge: impl Fn(UsageValue, UsageValue) -> UsageValue,
    ) {
        self.input_tokens = merge(self.input_tokens, incoming.input_tokens);
        self.output_tokens = merge(self.output_tokens, incoming.output_tokens);
        self.total_tokens = merge(self.total_tokens, incoming.total_tokens);
        self.reasoning_tokens = merge(self.reasoning_tokens, incoming.reasoning_tokens);
        self.cache_read_tokens = merge(self.cache_read_tokens, incoming.cache_read_tokens);
        self.cache_write_tokens = merge(self.cache_write_tokens, incoming.cache_write_tokens);
        self.audio_input_tokens = merge(self.audio_input_tokens, incoming.audio_input_tokens);
        self.audio_output_tokens = merge(self.audio_output_tokens, incoming.audio_output_tokens);
        self.orchestration_tokens = merge(self.orchestration_tokens, incoming.orchestration_tokens);
        self.no_cache_input_tokens =
            merge(self.no_cache_input_tokens, incoming.no_cache_input_tokens);
        self.text_output_tokens = merge(self.text_output_tokens, incoming.text_output_tokens);
    }

    /// Set the reported input token count.
    pub fn with_input_tokens(mut self, value: impl Into<UsageValue>) -> Self {
        self.input_tokens = value.into();
        self
    }

    /// Set the reported output token count.
    pub fn with_output_tokens(mut self, value: impl Into<UsageValue>) -> Self {
        self.output_tokens = value.into();
        self
    }

    /// Set the reported total token count.
    pub fn with_total_tokens(mut self, value: impl Into<UsageValue>) -> Self {
        self.total_tokens = value.into();
        self
    }

    /// Set the reported reasoning token count.
    pub fn with_reasoning_tokens(mut self, value: impl Into<UsageValue>) -> Self {
        self.reasoning_tokens = value.into();
        self
    }

    /// Set the reported prompt-cache read token count.
    pub fn with_cache_read_tokens(mut self, value: impl Into<UsageValue>) -> Self {
        self.cache_read_tokens = value.into();
        self
    }

    /// Set the reported prompt-cache write token count.
    pub fn with_cache_write_tokens(mut self, value: impl Into<UsageValue>) -> Self {
        self.cache_write_tokens = value.into();
        self
    }

    /// Set the reported audio input token count.
    pub fn with_audio_input_tokens(mut self, value: impl Into<UsageValue>) -> Self {
        self.audio_input_tokens = value.into();
        self
    }

    /// Set the reported audio output token count.
    pub fn with_audio_output_tokens(mut self, value: impl Into<UsageValue>) -> Self {
        self.audio_output_tokens = value.into();
        self
    }

    /// Set the reported provider orchestration token count.
    pub fn with_orchestration_tokens(mut self, value: impl Into<UsageValue>) -> Self {
        self.orchestration_tokens = value.into();
        self
    }

    /// Set the non-cached input token count.
    pub fn with_no_cache_input_tokens(mut self, value: impl Into<UsageValue>) -> Self {
        self.no_cache_input_tokens = value.into();
        self
    }

    /// Set the non-reasoning text output token count.
    pub fn with_text_output_tokens(mut self, value: impl Into<UsageValue>) -> Self {
        self.text_output_tokens = value.into();
        self
    }

    /// Insert a provider-specific usage entry.
    pub fn with_provider_value(mut self, key: impl Into<String>, value: impl Into<Value>) -> Self {
        self.provider.insert(key.into(), value.into());
        self
    }

    /// Return known non-cached input tokens recorded by the protocol codec.
    ///
    /// Remains [`UsageValue::Unknown`] when the protocol or provider does not
    /// establish whether `input_tokens` already excludes cached tokens.
    pub const fn no_cache_input_tokens(&self) -> UsageValue {
        self.no_cache_input_tokens
    }

    /// Return known non-reasoning output tokens recorded by the protocol codec.
    ///
    /// Remains [`UsageValue::Unknown`] when the protocol or provider does not
    /// establish whether `output_tokens` already excludes reasoning tokens.
    pub const fn text_output_tokens(&self) -> UsageValue {
        self.text_output_tokens
    }

    /// Return known input tokens as `Option<u64>`.
    pub const fn input_tokens_opt(&self) -> Option<u64> {
        self.input_tokens.value()
    }

    /// Return known output tokens as `Option<u64>`.
    pub const fn output_tokens_opt(&self) -> Option<u64> {
        self.output_tokens.value()
    }

    /// Return known total tokens as `Option<u64>`.
    pub const fn total_tokens_opt(&self) -> Option<u64> {
        self.total_tokens.value()
    }

    /// Return known reasoning tokens as `Option<u64>`.
    pub const fn reasoning_tokens_opt(&self) -> Option<u64> {
        self.reasoning_tokens.value()
    }

    /// Return known cache-read tokens as `Option<u64>`.
    pub const fn cache_read_tokens_opt(&self) -> Option<u64> {
        self.cache_read_tokens.value()
    }

    /// Return known cache-write tokens as `Option<u64>`.
    pub const fn cache_write_tokens_opt(&self) -> Option<u64> {
        self.cache_write_tokens.value()
    }

    /// Combine usage from two steps while preserving unknown dimensions.
    pub fn checked_add(&self, other: &Self) -> Self {
        let mut provider = self.provider.clone();
        for (key, value) in &other.provider {
            provider.insert(key.clone(), value.clone());
        }
        Self {
            input_tokens: self.input_tokens.checked_add(other.input_tokens),
            output_tokens: self.output_tokens.checked_add(other.output_tokens),
            total_tokens: self.total_tokens.checked_add(other.total_tokens),
            reasoning_tokens: self.reasoning_tokens.checked_add(other.reasoning_tokens),
            cache_read_tokens: self.cache_read_tokens.checked_add(other.cache_read_tokens),
            cache_write_tokens: self
                .cache_write_tokens
                .checked_add(other.cache_write_tokens),
            audio_input_tokens: self
                .audio_input_tokens
                .checked_add(other.audio_input_tokens),
            audio_output_tokens: self
                .audio_output_tokens
                .checked_add(other.audio_output_tokens),
            orchestration_tokens: self
                .orchestration_tokens
                .checked_add(other.orchestration_tokens),
            no_cache_input_tokens: self
                .no_cache_input_tokens
                .checked_add(other.no_cache_input_tokens),
            text_output_tokens: self
                .text_output_tokens
                .checked_add(other.text_output_tokens),
            provider,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serde_distinguishes_unknown_from_known_zero() {
        let unknown = serde_json::to_value(UsageValue::Unknown).unwrap();
        let zero = serde_json::to_value(UsageValue::Known(0)).unwrap();

        assert_eq!(unknown, Value::Null);
        assert_eq!(zero, Value::from(0));
        assert_ne!(unknown, zero);
    }

    #[test]
    fn aggregation_does_not_turn_unknown_into_zero() {
        assert_eq!(
            UsageValue::Unknown.checked_add(UsageValue::Known(4)),
            UsageValue::Unknown
        );
        assert_eq!(
            UsageValue::Known(0).checked_add(UsageValue::Known(4)),
            UsageValue::Known(4)
        );
    }

    #[test]
    fn fluent_construction_preserves_known_zero_and_unknown() {
        let usage = Usage::default()
            .with_input_tokens(Some(0))
            .with_output_tokens(None)
            .with_provider_value("search_units", 1_u64);

        assert_eq!(usage.input_tokens, UsageValue::Known(0));
        assert_eq!(usage.output_tokens, UsageValue::Unknown);
        assert_eq!(usage.provider.get("search_units"), Some(&Value::from(1)));
    }
}
