//! Bounded compatibility differences for Chat Completions dialects.

use thiserror::Error;

const MAX_FIELD_BYTES: usize = 128;
const RESERVED_ASSISTANT_FIELDS: &[&str] =
    &["role", "content", "refusal", "tool_calls", "function_call"];

/// Wire field used for the canonical maximum-output-token control.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum MaxOutputTokensField {
    MaxTokens,
    MaxCompletionTokens,
}

impl MaxOutputTokensField {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::MaxTokens => "max_tokens",
            Self::MaxCompletionTokens => "max_completion_tokens",
        }
    }
}

/// Explicit wire evidence accepted as the end of a Chat Completions stream.
///
/// [`ChatCompletionsDialect::generic`] keeps the OpenAI `[DONE]` requirement.
/// Provider profiles should enable clean-EOF completion only when current wire
/// evidence proves that the provider deliberately omits that sentinel.
///
/// # Examples
///
/// ```
/// use siumai_protocol_openai::chat_completions::{
///     ChatCompletionsDialect, ChatCompletionsStreamEndPolicy,
/// };
///
/// let generic = ChatCompletionsDialect::generic();
/// assert_eq!(
///     generic.stream_end_policy(),
///     ChatCompletionsStreamEndPolicy::DoneSentinel,
/// );
///
/// let verified = generic.with_stream_end_policy(
///     ChatCompletionsStreamEndPolicy::DoneOrCleanEofAfterFinishReason,
/// );
/// assert_eq!(
///     verified.stream_end_policy(),
///     ChatCompletionsStreamEndPolicy::DoneOrCleanEofAfterFinishReason,
/// );
/// ```
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum ChatCompletionsStreamEndPolicy {
    /// Require the OpenAI `[DONE]` SSE data sentinel.
    #[default]
    DoneSentinel,
    /// Also accept clean SSE EOF after a validated `finish_reason` was observed.
    DoneOrCleanEofAfterFinishReason,
}

/// Explicit wire format accepted for `input_audio` user content parts.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum ChatCompletionsAudioInput {
    /// Reject audio media parts in Chat Completions user messages.
    #[default]
    Disabled,
    /// Encode inline bytes as `data:;base64,...` and URLs directly with a normalized `format` field,
    /// as documented by Alibaba Cloud Model Studio's OpenAI-compatible Chat Completions API.
    DataUrlOrRemote,
}

/// Validated non-standard JSON field used by one bounded dialect rule.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WireFieldName(String);

impl WireFieldName {
    pub fn new(value: impl Into<String>) -> Result<Self, DialectError> {
        let value = value.into();
        if value.is_empty()
            || value.len() > MAX_FIELD_BYTES
            || !value
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
        {
            return Err(DialectError::InvalidWireFieldName);
        }
        Ok(Self(value))
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ReasoningInputPolicy {
    Reject,
    Replay(WireFieldName),
    Omit,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ReasoningOutput {
    Strict(WireFieldName),
    Fallback(Vec<WireFieldName>),
}

/// Closed compatibility knobs for one verified or generic profile.
///
/// This value cannot change endpoints, authentication, protected request
/// fields, or retry behavior. Stream completion remains limited to the
/// explicit wire evidence represented by [`ChatCompletionsStreamEndPolicy`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatCompletionsDialect {
    developer_role: bool,
    video_input: bool,
    audio_input: ChatCompletionsAudioInput,
    reasoning_input: ReasoningInputPolicy,
    reasoning_output_field: Option<ReasoningOutput>,
    reasoning_details_field: Option<WireFieldName>,
    cache_read_tokens_field: Option<WireFieldName>,
    cache_write_tokens_field: Option<WireFieldName>,
    max_output_tokens_field: MaxOutputTokensField,
    function_tool_strict: Option<bool>,
    stream_usage: bool,
    stream_choice_usage: bool,
    stream_end_policy: ChatCompletionsStreamEndPolicy,
}

impl Default for ChatCompletionsDialect {
    fn default() -> Self {
        Self {
            developer_role: false,
            video_input: false,
            audio_input: ChatCompletionsAudioInput::Disabled,
            reasoning_input: ReasoningInputPolicy::Reject,
            reasoning_output_field: None,
            reasoning_details_field: None,
            cache_read_tokens_field: None,
            cache_write_tokens_field: None,
            max_output_tokens_field: MaxOutputTokensField::MaxTokens,
            function_tool_strict: None,
            stream_usage: true,
            stream_choice_usage: false,
            stream_end_policy: ChatCompletionsStreamEndPolicy::default(),
        }
    }
}

impl ChatCompletionsDialect {
    pub fn generic() -> Self {
        Self::default()
    }

    /// Read common reasoning aliases and replay assistant reasoning as `reasoning_content`.
    /// All other settings follow [`Self::generic`].
    pub fn openai_compatible() -> Self {
        let primary = WireFieldName("reasoning_content".into());
        Self::generic()
            .with_reasoning_input_field(primary.clone())
            .with_reasoning_output_fields([primary, WireFieldName("reasoning".into())])
    }

    pub fn with_developer_role(mut self, supported: bool) -> Self {
        self.developer_role = supported;
        self
    }

    /// Allow OpenAI-shaped `video_url` input blocks for a verified dialect.
    pub fn with_video_input(mut self, supported: bool) -> Self {
        self.video_input = supported;
        self
    }

    /// Enable `input_audio` user blocks for a verified Chat Completions dialect.
    pub fn with_audio_input(mut self, mode: ChatCompletionsAudioInput) -> Self {
        self.audio_input = mode;
        self
    }

    pub fn with_reasoning_input_field(mut self, field: WireFieldName) -> Self {
        self.reasoning_input = ReasoningInputPolicy::Replay(field);
        self
    }

    /// Omit assistant reasoning from history while retaining text and tool calls.
    pub fn without_reasoning_input_field(mut self) -> Self {
        self.reasoning_input = ReasoningInputPolicy::Omit;
        self
    }

    /// Read one strict field. A non-null value must be a string.
    pub fn with_reasoning_output_field(mut self, field: WireFieldName) -> Self {
        self.reasoning_output_field = Some(ReasoningOutput::Strict(field));
        self
    }

    /// Read the first non-empty string in declaration order, skipping other JSON types.
    pub fn with_reasoning_output_fields(
        mut self,
        fields: impl IntoIterator<Item = WireFieldName>,
    ) -> Self {
        let mut ordered = Vec::new();
        for field in fields {
            if !ordered.contains(&field) {
                ordered.push(field);
            }
        }
        self.reasoning_output_field =
            (!ordered.is_empty()).then_some(ReasoningOutput::Fallback(ordered));
        self
    }

    /// Disable reasoning text extraction from responses and stream deltas.
    pub fn without_reasoning_output_fields(mut self) -> Self {
        self.reasoning_output_field = None;
        self
    }

    /// Preserve one structured reasoning-details field for exact same-scope replay.
    ///
    /// The codec preserves a bounded array of objects as provider-native state.
    /// Replay still requires the caller's exact provider, platform, protocol,
    /// and model scope; provider identity is deliberately not stored in the
    /// protocol dialect itself.
    pub fn with_replayable_reasoning_details_field(
        mut self,
        field: WireFieldName,
    ) -> Result<Self, DialectError> {
        if RESERVED_ASSISTANT_FIELDS.contains(&field.as_str()) {
            return Err(DialectError::ReservedAssistantFieldName);
        }
        self.reasoning_details_field = Some(field);
        self.validate_reasoning_configuration()?;
        Ok(self)
    }

    /// Map one top-level numeric usage field to canonical cache-read tokens.
    pub fn with_cache_read_tokens_field(mut self, field: WireFieldName) -> Self {
        self.cache_read_tokens_field = Some(field);
        self
    }

    /// Map one top-level numeric usage field to canonical cache-write tokens.
    pub fn with_cache_write_tokens_field(mut self, field: WireFieldName) -> Self {
        self.cache_write_tokens_field = Some(field);
        self
    }

    pub fn with_max_output_tokens_field(mut self, field: MaxOutputTokensField) -> Self {
        self.max_output_tokens_field = field;
        self
    }

    /// Set the provider default explicitly on every function-tool definition.
    pub fn with_function_tool_strict(mut self, strict: bool) -> Self {
        self.function_tool_strict = Some(strict);
        self
    }

    pub fn with_stream_usage(mut self, supported: bool) -> Self {
        self.stream_usage = supported;
        self
    }

    /// Read usage nested in the final stream choice for a verified dialect.
    pub fn with_stream_choice_usage(mut self, supported: bool) -> Self {
        self.stream_choice_usage = supported;
        self
    }

    /// Select the explicit wire evidence that completes an established stream.
    ///
    /// Keep the default for generic OpenAI-compatible profiles. The clean-EOF
    /// policy is for evidence-backed provider dialects and still requires a
    /// complete SSE frame plus a decoded `finish_reason`.
    pub fn with_stream_end_policy(mut self, policy: ChatCompletionsStreamEndPolicy) -> Self {
        self.stream_end_policy = policy;
        self
    }

    pub fn supports_developer_role(&self) -> bool {
        self.developer_role
    }

    pub fn supports_video_input(&self) -> bool {
        self.video_input
    }

    pub fn audio_input(&self) -> ChatCompletionsAudioInput {
        self.audio_input
    }

    pub fn reasoning_input_field(&self) -> Option<&str> {
        match &self.reasoning_input {
            ReasoningInputPolicy::Replay(field) => Some(field.as_str()),
            ReasoningInputPolicy::Reject | ReasoningInputPolicy::Omit => None,
        }
    }

    pub(super) fn omits_reasoning_input(&self) -> bool {
        matches!(self.reasoning_input, ReasoningInputPolicy::Omit)
    }

    pub fn reasoning_output_field(&self) -> Option<&str> {
        self.reasoning_output_fields()
            .first()
            .map(WireFieldName::as_str)
    }

    /// Configured reasoning text fields in lookup order.
    pub fn reasoning_output_fields(&self) -> &[WireFieldName] {
        match &self.reasoning_output_field {
            None => &[],
            Some(ReasoningOutput::Strict(field)) => std::slice::from_ref(field),
            Some(ReasoningOutput::Fallback(fields)) => fields,
        }
    }

    pub(super) fn strict_reasoning_output(&self) -> bool {
        matches!(
            self.reasoning_output_field,
            Some(ReasoningOutput::Strict(_))
        )
    }

    /// Return the configured structured reasoning-details wire field.
    pub fn reasoning_details_field(&self) -> Option<&str> {
        self.reasoning_details_field
            .as_ref()
            .map(WireFieldName::as_str)
    }

    pub fn cache_read_tokens_field(&self) -> Option<&str> {
        self.cache_read_tokens_field
            .as_ref()
            .map(WireFieldName::as_str)
    }

    pub fn cache_write_tokens_field(&self) -> Option<&str> {
        self.cache_write_tokens_field
            .as_ref()
            .map(WireFieldName::as_str)
    }

    pub fn max_output_tokens_field(&self) -> MaxOutputTokensField {
        self.max_output_tokens_field
    }

    pub fn function_tool_strict(&self) -> Option<bool> {
        self.function_tool_strict
    }

    pub fn supports_stream_usage(&self) -> bool {
        self.stream_usage
    }

    pub fn supports_stream_choice_usage(&self) -> bool {
        self.stream_choice_usage
    }

    /// Return the configured Chat Completions stream-end evidence policy.
    pub fn stream_end_policy(&self) -> ChatCompletionsStreamEndPolicy {
        self.stream_end_policy
    }

    pub(crate) fn validate_reasoning_configuration(&self) -> Result<(), DialectError> {
        for field in self.reasoning_input_field().into_iter().chain(
            self.reasoning_output_fields()
                .iter()
                .map(WireFieldName::as_str),
        ) {
            if RESERVED_ASSISTANT_FIELDS.contains(&field) {
                return Err(DialectError::ReservedAssistantFieldName);
            }
            if self.reasoning_details_field() == Some(field) {
                return Err(DialectError::ConflictingReasoningDetailsField);
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum DialectError {
    #[error("wire field name must be 1..=128 ASCII letters, digits, or '_'")]
    InvalidWireFieldName,
    #[error("structured reasoning replay cannot replace a standard assistant message field")]
    ReservedAssistantFieldName,
    #[error("structured reasoning details must use a field distinct from reasoning text")]
    ConflictingReasoningField,
}

impl DialectError {
    /// Alias preserving the original conflict variant for existing pattern matches.
    #[allow(non_upper_case_globals)]
    pub const ConflictingReasoningDetailsField: Self = Self::ConflictingReasoningField;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compatible_defaults_are_ordered_and_can_be_reset() {
        let dialect = ChatCompletionsDialect::openai_compatible();
        let primary = WireFieldName::new("reasoning_content").unwrap();
        let alias = WireFieldName::new("reasoning").unwrap();
        assert_eq!(dialect.reasoning_output_field(), Some(primary.as_str()));
        assert_eq!(dialect.reasoning_input_field(), Some(primary.as_str()));
        assert_eq!(
            dialect.reasoning_output_fields(),
            &[primary.clone(), alias.clone()]
        );
        assert_eq!(
            dialect
                .clone()
                .with_reasoning_output_fields([primary.clone(), alias, primary]),
            dialect
        );
        let omitted = dialect
            .without_reasoning_input_field()
            .without_reasoning_output_fields();
        assert_eq!(omitted.reasoning_input_field(), None);
        assert!(omitted.reasoning_output_fields().is_empty());
        assert_ne!(omitted, ChatCompletionsDialect::generic());
    }

    #[test]
    fn reasoning_fields_cannot_overwrite_assistant_or_replay_fields() {
        for name in RESERVED_ASSISTANT_FIELDS {
            let field = WireFieldName::new(*name).unwrap();
            let dialect = ChatCompletionsDialect::generic();
            for invalid in [
                dialect.clone().with_reasoning_input_field(field.clone()),
                dialect.clone().with_reasoning_output_field(field.clone()),
                dialect.with_reasoning_output_fields([WireFieldName::new("first").unwrap(), field]),
            ] {
                assert_eq!(
                    invalid.validate_reasoning_configuration(),
                    Err(DialectError::ReservedAssistantFieldName)
                );
            }
        }
        let details = WireFieldName::new("details").unwrap();
        let dialect = ChatCompletionsDialect::generic()
            .with_replayable_reasoning_details_field(details.clone())
            .unwrap();
        for invalid in [
            dialect.clone().with_reasoning_input_field(details.clone()),
            dialect.with_reasoning_output_fields([WireFieldName::new("first").unwrap(), details]),
        ] {
            assert_eq!(
                invalid.validate_reasoning_configuration(),
                Err(DialectError::ConflictingReasoningDetailsField)
            );
        }
    }
}
