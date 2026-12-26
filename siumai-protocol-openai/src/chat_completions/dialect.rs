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

/// Policy for handling mid-stream `id` or `model` changes across Chat Completions chunks.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum ChatCompletionsStreamIdentityPolicy {
    /// Reject conflicting non-empty response `id` or `model` values across chunks (default on
    /// [`ChatCompletionsDialect::generic`]).
    #[default]
    Strict,
    /// Preserve the first established response `id` and `model` and attach a deduplicated
    /// sanitized [`siumai_core::Warning`] instead of failing the stream (default on
    /// [`ChatCompletionsDialect::openai_compatible`]).
    PreserveFirst,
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

/// Controls handling of structured `thinking` content blocks inside Chat Completions
/// message `content` arrays (for example Mistral reasoning models).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum ContentThinkingMode {
    /// Do not decode `thinking` content blocks into `ContentPart::Reasoning` and do not replay
    /// assistant reasoning as content-array blocks.
    #[default]
    Disabled,
    /// Decode `{"type":"thinking", ...}` content blocks into `ContentPart::Reasoning`, without
    /// changing outbound assistant reasoning replay.
    DecodeOnly,
    /// Decode `{"type":"thinking", ...}` content blocks and replay assistant
    /// `ContentPart::Reasoning` parts as Mistral-style `thinking` blocks in the `content` array.
    MistralContentBlocks,
}

/// Controls whether `completion_tokens` already includes `completion_tokens_details.reasoning_tokens`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum ReasoningTokenAccounting {
    /// `completion_tokens` includes `reasoning_tokens` (standard OpenAI accounting).
    #[default]
    IncludedInCompletion,
    /// `completion_tokens` excludes `reasoning_tokens` (for example DeepInfra), so total output
    /// tokens equal `completion_tokens + reasoning_tokens`.
    ExcludedFromCompletion,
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
    content_thinking_mode: ContentThinkingMode,
    reasoning_token_accounting: ReasoningTokenAccounting,
    multipart_tool_results: bool,
    top_k: bool,
    cache_read_tokens_field: Option<WireFieldName>,
    cache_write_tokens_field: Option<WireFieldName>,
    max_output_tokens_field: MaxOutputTokensField,
    function_tool_strict: Option<bool>,
    stream_usage: bool,
    stream_choice_usage: bool,
    stream_end_policy: ChatCompletionsStreamEndPolicy,
    stream_identity_policy: ChatCompletionsStreamIdentityPolicy,
    allow_done_without_finish_reason: bool,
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
            content_thinking_mode: ContentThinkingMode::Disabled,
            reasoning_token_accounting: ReasoningTokenAccounting::IncludedInCompletion,
            multipart_tool_results: false,
            top_k: false,
            cache_read_tokens_field: None,
            cache_write_tokens_field: None,
            max_output_tokens_field: MaxOutputTokensField::MaxTokens,
            function_tool_strict: None,
            stream_usage: true,
            stream_choice_usage: false,
            stream_end_policy: ChatCompletionsStreamEndPolicy::default(),
            stream_identity_policy: ChatCompletionsStreamIdentityPolicy::default(),
            allow_done_without_finish_reason: false,
        }
    }
}

impl ChatCompletionsDialect {
    pub fn generic() -> Self {
        Self::default()
    }

    /// Read common reasoning aliases, decode `thinking` content blocks, replay assistant
    /// reasoning as `reasoning_content`, accept clean SSE EOF after `finish_reason`, allow
    /// `[DONE]` to complete a stream that omitted `finish_reason`, and preserve the first
    /// established stream `id`/`model` with a warning on relay drift. All other settings follow
    /// [`Self::generic`].
    pub fn openai_compatible() -> Self {
        let primary = WireFieldName("reasoning_content".into());
        Self::generic()
            .with_reasoning_input_field(primary.clone())
            .with_reasoning_output_fields([primary, WireFieldName("reasoning".into())])
            .with_content_thinking_mode(ContentThinkingMode::DecodeOnly)
            .with_stream_end_policy(ChatCompletionsStreamEndPolicy::DoneOrCleanEofAfterFinishReason)
            .with_stream_identity_policy(ChatCompletionsStreamIdentityPolicy::PreserveFirst)
            .with_allow_done_without_finish_reason(true)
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

    /// Select how `thinking` content blocks inside `content` arrays are decoded and replayed.
    pub fn with_content_thinking_mode(mut self, mode: ContentThinkingMode) -> Self {
        self.content_thinking_mode = mode;
        self
    }

    /// Select how `completion_tokens_details.reasoning_tokens` relates to `completion_tokens`.
    pub fn with_reasoning_token_accounting(mut self, accounting: ReasoningTokenAccounting) -> Self {
        self.reasoning_token_accounting = accounting;
        self
    }

    /// Allow encoding `ToolOutcome::Parts` as content-part arrays in `role: "tool"` messages.
    pub fn with_multipart_tool_results(mut self, supported: bool) -> Self {
        self.multipart_tool_results = supported;
        self
    }

    /// Allow encoding canonical `GenerationConfig::top_k` as top-level `top_k`.
    pub fn with_top_k(mut self, supported: bool) -> Self {
        self.top_k = supported;
        self
    }

    /// Select the explicit wire evidence that completes an established stream.
    ///
    /// Keep the default on [`Self::generic`] for official OpenAI Chat Completions.
    /// The clean-EOF policy still requires a complete SSE frame plus a decoded
    /// `finish_reason`.
    pub fn with_stream_end_policy(mut self, policy: ChatCompletionsStreamEndPolicy) -> Self {
        self.stream_end_policy = policy;
        self
    }

    /// Select how mid-stream changes to response `id` or `model` are handled.
    ///
    /// [`Self::generic`] defaults to [`ChatCompletionsStreamIdentityPolicy::Strict`], while
    /// [`Self::openai_compatible`] defaults to
    /// [`ChatCompletionsStreamIdentityPolicy::PreserveFirst`].
    pub fn with_stream_identity_policy(
        mut self,
        policy: ChatCompletionsStreamIdentityPolicy,
    ) -> Self {
        self.stream_identity_policy = policy;
        self
    }

    /// Allow a `[DONE]` sentinel to complete a stream even when no `finish_reason` chunk arrived.
    ///
    /// Keep this disabled on [`Self::generic`] for official OpenAI Chat Completions. When
    /// enabled (as in [`Self::openai_compatible`]), a `[DONE]` sentinel without an earlier
    /// `finish_reason` infers `tool_calls` if tool calls were accumulated, or `stop` otherwise.
    pub fn with_allow_done_without_finish_reason(mut self, supported: bool) -> Self {
        self.allow_done_without_finish_reason = supported;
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

    /// Return the configured `thinking` content-block handling mode.
    pub fn content_thinking_mode(&self) -> ContentThinkingMode {
        self.content_thinking_mode
    }

    /// Return the configured reasoning-token accounting mode.
    pub fn reasoning_token_accounting(&self) -> ReasoningTokenAccounting {
        self.reasoning_token_accounting
    }

    /// Return whether `ToolOutcome::Parts` may be encoded as multimodal content-part arrays.
    pub fn supports_multipart_tool_results(&self) -> bool {
        self.multipart_tool_results
    }

    /// Return whether canonical `GenerationConfig::top_k` may be emitted on the wire.
    pub fn supports_top_k(&self) -> bool {
        self.top_k
    }

    /// Return the configured Chat Completions stream-end evidence policy.
    pub fn stream_end_policy(&self) -> ChatCompletionsStreamEndPolicy {
        self.stream_end_policy
    }

    /// Return the configured Chat Completions stream-identity drift policy.
    pub const fn stream_identity_policy(&self) -> ChatCompletionsStreamIdentityPolicy {
        self.stream_identity_policy
    }

    /// Return whether a `[DONE]` sentinel may complete a stream that omitted `finish_reason`.
    pub const fn allows_done_without_finish_reason(&self) -> bool {
        self.allow_done_without_finish_reason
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
            dialect.stream_end_policy(),
            ChatCompletionsStreamEndPolicy::DoneOrCleanEofAfterFinishReason
        );
        assert_eq!(
            dialect.stream_identity_policy(),
            ChatCompletionsStreamIdentityPolicy::PreserveFirst
        );
        assert!(dialect.allows_done_without_finish_reason());
        assert_eq!(
            ChatCompletionsDialect::generic().stream_end_policy(),
            ChatCompletionsStreamEndPolicy::DoneSentinel
        );
        assert_eq!(
            ChatCompletionsDialect::generic().stream_identity_policy(),
            ChatCompletionsStreamIdentityPolicy::Strict
        );
        assert!(!ChatCompletionsDialect::generic().allows_done_without_finish_reason());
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
