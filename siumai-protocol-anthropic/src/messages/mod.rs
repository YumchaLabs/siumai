//! Canonical Anthropic Messages wire codec.
//!
//! This module maps requests and responses between the Anthropic Messages
//! protocol and provider-neutral language types, and projects stream events
//! in both directions. It intentionally owns no credentials, endpoints, HTTP
//! execution, retries, model catalog, or provider construction.

mod annotations;
mod compaction;
mod error;
mod inbound;
mod native_content;
mod options;
mod request;
mod response;
mod rules;
mod sse;
mod stream;
mod wire;

pub use annotations::{
    AnthropicToolReference, CacheControl, CacheTtl, ContentNodeOptions, CustomToolConstraints,
    MessageNodeOptions, MessagesAnnotationResolver, MessagesFileBlock, MessagesFileReference,
    MidConversationToolChange, NoMessagesAnnotations, ToolNodeOptions,
};
pub use compaction::{OnDemandCompaction, validate_compaction_request};
pub use error::MessagesCodecError;
pub use inbound::{DecodedMessagesRequest, MAX_INBOUND_REQUEST_BYTES, decode_messages_request};
pub use native_content::{
    AnthropicHostedToolBlockRef, AnthropicHostedToolResultKind, AnthropicHostedToolResultRef,
    AnthropicMcpToolListingRef, AnthropicMcpToolUseRef, AnthropicOpaqueContentExt,
    AnthropicServerToolUseRef,
};
pub use options::{
    AdvisorToolOptions, AnthropicTool, ClearThinkingEdit, ClearThinkingKeep, ClearToolInputs,
    ClearToolUsesEdit, CompactionEdit, ComputerToolOptions, ContainerSkill, ContainerSkillType,
    ContextManagement, ContextManagementEdit, ContextManagementTrigger, FallbackOutputConfig,
    InferenceGeo, InferenceSpeed, McpAuthorizationToken, McpServer, McpToolConfig,
    McpToolsetOptions, MessagesAssignedServiceTier, MessagesContainer, MessagesMetadata,
    MessagesRequestOptions, MessagesServiceTierPreference, MessagesTokenCountOptions, OutputEffort,
    ResponseInclusion, ServerFallback, ServerFallbacks, TextEditorToolOptions,
    ThinkingBlockBinding, ThinkingConfig, ThinkingDisplay, ThinkingPrefixMismatchBehavior,
    TokenTaskBudget, ToolCaller, UserLocation, WebFetchToolOptions, WebSearchToolOptions,
};
pub use request::{
    anthropic_tool_anchor_schema, encode_count_tokens_request,
    encode_count_tokens_request_for_scope_with_resolver_and_rules,
    encode_count_tokens_request_with_resolver_and_rules, encode_request, encode_request_for_scope,
    encode_request_for_scope_with_resolver, encode_request_for_scope_with_resolver_and_rules,
    encode_request_with_resolver, encode_request_with_resolver_and_rules,
    encode_request_with_rules, is_protected_option_field, resolve_effective_reasoning,
};
pub use response::{
    MessagesDecodeMode, decode_response, decode_response_with_mode, decode_truncated_tool_call,
};
pub use rules::{
    CacheControlWireStyle, MessagesEncodingRuleError, MessagesEncodingRules,
    MidConversationSystemEncoding, TemperatureEncodingRule,
};
pub use sse::{
    MessagesProjectionMode, MessagesSseEncoder, encode_messages_response,
    encode_messages_response_with_mode,
};
pub use stream::MessagesStreamDecoder;
pub use wire::{
    MessagesIterationCacheCreation, MessagesUsageIteration, MessagesUsageIterationKind,
};

/// Stable protocol identity used for native replay provenance.
pub const PROTOCOL_ID: &str = "anthropic-messages";

/// Stable API-mode identity for the Messages operation.
pub const API_MODE_ID: &str = "messages";

/// Anthropic Messages request target relative to a configured API base.
pub const MESSAGES_TARGET: &str = "messages";

/// Anthropic token-count target relative to a configured API base.
pub const MESSAGES_COUNT_TOKENS_TARGET: &str = "messages/count_tokens";

/// Opaque-item kind used for exact Anthropic content-block replay.
pub const OPAQUE_CONTENT_BLOCK_KIND: &str = "anthropic.messages.content-block";

/// Opaque-item kind used for bounded truncated tool calls after `max_tokens` exhaustion.
pub const OPAQUE_TRUNCATED_TOOL_CALL_KIND: &str = "anthropic.messages.truncated_tool_call";

#[cfg(test)]
mod inbound_tests;
#[cfg(test)]
mod request_contract_tests;
#[cfg(test)]
mod response_contract_tests;
#[cfg(test)]
mod sse_tests;
#[cfg(test)]
mod tests;
