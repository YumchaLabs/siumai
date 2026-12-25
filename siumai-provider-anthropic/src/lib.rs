//! Native Anthropic provider integration for Siumai.
//!
//! This crate owns Anthropic identity, authentication, official endpoint policy,
//! typed Messages options, durable prompt-cache annotations, model catalog introspection,
//! and provider-native resource APIs. Canonical Anthropic Messages wire semantics
//! and reusable execution live in the protocol and compatible-engine crates.
//!
//! Use `provider.models().list(AnthropicModelListRequest::new()).await?` or
//! `provider.models().retrieve(id).await?` through [`AnthropicProvider::models`].
//! [`siumai_core::list_all_models`] follows forward cursors on the same provider.
#![deny(unsafe_code)]

mod annotations;
mod auth;
mod metadata;
mod models;
mod options;
mod profile;
mod projection;
mod provider;
mod request_policy;
pub mod resources;
#[cfg(feature = "vertex")]
pub mod vertex;

pub use annotations::{
    AnthropicAnnotationResolver, AnthropicCacheTtl, AnthropicContentOptions,
    AnthropicFileReference, AnthropicMessageCache, AnthropicMessageFile, AnthropicToolOptions,
    AnthropicToolSpecError,
};
pub use auth::{AnthropicCredential, AnthropicCredentialError};
pub use metadata::{
    AnthropicAssignedInferenceGeo, AnthropicAssignedServiceTier, AnthropicAssignedSpeed,
    AnthropicLanguageResponseExt, AnthropicResponseMetadata, AnthropicResponseMetadataError,
    AnthropicResponseUsage,
};
pub use models::{
    CLAUDE_FABLE_5, CLAUDE_FABLE_5_1, CLAUDE_FABLE_5_2, CLAUDE_HAIKU_4_5,
    CLAUDE_HAIKU_4_5_20251001, CLAUDE_HAIKU_5_5, CLAUDE_MYTHOS_5, CLAUDE_MYTHOS_5_1,
    CLAUDE_MYTHOS_5_2, CLAUDE_MYTHOS_PREVIEW, CLAUDE_OPUS_4_1_20250805, CLAUDE_OPUS_4_5,
    CLAUDE_OPUS_4_5_20251101, CLAUDE_OPUS_4_6, CLAUDE_OPUS_4_7, CLAUDE_OPUS_4_8, CLAUDE_OPUS_5,
    CLAUDE_OPUS_5_5, CLAUDE_OPUS_5_6, CLAUDE_SONNET_4_5, CLAUDE_SONNET_4_5_20250929,
    CLAUDE_SONNET_4_6, CLAUDE_SONNET_5, CLAUDE_SONNET_5_5, CLAUDE_SONNET_5_6, current_models,
};
pub use options::{AnthropicMessagesOptions, AnthropicThinking, AnthropicTokenCountOptions};
pub use profile::AnthropicProfileError;
pub use provider::{
    AnthropicConfigError, AnthropicLanguageModel, AnthropicProvider, AnthropicProviderBuilder,
};
pub use resources::{
    AnthropicModelInfo, AnthropicModelListPage, AnthropicModelListRequest, AnthropicModels,
};
pub use siumai_protocol_anthropic::messages::{
    AdvisorToolOptions, AnthropicHostedToolBlockRef, AnthropicHostedToolResultKind,
    AnthropicHostedToolResultRef, AnthropicMcpToolListingRef, AnthropicMcpToolUseRef,
    AnthropicOpaqueContentExt, AnthropicServerToolUseRef, AnthropicTool, AnthropicToolReference,
    ClearThinkingEdit, ClearThinkingKeep, ClearToolInputs, ClearToolUsesEdit, CompactionEdit,
    ComputerToolOptions, ContainerSkill, ContainerSkillType, ContextManagement,
    ContextManagementEdit, ContextManagementTrigger, FallbackOutputConfig, InferenceGeo,
    InferenceSpeed, McpAuthorizationToken, McpServer, McpToolConfig, McpToolsetOptions,
    MessagesCodecError, MessagesContainer, MessagesDecodeMode, MessagesIterationCacheCreation,
    MessagesMetadata, MessagesServiceTierPreference, MessagesUsageIteration,
    MessagesUsageIterationKind, MidConversationToolChange, OPAQUE_TRUNCATED_TOOL_CALL_KIND,
    OnDemandCompaction, OutputEffort, ResponseInclusion, ServerFallback, ServerFallbacks,
    TextEditorToolOptions, ThinkingBlockBinding, ThinkingDisplay, ThinkingPrefixMismatchBehavior,
    TokenTaskBudget, ToolCaller, UserLocation, WebFetchToolOptions, WebSearchToolOptions,
    decode_truncated_tool_call,
};

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod tests;
