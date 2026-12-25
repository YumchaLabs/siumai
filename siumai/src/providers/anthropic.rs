//! Curated Anthropic provider facade.

pub use siumai_provider_anthropic::{
    AnthropicAssignedInferenceGeo, AnthropicAssignedServiceTier, AnthropicAssignedSpeed,
    AnthropicConfigError, AnthropicCredential, AnthropicCredentialError, AnthropicLanguageModel,
    AnthropicLanguageResponseExt, AnthropicProfileError, AnthropicProvider,
    AnthropicProviderBuilder, AnthropicResponseMetadata, AnthropicResponseMetadataError,
    AnthropicResponseUsage,
};

/// Known Anthropic Claude model ID constants and current model advisories.
pub mod models {
    pub use siumai_provider_anthropic::{
        CLAUDE_FABLE_5, CLAUDE_FABLE_5_1, CLAUDE_FABLE_5_2, CLAUDE_HAIKU_4_5,
        CLAUDE_HAIKU_4_5_20251001, CLAUDE_HAIKU_5_5, CLAUDE_MYTHOS_5, CLAUDE_MYTHOS_5_1,
        CLAUDE_MYTHOS_5_2, CLAUDE_MYTHOS_PREVIEW, CLAUDE_OPUS_4_1_20250805, CLAUDE_OPUS_4_5,
        CLAUDE_OPUS_4_5_20251101, CLAUDE_OPUS_4_6, CLAUDE_OPUS_4_7, CLAUDE_OPUS_4_8, CLAUDE_OPUS_5,
        CLAUDE_OPUS_5_5, CLAUDE_OPUS_5_6, CLAUDE_SONNET_4_5, CLAUDE_SONNET_4_5_20250929,
        CLAUDE_SONNET_4_6, CLAUDE_SONNET_5, CLAUDE_SONNET_5_5, CLAUDE_SONNET_5_6, current_models,
    };
}

/// Enable short thinking titles on a Messages call. The provider adds the beta header.
///
/// ```
/// use siumai::anthropic::{messages::ThinkingDisplay, models, options::{AnthropicMessagesOptions, AnthropicThinking}};
///
/// let thinking = AnthropicThinking::adaptive().with_display(ThinkingDisplay::Titles);
/// let options = AnthropicMessagesOptions::new().with_thinking(thinking);
/// assert_eq!(models::CLAUDE_OPUS_5_6, "claude-opus-5-6");
/// assert_eq!(models::CLAUDE_SONNET_5_6, "claude-sonnet-5-6");
/// ```
pub mod options {
    pub use siumai_provider_anthropic::{
        AnthropicMessagesOptions, AnthropicThinking, AnthropicTokenCountOptions,
    };
}

/// Message, content, and tool annotations for Anthropic prompt caching and files.
pub mod annotations {
    pub use siumai_provider_anthropic::{
        AnthropicAnnotationResolver, AnthropicCacheTtl, AnthropicContentOptions,
        AnthropicFileReference, AnthropicMessageCache, AnthropicMessageFile, AnthropicToolOptions,
        AnthropicToolSpecError,
    };
}

/// Anthropic Messages hosted tools, context management, thinking, and codec types.
pub mod messages {
    pub use siumai_provider_anthropic::{
        AdvisorToolOptions, AnthropicHostedToolBlockRef, AnthropicHostedToolResultKind,
        AnthropicHostedToolResultRef, AnthropicMcpToolListingRef, AnthropicMcpToolUseRef,
        AnthropicOpaqueContentExt, AnthropicServerToolUseRef, AnthropicTool,
        AnthropicToolReference, ClearThinkingEdit, ClearThinkingKeep, ClearToolInputs,
        ClearToolUsesEdit, CompactionEdit, ComputerToolOptions, ContainerSkill, ContainerSkillType,
        ContextManagement, ContextManagementEdit, ContextManagementTrigger, FallbackOutputConfig,
        InferenceGeo, InferenceSpeed, McpAuthorizationToken, McpServer, McpToolConfig,
        McpToolsetOptions, MessagesCodecError, MessagesContainer, MessagesDecodeMode,
        MessagesIterationCacheCreation, MessagesMetadata, MessagesServiceTierPreference,
        MessagesUsageIteration, MessagesUsageIterationKind, MidConversationToolChange,
        OPAQUE_TRUNCATED_TOOL_CALL_KIND, OnDemandCompaction, OutputEffort, ResponseInclusion,
        ServerFallback, ServerFallbacks, TextEditorToolOptions, ThinkingBlockBinding,
        ThinkingDisplay, ThinkingPrefixMismatchBehavior, TokenTaskBudget, ToolCaller, UserLocation,
        WebFetchToolOptions, WebSearchToolOptions, decode_truncated_tool_call,
    };
}

/// Anthropic-native resource APIs (models, files, message batches, tokens, and skills).
pub mod resources {
    pub use siumai_provider_anthropic::resources::{
        AnthropicBatchDeleteResult, AnthropicBatchItem, AnthropicBatchList,
        AnthropicBatchListQuery, AnthropicBatchProcessingStatus, AnthropicBatchRequest,
        AnthropicBatchRequestCounts, AnthropicBatchResult, AnthropicBatchResultBody,
        AnthropicBatchResultStatus, AnthropicBatchResultsDecodeError, AnthropicBatchResultsDecoder,
        AnthropicBatchResultsStream, AnthropicBatchResultsStreamError, AnthropicFile,
        AnthropicFileDeleteResult, AnthropicFileList, AnthropicFileListQuery, AnthropicFileUpload,
        AnthropicFiles, AnthropicMessageBatch, AnthropicMessageBatches, AnthropicModelInfo,
        AnthropicModelListPage, AnthropicModelListRequest, AnthropicModels, AnthropicSkill,
        AnthropicSkillDeleteResult, AnthropicSkillFile, AnthropicSkillList,
        AnthropicSkillListQuery, AnthropicSkillResponseType, AnthropicSkillSource,
        AnthropicSkillUpload, AnthropicSkillUploadResult, AnthropicSkillVersion,
        AnthropicSkillVersionDeleteResult, AnthropicSkillVersionList,
        AnthropicSkillVersionListQuery, AnthropicSkillVersionUpload, AnthropicSkills,
        AnthropicTokenCount, AnthropicTokens,
    };
}
