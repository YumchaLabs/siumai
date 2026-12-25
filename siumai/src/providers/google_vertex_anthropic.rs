//! Curated Anthropic-on-Vertex provider facade.

pub use siumai_provider_anthropic::vertex::{
    GOOGLE_VERTEX_ANTHROPIC_REPLAY_AUDIENCE, GoogleVertexAnthropicConfigError,
    GoogleVertexAnthropicEndpointError, GoogleVertexAnthropicLanguageModel,
    GoogleVertexAnthropicProfileError, GoogleVertexAnthropicProvider,
    GoogleVertexAnthropicProviderBuilder, GoogleVertexCredential, GoogleVertexCredentialError,
    GoogleVertexTokenSource,
};

/// Known Claude-on-Vertex model identifier constants.
pub mod models {
    pub use siumai_provider_anthropic::vertex::{
        CLAUDE_FABLE_5, CLAUDE_FABLE_5_1, CLAUDE_FABLE_5_2, CLAUDE_HAIKU_4_5_20251001,
        CLAUDE_HAIKU_5_5, CLAUDE_MYTHOS_5, CLAUDE_MYTHOS_5_1, CLAUDE_MYTHOS_5_2,
        CLAUDE_OPUS_4_5_20251101, CLAUDE_OPUS_4_6, CLAUDE_OPUS_4_7, CLAUDE_OPUS_4_8, CLAUDE_OPUS_5,
        CLAUDE_OPUS_5_5, CLAUDE_OPUS_5_6, CLAUDE_SONNET_4_5_20250929, CLAUDE_SONNET_4_6,
        CLAUDE_SONNET_5, CLAUDE_SONNET_5_5, CLAUDE_SONNET_5_6, current_models,
    };
}

/// Typed Anthropic-on-Vertex Messages options, thinking controls, and context management.
pub mod options {
    pub use siumai_provider_anthropic::vertex::{
        ClearThinkingEdit, ClearThinkingKeep, ClearToolInputs, ClearToolUsesEdit, CompactionEdit,
        ContextManagement, ContextManagementEdit, ContextManagementTrigger,
        GoogleVertexAnthropicMessagesOptions, InferenceSpeed, MessagesMetadata, OnDemandCompaction,
        OutputEffort, ThinkingBlockBinding, ThinkingConfig, ThinkingDisplay,
        ThinkingPrefixMismatchBehavior, TokenTaskBudget,
    };
}

/// Node-scoped prompt-cache and tool annotations for Claude on Vertex AI.
pub mod annotations {
    pub use siumai_provider_anthropic::vertex::{
        GoogleVertexAnthropicAnnotationResolver, GoogleVertexAnthropicCacheTtl,
        GoogleVertexAnthropicContentCache, GoogleVertexAnthropicMessageCache,
        GoogleVertexAnthropicTool, GoogleVertexAnthropicToolOptions,
        GoogleVertexAnthropicToolSpecError,
    };
}

/// Hosted tool configuration types supported by Claude on Vertex AI.
pub mod tools {
    pub use siumai_provider_anthropic::vertex::{
        ComputerToolOptions, TextEditorToolOptions, WebSearchToolOptions,
    };
}
