//! Curated Volcengine provider facade for the ARK platform.

crate::selectors::vendor_selectors! {
    VOLCENGINE_SLOT;
    /// Select a Volcengine ARK image model using `ARK_API_KEY`.
    image: ImageSelector,
    /// Select a Volcengine ARK video generation model using `ARK_API_KEY`.
    video: VideoSelector,
}

pub use siumai_providers_compat::volcengine::{
    ARK_IMAGE_API_MODE, ArkGeneratedImage, ArkImageInput, ArkImageModel, ArkImageRequest,
    ArkImageResponse, ArkImageResponseFormat, ArkImages, ArkMediaSource, ArkMediaUrlWire,
    ArkVideoAudioRole, ArkVideoContent, ArkVideoCreateRequest, ArkVideoCreateResult,
    ArkVideoDeleteResult, ArkVideoImageRole, ArkVideoOmniReferenceTaskType, ArkVideoOutputFormat,
    ArkVideoResolution, ArkVideoServiceTier, ArkVideoTask, ArkVideoTaskContent, ArkVideoTaskId,
    ArkVideoTaskList, ArkVideoTaskListQuery, ArkVideoTaskStatus, ArkVideoTasks, ArkVideoUsage,
    ArkVideoVideoRole, BearerCredential, CHAT_SOURCE, CredentialRequest, CredentialSourceError,
    DEFAULT_BASE_URL, DynamicCredentialSource, MODEL_LIFECYCLE_SOURCE, MODEL_SOURCE, PLATFORM_ID,
    PROVIDER_ID, REASONING_SOURCE, RESPONSES_SOURCE, VERIFIED_ON, VolcengineConfigError,
    VolcengineCredential, VolcengineLanguageApi, VolcengineLanguageModel, VolcengineProfileError,
    VolcengineProvider, VolcengineProviderBuilder, VolcengineRegion,
};

/// Known Volcengine ARK model identifier constants.
pub mod models {
    pub use siumai_providers_compat::volcengine::models::*;
}

/// Typed Volcengine ARK options for Chat, Responses, images, caching, thinking, and MCP tools.
pub mod options {
    pub use siumai_providers_compat::volcengine::{
        ARK_BETA_IMAGE_PROCESS_HEADER, ARK_BETA_KNOWLEDGE_SEARCH_HEADER, ARK_BETA_MCP_HEADER,
        ArkCaching, ArkCachingType, ArkChatOptions, ArkImageOptions, ArkImageOutputFormat,
        ArkMcpApproval, ArkMcpTool, ArkOptimizePromptMode, ArkReasoningEffort, ArkResponsesOptions,
        ArkResponsesTool, ArkSequentialImageGeneration, ArkThinking, ArkThinkingType,
    };
}
