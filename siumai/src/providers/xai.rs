//! Curated xAI provider facade.

crate::selectors::vendor_selectors! {
    XAI_SLOT;
    /// Select an xAI image model using `XAI_API_KEY`.
    image: ImageSelector,
    /// Select an xAI speech model using `XAI_API_KEY`.
    speech: SpeechSelector,
    /// Select an xAI transcription model using `XAI_API_KEY`.
    transcription: TranscriptionSelector,
    /// Select an xAI Grok video generation model using `XAI_API_KEY`.
    video: VideoSelector,
}

pub use siumai_providers_compat::xai::providers::xai::{
    MEDIA_VERIFIED_ON, SPEECH_SOURCE, TRANSCRIPTION_SOURCE, VIDEO_SOURCE, VIDEO_VERIFIED_ON,
};
pub use siumai_providers_compat::xai::{
    CredentialSourceError, DynamicCredentialSource, XaiConfigError, XaiCredential, XaiDeletedFile,
    XaiFile, XaiFileContent, XaiFileId, XaiFileList, XaiFileListOptions, XaiFileOrder,
    XaiFileUpload, XaiFiles, XaiImageModel, XaiLanguageApi, XaiLanguageModel, XaiProvider,
    XaiProviderBuilder, XaiSpeechModel, XaiTranscriptionModel, XaiVideoArtifact,
    XaiVideoAspectRatio, XaiVideoCreateRequest, XaiVideoImage, XaiVideoJob, XaiVideoJobId,
    XaiVideoJobState, XaiVideoJobs, XaiVideoModel, XaiVideoResolution,
};
pub use siumai_providers_compat::{BearerCredential, CredentialRequest};

/// Known xAI Grok language, code, image, speech, transcription, and video model constants.
pub mod models {
    pub use siumai_providers_compat::xai::providers::xai::models::{
        OFFICIAL_SOURCE, VERIFIED_ON, code, hints, image, language, recommended, speech,
        transcription, video,
    };
}

/// Typed xAI options for Chat, Responses, reasoning, and live search.
pub mod options {
    pub use siumai_providers_compat::xai::{
        NewsSearchSource, RssSearchSource, SearchMode, SearchSource, WebSearchSource,
        XSearchSource, XaiChatOptions, XaiChatReasoningEffort, XaiReasoningSummary,
        XaiResponseInclude, XaiResponsesOptions, XaiResponsesReasoningEffort, XaiSearchParameters,
        XaiServiceTier,
    };
}

/// xAI hosted tools (web search, X search, file search, code execution, image generation, and MCP).
pub mod tools {
    pub use siumai_providers_compat::xai::tools::{
        XaiFileSearchTool, XaiImageGenerationAction, XaiMcpSecret, XaiMcpTool, XaiResponsesTool,
        XaiWebSearchLocation, XaiWebSearchTool, XaiXSearchTool, code_execution, file_search,
        image_generation, mcp, view_image, view_x_video, web_search, web_search_with, x_search,
        x_search_with,
    };
}
