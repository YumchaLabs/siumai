//! Curated Google Gemini provider facade.

crate::selectors::vendor_selectors! {
    GOOGLE_SLOT;
    /// Select a Google Gemini embedding model using the shared Gemini provider.
    embedding: EmbeddingSelector,
    /// Select a Google Gemini image model using the shared Gemini provider.
    image: ImageSelector,
    /// Select a Google Gemini speech model using the shared Gemini provider.
    speech: SpeechSelector,
    /// Select a Google Veo video generation model using the shared Gemini provider.
    video: VideoSelector,
}

pub use siumai_provider_gemini::{
    GEMINI_EMBEDDING_API_MODE_ID, GEMINI_GENERATE_CONTENT_API_MODE_ID,
    GEMINI_MULTIMODAL_EMBEDDING_API_MODE_ID, GEMINI_SPEECH_API_MODE_ID, GeminiCachedContent,
    GeminiCachedContentExpiration, GeminiCachedContentListQuery, GeminiCachedContentName,
    GeminiCachedContentNameError, GeminiCachedContentPage, GeminiCachedContentUsageMetadata,
    GeminiCachedContents, GeminiConfigError, GeminiCreateCachedContentRequest, GeminiCredential,
    GeminiDecodedGenerateContent, GeminiDecodedInteraction, GeminiDownloadUri,
    GeminiEmbeddingContentPart, GeminiEmbeddingModalityUsage, GeminiEmbeddingModel,
    GeminiEmbeddingOptions, GeminiEmbeddingTaskType, GeminiFile, GeminiFileListQuery,
    GeminiFileName, GeminiFileNameError, GeminiFilePage, GeminiFilePollOptions,
    GeminiFileProcessingError, GeminiFileSource, GeminiFileState, GeminiFileUploadRequest,
    GeminiFiles, GeminiGenerateContentCacheControl, GeminiGenerateContentCacheControlMode,
    GeminiGenerateContentControls, GeminiGenerateContentGoogleSearchConfig,
    GeminiGenerateContentHarmBlockMethod, GeminiGenerateContentHarmBlockThreshold,
    GeminiGenerateContentHarmCategory, GeminiGenerateContentHostedTool,
    GeminiGenerateContentMediaProcessing, GeminiGenerateContentMediaProcessingMode,
    GeminiGenerateContentMediaResolution, GeminiGenerateContentModel, GeminiGenerateContentOptions,
    GeminiGenerateContentPhishBlockThreshold, GeminiGenerateContentSafetySetting,
    GeminiGenerateContentSearchTypes, GeminiGenerateContentServiceTier,
    GeminiGenerateContentThinking, GeminiGenerateContentThinkingLevel, GeminiGeneratedVideo,
    GeminiGeneratedVideoUri, GeminiImageBackground, GeminiImageModel, GeminiInteractionStatus,
    GeminiLanguageModel, GeminiModelInfo, GeminiModelListPage, GeminiModelListRequest,
    GeminiModels, GeminiMultimodalEmbeddingModel, GeminiMultimodalEmbeddingRequest,
    GeminiMultimodalEmbeddingResponse, GeminiProfile, GeminiProfileError, GeminiProvider,
    GeminiProviderBuilder, GeminiSpeechModel, GeminiSpeechOptions, GeminiSpeechStyle, GeminiVeo,
    GeminiVeoAspectRatio, GeminiVeoConfig, GeminiVeoFailure, GeminiVeoImage, GeminiVeoOperation,
    GeminiVeoOperationMetadata, GeminiVeoOperationRef, GeminiVeoOperationState,
    GeminiVeoPersonGeneration, GeminiVeoRequest, GeminiVeoResolution, GeminiVeoResult,
    GeminiVeoSource, GeminiVideoModel,
};

/// Known Google Gemini, embedding, TTS, image, and Veo model constants.
pub mod models {
    pub use siumai_provider_gemini::{
        GEMINI_2_5_FLASH_PREVIEW_TTS, GEMINI_2_5_PRO_PREVIEW_TTS, GEMINI_3_1_FLASH_IMAGE,
        GEMINI_3_1_FLASH_LITE_IMAGE, GEMINI_3_1_FLASH_TTS_PREVIEW, GEMINI_3_5_FLASH,
        GEMINI_3_5_FLASH_LITE, GEMINI_3_6_FLASH, GEMINI_3_7_FLASH, GEMINI_3_8_FLASH,
        GEMINI_3_8_FLASH_LITE_TTS, GEMINI_3_8_FLASH_TTS, GEMINI_3_PRO_IMAGE, GEMINI_4_ARGON,
        GEMINI_4_CARBON, GEMINI_4_HYDROGEN, GEMINI_4_NEON, GEMINI_EMBEDDING_001,
        GEMINI_EMBEDDING_2, GEMINI_EMBEDDING_2_PREVIEW, GEMINI_HELIUM, GEMINI_NANO_BANANA_2_1,
        GEMINI_NANO_BANANA_3, VEO_2_0_GENERATE_001, VEO_3_0_FAST_GENERATE_001,
        VEO_3_0_GENERATE_001, VEO_3_1_FAST_GENERATE_PREVIEW, VEO_3_1_GENERATE,
        VEO_3_1_GENERATE_001, VEO_3_1_GENERATE_PREVIEW, VEO_3_1_LITE_GENERATE_PREVIEW,
        current_image_models, current_interactions_models,
    };
}

/// Typed Google Gemini options for Interactions, Generate Content, embeddings, images, and speech.
pub mod options {
    pub use siumai_provider_gemini::{
        GeminiEmbeddingOptions, GeminiEmbeddingTaskType, GeminiGenerateContentCacheControl,
        GeminiGenerateContentCacheControlMode, GeminiGenerateContentControls,
        GeminiGenerateContentGoogleSearchConfig, GeminiGenerateContentHarmBlockMethod,
        GeminiGenerateContentHarmBlockThreshold, GeminiGenerateContentHarmCategory,
        GeminiGenerateContentHostedTool, GeminiGenerateContentMediaProcessing,
        GeminiGenerateContentMediaProcessingMode, GeminiGenerateContentMediaResolution,
        GeminiGenerateContentOptions, GeminiGenerateContentPhishBlockThreshold,
        GeminiGenerateContentSafetySetting, GeminiGenerateContentSearchTypes,
        GeminiGenerateContentServiceTier, GeminiGenerateContentThinking,
        GeminiGenerateContentThinkingLevel, GeminiImageAspectRatio, GeminiImageOptions,
        GeminiImageSize, GeminiInteractionStorage, GeminiInteractionsControls,
        GeminiInteractionsHostedTool, GeminiInteractionsMcpServerTool, GeminiInteractionsOptions,
        GeminiInteractionsSearchType, GeminiInteractionsServiceTier,
        GeminiInteractionsVideoProcessing, GeminiInteractionsVideoProcessingMode,
        GeminiSpeechOptions, GeminiSpeechStyle, GeminiThinkingLevel, GeminiThinkingSummaries,
    };
}
