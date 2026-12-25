//! Curated Google Vertex AI Gemini provider facade.

crate::selectors::vendor_selectors! {
    VERTEX_GEMINI_SLOT;
    /// Select a Google Vertex AI Gemini text embedding model using the shared Vertex Gemini provider.
    embedding: EmbeddingSelector,
    /// Select a Google Vertex AI Imagen model using the shared Vertex Gemini provider.
    image: ImageSelector,
    /// Select a Google Vertex AI Veo video generation model using the shared Vertex Gemini provider.
    video: VideoSelector,
}

pub use siumai_provider_gemini::vertex::{
    GeminiGenerateContentCacheControl, GeminiGenerateContentCacheControlMode,
    GeminiGenerateContentGoogleSearchConfig, GeminiGenerateContentHarmBlockMethod,
    GeminiGenerateContentHarmBlockThreshold, GeminiGenerateContentHarmCategory,
    GeminiGenerateContentHostedTool, GeminiGenerateContentMediaProcessing,
    GeminiGenerateContentMediaProcessingMode, GeminiGenerateContentMediaResolution,
    GeminiGenerateContentPhishBlockThreshold, GeminiGenerateContentSafetySetting,
    GeminiGenerateContentSearchTypes, GeminiGenerateContentThinking,
    GeminiGenerateContentThinkingLevel, VERTEX_GEMINI_PROVIDER_ID, VertexGeminiAccessToken,
    VertexGeminiConfigError, VertexGeminiCredential, VertexGeminiCredentialError,
    VertexGeminiEmbeddingModel, VertexGeminiEndpointError, VertexGeminiGenerateContentControls,
    VertexGeminiGenerateContentOptions, VertexGeminiImageModel, VertexGeminiImageOptions,
    VertexGeminiLanguageModel, VertexGeminiPersonGeneration, VertexGeminiProfileError,
    VertexGeminiProvider, VertexGeminiProviderBuilder, VertexGeminiTokenSource, VertexVeoOptions,
};

/// Model identifiers from the Vertex Gemini language catalog.
pub mod models {
    pub use siumai_provider_gemini::{
        GEMINI_3_5_FLASH, GEMINI_3_5_FLASH_LITE, GEMINI_3_6_FLASH, GEMINI_3_7_FLASH,
        GEMINI_3_8_FLASH, GEMINI_4_ARGON, GEMINI_4_CARBON, GEMINI_4_HYDROGEN, GEMINI_4_NEON,
        GEMINI_HELIUM,
    };
}

/// Typed Google Vertex AI Gemini, Imagen, and Veo request options.
pub mod options {
    pub use siumai_provider_gemini::vertex::{
        GeminiGenerateContentCacheControl, GeminiGenerateContentCacheControlMode,
        GeminiGenerateContentGoogleSearchConfig, GeminiGenerateContentHarmBlockMethod,
        GeminiGenerateContentHarmBlockThreshold, GeminiGenerateContentHarmCategory,
        GeminiGenerateContentHostedTool, GeminiGenerateContentMediaProcessing,
        GeminiGenerateContentMediaProcessingMode, GeminiGenerateContentMediaResolution,
        GeminiGenerateContentPhishBlockThreshold, GeminiGenerateContentSafetySetting,
        GeminiGenerateContentSearchTypes, GeminiGenerateContentThinking,
        GeminiGenerateContentThinkingLevel, VertexGeminiGenerateContentControls,
        VertexGeminiGenerateContentOptions, VertexGeminiImageOptions, VertexGeminiPersonGeneration,
        VertexVeoOptions,
    };
}
