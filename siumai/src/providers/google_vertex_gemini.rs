//! Curated Google Vertex AI Gemini provider facade.

pub use siumai_provider_gemini::vertex::{
    GeminiGenerateContentThinking, GeminiGenerateContentThinkingLevel, VERTEX_GEMINI_PROVIDER_ID,
    VertexGeminiAccessToken, VertexGeminiConfigError, VertexGeminiCredential,
    VertexGeminiCredentialError, VertexGeminiEmbeddingModel, VertexGeminiEndpointError,
    VertexGeminiGenerateContentOptions, VertexGeminiImageModel, VertexGeminiLanguageModel,
    VertexGeminiProfileError, VertexGeminiProvider, VertexGeminiProviderBuilder,
    VertexGeminiTokenSource,
};

pub mod options {
    pub use siumai_provider_gemini::vertex::{
        GeminiGenerateContentThinking, GeminiGenerateContentThinkingLevel,
        VertexGeminiGenerateContentOptions,
    };
}
