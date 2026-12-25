//! Curated Cohere v2 Chat, embedding, rerank, and audio transcription provider facade.

crate::selectors::vendor_selectors! {
    COHERE_SLOT;
    /// Select a Cohere embedding model using `COHERE_API_KEY`.
    embedding: EmbeddingSelector,
    /// Select a Cohere rerank model using `COHERE_API_KEY`.
    rerank: RerankSelector,
    /// Select a Cohere transcription model using `COHERE_API_KEY`.
    transcription: TranscriptionSelector,
}

pub use siumai_provider_cohere::{
    CohereConfigError, CohereEmbeddingInput, CohereEmbeddingModel, CohereEmbeddingPart,
    CohereEmbeddingResponse, CohereEmbeddingVectors, CohereLanguageModel, CohereModelInfo,
    CohereModelListPage, CohereModels, CohereProfile, CohereProfileError, CohereProvider,
    CohereProviderBuilder, CohereRerankModel, CohereTranscriptionModel, CohereTranscriptionOptions,
    CohereTranscriptionRequest, CohereTranscriptions,
};

pub mod models {
    pub use siumai_provider_cohere::models::*;
}

pub mod options {
    pub use siumai_provider_cohere::provider_options::{
        CohereChatOptions, CohereCitationMode, CohereCitationOptions, CohereDocument,
        CohereEmbeddingInputType, CohereEmbeddingOptions, CohereEmbeddingTruncate,
        CohereEmbeddingType, CohereRerankOptions, CohereResponseFormat, CohereSafetyMode,
        CohereThinking, CohereToolPlan, CohereTranscriptionOptions,
    };
}
