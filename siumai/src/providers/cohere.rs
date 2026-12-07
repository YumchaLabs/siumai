//! Curated Cohere v2 Chat, embedding, rerank, and audio transcription provider facade.

pub use siumai_providers_compat::cohere::{
    CohereConfigError, CohereEmbeddingModel, CohereLanguageModel, CohereProfile,
    CohereProfileError, CohereProvider, CohereProviderBuilder, CohereRerankModel,
    CohereTranscriptionRequest, CohereTranscriptions,
};

pub mod models {
    pub use siumai_providers_compat::cohere::models::*;
}

pub mod options {
    pub use siumai_providers_compat::cohere::provider_options::{
        CohereChatOptions, CohereDocument, CohereEmbeddingInputType, CohereEmbeddingOptions,
        CohereEmbeddingTruncate, CohereRerankOptions, CohereResponseFormat, CohereSafetyMode,
        CohereThinking, CohereToolPlan,
    };
}
