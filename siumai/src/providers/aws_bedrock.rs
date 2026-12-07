//! Curated Amazon Bedrock provider facade.

pub use crate::transport::{AuthRefresh, CredentialRevision};
pub use siumai_provider_bedrock::{
    BEDROCK_CONVERSE_API_MODE_ID, BEDROCK_INVOKE_API_MODE_ID, BEDROCK_PROVIDER_ID,
    BEDROCK_RERANK_API_MODE_ID, BedrockCachePoint, BedrockCacheTtl, BedrockConfigError,
    BedrockConverseOptions, BedrockCredential, BedrockCredentialError, BedrockCredentialSource,
    BedrockEmbeddingDialect, BedrockEmbeddingInputType, BedrockEmbeddingModel,
    BedrockEmbeddingOptions, BedrockEmbeddingTruncate, BedrockEmbeddingType,
    BedrockGuardrailConfig, BedrockGuardrailStreamProcessingMode, BedrockGuardrailTrace,
    BedrockImageModel, BedrockImageOptions, BedrockImageQuality, BedrockImageStyle,
    BedrockLanguageModel, BedrockPerformanceLatency, BedrockProvider, BedrockProviderBuilder,
    BedrockReasoningConfig, BedrockReasoningEffort, BedrockRerankModel, BedrockRerankOptions,
    BedrockRerankPage, BedrockServiceTier, BedrockSigV4Credentials, BedrockToolResultContent,
};

pub mod models {
    pub use siumai_provider_bedrock::models::*;
}

pub mod options {
    pub use siumai_provider_bedrock::{
        BedrockConverseOptions, BedrockEmbeddingDialect, BedrockEmbeddingInputType,
        BedrockEmbeddingOptions, BedrockEmbeddingTruncate, BedrockEmbeddingType,
        BedrockGuardrailConfig, BedrockGuardrailStreamProcessingMode, BedrockGuardrailTrace,
        BedrockImageOptions, BedrockImageQuality, BedrockImageStyle, BedrockPerformanceLatency,
        BedrockReasoningConfig, BedrockReasoningEffort, BedrockRerankOptions, BedrockServiceTier,
    };
}

pub mod annotations {
    pub use siumai_provider_bedrock::{BedrockCachePoint, BedrockCacheTtl};
}
