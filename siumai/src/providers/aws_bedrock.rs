//! Curated Amazon Bedrock provider facade.

crate::selectors::vendor_selectors! {
    AWS_BEDROCK_SLOT;
    /// Select an Amazon Bedrock text embedding model using the shared Bedrock provider.
    ///
    /// On first resolution that initializes the shared provider, the environment slot captures a
    /// static snapshot of `AWS_*` credentials. For long-lived services with rotating temporary
    /// STS credentials, configure a dynamic [`BedrockCredentialSource`](crate::providers::aws_bedrock::BedrockCredentialSource)
    /// through [`Siumai::builder().aws_bedrock()`](crate::SiumaiBuilder::aws_bedrock).
    embedding: EmbeddingSelector,
    /// Select an Amazon Bedrock image generation model using the shared Bedrock provider.
    ///
    /// On first resolution that initializes the shared provider, the environment slot captures a
    /// static snapshot of `AWS_*` credentials. For long-lived services with rotating temporary
    /// STS credentials, configure a dynamic [`BedrockCredentialSource`](crate::providers::aws_bedrock::BedrockCredentialSource)
    /// through [`Siumai::builder().aws_bedrock()`](crate::SiumaiBuilder::aws_bedrock).
    image: ImageSelector,
    /// Select an Amazon Bedrock image editing model using the shared Bedrock provider.
    image_edit: ImageEditSelector,
    /// Select an Amazon Bedrock Agent Runtime reranker using the shared Bedrock provider.
    ///
    /// Set `AWS_REGION` or `AWS_DEFAULT_REGION` and supply AWS SigV4 keys. A Bedrock bearer
    /// token takes precedence during environment loading, so leave `AWS_BEARER_TOKEN_BEDROCK`
    /// unset for Rerank. The slot captures credentials on first successful initialization.
    rerank: RerankSelector,
}

pub use crate::transport::{AuthRefresh, CredentialRevision};
pub use siumai_provider_bedrock::{
    BEDROCK_CONVERSE_API_MODE_ID, BEDROCK_INVOKE_API_MODE_ID, BEDROCK_PROVIDER_ID,
    BEDROCK_RERANK_API_MODE_ID, BedrockCachePoint, BedrockCacheTtl, BedrockConfigError,
    BedrockConverseOptions, BedrockCredential, BedrockCredentialError, BedrockCredentialSource,
    BedrockEmbeddingDialect, BedrockEmbeddingInputType, BedrockEmbeddingModel,
    BedrockEmbeddingOptions, BedrockEmbeddingTruncate, BedrockEmbeddingType,
    BedrockGuardrailConfig, BedrockGuardrailStreamProcessingMode, BedrockGuardrailTrace,
    BedrockImageEditModel, BedrockImageEditOptions, BedrockImageModel, BedrockImageOptions,
    BedrockImageQuality, BedrockImageStyle, BedrockLanguageModel, BedrockOutpaintingMode,
    BedrockPerformanceLatency, BedrockProvider, BedrockProviderBuilder, BedrockReasoningConfig,
    BedrockReasoningEffort, BedrockRerankModel, BedrockRerankOptions, BedrockRerankPage,
    BedrockServiceTier, BedrockSigV4Credentials, BedrockToolResultContent,
};

pub mod models {
    pub use siumai_provider_bedrock::models::*;
}

pub mod options {
    pub use siumai_provider_bedrock::{
        BedrockConverseOptions, BedrockEmbeddingDialect, BedrockEmbeddingInputType,
        BedrockEmbeddingOptions, BedrockEmbeddingTruncate, BedrockEmbeddingType,
        BedrockGuardrailConfig, BedrockGuardrailStreamProcessingMode, BedrockGuardrailTrace,
        BedrockImageEditOptions, BedrockImageOptions, BedrockImageQuality, BedrockImageStyle,
        BedrockOutpaintingMode, BedrockPerformanceLatency, BedrockReasoningConfig,
        BedrockReasoningEffort, BedrockRerankOptions, BedrockServiceTier,
    };
}

pub mod annotations {
    pub use siumai_provider_bedrock::{BedrockCachePoint, BedrockCacheTtl};
}
