//! Curated Amazon Bedrock provider facade.

crate::selectors::vendor_selectors! {
    AWS_BEDROCK_SLOT;
    /// Select an Amazon Bedrock text embedding model using the shared Bedrock provider.
    ///
    /// On first resolution that initializes the shared provider, the environment slot captures a
    /// static snapshot of `AWS_*` credentials. For long-lived services with rotating temporary
    /// STS credentials, configure a dynamic [`BedrockCredentialSource`]
    /// through [`Siumai::builder().aws_bedrock()`](crate::SiumaiBuilder::aws_bedrock).
    embedding: EmbeddingSelector,
    /// Select an Amazon Bedrock image generation model using the shared Bedrock provider.
    ///
    /// On first resolution that initializes the shared provider, the environment slot captures a
    /// static snapshot of `AWS_*` credentials. For long-lived services with rotating temporary
    /// STS credentials, configure a dynamic [`BedrockCredentialSource`]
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
    BedrockDocumentCitations, BedrockEmbeddingDialect, BedrockEmbeddingInputType,
    BedrockEmbeddingModel, BedrockEmbeddingOptions, BedrockEmbeddingTruncate, BedrockEmbeddingType,
    BedrockGuardrailConfig, BedrockGuardrailStreamProcessingMode, BedrockGuardrailTrace,
    BedrockImageEditModel, BedrockImageEditOptions, BedrockImageModel, BedrockImageOptions,
    BedrockImageQuality, BedrockImageStyle, BedrockLanguageModel, BedrockModelFamily,
    BedrockOutpaintingMode, BedrockPerformanceLatency, BedrockProvider, BedrockProviderBuilder,
    BedrockReasoningConfig, BedrockReasoningEffort, BedrockRerankModel, BedrockRerankOptions,
    BedrockRerankPage, BedrockS3SourceAnnotation, BedrockServiceTier, BedrockSigV4Credentials,
    BedrockThinkingDisplay, BedrockToolResultContent,
};

/// Known Amazon Bedrock model identifier constants.
pub mod models {
    pub use siumai_provider_bedrock::models::*;
}

/// Typed Amazon Bedrock options for Converse, embeddings, images, and reranking.
pub mod options {
    pub use siumai_provider_bedrock::{
        BedrockConverseOptions, BedrockEmbeddingDialect, BedrockEmbeddingInputType,
        BedrockEmbeddingOptions, BedrockEmbeddingTruncate, BedrockEmbeddingType,
        BedrockGuardrailConfig, BedrockGuardrailStreamProcessingMode, BedrockGuardrailTrace,
        BedrockImageEditOptions, BedrockImageOptions, BedrockImageQuality, BedrockImageStyle,
        BedrockOutpaintingMode, BedrockPerformanceLatency, BedrockReasoningConfig,
        BedrockReasoningEffort, BedrockRerankOptions, BedrockServiceTier, BedrockThinkingDisplay,
    };
}

/// Request citations on a UTF-8 document attached to a user message.
///
/// ```
/// use siumai::bedrock::{annotations::BedrockDocumentCitations, models};
/// use siumai::core::{Message, MessagePart};
///
/// let document = MessagePart::file_bytes("text/plain", "The office opens at nine.".as_bytes())
///     .with_provider_annotation(&BedrockDocumentCitations::enabled())?;
/// let message = Message::user_parts([MessagePart::text("When does the office open?"), document])?;
/// assert_eq!(models::CLAUDE_OPUS_5_6, "anthropic.claude-opus-5-6");
/// assert_eq!(models::CLAUDE_SONNET_5_6, "anthropic.claude-sonnet-5-6");
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
pub mod annotations {
    pub use siumai_provider_bedrock::{
        BedrockCachePoint, BedrockCacheTtl, BedrockDocumentCitations, BedrockS3SourceAnnotation,
    };
}
