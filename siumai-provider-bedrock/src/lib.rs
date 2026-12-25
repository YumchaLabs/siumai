//! Native Amazon Bedrock Runtime APIs for Siumai.
//!
//! ```no_run
//! use siumai_core::{CallOptions, LanguageModel, LanguageRequest, Message};
//! use siumai_provider_bedrock::{BedrockProvider, models};
//!
//! # async fn example() -> Result<(), Box<dyn std::error::Error>> {
//! let provider = BedrockProvider::from_env()?;
//! let model = provider.language(models::AMAZON_NOVA_LITE)?;
//! let request = LanguageRequest::new(vec![Message::user("Summarize prompt caching.")]);
//! let response = model.generate(request, CallOptions::default()).await?;
//! assert!(response.output_text().is_some());
//! # Ok(())
//! # }
//! ```
#![deny(unsafe_code)]

mod annotations;
mod auth;
mod converse;
mod embedding;
mod endpoint;
mod eventstream;
mod http;
mod image;
mod image_edit;
mod image_mask;
pub mod models;
mod options;
mod profile;
mod provider;
mod rerank;
mod sigv4;

pub use annotations::{
    BedrockCachePoint, BedrockCacheTtl, BedrockDocumentCitations, BedrockS3SourceAnnotation,
};
pub use auth::{
    BedrockCredential, BedrockCredentialError, BedrockCredentialSource, BedrockSigV4Credentials,
};
pub use converse::{BedrockLanguageModel, BedrockToolResultContent};
pub use embedding::{
    BedrockEmbeddingDialect, BedrockEmbeddingInputType, BedrockEmbeddingModel,
    BedrockEmbeddingOptions, BedrockEmbeddingTruncate, BedrockEmbeddingType,
};
pub use image::{BedrockImageModel, BedrockImageOptions, BedrockImageQuality, BedrockImageStyle};
pub use image_edit::{BedrockImageEditModel, BedrockImageEditOptions, BedrockOutpaintingMode};
pub use options::{
    BedrockConverseOptions, BedrockGuardrailConfig, BedrockGuardrailStreamProcessingMode,
    BedrockGuardrailTrace, BedrockModelFamily, BedrockPerformanceLatency, BedrockReasoningConfig,
    BedrockReasoningEffort, BedrockServiceTier, BedrockThinkingDisplay,
};
pub use profile::{
    BEDROCK_CONVERSE_API_MODE_ID, BEDROCK_INVOKE_API_MODE_ID, BEDROCK_PROVIDER_ID,
    BEDROCK_RERANK_API_MODE_ID,
};
pub use provider::{BedrockConfigError, BedrockProvider, BedrockProviderBuilder};
pub use rerank::{BedrockRerankModel, BedrockRerankOptions, BedrockRerankPage};
pub use siumai_transport::{AuthRefresh, CredentialRevision};
