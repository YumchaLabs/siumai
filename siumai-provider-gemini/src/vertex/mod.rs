//! Native Gemini and Imagen APIs on Google Vertex AI.
//!
//! Enable the `vertex` feature to use [`VertexGeminiProvider`]. The standard
//! publisher endpoint exposes Generate Content and the text embedding and
//! Imagen `predict` codecs. Express Mode exposes Generate Content and accepts
//! an API key.
//! Construction is synchronous and network-free. Host applications can supply
//! short-lived credentials using [`VertexGeminiTokenSource`].
//!
//! Standard mode addresses a caller-selected Google Cloud project and location.
//! Use `global` for the global endpoint, or a regional location such as
//! `us-central1`. The model handles share the configured HTTP transport.
//!
//! ```no_run
//! use siumai_provider_gemini::vertex::VertexGeminiProvider;
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let provider = VertexGeminiProvider::builder()
//!     .with_project_location("my-project", "global")
//!     .with_bearer_token(std::env::var("GOOGLE_VERTEX_ACCESS_TOKEN")?)
//!     .build()?;
//! let language = provider.language("gemini-3.6-flash")?;
//! # let _ = language;
//! # Ok(())
//! # }
//! ```
//!
//! [`VertexGeminiProvider::from_env`] loads `GOOGLE_VERTEX_API_KEY` for Express
//! Mode when present. Otherwise it uses `GOOGLE_VERTEX_ACCESS_TOKEN`,
//! `GOOGLE_VERTEX_PROJECT` (or `GOOGLE_CLOUD_PROJECT`), and
//! `GOOGLE_VERTEX_LOCATION` (or `GOOGLE_CLOUD_LOCATION`, defaulting to `global`).
//! Standard mode validates the initial access token and rereads it per request.
//! For Application Default Credentials and other short-lived credentials,
//! implement [`VertexGeminiTokenSource`] and configure it with
//! [`VertexGeminiProviderBuilder::with_token_source`]. The host owns credential
//! acquisition and refresh.
//!
//! Use [`VertexGeminiGenerateContentOptions`] for typed language options and
//! [`VertexGeminiProvider::registration`] for local Registry integration.
//! Standard text embeddings use the `predict` API with truncation disabled.
//! `gemini-embedding-001` accepts one input and up to 3,072 output dimensions.
//! Other `predict` text embedding requests accept up to 250 inputs. The known
//! `text-embedding-004`, `text-embedding-005`, and `text-multilingual-embedding-002`
//! models accept up to 768 output dimensions.
//! The `predict` handle reports `Unsupported` for Gemini Embedding 2 and its
//! preview ID. Those models require the separate Vertex `embedContent` API.
//! The Imagen `predict` API supports one to four images per call and PNG or
//! JPEG output. Google retired `imagen-4.0-generate-001` on June 30, 2026.
//! The codec remains available for compatible deployments and open model IDs.
//!
//! A custom publisher endpoint, including a private Google Cloud endpoint,
//! requires an explicit transport endpoint policy, auth applier, and custom
//! replay domain. [`VertexGeminiCredential::into_auth`] prepares an applier for
//! a caller-selected trusted endpoint. Use a non-secret replay audience unique
//! to that endpoint and a caller scope for its account boundary. Official
//! standard endpoints bind native history to the project and location.
//! Express Mode binds native history to the configured provider instance.
//!
//! Wire contracts verified on 2026-12-06 against the official
//! [Vertex v1 API](https://docs.cloud.google.com/gemini-enterprise-agent-platform/reference/rpc/google.cloud.aiplatform.v1),
//! [endpoint addressing](https://docs.cloud.google.com/gemini-enterprise-agent-platform/resources/locations),
//! [Express Mode API](https://docs.cloud.google.com/gemini-enterprise-agent-platform/reference/express-mode/api-reference),
//! [text embeddings API](https://docs.cloud.google.com/gemini-enterprise-agent-platform/reference/models/text-embeddings-api),
//! [text embedding limits](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/embeddings/get-text-embeddings),
//! [Vertex embedContent API](https://docs.cloud.google.com/gemini-enterprise-agent-platform/reference/rest/v1/projects.locations.publishers.models/embedContent),
//! [model lifecycle](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/model-versions),
//! [context caching](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/context-cache/context-cache-use),
//! [Google Search grounding](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/grounding/grounding-with-google-search),
//! [Google Search configuration](https://docs.cloud.google.com/gemini-enterprise-agent-platform/reference/rest/v1/projects.locations.cachedContents#GoogleSearch),
//! and [Imagen API](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/image/generate-images).

mod auth;
mod embedding;
mod endpoint;
mod image;
mod language;
mod predict;
mod profile;
mod provider;

pub use crate::GeminiGenerateContentModel as VertexGeminiLanguageModel;
pub use crate::{
    GeminiGenerateContentCacheControl, GeminiGenerateContentCacheControlMode,
    GeminiGenerateContentGoogleSearchConfig, GeminiGenerateContentHarmBlockMethod,
    GeminiGenerateContentHarmBlockThreshold, GeminiGenerateContentHarmCategory,
    GeminiGenerateContentHostedTool, GeminiGenerateContentMediaProcessing,
    GeminiGenerateContentMediaProcessingMode, GeminiGenerateContentMediaResolution,
    GeminiGenerateContentPhishBlockThreshold, GeminiGenerateContentSafetySetting,
    GeminiGenerateContentSearchTypes, GeminiGenerateContentThinking,
    GeminiGenerateContentThinkingLevel,
};
pub use auth::{
    VertexGeminiAccessToken, VertexGeminiCredential, VertexGeminiCredentialError,
    VertexGeminiTokenSource,
};
pub use embedding::VertexGeminiEmbeddingModel;
pub use endpoint::VertexGeminiEndpointError;
pub use image::{VertexGeminiImageModel, VertexGeminiImageOptions, VertexGeminiPersonGeneration};
pub use language::{VertexGeminiGenerateContentControls, VertexGeminiGenerateContentOptions};
pub use profile::{VERTEX_GEMINI_PROVIDER_ID, VertexGeminiProfileError};
pub use provider::{VertexGeminiConfigError, VertexGeminiProvider, VertexGeminiProviderBuilder};

pub(crate) use language::{
    decode_language_options, encode_vertex_language_request, language_target,
};

#[cfg(test)]
mod tests;

pub use crate::veo::VertexVeoOptions;
