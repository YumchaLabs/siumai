//! Native Cohere provider integration for Siumai.
//!
//! `siumai-provider-cohere` implements Cohere's v2 Chat, Embeddings, Rerank, and Audio
//! Transcription APIs along with v1 model catalog introspection, using bounded transport and
//! provider-owned typed options.
//!
//! # Primary Entry Points
//!
//! - [`CohereProvider`] / [`CohereProviderBuilder`] — construct a shared provider with
//!   [`CohereProvider::from_env`] or [`CohereProvider::builder`], then obtain lightweight model
//!   handles synchronously without network I/O.
//! - **Model families**:
//!   - [`CohereProvider::language`] → [`CohereLanguageModel`] (v2 Chat generation & SSE streaming,
//!     configured via [`provider_options::CohereChatOptions`]).
//!   - [`CohereProvider::embedding`] → [`CohereEmbeddingModel`] (text and multimodal v2 embeddings).
//!   - [`CohereProvider::reranker`] → [`CohereRerankModel`] (v2 document reranking).
//!   - [`CohereProvider::transcription`] / [`CohereProvider::transcriptions`] →
//!     [`CohereTranscriptionModel`] and [`CohereTranscriptions`] (v2 audio transcription).
//! - **Catalog & advisories**: [`CohereProvider::models`] returns [`CohereModels`] for remote
//!   model listing and retrieval; known model ID constants live in [`models`].
#![deny(unsafe_code)]

mod chat;
mod chat_limits;
mod chat_stream;
mod chat_wire;
mod model;
pub mod models;
mod options;
mod profile;
mod provider;
mod remote_models;

/// Provider-owned typed option structs (Cohere-specific).
pub mod provider_options;
mod transcription;
mod wire;

pub use chat::CohereLanguageModel;
pub use model::{
    CohereEmbeddingInput, CohereEmbeddingModel, CohereEmbeddingPart, CohereEmbeddingResponse,
    CohereEmbeddingVectors, CohereRerankModel,
};
pub use profile::{CohereProfile, CohereProfileError};
pub use provider::{CohereConfigError, CohereProvider, CohereProviderBuilder};
pub use remote_models::{CohereModelInfo, CohereModelListPage, CohereModels};
pub use transcription::{
    CohereTranscriptionModel, CohereTranscriptionOptions, CohereTranscriptionRequest,
    CohereTranscriptions,
};

#[cfg(test)]
mod tests;
