//! Cohere provider and model APIs.
//!
//! Native Cohere v2 Chat, embedding, rerank, audio transcription, and v1 model listing APIs.
//!
//! Use [`CohereProvider::language`] for Chat generation and SSE streaming.
//! Chat-specific controls live in [`provider_options::CohereChatOptions`].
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
