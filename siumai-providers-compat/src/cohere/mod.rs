//! Cohere provider and model APIs.
//!
//! Cohere embedding, rerank, and audio transcription provider for siumai.

mod model;
pub mod models;
mod options;
mod profile;
mod provider;

/// Provider-owned typed option structs (Cohere-specific).
pub mod provider_options;
mod transcription;
mod wire;

pub use model::{CohereEmbeddingModel, CohereRerankModel};
pub use profile::{CohereProfile, CohereProfileError};
pub use provider::{CohereConfigError, CohereProvider, CohereProviderBuilder};
pub use transcription::{CohereTranscriptionRequest, CohereTranscriptions};

#[cfg(test)]
mod tests;
