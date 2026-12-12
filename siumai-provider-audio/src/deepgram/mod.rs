//! Configured Deepgram provider for final-result transcription and buffered Aura speech.

mod credential;
mod model;
pub mod models;
mod options;
mod profile;
mod provider;
mod speech;
mod transcription_metadata;

pub mod providers;

pub use credential::{DeepgramCredential, DeepgramCredentialError};
pub use model::{DeepgramTranscriptionModel, DeepgramTranscriptionResponse};
pub use options::{
    DeepgramDiarizeModel, DeepgramRedaction, DeepgramSpeechOptions, DeepgramSummarizeOption,
    DeepgramTranscriptionOptions,
};
pub use profile::{DeepgramProfile, DeepgramProfileError};
pub use provider::{DeepgramConfigError, DeepgramProvider, DeepgramProviderBuilder};
pub use speech::DeepgramSpeechModel;

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
