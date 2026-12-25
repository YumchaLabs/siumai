//! Configured Deepgram provider for final-result transcription and buffered Aura speech.

mod credential;
mod model;
pub mod models;
mod options;
mod profile;
mod provider;
mod speech;
#[cfg(feature = "streaming")]
mod streaming;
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
#[cfg(feature = "streaming")]
pub use streaming::{DeepgramStreamingSpeechModel, DeepgramStreamingTranscriptionModel};

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
