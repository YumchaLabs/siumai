//! Transitional namespace for Deepgram-owned public types.

pub use crate::deepgram::{
    DeepgramConfigError, DeepgramCredential, DeepgramCredentialError, DeepgramProvider,
    DeepgramProviderBuilder, DeepgramRedaction, DeepgramSummarizeOption,
    DeepgramTranscriptionModel, DeepgramTranscriptionOptions, DeepgramTranscriptionResponse,
    VERSION,
};
#[cfg(feature = "streaming")]
pub use crate::deepgram::{DeepgramStreamingSpeechModel, DeepgramStreamingTranscriptionModel};

pub mod models {
    pub use crate::deepgram::models::*;
}
