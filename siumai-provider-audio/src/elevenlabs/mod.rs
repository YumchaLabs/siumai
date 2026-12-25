//! ElevenLabs provider and model APIs.
//!
//! Native buffered speech synthesis and batch transcription.

mod credentials;
mod model;
mod models;
mod options;
mod profile;
mod provider;
#[cfg(feature = "streaming")]
mod streaming;
mod transcription;

use http::StatusCode;
use siumai_core::ErrorKind;

const REQUEST_ID_HEADERS: [&str; 2] = ["request-id", "x-request-id"];
const SENSITIVE_BODY_LIMIT: usize = 64 * 1024;

fn native_status_error_kind(status: StatusCode) -> ErrorKind {
    match status {
        StatusCode::PAYMENT_REQUIRED => ErrorKind::QuotaExceeded,
        StatusCode::NOT_FOUND => ErrorKind::InvalidInput,
        _ => siumai_compat_core::media::status_error_kind(status),
    }
}

/// Configured ElevenLabs native Text-to-Speech provider.
pub mod configured {
    pub use super::credentials::{
        ElevenLabsApiKey, ElevenLabsCredential, ElevenLabsCredentialError,
    };
    pub use super::model::ElevenLabsSpeechModel;
    pub use super::options::{
        ApplyTextNormalization, ElevenLabsPronunciationDictionaryLocator, ElevenLabsSpeechOptions,
        ElevenLabsVoiceSettings,
    };
    pub use super::profile::ElevenLabsProfile;
    pub use super::provider::{
        ElevenLabsConfigError, ElevenLabsProvider, ElevenLabsProviderBuilder,
    };
    #[cfg(feature = "streaming")]
    pub use super::streaming::{
        ElevenLabsStreamingSpeechModel, ElevenLabsStreamingTranscriptionModel,
    };
    pub use super::transcription::{
        ElevenLabsNumbersFormat, ElevenLabsTimestampGranularity, ElevenLabsTranscriptionFileFormat,
        ElevenLabsTranscriptionModel, ElevenLabsTranscriptionOptions,
    };

    /// Evidence-backed ElevenLabs model identifiers, grouped by their documented API.
    pub mod models {
        pub use super::super::models::*;
    }
}

pub use configured::{
    ApplyTextNormalization, ElevenLabsApiKey, ElevenLabsConfigError, ElevenLabsCredential,
    ElevenLabsCredentialError, ElevenLabsNumbersFormat, ElevenLabsProfile,
    ElevenLabsPronunciationDictionaryLocator, ElevenLabsProvider, ElevenLabsProviderBuilder,
    ElevenLabsSpeechModel, ElevenLabsSpeechOptions, ElevenLabsVoiceSettings,
};
#[cfg(feature = "streaming")]
pub use configured::{ElevenLabsStreamingSpeechModel, ElevenLabsStreamingTranscriptionModel};
