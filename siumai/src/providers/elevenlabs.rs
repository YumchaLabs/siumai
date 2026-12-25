//! Curated ElevenLabs speech synthesis and batch transcription provider facade.

crate::selectors::vendor_selectors! {
    ELEVENLABS_SLOT;
    /// Select an ElevenLabs speech model using `ELEVENLABS_API_KEY`.
    speech: SpeechSelector,
    /// Select an ElevenLabs transcription model using `ELEVENLABS_API_KEY`.
    transcription: TranscriptionSelector,
}

pub use siumai_provider_audio::elevenlabs::configured::{
    ElevenLabsApiKey, ElevenLabsConfigError, ElevenLabsCredential, ElevenLabsCredentialError,
    ElevenLabsNumbersFormat, ElevenLabsProfile, ElevenLabsProvider, ElevenLabsProviderBuilder,
    ElevenLabsSpeechModel, ElevenLabsTimestampGranularity, ElevenLabsTranscriptionFileFormat,
    ElevenLabsTranscriptionModel, ElevenLabsTranscriptionOptions,
};
#[cfg(feature = "elevenlabs-streaming")]
pub use siumai_provider_audio::elevenlabs::{
    ElevenLabsStreamingSpeechModel, ElevenLabsStreamingTranscriptionModel,
};

/// Known ElevenLabs speech synthesis and Scribe transcription model constants.
pub mod models {
    pub use siumai_provider_audio::elevenlabs::configured::models::{
        DEFAULT, DEFAULT_VOICE, ELEVEN_FLASH_V2, ELEVEN_FLASH_V2_5, ELEVEN_MULTILINGUAL_V1,
        ELEVEN_MULTILINGUAL_V2, ELEVEN_TURBO_V2, ELEVEN_TURBO_V2_5, ELEVEN_V3, ELEVEN_V4,
        SCRIBE_V1, SCRIBE_V2, SCRIBE_V2_MEDICAL, SCRIBE_V2_REALTIME, SCRIBE_V3, SCRIBE_V3_LIVE,
        VERIFIED, VERIFIED_TRANSCRIPTION,
    };
}

/// Typed ElevenLabs voice, speech synthesis, and transcription options.
pub mod options {
    pub use siumai_provider_audio::elevenlabs::configured::{
        ApplyTextNormalization, ElevenLabsNumbersFormat, ElevenLabsPronunciationDictionaryLocator,
        ElevenLabsSpeechOptions, ElevenLabsTimestampGranularity, ElevenLabsTranscriptionFileFormat,
        ElevenLabsTranscriptionOptions, ElevenLabsVoiceSettings,
    };
}
