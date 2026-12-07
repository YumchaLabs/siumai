//! Curated ElevenLabs speech synthesis and batch transcription provider facade.

pub use siumai_providers_compat::elevenlabs::configured::{
    ElevenLabsApiKey, ElevenLabsConfigError, ElevenLabsCredential, ElevenLabsCredentialError,
    ElevenLabsNumbersFormat, ElevenLabsProfile, ElevenLabsProvider, ElevenLabsProviderBuilder,
    ElevenLabsSpeechModel, ElevenLabsTimestampGranularity, ElevenLabsTranscriptionFileFormat,
    ElevenLabsTranscriptionModel, ElevenLabsTranscriptionOptions,
};

pub mod models {
    pub use siumai_providers_compat::elevenlabs::configured::models::{
        DEFAULT, DEFAULT_VOICE, ELEVEN_FLASH_V2, ELEVEN_FLASH_V2_5, ELEVEN_MULTILINGUAL_V1,
        ELEVEN_MULTILINGUAL_V2, ELEVEN_TURBO_V2, ELEVEN_TURBO_V2_5, ELEVEN_V3, ELEVEN_V4,
        SCRIBE_V1, SCRIBE_V2, SCRIBE_V2_MEDICAL, SCRIBE_V2_REALTIME, SCRIBE_V3, SCRIBE_V3_LIVE,
        VERIFIED, VERIFIED_TRANSCRIPTION,
    };
}

pub mod options {
    pub use siumai_providers_compat::elevenlabs::configured::{
        ApplyTextNormalization, ElevenLabsNumbersFormat, ElevenLabsPronunciationDictionaryLocator,
        ElevenLabsSpeechOptions, ElevenLabsTimestampGranularity, ElevenLabsTranscriptionFileFormat,
        ElevenLabsTranscriptionOptions, ElevenLabsVoiceSettings,
    };
}
