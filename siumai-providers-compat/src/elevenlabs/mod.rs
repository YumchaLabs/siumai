//! ElevenLabs provider and model APIs.
//!
//! ElevenLabs provider implementation for speech synthesis.

pub mod configured;

pub use configured::{
    ApplyTextNormalization, ElevenLabsApiKey, ElevenLabsConfigError, ElevenLabsCredential,
    ElevenLabsCredentialError, ElevenLabsProfile, ElevenLabsPronunciationDictionaryLocator,
    ElevenLabsProvider, ElevenLabsProviderBuilder, ElevenLabsSpeechModel, ElevenLabsSpeechOptions,
    ElevenLabsVoiceSettings,
};
