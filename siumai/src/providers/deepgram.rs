//! Curated Deepgram prerecorded transcription and Aura speech provider facade.

crate::selectors::vendor_selectors! {
    DEEPGRAM_SLOT;
    /// Select a Deepgram speech model using `DEEPGRAM_API_KEY`.
    speech: SpeechSelector,
    /// Select a Deepgram transcription model using `DEEPGRAM_API_KEY`.
    transcription: TranscriptionSelector,
}

pub use siumai_provider_audio::deepgram::{
    DeepgramConfigError, DeepgramCredential, DeepgramCredentialError, DeepgramProfile,
    DeepgramProfileError, DeepgramProvider, DeepgramProviderBuilder, DeepgramSpeechModel,
    DeepgramTranscriptionModel,
};
#[cfg(feature = "deepgram-streaming")]
pub use siumai_provider_audio::deepgram::{
    DeepgramStreamingSpeechModel, DeepgramStreamingTranscriptionModel,
};

/// Known Deepgram transcription and Aura speech model constants.
pub mod models {
    pub use siumai_provider_audio::deepgram::models::{
        AURA_2_THALIA_EN, CURRENT_SPEECH_MODELS, CURRENT_TRANSCRIPTION_MODELS, DEFAULT_SPEECH,
        DEFAULT_TRANSCRIPTION, NOVA_3, speech, transcription,
    };
}

/// Typed Deepgram options for transcription and speech synthesis.
pub mod options {
    pub use siumai_provider_audio::deepgram::{
        DeepgramDiarizeModel, DeepgramRedaction, DeepgramSpeechOptions, DeepgramSummarizeOption,
        DeepgramTranscriptionOptions,
    };
}
