//! Curated Deepgram prerecorded transcription and Aura speech provider facade.

pub use siumai_providers_compat::deepgram::{
    DeepgramConfigError, DeepgramCredential, DeepgramCredentialError, DeepgramProfile,
    DeepgramProfileError, DeepgramProvider, DeepgramProviderBuilder, DeepgramSpeechModel,
    DeepgramTranscriptionModel,
};

pub mod models {
    pub use siumai_providers_compat::deepgram::models::{
        AURA_2_THALIA_EN, CURRENT_SPEECH_MODELS, CURRENT_TRANSCRIPTION_MODELS, DEFAULT_SPEECH,
        DEFAULT_TRANSCRIPTION, NOVA_3, speech, transcription,
    };
}

pub mod options {
    pub use siumai_providers_compat::deepgram::{
        DeepgramDiarizeModel, DeepgramRedaction, DeepgramSpeechOptions, DeepgramSummarizeOption,
        DeepgramTranscriptionOptions,
    };
}
