//! Deepgram model hints verified on 2026-12-10. Model identifiers remain open input.
//! See the [STT model catalog](https://developers.deepgram.com/docs/models-languages-overview)
//! and [Aura TTS model catalog](https://developers.deepgram.com/docs/tts-models).

pub mod transcription {
    pub const NOVA_3: &str = "nova-3";
    pub const NOVA_3_GENERAL: &str = "nova-3-general";
    pub const NOVA_3_MEDICAL: &str = "nova-3-medical";
    pub const NOVA_3_PHARMA: &str = "nova-3-pharma";
    pub const NOVA_2: &str = "nova-2";
    pub const NOVA_2_GENERAL: &str = "nova-2-general";
    pub const NOVA_2_MEETING: &str = "nova-2-meeting";
    pub const NOVA_2_PHONECALL: &str = "nova-2-phonecall";
    pub const NOVA_2_FINANCE: &str = "nova-2-finance";
    pub const NOVA_2_CONVERSATIONAL_AI: &str = "nova-2-conversationalai";
    pub const NOVA_2_VOICEMAIL: &str = "nova-2-voicemail";
    pub const NOVA_2_VIDEO: &str = "nova-2-video";
    pub const NOVA_2_MEDICAL: &str = "nova-2-medical";
    pub const NOVA_2_DRIVE_THRU: &str = "nova-2-drivethru";
    pub const NOVA_2_AUTOMOTIVE: &str = "nova-2-automotive";
    pub const NOVA_2_ATC: &str = "nova-2-atc";

    pub const CURRENT: &[&str] = &[
        NOVA_3,
        NOVA_3_GENERAL,
        NOVA_3_MEDICAL,
        NOVA_3_PHARMA,
        NOVA_2,
        NOVA_2_GENERAL,
        NOVA_2_MEETING,
        NOVA_2_PHONECALL,
        NOVA_2_FINANCE,
        NOVA_2_CONVERSATIONAL_AI,
        NOVA_2_VOICEMAIL,
        NOVA_2_VIDEO,
        NOVA_2_MEDICAL,
        NOVA_2_DRIVE_THRU,
        NOVA_2_AUTOMOTIVE,
        NOVA_2_ATC,
    ];
}

/// Model hints for the provider's conversational streaming API.
pub mod realtime {
    /// Deepgram's conversational speech recognition model family.
    pub const FLUX: &str = "flux";
    pub const FLUX_GENERAL_EN: &str = "flux-general-en";
    pub const FLUX_GENERAL_MULTI: &str = "flux-general-multi";

    pub const CURRENT: &[&str] = &[FLUX_GENERAL_EN, FLUX_GENERAL_MULTI];
}

/// Representative REST voices from the Deepgram Aura catalog.
pub mod speech {
    /// Aura 2 model family. REST synthesis selects a voice-specific ID.
    pub const AURA_2: &str = "aura-2";
    pub const AURA_2_THALIA_EN: &str = "aura-2-thalia-en";
    pub const AURA_2_APOLLO_EN: &str = "aura-2-apollo-en";
    pub const AURA_2_CELESTE_ES: &str = "aura-2-celeste-es";
    pub const AURA_2_VIKTORIA_DE: &str = "aura-2-viktoria-de";
    pub const AURA_2_AGATHE_FR: &str = "aura-2-agathe-fr";
    pub const AURA_2_RHEA_NL: &str = "aura-2-rhea-nl";
    pub const AURA_2_LIVIA_IT: &str = "aura-2-livia-it";
    pub const AURA_2_IZANAMI_JA: &str = "aura-2-izanami-ja";
    pub const AURA_ASTERIA_EN: &str = "aura-asteria-en";

    pub const CURRENT: &[&str] = &[
        AURA_2_THALIA_EN,
        AURA_2_APOLLO_EN,
        AURA_2_CELESTE_ES,
        AURA_2_VIKTORIA_DE,
        AURA_2_AGATHE_FR,
        AURA_2_RHEA_NL,
        AURA_2_LIVIA_IT,
        AURA_2_IZANAMI_JA,
        AURA_ASTERIA_EN,
    ];
}

pub const DEFAULT_TRANSCRIPTION: &str = transcription::NOVA_3;
pub const CURRENT_TRANSCRIPTION_MODELS: &[&str] = transcription::CURRENT;
pub const DEFAULT_SPEECH: &str = speech::AURA_2_THALIA_EN;
pub const CURRENT_SPEECH_MODELS: &[&str] = speech::CURRENT;

pub use speech::AURA_2_THALIA_EN;
pub use transcription::NOVA_3;

pub(crate) fn is_flux(model: &str) -> bool {
    model == realtime::FLUX || model.starts_with("flux-")
}

pub(crate) fn is_prerecorded_transcription(model: &str) -> bool {
    matches!(
        model.split('-').next(),
        Some("nova" | "enhanced" | "base" | "whisper")
    )
}
