//! ElevenLabs speech model hints verified on 2026-12-07. Model IDs remain open.

/// Single-voice REST support is documented in the ElevenLabs TTS migration guide.
pub const ELEVEN_V4: &str = "eleven_v4";
pub const ELEVEN_V3: &str = "eleven_v3";
pub const ELEVEN_MULTILINGUAL_V2: &str = "eleven_multilingual_v2";
pub const ELEVEN_FLASH_V2_5: &str = "eleven_flash_v2_5";
pub const ELEVEN_FLASH_V2: &str = "eleven_flash_v2";
pub const ELEVEN_TURBO_V2_5: &str = "eleven_turbo_v2_5";
pub const ELEVEN_TURBO_V2: &str = "eleven_turbo_v2";
pub const ELEVEN_MULTILINGUAL_V1: &str = "eleven_multilingual_v1";

/// Legacy batch model. ElevenLabs recommends migrating to Scribe v2 or later.
pub const SCRIBE_V1: &str = "scribe_v1";
pub const SCRIBE_V2: &str = "scribe_v2";
pub const SCRIBE_V2_MEDICAL: &str = "scribe_v2_medical";
pub const SCRIBE_V3: &str = "scribe_v3";
/// Realtime-only model kept as a typed hint so the REST adapter can reject it explicitly.
pub const SCRIBE_V2_REALTIME: &str = "scribe_v2_realtime";
/// Realtime-only successor to Scribe v2 Realtime.
pub const SCRIBE_V3_LIVE: &str = "scribe_v3_live";

pub const DEFAULT: &str = ELEVEN_MULTILINGUAL_V2;
pub const DEFAULT_VOICE: &str = "21m00Tcm4TlvDq8ikWAM";
pub const DEFAULT_TRANSCRIPTION: &str = SCRIBE_V2;

pub const VERIFIED: &[&str] = &[
    ELEVEN_V4,
    ELEVEN_V3,
    ELEVEN_MULTILINGUAL_V2,
    ELEVEN_FLASH_V2_5,
    ELEVEN_FLASH_V2,
    ELEVEN_TURBO_V2_5,
    ELEVEN_TURBO_V2,
    ELEVEN_MULTILINGUAL_V1,
];

pub const VERIFIED_TRANSCRIPTION: &[&str] = &[SCRIBE_V1, SCRIBE_V2, SCRIBE_V2_MEDICAL, SCRIBE_V3];

/// Provider-published character budgets for one text-to-speech request.
pub(crate) fn max_text_chars(model: &str) -> Option<usize> {
    match model {
        ELEVEN_V4 => Some(100_000),
        ELEVEN_V3 => Some(5_000),
        ELEVEN_MULTILINGUAL_V2 | ELEVEN_MULTILINGUAL_V1 => Some(10_000),
        ELEVEN_FLASH_V2_5 | ELEVEN_TURBO_V2_5 => Some(40_000),
        ELEVEN_FLASH_V2 | ELEVEN_TURBO_V2 => Some(30_000),
        _ => None,
    }
}
