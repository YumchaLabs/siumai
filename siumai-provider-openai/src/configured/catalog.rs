//! Small dated catalog of OpenAI model hints.
//!
//! Model IDs remain open. These constants support explicit introspection only
//! and never form an execution allowlist. Current IDs and lifecycle notices
//! were checked on 2026-12-12 against the official [model catalog](https://developers.openai.com/api/docs/models)
//! and [deprecation schedule](https://developers.openai.com/api/docs/deprecations).

use jiff::civil::Date;

use super::image::{
    CHATGPT_IMAGE_LATEST, DALL_E_2, DALL_E_3, GPT_IMAGE_1, GPT_IMAGE_1_5, GPT_IMAGE_1_5_2025_12_16,
    GPT_IMAGE_1_MINI, GPT_IMAGE_2, GPT_IMAGE_2_5_FLARE, GPT_IMAGE_2_5_SUNBURST,
    GPT_IMAGE_2_6_FLARE, GPT_IMAGE_2_6_SUNBURST, GPT_IMAGE_2_2026_04_21,
};
use super::speech::{
    GPT_4O_MINI_TTS, GPT_4O_MINI_TTS_2025_03_20, GPT_4O_MINI_TTS_2025_12_15, TTS_1, TTS_1_HD,
};
use super::transcription::{
    GPT_4O_MINI_TRANSCRIBE, GPT_4O_MINI_TRANSCRIBE_2025_03_20, GPT_4O_MINI_TRANSCRIBE_2025_12_15,
    GPT_4O_TRANSCRIBE, GPT_4O_TRANSCRIBE_DIARIZE, GPT_TRANSCRIBE, WHISPER_1,
};

/// GPT-6.3 Astra model ID for Responses and Chat Completions.
pub const GPT_6_3_ASTRA: &str = "gpt-6.3-astra";
/// GPT-6.2 Astra model ID.
pub const GPT_6_2_ASTRA: &str = "gpt-6.2-astra";
/// GPT-6.2 Sol model ID.
pub const GPT_6_2_SOL: &str = "gpt-6.2-sol";
/// GPT-6 Astra model ID.
pub const GPT_6_ASTRA: &str = "gpt-6-astra";
/// GPT-6.1 Sol model ID.
pub const GPT_6_1_SOL: &str = "gpt-6.1-sol";
/// GPT-6.1 Terra model ID.
pub const GPT_6_1_TERRA: &str = "gpt-6.1-terra";
/// GPT-6 Sol model ID.
pub const GPT_6_SOL: &str = "gpt-6-sol";
/// GPT-6 Luna model ID.
pub const GPT_6_LUNA: &str = "gpt-6-luna";

/// GPT-5.1 model ID.
pub const GPT_5_1: &str = "gpt-5.1";
/// GPT-5.2 model ID.
pub const GPT_5_2: &str = "gpt-5.2";
/// GPT-5.2 Pro model ID for Responses.
pub const GPT_5_2_PRO: &str = "gpt-5.2-pro";
/// GPT-5.4 model ID.
pub const GPT_5_4: &str = "gpt-5.4";
/// GPT-5.4 Pro model ID for Responses.
pub const GPT_5_4_PRO: &str = "gpt-5.4-pro";
/// GPT-5.4 Mini model ID.
pub const GPT_5_4_MINI: &str = "gpt-5.4-mini";
/// GPT-5.4 Nano model ID.
pub const GPT_5_4_NANO: &str = "gpt-5.4-nano";
/// Rolling GPT-5.5 model ID.
pub const GPT_5_5: &str = "gpt-5.5";
/// GPT-5.5 Pro model ID.
pub const GPT_5_5_PRO: &str = "gpt-5.5-pro";
/// Rolling GPT-5.6 alias. OpenAI currently routes it to GPT-5.6 Sol.
pub const GPT_5_6: &str = "gpt-5.6";
/// Frontier-capability GPT-5.6 tier.
pub const GPT_5_6_SOL: &str = "gpt-5.6-sol";
/// Balanced GPT-5.6 tier.
pub const GPT_5_6_TERRA: &str = "gpt-5.6-terra";
/// Efficient high-volume GPT-5.6 tier.
pub const GPT_5_6_LUNA: &str = "gpt-5.6-luna";

/// Chat Completions audio model ID.
pub const GPT_AUDIO_1_5: &str = "gpt-audio-1.5";
/// Realtime session model ID.
pub const GPT_REALTIME_2_1: &str = "gpt-realtime-2.1";
/// Realtime session model ID and migration target for legacy speech synthesis models.
pub const GPT_REALTIME_2_1_MINI: &str = "gpt-realtime-2.1-mini";
/// Live session model ID.
pub const GPT_LIVE_1_1: &str = "gpt-live-1.1";
/// [GPT Live 1.2](https://developers.openai.com/api/docs/models/gpt-live-1.2), verified on 2026-12-24.
pub const GPT_LIVE_1_2: &str = "gpt-live-1.2";
/// Realtime transcription session model ID.
pub const GPT_LIVE_TRANSCRIBE: &str = "gpt-live-transcribe";

/// An officially announced API shutdown and its recommended model replacements.
///
/// Replacements can require another API mode or additional migration work. In
/// particular, legacy speech models migrate to Realtime, and GPT-5 Pro and
/// o3-pro migrate to Responses with `reasoning.mode` set to `pro`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OpenAiModelShutdown {
    pub shutdown_date: Date,
    pub replacements: &'static [&'static str],
}

/// Look up shutdown advice for selected exact model IDs, verified 2026-12-12.
/// Unknown IDs have no advice and remain locally constructible.
pub fn model_shutdown_advisory(model: &str) -> Option<OpenAiModelShutdown> {
    let (year, month, day, replacements): (_, _, _, &'static [&'static str]) = match model {
        DALL_E_2 | DALL_E_3 => (2026, 5, 12, &[]),
        GPT_IMAGE_1 => (2026, 10, 23, &[GPT_IMAGE_2_5_SUNBURST, GPT_IMAGE_2_5_FLARE]),
        GPT_IMAGE_1_MINI | GPT_IMAGE_1_5 | GPT_IMAGE_1_5_2025_12_16 | CHATGPT_IMAGE_LATEST => {
            (2026, 12, 1, &[GPT_IMAGE_2_6_SUNBURST, GPT_IMAGE_2_6_FLARE])
        }
        "gpt-5"
        | "gpt-5-2025-08-07"
        | "gpt-5-pro"
        | "gpt-5-pro-2025-10-06"
        | "o3"
        | "o3-2025-04-16"
        | "o3-pro"
        | "o3-pro-2025-06-10" => (2026, 12, 11, &[GPT_6_2_SOL]),
        "gpt-5-mini" | "gpt-5-mini-2025-08-07" => (2026, 12, 11, &[GPT_6_1_TERRA]),
        "gpt-5-nano" | "gpt-5-nano-2025-08-07" => (2026, 12, 11, &[GPT_6_LUNA]),
        TTS_1
        | TTS_1_HD
        | GPT_4O_MINI_TTS
        | GPT_4O_MINI_TTS_2025_03_20
        | GPT_4O_MINI_TTS_2025_12_15 => (2027, 1, 6, &[GPT_REALTIME_2_1_MINI]),
        "gpt-realtime" | "gpt-realtime-2025-08-28" | "gpt-4o-realtime" => {
            (2027, 1, 20, &[GPT_REALTIME_2_1])
        }
        "gpt-realtime-mini" | "gpt-realtime-mini-2025-12-15" | "gpt-4o-mini-realtime" => {
            (2027, 1, 20, &[GPT_REALTIME_2_1_MINI])
        }
        "gpt-audio"
        | "gpt-audio-2025-08-28"
        | "gpt-audio-mini"
        | "gpt-audio-mini-2025-12-15"
        | "gpt-4o-audio"
        | "gpt-4o-mini-audio" => (2027, 1, 20, &[GPT_AUDIO_1_5]),
        GPT_4O_MINI_TRANSCRIBE_2025_03_20 => (2027, 1, 20, &[GPT_4O_MINI_TRANSCRIBE_2025_12_15]),
        GPT_IMAGE_2 | GPT_IMAGE_2_2026_04_21 => {
            (2027, 2, 10, &[GPT_IMAGE_2_6_SUNBURST, GPT_IMAGE_2_6_FLARE])
        }
        WHISPER_1
        | GPT_4O_TRANSCRIBE
        | GPT_4O_MINI_TRANSCRIBE
        | GPT_4O_MINI_TRANSCRIBE_2025_12_15
        | GPT_4O_TRANSCRIBE_DIARIZE => (2027, 2, 26, &[GPT_TRANSCRIBE, GPT_LIVE_TRANSCRIBE]),
        "gpt-realtime-2" => (2027, 6, 1, &[GPT_REALTIME_2_1]),
        "gpt-live-1" => (2027, 6, 1, &[GPT_LIVE_1_1]),
        _ => return None,
    };
    Some(OpenAiModelShutdown {
        shutdown_date: Date::new(year, month, day).ok()?,
        replacements,
    })
}

/// Provider-owned exact-ID classification for catalog introspection.
///
/// New variants are appended at the end to preserve existing implicit
/// discriminants within a minor series.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum OpenAiModelClass {
    Gpt62Astra,
    Gpt62Sol,
    Gpt6Astra,
    Gpt61Sol,
    Gpt61Terra,
    Gpt6Sol,
    Gpt6Luna,
    Gpt55,
    Gpt55Pro,
    Gpt56Alias,
    Gpt56Sol,
    Gpt56Terra,
    Gpt56Luna,
    Unknown,
    Gpt63Astra,
}

impl OpenAiModelClass {
    pub const fn is_gpt_5_5(self) -> bool {
        matches!(self, Self::Gpt55 | Self::Gpt55Pro)
    }

    pub const fn is_gpt_5_6(self) -> bool {
        matches!(
            self,
            Self::Gpt56Alias | Self::Gpt56Sol | Self::Gpt56Terra | Self::Gpt56Luna
        )
    }
}

/// Classify exact current model IDs without blocking future model IDs.
pub fn classify_model(model: &str) -> OpenAiModelClass {
    match model {
        GPT_6_3_ASTRA => OpenAiModelClass::Gpt63Astra,
        GPT_6_2_ASTRA => OpenAiModelClass::Gpt62Astra,
        GPT_6_2_SOL => OpenAiModelClass::Gpt62Sol,
        GPT_6_ASTRA => OpenAiModelClass::Gpt6Astra,
        GPT_6_1_SOL => OpenAiModelClass::Gpt61Sol,
        GPT_6_1_TERRA => OpenAiModelClass::Gpt61Terra,
        GPT_6_SOL => OpenAiModelClass::Gpt6Sol,
        GPT_6_LUNA => OpenAiModelClass::Gpt6Luna,
        GPT_5_5 => OpenAiModelClass::Gpt55,
        GPT_5_5_PRO => OpenAiModelClass::Gpt55Pro,
        GPT_5_6 => OpenAiModelClass::Gpt56Alias,
        GPT_5_6_SOL => OpenAiModelClass::Gpt56Sol,
        GPT_5_6_TERRA => OpenAiModelClass::Gpt56Terra,
        GPT_5_6_LUNA => OpenAiModelClass::Gpt56Luna,
        _ => OpenAiModelClass::Unknown,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classification_uses_official_exact_ids_without_guessing_future_variants() {
        for (id, documented_id, class) in [
            (GPT_6_3_ASTRA, "gpt-6.3-astra", OpenAiModelClass::Gpt63Astra),
            (GPT_6_2_ASTRA, "gpt-6.2-astra", OpenAiModelClass::Gpt62Astra),
            (GPT_6_2_SOL, "gpt-6.2-sol", OpenAiModelClass::Gpt62Sol),
            (GPT_6_ASTRA, "gpt-6-astra", OpenAiModelClass::Gpt6Astra),
            (GPT_6_1_SOL, "gpt-6.1-sol", OpenAiModelClass::Gpt61Sol),
            (GPT_6_1_TERRA, "gpt-6.1-terra", OpenAiModelClass::Gpt61Terra),
            (GPT_6_SOL, "gpt-6-sol", OpenAiModelClass::Gpt6Sol),
            (GPT_6_LUNA, "gpt-6-luna", OpenAiModelClass::Gpt6Luna),
            (GPT_5_6, "gpt-5.6", OpenAiModelClass::Gpt56Alias),
            (GPT_5_6_SOL, "gpt-5.6-sol", OpenAiModelClass::Gpt56Sol),
            (GPT_5_6_TERRA, "gpt-5.6-terra", OpenAiModelClass::Gpt56Terra),
            (GPT_5_6_LUNA, "gpt-5.6-luna", OpenAiModelClass::Gpt56Luna),
        ] {
            assert_eq!(id, documented_id);
            assert_eq!(classify_model(id), class);
            assert_eq!(
                classify_model(&format!("{id}-future")),
                OpenAiModelClass::Unknown
            );
        }
    }
}
