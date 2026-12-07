//! Dated xAI model-ID completion hints.
//!
//! These constants are intentionally non-exhaustive. The provider accepts every syntactically
//! valid future model ID and applies protocol-baseline behavior when no dated advisory exists.

/// Official model catalog used for the current completion hints.
pub const OFFICIAL_SOURCE: &str = "https://docs.grok.com/developers/models";
/// Date on which the named hints below were checked against the official catalog.
pub const VERIFIED_ON: &str = "2026-12-07";
pub(crate) const RETIREMENTS_SOURCE: &str =
    "https://docs.grok.com/developers/migration/may-15-retirement";
pub(crate) const RELEASE_NOTES_SOURCE: &str = "https://docs.grok.com/developers/release-notes";

pub mod language {
    /// Current flagship Grok language model.
    pub const GROK_4_7: &str = "grok-4.7";
    pub const GROK_4_7_LATEST: &str = "grok-4.7-latest";
    pub const GROK_4_6: &str = "grok-4.6";
    pub const GROK_4_5: &str = "grok-4.5";
    /// Current lower-cost general model.
    pub const GROK_4_3: &str = "grok-4.3";
    /// Historical alias. Use [`GROK_4_7_LATEST`] for the documented 4.7 alias.
    pub const GROK_LATEST: &str = "grok-latest";
    /// Current Grok 4.20 reasoning route.
    pub const GROK_4_20_REASONING: &str = "grok-4.20-reasoning";
    /// Current Grok 4.20 non-reasoning route.
    pub const GROK_4_20_NON_REASONING: &str = "grok-4.20-non-reasoning";
    /// Multi-agent research model with provider-controlled agent orchestration.
    pub const GROK_4_20_MULTI_AGENT: &str = "grok-4.20-multi-agent";
    pub const GROK_4_20_0309_REASONING: &str = "grok-4.20-0309-reasoning";
    pub const GROK_4_20_0309_NON_REASONING: &str = "grok-4.20-0309-non-reasoning";
    pub const GROK_4_20_MULTI_AGENT_0309: &str = "grok-4.20-multi-agent-0309";
    /// Retired on 2026-05-15. The provider routes the slug to Grok 4.3 with low effort.
    pub const GROK_4_1_FAST_REASONING: &str = "grok-4-1-fast-reasoning";
    /// Retired on 2026-05-15. The provider routes the slug to Grok 4.3 with reasoning disabled.
    pub const GROK_4_1_FAST_NON_REASONING: &str = "grok-4-1-fast-non-reasoning";

    pub const HINTS: &[&str] = &[
        GROK_4_7,
        GROK_4_7_LATEST,
        GROK_4_6,
        GROK_4_5,
        GROK_4_3,
        GROK_4_20_REASONING,
        GROK_4_20_NON_REASONING,
        GROK_4_20_MULTI_AGENT,
        GROK_4_20_0309_REASONING,
        GROK_4_20_0309_NON_REASONING,
        GROK_4_20_MULTI_AGENT_0309,
    ];
}

pub mod code {
    /// Retired on 2026-11-19. See [`super::language::GROK_4_7`] for current coding use.
    pub const GROK_BUILD_0_1: &str = "grok-build-0.1";
    /// Retired in the May 15 migration. See [`super::language::GROK_4_7`] for current coding use.
    pub const GROK_CODE_FAST_1: &str = "grok-code-fast-1";
    pub const HINTS: &[&str] = &[super::language::GROK_4_7];
}

/// Image-generation model IDs verified against the current xAI Images API.
pub mod image {
    pub const GROK_IMAGINE_IMAGE: &str = "grok-imagine-image";
    pub const GROK_IMAGINE_IMAGE_2_0: &str = "grok-imagine-image-2.0";
    /// Retired on 2026-11-02. The provider serves this slug with Image 2.0 at low quality.
    pub const GROK_IMAGINE_IMAGE_QUALITY: &str = "grok-imagine-image-quality";

    pub const HINTS: &[&str] = &[GROK_IMAGINE_IMAGE_2_0, GROK_IMAGINE_IMAGE];
}

/// Video-generation model IDs verified against the current xAI Videos API.
pub mod video {
    pub const GROK_IMAGINE_VIDEO: &str = "grok-imagine-video";
    pub const GROK_IMAGINE_VIDEO_1_5: &str = "grok-imagine-video-1.5";
    pub const GROK_IMAGINE_VIDEO_1_5_LITE: &str = "grok-imagine-video-1.5-lite";

    pub const HINTS: &[&str] = &[
        GROK_IMAGINE_VIDEO_1_5,
        GROK_IMAGINE_VIDEO_1_5_LITE,
        GROK_IMAGINE_VIDEO,
    ];
}

/// Stable Siumai handle ID for xAI's model-less TTS endpoint.
pub mod speech {
    pub const TTS: &str = "xai-tts";
    /// Speech-to-speech model on the separate realtime Voice API.
    pub const GROK_VOICE_3_0: &str = "grok-voice-3.0";
}

/// xAI final-result STT model IDs.
pub mod transcription {
    /// Siumai handle that lets the endpoint choose its current default model.
    pub const STT: &str = "xai-stt";
    pub const GROK_VOICE_TRANSCRIBE_2_0: &str = "grok-voice-transcribe-2.0";
    /// Retired on 2026-10-02. The provider redirects this slug to Voice Transcribe 2.0.
    pub const GROK_VOICE_TRANSCRIBE_1_0: &str = "grok-voice-transcribe-1.0";
}

pub(crate) mod catalog {
    use super::language;

    pub const CHAT_EXACT_IDS: &[&str] = &[
        language::GROK_4_7,
        language::GROK_4_6,
        language::GROK_4_5,
        language::GROK_4_3,
        language::GROK_4_20_0309_REASONING,
        language::GROK_4_20_0309_NON_REASONING,
    ];
    pub const CHAT_ROLLING_ALIASES: &[&str] = &[
        language::GROK_4_7_LATEST,
        language::GROK_4_20_REASONING,
        language::GROK_4_20_NON_REASONING,
    ];
}

pub mod recommended {
    pub const LANGUAGE: &str = super::language::GROK_4_7;
    pub const REASONING: &str = super::language::GROK_4_7;
    pub const CODE: &str = super::language::GROK_4_7;
    pub const IMAGE: &str = super::image::GROK_IMAGINE_IMAGE_2_0;
    pub const VIDEO: &str = super::video::GROK_IMAGINE_VIDEO_1_5;
    pub const SPEECH: &str = super::speech::TTS;
    pub const TRANSCRIPTION: &str = super::transcription::GROK_VOICE_TRANSCRIBE_2_0;
}

/// Return all dated completion hints without implying a closed allowlist.
pub fn hints() -> impl Iterator<Item = &'static str> {
    language::HINTS.iter().copied()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hints_are_non_empty_and_unique() {
        let unique = hints().collect::<std::collections::BTreeSet<_>>();
        assert!(unique.contains(language::GROK_4_7));
        assert!(unique.contains(language::GROK_4_5));
        assert!(!unique.contains(code::GROK_BUILD_0_1));
        assert_eq!(unique.len(), hints().count());
        assert_eq!(recommended::IMAGE, image::GROK_IMAGINE_IMAGE_2_0);
        assert_eq!(recommended::VIDEO, video::GROK_IMAGINE_VIDEO_1_5);
    }
}
