//! Dated Groq model advisories.
//!
//! The original catalog baseline was verified on 2026-08-05. Compound retirement and the
//! Qwen 3.8 preview hint were separately checked on 2026-10-25 against Groq's official
//! deprecations and model pages. These are not an allowlist; [`crate::groq::GroqProvider`]
//! accepts future model IDs. See `docs/providers/model-advisories.md` in the repository.

/// Known language model IDs.
pub mod language {
    pub const LLAMA_3_1_8B_INSTANT: &str = "llama-3.1-8b-instant";
    pub const LLAMA_3_3_70B_VERSATILE: &str = "llama-3.3-70b-versatile";
    pub const GPT_OSS_20B: &str = "openai/gpt-oss-20b";
    pub const GPT_OSS_120B: &str = "openai/gpt-oss-120b";
    pub const GPT_OSS_SAFEGUARD_20B: &str = "openai/gpt-oss-safeguard-20b";
    /// Retired on 2026-09-21; retained for historical discovery.
    pub const COMPOUND: &str = "groq/compound";
    /// Retired on 2026-09-21; retained for historical discovery.
    pub const COMPOUND_MINI: &str = "groq/compound-mini";
    /// Retired on 2026-07-17; use [`GPT_OSS_120B`] instead.
    pub const QWEN3_32B: &str = "qwen/qwen3-32b";

    pub const ACTIVE: &[&str] = &[GPT_OSS_20B, GPT_OSS_120B];
    pub const DEPRECATED: &[&str] = &[LLAMA_3_1_8B_INSTANT, LLAMA_3_3_70B_VERSATILE];
    pub const RETIRED: &[&str] = &[QWEN3_32B, COMPOUND, COMPOUND_MINI];
    pub const KNOWN: &[&str] = &[
        LLAMA_3_1_8B_INSTANT,
        LLAMA_3_3_70B_VERSATILE,
        GPT_OSS_20B,
        GPT_OSS_120B,
        COMPOUND,
        COMPOUND_MINI,
        QWEN3_32B,
    ];

    /// Models verified for Groq's built-in browser-search tool on 2026-08-05.
    pub const BROWSER_SEARCH: &[&str] = &[GPT_OSS_20B, GPT_OSS_120B, GPT_OSS_SAFEGUARD_20B];

    /// Models verified for hosted browser search through Responses.
    pub const RESPONSES_BROWSER_SEARCH: &[&str] = BROWSER_SEARCH;
    /// Models verified for hosted code execution through Responses.
    pub const RESPONSES_CODE_EXECUTION: &[&str] = &[GPT_OSS_20B, GPT_OSS_120B];
}

/// Preview model IDs are completion hints and are intentionally absent from the stable catalog.
pub mod preview {
    /// Preview hint verified against Groq's official catalog on 2026-10-25.
    pub const QWEN3_8_27B: &str = "qwen/qwen3.8-27b";
    pub const QWEN3_6_27B: &str = "qwen/qwen3.6-27b";
    pub const MINIMAX_M2_7: &str = "minimaxai/minimax-m2.7";
}

/// Known transcription model IDs.
pub mod transcription {
    pub const WHISPER_LARGE_V3: &str = "whisper-large-v3";
    pub const WHISPER_LARGE_V3_TURBO: &str = "whisper-large-v3-turbo";

    pub const KNOWN: &[&str] = &[WHISPER_LARGE_V3, WHISPER_LARGE_V3_TURBO];
}

/// Known Groq Orpheus speech model IDs.
pub mod speech {
    pub const ORPHEUS_V1_ENGLISH: &str = "canopylabs/orpheus-v1-english";
    pub const ORPHEUS_ARABIC_SAUDI: &str = "canopylabs/orpheus-arabic-saudi";

    pub const KNOWN: &[&str] = &[ORPHEUS_V1_ENGLISH, ORPHEUS_ARABIC_SAUDI];
}

pub const DEFAULT_SPEECH: &str = speech::ORPHEUS_V1_ENGLISH;
pub const CURRENT_SPEECH_MODELS: &[&str] = speech::KNOWN;

pub const VERIFIED_ON: &str = "2026-08-05";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalogs_are_hints_instead_of_defaults_or_allowlists() {
        assert!(language::KNOWN.contains(&language::GPT_OSS_20B));
        assert!(language::KNOWN.contains(&language::COMPOUND));
        assert!(language::BROWSER_SEARCH.contains(&language::GPT_OSS_120B));
        assert!(language::BROWSER_SEARCH.contains(&language::GPT_OSS_SAFEGUARD_20B));
        assert!(language::RESPONSES_CODE_EXECUTION.contains(&language::GPT_OSS_20B));
        assert!(transcription::KNOWN.contains(&transcription::WHISPER_LARGE_V3_TURBO));
        assert!(speech::KNOWN.contains(&speech::ORPHEUS_V1_ENGLISH));
        assert!(!language::KNOWN.contains(&preview::QWEN3_6_27B));
        assert!(!language::KNOWN.contains(&preview::QWEN3_8_27B));
        assert!(language::RETIRED.contains(&language::COMPOUND));
        assert!(!language::ACTIVE.contains(&language::COMPOUND));
        assert!(!language::KNOWN.contains(&"future-groq-model"));
    }
}
