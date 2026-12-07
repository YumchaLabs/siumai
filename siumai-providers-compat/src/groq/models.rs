//! Dated Groq model advisories.
//!
//! [`crate::groq::GroqProvider`] accepts open model IDs. The catalog and withdrawal notices were
//! checked on 2026-12-07 against the [model list](https://console.groq.com/docs/models) and
//! [deprecations](https://console.groq.com/docs/deprecations).

/// Known language model IDs.
pub mod language {
    /// Free and developer access ended on 2026-08-16. See [`GPT_OSS_20B`].
    pub const LLAMA_3_1_8B_INSTANT: &str = "llama-3.1-8b-instant";
    /// Free and developer access ended on 2026-08-16. See [`GPT_OSS_120B`].
    pub const LLAMA_3_3_70B_VERSATILE: &str = "llama-3.3-70b-versatile";
    pub const GPT_OSS_20B: &str = "openai/gpt-oss-20b";
    pub const GPT_OSS_120B: &str = "openai/gpt-oss-120b";
    pub const GPT_OSS_SAFEGUARD_20B: &str = "openai/gpt-oss-safeguard-20b";
    /// Retired on 2026-09-21; retained for historical discovery.
    pub const COMPOUND: &str = "groq/compound";
    /// Retired on 2026-09-21; retained for historical discovery.
    pub const COMPOUND_MINI: &str = "groq/compound-mini";
    /// Free and developer access ended on 2026-07-17. See [`GPT_OSS_120B`].
    pub const QWEN3_32B: &str = "qwen/qwen3-32b";

    pub const ACTIVE: &[&str] = &[GPT_OSS_20B, GPT_OSS_120B];
    pub const DEPRECATED: &[&str] = &[LLAMA_3_1_8B_INSTANT, LLAMA_3_3_70B_VERSATILE, QWEN3_32B];
    pub const RETIRED: &[&str] = &[COMPOUND, COMPOUND_MINI];
    pub const KNOWN: &[&str] = &[
        LLAMA_3_1_8B_INSTANT,
        LLAMA_3_3_70B_VERSATILE,
        GPT_OSS_20B,
        GPT_OSS_120B,
        COMPOUND,
        COMPOUND_MINI,
        QWEN3_32B,
    ];

    /// Models documented for [browser search](https://console.groq.com/docs/tool-use/built-in-tools/browser-search) in Chat Completions.
    pub const BROWSER_SEARCH: &[&str] = &[GPT_OSS_20B, GPT_OSS_120B, GPT_OSS_SAFEGUARD_20B];

    /// Models documented for [code execution](https://console.groq.com/docs/code-execution) in Chat Completions.
    pub const CODE_EXECUTION: &[&str] = &[GPT_OSS_20B, GPT_OSS_120B];
    /// Models documented for hosted browser search through [Responses](https://console.groq.com/docs/responses-api).
    pub const RESPONSES_BROWSER_SEARCH: &[&str] = &[GPT_OSS_20B, GPT_OSS_120B];
    /// Models documented for hosted code execution through [Responses](https://console.groq.com/docs/responses-api).
    pub const RESPONSES_CODE_EXECUTION: &[&str] = &[GPT_OSS_20B, GPT_OSS_120B];
}

/// Preview model IDs are completion hints and are intentionally absent from the stable catalog.
pub mod preview {
    pub const QWEN3_8_27B: &str = "qwen/qwen3.8-27b";
    /// Free and developer access ended on 2026-09-14. See [`QWEN3_8_27B`].
    pub const QWEN3_6_27B: &str = "qwen/qwen3.6-27b";
    pub const MINIMAX_M2_7: &str = "minimaxai/minimax-m2.7";
    pub const MUSE_SPARK_OPEN: &str = "meta-models/muse-spark-open";

    pub const CURRENT: &[&str] = &[QWEN3_8_27B, MINIMAX_M2_7, MUSE_SPARK_OPEN];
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

pub const VERIFIED_ON: &str = super::language::VERIFIED_ON;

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
