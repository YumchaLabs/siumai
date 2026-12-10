//! Cohere model hints verified on 2026-12-10. Model identifiers remain open input.
//! See the [model catalog](https://docs.cohere.com/docs/models) for serving platforms.

/// Native v2 Chat model hints from the official model catalog (2026-12-10).
pub mod language {
    pub const COMMAND_A_PLUS: &str = "command-a-plus-05-2026";
    pub const COMMAND_A: &str = "command-a-03-2025";
    pub const COMMAND_A_REASONING: &str = "command-a-reasoning-08-2025";
    pub const COMMAND_A_TRANSLATE: &str = "command-a-translate-08-2025";
    pub const COMMAND_A_VISION: &str = "command-a-vision-07-2025";
    pub const COMMAND_R7B: &str = "command-r7b-12-2024";
    pub const COMMAND_R: &str = "command-r-08-2024";
    pub const COMMAND_R_PLUS: &str = "command-r-plus-08-2024";

    pub const CURRENT: &[&str] = &[
        COMMAND_A_PLUS,
        COMMAND_A,
        COMMAND_A_REASONING,
        COMMAND_A_TRANSLATE,
        COMMAND_A_VISION,
        COMMAND_R7B,
        COMMAND_R,
        COMMAND_R_PLUS,
        NORTH_MINI_CODE,
        NORTH_SMALL_TRANSLATE,
        TINY_AYA_GLOBAL,
        TINY_AYA_EARTH,
        TINY_AYA_FIRE,
        TINY_AYA_WATER,
    ];

    /// Historical model IDs and Cohere's recommended successors.
    pub const DEPRECATED: &[(&str, &str)] = &[
        ("command-r-03-2024", COMMAND_R),
        ("command-r-plus-04-2024", COMMAND_R_PLUS),
        ("command-light", COMMAND_A),
    ];

    pub const RETIRED: &[(&str, &str)] = &[
        ("command", COMMAND_A),
        ("command-r", COMMAND_R),
        ("command-r-plus", COMMAND_R_PLUS),
    ];

    pub const NORTH_MINI_CODE: &str = "north-mini-code-1.0";
    pub const NORTH_SMALL_TRANSLATE: &str = "north-small-translate-1.0";
    pub const TINY_AYA_GLOBAL: &str = "tiny-aya-global";
    pub const TINY_AYA_EARTH: &str = "tiny-aya-earth";
    pub const TINY_AYA_FIRE: &str = "tiny-aya-fire";
    pub const TINY_AYA_WATER: &str = "tiny-aya-water";
}

pub mod embedding {
    pub const EMBED_V5_PRO: &str = "embed-v5.0-pro";
    pub const EMBED_V5_FAST: &str = "embed-v5.0-fast";
    pub const EMBED_V4: &str = "embed-v4.0";
    // Historical completion hints from the August 2026 catalog.
    pub const EMBED_V4_FAST: &str = "embed-v4.0-fast";
    pub const EMBED_V4_2B: &str = "embed-v4.0-2b";
    pub const EMBED_V4_FAST_2B: &str = "embed-v4.0-fast-2b";
    pub const EMBED_ENGLISH_V3: &str = "embed-english-v3.0";
    pub const EMBED_ENGLISH_LIGHT_V3: &str = "embed-english-light-v3.0";
    pub const EMBED_MULTILINGUAL_V3: &str = "embed-multilingual-v3.0";
    pub const EMBED_MULTILINGUAL_LIGHT_V3: &str = "embed-multilingual-light-v3.0";

    pub const CURRENT: &[&str] = &[
        EMBED_V5_PRO,
        EMBED_V5_FAST,
        EMBED_V4,
        EMBED_ENGLISH_V3,
        EMBED_ENGLISH_LIGHT_V3,
        EMBED_MULTILINGUAL_V3,
        EMBED_MULTILINGUAL_LIGHT_V3,
    ];
}

pub mod rerank {
    pub const RERANK_V5_PRO: &str = "rerank-v5.0-pro";
    pub const RERANK_V5_FAST: &str = "rerank-v5.0-fast";
    pub const RERANK_V4_PRO: &str = "rerank-v4.0-pro";
    pub const RERANK_V4_FAST: &str = "rerank-v4.0-fast";
    pub const RERANK_V3_5: &str = "rerank-v3.5";
    pub const RERANK_ENGLISH_V3: &str = "rerank-english-v3.0";
    pub const RERANK_MULTILINGUAL_V3: &str = "rerank-multilingual-v3.0";

    pub const CURRENT: &[&str] = &[
        RERANK_V5_PRO,
        RERANK_V5_FAST,
        RERANK_V4_PRO,
        RERANK_V4_FAST,
        RERANK_V3_5,
        RERANK_ENGLISH_V3,
        RERANK_MULTILINGUAL_V3,
    ];
}

pub const CURRENT_LANGUAGE_MODELS: &[&str] = language::CURRENT;
pub const CURRENT_EMBEDDING_MODELS: &[&str] = embedding::CURRENT;
pub const CURRENT_RERANK_MODELS: &[&str] = rerank::CURRENT;

/// Model IDs for the v2 audio transcription endpoint.
pub mod transcription {
    pub const TRANSCRIBE_2: &str = "cohere-transcribe-2.0";
    pub const TRANSCRIBE_2_NANO: &str = "cohere-transcribe-2.0-nano";
    pub const TRANSCRIBE_MARCH_2026: &str = "cohere-transcribe-03-2026";
    pub const TRANSCRIBE_ARABIC_JULY_2026: &str = "cohere-transcribe-arabic-07-2026";

    pub const CURRENT: &[&str] = &[
        TRANSCRIBE_2,
        TRANSCRIBE_2_NANO,
        TRANSCRIBE_MARCH_2026,
        TRANSCRIBE_ARABIC_JULY_2026,
    ];
}

pub const CURRENT_TRANSCRIPTION_MODELS: &[&str] = transcription::CURRENT;
