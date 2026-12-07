//! Rust-first Moonshot AI provider for the Kimi language-model product surface.
//!
//! [`MoonshotProvider`] is long-lived and model-independent. It owns Moonshot AI identity,
//! credentials, technical endpoint selection, Kimi model advisories, typed options, and the
//! verified Kimi Chat Completions dialect. Network execution is delegated to the reusable
//! OpenAI-compatible engine without exposing Kimi as a compatibility-engine profile.

mod annotations;
mod files;
mod language;
pub mod options;
mod provider;

pub use crate::openai_compatible::{
    BearerCredential, CredentialRequest, CredentialSourceError, DynamicCredentialSource,
};
pub use language::{
    API_OVERVIEW_SOURCE, CHAT, DEFAULT_BASE_URL, KIMI_K2_5, KIMI_K2_6, KIMI_K2_7_CODE,
    KIMI_K2_7_CODE_HIGHSPEED, KIMI_K3, KIMI_K3_1_PRO, KIMI_K3_1_PRO_HIGHSPEED, MODEL_SOURCE,
    OFFICIAL_SOURCE, PLATFORM_ID, PROVIDER_ID, VERIFIED_ON,
};
pub use options::{
    KimiLanguageOptions, KimiPrediction, KimiPredictionContent, KimiPredictionPart,
    KimiPromptCacheOptions, KimiPromptCacheTtl, KimiReasoningEffort, KimiThinking,
    KimiThinkingMode, KimiThinkingRetention,
};
pub use provider::{
    MoonshotConfigError, MoonshotCredential, MoonshotLanguageModel, MoonshotProvider,
    MoonshotProviderBuilder,
};

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
pub use annotations::KimiAssistantPartial;
pub use files::{
    KimiFile, KimiFileDeleteResult, KimiFileList, KimiFileUpload, KimiFileUploadPurpose, KimiFiles,
};
