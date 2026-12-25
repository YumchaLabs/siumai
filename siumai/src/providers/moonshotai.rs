//! Curated Moonshot AI provider facade for the Kimi product surface.

pub use siumai_providers_compat::moonshotai::{
    BearerCredential, CredentialRequest, CredentialSourceError, DynamicCredentialSource,
    KimiAssistantPartial, KimiFile, KimiFileDeleteResult, KimiFileList, KimiFileUpload,
    KimiFileUploadPurpose, KimiFiles, MoonshotConfigError, MoonshotCredential,
    MoonshotLanguageModel, MoonshotProvider, MoonshotProviderBuilder,
};

/// Known Moonshot AI Kimi model identifier constants and catalog metadata.
pub mod models {
    pub use siumai_providers_compat::moonshotai::{
        API_OVERVIEW_SOURCE, CHAT, KIMI_K2_5, KIMI_K2_6, KIMI_K2_7_CODE, KIMI_K2_7_CODE_HIGHSPEED,
        KIMI_K3, KIMI_K3_1_PRO, KIMI_K3_1_PRO_HIGHSPEED, MODEL_SOURCE, OFFICIAL_SOURCE,
        VERIFIED_ON,
    };
}

/// Typed Moonshot AI Kimi request, thinking, prediction, and prompt-cache options.
pub mod options {
    pub use siumai_providers_compat::moonshotai::{
        KimiLanguageOptions, KimiPrediction, KimiPredictionContent, KimiPredictionPart,
        KimiPromptCacheOptions, KimiPromptCacheTtl, KimiReasoningEffort, KimiThinking,
        KimiThinkingMode, KimiThinkingRetention,
    };
}
