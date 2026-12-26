//! Compatible execution engines, 13 provider presets, and 7 focused vendor integrations for Siumai.
//!
//! `siumai-providers-compat` packages reusable OpenAI- and Anthropic-compatible engines alongside
//! evidence-backed vendor presets and multi-mode providers behind fine-grained Cargo feature flags.
//! Provider construction and model handle creation are always synchronous and network-free.
//!
//! # Generic Compatibility Engines
//!
//! - `openai-compatible` — re-exports `OpenAiCompatibleProvider` and
//!   `OpenAiCompatibleProviderBuilder` for custom hubs (gateways, proxies, self-hosted servers)
//!   with explicit endpoint isolation (`.with_endpoint(...)`) and wire dialect selection
//!   (`.with_chat_dialect(...)`).
//! - `anthropic-compatible` — re-exports `AnthropicCompatibleProvider` and
//!   `AnthropicCompatibleProviderBuilder` for Anthropic Messages-compatible endpoints.
//!
//! # 13 Preconfigured Presets (`presets` module)
//!
//! Enable individual features for verified OpenAI-compatible presets — each supporting
//! `.with_endpoint(...)` and `.with_chat_dialect(...)` overrides where applicable:
//! `ollama`, `openrouter`, `azure-openai`, `mistral`, `together`, `fireworks`, `perplexity`,
//! `cerebras`, `deepinfra`, `siliconflow`, `nvidia`, `lmstudio`, and `vllm`.
//!
//! # 7 Focused Vendor Integrations
//!
//! Vendors with multi-protocol modes, typed options, or native media/video operations ship as
//! dedicated feature-gated modules:
//! `deepseek`, `groq`, `xai`, `alibaba`, `moonshotai`, `volcengine`, and `minimax`.
//!
//! Enable `all-compat` to activate both generic engines, all 13 presets, and all 7 focused vendors.
#![deny(unsafe_code)]

mod internal;

#[cfg(any(
    feature = "alibaba",
    feature = "minimax",
    feature = "volcengine",
    feature = "xai"
))]
pub use internal::video::wait_for_video;

#[cfg(feature = "openai-compatible")]
pub use openai_compatible::{
    BearerCredential, ChatCompletionsDialect, ChatCompletionsStreamEndPolicy,
    ChatCompletionsStreamIdentityPolicy, ContentThinkingMode, CredentialRequest,
    CredentialSourceError, DynamicCredentialSource, OpenAiCompatibleApiMode,
    OpenAiCompatibleConfigError, OpenAiCompatibleCredential, OpenAiCompatibleEmbeddingModel,
    OpenAiCompatibleImageModel, OpenAiCompatibleLanguageModel, OpenAiCompatibleProfile,
    OpenAiCompatibleProvider, OpenAiCompatibleProviderBuilder, ReasoningTokenAccounting,
    ResponsesWireDialect, extension,
};
#[cfg(feature = "openai-compatible")]
pub use siumai_compat_core::openai_compatible;

#[cfg(feature = "anthropic-compatible")]
pub use anthropic_compatible::{
    AnthropicCompatibleConfigError, AnthropicCompatibleCredential,
    AnthropicCompatibleLanguageModel, AnthropicCompatibleProfile, AnthropicCompatibleProvider,
    AnthropicCompatibleProviderBuilder, CacheControl, CacheControlWireStyle, CacheTtl,
    ClearThinkingEdit, ClearThinkingKeep, ClearToolInputs, ClearToolUsesEdit, CompactionEdit,
    ContainerSkill, ContainerSkillType, ContextManagement, ContextManagementEdit,
    ContextManagementTrigger, CredentialError, InferenceGeo, InferenceSpeed, McpAuthorizationToken,
    McpServer, MessagesAssignedServiceTier, MessagesCallOptions, MessagesContainer,
    MessagesDecodeMode, MessagesEncodingRuleError, MessagesEncodingRules, MessagesRequestPolicy,
    MessagesRequestProjection, MessagesRequestProjectionContext, MessagesRequestRequirements,
    MessagesServiceTierPreference, MessagesTokenCountOptions, MidConversationSystemEncoding,
    NativeMessagesRequestProjection, NoMessagesRequestPolicy, ProjectedMessagesRequest,
    TemperatureEncodingRule, TokenTaskBudget,
};
#[cfg(feature = "anthropic-compatible")]
pub use siumai_compat_core::anthropic_compatible;

#[cfg(any(
    feature = "ollama",
    feature = "openrouter",
    feature = "azure-openai",
    feature = "mistral",
    feature = "together",
    feature = "fireworks",
    feature = "perplexity",
    feature = "cerebras",
    feature = "deepinfra",
    feature = "siliconflow",
    feature = "nvidia",
    feature = "lmstudio",
    feature = "vllm",
))]
pub mod presets;
#[cfg(any(
    feature = "ollama",
    feature = "openrouter",
    feature = "azure-openai",
    feature = "mistral",
    feature = "together",
    feature = "fireworks",
    feature = "perplexity",
    feature = "cerebras",
    feature = "deepinfra",
    feature = "siliconflow",
    feature = "nvidia",
    feature = "lmstudio",
    feature = "vllm",
))]
pub use presets::*;

#[cfg(feature = "alibaba")]
pub mod alibaba;
#[cfg(feature = "deepseek")]
pub mod deepseek;
#[cfg(feature = "groq")]
pub mod groq;
#[cfg(feature = "minimax")]
pub mod minimax;
#[cfg(feature = "moonshotai")]
pub mod moonshotai;
#[cfg(feature = "volcengine")]
pub mod volcengine;
#[cfg(feature = "xai")]
pub mod xai;

#[cfg(feature = "alibaba")]
pub use alibaba::{AlibabaConfigError, AlibabaProvider, AlibabaProviderBuilder};
#[cfg(feature = "deepseek")]
pub use deepseek::{DeepSeekConfigError, DeepSeekProvider, DeepSeekProviderBuilder};
#[cfg(feature = "groq")]
pub use groq::{GroqConfigError, GroqProvider, GroqProviderBuilder};
#[cfg(feature = "minimax")]
pub use minimax::{MinimaxConfigError, MinimaxProvider, MinimaxProviderBuilder};
#[cfg(feature = "moonshotai")]
pub use moonshotai::{MoonshotConfigError, MoonshotProvider, MoonshotProviderBuilder};
#[cfg(feature = "volcengine")]
pub use volcengine::{VolcengineConfigError, VolcengineProvider, VolcengineProviderBuilder};
#[cfg(feature = "xai")]
pub use xai::{XaiConfigError, XaiProvider, XaiProviderBuilder};
