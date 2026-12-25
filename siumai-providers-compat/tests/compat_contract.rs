#![deny(unsafe_code)]

#[cfg(feature = "alibaba")]
#[path = "compat_contract/alibaba_embedding_contract.rs"]
mod alibaba_embedding_contract;
#[cfg(feature = "alibaba")]
#[path = "compat_contract/alibaba_language_contract.rs"]
mod alibaba_language_contract;
#[cfg(feature = "alibaba")]
#[path = "compat_contract/alibaba_support_manifest.rs"]
mod alibaba_support_manifest;
#[cfg(feature = "alibaba")]
#[path = "compat_contract/alibaba_video_contract.rs"]
mod alibaba_video_contract;
#[cfg(any(feature = "ollama", feature = "openrouter", feature = "azure-openai"))]
#[path = "compat_contract/catalog.rs"]
mod catalog;
#[cfg(any(
    feature = "deepseek",
    feature = "moonshotai",
    feature = "minimax",
    feature = "alibaba",
    feature = "volcengine"
))]
#[path = "compat_contract/cn_vendors_refresh.rs"]
mod cn_vendors_refresh;
#[cfg(any(
    feature = "openrouter",
    feature = "azure-openai",
    feature = "mistral",
    feature = "perplexity"
))]
#[path = "compat_contract/deep_presets_contract.rs"]
mod deep_presets_contract;
#[cfg(feature = "deepseek")]
#[path = "compat_contract/deepseek_language_contract.rs"]
mod deepseek_language_contract;
#[cfg(feature = "all-compat")]
#[path = "compat_contract/environment_contract.rs"]
mod environment_contract;
#[cfg(feature = "minimax")]
#[path = "compat_contract/minimax_native_resources_contract.rs"]
mod minimax_native_resources_contract;
#[cfg(feature = "moonshotai")]
#[path = "compat_contract/moonshotai_language_contract.rs"]
mod moonshotai_language_contract;
#[cfg(feature = "openai-compatible")]
#[path = "compat_contract/openai_compatible_extension_v2_contract.rs"]
mod openai_compatible_extension_v2_contract;
#[cfg(any(
    feature = "alibaba",
    feature = "minimax",
    feature = "volcengine",
    feature = "xai"
))]
#[path = "compat_contract/portable_video.rs"]
mod portable_video;
#[cfg(any(
    feature = "ollama",
    feature = "openrouter",
    feature = "azure-openai",
    feature = "perplexity",
    feature = "together",
    feature = "fireworks",
    feature = "cerebras",
    feature = "deepinfra",
    feature = "siliconflow",
    feature = "nvidia",
    feature = "lmstudio",
    feature = "vllm",
))]
#[path = "compat_contract/preset_contract.rs"]
mod preset_contract;
#[cfg(feature = "all-compat")]
#[path = "compat_contract/v013_compat_contract.rs"]
mod v013_compat_contract;
#[cfg(feature = "volcengine")]
#[path = "compat_contract/volcengine_language_contract.rs"]
mod volcengine_language_contract;
#[cfg(feature = "volcengine")]
#[path = "compat_contract/volcengine_media_contract.rs"]
mod volcengine_media_contract;
