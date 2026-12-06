//! Feature-gated, curated provider namespaces.
//!
//! The facade exports configured providers, concrete stable-family models,
//! typed provider options, and explicitly named resources.

#[cfg(feature = "alibaba")]
pub mod alibaba;
#[cfg(feature = "anthropic")]
pub mod anthropic;
#[cfg(feature = "anthropic-compatible")]
pub mod anthropic_compatible {
    pub use siumai_providers_compat::anthropic_compatible::*;
}
#[cfg(feature = "azure-openai")]
pub mod azure_openai {
    pub use siumai_providers_compat::presets::PresetConfigError;
    pub use siumai_providers_compat::presets::azure_openai::*;
}
#[cfg(feature = "cerebras")]
pub mod cerebras {
    pub use siumai_providers_compat::presets::PresetConfigError;
    pub use siumai_providers_compat::presets::cerebras::*;
}
#[cfg(feature = "cohere")]
pub mod cohere;
#[cfg(feature = "deepgram")]
pub mod deepgram;
#[cfg(feature = "deepseek")]
pub mod deepseek;
#[cfg(feature = "elevenlabs")]
pub mod elevenlabs;
#[cfg(feature = "fireworks")]
pub mod fireworks {
    pub use siumai_providers_compat::presets::PresetConfigError;
    pub use siumai_providers_compat::presets::fireworks::*;
}
#[cfg(feature = "google")]
pub mod google;
#[cfg(feature = "google-vertex-anthropic")]
pub mod google_vertex_anthropic;
#[cfg(feature = "groq")]
pub mod groq;
#[cfg(feature = "minimax")]
pub mod minimax;
#[cfg(feature = "mistral")]
pub mod mistral {
    pub use siumai_providers_compat::presets::PresetConfigError;
    pub use siumai_providers_compat::presets::mistral::*;
}
#[cfg(feature = "moonshotai")]
pub mod moonshotai;
#[cfg(feature = "ollama")]
pub mod ollama {
    pub use siumai_providers_compat::presets::PresetConfigError;
    pub use siumai_providers_compat::presets::ollama::*;
}
#[cfg(feature = "openai")]
pub mod openai;
#[cfg(feature = "openai-compatible")]
pub mod openai_compatible;
#[cfg(feature = "openrouter")]
pub mod openrouter {
    pub use siumai_providers_compat::presets::PresetConfigError;
    pub use siumai_providers_compat::presets::openrouter::*;
}
#[cfg(feature = "perplexity")]
pub mod perplexity {
    pub use siumai_providers_compat::presets::PresetConfigError;
    pub use siumai_providers_compat::presets::perplexity::*;
}
#[cfg(feature = "together")]
pub mod together {
    pub use siumai_providers_compat::presets::PresetConfigError;
    pub use siumai_providers_compat::presets::together::*;
}
#[cfg(feature = "volcengine")]
pub mod volcengine;
#[cfg(feature = "xai")]
pub mod xai;
