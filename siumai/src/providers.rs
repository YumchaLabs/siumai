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
#[cfg(feature = "aws-bedrock")]
pub mod aws_bedrock;
#[cfg(feature = "azure-openai")]
pub mod azure_openai {
    pub use siumai_providers_compat::OpenAiCompatibleApiMode;
    pub use siumai_providers_compat::presets::PresetConfigError;
    pub use siumai_providers_compat::presets::azure_openai::*;

    crate::selectors::vendor_selectors! {
        AZURE_OPENAI_SLOT;
        /// Select an Azure OpenAI embedding deployment using `AZURE_OPENAI_ENDPOINT` and `AZURE_OPENAI_API_KEY`.
        embedding: EmbeddingSelector,
        /// Select an Azure OpenAI image deployment using the shared Azure OpenAI provider.
        image: ImageSelector,
        /// Select an Azure OpenAI speech deployment using the shared Azure OpenAI provider.
        speech: SpeechSelector,
        /// Select an Azure OpenAI transcription deployment using the shared Azure OpenAI provider.
        transcription: TranscriptionSelector,
    }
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
#[cfg(feature = "deepinfra")]
pub mod deepinfra {
    pub use siumai_providers_compat::presets::PresetConfigError;
    pub use siumai_providers_compat::presets::deepinfra::*;
}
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
#[cfg(feature = "google-vertex-gemini")]
pub mod google_vertex_gemini;
#[cfg(feature = "groq")]
pub mod groq;
#[cfg(feature = "lmstudio")]
pub mod lmstudio {
    pub use siumai_providers_compat::presets::PresetConfigError;
    pub use siumai_providers_compat::presets::lmstudio::*;
}
#[cfg(feature = "minimax")]
pub mod minimax;
#[cfg(feature = "mistral")]
pub mod mistral {
    pub use siumai_providers_compat::presets::PresetConfigError;
    pub use siumai_providers_compat::presets::mistral::*;

    crate::selectors::vendor_selectors! {
        MISTRAL_SLOT;
        /// Select a Mistral embedding model using the shared Mistral provider.
        embedding: EmbeddingSelector,
        /// Select a Mistral transcription model using the shared Mistral provider.
        transcription: TranscriptionSelector,
    }
}
#[cfg(feature = "moonshotai")]
pub mod moonshotai;
#[cfg(feature = "nvidia")]
pub mod nvidia {
    pub use siumai_providers_compat::presets::PresetConfigError;
    pub use siumai_providers_compat::presets::nvidia::*;
}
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

    crate::selectors::vendor_selectors! {
        PERPLEXITY_SLOT;
        /// Select a Perplexity embedding model using `PERPLEXITY_API_KEY`.
        embedding: EmbeddingSelector,
    }
}
#[cfg(feature = "siliconflow")]
pub mod siliconflow {
    pub use siumai_providers_compat::presets::PresetConfigError;
    pub use siumai_providers_compat::presets::siliconflow::*;
}
#[cfg(feature = "together")]
pub mod together {
    pub use siumai_providers_compat::presets::PresetConfigError;
    pub use siumai_providers_compat::presets::together::*;
}
#[cfg(feature = "volcengine")]
pub mod volcengine;
#[cfg(feature = "vllm")]
pub mod vllm {
    pub use siumai_providers_compat::presets::PresetConfigError;
    pub use siumai_providers_compat::presets::vllm::*;
}
#[cfg(feature = "xai")]
pub mod xai;
