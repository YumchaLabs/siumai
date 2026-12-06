//! Mistral AI Chat Completions preset.

bearer_preset!(
    /// Mistral AI language provider.
    MistralProvider,
    MistralProviderBuilder,
    "mistral",
    "https://api.mistral.ai/v1",
    "MISTRAL_API_KEY",
    true
);
