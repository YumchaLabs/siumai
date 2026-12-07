//! Fireworks AI Chat Completions preset.

bearer_preset!(
    /// Fireworks AI language provider.
    FireworksProvider,
    FireworksProviderBuilder,
    "fireworks",
    "https://api.fireworks.ai/inference/v1",
    "FIREWORKS_API_KEY",
    true
);
