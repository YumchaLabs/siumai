//! Cerebras Inference Chat Completions preset.

bearer_preset!(
    /// Cerebras Inference language provider.
    CerebrasProvider,
    CerebrasProviderBuilder,
    "cerebras",
    "https://api.cerebras.ai/v1",
    "CEREBRAS_API_KEY",
    true
);
