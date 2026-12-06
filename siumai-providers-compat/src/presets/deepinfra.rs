//! DeepInfra Chat Completions preset.

bearer_preset!(
    /// DeepInfra language provider.
    DeepInfraProvider,
    DeepInfraProviderBuilder,
    "deepinfra",
    "https://api.deepinfra.com/v1/openai",
    "DEEPINFRA_API_KEY",
    true
);
