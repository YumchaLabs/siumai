//! Together AI Chat Completions preset.

bearer_preset!(
    /// Together AI language provider.
    TogetherProvider,
    TogetherProviderBuilder,
    "together",
    "https://api.together.xyz/v1",
    "TOGETHER_API_KEY",
    true
);
