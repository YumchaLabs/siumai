//! Together AI Chat Completions preset.
//!
//! The [OpenAI compatibility guide] documents the default URL and API key setting
//! as of 2026-12-07.
//!
//! [OpenAI compatibility guide]: https://docs.together.ai/docs/inference/openai-compatibility

bearer_preset!(
    /// Together AI language provider.
    TogetherProvider,
    TogetherProviderBuilder,
    "together",
    "https://api.together.ai/v1",
    "TOGETHER_API_KEY",
    true
);
