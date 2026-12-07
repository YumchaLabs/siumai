//! LM Studio's OpenAI-compatible Chat Completions preset.

local_preset!(
    /// LM Studio language provider with optional authentication.
    LmStudioProvider,
    LmStudioProviderBuilder,
    "lmstudio",
    "http://127.0.0.1:1234/v1",
    "LMSTUDIO_BASE_URL",
    "LMSTUDIO_API_KEY"
);
