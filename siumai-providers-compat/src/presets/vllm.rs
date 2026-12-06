//! vLLM's OpenAI-compatible Chat Completions preset.

local_preset!(
    /// vLLM language provider with optional authentication.
    VllmProvider,
    VllmProviderBuilder,
    "vllm",
    "http://127.0.0.1:8000/v1",
    "VLLM_BASE_URL",
    "VLLM_API_KEY"
);
