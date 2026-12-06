#[cfg(any(
    feature = "openai-compatible",
    feature = "anthropic-compatible",
    feature = "cohere",
    feature = "deepgram",
    feature = "elevenlabs",
))]
pub(crate) mod auth;

#[cfg(any(
    feature = "alibaba",
    feature = "deepseek",
    feature = "groq",
    feature = "minimax",
    feature = "moonshotai",
    feature = "volcengine",
    feature = "xai",
))]
pub(crate) mod compat_delegate;

#[cfg(any(feature = "openai-compatible", feature = "anthropic-compatible"))]
pub(crate) mod configured;

#[cfg(any(
    feature = "alibaba",
    feature = "azure-openai",
    feature = "cerebras",
    feature = "cohere",
    feature = "deepgram",
    feature = "deepinfra",
    feature = "deepseek",
    feature = "elevenlabs",
    feature = "fireworks",
    feature = "groq",
    feature = "lmstudio",
    feature = "minimax",
    feature = "mistral",
    feature = "moonshotai",
    feature = "nvidia",
    feature = "ollama",
    feature = "openrouter",
    feature = "perplexity",
    feature = "siliconflow",
    feature = "together",
    feature = "vllm",
    feature = "volcengine",
    feature = "xai",
))]
pub(crate) mod env;

#[cfg(any(
    feature = "alibaba",
    feature = "anthropic-compatible",
    feature = "cohere",
    feature = "deepgram",
    feature = "elevenlabs",
    feature = "groq",
    feature = "minimax",
    feature = "moonshotai",
    feature = "openai-compatible",
    feature = "volcengine",
    feature = "xai",
))]
pub(crate) mod http;

#[cfg(any(
    feature = "alibaba",
    feature = "cohere",
    feature = "deepgram",
    feature = "deepseek",
    feature = "elevenlabs",
    feature = "groq",
    feature = "minimax",
    feature = "moonshotai",
    feature = "volcengine",
    feature = "xai",
))]
pub(crate) mod support;

#[cfg(any(
    feature = "alibaba",
    feature = "deepseek",
    feature = "groq",
    feature = "minimax",
    feature = "moonshotai",
    feature = "volcengine",
    feature = "xai"
))]
pub(crate) mod language_codec;

#[cfg(any(
    feature = "alibaba",
    feature = "cohere",
    feature = "deepgram",
    feature = "elevenlabs",
    feature = "groq",
    feature = "minimax",
    feature = "moonshotai",
    feature = "volcengine",
    feature = "xai",
))]
pub(crate) mod media;
