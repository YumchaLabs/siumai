use std::env::{self, VarError};

/// The platform error can retain the original value, which may be a secret.
pub(crate) struct NonUnicode;

pub(crate) fn read(name: &str) -> Result<Option<String>, NonUnicode> {
    match env::var(name) {
        Ok(value) => Ok(Some(value)),
        Err(VarError::NotPresent) => Ok(None),
        Err(VarError::NotUnicode(_)) => Err(NonUnicode),
    }
}

#[cfg(any(
    feature = "alibaba",
    feature = "azure-openai",
    feature = "cerebras",
    feature = "cohere",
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
pub(crate) fn read_nonblank(name: &str) -> Result<Option<String>, NonUnicode> {
    read(name).map(|value| value.filter(|value| !value.trim().is_empty()))
}

#[cfg(any(
    feature = "alibaba",
    feature = "cohere",
    feature = "deepseek",
    feature = "elevenlabs",
    feature = "groq",
    feature = "minimax",
    feature = "moonshotai",
    feature = "volcengine",
    feature = "xai",
))]
pub(crate) fn nonblank(name: &str) -> Option<String> {
    read_nonblank(name).ok().flatten()
}
