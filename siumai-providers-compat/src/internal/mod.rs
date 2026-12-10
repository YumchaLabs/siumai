#[cfg(any(
    feature = "alibaba",
    feature = "deepseek",
    feature = "groq",
    feature = "minimax",
    feature = "moonshotai",
    feature = "volcengine",
    feature = "xai"
))]
pub(crate) mod compat_delegate;

#[cfg(any(feature = "alibaba", feature = "deepseek", feature = "minimax"))]
pub(crate) mod configured;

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
    feature = "groq",
    feature = "moonshotai",
    feature = "volcengine",
    feature = "xai"
))]
pub(crate) mod media;

#[cfg(any(
    feature = "alibaba",
    feature = "deepseek",
    feature = "groq",
    feature = "minimax",
    feature = "moonshotai",
    feature = "volcengine",
    feature = "xai"
))]
pub(crate) mod support;

#[cfg(any(
    feature = "alibaba",
    feature = "minimax",
    feature = "volcengine",
    feature = "xai"
))]
pub mod video;
