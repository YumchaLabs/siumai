//! Immutable, deterministic local model routing for Siumai.
//!
//! `siumai-registry` resolves `route:model` references ([`ModelReference`]) against caller-configured
//! [`ProviderRegistration`] entries without hidden network I/O, remote inventory discovery, or
//! implicit environment reads.
//!
//! # Key Capabilities
//!
//! - **Deterministic `route:model` lookup**: register configured providers and optional route
//!   aliases via [`RegistryBuilder`] (`register`, `register_named`, `alias`, `replace`), then build
//!   a cheap-to-clone [`Registry`] backed by an immutable [`RegistrySnapshot`].
//! - **All eight model families plus streaming audio**: resolves [`ModelFamily::Language`],
//!   [`ModelFamily::Embedding`], [`ModelFamily::Rerank`], [`ModelFamily::Image`],
//!   [`ModelFamily::ImageEdit`], [`ModelFamily::Speech`], [`ModelFamily::Transcription`], and
//!   [`ModelFamily::Video`], as well as [`StreamingSpeechModelProvider`] and
//!   [`StreamingTranscriptionModelProvider`] bindings registered via
//!   [`RegistryBuilder::register_streaming_speech`] and
//!   [`RegistryBuilder::register_streaming_transcription`].
//! - **Default middleware layering**: attach shared [`LanguageModelMiddleware`],
//!   [`EmbeddingModelMiddleware`], and [`ImageModelMiddleware`] pipelines once on
//!   [`RegistryBuilder`] so every resolved handle inherits consistent instrumentation, caching, or
//!   guardrails.

#![deny(unsafe_code)]

mod error;
mod reference;
mod registry;
mod route;

pub use error::{RegistryBuildError, RegistryResolveError};
pub use reference::{ModelReference, ModelReferenceError, TryIntoModelReference};
pub use registry::{Registry, RegistryBuilder, RegistrySnapshot};
pub use route::RegistryModelContext;
pub use siumai_core::{
    EmbeddingModelMiddleware, ImageModelMiddleware, LanguageModelMiddleware, ModelFamily,
    ProviderRegistration, RouteId, StreamingSpeechModelProvider,
    StreamingTranscriptionModelProvider,
};
