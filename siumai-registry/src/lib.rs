//! Immutable, provider-agnostic model routing for Siumai.
//!
//! Providers are configured in their own crates and contribute a
//! [`ProviderRegistration`]. This crate only maps route IDs to those captured
//! registrations and resolves one of the six stable model families.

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
