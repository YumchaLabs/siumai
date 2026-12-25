//! Reusable provider execution primitives and protocol engines for Siumai.
//!
//! `siumai-compat-core` provides the shared infrastructure consumed by both branded provider crates
//! and compatibility presets, without owning any commercial vendor identity or native resource API.
//!
//! # Always-Available Primitives
//!
//! With the empty default feature set, this crate exposes:
//!
//! - [`auth`] — static secret-header [`siumai_transport::AuthApplier`] helpers.
//! - [`configured`] — shared provider construction and [`siumai_core::ProviderRegistration`]
//!   wiring.
//! - [`mod@env`] — secret-safe environment variable readers that never echo raw values in errors.
//! - [`http`] — bounded HTTP error capture, request-ID extraction, and sanitized diagnostics.
//! - [`media`] — shared multipart/JSON request and response helpers for audio, image, and file APIs.
//! - [`polling`] — deadline-aware bounded polling loops for asynchronous media jobs.
//! - [`sse`] — [`sse::SseFrames`] framing over bounded transport byte streams with strict EOF
//!   validation.
//!
//! # Feature-Gated Engines & Evidence
//!
//! - `openai-compatible` — enables the `openai_compatible` execution engine covering Chat
//!   Completions, Responses, Embeddings, and Images with pluggable wire dialects.
//! - `anthropic-compatible` — enables the `anthropic_compatible` execution engine for Anthropic
//!   Messages-compatible endpoints and request projections.
//! - `support` — enables the `support` module for constructing dated provider evidence and model
//!   profiles.
#![deny(unsafe_code)]

pub mod auth;
#[cfg(any(feature = "openai-compatible", feature = "anthropic-compatible"))]
mod catalog;
pub mod configured;
pub mod env;
pub mod http;
pub mod media;
pub mod polling;
pub mod sse;
#[cfg(feature = "support")]
pub mod support;

#[cfg(feature = "anthropic-compatible")]
pub mod anthropic_compatible;
#[cfg(feature = "openai-compatible")]
pub mod openai_compatible;
