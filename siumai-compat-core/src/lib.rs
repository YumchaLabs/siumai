//! Reusable provider execution for Siumai.
//!
//! HTTP diagnostics, SSE framing, and bounded job polling are available with the empty default
//! feature set. Enable `openai-compatible` for Chat Completions and Responses execution or
//! `anthropic-compatible` for Messages execution. Enable `support` to build provider evidence
//! and model profiles with dated verification.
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
