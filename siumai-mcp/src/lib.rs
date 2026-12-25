//! Bounded Model Context Protocol sessions and tool bindings.
//!
//! MCP servers are untrusted tool-definition and execution peers. This crate
//! keeps their service alive, bounds discovery and results, and projects tools
//! into Siumai's explicit [`siumai_runtime::tool::ToolBinding`] contract.
//! Remote annotations never grant execution permissions.

#![doc = include_str!("../README.md")]
#![deny(unsafe_code)]

mod catalog;
mod config;
mod error;
mod limits;
mod schema;
mod session;
mod transport;

pub use catalog::{McpCatalogFingerprint, McpToolCatalog, McpToolDefinition};
pub use config::{
    DEFAULT_STDIO_STDERR_BYTES, McpHttpAuthProvider, McpHttpConfig, McpHttpEndpointPolicy,
    McpSessionConfig, McpStdioConfig, McpStdioStderr, McpToolPolicy,
};
pub use error::McpError;
pub use limits::McpLimits;
pub use rmcp::model as protocol;
pub use session::{McpProgress, McpSession};
pub use siumai_transport::{HttpTransportRoute, ProxyBasicCredential, ProxyEndpoint};
