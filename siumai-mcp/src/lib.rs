//! Bounded Model Context Protocol (MCP) client sessions and runtime tool bindings for Siumai.
//!
//! MCP servers are untrusted tool-definition and execution peers. `siumai-mcp` owns session
//! lifecycle, bounded discovery, local pre-approval schema validation, cancellation propagation,
//! multimodal tool outputs, and projection into Siumai's explicit
//! [`siumai_runtime::tool::ToolBinding`] contract—remote server annotations never grant execution
//! permissions.
//!
//! # Key Types
//!
//! - [`McpSession`] — live stdio or Streamable HTTP client session exposing tool discovery
//!   ([`McpSession::discover_tools`]), resources, prompts, progress feeds, and graceful shutdown.
//! - [`McpStdioConfig`] and [`McpHttpConfig`] — transport-specific session builders with bounded
//!   stderr capture, endpoint policies ([`McpHttpEndpointPolicy`]), proxy routing
//!   ([`HttpTransportRoute`]), and dynamic credential injection via [`McpHttpAuthProvider`].
//! - [`McpSessionConfig`], [`McpToolPolicy`], and [`McpLimits`] — host-controlled approval,
//!   concurrency, timeout, payload, and schema-complexity bounds.
//! - [`McpToolCatalog`] and [`McpToolDefinition`] — fingerprinted tool inventories projected into
//!   a runtime `ToolSet` via `into_tool_set()`.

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
