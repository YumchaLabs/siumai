use std::error::Error as StdError;
use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use siumai_core::{Error as CoreError, ErrorKind, ResponseDiagnostics, SensitiveErrorSource};
use thiserror::Error;

#[derive(Default)]
pub(crate) struct McpSensitiveDetails {
    pub(crate) endpoint: Option<Arc<str>>,
    pub(crate) response_body: Option<Arc<[u8]>>,
    pub(crate) auth_challenge: Option<Arc<str>>,
    pub(crate) diagnostics: Option<ResponseDiagnostics>,
}

pub(crate) struct McpBackendSource {
    source: Box<dyn StdError + Send + Sync + 'static>,
    details: McpSensitiveDetails,
}

impl McpBackendSource {
    pub(crate) fn new(
        source: impl StdError + Send + Sync + 'static,
        details: McpSensitiveDetails,
    ) -> Self {
        Self {
            source: Box::new(source),
            details,
        }
    }
}

impl fmt::Debug for McpBackendSource {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("McpBackendSource")
            .field("source", &"[REDACTED]")
            .field("has_endpoint", &self.details.endpoint.is_some())
            .field(
                "response_body_bytes",
                &self.details.response_body.as_ref().map(|body| body.len()),
            )
            .field("has_auth_challenge", &self.details.auth_challenge.is_some())
            .finish()
    }
}

impl fmt::Display for McpBackendSource {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.source.fmt(formatter)
    }
}

impl StdError for McpBackendSource {
    fn source(&self) -> Option<&(dyn StdError + 'static)> {
        Some(self.source.as_ref())
    }
}

/// MCP connection, discovery, lifecycle, or projection failure.
#[derive(Error)]
#[non_exhaustive]
pub enum McpError {
    #[error("MCP limit `{name}` is zero or out of range")]
    InvalidLimit { name: &'static str },
    #[error("MCP namespace must be 1..=48 portable tool-name characters")]
    InvalidNamespace,
    #[error("MCP remote tool name must not be empty")]
    InvalidRemoteToolName,
    #[error("MCP HTTP endpoint is invalid")]
    InvalidEndpoint,
    #[error("MCP HTTP endpoint is not allowed by the configured policy")]
    EndpointNotAllowed,
    #[error("MCP HTTP header name or credential is invalid")]
    InvalidHttpHeader,
    #[error("MCP HTTP header is reserved for the transport")]
    ProtectedHttpHeader,
    #[error("MCP HTTP authorization was configured more than once")]
    ConflictingHttpAuthorization,
    #[error("MCP stdio configuration is invalid")]
    InvalidStdioConfig,
    #[error("failed to establish the MCP service")]
    Connect(#[source] siumai_core::Error),
    #[error("the MCP service is closed")]
    Closed,
    #[error("the MCP tool catalog changed; discover a fresh catalog before execution")]
    CatalogStale,
    #[error("the MCP tool catalog fingerprint no longer matches this binding")]
    CatalogFingerprintMismatch,
    #[error("MCP {operation} failed")]
    Operation {
        operation: &'static str,
        #[source]
        source: siumai_core::Error,
    },
    #[error("MCP discovery exceeded {maximum} pages")]
    PageLimitExceeded { maximum: usize },
    #[error("MCP discovery repeated a cursor")]
    RepeatedCursor { cursor: String },
    #[error("MCP {operation} exceeded {maximum} entries")]
    EntryLimitExceeded {
        operation: &'static str,
        maximum: usize,
    },
    #[error("MCP tool definition exceeded the configured byte limit")]
    SchemaLimitExceeded { tool: String, maximum: usize },
    #[error("MCP tool definition cannot be projected")]
    InvalidToolDefinition { tool: String, message: String },
    #[error("MCP tool catalog contains a conflicting model-visible name")]
    ToolNameConflict { name: String },
    #[error("MCP {operation} exceeded {maximum} bytes")]
    ResultLimitExceeded {
        operation: &'static str,
        maximum: usize,
    },
    #[error("failed to encode an MCP protocol value")]
    Encoding(&'static str),
    #[error("failed to close the MCP service")]
    Close(#[source] siumai_core::Error),
    #[error("the MCP service did not close before the configured deadline")]
    CloseTimeout,
}

pub(crate) fn backend_error(
    kind: ErrorKind,
    message: &'static str,
    source: impl StdError + Send + Sync + 'static,
) -> CoreError {
    let details = crate::transport::sensitive_details(&source);
    let mut error = CoreError::new(kind, message);
    if let Some(diagnostics) = details.diagnostics.clone() {
        error = error.with_diagnostics(diagnostics);
    }
    error.with_source(McpBackendSource::new(source, details))
}

pub(crate) fn operation_error(operation: &'static str, source: CoreError) -> McpError {
    McpError::Operation { operation, source }
}

impl fmt::Debug for McpError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut debug = formatter.debug_struct("McpError");
        match self {
            Self::InvalidLimit { name } => debug.field("kind", &"InvalidLimit").field("name", name),
            Self::InvalidNamespace => debug.field("kind", &"InvalidNamespace"),
            Self::InvalidRemoteToolName => debug.field("kind", &"InvalidRemoteToolName"),
            Self::InvalidEndpoint => debug.field("kind", &"InvalidEndpoint"),
            Self::EndpointNotAllowed => debug.field("kind", &"EndpointNotAllowed"),
            Self::InvalidHttpHeader => debug.field("kind", &"InvalidHttpHeader"),
            Self::ProtectedHttpHeader => debug.field("kind", &"ProtectedHttpHeader"),
            Self::ConflictingHttpAuthorization => {
                debug.field("kind", &"ConflictingHttpAuthorization")
            }
            Self::InvalidStdioConfig => debug.field("kind", &"InvalidStdioConfig"),
            Self::Connect(_) => debug
                .field("kind", &"Connect")
                .field("source", &"[REDACTED]"),
            Self::Closed => debug.field("kind", &"Closed"),
            Self::CatalogStale => debug.field("kind", &"CatalogStale"),
            Self::CatalogFingerprintMismatch => debug.field("kind", &"CatalogFingerprintMismatch"),
            Self::Operation { operation, source } => debug
                .field("kind", &"Operation")
                .field("operation", operation)
                .field("error_kind", &source.kind()),
            Self::PageLimitExceeded { maximum } => debug
                .field("kind", &"PageLimitExceeded")
                .field("maximum", maximum),
            Self::RepeatedCursor { cursor } => debug
                .field("kind", &"RepeatedCursor")
                .field("cursor_bytes", &cursor.len()),
            Self::EntryLimitExceeded { operation, maximum } => debug
                .field("kind", &"EntryLimitExceeded")
                .field("operation", operation)
                .field("maximum", maximum),
            Self::SchemaLimitExceeded { tool, maximum } => debug
                .field("kind", &"SchemaLimitExceeded")
                .field("tool_bytes", &tool.len())
                .field("maximum", maximum),
            Self::InvalidToolDefinition { tool, message } => debug
                .field("kind", &"InvalidToolDefinition")
                .field("tool_bytes", &tool.len())
                .field("message_bytes", &message.len()),
            Self::ToolNameConflict { name } => debug
                .field("kind", &"ToolNameConflict")
                .field("name_bytes", &name.len()),
            Self::ResultLimitExceeded { operation, maximum } => debug
                .field("kind", &"ResultLimitExceeded")
                .field("operation", operation)
                .field("maximum", maximum),
            Self::Encoding(message) => debug
                .field("kind", &"Encoding")
                .field("message_bytes", &message.len()),
            Self::Close(_) => debug.field("kind", &"Close").field("source", &"[REDACTED]"),
            Self::CloseTimeout => debug.field("kind", &"CloseTimeout"),
        }
        .finish()
    }
}

impl McpError {
    /// Classify failures, including cancellation and timeouts, without exposing peer data.
    pub fn kind(&self) -> ErrorKind {
        match self {
            Self::Connect(source) | Self::Operation { source, .. } | Self::Close(source) => {
                source.kind()
            }
            Self::CloseTimeout => ErrorKind::Timeout,
            Self::Closed | Self::CatalogStale | Self::CatalogFingerprintMismatch => {
                ErrorKind::Transport
            }
            Self::PageLimitExceeded { .. }
            | Self::EntryLimitExceeded { .. }
            | Self::SchemaLimitExceeded { .. }
            | Self::ResultLimitExceeded { .. } => ErrorKind::LimitExceeded,
            Self::RepeatedCursor { .. } | Self::Encoding(_) => ErrorKind::Protocol,
            _ => ErrorKind::InvalidInput,
        }
    }

    /// Return bounded HTTP response diagnostics (status, retry-after, request ID), if recorded.
    pub fn diagnostics(&self) -> Option<&ResponseDiagnostics> {
        match self {
            Self::Connect(error) | Self::Operation { source: error, .. } | Self::Close(error) => {
                error.diagnostics()
            }
            _ => None,
        }
    }

    /// Return the bounded server retry-after hint from a failed HTTP response, if present.
    pub fn retry_after(&self) -> Option<Duration> {
        self.diagnostics()
            .and_then(ResponseDiagnostics::retry_after)
    }

    /// Explicitly access a backend source that is redacted from default diagnostics.
    pub fn sensitive_source(&self) -> Option<&SensitiveErrorSource> {
        match self {
            Self::Connect(error) | Self::Operation { source: error, .. } | Self::Close(error) => {
                error.sensitive_source()
            }
            _ => None,
        }
    }

    /// Explicitly access a bounded HTTP error body retained by the MCP transport.
    pub fn sensitive_response_body(&self) -> Option<&[u8]> {
        self.backend_source()?.details.response_body.as_deref()
    }

    /// Explicitly access the endpoint retained for an HTTP status failure.
    pub fn sensitive_endpoint(&self) -> Option<&str> {
        self.backend_source()?.details.endpoint.as_deref()
    }

    /// Explicitly access an HTTP authentication challenge retained by the transport.
    pub fn sensitive_auth_challenge(&self) -> Option<&str> {
        self.backend_source()?.details.auth_challenge.as_deref()
    }

    fn backend_source(&self) -> Option<&McpBackendSource> {
        self.sensitive_source()?.expose().downcast_ref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ordinary_error_chains_keep_backend_sources_redacted() {
        let secret = "private-backend-canary";
        let failure = || {
            backend_error(
                ErrorKind::Transport,
                "MCP service failed",
                std::io::Error::other(secret),
            )
        };
        for error in [
            McpError::Connect(failure()),
            operation_error("tool discovery", failure()),
            McpError::Close(failure()),
        ] {
            let mut source = Some(&error as &(dyn StdError + 'static));
            while let Some(error) = source {
                assert!(!format!("{error:?} | {error}").contains(secret));
                source = error.source();
            }
            assert!(
                error
                    .sensitive_source()
                    .unwrap()
                    .expose()
                    .to_string()
                    .contains(secret)
            );
        }
    }

    #[test]
    fn remote_error_values_are_redacted_from_default_diagnostics() {
        let errors = [
            McpError::RepeatedCursor {
                cursor: "cursor-canary".to_string(),
            },
            McpError::SchemaLimitExceeded {
                tool: "remote-tool-canary".to_string(),
                maximum: 64,
            },
            McpError::InvalidToolDefinition {
                tool: "invalid-tool-canary".to_string(),
                message: "schema-message-canary".to_string(),
            },
            McpError::Encoding("encoding-message-canary"),
        ];

        for error in errors {
            let diagnostics = format!("{error:?} | {error}");
            for canary in [
                "cursor-canary",
                "remote-tool-canary",
                "invalid-tool-canary",
                "schema-message-canary",
                "encoding-message-canary",
            ] {
                assert!(!diagnostics.contains(canary));
            }
        }
    }

    #[test]
    fn backend_error_forwards_http_diagnostics_and_redacts_request_id() {
        let diagnostics = ResponseDiagnostics::default()
            .with_status(429)
            .with_retry_after(Duration::from_secs(9))
            .with_request_id("mcp-req-secret".into());
        let http_err = crate::transport::http_status_error_for_test(429, diagnostics);
        let core = backend_error(ErrorKind::RateLimited, "mcp limited", http_err);
        let mcp = McpError::Operation {
            operation: "tools/call",
            source: core,
        };
        assert_eq!(mcp.retry_after(), Some(Duration::from_secs(9)));
        assert_eq!(
            mcp.diagnostics().and_then(ResponseDiagnostics::request_id),
            Some("mcp-req-secret")
        );
        assert!(!format!("{mcp:?}").contains("mcp-req-secret"));
    }
}
