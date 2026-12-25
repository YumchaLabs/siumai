//! Bounded, replay-safe HTTP and WebSocket transport for Siumai providers.
//!
//! `siumai-transport` owns network execution mechanics while keeping protocol codecs in
//! `siumai-protocol-*` crates and credentials, endpoints, and wire error interpretation in
//! provider crates.
//!
//! # Key Capabilities
//!
//! - **Endpoint isolation & validation**: [`EndpointConfig`], [`EndpointPolicy`],
//!   [`OfficialOrigin`], and [`LocalNetworkGrant`] enforce scheme, host, proxy, redirect, and
//!   credential-audience boundaries before any request leaves the process.
//! - **Replay-safe retries**: [`ProviderTransport`] pairs [`RetryPolicy`], explicit
//!   [`ReplaySafety`] proofs, optional [`IdempotencyHeader`] keys, and [`retry_after_from_headers`]
//!   parsing so non-idempotent or already-committed calls are never blindly replayed.
//! - **Bounded I/O & framing**: [`TransportLimits`] bounds response bodies, error excerpts,
//!   headers, and SSE frames ([`framing`]); [`ResourceDownloader`] applies the same destination and
//!   size guards to media downloads.
//! - **Credential hygiene**: [`AuthApplier`], [`RequestHeaders`], and sensitive header helpers
//!   prevent secrets from leaking into `Debug`, logs, or redirected origins.
//! - **Proxies & TLS**: [`HttpTransportRoute`], [`ProxyEndpoint`], [`ProviderHttpTransportSettings`],
//!   and [`HttpClientTlsConfig`] expose explicit route and TLS configuration.
//!
//! # Optional Features
//!
//! - `websocket` — enables bounded WebSocket transport (`WebSocketTransport`,
//!   `WebSocketEndpoint`, and `WebSocketConnection`) used by streaming audio and Realtime/Responses
//!   WebSocket providers.
#![deny(unsafe_code)]

mod auth;
mod endpoint;
mod error;
pub mod framing;
mod limits;
mod proxy;
mod replay;
mod request;
mod resource;
mod settings;
mod transport;
#[cfg(feature = "websocket")]
mod websocket;

/// Experimental provider-author integration seams.
///
/// These APIs are intentionally kept outside the stable transport root and
/// facade re-exports. They are for provider crates that need to compose an
/// already configured transport without taking ownership of provider
/// credentials, profile policy, or complete runtime identity. The current
/// seam is limited to configured-versus-prebuilt source resolution for the
/// compatibility engines.
pub mod experimental;

pub use auth::{
    AuthApplier, AuthContext, AuthRefresh, CredentialPatch, CredentialRevision, NoAuth,
    sensitive_bearer_header_value, sensitive_header_value, sensitive_prefixed_header_value,
};
pub use endpoint::{
    CredentialAudience, EndpointConfig, EndpointPolicy, LocalNetworkGrant, OfficialOrigin,
    Resolver, SystemResolver,
};
pub use error::{EndpointError, RequestBuildError, TransportConfigError};
pub use limits::TransportLimits;
pub use proxy::{HttpTransportRoute, ProxyBasicCredential, ProxyEndpoint};
pub use replay::{IdempotencyHeader, ReplaySafety, RetryPolicy, TransportRetryPolicyError};
pub use request::{
    MultipartBody, MultipartPart, RequestBody, RequestHeaders, RequestPlan, RequestTarget,
};
pub use resource::{
    DownloadedResource, ResourceDownloadOptions, ResourceDownloader, ResourceDownloaderBuilder,
    ResourceProvenance, ResourceUrl, ResourceUrlError,
};
pub use settings::{HttpClientTlsConfig, ProviderHttpTransportSettings, TrustedHttpClient};
pub use transport::{
    AttemptLoopOutcome, ProviderTransport, ProviderTransportBuilder, ResponseHeaders,
    RetryClassifier, RetryLimit, RetryReason, TransportByteStream, TransportCallId, TransportEvent,
    TransportObserver, TransportResponse, TransportStreamResponse, parse_retry_after,
    parse_retry_after_ms, retry_after_from_headers,
};
#[cfg(feature = "websocket")]
pub use websocket::{
    WebSocketConnection, WebSocketEndpoint, WebSocketReceiver, WebSocketSender, WebSocketTransport,
    WebSocketTransportBuilder,
};
