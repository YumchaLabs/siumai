//! Curated provider HTTP transport configuration and observation.
//!
//! This namespace exposes the curated stateless-HTTP configuration accepted by
//! facade provider builders, including `SystemProxy` (with guarded direct fallback),
//! `strict_direct()` (`Direct`), explicit trusted CONNECT routing, and
//! [`HttpClientTlsConfig`]. Provider credential sources use [`AuthRefresh`] and
//! [`CredentialRevision`].

pub use siumai_transport::{
    AttemptLoopOutcome, AuthRefresh, CredentialRevision, EndpointConfig, EndpointError,
    EndpointPolicy, HttpClientTlsConfig, HttpTransportRoute, LocalNetworkGrant, OfficialOrigin,
    ProviderHttpTransportSettings, ProxyBasicCredential, ProxyEndpoint, RequestBuildError,
    RequestHeaders, RetryLimit, RetryPolicy, RetryReason, TransportCallId, TransportConfigError,
    TransportEvent, TransportLimits, TransportObserver, TransportRetryPolicyError,
    TrustedHttpClient,
};
