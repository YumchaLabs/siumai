//! Public configuration and request-construction errors.

use thiserror::Error;

/// Endpoint validation or resolution failure.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum EndpointError {
    #[error("endpoint URL is invalid")]
    InvalidUrl,
    #[error("endpoint URL scheme is not allowed by its policy")]
    SchemeNotAllowed,
    #[error("endpoint URL must include a host")]
    MissingHost,
    #[error("endpoint URL must not contain user information")]
    UserInfoNotAllowed,
    #[error("endpoint URL must not contain a fragment")]
    FragmentNotAllowed,
    #[error("endpoint hostname is not allowed by its policy")]
    HostNotAllowed,
    #[error("endpoint resolved to an address forbidden by its policy")]
    AddressNotAllowed,
    #[error("endpoint DNS resolution failed")]
    ResolutionFailed,
    #[error("endpoint DNS resolution returned no addresses")]
    NoAddresses,
    #[error("credential audience does not match the endpoint origin")]
    AudienceMismatch,
    #[error("official provider origin is invalid")]
    InvalidOfficialOrigin,
    #[error("endpoint does not match its provider-owned official origin")]
    OfficialOriginMismatch,
    #[error("proxy endpoint must contain only its origin")]
    ProxyOriginMustBeRoot,
    #[error("endpoint policy cannot be used for a proxy")]
    ProxyPolicyNotAllowed,
}

/// Invalid transport settings.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum TransportConfigError {
    #[error("transport limit `{name}` must be greater than zero")]
    ZeroLimit { name: &'static str },
    #[error("maximum in-flight requests cannot exceed maximum idle connections per host")]
    InFlightExceedsConnections,
    #[error("aggregate buffered response byte limit must be at least max_response_bytes")]
    TotalBufferedBytesBelowResponseLimit,
    #[error("transport limit `{name}` exceeds its hard maximum of {maximum}")]
    LimitTooLarge { name: &'static str, maximum: usize },
    #[error("HTTP client construction failed")]
    ClientBuild,
    #[error("transport queue and in-flight capacities overflow")]
    CapacityOverflow,
    #[error("transport admission capacity exceeds its hard maximum of {maximum}")]
    AdmissionCapacityTooLarge { maximum: usize },
    #[error("a proxy route requires an explicit proxy endpoint")]
    ProxyRouteRequired,
    #[error("proxy credentials require an HTTPS proxy endpoint")]
    ProxyCredentialsRequireTls,
    #[error("trusted CONNECT routes require a public HTTPS provider endpoint")]
    ProxyDestinationMustBePublicHttps,
    #[error("proxy credential field `{field}` must not be empty")]
    ProxyCredentialEmpty { field: &'static str },
    #[error("proxy credential field `{field}` contains a control character")]
    ProxyCredentialControl { field: &'static str },
    #[error("proxy credential field `{field}` is invalid for Basic authentication")]
    ProxyCredentialInvalid { field: &'static str },
    #[error("proxy credential field `{field}` exceeds {maximum} bytes")]
    ProxyCredentialTooLarge { field: &'static str, maximum: usize },
    #[error("a custom reqwest client cannot be combined with a trusted CONNECT proxy route")]
    CustomClientConflictsWithProxyRoute,
    #[error(
        "a custom reqwest client cannot be combined with a strict Direct route; use with_tls_config instead"
    )]
    CustomClientConflictsWithDirectRoute,
    #[error("a prebuilt custom reqwest client cannot be combined with TLS/pool client options")]
    CustomClientConflictsWithTlsConfig,
    #[error("transport timeout `{name}` must be greater than zero")]
    ZeroTimeout { name: &'static str },
    #[error("transport timeout `{name}` is too large for this platform")]
    TimeoutTooLarge { name: &'static str },
}

/// Bounded, provider-neutral failures produced by the experimental provider
/// transport source.
///
/// Compatibility engines map the source classifications into their existing
/// provider-specific configuration errors. The underlying transport error is
/// retained as the direct source so diagnostics remain lossless.
#[derive(Debug, Error, PartialEq, Eq)]
pub enum ProviderTransportSourceError {
    /// A prebuilt transport cannot be combined with a settings override.
    #[error("a prebuilt transport cannot be combined with another settings snapshot")]
    SettingsConflict,
    /// The prebuilt or newly built transport does not have the expected typed
    /// base URL and endpoint policy.
    #[error("provider transport endpoint does not match the expected endpoint")]
    EndpointMismatch,
    /// The underlying transport builder rejected its configuration.
    #[error("invalid provider transport settings: {0}")]
    Transport(#[from] TransportConfigError),
}

/// Invalid immutable request plan.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum RequestBuildError {
    #[error("request target is invalid")]
    InvalidTarget,
    #[error("request target exceeds {maximum} bytes")]
    TargetTooLong { maximum: usize },
    #[error("request header is controlled by the transport")]
    ProtectedHeader,
    #[error("request header value is invalid")]
    InvalidHeaderValue,
    #[error("credential query parameter is invalid")]
    InvalidCredentialQuery,
    #[error("credential query exceeds {maximum} parameters")]
    TooManyCredentialQueryParameters { maximum: usize },
    #[error("encoded credential query exceeds {maximum} bytes")]
    CredentialQueryTooLarge { maximum: usize },
    #[error("authenticated request URL exceeds {maximum} bytes")]
    AuthenticatedUrlTooLong { maximum: usize },
    #[error("request has too many headers")]
    TooManyHeaders,
    #[error("request header value is too large")]
    HeaderValueTooLarge,
    #[error("request body exceeds {maximum} bytes")]
    BodyTooLarge { maximum: usize },
    #[error("multipart body exceeds {maximum} parts")]
    TooManyMultipartParts { maximum: usize },
    #[error("multipart field metadata is invalid")]
    InvalidMultipartMetadata,
    #[error("request JSON serialization failed")]
    JsonSerialization,
    #[error("idempotency header is invalid")]
    InvalidIdempotencyHeader,
    #[error("idempotency header conflicts with another request header")]
    IdempotencyHeaderConflict,
}

impl From<EndpointError> for siumai_core::Error {
    fn from(error: EndpointError) -> Self {
        siumai_core::Error::configuration("invalid transport endpoint configuration")
            .with_source(error)
    }
}

impl From<TransportConfigError> for siumai_core::Error {
    fn from(error: TransportConfigError) -> Self {
        siumai_core::Error::configuration("invalid transport configuration").with_source(error)
    }
}

impl From<RequestBuildError> for siumai_core::Error {
    fn from(error: RequestBuildError) -> Self {
        siumai_core::Error::invalid_input("invalid transport request plan").with_source(error)
    }
}
