//! Provider stateless-HTTP transport settings.

use std::fmt;
use std::sync::Arc;
use std::time::{Duration, Instant};

use http::header::{HeaderName, HeaderValue};

use crate::proxy::HttpTransportRoute;
use crate::transport::TransportObserver;
use crate::{
    RequestBuildError, RequestHeaders, RetryPolicy, TransportConfigError, TransportLimits,
};

const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const DEFAULT_CALL_TIMEOUT: Duration = Duration::from_secs(15 * 60);
const DEFAULT_READ_TIMEOUT: Duration = Duration::from_secs(5 * 60);

#[derive(Debug, Default)]
struct NoopObserver;

impl TransportObserver for NoopObserver {
    fn observe(&self, _event: &crate::TransportEvent) {}
}

/// Closed, security-preserving TLS and connection-pool customization for Siumai-built
/// HTTP clients.
///
/// Unlike supplying an arbitrary [`reqwest::ClientBuilder`] hook (which could install
/// static DNS overrides or weaken redirect/TLS verification), this configuration exposes
/// only additive root certificates, optional client mTLS identity, and connection-pool /
/// HTTP/2 keepalive tuning while keeping Siumai's `GuardedDnsResolver`,
/// `redirect::Policy::none()`, `referer(false)`, and `retry::never()` structurally
/// authoritative.
#[derive(Clone, Default)]
pub struct HttpClientTlsConfig {
    extra_root_certs: Vec<reqwest::Certificate>,
    tls_certs_only: bool,
    identity: Option<reqwest::Identity>,
    pool_idle_timeout: Option<Duration>,
    http2_keep_alive_interval: Option<Duration>,
}

impl HttpClientTlsConfig {
    pub fn new() -> Self {
        Self::default()
    }

    /// Add one trusted root CA certificate (for private enterprise gateways or test CAs).
    pub fn with_root_certificate(mut self, cert: reqwest::Certificate) -> Self {
        self.extra_root_certs.push(cert);
        self
    }

    /// Add multiple trusted root CA certificates.
    pub fn with_root_certificates(
        mut self,
        certs: impl IntoIterator<Item = reqwest::Certificate>,
    ) -> Self {
        self.extra_root_certs.extend(certs);
        self
    }

    /// When `true`, trust ONLY the certificates added via [`Self::with_root_certificate`]
    /// instead of combining them with the default root store.
    pub const fn use_only_configured_root_certificates(mut self, only: bool) -> Self {
        self.tls_certs_only = only;
        self
    }

    /// Configure a client mTLS identity for mutual-TLS provider gateways.
    pub fn with_identity(mut self, identity: reqwest::Identity) -> Self {
        self.identity = Some(identity);
        self
    }

    /// Configure how long idle pooled connections remain open.
    pub const fn with_pool_idle_timeout(mut self, timeout: Duration) -> Self {
        self.pool_idle_timeout = Some(timeout);
        self
    }

    /// Configure the HTTP/2 PING keepalive interval.
    pub const fn with_http2_keep_alive_interval(mut self, interval: Duration) -> Self {
        self.http2_keep_alive_interval = Some(interval);
        self
    }

    pub(crate) fn apply_to(&self, mut builder: reqwest::ClientBuilder) -> reqwest::ClientBuilder {
        if self.tls_certs_only {
            builder = builder.tls_certs_only(self.extra_root_certs.clone());
        } else {
            for cert in &self.extra_root_certs {
                builder = builder.add_root_certificate(cert.clone());
            }
        }
        if let Some(identity) = &self.identity {
            builder = builder.identity(identity.clone());
        }
        if let Some(idle) = self.pool_idle_timeout {
            builder = builder.pool_idle_timeout(idle);
        }
        if let Some(interval) = self.http2_keep_alive_interval {
            builder = builder.http2_keep_alive_interval(interval);
        }
        builder
    }
}

impl fmt::Debug for HttpClientTlsConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("HttpClientTlsConfig")
            .field("extra_root_certs", &self.extra_root_certs.len())
            .field("tls_certs_only", &self.tls_certs_only)
            .field("identity_configured", &self.identity.is_some())
            .field("pool_idle_timeout", &self.pool_idle_timeout)
            .field("http2_keep_alive_interval", &self.http2_keep_alive_interval)
            .finish()
    }
}

/// Explicit wrapper around a caller-built [`reqwest::Client`].
///
/// Wrapping a prebuilt client acknowledges that redirect policy, DNS rebinding
/// checks, TLS verification, and proxy routing are caller-owned while Siumai
/// continues enforcing admission limits, deadlines, cancellation, replay-safe
/// retries, and bounded response reading.
#[derive(Clone)]
pub struct TrustedHttpClient(reqwest::Client);

impl TrustedHttpClient {
    pub fn new(client: reqwest::Client) -> Self {
        Self(client)
    }

    pub fn into_inner(self) -> reqwest::Client {
        self.0
    }
}

impl fmt::Debug for TrustedHttpClient {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("TrustedHttpClient([CALLER_MANAGED])")
    }
}

/// Immutable settings for one provider-owned stateless HTTP transport.
///
/// This value configures only [`crate::ProviderTransport`]. Provider WebSocket,
/// Realtime, media-session, external-download, and MCP transports retain their
/// own lifecycle-specific settings and never inherit this value implicitly.
/// [`HttpTransportRoute::SystemProxy`](crate::HttpTransportRoute::SystemProxy) is the
/// developer-friendly default (honoring `HTTP_PROXY`/`HTTPS_PROXY`/`ALL_PROXY`/`NO_PROXY`
/// when configured, and enforcing full local DNS and peer validation whenever connecting
/// directly). Hardened multi-tenant deployments may select
/// [`Self::strict_direct`] ([`HttpTransportRoute::Direct`](crate::HttpTransportRoute::Direct))
/// or one explicitly validated trusted CONNECT route for HTTPS provider origins.
/// Endpoint policy, authentication, DNS resolution, retry classification, and
/// per-request replay proof also remain explicit transport-builder inputs.
#[derive(Clone)]
pub struct ProviderHttpTransportSettings {
    limits: TransportLimits,
    retry_policy: RetryPolicy,
    connect_timeout: Duration,
    call_timeout: Duration,
    read_timeout: Duration,
    observer: Arc<dyn TransportObserver>,
    observer_configured: bool,
    route: HttpTransportRoute,
    custom_client: Option<TrustedHttpClient>,
    tls_config: Option<HttpClientTlsConfig>,
    default_headers: RequestHeaders,
}

impl ProviderHttpTransportSettings {
    /// Construct hardened multi-tenant settings using direct no-proxy routing
    /// with strict local DNS and peer validation.
    pub fn strict_direct() -> Self {
        Self {
            route: HttpTransportRoute::Direct,
            ..Self::default()
        }
    }

    /// Configure custom CA certificates, client mTLS identity, or connection-pool /
    /// HTTP/2 keepalive tuning while keeping Siumai's DNS, redirect, proxy, and retry
    /// invariants structurally unbypassable.
    ///
    /// Compatible with [`Self::strict_direct`], [`HttpTransportRoute::SystemProxy`],
    /// and [`HttpTransportRoute::TrustedConnect`]. Cannot be combined with
    /// [`Self::with_trusted_client`].
    pub fn with_tls_config(
        mut self,
        tls_config: HttpClientTlsConfig,
    ) -> Result<Self, TransportConfigError> {
        if self.custom_client.is_some() {
            return Err(TransportConfigError::CustomClientConflictsWithTlsConfig);
        }
        self.tls_config = Some(tls_config);
        Ok(self)
    }

    /// Supply an unmanaged, caller-built [`TrustedHttpClient`] instead of letting Siumai build one.
    ///
    /// Because a prebuilt client already finalized its redirect, DNS, TLS, retry, and proxy
    /// configuration, Siumai **cannot** enforce `redirect::Policy::none()` (meaning custom
    /// credential headers such as `x-api-key` could be forwarded if the client follows
    /// cross-origin redirects), local DNS rebinding guards, or peer validation on it.
    /// Siumai still enforces admission limits, call deadlines, cancellation, replay-safe
    /// retries, and bounded response reading.
    ///
    /// Prefer [`Self::with_tls_config`] whenever you only need custom CA certificates,
    /// mTLS identity, or pool tuning while keeping Siumai's security guarantees intact.
    ///
    /// Cannot be combined with [`HttpTransportRoute::Direct`] (including [`Self::strict_direct`]),
    /// [`HttpTransportRoute::TrustedConnect`], or [`Self::with_tls_config`].
    pub fn with_trusted_client(
        mut self,
        client: TrustedHttpClient,
    ) -> Result<Self, TransportConfigError> {
        if self.tls_config.is_some() {
            return Err(TransportConfigError::CustomClientConflictsWithTlsConfig);
        }
        match &self.route {
            HttpTransportRoute::Direct => {
                return Err(TransportConfigError::CustomClientConflictsWithDirectRoute);
            }
            HttpTransportRoute::TrustedConnect(_) => {
                return Err(TransportConfigError::CustomClientConflictsWithProxyRoute);
            }
            HttpTransportRoute::SystemProxy => {}
        }
        self.custom_client = Some(client);
        Ok(self)
    }

    /// Return whether a caller-managed [`TrustedHttpClient`] is configured.
    pub fn has_custom_client(&self) -> bool {
        self.custom_client.is_some()
    }

    pub(crate) fn custom_client(&self) -> Option<&reqwest::Client> {
        self.custom_client.as_ref().map(|client| &client.0)
    }

    pub(crate) fn tls_config(&self) -> Option<&HttpClientTlsConfig> {
        self.tls_config.as_ref()
    }
    /// Replace the bounded transport limits after validating their hard caps.
    ///
    /// Only fields applicable to provider stateless HTTP are consumed by
    /// [`crate::ProviderTransport`]. This does not propagate the value to any
    /// WebSocket, resource-download, or MCP transport.
    pub fn with_limits(mut self, limits: TransportLimits) -> Result<Self, TransportConfigError> {
        limits.validate()?;
        self.limits = limits;
        Ok(self)
    }

    /// Replace the provider-owned maximum retry policy.
    ///
    /// Replay safety and caller attempt caps can only narrow this policy when a
    /// request is executed.
    pub fn with_retry_policy(mut self, retry_policy: RetryPolicy) -> Self {
        self.retry_policy = retry_policy;
        self
    }

    /// Attach one validated non-credential default HTTP header sent on every provider
    /// HTTP call using these settings (for example gateway routing or tenant headers).
    ///
    /// Transport-controlled and common credential headers are rejected immediately.
    /// Per-call headers in [`siumai_core::CallOptions`] override default headers of the
    /// same name, protocol headers take precedence over both, and provider credential
    /// collisions are rejected before network submission.
    pub fn with_default_header(
        mut self,
        name: HeaderName,
        value: HeaderValue,
    ) -> Result<Self, RequestBuildError> {
        self.default_headers = self.default_headers.try_insert(name, value)?;
        Ok(self)
    }

    /// Replace all validated non-credential default HTTP headers for this settings snapshot.
    pub fn with_default_headers(mut self, headers: RequestHeaders) -> Self {
        self.default_headers = headers;
        self
    }

    /// Borrow the validated default non-credential HTTP headers.
    pub fn default_headers(&self) -> &RequestHeaders {
        &self.default_headers
    }

    /// Replace the provider HTTP connection timeout.
    pub fn with_connect_timeout(mut self, timeout: Duration) -> Result<Self, TransportConfigError> {
        validate_timeout("connect_timeout", timeout)?;
        self.connect_timeout = timeout;
        Ok(self)
    }

    /// Replace the total provider HTTP call timeout.
    pub fn with_call_timeout(mut self, timeout: Duration) -> Result<Self, TransportConfigError> {
        validate_timeout("call_timeout", timeout)?;
        self.call_timeout = timeout;
        Ok(self)
    }

    /// Replace the provider HTTP socket read timeout.
    pub fn with_read_timeout(mut self, timeout: Duration) -> Result<Self, TransportConfigError> {
        validate_timeout("read_timeout", timeout)?;
        self.read_timeout = timeout;
        Ok(self)
    }

    /// Install a synchronous, payload-free observer for provider HTTP attempts.
    pub fn with_observer(mut self, observer: Arc<dyn TransportObserver>) -> Self {
        self.observer = observer;
        self.observer_configured = true;
        self
    }

    /// Select the system-proxy, direct, or explicit trusted CONNECT route for provider HTTP.
    pub fn with_route(mut self, route: HttpTransportRoute) -> Result<Self, TransportConfigError> {
        if route.has_basic_auth() && route.proxy().is_some_and(|proxy| !proxy.uses_tls()) {
            return Err(TransportConfigError::ProxyCredentialsRequireTls);
        }
        if self.custom_client.is_some() {
            match &route {
                HttpTransportRoute::Direct => {
                    return Err(TransportConfigError::CustomClientConflictsWithDirectRoute);
                }
                HttpTransportRoute::TrustedConnect(_) => {
                    return Err(TransportConfigError::CustomClientConflictsWithProxyRoute);
                }
                HttpTransportRoute::SystemProxy => {}
            }
        }
        self.route = route;
        Ok(self)
    }

    pub fn limits(&self) -> &TransportLimits {
        &self.limits
    }

    pub fn retry_policy(&self) -> RetryPolicy {
        self.retry_policy
    }

    pub fn connect_timeout(&self) -> Duration {
        self.connect_timeout
    }

    pub fn call_timeout(&self) -> Duration {
        self.call_timeout
    }

    pub fn read_timeout(&self) -> Duration {
        self.read_timeout
    }

    pub(crate) fn observer(&self) -> &dyn TransportObserver {
        self.observer.as_ref()
    }

    pub fn route(&self) -> &HttpTransportRoute {
        &self.route
    }

    pub(crate) fn validate(&self) -> Result<(), TransportConfigError> {
        self.limits.validate()?;
        for (name, timeout) in [
            ("connect_timeout", self.connect_timeout),
            ("call_timeout", self.call_timeout),
            ("read_timeout", self.read_timeout),
        ] {
            validate_timeout(name, timeout)?;
        }
        if self.route.has_basic_auth() && self.route.proxy().is_some_and(|proxy| !proxy.uses_tls())
        {
            return Err(TransportConfigError::ProxyCredentialsRequireTls);
        }
        if self.custom_client.is_some() {
            if self.tls_config.is_some() {
                return Err(TransportConfigError::CustomClientConflictsWithTlsConfig);
            }
            match &self.route {
                HttpTransportRoute::Direct => {
                    return Err(TransportConfigError::CustomClientConflictsWithDirectRoute);
                }
                HttpTransportRoute::TrustedConnect(_) => {
                    return Err(TransportConfigError::CustomClientConflictsWithProxyRoute);
                }
                HttpTransportRoute::SystemProxy => {}
            }
        }
        if self.default_headers.validate(&self.limits).is_err() {
            return Err(TransportConfigError::DefaultHeadersInvalid);
        }
        Ok(())
    }
}

impl Default for ProviderHttpTransportSettings {
    fn default() -> Self {
        Self {
            limits: TransportLimits::default(),
            retry_policy: RetryPolicy::default(),
            connect_timeout: DEFAULT_CONNECT_TIMEOUT,
            call_timeout: DEFAULT_CALL_TIMEOUT,
            read_timeout: DEFAULT_READ_TIMEOUT,
            observer: Arc::new(NoopObserver),
            observer_configured: false,
            route: HttpTransportRoute::SystemProxy,
            custom_client: None,
            tls_config: None,
            default_headers: RequestHeaders::new(),
        }
    }
}

impl fmt::Debug for ProviderHttpTransportSettings {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ProviderHttpTransportSettings")
            .field("limits", &self.limits)
            .field("retry_policy", &self.retry_policy)
            .field("connect_timeout", &self.connect_timeout)
            .field("call_timeout", &self.call_timeout)
            .field("read_timeout", &self.read_timeout)
            .field("route", &self.route)
            .field("custom_client_configured", &self.custom_client.is_some())
            .field("tls_config", &self.tls_config)
            .field("default_headers", &self.default_headers)
            .field("observer_configured", &self.observer_configured)
            .finish()
    }
}

fn validate_timeout(name: &'static str, timeout: Duration) -> Result<(), TransportConfigError> {
    if timeout.is_zero() {
        return Err(TransportConfigError::ZeroTimeout { name });
    }
    if Instant::now().checked_add(timeout).is_none() {
        return Err(TransportConfigError::TimeoutTooLarge { name });
    }
    Ok(())
}
