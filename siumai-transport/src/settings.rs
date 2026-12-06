//! Provider stateless-HTTP transport settings.

use std::fmt;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::proxy::HttpTransportRoute;
use crate::transport::TransportObserver;
use crate::{RetryPolicy, TransportConfigError, TransportLimits};

const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const DEFAULT_CALL_TIMEOUT: Duration = Duration::from_secs(15 * 60);
const DEFAULT_READ_TIMEOUT: Duration = Duration::from_secs(5 * 60);

#[derive(Debug, Default)]
struct NoopObserver;

impl TransportObserver for NoopObserver {
    fn observe(&self, _event: &crate::TransportEvent) {}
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
    custom_client: Option<reqwest::Client>,
    client_customizer: Option<ClientBuilderCustomizer>,
}

type ClientBuilderCustomizer =
    Arc<dyn Fn(reqwest::ClientBuilder) -> reqwest::ClientBuilder + Send + Sync>;

impl ProviderHttpTransportSettings {
    /// Construct hardened multi-tenant settings using direct no-proxy routing
    /// with strict local DNS and peer validation.
    pub fn strict_direct() -> Self {
        Self {
            route: HttpTransportRoute::Direct,
            ..Self::default()
        }
    }

    /// Customize the underlying [`reqwest::ClientBuilder`] (for example, custom CA
    /// certificates, client mTLS identity, or HTTP/2 tuning) while keeping Siumai's
    /// mandatory security invariants authoritative.
    ///
    /// Siumai applies `.redirect(Policy::none())`, `.referer(false)`,
    /// `.retry(reqwest::retry::never())`, proxy routing, and DNS/peer validation
    /// **after** invoking this hook, so those invariants cannot be weakened.
    ///
    /// Compatible with [`Self::strict_direct`], [`HttpTransportRoute::SystemProxy`],
    /// and [`HttpTransportRoute::TrustedConnect`]. Cannot be combined with
    /// [`Self::with_custom_client`].
    pub fn with_client_customizer<F>(mut self, customizer: F) -> Result<Self, TransportConfigError>
    where
        F: Fn(reqwest::ClientBuilder) -> reqwest::ClientBuilder + Send + Sync + 'static,
    {
        if self.custom_client.is_some() {
            return Err(TransportConfigError::CustomClientConflictsWithCustomizer);
        }
        self.client_customizer = Some(Arc::new(customizer));
        Ok(self)
    }

    /// Supply an unmanaged, caller-built [`reqwest::Client`] instead of letting Siumai build one.
    ///
    /// Because a prebuilt client already finalized its redirect, DNS, TLS, retry, and proxy
    /// configuration, Siumai **cannot** enforce `redirect::Policy::none()` (meaning custom
    /// credential headers such as `x-api-key` could be forwarded if the client follows
    /// cross-origin redirects), local DNS rebinding guards, or peer validation on it.
    /// Siumai still enforces admission limits, call deadlines, cancellation, replay-safe
    /// retries, and bounded response reading.
    ///
    /// Prefer [`Self::with_client_customizer`] whenever you only need custom TLS or pool
    /// settings while keeping Siumai's security guarantees intact.
    ///
    /// Cannot be combined with [`HttpTransportRoute::Direct`] (including [`Self::strict_direct`]),
    /// [`HttpTransportRoute::TrustedConnect`], or [`Self::with_client_customizer`].
    pub fn with_custom_client(
        mut self,
        client: reqwest::Client,
    ) -> Result<Self, TransportConfigError> {
        if self.client_customizer.is_some() {
            return Err(TransportConfigError::CustomClientConflictsWithCustomizer);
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

    /// Return whether a caller-managed custom [`reqwest::Client`] is configured.
    pub fn has_custom_client(&self) -> bool {
        self.custom_client.is_some()
    }

    pub(crate) fn custom_client(&self) -> Option<&reqwest::Client> {
        self.custom_client.as_ref()
    }

    pub(crate) fn client_customizer(&self) -> Option<&ClientBuilderCustomizer> {
        self.client_customizer.as_ref()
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
            if self.client_customizer.is_some() {
                return Err(TransportConfigError::CustomClientConflictsWithCustomizer);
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
            client_customizer: None,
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
            .field(
                "client_customizer_configured",
                &self.client_customizer.is_some(),
            )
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
