use std::collections::BTreeMap;
use std::ffi::{OsStr, OsString};
use std::fmt;
use std::num::NonZeroUsize;
use std::path::PathBuf;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use http::header::{AUTHORIZATION, HeaderMap, HeaderName, HeaderValue};
#[allow(deprecated)]
use rmcp::model::Root;
use rmcp::model::{ElicitRequestParams, ElicitResult};
use secrecy::{ExposeSecret, SecretString};
use siumai_core::{CallOptions, Cancellation, Error as CoreError};
use siumai_runtime::tool::{ApprovalPolicy, RecoveryPolicy, ToolConcurrency, ToolEffect};
use siumai_transport::HttpTransportRoute;

use crate::limits::checked_timeout;
use crate::{McpError, McpLimits};

/// Default stderr ring-buffer size used by [`McpStdioStderr::PipedBounded`].
pub const DEFAULT_STDIO_STDERR_BYTES: usize = 64 * 1024;

/// Dynamic bearer token provider for Streamable HTTP MCP sessions.
///
/// Implementations supply short-lived credentials (such as OAuth 2.0 access tokens)
/// and can refresh expired credentials automatically when the server returns `401 Unauthorized`.
#[async_trait]
pub trait McpHttpAuthProvider: Send + Sync {
    /// Return the current bearer token (without the `Bearer ` prefix).
    async fn bearer_token(&self) -> Result<SecretString, CoreError>;

    /// Refresh and return a new bearer token after a `401 Unauthorized` response.
    ///
    /// Called at most once per HTTP request.
    async fn refresh_after_unauthorized(&self) -> Result<SecretString, CoreError> {
        self.bearer_token().await
    }
}

/// How the MCP stdio child process's standard error stream is handled.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum McpStdioStderr {
    /// Inherit the parent process's standard error stream.
    #[default]
    Inherit,
    /// Discard child standard error output (`Stdio::null()`).
    Null,
    /// Pipe standard error and drain it continuously into a bounded tail buffer so the
    /// child process can never deadlock on a full pipe.
    PipedBounded { max_bytes: usize },
}

impl McpStdioStderr {
    /// Pipe standard error with the default bounded buffer size (64 KiB).
    pub const fn piped_default() -> Self {
        Self::PipedBounded {
            max_bytes: DEFAULT_STDIO_STDERR_BYTES,
        }
    }

    /// Pipe standard error with an explicit non-zero byte bound.
    pub fn piped_bounded(max_bytes: usize) -> Result<Self, McpError> {
        if max_bytes == 0 {
            return Err(McpError::InvalidStdioConfig);
        }
        Ok(Self::PipedBounded { max_bytes })
    }
}

/// Composable configuration for spawning a local stdio MCP server process.
#[derive(Clone)]
pub struct McpStdioConfig {
    pub(crate) program: OsString,
    pub(crate) args: Vec<OsString>,
    pub(crate) env: BTreeMap<String, SecretString>,
    pub(crate) clear_env: bool,
    pub(crate) cwd: Option<PathBuf>,
    pub(crate) stderr: McpStdioStderr,
    pub(crate) session: McpSessionConfig,
}

impl fmt::Debug for McpStdioConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("McpStdioConfig")
            .field("arg_count", &self.args.len())
            .field("env_count", &self.env.len())
            .field("clear_env", &self.clear_env)
            .field("has_cwd", &self.cwd.is_some())
            .field("stderr", &self.stderr)
            .field("session", &self.session)
            .finish_non_exhaustive()
    }
}

impl McpStdioConfig {
    /// Create a stdio server configuration with inherited environment/stderr and safe session defaults.
    pub fn new<I, S>(program: impl AsRef<OsStr>, args: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<OsStr>,
    {
        Self {
            program: program.as_ref().to_os_string(),
            args: args
                .into_iter()
                .map(|arg| arg.as_ref().to_os_string())
                .collect(),
            env: BTreeMap::new(),
            clear_env: false,
            cwd: None,
            stderr: McpStdioStderr::default(),
            session: McpSessionConfig::default(),
        }
    }

    /// Add or override one child process environment variable. Values are held in [`SecretString`].
    pub fn with_env(
        mut self,
        key: impl Into<String>,
        value: impl Into<SecretString>,
    ) -> Result<Self, McpError> {
        let key = key.into();
        let value = value.into();
        if key.is_empty()
            || key.contains('=')
            || key.contains('\0')
            || value.expose_secret().contains('\0')
        {
            return Err(McpError::InvalidStdioConfig);
        }
        self.env.insert(key, value);
        Ok(self)
    }

    /// Add or override multiple child process environment variables.
    pub fn with_envs<I, K, V>(mut self, vars: I) -> Result<Self, McpError>
    where
        I: IntoIterator<Item = (K, V)>,
        K: Into<String>,
        V: Into<SecretString>,
    {
        for (key, value) in vars {
            self = self.with_env(key, value)?;
        }
        Ok(self)
    }

    /// Control whether the child process starts from a cleared environment before applying `env`.
    pub const fn with_clear_env(mut self, clear: bool) -> Self {
        self.clear_env = clear;
        self
    }

    /// Set the working directory of the spawned child process.
    pub fn with_cwd(mut self, cwd: impl Into<PathBuf>) -> Self {
        self.cwd = Some(cwd.into());
        self
    }

    /// Configure how child standard error output is handled.
    pub fn with_stderr(mut self, stderr: McpStdioStderr) -> Result<Self, McpError> {
        if matches!(stderr, McpStdioStderr::PipedBounded { max_bytes: 0 }) {
            return Err(McpError::InvalidStdioConfig);
        }
        self.stderr = stderr;
        Ok(self)
    }

    /// Replace the shared MCP session configuration.
    pub fn with_session_config(mut self, session: McpSessionConfig) -> Self {
        self.session = session;
        self
    }

    pub fn with_namespace(mut self, namespace: impl Into<String>) -> Result<Self, McpError> {
        self.session = self.session.with_namespace(namespace)?;
        Ok(self)
    }

    pub fn with_limits(mut self, limits: McpLimits) -> Self {
        self.session = self.session.with_limits(limits);
        self
    }

    pub fn with_connect_timeout(mut self, value: Duration) -> Result<Self, McpError> {
        self.session = self.session.with_connect_timeout(value)?;
        Ok(self)
    }

    pub fn with_discovery_timeout(mut self, value: Duration) -> Result<Self, McpError> {
        self.session = self.session.with_discovery_timeout(value)?;
        Ok(self)
    }

    pub fn with_call_timeout(mut self, value: Duration) -> Result<Self, McpError> {
        self.session = self.session.with_call_timeout(value)?;
        Ok(self)
    }

    pub fn with_connect_options(mut self, options: CallOptions) -> Self {
        self.session = self.session.with_connect_options(options);
        self
    }

    pub fn with_default_tool_policy(mut self, policy: McpToolPolicy) -> Self {
        self.session = self.session.with_default_tool_policy(policy);
        self
    }

    pub fn with_tool_policy(
        mut self,
        name: impl Into<String>,
        policy: McpToolPolicy,
    ) -> Result<Self, McpError> {
        self.session = self.session.with_tool_policy(name, policy)?;
        Ok(self)
    }
}

/// Policy for Streamable HTTP MCP endpoints.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum McpHttpEndpointPolicy {
    /// Require HTTPS for every remote endpoint.
    #[default]
    HttpsOnly,
    /// Additionally allow plain HTTP for literal loopback hosts.
    AllowHttpLoopback,
}

/// Trusted host policy for one remote MCP tool.
///
/// MCP annotations are descriptive hints and never override these values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct McpToolPolicy {
    effect: ToolEffect,
    concurrency: ToolConcurrency,
    approval: ApprovalPolicy,
    recovery: RecoveryPolicy,
}

impl Default for McpToolPolicy {
    fn default() -> Self {
        Self {
            effect: ToolEffect::SideEffecting,
            concurrency: ToolConcurrency::Sequential,
            approval: ApprovalPolicy::Required,
            recovery: RecoveryPolicy::NeverReplay,
        }
    }
}

impl McpToolPolicy {
    /// Auto-approve trusted side-effecting tools for sequential execution without replay.
    pub fn trusted_auto_approved() -> Self {
        Self::default().with_approval(ApprovalPolicy::NotRequired)
    }

    /// Auto-approve a tool the host trusts to be read-only with up to eight concurrent calls.
    pub fn read_only_auto_approved() -> Self {
        Self {
            effect: ToolEffect::ReadOnly,
            concurrency: ToolConcurrency::SafeParallel {
                max_in_flight: NonZeroUsize::new(8).unwrap(),
            },
            approval: ApprovalPolicy::NotRequired,
            recovery: RecoveryPolicy::RetryWhenKnownNotApplied,
        }
    }

    pub fn with_effect(mut self, value: ToolEffect) -> Self {
        self.effect = value;
        self
    }

    pub fn with_concurrency(mut self, value: ToolConcurrency) -> Self {
        self.concurrency = value;
        self
    }

    pub fn with_approval(mut self, value: ApprovalPolicy) -> Self {
        self.approval = value;
        self
    }

    pub fn with_recovery(mut self, value: RecoveryPolicy) -> Self {
        self.recovery = value;
        self
    }

    pub(crate) fn effect(self) -> ToolEffect {
        self.effect
    }

    pub(crate) fn concurrency(self) -> ToolConcurrency {
        self.concurrency
    }

    pub(crate) fn approval(self) -> ApprovalPolicy {
        self.approval
    }

    pub(crate) fn recovery(self) -> RecoveryPolicy {
        self.recovery
    }
}

pub(crate) type ElicitationHandler = Arc<
    dyn Fn(ElicitRequestParams, Cancellation) -> Pin<Box<dyn Future<Output = ElicitResult> + Send>>
        + Send
        + Sync,
>;

/// Host configuration shared by stdio and Streamable HTTP sessions.
#[derive(Clone)]
pub struct McpSessionConfig {
    pub(crate) namespace: Option<String>,
    pub(crate) limits: McpLimits,
    pub(crate) connect_timeout: Duration,
    pub(crate) discovery_timeout: Duration,
    pub(crate) call_timeout: Duration,
    pub(crate) connect_options: CallOptions,
    #[allow(deprecated)]
    pub(crate) roots: Option<Arc<[Root]>>,
    pub(crate) elicitation: Option<ElicitationHandler>,
    default_tool_policy: McpToolPolicy,
    tool_policies: BTreeMap<String, McpToolPolicy>,
}

impl Default for McpSessionConfig {
    fn default() -> Self {
        Self {
            namespace: None,
            limits: McpLimits::default(),
            connect_timeout: Duration::from_secs(15),
            discovery_timeout: Duration::from_secs(15),
            call_timeout: Duration::from_secs(60),
            connect_options: CallOptions::default(),
            roots: None,
            elicitation: None,
            default_tool_policy: McpToolPolicy::default(),
            tool_policies: BTreeMap::new(),
        }
    }
}

impl fmt::Debug for McpSessionConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("McpSessionConfig")
            .field("namespace", &self.namespace)
            .field("limits", &self.limits)
            .field("connect_timeout", &self.connect_timeout)
            .field("discovery_timeout", &self.discovery_timeout)
            .field("call_timeout", &self.call_timeout)
            .field("has_roots", &self.roots.is_some())
            .field("has_elicitation_handler", &self.elicitation.is_some())
            .field("default_tool_policy", &self.default_tool_policy)
            .field("tool_policy_count", &self.tool_policies.len())
            .finish_non_exhaustive()
    }
}

impl McpSessionConfig {
    pub fn with_namespace(mut self, namespace: impl Into<String>) -> Result<Self, McpError> {
        let namespace = namespace.into();
        if namespace.is_empty()
            || namespace.len() > 48
            || !namespace.bytes().all(portable_name_byte)
        {
            return Err(McpError::InvalidNamespace);
        }
        self.namespace = Some(namespace);
        Ok(self)
    }

    pub fn with_limits(mut self, limits: McpLimits) -> Self {
        self.limits = limits;
        self
    }

    pub fn with_connect_timeout(mut self, value: Duration) -> Result<Self, McpError> {
        self.connect_timeout = checked_timeout("connect_timeout", value)?;
        Ok(self)
    }

    pub fn with_discovery_timeout(mut self, value: Duration) -> Result<Self, McpError> {
        self.discovery_timeout = checked_timeout("discovery_timeout", value)?;
        Ok(self)
    }

    pub fn with_call_timeout(mut self, value: Duration) -> Result<Self, McpError> {
        self.call_timeout = checked_timeout("call_timeout", value)?;
        Ok(self)
    }

    /// Apply a caller deadline and cancellation to connection setup.
    pub fn with_connect_options(mut self, options: CallOptions) -> Self {
        self.connect_options = options;
        self
    }

    /// Advertise the host-selected roots on peers that support the legacy Roots capability.
    #[allow(deprecated)]
    pub fn with_roots(mut self, roots: impl IntoIterator<Item = Root>) -> Self {
        self.roots = Some(roots.into_iter().collect());
        self
    }

    /// Handle form and URL elicitations with host-provided consent and input collection.
    ///
    /// One handler may run per session. It receives a cancellation token that is cancelled
    /// when the request is dropped, interrupted by the peer, or reaches the call timeout.
    pub fn with_elicitation_handler<F, Fut>(mut self, handler: F) -> Self
    where
        F: Fn(ElicitRequestParams, Cancellation) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = ElicitResult> + Send + 'static,
    {
        self.elicitation = Some(Arc::new(move |request, cancellation| {
            Box::pin(handler(request, cancellation))
        }));
        self
    }

    pub fn with_default_tool_policy(mut self, policy: McpToolPolicy) -> Self {
        self.default_tool_policy = policy;
        self
    }

    pub fn with_tool_policy(
        mut self,
        remote_name: impl Into<String>,
        policy: McpToolPolicy,
    ) -> Result<Self, McpError> {
        let remote_name = remote_name.into();
        if remote_name.is_empty() {
            return Err(McpError::InvalidRemoteToolName);
        }
        self.tool_policies.insert(remote_name, policy);
        Ok(self)
    }

    pub(crate) fn tool_policy(&self, remote_name: &str) -> McpToolPolicy {
        self.tool_policies
            .get(remote_name)
            .copied()
            .unwrap_or(self.default_tool_policy)
    }
}

pub(crate) fn portable_name_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_')
}

/// Composable Streamable HTTP endpoint, origin credentials, and session configuration.
#[derive(Clone)]
pub struct McpHttpConfig {
    pub(crate) url: String,
    pub(crate) endpoint_policy: McpHttpEndpointPolicy,
    pub(crate) route: HttpTransportRoute,
    pub(crate) session: McpSessionConfig,
    bearer_token: Option<SecretString>,
    auth_provider: Option<Arc<dyn McpHttpAuthProvider>>,
    headers: HeaderMap,
}

impl fmt::Debug for McpHttpConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("McpHttpConfig")
            .field("url", &"[REDACTED]")
            .field("endpoint_policy", &self.endpoint_policy)
            .field("route", &self.route)
            .field("session", &self.session)
            .field("has_bearer_token", &self.bearer_token.is_some())
            .field("has_auth_provider", &self.auth_provider.is_some())
            .field("header_count", &self.headers.len())
            .finish()
    }
}

impl McpHttpConfig {
    /// Configure an HTTPS endpoint with system proxy routing and approval-required tools.
    pub fn new(url: impl Into<String>) -> Self {
        Self {
            url: url.into(),
            endpoint_policy: McpHttpEndpointPolicy::default(),
            route: HttpTransportRoute::default(),
            session: McpSessionConfig::default(),
            bearer_token: None,
            auth_provider: None,
            headers: HeaderMap::new(),
        }
    }

    /// Set an origin bearer credential without the `Bearer ` prefix.
    pub fn with_bearer_token(mut self, token: impl Into<SecretString>) -> Result<Self, McpError> {
        if self.headers.contains_key(AUTHORIZATION) || self.auth_provider.is_some() {
            return Err(McpError::ConflictingHttpAuthorization);
        }
        let token = token.into();
        let value = token.expose_secret();
        if value.is_empty() || !value.bytes().all(|byte| byte.is_ascii_graphic()) {
            return Err(McpError::InvalidHttpHeader);
        }
        self.bearer_token = Some(token);
        Ok(self)
    }

    /// Configure a dynamic bearer token provider supporting automatic `401` refresh.
    ///
    /// Mutually exclusive with [`Self::with_bearer_token`] and an explicit `Authorization` header.
    pub fn with_auth_provider(
        mut self,
        provider: Arc<dyn McpHttpAuthProvider>,
    ) -> Result<Self, McpError> {
        if self.bearer_token.is_some() || self.headers.contains_key(AUTHORIZATION) {
            return Err(McpError::ConflictingHttpAuthorization);
        }
        self.auth_provider = Some(provider);
        Ok(self)
    }

    /// Set an additional origin header, including custom authentication schemes and API keys.
    ///
    /// Header names and values are validated and kept out of diagnostics. An explicit
    /// `Authorization` header, bearer token, and dynamic auth provider are mutually exclusive.
    pub fn with_header(mut self, name: &str, value: &str) -> Result<Self, McpError> {
        let name = HeaderName::try_from(name).map_err(|_| McpError::InvalidHttpHeader)?;
        if protected_header(&name) {
            return Err(McpError::ProtectedHttpHeader);
        }
        if name == AUTHORIZATION && (self.bearer_token.is_some() || self.auth_provider.is_some()) {
            return Err(McpError::ConflictingHttpAuthorization);
        }
        let mut value = HeaderValue::from_str(value).map_err(|_| McpError::InvalidHttpHeader)?;
        value.set_sensitive(true);
        self.headers.insert(name, value);
        Ok(self)
    }

    pub fn with_endpoint_policy(mut self, policy: McpHttpEndpointPolicy) -> Self {
        self.endpoint_policy = policy;
        self
    }

    /// Select the route used for POST, GET/SSE, and session deletion.
    pub fn with_route(mut self, route: HttpTransportRoute) -> Self {
        self.route = route;
        self
    }

    /// Replace the shared configuration, including roots, elicitation, and session limits.
    pub fn with_session_config(mut self, session: McpSessionConfig) -> Self {
        self.session = session;
        self
    }

    pub fn with_limits(mut self, limits: McpLimits) -> Self {
        self.session = self.session.with_limits(limits);
        self
    }

    pub fn with_connect_timeout(mut self, value: Duration) -> Result<Self, McpError> {
        self.session = self.session.with_connect_timeout(value)?;
        Ok(self)
    }

    pub fn with_discovery_timeout(mut self, value: Duration) -> Result<Self, McpError> {
        self.session = self.session.with_discovery_timeout(value)?;
        Ok(self)
    }

    pub fn with_call_timeout(mut self, value: Duration) -> Result<Self, McpError> {
        self.session = self.session.with_call_timeout(value)?;
        Ok(self)
    }

    pub fn with_connect_options(mut self, options: CallOptions) -> Self {
        self.session = self.session.with_connect_options(options);
        self
    }

    pub fn with_default_tool_policy(mut self, policy: McpToolPolicy) -> Self {
        self.session = self.session.with_default_tool_policy(policy);
        self
    }

    pub fn with_tool_policy(
        mut self,
        name: impl Into<String>,
        policy: McpToolPolicy,
    ) -> Result<Self, McpError> {
        self.session = self.session.with_tool_policy(name, policy)?;
        Ok(self)
    }

    pub(crate) fn origin_headers(&self) -> Result<HeaderMap, McpError> {
        let mut headers = self.headers.clone();
        if let Some(token) = &self.bearer_token {
            let value = siumai_transport::sensitive_bearer_header_value(token.expose_secret())
                .map_err(|_| McpError::InvalidHttpHeader)?;
            headers.insert(AUTHORIZATION, value);
        }
        Ok(headers)
    }

    pub(crate) fn into_parts(
        self,
    ) -> (
        String,
        HttpTransportRoute,
        McpSessionConfig,
        Option<Arc<dyn McpHttpAuthProvider>>,
    ) {
        (self.url, self.route, self.session, self.auth_provider)
    }
}

fn protected_header(name: &HeaderName) -> bool {
    let name = name.as_str();
    name.starts_with("mcp-")
        || matches!(
            name,
            "accept"
                | "accept-encoding"
                | "connection"
                | "content-encoding"
                | "content-length"
                | "content-type"
                | "expect"
                | "host"
                | "last-event-id"
                | "proxy-authorization"
                | "proxy-connection"
                | "te"
                | "trailer"
                | "transfer-encoding"
                | "upgrade"
        )
}

#[cfg(test)]
mod tests {
    use super::*;
    use siumai_transport::{ProxyBasicCredential, ProxyEndpoint};

    #[test]
    fn auto_approved_tool_presets_define_effect_concurrency_and_recovery() {
        let trusted = McpToolPolicy::trusted_auto_approved();
        assert_eq!(trusted.effect(), ToolEffect::SideEffecting);
        assert_eq!(trusted.concurrency(), ToolConcurrency::Sequential);
        assert_eq!(trusted.approval(), ApprovalPolicy::NotRequired);
        assert_eq!(trusted.recovery(), RecoveryPolicy::NeverReplay);

        let read_only = McpToolPolicy::read_only_auto_approved();
        assert_eq!(read_only.effect(), ToolEffect::ReadOnly);
        assert!(
            matches!(read_only.concurrency(), ToolConcurrency::SafeParallel { max_in_flight } if max_in_flight.get() == 8)
        );
        assert_eq!(read_only.approval(), ApprovalPolicy::NotRequired);
        assert_eq!(
            read_only.recovery(),
            RecoveryPolicy::RetryWhenKnownNotApplied
        );
    }

    #[test]
    fn http_defaults_and_composed_credentials_are_redacted() {
        let config = McpHttpConfig::new("https://example.test/mcp?key=url-canary");
        assert!(matches!(config.route, HttpTransportRoute::SystemProxy));
        assert_eq!(config.endpoint_policy, McpHttpEndpointPolicy::HttpsOnly);
        assert_eq!(
            config.session.tool_policy("lookup").approval(),
            ApprovalPolicy::Required
        );

        let route = HttpTransportRoute::trusted_connect(
            ProxyEndpoint::https("https://proxy-host-canary.example.test").unwrap(),
        )
        .with_basic_auth(
            ProxyBasicCredential::new("proxy-user-canary", "proxy-secret-canary").unwrap(),
        )
        .unwrap();
        let config = config
            .with_route(route)
            .with_bearer_token("bearer-canary")
            .unwrap()
            .with_header("x-custom-auth-canary", "header-value-canary")
            .unwrap();
        let diagnostics = format!("{config:?}");
        for secret in [
            "url-canary",
            "proxy-host-canary",
            "proxy-user-canary",
            "proxy-secret-canary",
            "bearer-canary",
            "x-custom-auth-canary",
            "header-value-canary",
        ] {
            assert!(!diagnostics.contains(secret));
        }
        assert!(config.route.proxy().is_some());
        assert!(config.origin_headers().unwrap()[AUTHORIZATION].is_sensitive());
    }

    #[test]
    fn unsafe_http_headers_and_ambiguous_authorization_fail_locally() {
        let config = McpHttpConfig::new("https://example.test");
        for (name, value) in [
            ("x-auth", "private-canary\r\nHost: other"),
            ("bad\r\nname", "private-canary"),
        ] {
            let error = config.clone().with_header(name, value).unwrap_err();
            assert!(matches!(error, McpError::InvalidHttpHeader));
            assert!(!format!("{error:?} {error}").contains("private-canary"));
        }
        assert!(matches!(
            config.clone().with_header("McP-Session-ID", "session"),
            Err(McpError::ProtectedHttpHeader)
        ));
        assert!(matches!(
            config
                .clone()
                .with_bearer_token("token")
                .unwrap()
                .with_header("authorization", "custom"),
            Err(McpError::ConflictingHttpAuthorization)
        ));
        assert!(matches!(
            config
                .with_header("Authorization", "custom")
                .unwrap()
                .with_bearer_token("token"),
            Err(McpError::ConflictingHttpAuthorization)
        ));
    }
}
