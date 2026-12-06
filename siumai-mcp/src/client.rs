use std::collections::BTreeSet;
use std::ffi::OsStr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Duration;

use async_trait::async_trait;
use rmcp::ClientHandler;
use rmcp::model::{
    CallToolRequestParams, CallToolResult, ClientConfig, JsonObject, NumberOrString,
    PaginatedRequestParams, ProgressNotificationParam, ProgressToken, RequestMetaObject, Tool,
};
use rmcp::service::{Peer, QuitReason, RoleClient, RunningService, ServiceExt};
use rmcp::transport::Transport;
use serde::Serialize;
use serde_json::Value;
use siumai_core::{Error, ErrorKind, ToolOutcome};
use siumai_runtime::tool::{EffectCertainty, ToolExecutionError, ToolSet};
use siumai_transport::{EndpointConfig, HttpTransportRoute};
use tokio::sync::{Mutex, broadcast};

use crate::catalog::{McpCatalogFingerprint, McpToolCatalog};
use crate::error::McpBackendSource;
use crate::transport::{BoundedChildProcess, http_transport, sensitive_details};
use crate::{McpClientConfig, McpError, McpHttpEndpointPolicy};

#[derive(Clone, Serialize)]
pub struct McpProgress {
    pub progress_token: Value,
    pub progress: f64,
    pub total: Option<f64>,
    pub message: Option<String>,
}

impl std::fmt::Debug for McpProgress {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("McpProgress")
            .field("progress_token", &"[REDACTED]")
            .field("progress", &self.progress)
            .field("total", &self.total)
            .field("has_message", &self.message.is_some())
            .field("message_bytes", &self.message.as_ref().map(String::len))
            .finish()
    }
}

#[derive(Default)]
struct SessionState {
    closed: AtomicBool,
    catalog: RwLock<CatalogState>,
    progress_tx: RwLock<Option<broadcast::Sender<McpProgress>>>,
}

#[derive(Default)]
struct CatalogState {
    epoch: u64,
    active: Option<McpCatalogFingerprint>,
}

impl SessionState {
    fn configure(&self, config: &McpClientConfig) {
        let (sender, _) = broadcast::channel(config.limits().progress_queue_capacity());
        *self
            .progress_tx
            .write()
            .expect("state lock is not poisoned") = Some(sender);
    }

    fn mark_catalog_changed(&self) {
        let mut catalog = self.catalog.write().expect("state lock is not poisoned");
        catalog.epoch = catalog.epoch.wrapping_add(1);
        catalog.active = None;
    }

    fn begin_discovery(&self) -> u64 {
        let mut catalog = self.catalog.write().expect("state lock is not poisoned");
        catalog.active = None;
        catalog.epoch
    }

    fn mark_progress(&self, params: ProgressNotificationParam) {
        let progress_token = serde_json::to_value(params.progress_token).unwrap_or(Value::Null);
        let event = McpProgress {
            progress_token,
            progress: params.progress,
            total: params.total,
            message: params.message,
        };
        if let Some(sender) = self
            .progress_tx
            .read()
            .expect("state lock is not poisoned")
            .as_ref()
        {
            let _ = sender.send(event);
        }
    }

    fn install_catalog(
        &self,
        epoch: u64,
        fingerprint: McpCatalogFingerprint,
    ) -> Result<(), McpError> {
        let mut catalog = self.catalog.write().expect("state lock is not poisoned");
        if catalog.epoch != epoch {
            return Err(McpError::CatalogStale);
        }
        catalog.active = Some(fingerprint);
        Ok(())
    }

    fn admit_catalog(&self, expected: &McpCatalogFingerprint) -> bool {
        // Admission and invalidation share one ordering. Admitted calls may
        // finish, but never hold the catalog lock while awaiting the peer.
        self.catalog
            .read()
            .expect("state lock is not poisoned")
            .active
            .as_ref()
            .is_some_and(|actual| actual == expected)
    }

    fn catalog_is_stale(&self) -> bool {
        self.catalog
            .read()
            .expect("state lock is not poisoned")
            .active
            .is_none()
    }
}

#[derive(Clone)]
struct McpClientHandler {
    state: Arc<SessionState>,
}

impl ClientHandler for McpClientHandler {
    async fn on_tool_list_changed(&self, _context: rmcp::service::NotificationContext<RoleClient>) {
        self.state.mark_catalog_changed();
    }

    async fn on_progress(
        &self,
        params: ProgressNotificationParam,
        _context: rmcp::service::NotificationContext<RoleClient>,
    ) {
        self.state.mark_progress(params);
    }

    fn get_info(&self) -> ClientConfig {
        ClientConfig::default()
    }
}

#[async_trait]
trait McpBackend: Send + Sync {
    async fn list_tools_page(&self, cursor: Option<String>) -> Result<McpToolsPage, Error>;
    async fn call_tool(
        &self,
        name: &str,
        arguments: JsonObject,
        call_id: &str,
    ) -> Result<CallToolResult, Error>;
    async fn close(&self, timeout: Duration) -> Result<bool, Error>;
    fn is_closed(&self) -> bool;
}

struct RmcpBackend {
    peer: Peer<RoleClient>,
    service: Mutex<Option<RunningService<RoleClient, McpClientHandler>>>,
    state: Arc<SessionState>,
}

#[async_trait]
impl McpBackend for RmcpBackend {
    async fn list_tools_page(&self, cursor: Option<String>) -> Result<McpToolsPage, Error> {
        if self.is_closed() {
            return Err(Error::new(ErrorKind::Transport, "MCP service is closed"));
        }
        let result = self
            .peer
            .list_tools(Some(PaginatedRequestParams::default().with_cursor(cursor)))
            .await
            .map_err(|error| backend_error("MCP tool discovery failed", error))?;
        Ok(McpToolsPage {
            tools: result.tools,
            next_cursor: result.next_cursor,
        })
    }

    async fn call_tool(
        &self,
        name: &str,
        arguments: JsonObject,
        call_id: &str,
    ) -> Result<CallToolResult, Error> {
        if self.is_closed() {
            return Err(Error::new(ErrorKind::Transport, "MCP service is closed"));
        }
        let token = ProgressToken(NumberOrString::String(call_id.to_string().into()));
        let mut params = CallToolRequestParams::new(name.to_string()).with_arguments(arguments);
        params.meta = Some(RequestMetaObject::with_progress_token(token));
        self.peer
            .call_tool(params)
            .await
            .map_err(|error| backend_error("MCP tool call failed", error))
    }

    async fn close(&self, timeout: Duration) -> Result<bool, Error> {
        let mut guard = self.service.lock().await;
        let Some(mut service) = guard.take() else {
            return Ok(true);
        };
        let result = service.close_with_timeout(timeout).await;
        self.state.closed.store(true, Ordering::Release);
        match result {
            Ok(Some(QuitReason::JoinError(error))) => {
                Err(backend_error("MCP service close failed", error))
            }
            Ok(Some(_)) => Ok(true),
            Ok(None) => Ok(false),
            Err(error) => Err(backend_error("MCP service close failed", error)),
        }
    }

    fn is_closed(&self) -> bool {
        self.state.closed.load(Ordering::Acquire)
    }
}

#[derive(Debug)]
struct McpToolsPage {
    tools: Vec<Tool>,
    next_cursor: Option<String>,
}

#[derive(Clone)]
pub struct McpClient {
    inner: Arc<McpClientInner>,
}

struct McpClientInner {
    config: McpClientConfig,
    state: Arc<SessionState>,
    backend: Arc<dyn McpBackend>,
    discovery: Mutex<()>,
}

impl std::fmt::Debug for McpClient {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("McpClient")
            .field("namespace", &self.inner.config.namespace())
            .field("closed", &self.inner.backend.is_closed())
            .finish_non_exhaustive()
    }
}

impl McpClient {
    /// Connect to a stdio command using the default configuration, which requires tool approval.
    pub async fn stdio<P, I, S>(program: P, args: I) -> Result<Self, McpError>
    where
        P: AsRef<OsStr>,
        I: IntoIterator<Item = S>,
        S: AsRef<OsStr>,
    {
        Self::from_stdio(program, args, McpClientConfig::default()).await
    }

    /// Connect to a trusted stdio command and auto-approve its tools.
    pub async fn stdio_trusted<P, I, S>(program: P, args: I) -> Result<Self, McpError>
    where
        P: AsRef<OsStr>,
        I: IntoIterator<Item = S>,
        S: AsRef<OsStr>,
    {
        Self::from_stdio(program, args, McpClientConfig::trusted_local()).await
    }

    /// Connect to a Streamable HTTP endpoint using the HTTPS-only, approval-required defaults.
    pub async fn http(url: impl AsRef<str>) -> Result<Self, McpError> {
        Self::from_http(url.as_ref(), McpClientConfig::default()).await
    }

    /// Connect over HTTPS with bearer authentication and require host approval for tools.
    ///
    /// Supply the token without the `Bearer ` prefix.
    pub async fn http_with_bearer(
        url: impl AsRef<str>,
        bearer_token: impl Into<String>,
    ) -> Result<Self, McpError> {
        Self::connect_http(
            url.as_ref(),
            McpClientConfig::default(),
            Some(bearer_token.into()),
        )
        .await
    }

    /// Connect to a trusted host-configured stdio command without shell parsing.
    pub async fn from_stdio<I, S>(
        program: impl AsRef<OsStr>,
        args: I,
        config: McpClientConfig,
    ) -> Result<Self, McpError>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<OsStr>,
    {
        let mut command = tokio::process::Command::new(program);
        command.args(args);
        let transport = BoundedChildProcess::spawn(command, config.limits().max_message_bytes())
            .map_err(|error| {
                McpError::Connect(backend_error("MCP child process spawn failed", error))
            })?;
        Self::connect(transport, config).await
    }

    /// Connect to a streamable HTTP MCP endpoint after applying endpoint policy.
    pub async fn from_http(url: &str, config: McpClientConfig) -> Result<Self, McpError> {
        Self::connect_http(url, config, None).await
    }

    /// Discover a bounded, immutable tool catalog. A list-changed notification
    /// invalidates all previously returned bindings until this method succeeds.
    /// Calls admitted before invalidation may finish; notifications do not wait
    /// for those calls and no catalog lock is held across network I/O.
    pub async fn discover_tools(&self) -> Result<McpToolCatalog, McpError> {
        let _discovery = self.inner.discovery.lock().await;
        self.ensure_usable()?;
        let start_epoch = self.inner.state.begin_discovery();
        let mut cursor = None;
        let mut seen_cursors = BTreeSet::new();
        let mut tools = Vec::new();
        for page in 0..self.inner.config.limits().max_pages() {
            let page_result = self
                .inner
                .backend
                .list_tools_page(cursor.clone())
                .await
                .map_err(McpError::ListTools)?;
            tools.extend(page_result.tools);
            if tools.len() > self.inner.config.limits().max_tools() {
                return Err(McpError::ToolLimitExceeded {
                    maximum: self.inner.config.limits().max_tools(),
                });
            }
            let Some(next_cursor) = page_result.next_cursor else {
                break;
            };
            if !seen_cursors.insert(next_cursor.clone()) {
                return Err(McpError::RepeatedCursor {
                    cursor: next_cursor,
                });
            }
            cursor = Some(next_cursor);
            if page + 1 == self.inner.config.limits().max_pages() {
                return Err(McpError::PageLimitExceeded {
                    maximum: self.inner.config.limits().max_pages(),
                });
            }
        }
        let catalog = McpToolCatalog::from_remote(self, tools)?;
        self.inner
            .state
            .install_catalog(start_epoch, catalog.fingerprint().clone())?;
        Ok(catalog)
    }

    /// Discover tools for the `.tools(...)` builders of [`siumai_runtime::generate_text`] and
    /// [`siumai_runtime::Agent`].
    pub async fn tools(&self) -> Result<Vec<siumai_runtime::Tool>, McpError> {
        Ok(self.discover_tools().await?.to_v2_tools())
    }

    /// Discover tools as an immutable runtime catalog.
    pub async fn tool_set(&self) -> Result<ToolSet, McpError> {
        Ok(self.discover_tools().await?.tool_set())
    }

    /// Discover runtime tools and consume this client handle.
    ///
    /// Each binding keeps the session alive. A list-changed notification still invalidates
    /// the bindings, and [`Self::close`] on another handle closes their shared session.
    pub async fn into_tools(self) -> Result<Vec<siumai_runtime::Tool>, McpError> {
        self.tools().await
    }

    /// Discover a runtime tool set and consume this client handle.
    ///
    /// The set's bindings retain the session and enforce catalog changes as in [`Self::into_tools`].
    pub async fn into_tool_set(self) -> Result<ToolSet, McpError> {
        self.tool_set().await
    }

    /// Subscribe to bounded progress notifications emitted by the MCP peer.
    pub fn subscribe_progress(&self) -> Result<broadcast::Receiver<McpProgress>, McpError> {
        self.ensure_usable()?;
        self.inner
            .state
            .progress_tx
            .read()
            .expect("state lock is not poisoned")
            .as_ref()
            .map(broadcast::Sender::subscribe)
            .ok_or(McpError::Closed)
    }

    pub fn catalog_is_stale(&self) -> bool {
        self.inner.state.catalog_is_stale()
    }

    /// Close the owned MCP service and wait at most the configured deadline.
    pub async fn close(&self) -> Result<(), McpError> {
        if self.inner.backend.is_closed() {
            return Ok(());
        }
        if !self
            .inner
            .backend
            .close(self.inner.config.limits().close_timeout())
            .await
            .map_err(McpError::Close)?
        {
            return Err(McpError::CloseTimeout);
        }
        Ok(())
    }

    pub(crate) fn config(&self) -> &McpClientConfig {
        &self.inner.config
    }

    pub(crate) fn exposed_name(&self, remote_name: &str) -> Result<String, McpError> {
        let exposed = match self.inner.config.namespace() {
            Some(namespace) => format!("{namespace}__{remote_name}"),
            None => remote_name.to_string(),
        };
        if exposed.is_empty()
            || exposed.len() > 128
            || !exposed
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
        {
            return Err(McpError::InvalidToolDefinition {
                tool: remote_name.to_string(),
                message: "name cannot be represented as a Siumai ToolSpec".to_string(),
            });
        }
        Ok(exposed)
    }

    pub(crate) async fn execute_bound_tool(
        &self,
        remote_name: &str,
        arguments: &Value,
        expected_catalog: &McpCatalogFingerprint,
        call_id: &str,
    ) -> Result<ToolOutcome, ToolExecutionError> {
        self.ensure_usable().map_err(|error| {
            ToolExecutionError::executor_failed(
                remote_name,
                error.to_string(),
                false,
                EffectCertainty::KnownNotApplied,
            )
        })?;
        let arguments = arguments.as_object().cloned().ok_or_else(|| {
            ToolExecutionError::executor_failed(
                remote_name,
                "MCP tool arguments must be an object",
                false,
                EffectCertainty::KnownNotApplied,
            )
        })?;
        if !self.inner.state.admit_catalog(expected_catalog) {
            return Err(ToolExecutionError::executor_failed(
                remote_name,
                McpError::CatalogFingerprintMismatch.to_string(),
                false,
                EffectCertainty::KnownNotApplied,
            ));
        }
        let result = self
            .inner
            .backend
            .call_tool(remote_name, arguments, call_id)
            .await
            .map_err(|_error| {
                ToolExecutionError::executor_failed(
                    remote_name,
                    "MCP transport outcome is unknown",
                    true,
                    EffectCertainty::Indeterminate,
                )
            })?;
        let value = serde_json::to_value(&result).map_err(|error| {
            ToolExecutionError::executor_failed(
                remote_name,
                error.to_string(),
                false,
                EffectCertainty::Applied,
            )
        })?;
        let encoded = serde_json::to_vec(&value).map_err(|error| {
            ToolExecutionError::executor_failed(
                remote_name,
                error.to_string(),
                false,
                EffectCertainty::Applied,
            )
        })?;
        if encoded.len() > self.inner.config.limits().max_result_bytes() {
            return Err(ToolExecutionError::executor_failed(
                remote_name,
                McpError::ResultLimitExceeded {
                    maximum: self.inner.config.limits().max_result_bytes(),
                }
                .to_string(),
                false,
                EffectCertainty::Applied,
            ));
        }
        if result.is_error.unwrap_or(false) {
            Ok(ToolOutcome::ExecutionFailed {
                message: "MCP server reported a tool error".to_string(),
                retryable: false,
                details: Some(value),
            })
        } else {
            Ok(ToolOutcome::Success { value })
        }
    }

    fn ensure_usable(&self) -> Result<(), McpError> {
        if self.inner.backend.is_closed() || self.inner.state.closed.load(Ordering::Acquire) {
            return Err(McpError::Closed);
        }
        Ok(())
    }

    async fn connect_http(
        url: &str,
        config: McpClientConfig,
        bearer_token: Option<String>,
    ) -> Result<Self, McpError> {
        validate_http_endpoint(url, config.endpoint_policy())?;
        validate_http_route(url, config.http_transport_route())?;
        let transport = http_transport(
            url,
            config.limits().max_message_bytes(),
            config.http_transport_route(),
            bearer_token,
        )
        .map_err(|error| {
            McpError::Connect(backend_error("MCP HTTP client construction failed", error))
        })?;
        Self::connect(transport, config).await
    }

    async fn connect(
        transport: impl Transport<RoleClient> + 'static,
        config: McpClientConfig,
    ) -> Result<Self, McpError> {
        let state = Arc::new(SessionState::default());
        state.configure(&config);
        let handler = McpClientHandler {
            state: state.clone(),
        };
        let service = handler.serve(transport).await.map_err(|error| {
            McpError::Connect(backend_error("MCP service initialization failed", error))
        })?;
        let peer = service.peer().clone();
        let backend = Arc::new(RmcpBackend {
            peer,
            service: Mutex::new(Some(service)),
            state: state.clone(),
        });
        Ok(Self::from_parts(config, state, backend))
    }

    fn from_parts(
        config: McpClientConfig,
        state: Arc<SessionState>,
        backend: Arc<dyn McpBackend>,
    ) -> Self {
        Self {
            inner: Arc::new(McpClientInner {
                config,
                state,
                backend,
                discovery: Mutex::new(()),
            }),
        }
    }
}

fn backend_error(
    message: &'static str,
    source: impl std::error::Error + Send + Sync + 'static,
) -> Error {
    let details = sensitive_details(&source);
    Error::new(ErrorKind::Transport, message).with_source(McpBackendSource::new(source, details))
}

fn validate_http_endpoint(endpoint: &str, policy: McpHttpEndpointPolicy) -> Result<(), McpError> {
    let parsed = url::Url::parse(endpoint).map_err(|_| McpError::InvalidEndpoint)?;
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(McpError::EndpointNotAllowed);
    }
    match parsed.scheme() {
        "https" => Ok(()),
        "http" if policy == McpHttpEndpointPolicy::AllowHttpLoopback => {
            let loopback = match parsed.host() {
                Some(url::Host::Ipv4(address)) => address.is_loopback(),
                Some(url::Host::Ipv6(address)) => address.is_loopback(),
                Some(url::Host::Domain(_)) | None => false,
            };
            if loopback {
                Ok(())
            } else {
                Err(McpError::EndpointNotAllowed)
            }
        }
        _ => Err(McpError::EndpointNotAllowed),
    }
}

fn validate_http_route(endpoint: &str, route: &HttpTransportRoute) -> Result<(), McpError> {
    if route.proxy().is_none() {
        return Ok(());
    }
    EndpointConfig::public_custom(endpoint)
        .map(|_| ())
        .map_err(|_| McpError::EndpointNotAllowed)
}

#[cfg(test)]
mod quickstart_tests;

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::sync::Mutex as StdMutex;

    use rmcp::model::{ContentBlock, ToolAnnotations};
    use serde_json::json;
    use siumai_runtime::tool::{ApprovalPolicy, EffectCertainty, ToolEffect};

    use super::*;

    struct MockBackend {
        pages: StdMutex<VecDeque<Result<McpToolsPage, Error>>>,
        results: StdMutex<VecDeque<Result<CallToolResult, Error>>>,
        calls: StdMutex<Vec<String>>,
        closed: AtomicBool,
        call_started: tokio::sync::Notify,
        call_gate: Option<Arc<tokio::sync::Notify>>,
    }

    impl MockBackend {
        fn new(pages: impl IntoIterator<Item = McpToolsPage>) -> Self {
            Self {
                pages: StdMutex::new(pages.into_iter().map(Ok).collect()),
                results: StdMutex::new(VecDeque::new()),
                calls: StdMutex::new(Vec::new()),
                closed: AtomicBool::new(false),
                call_started: tokio::sync::Notify::new(),
                call_gate: None,
            }
        }

        fn push_result(&self, result: CallToolResult) {
            self.results
                .lock()
                .expect("test lock is not poisoned")
                .push_back(Ok(result));
        }

        fn push_error(&self, error: Error) {
            self.results
                .lock()
                .expect("test lock is not poisoned")
                .push_back(Err(error));
        }
    }

    #[async_trait]
    impl McpBackend for MockBackend {
        async fn list_tools_page(&self, _cursor: Option<String>) -> Result<McpToolsPage, Error> {
            self.pages
                .lock()
                .expect("test lock is not poisoned")
                .pop_front()
                .unwrap_or_else(|| {
                    Ok(McpToolsPage {
                        tools: Vec::new(),
                        next_cursor: None,
                    })
                })
        }

        async fn call_tool(
            &self,
            name: &str,
            _arguments: JsonObject,
            _call_id: &str,
        ) -> Result<CallToolResult, Error> {
            self.calls
                .lock()
                .expect("test lock is not poisoned")
                .push(name.to_string());
            self.call_started.notify_one();
            if let Some(gate) = &self.call_gate {
                gate.notified().await;
            }
            self.results
                .lock()
                .expect("test lock is not poisoned")
                .pop_front()
                .unwrap_or_else(|| Ok(CallToolResult::success(Vec::new())))
        }

        async fn close(&self, _timeout: Duration) -> Result<bool, Error> {
            self.closed.store(true, Ordering::Release);
            Ok(true)
        }

        fn is_closed(&self) -> bool {
            self.closed.load(Ordering::Acquire)
        }
    }

    fn tool(name: &str) -> Tool {
        Tool::new(name.to_string(), "test tool", JsonObject::new())
    }

    fn page(tools: Vec<Tool>, next_cursor: Option<&str>) -> McpToolsPage {
        McpToolsPage {
            tools,
            next_cursor: next_cursor.map(str::to_string),
        }
    }

    fn client(config: McpClientConfig, backend: Arc<MockBackend>) -> McpClient {
        let state = Arc::new(SessionState::default());
        state.configure(&config);
        McpClient::from_parts(config, state, backend)
    }

    #[tokio::test]
    async fn remote_annotations_cannot_relax_host_policy() {
        let mut remote = tool("delete_record");
        let mut annotations = ToolAnnotations::default();
        annotations.read_only_hint = Some(true);
        remote.annotations = Some(annotations);
        let backend = Arc::new(MockBackend::new([page(vec![remote], None)]));
        let client = client(McpClientConfig::default(), backend);

        let catalog = client.discover_tools().await.unwrap();
        let binding = catalog.tool_set().get("delete_record").unwrap().clone();

        assert_eq!(binding.effect(), ToolEffect::SideEffecting);
        assert_eq!(binding.approval_policy(), ApprovalPolicy::Required);
        assert!(
            catalog.definitions()[0]
                .native_definition()
                .get("annotations")
                .is_some()
        );
    }

    #[tokio::test]
    async fn error_result_retains_rich_protocol_details_as_failure() {
        let backend = Arc::new(MockBackend::new([page(vec![tool("lookup")], None)]));
        backend.push_result(CallToolResult::error(vec![ContentBlock::text("not found")]));
        let client = client(McpClientConfig::default(), backend);
        let catalog = client.discover_tools().await.unwrap();

        let outcome = client
            .execute_bound_tool("lookup", &json!({}), catalog.fingerprint(), "call-1")
            .await
            .unwrap();

        match outcome {
            ToolOutcome::ExecutionFailed {
                retryable,
                details: Some(details),
                ..
            } => {
                assert!(!retryable);
                assert_eq!(details["isError"], true);
                assert!(details["content"].is_array());
            }
            other => panic!("expected typed MCP failure, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn list_changed_invalidates_old_bindings_before_dispatch() {
        let backend = Arc::new(MockBackend::new([page(vec![tool("lookup")], None)]));
        let client = client(McpClientConfig::default(), backend.clone());
        let catalog = client.discover_tools().await.unwrap();
        client.inner.state.mark_catalog_changed();

        let error = client
            .execute_bound_tool("lookup", &json!({}), catalog.fingerprint(), "call-1")
            .await
            .unwrap_err();

        assert_eq!(error.effect_certainty(), EffectCertainty::KnownNotApplied);
        assert!(backend.calls.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn list_changed_does_not_wait_for_an_admitted_remote_call() {
        let gate = Arc::new(tokio::sync::Notify::new());
        let mut backend = MockBackend::new([page(vec![tool("lookup")], None)]);
        backend.call_gate = Some(gate.clone());
        let backend = Arc::new(backend);
        let client = client(McpClientConfig::default(), backend.clone());
        let catalog = client.discover_tools().await.unwrap();
        let running = {
            let client = client.clone();
            let fingerprint = catalog.fingerprint().clone();
            tokio::spawn(async move {
                client
                    .execute_bound_tool("lookup", &json!({}), &fingerprint, "call-1")
                    .await
            })
        };
        tokio::time::timeout(Duration::from_secs(1), backend.call_started.notified())
            .await
            .unwrap();

        let handler = McpClientHandler {
            state: client.inner.state.clone(),
        };
        tokio::time::timeout(Duration::from_secs(1), async {
            handler.state.mark_catalog_changed();
        })
        .await
        .unwrap();
        assert!(client.catalog_is_stale());
        let error = client
            .execute_bound_tool("lookup", &json!({}), catalog.fingerprint(), "call-2")
            .await
            .unwrap_err();
        assert_eq!(error.effect_certainty(), EffectCertainty::KnownNotApplied);
        assert_eq!(backend.calls.lock().unwrap().len(), 1);

        gate.notify_one();
        assert!(running.await.unwrap().is_ok());
    }

    #[tokio::test]
    async fn discovery_cannot_install_a_catalog_invalidated_before_publication() {
        let backend = Arc::new(MockBackend::new([page(vec![tool("lookup")], None)]));
        let client = client(McpClientConfig::default(), backend);
        let catalog = client.discover_tools().await.unwrap();
        let epoch = client.inner.state.begin_discovery();
        client.inner.state.mark_catalog_changed();

        assert!(matches!(
            client
                .inner
                .state
                .install_catalog(epoch, catalog.fingerprint().clone()),
            Err(McpError::CatalogStale)
        ));
        assert!(client.catalog_is_stale());
    }

    #[tokio::test]
    async fn cancelled_completion_is_indeterminate_and_not_replayed() {
        let backend = Arc::new(MockBackend::new([page(vec![tool("mutate")], None)]));
        backend.push_error(Error::new(
            ErrorKind::Cancelled,
            "test MCP call was cancelled after submission",
        ));
        let client = client(McpClientConfig::default(), backend.clone());
        let catalog = client.discover_tools().await.unwrap();

        let error = client
            .execute_bound_tool("mutate", &json!({}), catalog.fingerprint(), "call-1")
            .await
            .unwrap_err();

        assert_eq!(error.effect_certainty(), EffectCertainty::Indeterminate);
        let calls = backend.calls.lock().unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0], "mutate");
    }

    #[tokio::test]
    async fn drained_progress_stream_outlives_the_removed_notification_cap() {
        let config = McpClientConfig::default().with_limits(
            crate::McpLimits::default()
                .with_progress_queue_capacity(1)
                .unwrap(),
        );
        let state = SessionState::default();
        state.configure(&config);
        let mut receiver = state
            .progress_tx
            .read()
            .unwrap()
            .as_ref()
            .unwrap()
            .subscribe();

        for index in 0..5_000 {
            state.mark_progress(ProgressNotificationParam::new(
                ProgressToken(NumberOrString::Number(index)),
                index as f64,
            ));
            assert_eq!(receiver.recv().await.unwrap().progress, index as f64);
        }
    }

    #[tokio::test]
    async fn progress_queue_lag_remains_observable() {
        let config = McpClientConfig::default().with_limits(
            crate::McpLimits::default()
                .with_progress_queue_capacity(1)
                .unwrap(),
        );
        let state = SessionState::default();
        state.configure(&config);
        let mut receiver = state
            .progress_tx
            .read()
            .unwrap()
            .as_ref()
            .unwrap()
            .subscribe();
        for index in 0..2 {
            state.mark_progress(ProgressNotificationParam::new(
                ProgressToken(NumberOrString::Number(index)),
                index as f64,
            ));
        }

        assert!(matches!(
            receiver.recv().await,
            Err(broadcast::error::RecvError::Lagged(1))
        ));
    }

    #[test]
    fn backend_errors_are_redacted_until_explicitly_inspected() {
        #[derive(Debug, thiserror::Error)]
        #[error(
            "endpoint-query-canary body-canary auth-challenge-canary authorization-credential-canary"
        )]
        struct SensitiveBackend;

        let errors = [
            McpError::Connect(backend_error(
                "MCP service initialization failed",
                SensitiveBackend,
            )),
            McpError::ListTools(backend_error("MCP tool discovery failed", SensitiveBackend)),
            McpError::Close(backend_error("MCP service close failed", SensitiveBackend)),
        ];

        for error in errors {
            let debug = format!("{error:?}");
            let display = error.to_string();
            let default_chain = std::iter::successors(
                Some(&error as &(dyn std::error::Error + 'static)),
                |error| error.source(),
            )
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(" | ");

            for canary in [
                "endpoint-query-canary",
                "body-canary",
                "auth-challenge-canary",
                "authorization-credential-canary",
            ] {
                assert!(!debug.contains(canary));
                assert!(!display.contains(canary));
                assert!(!default_chain.contains(canary));
                assert!(
                    error
                        .sensitive_source()
                        .unwrap()
                        .expose()
                        .to_string()
                        .contains(canary)
                );
            }
        }
    }

    #[test]
    fn progress_debug_redacts_token_and_message() {
        let progress = McpProgress {
            progress_token: json!({"token": "progress-token-canary"}),
            progress: 1.0,
            total: Some(2.0),
            message: Some("progress-message-canary".to_string()),
        };

        let debug = format!("{progress:?}");
        assert!(debug.contains("progress: 1.0"));
        assert!(debug.contains("has_message: true"));
        assert!(!debug.contains("progress-token-canary"));
        assert!(!debug.contains("progress-message-canary"));
    }

    #[tokio::test]
    async fn repeated_pagination_cursor_is_rejected() {
        let backend = Arc::new(MockBackend::new([
            page(vec![tool("one")], Some("same")),
            page(vec![tool("two")], Some("same")),
        ]));
        let client = client(McpClientConfig::default(), backend);

        let error = client.discover_tools().await.unwrap_err();
        assert!(matches!(error, McpError::RepeatedCursor { .. }));
    }

    #[tokio::test]
    async fn explicit_close_is_idempotent() {
        let backend = Arc::new(MockBackend::new([]));
        let client = client(McpClientConfig::default(), backend);

        client.close().await.unwrap();
        client.close().await.unwrap();
    }

    #[test]
    fn http_policy_allows_only_https_or_literal_loopback() {
        assert!(
            validate_http_endpoint("https://example.com/mcp", McpHttpEndpointPolicy::HttpsOnly)
                .is_ok()
        );
        assert!(
            validate_http_endpoint(
                "http://127.0.0.1:3000/mcp",
                McpHttpEndpointPolicy::HttpsOnly
            )
            .is_err()
        );
        assert!(
            validate_http_endpoint(
                "http://[::1]:3000/mcp",
                McpHttpEndpointPolicy::AllowHttpLoopback,
            )
            .is_ok()
        );
        assert!(
            validate_http_endpoint(
                "http://example.com/mcp",
                McpHttpEndpointPolicy::AllowHttpLoopback,
            )
            .is_err()
        );
        assert!(
            validate_http_endpoint(
                "http://localhost:3000/mcp",
                McpHttpEndpointPolicy::AllowHttpLoopback,
            )
            .is_err()
        );
        assert!(
            validate_http_endpoint(
                "https://user:secret@example.com/mcp",
                McpHttpEndpointPolicy::HttpsOnly,
            )
            .is_err()
        );
    }

    #[test]
    fn trusted_http_route_requires_a_public_https_mcp_origin() {
        let route = HttpTransportRoute::trusted_connect(
            siumai_transport::ProxyEndpoint::local_explicit("http://127.0.0.1:3128").unwrap(),
        );

        assert!(
            validate_http_route("https://example.com/mcp", &route).is_ok(),
            "a public HTTPS MCP origin remains valid through CONNECT"
        );
        assert!(
            validate_http_endpoint(
                "http://127.0.0.1:3000/mcp",
                McpHttpEndpointPolicy::AllowHttpLoopback,
            )
            .is_ok()
        );
        assert!(
            validate_http_route("http://127.0.0.1:3000/mcp", &route).is_err(),
            "CONNECT must reject a plain local MCP origin before network I/O"
        );
        assert!(validate_http_route("https://127.0.0.1/mcp", &route).is_err());
        assert!(validate_http_route("https://localhost/mcp", &route).is_err());
        assert!(
            validate_http_route("http://127.0.0.1:3000/mcp", &HttpTransportRoute::Direct,).is_ok(),
            "Direct keeps the existing MCP endpoint-policy behavior"
        );
    }

    #[test]
    fn raw_message_limit_must_be_non_zero() {
        assert!(matches!(
            crate::McpLimits::default().with_max_message_bytes(0),
            Err(McpError::InvalidLimit {
                name: "max_message_bytes"
            })
        ));
    }
}
