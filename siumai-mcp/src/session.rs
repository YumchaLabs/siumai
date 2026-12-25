use std::collections::BTreeSet;
use std::ffi::OsStr;
use std::fmt;
use std::sync::{Arc, PoisonError, RwLock};
use std::time::Duration;

use futures_util::FutureExt;
use futures_util::future::{BoxFuture, Shared};
use rmcp::model::{
    ClientRequest, GetPromptRequest, GetPromptRequestParams, GetPromptResult, JsonObject,
    ListPromptsRequest, ListResourceTemplatesRequest, ListResourcesRequest, ListToolsRequest,
    PaginatedRequestParams, Prompt, ReadResourceRequest, ReadResourceRequestParams,
    ReadResourceResult, Resource, ResourceTemplate, ServerCapabilities, ServerPeerInfo,
    ServerResult,
};
use rmcp::service::{
    Peer, PeerRequestOptions, QuitReason, RoleClient, RunningService, ServiceError, ServiceExt,
};
use rmcp::transport::Transport;
use secrecy::ExposeSecret;
use siumai_core::{CallOptions, Cancellation, Error, ErrorKind};
use tokio::sync::{Mutex, broadcast};
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;

use crate::catalog::McpCatalogFingerprint;
use crate::error::{backend_error, operation_error};
use crate::limits::{JsonBudget, fits_json};
use crate::transport::{
    BoundedChildProcess, StderrBuffer, http_transport, validate_http_endpoint, validate_http_route,
};
use crate::{McpError, McpHttpConfig, McpSessionConfig, McpStdioConfig, McpToolCatalog};

mod handler;
mod tool;

pub use handler::McpProgress;
use handler::{SessionHandler, SessionTransport};
pub(crate) use tool::DispatchState;
use tool::{PendingRequest, RequestFailure, RequestLifetime};

/// A cloneable handle to one live Model Context Protocol connection.
///
/// Runtime bindings projected from a discovered catalog keep the session alive. Closing any
/// handle closes the shared connection. Dropping the last handle shuts it down asynchronously.
#[derive(Clone)]
pub struct McpSession(Arc<SessionInner>);

type ServiceExit = Result<(), Arc<tokio::task::JoinError>>;

struct SessionInner {
    config: McpSessionConfig,
    server: Arc<ServerPeerInfo>,
    peer: Peer<RoleClient>,
    shutdown: Shared<BoxFuture<'static, ServiceExit>>,
    lifetime: CancellationToken,
    discovery: Arc<Mutex<()>>,
    catalog: Arc<RwLock<CatalogState>>,
    progress: broadcast::Sender<McpProgress>,
    stderr: Option<StderrBuffer>,
}

#[derive(Default)]
pub(super) struct CatalogState {
    pub(super) epoch: u64,
    pub(super) fingerprint: Option<McpCatalogFingerprint>,
}

impl fmt::Debug for McpSession {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("McpSession")
            .field("namespace", &self.0.config.namespace)
            .field("closed", &self.is_closed())
            .finish_non_exhaustive()
    }
}

impl McpSession {
    /// Start a host-selected stdio command with approval required for its tools.
    pub async fn connect_stdio<I, S>(program: impl AsRef<OsStr>, args: I) -> Result<Self, McpError>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<OsStr>,
    {
        Self::connect_stdio_with_config(program, args, McpSessionConfig::default()).await
    }

    /// Start a host-selected stdio command with explicit session configuration.
    pub async fn connect_stdio_with_config<I, S>(
        program: impl AsRef<OsStr>,
        args: I,
        config: McpSessionConfig,
    ) -> Result<Self, McpError>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<OsStr>,
    {
        Self::connect_stdio_config(McpStdioConfig::new(program, args).with_session_config(config))
            .await
    }

    /// Start a stdio MCP server process with explicit environment, working directory,
    /// stderr handling, and session configuration.
    pub async fn connect_stdio_config(config: McpStdioConfig) -> Result<Self, McpError> {
        let McpStdioConfig {
            program,
            args,
            env,
            clear_env,
            cwd,
            stderr,
            session,
        } = config;
        let maximum = session.limits.max_message_bytes();
        let captured_stderr = Arc::new(std::sync::Mutex::new(None::<StderrBuffer>));
        let slot = Arc::clone(&captured_stderr);
        let session = Self::connect_with_stderr(
            session,
            move |lifetime| {
                let mut command = tokio::process::Command::new(&program);
                command.args(&args);
                if clear_env {
                    command.env_clear();
                }
                for (key, value) in &env {
                    command.env(key, value.expose_secret());
                }
                if let Some(dir) = &cwd {
                    command.current_dir(dir);
                }
                let (process, buffer) = BoundedChildProcess::spawn(
                    command, maximum, stderr, lifetime,
                )
                .map_err(|error| {
                    McpError::Connect(backend_error(
                        ErrorKind::Transport,
                        "MCP child process spawn failed",
                        error,
                    ))
                })?;
                *slot.lock().unwrap_or_else(PoisonError::into_inner) = buffer;
                Ok(process)
            },
            captured_stderr,
        )
        .await?;
        Ok(session)
    }

    /// Connect to a Streamable HTTP endpoint using the configured origin, credentials, and route.
    pub async fn connect_http(config: McpHttpConfig) -> Result<Self, McpError> {
        validate_http_endpoint(&config.url, config.endpoint_policy)?;
        validate_http_route(&config.url, &config.route)?;
        let headers = config.origin_headers()?;
        let (url, route, session, auth_provider) = config.into_parts();
        let maximum = session.limits.max_message_bytes();
        let close_timeout = session.limits.close_timeout();
        Self::connect(session, move |lifetime| {
            http_transport(
                &url,
                maximum,
                close_timeout,
                &route,
                headers,
                auth_provider,
                lifetime,
            )
            .map_err(|error| {
                McpError::Connect(backend_error(
                    ErrorKind::Transport,
                    "MCP HTTP client construction failed",
                    error,
                ))
            })
        })
        .await
    }

    async fn connect<T>(
        config: McpSessionConfig,
        make_transport: impl FnOnce(CancellationToken) -> Result<T, McpError>,
    ) -> Result<Self, McpError>
    where
        T: Transport<RoleClient> + 'static,
    {
        Self::connect_with_stderr(
            config,
            make_transport,
            Arc::new(std::sync::Mutex::new(None)),
        )
        .await
    }

    async fn connect_with_stderr<T>(
        mut config: McpSessionConfig,
        make_transport: impl FnOnce(CancellationToken) -> Result<T, McpError>,
        captured_stderr: Arc<std::sync::Mutex<Option<StderrBuffer>>>,
    ) -> Result<Self, McpError>
    where
        T: Transport<RoleClient> + 'static,
    {
        let options = std::mem::take(&mut config.connect_options);
        let control =
            OperationControl::new(config.connect_timeout, options).map_err(McpError::Connect)?;
        control.check().map_err(McpError::Connect)?;
        let lifetime = CancellationToken::new();
        let guard = lifetime.clone().drop_guard();
        let transport = make_transport(lifetime.clone())?;
        let stderr = captured_stderr
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        let catalog = Arc::new(RwLock::new(CatalogState::default()));
        let (progress, _) = broadcast::channel(config.limits.progress_queue_capacity());
        let transport = SessionTransport {
            transport,
            catalog: catalog.clone(),
            progress: progress.clone(),
        };
        let handler = SessionHandler::new(&config, lifetime.clone());
        let service = control
            .run(async {
                handler
                    .serve_with_ct(transport, lifetime.clone())
                    .await
                    .map_err(|error| {
                        backend_error(ErrorKind::Transport, "MCP initialization failed", error)
                    })
            })
            .await
            .map_err(McpError::Connect)?;
        let peer = service.peer().clone();
        let server = peer.peer_info().ok_or_else(|| {
            McpError::Connect(Error::new(
                ErrorKind::Protocol,
                "MCP peer did not send initialization information",
            ))
        })?;
        control.check().map_err(McpError::Connect)?;
        guard.disarm();
        Ok(Self(Arc::new(SessionInner {
            config,
            server,
            peer,
            shutdown: wait_for_shutdown(service).boxed().shared(),
            lifetime,
            discovery: Arc::new(Mutex::new(())),
            catalog,
            progress,
            stderr,
        })))
    }

    /// Explicitly inspect the bounded stderr tail captured when using
    /// [`crate::McpStdioStderr::PipedBounded`].
    pub fn sensitive_stderr_excerpt(&self) -> Option<String> {
        let buffer = self.0.stderr.as_ref()?;
        let guard = buffer.lock().unwrap_or_else(PoisonError::into_inner);
        let bytes: Vec<u8> = guard.iter().copied().collect();
        Some(String::from_utf8_lossy(&bytes).into_owned())
    }

    /// Inspect the negotiated protocol version, server identity, and instructions.
    pub fn server_info(&self) -> &ServerPeerInfo {
        &self.0.server
    }

    /// Inspect the capabilities advertised by the server during initialization.
    pub fn capabilities(&self) -> &ServerCapabilities {
        &self.0.server.capabilities
    }

    /// Discover tools and publish an immutable catalog after all definitions are validated.
    ///
    /// One deadline covers queueing, every page, and catalog publication. A list-changed
    /// notification invalidates existing bindings until a matching catalog is rediscovered.
    pub async fn discover_tools(&self) -> Result<McpToolCatalog, McpError> {
        self.discover_tools_with_options(CallOptions::default())
            .await
    }

    /// Discover tools with an optional earlier deadline and caller cancellation.
    pub async fn discover_tools_with_options(
        &self,
        options: CallOptions,
    ) -> Result<McpToolCatalog, McpError> {
        const OPERATION: &str = "tool discovery";
        let control = self.discovery_control(OPERATION, options)?;
        let guard = control
            .run(async { Ok(self.0.discovery.clone().lock_owned().await) })
            .await
            .map_err(|error| operation_error(OPERATION, error))?;
        let epoch = {
            let mut state = self
                .0
                .catalog
                .write()
                .unwrap_or_else(PoisonError::into_inner);
            state.fingerprint = None;
            state.epoch
        };
        let tools = self
            .list(
                OPERATION,
                self.0.config.limits.max_tools(),
                &control,
                |params| ClientRequest::ListToolsRequest(ListToolsRequest::with_param(params)),
                |result| match result {
                    ServerResult::ListToolsResult(page) => Some((page.tools, page.next_cursor)),
                    _ => None,
                },
            )
            .await?;
        let session = self.clone();
        let compile_control = control.clone();
        let compiled = tokio::task::spawn_blocking(move || {
            compile_control.check()?;
            // Hold the discovery slot even if the asynchronous caller stops waiting.
            let catalog = McpToolCatalog::from_remote(&session, tools, || {
                compile_control
                    .check()
                    .map_err(|error| operation_error(OPERATION, error))
            });
            Ok((catalog, guard))
        });
        let (catalog, _guard) = control
            .run(async {
                compiled.await.map_err(|error| {
                    backend_error(
                        ErrorKind::Internal,
                        "MCP tool catalog compilation failed",
                        error,
                    )
                })?
            })
            .await
            .map_err(|error| operation_error(OPERATION, error))?;
        let catalog = catalog?;
        control
            .check()
            .map_err(|error| operation_error(OPERATION, error))?;
        self.ensure_open()?;
        let mut state = self
            .0
            .catalog
            .write()
            .unwrap_or_else(PoisonError::into_inner);
        if state.epoch != epoch {
            return Err(McpError::CatalogStale);
        }
        state.fingerprint = Some(catalog.fingerprint().clone());
        Ok(catalog)
    }

    /// List resources across bounded pages under a single discovery deadline.
    pub async fn list_resources(&self) -> Result<Vec<Resource>, McpError> {
        self.list_resources_with_options(CallOptions::default())
            .await
    }

    pub async fn list_resources_with_options(
        &self,
        options: CallOptions,
    ) -> Result<Vec<Resource>, McpError> {
        const OPERATION: &str = "resource discovery";
        let control = self.discovery_control(OPERATION, options)?;
        self.list(
            OPERATION,
            self.0.config.limits.max_resources(),
            &control,
            |params| ClientRequest::ListResourcesRequest(ListResourcesRequest::with_param(params)),
            |result| match result {
                ServerResult::ListResourcesResult(page) => Some((page.resources, page.next_cursor)),
                _ => None,
            },
        )
        .await
    }

    /// List resource templates across bounded pages under a single discovery deadline.
    pub async fn list_resource_templates(&self) -> Result<Vec<ResourceTemplate>, McpError> {
        self.list_resource_templates_with_options(CallOptions::default())
            .await
    }

    pub async fn list_resource_templates_with_options(
        &self,
        options: CallOptions,
    ) -> Result<Vec<ResourceTemplate>, McpError> {
        const OPERATION: &str = "resource template discovery";
        let control = self.discovery_control(OPERATION, options)?;
        self.list(
            OPERATION,
            self.0.config.limits.max_resources(),
            &control,
            |params| {
                ClientRequest::ListResourceTemplatesRequest(
                    ListResourceTemplatesRequest::with_param(params),
                )
            },
            |result| match result {
                ServerResult::ListResourceTemplatesResult(page) => {
                    Some((page.resource_templates, page.next_cursor))
                }
                _ => None,
            },
        )
        .await
    }

    /// List prompts across bounded pages under a single discovery deadline.
    pub async fn list_prompts(&self) -> Result<Vec<Prompt>, McpError> {
        self.list_prompts_with_options(CallOptions::default()).await
    }

    pub async fn list_prompts_with_options(
        &self,
        options: CallOptions,
    ) -> Result<Vec<Prompt>, McpError> {
        const OPERATION: &str = "prompt discovery";
        let control = self.discovery_control(OPERATION, options)?;
        self.list(
            OPERATION,
            self.0.config.limits.max_prompts(),
            &control,
            |params| ClientRequest::ListPromptsRequest(ListPromptsRequest::with_param(params)),
            |result| match result {
                ServerResult::ListPromptsResult(page) => Some((page.prompts, page.next_cursor)),
                _ => None,
            },
        )
        .await
    }

    /// Read one resource through the MCP peer using the configured result and call limits.
    pub async fn read_resource(&self, uri: &str) -> Result<ReadResourceResult, McpError> {
        self.read_resource_with_options(uri, CallOptions::default())
            .await
    }

    pub async fn read_resource_with_options(
        &self,
        uri: &str,
        options: CallOptions,
    ) -> Result<ReadResourceResult, McpError> {
        self.call(
            "resource read",
            options,
            self.0.config.limits.max_resource_bytes(),
            ClientRequest::ReadResourceRequest(ReadResourceRequest::new(
                ReadResourceRequestParams::new(uri),
            )),
            |result| match result {
                ServerResult::ReadResourceResult(result) => Some(result),
                _ => None,
            },
        )
        .await
    }

    /// Retrieve one prompt through the MCP peer using the configured result and call limits.
    pub async fn get_prompt(
        &self,
        name: &str,
        arguments: Option<JsonObject>,
    ) -> Result<GetPromptResult, McpError> {
        self.get_prompt_with_options(name, arguments, CallOptions::default())
            .await
    }

    pub async fn get_prompt_with_options(
        &self,
        name: &str,
        arguments: Option<JsonObject>,
        options: CallOptions,
    ) -> Result<GetPromptResult, McpError> {
        let mut params = GetPromptRequestParams::new(name);
        params.arguments = arguments;
        self.call(
            "prompt retrieval",
            options,
            self.0.config.limits.max_result_bytes(),
            ClientRequest::GetPromptRequest(GetPromptRequest::new(params)),
            |result| match result {
                ServerResult::GetPromptResult(result) => Some(result),
                _ => None,
            },
        )
        .await
    }

    /// Subscribe to the peer's progress notifications. A slow reader can lag behind the queue.
    pub fn subscribe_progress(&self) -> Result<broadcast::Receiver<McpProgress>, McpError> {
        self.ensure_open()?;
        Ok(self.0.progress.subscribe())
    }

    pub fn catalog_is_stale(&self) -> bool {
        self.is_closed()
            || self
                .0
                .catalog
                .read()
                .unwrap_or_else(PoisonError::into_inner)
                .fingerprint
                .is_none()
    }

    /// Close the shared session and wait up to the configured cleanup deadline.
    pub async fn close(&self) -> Result<(), McpError> {
        self.0.lifetime.cancel();
        let timeout = self.0.config.limits.close_timeout();
        tokio::time::timeout(timeout, self.0.shutdown.clone())
            .await
            .map_err(|_| McpError::CloseTimeout)?
            .map_err(|error| {
                McpError::Close(backend_error(
                    ErrorKind::Transport,
                    "MCP service close failed",
                    error,
                ))
            })
    }

    pub(crate) fn config(&self) -> &McpSessionConfig {
        &self.0.config
    }

    fn is_closed(&self) -> bool {
        self.0.lifetime.is_cancelled() || self.0.peer.is_transport_closed()
    }

    fn ensure_open(&self) -> Result<(), McpError> {
        if self.is_closed() {
            Err(McpError::Closed)
        } else {
            Ok(())
        }
    }

    fn discovery_control(
        &self,
        operation: &'static str,
        options: CallOptions,
    ) -> Result<OperationControl, McpError> {
        self.ensure_open()?;
        OperationControl::new(self.0.config.discovery_timeout, options)
            .map_err(|error| operation_error(operation, error))
    }

    async fn list<T: serde::Serialize>(
        &self,
        operation: &'static str,
        maximum: usize,
        control: &OperationControl,
        request: impl Fn(PaginatedRequestParams) -> ClientRequest,
        page: impl Fn(ServerResult) -> Option<(Vec<T>, Option<String>)>,
    ) -> Result<Vec<T>, McpError> {
        let mut entries = Vec::new();
        let mut cursor = None;
        let mut seen_cursors = BTreeSet::new();
        let max_pages = self.0.config.limits.max_pages();
        let max_bytes = self.0.config.limits.max_message_bytes();
        let mut budget = JsonBudget::new(max_bytes);
        for _ in 0..max_pages {
            let response = self
                .request(
                    operation,
                    request(PaginatedRequestParams::default().with_cursor(cursor)),
                    control,
                )
                .await?;
            let (items, next) =
                page(response).ok_or_else(|| operation_error(operation, unexpected_response()))?;
            if items.len() > maximum - entries.len() {
                return Err(McpError::EntryLimitExceeded { operation, maximum });
            }
            if !budget.charge(&items) || !budget.charge(&next) {
                return Err(McpError::ResultLimitExceeded {
                    operation,
                    maximum: max_bytes,
                });
            }
            entries.extend(items);
            let Some(next) = next else {
                control
                    .check()
                    .map_err(|error| operation_error(operation, error))?;
                return Ok(entries);
            };
            if !seen_cursors.insert(next.clone()) {
                return Err(McpError::RepeatedCursor { cursor: next });
            }
            cursor = Some(next);
        }
        Err(McpError::PageLimitExceeded { maximum: max_pages })
    }

    async fn call<T: serde::Serialize>(
        &self,
        operation: &'static str,
        options: CallOptions,
        maximum: usize,
        request: ClientRequest,
        decode: impl FnOnce(ServerResult) -> Option<T>,
    ) -> Result<T, McpError> {
        self.ensure_open()?;
        let control = OperationControl::new(self.0.config.call_timeout, options)
            .map_err(|error| operation_error(operation, error))?;
        let result = decode(self.request(operation, request, &control).await?)
            .ok_or_else(|| operation_error(operation, unexpected_response()))?;
        if !fits_json(&result, maximum) {
            return Err(McpError::ResultLimitExceeded { operation, maximum });
        }
        control
            .check()
            .map_err(|error| operation_error(operation, error))?;
        Ok(result)
    }

    async fn request(
        &self,
        operation: &'static str,
        request: ClientRequest,
        control: &OperationControl,
    ) -> Result<ServerResult, McpError> {
        let pending = self
            .start_request(request, control)
            .await
            .map_err(|error| operation_error(operation, error.into_error()))?;
        pending
            .response(control, None)
            .await
            .map_err(|error| operation_error(operation, error.into_error()))
    }

    async fn start_request(
        &self,
        mut request: ClientRequest,
        control: &OperationControl,
    ) -> Result<PendingRequest, RequestFailure> {
        let lifetime = RequestLifetime::new(control, self.0.lifetime.clone(), self.0.peer.clone());
        lifetime.attach(&mut request);
        let handle = match control
            .run(async {
                self.0
                    .peer
                    .send_cancellable_request(request, PeerRequestOptions::no_options())
                    .await
                    .map_err(service_error)
            })
            .await
        {
            Ok(handle) => handle,
            Err(error) => {
                let submitted = lifetime
                    .stop_and_notify(tool::cancellation_reason(&error))
                    .await;
                return Err(RequestFailure::interrupted(error, submitted));
            }
        };
        Ok(PendingRequest::new(lifetime, handle))
    }
}

async fn wait_for_shutdown(service: RunningService<RoleClient, SessionHandler>) -> ServiceExit {
    match service.waiting().await {
        Ok(QuitReason::JoinError(error)) | Err(error) => Err(Arc::new(error)),
        Ok(_) => Ok(()),
    }
}

#[derive(Clone)]
pub(super) struct OperationControl {
    cancellation: Cancellation,
    deadline: Instant,
}

impl OperationControl {
    fn new(timeout: Duration, options: CallOptions) -> Result<Self, Error> {
        let options = options.resolve_deadline().map_err(Error::from)?;
        let deadline = Instant::now()
            .checked_add(timeout)
            .ok_or_else(|| Error::invalid_input("MCP timeout is out of range"))?;
        Ok(Self {
            cancellation: options.cancellation().clone(),
            deadline: options
                .deadline()
                .map(Instant::from_std)
                .map_or(deadline, |caller| deadline.min(caller)),
        })
    }

    fn check(&self) -> Result<(), Error> {
        if self.cancellation.is_cancelled() {
            return Err(cancelled());
        }
        if Instant::now() >= self.deadline {
            return Err(timed_out());
        }
        Ok(())
    }

    async fn run<T>(&self, operation: impl Future<Output = Result<T, Error>>) -> Result<T, Error> {
        self.check()?;
        tokio::select! {
            biased;
            () = self.cancellation.cancelled() => Err(cancelled()),
            () = tokio::time::sleep_until(self.deadline) => Err(timed_out()),
            result = operation => result,
        }
    }
}

fn service_error(source: ServiceError) -> Error {
    let kind = match source {
        ServiceError::Timeout { .. } => ErrorKind::Timeout,
        ServiceError::Cancelled { .. } => ErrorKind::Cancelled,
        ServiceError::UnexpectedResponse | ServiceError::McpError(_) => ErrorKind::Protocol,
        ServiceError::ResponseTooLarge { .. } => ErrorKind::LimitExceeded,
        _ => ErrorKind::Transport,
    };
    backend_error(kind, "MCP request failed", source)
}

fn unexpected_response() -> Error {
    Error::new(
        ErrorKind::Protocol,
        "MCP peer returned an unexpected response",
    )
}
fn cancelled() -> Error {
    Error::new(ErrorKind::Cancelled, "MCP operation was cancelled")
}
fn timed_out() -> Error {
    Error::new(ErrorKind::Timeout, "MCP operation exceeded its deadline")
}

#[cfg(test)]
mod tests;
