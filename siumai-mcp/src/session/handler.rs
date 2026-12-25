use std::sync::{Arc, PoisonError, RwLock};
use std::time::Duration;

use rmcp::ClientHandler;
use rmcp::model::{
    ClientCapabilities, ClientConfig, ElicitRequestParams, ElicitResult, ElicitationAction,
    ElicitationCapability, ErrorData, FormElicitationCapability, Implementation, JsonRpcMessage,
    ProtocolVersion, RequestId, ServerNotification, UrlElicitationCapability,
};
#[allow(deprecated)]
use rmcp::model::{ListRootsResult, Root};
use rmcp::service::{RequestContext, RoleClient, RxJsonRpcMessage, TxJsonRpcMessage};
use rmcp::transport::Transport;
use serde::Serialize;
use serde_json::Value;
use siumai_core::Cancellation;
use tokio::sync::{Semaphore, broadcast};
use tokio_util::sync::CancellationToken;

use crate::McpSessionConfig;
use crate::config::ElicitationHandler;
use crate::limits::fits_json;

use super::CatalogState;

/// Bounded progress data supplied by the MCP peer.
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
            .field("message_bytes", &self.message.as_ref().map(String::len))
            .finish()
    }
}

// Observe notifications in wire order, before rmcp schedules handlers and response delivery.
pub(super) struct SessionTransport<T> {
    pub(super) transport: T,
    pub(super) catalog: Arc<RwLock<CatalogState>>,
    pub(super) progress: broadcast::Sender<McpProgress>,
}

impl<T: Transport<RoleClient>> Transport<RoleClient> for SessionTransport<T> {
    type Error = T::Error;

    fn send(
        &mut self,
        item: TxJsonRpcMessage<RoleClient>,
    ) -> impl Future<Output = Result<(), Self::Error>> + Send + 'static {
        self.transport.send(item)
    }

    async fn receive(&mut self) -> Option<RxJsonRpcMessage<RoleClient>> {
        let message = self.transport.receive().await?;
        if let JsonRpcMessage::Notification(notification) = &message {
            match &notification.notification {
                ServerNotification::ToolListChangedNotification(_) => {
                    let mut state = self.catalog.write().unwrap_or_else(PoisonError::into_inner);
                    state.epoch = state.epoch.wrapping_add(1);
                    state.fingerprint = None;
                }
                ServerNotification::ProgressNotification(notification) => {
                    let params = &notification.params;
                    if self.progress.receiver_count() > 0
                        && let Ok(progress_token) = serde_json::to_value(&params.progress_token)
                    {
                        let _ = self.progress.send(McpProgress {
                            progress_token,
                            progress: params.progress,
                            total: params.total,
                            message: params.message.clone(),
                        });
                    }
                }
                _ => {}
            }
        }
        Some(message)
    }

    async fn close(&mut self) -> Result<(), Self::Error> {
        self.transport.close().await
    }
}

pub(super) struct SessionHandler {
    #[allow(deprecated)]
    roots: Option<Arc<[Root]>>,
    elicitation: Option<ElicitationHandler>,
    elicitation_slot: Semaphore,
    lifetime: CancellationToken,
    timeout: Duration,
    result_limit: usize,
    message_limit: usize,
}

impl SessionHandler {
    pub(super) fn new(config: &McpSessionConfig, lifetime: CancellationToken) -> Self {
        Self {
            roots: config.roots.clone(),
            elicitation: config.elicitation.clone(),
            elicitation_slot: Semaphore::new(1),
            lifetime,
            timeout: config.call_timeout,
            result_limit: config
                .limits
                .max_result_bytes()
                .min(config.limits.max_message_bytes()),
            message_limit: config.limits.max_message_bytes(),
        }
    }
}

fn fits_json_rpc_response<R: Serialize>(id: &RequestId, result: &R, maximum: usize) -> bool {
    #[derive(Serialize)]
    struct BorrowedJsonRpcResponse<'a, R: Serialize> {
        jsonrpc: &'static str,
        id: &'a RequestId,
        result: &'a R,
    }

    fits_json(
        &BorrowedJsonRpcResponse {
            jsonrpc: "2.0",
            id,
            result,
        },
        maximum,
    )
}

impl ClientHandler for SessionHandler {
    fn get_info(&self) -> ClientConfig {
        let mut capabilities = ClientCapabilities::default();
        if self.roots.is_some() {
            capabilities.roots = Some(Default::default());
        }
        if self.elicitation.is_some() {
            capabilities.elicitation = Some(
                ElicitationCapability::new()
                    .with_form(FormElicitationCapability::new())
                    .with_url(UrlElicitationCapability::new()),
            );
        }
        ClientConfig::new(
            capabilities,
            Implementation::new("siumai-mcp", env!("CARGO_PKG_VERSION")),
        )
        .with_protocol_version(ProtocolVersion::LATEST_WITH_INITIALIZE)
    }

    #[allow(deprecated)]
    async fn list_roots(
        &self,
        context: RequestContext<RoleClient>,
    ) -> Result<ListRootsResult, ErrorData> {
        let Some(roots) = &self.roots else {
            return Err(ErrorData::method_not_found::<
                rmcp::model::ListRootsRequestMethod,
            >());
        };
        #[derive(Serialize)]
        struct BorrowedListRoots<'a> {
            roots: &'a [Root],
        }
        let borrowed = BorrowedListRoots { roots };
        if !fits_json(&borrowed, self.result_limit)
            || !fits_json_rpc_response(&context.id, &borrowed, self.message_limit)
        {
            return Err(ErrorData::internal_error(
                "configured MCP roots exceed the response limit",
                None,
            ));
        }
        let result = ListRootsResult::new(roots.to_vec());
        if !fits_json(&result, self.result_limit)
            || !fits_json_rpc_response(&context.id, &result, self.message_limit)
        {
            return Err(ErrorData::internal_error(
                "configured MCP roots exceed the response limit",
                None,
            ));
        }
        Ok(result)
    }

    async fn create_elicitation(
        &self,
        request: ElicitRequestParams,
        context: RequestContext<RoleClient>,
    ) -> Result<ElicitResult, ErrorData> {
        let Some(handler) = &self.elicitation else {
            return Ok(ElicitResult::new(ElicitationAction::Decline));
        };
        let Ok(_slot) = self.elicitation_slot.try_acquire() else {
            return Ok(ElicitResult::new(ElicitationAction::Decline));
        };
        let cancellation = CancelOnDrop(Cancellation::new());
        let result = tokio::select! {
            biased;
            () = self.lifetime.cancelled() => ElicitResult::new(ElicitationAction::Cancel),
            () = context.ct.cancelled() => ElicitResult::new(ElicitationAction::Cancel),
            () = tokio::time::sleep(self.timeout) => ElicitResult::new(ElicitationAction::Cancel),
            result = async { handler(request, cancellation.0.clone()).await } => result,
        };
        if !fits_json(&result, self.result_limit)
            || !fits_json_rpc_response(&context.id, &result, self.message_limit)
        {
            return Err(ErrorData::internal_error(
                "MCP elicitation response exceeds the result limit",
                None,
            ));
        }
        Ok(result)
    }
}

struct CancelOnDrop(Cancellation);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.cancel();
    }
}
