use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, PoisonError};

use rmcp::model::{
    CallToolRequest, CallToolRequestParams, CallToolResult, ClientJsonRpcMessage, ClientRequest,
    ErrorData, GetExtensions, JsonObject, MetaObject, ServerResult,
};
use rmcp::service::{RequestHandle, RoleClient, ServiceError};
use serde_json::{Value, json};
use siumai_core::{CallOptions, Cancellation, Error, ErrorKind};
use siumai_runtime::ToolContext;
use siumai_runtime::tool::{EffectCertainty, ToolEffect, ToolExecutionError};
use tokio::sync::broadcast;
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;

use crate::limits::fits_json;
use crate::{McpCatalogFingerprint, McpError};

use super::{McpProgress, McpSession, OperationControl, service_error};

impl McpSession {
    pub(crate) async fn execute_bound_tool(
        &self,
        name: &str,
        arguments: Value,
        fingerprint: &McpCatalogFingerprint,
        effect: ToolEffect,
        context: ToolContext,
    ) -> Result<siumai_runtime::ToolOutput, ToolExecutionError> {
        let failure = |message: &str, certainty| {
            ToolExecutionError::executor_failed(context.tool_name(), message, false, certainty)
        };
        if self.is_closed() {
            return Err(failure(
                &McpError::Closed.to_string(),
                EffectCertainty::NotDispatched,
            ));
        }
        // Calls admitted before invalidation may finish without holding the catalog lock.
        let is_current = self
            .0
            .catalog
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .fingerprint
            .as_ref()
            == Some(fingerprint);
        if !is_current {
            return Err(failure(
                &McpError::CatalogFingerprintMismatch.to_string(),
                EffectCertainty::NotDispatched,
            ));
        }
        let Value::Object(arguments) = arguments else {
            return Err(failure(
                "MCP tool arguments must be a JSON object",
                EffectCertainty::NotDispatched,
            ));
        };
        let options = CallOptions::default().with_cancellation(context.cancellation().clone());
        let control =
            OperationControl::new(self.0.config.call_timeout, options).map_err(|error| {
                failure(call_failure_message(&error), EffectCertainty::NotDispatched)
            })?;
        let progress = self.0.progress.subscribe();
        let request = tool_request(name, arguments);
        let pending = match self.start_request(request, &control).await {
            Ok(pending) => pending,
            Err(RequestFailure::RemoteError(error)) => {
                return remote_rpc_outcome(effect, error, &failure);
            }
            Err(RequestFailure::NotDispatched(source)) => {
                return Err(failure(
                    call_failure_message(&source),
                    EffectCertainty::NotDispatched,
                ));
            }
            Err(RequestFailure::Indeterminate(source)) => {
                return Err(failure(
                    call_failure_message(&source),
                    EffectCertainty::Indeterminate,
                ));
            }
        };
        let result = match pending.response(&control, Some((&context, progress))).await {
            Ok(reply) => decode_tool_result(reply).ok_or_else(|| {
                failure(
                    "MCP peer returned an unexpected tool result",
                    EffectCertainty::Indeterminate,
                )
            })?,
            Err(RequestFailure::RemoteError(error)) => {
                return remote_rpc_outcome(effect, error, &failure);
            }
            Err(RequestFailure::NotDispatched(source)) => {
                return Err(failure(
                    call_failure_message(&source),
                    EffectCertainty::NotDispatched,
                ));
            }
            Err(RequestFailure::Indeterminate(source)) => {
                return Err(failure(
                    call_failure_message(&source),
                    EffectCertainty::Indeterminate,
                ));
            }
        };
        if result.is_error == Some(true) {
            return Ok(siumai_runtime::ToolOutput::recoverable_error(
                "MCP peer reported a tool error",
            ));
        }
        if !fits_json(&result, self.0.config.limits.max_result_bytes()) {
            return Err(failure(
                "MCP tool result exceeded the configured byte limit",
                EffectCertainty::Applied,
            ));
        }
        let value = serde_json::to_value(result).map_err(|_| {
            failure(
                "MCP tool result could not be encoded",
                EffectCertainty::Applied,
            )
        })?;
        Ok(siumai_runtime::ToolOutput::value(value))
    }
}

fn is_pre_execution_rpc_error(code: i32) -> bool {
    matches!(code, -32700 | -32600 | -32601 | -32602)
}

fn remote_rpc_outcome(
    effect: ToolEffect,
    error: ErrorData,
    failure: &impl Fn(&str, EffectCertainty) -> ToolExecutionError,
) -> Result<siumai_runtime::ToolOutput, ToolExecutionError> {
    let message = format!("MCP peer returned a JSON-RPC error (code {})", error.code.0);
    if effect == ToolEffect::ReadOnly || is_pre_execution_rpc_error(error.code.0) {
        Ok(siumai_runtime::ToolOutput::recoverable_error(message))
    } else {
        Err(failure(&message, EffectCertainty::Indeterminate))
    }
}

fn decode_tool_result(reply: ServerResult) -> Option<CallToolResult> {
    // rmcp decodes contentless results as other variants of its untagged result enum.
    // TaskAckResult represents an accepted background task, not a completed tool outcome.
    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct MetaOnly {
        #[serde(rename = "_meta")]
        meta: MetaObject,
    }

    let mut result = CallToolResult::default();
    let meta = match reply {
        ServerResult::CallToolResult(result) => return Some(result),
        ServerResult::EmptyResult(_) => None,
        ServerResult::TaskAckResult(_) => return None,
        ServerResult::CustomResult(custom) => {
            let MetaOnly { meta } = serde_json::from_value(custom.0).ok()?;
            Some(meta)
        }
        _ => return None,
    };
    result.meta = meta;
    Some(result)
}

fn tool_request(name: &str, arguments: JsonObject) -> ClientRequest {
    let params = CallToolRequestParams::new(name.to_owned()).with_arguments(arguments);
    ClientRequest::CallToolRequest(CallToolRequest::new(params))
}

fn call_failure_message(error: &Error) -> &'static str {
    match error.kind() {
        ErrorKind::Cancelled => "MCP tool call was cancelled",
        ErrorKind::Timeout => "MCP tool call exceeded its deadline",
        ErrorKind::Protocol => "MCP peer returned a malformed tool response",
        ErrorKind::LimitExceeded => "MCP tool message exceeded the configured byte limit",
        _ => "MCP tool transport failed",
    }
}

const QUEUED: u8 = 0;
const SUBMITTED: u8 = 1;
const STOPPED: u8 = 2;
const FINISHED: u8 = 3;

/// Local request metadata which travels through rmcp's in-process queues without serialization.
#[derive(Clone)]
pub(crate) struct DispatchState(Arc<DispatchInner>);

struct DispatchInner {
    state: AtomicU8,
    deadline: Instant,
    cancellation: Cancellation,
    session: CancellationToken,
    stopped: CancellationToken,
}

impl DispatchState {
    pub(crate) fn from_message(message: &ClientJsonRpcMessage) -> Option<Self> {
        let ClientJsonRpcMessage::Request(request) = message else {
            return None;
        };
        request.request.extensions().get::<Self>().cloned()
    }

    /// Establish the point after which a local transport failure cannot rule out a remote effect.
    pub(crate) fn begin_submission(&self) -> bool {
        !self.0.session.is_cancelled()
            && !self.0.cancellation.is_cancelled()
            && Instant::now() < self.0.deadline
            && self
                .0
                .state
                .compare_exchange(QUEUED, SUBMITTED, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
    }

    pub(crate) async fn stopped(&self) {
        self.0.stopped.cancelled().await;
    }
}

pub(super) struct RequestLifetime {
    dispatch: DispatchState,
}

impl RequestLifetime {
    pub(super) fn new(control: &OperationControl, session: CancellationToken) -> Self {
        Self {
            dispatch: DispatchState(Arc::new(DispatchInner {
                state: AtomicU8::new(QUEUED),
                deadline: control.deadline,
                cancellation: control.cancellation.clone(),
                session,
                stopped: CancellationToken::new(),
            })),
        }
    }

    pub(super) fn attach(&self, request: &mut ClientRequest) {
        request.extensions_mut().insert(self.dispatch.clone());
    }

    pub(super) fn stop(&self) -> bool {
        // The atomic transition prevents a queued request from being sent after cancellation.
        let dispatch = &self.dispatch.0;
        let previous = dispatch.state.swap(STOPPED, Ordering::AcqRel);
        if matches!(previous, QUEUED | SUBMITTED) {
            dispatch.stopped.cancel();
        }
        if previous == SUBMITTED {
            dispatch.session.cancel();
        }
        previous == SUBMITTED
    }

    fn complete(&self) {
        self.dispatch.0.state.store(FINISHED, Ordering::Release);
    }
}

impl Drop for RequestLifetime {
    fn drop(&mut self) {
        self.stop();
    }
}

pub(super) struct PendingRequest {
    lifetime: RequestLifetime,
    handle: RequestHandle<RoleClient>,
}

impl PendingRequest {
    pub(super) fn new(lifetime: RequestLifetime, handle: RequestHandle<RoleClient>) -> Self {
        Self { lifetime, handle }
    }

    pub(super) async fn response(
        self,
        control: &OperationControl,
        progress: Option<(&ToolContext, broadcast::Receiver<McpProgress>)>,
    ) -> Result<ServerResult, RequestFailure> {
        let Self { lifetime, handle } = self;
        let session = &lifetime.dispatch.0.session;
        let response = control.run(async {
            tokio::select! {
                biased;
                response = receive(handle, progress) => Ok(response),
                () = session.cancelled() => Err(Error::new(ErrorKind::Transport, "MCP session is closed")),
            }
        }).await;
        match response {
            Ok(Ok(response)) => {
                lifetime.complete();
                Ok(response)
            }
            Ok(Err(ServiceError::McpError(remote))) => {
                lifetime.complete();
                Err(RequestFailure::RemoteError(remote))
            }
            Ok(Err(error)) => {
                let submitted = lifetime.stop();
                // The transport may have reached its guard before the caller's timer was polled.
                let source = control
                    .check()
                    .err()
                    .unwrap_or_else(|| service_error(error));
                Err(RequestFailure::interrupted(source, submitted))
            }
            Err(source) => Err(RequestFailure::interrupted(source, lifetime.stop())),
        }
    }
}

async fn receive(
    handle: RequestHandle<RoleClient>,
    progress: Option<(&ToolContext, broadcast::Receiver<McpProgress>)>,
) -> Result<ServerResult, ServiceError> {
    let Some((context, mut receiver)) = progress else {
        return handle.await_response().await;
    };
    let token = serde_json::to_value(&handle.progress_token).unwrap_or(Value::Null);
    let report = |event: McpProgress| {
        if event.progress_token == token {
            context.report_progress(json!({
                "progress": event.progress, "total": event.total, "message": event.message,
            }));
        }
    };
    let response = handle.await_response();
    tokio::pin!(response);
    loop {
        tokio::select! {
            biased;
            result = &mut response => {
                // Forward the backlog already observed before the terminal response.
                let mut remaining = receiver.len();
                while remaining > 0 {
                    match receiver.try_recv() {
                        Ok(event) => { report(event); remaining -= 1; }
                        Err(broadcast::error::TryRecvError::Lagged(count)) => {
                            remaining = remaining.saturating_sub(usize::try_from(count).unwrap_or(usize::MAX));
                        }
                        Err(_) => break,
                    }
                }
                return result;
            }
            event = receiver.recv() => match event {
                Ok(event) => report(event),
                Err(broadcast::error::RecvError::Closed) => return response.await,
                _ => {}
            },
        }
    }
}

pub(super) enum RequestFailure {
    NotDispatched(Error),
    RemoteError(ErrorData),
    Indeterminate(Error),
}

impl std::fmt::Debug for RequestFailure {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotDispatched(error) => formatter
                .debug_tuple("NotDispatched")
                .field(&error.kind())
                .finish(),
            Self::RemoteError(error) => formatter
                .debug_struct("RemoteError")
                .field("code", &error.code.0)
                .finish_non_exhaustive(),
            Self::Indeterminate(error) => formatter
                .debug_tuple("Indeterminate")
                .field(&error.kind())
                .finish(),
        }
    }
}

impl RequestFailure {
    pub(super) fn interrupted(source: Error, submitted: bool) -> Self {
        if submitted {
            Self::Indeterminate(source)
        } else {
            Self::NotDispatched(source)
        }
    }

    pub(super) fn into_error(self) -> Error {
        match self {
            Self::RemoteError(error) => service_error(ServiceError::McpError(error)),
            Self::NotDispatched(source) | Self::Indeterminate(source) => source,
        }
    }
}
