use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, Mutex as StdMutex, PoisonError};
use std::time::Duration;

use base64::Engine as _;
use rmcp::model::{
    CallToolRequest, CallToolRequestParams, CallToolResult, CancelledNotificationParam,
    ClientJsonRpcMessage, ClientRequest, ContentBlock, ErrorData, GetExtensions, JsonObject,
    MetaObject, RequestId, ResourceContents, ServerResult,
};
use rmcp::service::{Peer, RequestHandle, RoleClient, ServiceError};
use serde_json::{Value, json};
use siumai_core::{CallOptions, Cancellation, Error, ErrorKind, MediaPart, ToolResultPart};
use siumai_runtime::ToolContext;
use siumai_runtime::tool::{EffectCertainty, ToolEffect, ToolExecutionError};
use tokio::sync::broadcast;
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;

use crate::limits::{JsonBudget, fits_json};
use crate::{McpCatalogFingerprint, McpError};

use super::{McpProgress, McpSession, OperationControl, service_error};

const MAX_MCP_TOOL_ERROR_BYTES: usize = 4 * 1024;
const CANCEL_NOTIFICATION_TIMEOUT: Duration = Duration::from_millis(500);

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
            let message = extract_sanitized_tool_error(&result);
            return Ok(siumai_runtime::ToolOutput::recoverable_error(message));
        }
        let max_result_bytes = self.0.config.limits.max_result_bytes();
        if has_multimodal_content(&result) {
            let parts = map_multimodal_tool_result(result, max_result_bytes)
                .map_err(|message| failure(message, EffectCertainty::Applied))?;
            return Ok(siumai_runtime::ToolOutput::parts(parts));
        }
        if !fits_json(&result, max_result_bytes) {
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

fn has_multimodal_content(result: &CallToolResult) -> bool {
    result.content.iter().any(|block| {
        matches!(
            block,
            ContentBlock::Image(_)
                | ContentBlock::Audio(_)
                | ContentBlock::Resource(_)
                | ContentBlock::ResourceLink(_)
        )
    })
}

fn extract_sanitized_tool_error(result: &CallToolResult) -> String {
    const FALLBACK: &str = "MCP peer reported a tool error";
    const ELLIPSIS: &str = "...";
    let mut combined = String::new();
    let mut truncated = false;

    let append_segment = |out: &mut String, truncated: &mut bool, raw: &str| {
        let mut segment = String::new();
        for ch in raw.chars() {
            if ch == '\n' {
                segment.push('\n');
            } else if ch.is_control() {
                segment.push(' ');
            } else {
                segment.push(ch);
            }
        }
        let segment = segment.trim();
        if segment.is_empty() {
            return;
        }
        if !out.is_empty() {
            if out.len() + 1 > MAX_MCP_TOOL_ERROR_BYTES {
                *truncated = true;
                return;
            }
            out.push('\n');
        }
        let remaining = MAX_MCP_TOOL_ERROR_BYTES.saturating_sub(out.len());
        if segment.len() <= remaining {
            out.push_str(segment);
        } else {
            let end = segment.floor_char_boundary(remaining);
            out.push_str(&segment[..end]);
            *truncated = true;
        }
    };

    for block in &result.content {
        if truncated {
            break;
        }
        match block {
            ContentBlock::Text(text) => append_segment(&mut combined, &mut truncated, &text.text),
            ContentBlock::Resource(embedded) => {
                if let ResourceContents::TextResourceContents { text, .. } = &embedded.resource {
                    append_segment(&mut combined, &mut truncated, text);
                }
            }
            _ => {}
        }
    }

    if truncated {
        let body_limit = MAX_MCP_TOOL_ERROR_BYTES.saturating_sub(ELLIPSIS.len());
        let cut = combined.floor_char_boundary(combined.len().min(body_limit));
        combined.truncate(cut);
        let trimmed_len = combined.trim_end().len();
        combined.truncate(trimmed_len);
        combined.push_str(ELLIPSIS);
    }

    if combined.trim().is_empty() {
        FALLBACK.to_owned()
    } else {
        combined
    }
}

fn map_multimodal_tool_result(
    result: CallToolResult,
    max_result_bytes: usize,
) -> Result<Vec<ToolResultPart>, &'static str> {
    let mut parts = Vec::with_capacity(
        result
            .content
            .len()
            .saturating_add(usize::from(result.structured_content.is_some())),
    );
    let mut remaining = max_result_bytes;

    let charge = |remaining: &mut usize, bytes: usize| -> Result<(), &'static str> {
        *remaining = remaining
            .checked_sub(bytes)
            .ok_or("MCP tool result exceeded the configured byte limit")?;
        Ok(())
    };

    let decode_bounded_base64 =
        |encoded: &str, remaining: &mut usize| -> Result<Vec<u8>, &'static str> {
            let trimmed = encoded.trim();
            // Bound encoded length before allocating the decoded buffer (base64 expands by <= 4/3).
            let max_encoded = remaining.saturating_mul(2).saturating_add(4);
            if trimmed.len() > max_encoded {
                return Err("MCP tool result exceeded the configured byte limit");
            }
            let decoded = base64::engine::general_purpose::STANDARD
                .decode(trimmed)
                .or_else(|_| base64::engine::general_purpose::STANDARD_NO_PAD.decode(trimmed))
                .map_err(|_| "MCP tool result contained invalid base64 media data")?;
            charge(remaining, decoded.len())?;
            Ok(decoded)
        };

    for block in result.content {
        match block {
            ContentBlock::Text(text) => {
                charge(&mut remaining, text.text.len())?;
                parts.push(ToolResultPart::text(text.text));
            }
            ContentBlock::Image(image) => {
                if !is_valid_mime_type(&image.mime_type) {
                    return Err("MCP tool result image contains an invalid MIME type");
                }
                charge(&mut remaining, image.mime_type.len())?;
                let bytes = decode_bounded_base64(&image.data, &mut remaining)?;
                parts.push(ToolResultPart::media(MediaPart::bytes(
                    image.mime_type,
                    bytes,
                )));
            }
            ContentBlock::Audio(audio) => {
                if !is_valid_mime_type(&audio.mime_type) {
                    return Err("MCP tool result audio contains an invalid MIME type");
                }
                charge(&mut remaining, audio.mime_type.len())?;
                let bytes = decode_bounded_base64(&audio.data, &mut remaining)?;
                parts.push(ToolResultPart::media(MediaPart::bytes(
                    audio.mime_type,
                    bytes,
                )));
            }
            ContentBlock::Resource(embedded) => match embedded.resource {
                ResourceContents::TextResourceContents { text, .. } => {
                    charge(&mut remaining, text.len())?;
                    parts.push(ToolResultPart::text(text));
                }
                ResourceContents::BlobResourceContents {
                    uri,
                    mime_type,
                    blob,
                    ..
                } => {
                    let mime_type = match mime_type {
                        Some(raw) if is_valid_mime_type(&raw) => raw,
                        Some(_) => {
                            return Err("MCP tool result blob contains an invalid MIME type");
                        }
                        None => "application/octet-stream".to_owned(),
                    };
                    charge(&mut remaining, mime_type.len().saturating_add(uri.len()))?;
                    let bytes = decode_bounded_base64(&blob, &mut remaining)?;
                    let media = MediaPart::bytes(mime_type, bytes).with_name(uri);
                    parts.push(ToolResultPart::media(media));
                }
                other => {
                    let value = serde_json::to_value(&other)
                        .map_err(|_| "MCP tool result could not be encoded")?;
                    let mut budget = JsonBudget::new(remaining);
                    if !budget.charge(&value) {
                        return Err("MCP tool result exceeded the configured byte limit");
                    }
                    let encoded_len = serde_json::to_vec(&value)
                        .map_err(|_| "MCP tool result could not be encoded")?
                        .len();
                    charge(&mut remaining, encoded_len)?;
                    parts.push(ToolResultPart::json(value));
                }
            },
            ContentBlock::ResourceLink(resource) => {
                let value = serde_json::to_value(&resource)
                    .map_err(|_| "MCP tool result could not be encoded")?;
                let mut budget = JsonBudget::new(remaining);
                if !budget.charge(&value) {
                    return Err("MCP tool result exceeded the configured byte limit");
                }
                let encoded_len = serde_json::to_vec(&value)
                    .map_err(|_| "MCP tool result could not be encoded")?
                    .len();
                charge(&mut remaining, encoded_len)?;
                parts.push(ToolResultPart::json(value));
            }
            other => {
                let value = serde_json::to_value(&other)
                    .map_err(|_| "MCP tool result could not be encoded")?;
                let mut budget = JsonBudget::new(remaining);
                if !budget.charge(&value) {
                    return Err("MCP tool result exceeded the configured byte limit");
                }
                let encoded_len = serde_json::to_vec(&value)
                    .map_err(|_| "MCP tool result could not be encoded")?
                    .len();
                charge(&mut remaining, encoded_len)?;
                parts.push(ToolResultPart::json(value));
            }
        }
    }

    if let Some(structured) = result.structured_content {
        let mut budget = JsonBudget::new(remaining);
        if !budget.charge(&structured) {
            return Err("MCP tool result exceeded the configured byte limit");
        }
        parts.push(ToolResultPart::json(structured));
    }

    Ok(parts)
}

fn is_valid_mime_type(mime: &str) -> bool {
    let trimmed = mime.trim();
    if trimmed.is_empty()
        || trimmed.len() > 256
        || trimmed
            .chars()
            .any(|ch| ch.is_control() || ch.is_whitespace())
    {
        return false;
    }
    let essence = trimmed.split(';').next().unwrap_or_default();
    let Some((kind, subtype)) = essence.split_once('/') else {
        return false;
    };
    !kind.is_empty() && !subtype.is_empty() && !subtype.contains('/')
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

pub(super) fn cancellation_reason(error: &Error) -> &'static str {
    match error.kind() {
        ErrorKind::Timeout => "request timed out",
        ErrorKind::Cancelled => "request cancelled by caller",
        _ => "request interrupted",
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
    request_id: StdMutex<Option<RequestId>>,
}

impl DispatchState {
    pub(crate) fn from_message(message: &ClientJsonRpcMessage) -> Option<Self> {
        let ClientJsonRpcMessage::Request(request) = message else {
            return None;
        };
        let dispatch = request.request.extensions().get::<Self>().cloned()?;
        let mut slot = dispatch
            .0
            .request_id
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if slot.is_none() {
            *slot = Some(request.id.clone());
        }
        drop(slot);
        Some(dispatch)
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

    /// Reset a submitted request back to queued after an explicit pre-execution HTTP 401
    /// rejection so a subsequent token-refresh failure or cancellation does not report
    /// `EffectCertainty::Indeterminate` or send a bogus `notifications/cancelled`.
    pub(crate) fn reset_after_unauthorized(&self) {
        let _ =
            self.0
                .state
                .compare_exchange(SUBMITTED, QUEUED, Ordering::AcqRel, Ordering::Acquire);
    }

    pub(crate) async fn stopped(&self) {
        self.0.stopped.cancelled().await;
    }
}

pub(super) struct RequestLifetime {
    dispatch: DispatchState,
    peer: Peer<RoleClient>,
    notified: AtomicBool,
}

impl RequestLifetime {
    pub(super) fn new(
        control: &OperationControl,
        session: CancellationToken,
        peer: Peer<RoleClient>,
    ) -> Self {
        Self {
            dispatch: DispatchState(Arc::new(DispatchInner {
                state: AtomicU8::new(QUEUED),
                deadline: control.deadline,
                cancellation: control.cancellation.clone(),
                session,
                stopped: CancellationToken::new(),
                request_id: StdMutex::new(None),
            })),
            peer,
            notified: AtomicBool::new(false),
        }
    }

    pub(super) fn attach(&self, request: &mut ClientRequest) {
        request.extensions_mut().insert(self.dispatch.clone());
    }

    pub(super) fn attach_request_id(&self, request_id: RequestId) {
        *self
            .dispatch
            .0
            .request_id
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = Some(request_id);
    }

    pub(super) fn stop(&self) -> bool {
        // The atomic transition prevents a queued request from being sent after cancellation.
        // Never cancel `dispatch.session` here: cancelling a single request must keep the
        // shared MCP session healthy and notify the peer with `notifications/cancelled`.
        let dispatch = &self.dispatch.0;
        let previous = dispatch.state.swap(STOPPED, Ordering::AcqRel);
        if matches!(previous, QUEUED | SUBMITTED) {
            dispatch.stopped.cancel();
        }
        previous == SUBMITTED
    }

    pub(super) async fn stop_and_notify(&self, reason: &'static str) -> bool {
        let submitted = self.stop();
        if submitted
            && !self.dispatch.0.session.is_cancelled()
            && !self.notified.swap(true, Ordering::AcqRel)
        {
            let request_id = self
                .dispatch
                .0
                .request_id
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .clone();
            if let Some(request_id) = request_id {
                let param =
                    CancelledNotificationParam::new(Some(request_id), Some(reason.to_owned()));
                let _ = tokio::time::timeout(
                    CANCEL_NOTIFICATION_TIMEOUT,
                    self.peer.notify_cancelled(param),
                )
                .await;
            }
        }
        submitted
    }

    fn complete(&self) {
        self.dispatch.0.state.store(FINISHED, Ordering::Release);
    }
}

impl Drop for RequestLifetime {
    fn drop(&mut self) {
        let submitted = self.stop();
        if submitted
            && !self.dispatch.0.session.is_cancelled()
            && !self.notified.swap(true, Ordering::AcqRel)
            && let Some(request_id) = self
                .dispatch
                .0
                .request_id
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .take()
            && let Ok(handle) = tokio::runtime::Handle::try_current()
        {
            let peer = self.peer.clone();
            handle.spawn(async move {
                let param = CancelledNotificationParam::new(
                    Some(request_id),
                    Some("request cancelled by caller".to_owned()),
                );
                let _ =
                    tokio::time::timeout(CANCEL_NOTIFICATION_TIMEOUT, peer.notify_cancelled(param))
                        .await;
            });
        }
    }
}

pub(super) struct PendingRequest {
    lifetime: RequestLifetime,
    handle: RequestHandle<RoleClient>,
}

impl PendingRequest {
    pub(super) fn new(lifetime: RequestLifetime, handle: RequestHandle<RoleClient>) -> Self {
        lifetime.attach_request_id(handle.id.clone());
        Self { lifetime, handle }
    }

    pub(super) async fn response(
        self,
        control: &OperationControl,
        progress: Option<(&ToolContext, broadcast::Receiver<McpProgress>)>,
    ) -> Result<ServerResult, RequestFailure> {
        let Self { lifetime, handle } = self;
        let session = lifetime.dispatch.0.session.clone();
        let response = control
            .run(async {
                tokio::select! {
                    biased;
                    response = receive(handle, progress) => Ok(response),
                    () = session.cancelled() => Err(Error::new(ErrorKind::Transport, "MCP session is closed")),
                }
            })
            .await;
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
                // The transport may have reached its guard before the caller's timer was polled.
                let source = control
                    .check()
                    .err()
                    .unwrap_or_else(|| service_error(error));
                let submitted = lifetime.stop_and_notify(cancellation_reason(&source)).await;
                Err(RequestFailure::interrupted(source, submitted))
            }
            Err(source) => {
                let submitted = lifetime.stop_and_notify(cancellation_reason(&source)).await;
                Err(RequestFailure::interrupted(source, submitted))
            }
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
