use serde::Serialize;
use serde_json::{Map, Value, json};
use siumai_core::{
    ContentPart, LanguageResponse, LanguageStreamEvent, ModelId, StreamTerminal, Usage,
};
use siumai_runtime::{RunEvent, RunOutcome, RunReport, RunStatus, RunStopReason, StepRecord};
use thiserror::Error;

use crate::json::json_size;
use crate::{GatewayLossPolicy, GatewayPolicy, JsonEncodingError};

/// Bounded diagnostic describing one intentionally omitted value.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct GatewayLoss {
    code: &'static str,
    path: String,
}

impl GatewayLoss {
    fn new(code: &'static str, path: impl Into<String>) -> Self {
        Self {
            code,
            path: path.into(),
        }
    }

    pub const fn code(&self) -> &'static str {
        self.code
    }

    pub fn path(&self) -> &str {
        &self.path
    }
}

/// Failure to project a canonical value into the public gateway vocabulary.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum GatewayProjectionError {
    #[error("gateway run target does not match the authenticated route")]
    TrustRouteMismatch,
    #[error("gateway projection rejected non-portable data at `{path}`")]
    LossRejected { code: &'static str, path: String },
    #[error("gateway projection exceeded its configured encoding bounds")]
    ResponseLimit(#[source] JsonEncodingError),
    #[error("gateway projection serialization failed for {context}")]
    Serialization {
        context: &'static str,
        #[source]
        source: serde_json::Error,
    },
}

impl GatewayProjectionError {
    pub const fn code(&self) -> &'static str {
        match self {
            Self::TrustRouteMismatch => "trust_route_mismatch",
            Self::LossRejected { .. } => "projection_loss_rejected",
            Self::Serialization { .. } => "projection_serialization_failed",
            Self::ResponseLimit(_) => "response_body_too_large",
        }
    }
}

/// Stable JSON envelope used by server adapters.
#[derive(Clone, Serialize)]
pub struct GatewayEvent {
    #[serde(rename = "type")]
    kind: &'static str,
    data: Value,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    losses: Vec<GatewayLoss>,
    #[serde(skip)]
    terminal: bool,
}

impl std::fmt::Debug for GatewayEvent {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("GatewayEvent")
            .field("kind", &self.kind)
            .field("terminal", &self.terminal)
            .field("losses", &self.losses)
            .finish_non_exhaustive()
    }
}

impl GatewayEvent {
    pub fn kind(&self) -> &'static str {
        self.kind
    }

    pub fn data(&self) -> &Value {
        &self.data
    }

    pub fn losses(&self) -> &[GatewayLoss] {
        &self.losses
    }

    /// Returns whether this event terminates a projected gateway stream.
    pub const fn is_terminal(&self) -> bool {
        self.terminal
    }

    pub fn from_language_response(
        response: LanguageResponse,
        policy: &GatewayPolicy,
    ) -> Result<Self, GatewayProjectionError> {
        let limit = policy.limits().json_response_bytes();
        let (response, losses) = project_language_response(&response, policy.loss_policy(), limit)?;
        Ok(Self::terminal(
            "model.response",
            json!({ "response": response }),
            losses,
        ))
    }

    pub fn from_language(
        event: LanguageStreamEvent,
        policy: &GatewayPolicy,
    ) -> Result<Self, GatewayProjectionError> {
        let limit = policy.limits().sse_event_bytes();
        match event {
            LanguageStreamEvent::Started { id, model } => {
                if let Some(id) = &id {
                    projected_size(id, limit)?;
                }
                if let Some(model) = &model {
                    projected_size(model, limit)?;
                }
                Ok(Self::event(
                    "model.started",
                    object_with_value(
                        "id",
                        id.map_or(Value::Null, Value::String),
                        "model",
                        model.map_or(Value::Null, |model| {
                            Value::String(model.as_str().to_owned())
                        }),
                    ),
                ))
            }
            LanguageStreamEvent::TextStart { id } => {
                projected_size(&id, limit)?;
                Ok(Self::event(
                    "model.text.started",
                    field("id", Value::String(id)),
                ))
            }
            LanguageStreamEvent::TextDelta { id, delta } => {
                projected_size(&id, limit)?;
                projected_size(&delta, limit)?;
                Ok(Self::event(
                    "model.text.delta",
                    object_with_value("id", id.into(), "delta", delta.into()),
                ))
            }
            LanguageStreamEvent::TextEnd { id } => {
                projected_size(&id, limit)?;
                Ok(Self::event(
                    "model.text.finished",
                    field("id", Value::String(id)),
                ))
            }
            LanguageStreamEvent::ReasoningStart { id } => {
                projected_size(&id, limit)?;
                Ok(Self::event(
                    "model.reasoning.started",
                    field("id", Value::String(id)),
                ))
            }
            LanguageStreamEvent::ReasoningDelta { id, delta } => {
                projected_size(&id, limit)?;
                projected_size(&delta, limit)?;
                Ok(Self::event(
                    "model.reasoning.delta",
                    object_with_value("id", id.into(), "delta", delta.into()),
                ))
            }
            LanguageStreamEvent::ReasoningEnd { id } => {
                projected_size(&id, limit)?;
                Ok(Self::event(
                    "model.reasoning.finished",
                    field("id", Value::String(id)),
                ))
            }
            LanguageStreamEvent::ToolInputStart { id, name, owner } => {
                projected_size(&id, limit)?;
                projected_size(&name, limit)?;
                let owner = to_value(&owner, "tool execution owner", limit)?;
                Ok(Self::event(
                    "model.tool-input.started",
                    Value::Object(Map::from_iter([
                        ("id".to_owned(), Value::String(id)),
                        ("name".to_owned(), Value::String(name)),
                        ("owner".to_owned(), owner),
                    ])),
                ))
            }
            LanguageStreamEvent::ToolInputDelta { id, delta } => {
                projected_size(&id, limit)?;
                projected_size(&delta, limit)?;
                Ok(Self::event(
                    "model.tool-input.delta",
                    object_with_value("id", id.into(), "delta", delta.into()),
                ))
            }
            LanguageStreamEvent::ToolCall(call) => Ok(Self::event(
                "model.tool-call",
                field("call", to_value(&call, "tool call", limit)?),
            )),
            LanguageStreamEvent::ToolResult(result) => Ok(Self::event(
                "model.tool-result",
                field("result", to_value(&result, "tool result", limit)?),
            )),
            LanguageStreamEvent::Citation(citation) => Ok(Self::event(
                "model.citation",
                field("citation", to_value(&citation, "citation", limit)?),
            )),
            LanguageStreamEvent::Refusal { reason } => {
                if let Some(reason) = &reason {
                    projected_size(reason, limit)?;
                }
                Ok(Self::event(
                    "model.refusal",
                    field("reason", reason.map_or(Value::Null, Value::String)),
                ))
            }
            LanguageStreamEvent::ProviderDeferred { .. } => loss_event(
                policy.loss_policy(),
                "provider_deferred_omitted",
                "event.state",
                "model.projection.loss",
                json!({ "provider_deferred": { "pending": 1 } }),
                false,
            ),
            LanguageStreamEvent::ProviderOpaque(_) => loss_event(
                policy.loss_policy(),
                "provider_opaque_omitted",
                "event.item",
                "model.projection.loss",
                Value::Null,
                false,
            ),
            LanguageStreamEvent::Usage(usage) => Ok(Self::event(
                "model.usage",
                field("usage", to_value(&usage, "model usage", limit)?),
            )),
            LanguageStreamEvent::Terminal(terminal) => {
                Self::from_language_terminal(terminal, policy.loss_policy(), limit)
            }
            _ => loss_event(
                policy.loss_policy(),
                "unknown_language_event_omitted",
                "event",
                "model.projection.loss",
                Value::Null,
                false,
            ),
        }
    }

    /// Project a settled run with its portable execution report.
    pub fn from_run_outcome<T>(
        outcome: RunOutcome<T>,
        policy: &GatewayPolicy,
    ) -> Result<Self, GatewayProjectionError> {
        let limit = policy.limits().json_response_bytes();
        let (kind, mut data) = match &outcome {
            RunOutcome::Suspended(suspension) => (
                "run.suspended",
                json!({"status": "suspended", "pending_approvals": suspension.pending_requests().len()}),
            ),
            RunOutcome::Stopped(stopped) => stopped_run(&stopped.reason, limit)?,
            RunOutcome::Completed(_) => ("run.completed", json!({"status": "completed"})),
            _ => ("run.terminal.unavailable", json!({"status": "unavailable"})),
        };
        let (report, losses) = project_run_report(outcome.report(), policy.loss_policy(), limit)?;
        data["report"] = report;
        Ok(Self::terminal(kind, data, losses))
    }

    pub fn from_run(
        event: RunEvent,
        policy: &GatewayPolicy,
    ) -> Result<Self, GatewayProjectionError> {
        let limit = policy.limits().sse_event_bytes();
        match event {
            RunEvent::Started { descriptor, route } => Ok(Self::event(
                "run.started",
                json!({"descriptor": descriptor, "route": route}),
            )),
            RunEvent::StepStarted {
                index,
                descriptor,
                route,
                is_repair,
            } => Ok(Self::event(
                "run.step.started",
                json!({"index": index, "descriptor": descriptor, "route": route, "is_repair": is_repair}),
            )),
            RunEvent::Model { step, event } => {
                let projected = Self::from_language(event, policy)?;
                let event = to_value(&projected, "nested language event", limit)?;
                Ok(Self::with_losses(
                    "run.model",
                    json!({"step": step, "event": event}),
                    projected.losses,
                    false,
                ))
            }
            RunEvent::TextDelta { step, delta } => Ok(Self::event(
                "run.text.delta",
                object_with_value("step", step.into(), "delta", delta.into()),
            )),
            RunEvent::ToolPrepared {
                step,
                ordinal,
                call,
            } => Ok(Self::event(
                "run.tool.prepared",
                positioned(step, ordinal, "call", to_value(&call, "tool call", limit)?),
            )),
            RunEvent::ToolStarted {
                step,
                ordinal,
                call,
            } => Ok(Self::event(
                "run.tool.started",
                positioned(step, ordinal, "call", to_value(&call, "tool call", limit)?),
            )),
            RunEvent::ToolProgress {
                call_id,
                tool_name,
                payload,
            } => Ok(Self::event(
                "run.tool.progress",
                Value::Object(Map::from_iter([
                    ("call_id".to_owned(), call_id.into()),
                    ("tool_name".to_owned(), tool_name.into()),
                    ("payload".to_owned(), payload),
                ])),
            )),
            RunEvent::ToolCompleted {
                step,
                ordinal,
                result,
            } => Ok(Self::event(
                "run.tool.completed",
                positioned(
                    step,
                    ordinal,
                    "result",
                    to_value(&result, "tool result", limit)?,
                ),
            )),
            RunEvent::ToolFailed {
                step,
                ordinal,
                call_id,
                kind,
            } => Ok(Self::event(
                "run.tool.failed",
                json!({"step": step, "ordinal": ordinal, "call_id": call_id, "kind": kind}),
            )),
            RunEvent::ApprovalRequested { request } => Ok(Self::event(
                "run.approval.requested",
                positioned(
                    request.step(),
                    request.ordinal(),
                    "call",
                    to_value(request.call(), "approval call", limit)?,
                ),
            )),
            RunEvent::ApprovalDecided { call_id, approved } => Ok(Self::event(
                "run.approval.decided",
                json!({"call_id": call_id, "approved": approved}),
            )),
            RunEvent::ProvisionalOutput { attempt, value } => Ok(Self::event(
                "run.output.provisional",
                object_with_value("attempt", attempt.into(), "value", value),
            )),
            RunEvent::OutputValidated { attempt, value } => Ok(Self::event(
                "run.output.validated",
                object_with_value("attempt", attempt.into(), "value", value),
            )),
            RunEvent::RepairStarted { attempt, failure } => Ok(Self::event(
                "run.repair.started",
                json!({"attempt": attempt, "failure": failure.to_string()}),
            )),
            RunEvent::Usage { step, usage } => Ok(Self::event(
                "run.usage",
                object_with_value(
                    "step",
                    step.into(),
                    "usage",
                    to_value(&usage, "run usage", limit)?,
                ),
            )),
            RunEvent::StepFinished { record } => {
                let (record, losses) = project_step_record(&record, policy.loss_policy(), limit)?;
                Ok(Self::with_losses(
                    "run.step.finished",
                    field("record", record),
                    losses,
                    false,
                ))
            }
            RunEvent::ModelTransition { transition } => Ok(Self::event(
                "run.model.transition",
                field(
                    "transition",
                    to_value(&transition, "model transition", limit)?,
                ),
            )),
            RunEvent::Terminal { status, reason } => {
                let (kind, data) = match (status, reason.as_deref()) {
                    (RunStatus::Completed, _) => ("run.completed", json!({"status": "completed"})),
                    (RunStatus::Suspended, _) => ("run.suspended", json!({"status": "suspended"})),
                    (RunStatus::Stopped, Some(reason)) => stopped_run(reason, limit)?,
                    (RunStatus::Stopped, None) => ("run.stopped", json!({"status": "stopped"})),
                    (RunStatus::Failed, _) => ("run.failed", json!({"status": "failed"})),
                    _ => ("run.terminal.unavailable", json!({"status": "unavailable"})),
                };
                Ok(Self::terminal(kind, data, Vec::new()))
            }
            _ => loss_event(
                policy.loss_policy(),
                "unknown_run_event_omitted",
                "event",
                "run.projection.loss",
                Value::Null,
                false,
            ),
        }
    }

    #[cfg(feature = "axum")]
    pub(crate) fn from_run_error(error: &siumai_core::Error) -> Self {
        if error.kind() == siumai_core::ErrorKind::Cancelled {
            Self::terminal("run.cancelled", json!({"status": "cancelled"}), Vec::new())
        } else {
            Self::terminal(
                "run.failed",
                json!({"status": "failed", "error": {"kind": error.kind(), "message": "run failed"}}),
                Vec::new(),
            )
        }
    }

    #[cfg(feature = "axum")]
    pub(crate) fn projection_failed(error: &GatewayProjectionError) -> Self {
        Self::terminal(
            "server.projection.failed",
            json!({
                "error": {
                    "code": error.code(),
                    "message": "server projection failed",
                }
            }),
            Vec::new(),
        )
    }

    #[cfg(feature = "axum")]
    pub(crate) fn stream_failed(code: &'static str, message: &'static str) -> Self {
        Self::terminal(
            "server.stream.failed",
            json!({ "error": { "code": code, "message": message } }),
            Vec::new(),
        )
    }

    fn from_language_terminal(
        terminal: StreamTerminal,
        loss_policy: GatewayLossPolicy,
        limit: usize,
    ) -> Result<Self, GatewayProjectionError> {
        match terminal {
            StreamTerminal::Completed { response } => {
                let (response, losses) = project_language_response(&response, loss_policy, limit)?;
                Ok(Self::terminal(
                    "model.completed",
                    json!({ "status": "completed", "response": response }),
                    losses,
                ))
            }
            StreamTerminal::Failed { error, partial } => Ok(Self::terminal(
                "model.failed",
                json!({
                    "status": "failed",
                    "error": public_error(&error),
                    "partial": to_value(&partial, "partial output", limit)?,
                }),
                Vec::new(),
            )),
            StreamTerminal::Cancelled { reason, partial } => Ok(Self::terminal(
                "model.cancelled",
                json!({
                    "status": "cancelled",
                    "reason": reason,
                    "partial": to_value(&partial, "partial output", limit)?,
                }),
                Vec::new(),
            )),
            _ => loss_event(
                loss_policy,
                "unknown_language_terminal",
                "terminal",
                "model.terminal.unavailable",
                Value::Null,
                true,
            ),
        }
    }

    fn event(kind: &'static str, data: Value) -> Self {
        Self::with_losses(kind, data, Vec::new(), false)
    }

    fn terminal(kind: &'static str, data: Value, losses: Vec<GatewayLoss>) -> Self {
        Self::with_losses(kind, data, losses, true)
    }

    fn with_losses(
        kind: &'static str,
        data: Value,
        losses: Vec<GatewayLoss>,
        terminal: bool,
    ) -> Self {
        Self {
            kind,
            data,
            losses,
            terminal,
        }
    }
}

fn stopped_run(
    reason: &RunStopReason,
    limit: usize,
) -> Result<(&'static str, Value), GatewayProjectionError> {
    Ok(match reason {
        RunStopReason::Budget(error) => (
            "run.budget-exceeded",
            json!({"status": "budget_exceeded", "error": error.to_string()}),
        ),
        RunStopReason::TimedOut { kind, partial } => (
            "run.timed-out",
            json!({"status": "timed_out", "kind": kind, "partial": to_value(partial, "partial output", limit)?}),
        ),
        RunStopReason::AwaitingProvider { pending } => (
            "run.stopped",
            json!({"status": "stopped", "reason": {"AwaitingProvider": {"pending": pending}}}),
        ),
        RunStopReason::ToolOutcome { call_id, .. } => (
            "run.stopped",
            json!({"status": "stopped", "reason": {"ToolOutcome": {"call_id": call_id}}}),
        ),
        RunStopReason::Predicate => (
            "run.stopped",
            json!({"status": "stopped", "reason": "Predicate"}),
        ),
        _ => ("run.stopped", json!({"status": "stopped"})),
    })
}

fn project_language_response(
    response: &LanguageResponse,
    loss_policy: GatewayLossPolicy,
    limit: usize,
) -> Result<(Value, Vec<GatewayLoss>), GatewayProjectionError> {
    #[derive(Serialize)]
    struct LanguageResponseProjection<'a> {
        id: Option<&'a str>,
        model: Option<&'a ModelId>,
        termination: &'a siumai_core::LanguageTermination,
        content: Vec<&'a ContentPart>,
        usage: &'a Usage,
        warnings: &'a [siumai_core::Warning],
    }

    // Charge the borrowed content before serde builds its owned JSON projection.
    let mut losses = Vec::new();
    let mut content = Vec::new();
    let mut remaining = limit;
    for (index, part) in response.content().iter().enumerate() {
        if matches!(part, ContentPart::ProviderOpaque(_)) {
            record_loss(
                loss_policy,
                &mut losses,
                "provider_opaque_omitted",
                format!("response.content[{index}]"),
            )?;
            remaining -= projected_size(losses.last().unwrap(), remaining)?;
        } else {
            remaining -= projected_size(part, remaining)?;
            content.push(part);
        }
    }
    if !response.provider_metadata().is_empty() {
        record_loss(
            loss_policy,
            &mut losses,
            "provider_metadata_omitted",
            "response.provider",
        )?;
    }
    let projection = LanguageResponseProjection {
        id: response.id(),
        model: response.model(),
        termination: response.termination(),
        content,
        usage: response.usage(),
        warnings: response.warnings(),
    };
    Ok((to_value(&projection, "language response", limit)?, losses))
}

fn project_step_record(
    record: &StepRecord,
    loss_policy: GatewayLossPolicy,
    limit: usize,
) -> Result<(Value, Vec<GatewayLoss>), GatewayProjectionError> {
    let (response, losses) = project_language_response(record.response(), loss_policy, limit)?;
    let remaining = limit - projected_size(&response, limit)?;
    let tool_results = to_value(record.tool_results(), "step tool results", remaining)?;
    let mut projection = json!({
        "index": record.index(),
        "descriptor": record.executed_descriptor(),
        "route": record.executed_route(),
        "is_repair": record.is_repair(),
        "assistant_history_omissions": record.assistant_history_omissions(),
    });
    projection["response"] = response;
    projection["tool_results"] = tool_results;
    Ok((projection, losses))
}

fn project_run_report(
    report: &RunReport,
    loss_policy: GatewayLossPolicy,
    limit: usize,
) -> Result<(Value, Vec<GatewayLoss>), GatewayProjectionError> {
    let mut losses = Vec::new();
    let mut steps = Vec::new();
    let mut remaining = limit;
    for step in report.steps() {
        let (step, step_losses) = project_step_record(step, loss_policy, remaining)?;
        remaining -= projected_size(&step, remaining)?;
        remaining -= projected_size(&step_losses, remaining)?;
        steps.push(step);
        losses.extend(step_losses);
    }
    let transitions = to_value(report.model_transitions(), "model transitions", remaining)?;
    let mut projection = json!({
        "executed_descriptor": report.executed_descriptor(),
        "executed_route": report.executed_route(),
        "usage": report.total_usage(),
        "budget": report.budget(),
    });
    projection["steps"] = Value::Array(steps);
    projection["model_transitions"] = transitions;
    let provider_deferred = report.provider_deferred();
    if !provider_deferred.is_empty() {
        record_loss(
            loss_policy,
            &mut losses,
            "provider_deferred_omitted",
            "report.provider_deferred",
        )?;
        let total = provider_deferred.len();
        let resolved = provider_deferred
            .iter()
            .filter(|item| item.is_resolved())
            .count();
        projection["provider_deferred"] =
            json!({"total": total, "resolved": resolved, "pending": total - resolved});
    }
    Ok((projection, losses))
}

fn field(key: &str, value: Value) -> Value {
    Value::Object(Map::from_iter([(key.to_owned(), value)]))
}

fn object_with_value(first: &str, value: Value, second: &str, other: Value) -> Value {
    Value::Object(Map::from_iter([
        (first.to_owned(), value),
        (second.to_owned(), other),
    ]))
}

fn positioned(step: u32, ordinal: usize, key: &str, value: Value) -> Value {
    Value::Object(Map::from_iter([
        ("step".to_owned(), step.into()),
        ("ordinal".to_owned(), ordinal.into()),
        (key.to_owned(), value),
    ]))
}

fn loss_event(
    policy: GatewayLossPolicy,
    code: &'static str,
    path: impl Into<String>,
    kind: &'static str,
    data: Value,
    terminal: bool,
) -> Result<GatewayEvent, GatewayProjectionError> {
    let path = path.into();
    match policy {
        GatewayLossPolicy::Reject => Err(GatewayProjectionError::LossRejected { code, path }),
        GatewayLossPolicy::Report => Ok(GatewayEvent::with_losses(
            kind,
            data,
            vec![GatewayLoss::new(code, path)],
            terminal,
        )),
    }
}

fn record_loss(
    policy: GatewayLossPolicy,
    losses: &mut Vec<GatewayLoss>,
    code: &'static str,
    path: impl Into<String>,
) -> Result<(), GatewayProjectionError> {
    let path = path.into();
    match policy {
        GatewayLossPolicy::Reject => Err(GatewayProjectionError::LossRejected { code, path }),
        GatewayLossPolicy::Report => {
            losses.push(GatewayLoss::new(code, path));
            Ok(())
        }
    }
}

fn to_value<T>(
    value: &T,
    context: &'static str,
    limit: usize,
) -> Result<Value, GatewayProjectionError>
where
    T: Serialize + ?Sized,
{
    projected_size(value, limit)?;
    serde_json::to_value(value)
        .map_err(|source| GatewayProjectionError::Serialization { context, source })
}

fn projected_size(
    value: &(impl Serialize + ?Sized),
    limit: usize,
) -> Result<usize, GatewayProjectionError> {
    json_size(value, limit).map_err(GatewayProjectionError::ResponseLimit)
}

fn public_error(error: &siumai_core::Error) -> Value {
    json!({
        "kind": format!("{:?}", error.kind()),
        "message": error.message(),
    })
}

#[cfg(test)]
mod tests {
    use siumai_core::{
        AssistantHistoryOmissionKind, LanguageCompletionReason, LanguageTermination, ModelId,
        OpaqueProviderItem, ProtocolId, ProviderId, ProviderProvenance, ProviderScope,
        ReplayDomain, ReplayDomainId,
    };
    use siumai_runtime::RunStopReport;

    use super::*;

    fn test_provenance() -> ProviderProvenance {
        let scope = ProviderScope::new(ProviderId::new("test").unwrap())
            .with_protocol(ProtocolId::new("test").unwrap())
            .with_replay_domain(ReplayDomain::custom(
                ReplayDomainId::new("gateway-test").unwrap(),
            ));
        ProviderProvenance::from_scope(&scope, ModelId::new("test-model").unwrap()).unwrap()
    }

    #[test]
    fn text_delta_projects_to_stable_typed_json() {
        let event = GatewayEvent::from_language(
            LanguageStreamEvent::TextDelta {
                id: "text-1".to_string(),
                delta: "hello".to_string(),
            },
            &GatewayPolicy::default(),
        )
        .unwrap();

        assert_eq!(event.kind(), "model.text.delta");
        assert_eq!(event.data()["id"], "text-1");
        assert_eq!(event.data()["delta"], "hello");
        assert!(!event.is_terminal());
    }

    #[test]
    fn usage_projection_preserves_snapshot_or_delta_semantics() {
        let event = GatewayEvent::from_language(
            LanguageStreamEvent::Usage(siumai_core::UsageUpdate::delta(
                Usage::default().with_output_tokens(2_u64),
            )),
            &GatewayPolicy::default(),
        )
        .unwrap();

        assert_eq!(event.kind(), "model.usage");
        assert_eq!(event.data()["usage"]["kind"], "Delta");
        assert_eq!(event.data()["usage"]["usage"]["output_tokens"], 2);
    }

    #[test]
    fn provider_deferred_stream_projection_exposes_only_pending_count() {
        let state = OpaqueProviderItem::new(
            test_provenance(),
            "provider.deferred",
            json!({ "secret": "stream-payload-never-export" }),
        )
        .unwrap();
        let event = GatewayEvent::from_language(
            LanguageStreamEvent::ProviderDeferred {
                id: "stream-correlation-never-export".to_string(),
                state,
            },
            &GatewayPolicy::default(),
        )
        .unwrap();
        let serialized = serde_json::to_string(&event).unwrap();

        assert_eq!(event.kind(), "model.projection.loss");
        assert_eq!(event.losses()[0].code(), "provider_deferred_omitted");
        assert_eq!(
            event.data(),
            &json!({ "provider_deferred": { "pending": 1 } })
        );
        assert!(!serialized.contains("stream-correlation-never-export"));
        assert!(!serialized.contains("stream-payload-never-export"));
    }

    #[test]
    fn awaiting_provider_settlement_exposes_only_the_count() {
        let event = GatewayEvent::from_run(
            RunEvent::Terminal {
                status: RunStatus::Stopped,
                reason: Some(Box::new(RunStopReason::AwaitingProvider { pending: 1 })),
            },
            &GatewayPolicy::default(),
        )
        .unwrap();
        assert!(event.is_terminal());
        assert_eq!(event.kind(), "run.stopped");
        assert_eq!(event.data()["reason"]["AwaitingProvider"]["pending"], 1);
    }

    #[test]
    fn failed_terminal_projects_only_bounded_partial_output() {
        let partial = siumai_core::PartialLanguageOutput::new(
            vec![siumai_core::PartialLanguageOutputPart::Text {
                text: "visible partial".to_string(),
            }],
            Usage::default()
                .with_output_tokens(2_u64)
                .with_provider_value("private", "never-export"),
        )
        .unwrap();
        let event = GatewayEvent::from_language(
            LanguageStreamEvent::Terminal(StreamTerminal::Failed {
                error: siumai_core::Error::new(
                    siumai_core::ErrorKind::Provider,
                    "generation failed",
                ),
                partial: Some(partial),
            }),
            &GatewayPolicy::default(),
        )
        .unwrap();
        let serialized = serde_json::to_string(&event).unwrap();

        assert_eq!(event.kind(), "model.failed");
        assert!(event.data().get("response").is_none());
        assert_eq!(
            event.data()["partial"]["content"][0]["Text"]["text"],
            "visible partial"
        );
        assert!(!serialized.contains("never-export"));
    }

    #[test]
    fn timed_out_run_projects_bounded_partial_output() {
        let partial = siumai_core::PartialLanguageOutput::new(
            vec![siumai_core::PartialLanguageOutputPart::Text {
                text: "visible timeout partial".to_string(),
            }],
            Usage::default().with_output_tokens(2_u64),
        )
        .unwrap();
        let event = GatewayEvent::from_run_outcome(
            RunOutcome::<String>::Stopped(RunStopReport {
                reason: RunStopReason::TimedOut {
                    kind: siumai_runtime::RunTimeoutKind::InterChunk,
                    partial: Some(Box::new(partial)),
                },
                report: RunReport::default(),
            }),
            &GatewayPolicy::default(),
        )
        .unwrap();

        assert_eq!(event.kind(), "run.timed-out");
        assert_eq!(
            event.data()["partial"]["content"][0]["Text"]["text"],
            "visible timeout partial"
        );
        assert_eq!(event.data()["kind"], "InterChunk");
    }

    #[test]
    fn provider_opaque_response_data_is_reported_and_omitted() {
        let item = OpaqueProviderItem::new(
            test_provenance(),
            "encrypted_state",
            json!({ "secret": "never-export" }),
        )
        .unwrap();
        let response = LanguageResponse::new(
            LanguageTermination::Completed(LanguageCompletionReason::Stop),
            vec![ContentPart::ProviderOpaque(item)],
            Usage::default(),
        )
        .unwrap();

        let event = GatewayEvent::from_language_response(response, &GatewayPolicy::default())
            .expect("report policy should preserve the portable response");
        let serialized = serde_json::to_string(&event).unwrap();

        assert_eq!(event.losses()[0].code(), "provider_opaque_omitted");
        assert_eq!(event.data()["response"]["termination"]["Completed"], "Stop");
        assert!(!serialized.contains("never-export"));
    }

    #[test]
    fn strict_loss_policy_rejects_provider_opaque_response_data() {
        let item = OpaqueProviderItem::new(
            test_provenance(),
            "encrypted_state",
            json!({ "secret": true }),
        )
        .unwrap();
        let response = LanguageResponse::new(
            LanguageTermination::Completed(LanguageCompletionReason::Stop),
            vec![ContentPart::ProviderOpaque(item)],
            Usage::default(),
        )
        .unwrap();
        let policy = GatewayPolicy::default().with_loss_policy(GatewayLossPolicy::Reject);

        assert!(matches!(
            GatewayEvent::from_language_response(response, &policy),
            Err(GatewayProjectionError::LossRejected { .. })
        ));
    }

    #[tokio::test]
    async fn step_projection_preserves_assistant_history_omissions() {
        let response = LanguageResponse::completed(
            vec![ContentPart::Refusal {
                reason: Some("policy".to_owned()),
            }],
            LanguageCompletionReason::Refusal,
            Usage::default(),
        )
        .unwrap();
        let model = siumai_core::testing::MockLanguageModel::new().with_response(response);
        let outcome = siumai_runtime::generate_text(model)
            .prompt("Hello")
            .await
            .unwrap();
        let (projection, losses) = project_step_record(
            &outcome.report().steps()[0],
            GatewayLossPolicy::Report,
            crate::DEFAULT_JSON_RESPONSE_LIMIT_BYTES,
        )
        .unwrap();
        assert!(losses.is_empty());
        assert_eq!(
            projection["assistant_history_omissions"][0]["kind"],
            serde_json::to_value(AssistantHistoryOmissionKind::Refusal).unwrap()
        );
        assert_eq!(
            projection["assistant_history_omissions"][0]["content_index"],
            0
        );
    }

    #[test]
    fn lifecycle_stream_events_reject_oversized_ids_against_sse_limit() {
        let policy = GatewayPolicy::default().with_limits(
            crate::GatewayLimits::new(
                crate::MIN_SERVER_RESPONSE_LIMIT_BYTES,
                crate::MIN_SERVER_RESPONSE_LIMIT_BYTES,
                crate::MIN_SERVER_RESPONSE_LIMIT_BYTES,
                crate::MIN_SERVER_RESPONSE_LIMIT_BYTES,
            )
            .unwrap(),
        );
        let oversized = "x".repeat(crate::MIN_SERVER_RESPONSE_LIMIT_BYTES + 1);
        for event in [
            LanguageStreamEvent::Started {
                id: Some(oversized.clone()),
                model: None,
            },
            LanguageStreamEvent::TextStart { id: oversized },
        ] {
            assert!(matches!(
                GatewayEvent::from_language(event, &policy),
                Err(GatewayProjectionError::ResponseLimit(_))
            ));
        }
    }
}
