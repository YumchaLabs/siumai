use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use futures::StreamExt;
use serde::Serialize;
use serde_json::{Value, json};
use siumai_core::stream::established_stream;
use siumai_core::{
    CallOptions, Cancellation, ContentPart, Error, ErrorKind, LanguageCompletionReason,
    LanguageModel, LanguageRequest, LanguageResponse, LanguageStream, LanguageStreamEvent, Message,
    MessageRole, Model, ModelDescriptor, ModelFamily, ModelId, OpaqueProviderItem,
    PartialLanguageOutput, PartialLanguageOutputPart, ProtocolId, ProviderId, ProviderProvenance,
    ReplayDomain, ReplayDomainId, StreamTerminal, ToolAnnotationTarget, ToolCall, ToolOutcome,
    ToolSpec, TypedProviderAnnotation, Usage, UsageUpdate, UsageValue,
};
use siumai_runtime::tool::{
    ApprovalDecider, ApprovalDecision, ApprovalDecisionError, ApprovalDecisionFuture,
    ApprovalPolicy, ApprovalPolicyFingerprint, ApprovalRequest, EffectCertainty, ToolArgumentError,
    ToolBinding, ToolConcurrency, ToolEffect, ToolExecutionError, ToolSet,
};
use siumai_runtime::{
    Agent, AgentBuilder, BudgetError, BudgetKind, IndeterminateEffect, InvalidArgumentsPolicy,
    RunBudget, RunEvent, RunOutcome, RunReport, RunStatus, RunStopReason, RunTimeoutKind,
    RunTimeouts, ToolOutcomeAction, ToolOutcomePolicy,
};

struct ScriptStep {
    handshake_delay: Duration,
    handshake_error: bool,
    stream_route: Option<siumai_core::RouteId>,
    events: Vec<(Duration, LanguageStreamEvent)>,
}

impl ScriptStep {
    fn immediate(events: Vec<LanguageStreamEvent>) -> Self {
        Self {
            handshake_delay: Duration::ZERO,
            handshake_error: false,
            stream_route: None,
            events: events
                .into_iter()
                .map(|event| (Duration::ZERO, event))
                .collect(),
        }
    }

    fn delayed(events: Vec<(Duration, LanguageStreamEvent)>) -> Self {
        Self {
            handshake_delay: Duration::ZERO,
            handshake_error: false,
            stream_route: None,
            events,
        }
    }

    fn handshake_error() -> Self {
        Self {
            handshake_delay: Duration::ZERO,
            handshake_error: true,
            stream_route: None,
            events: Vec::new(),
        }
    }
}

struct ScriptedModel {
    descriptor: ModelDescriptor,
    scripts: Mutex<VecDeque<ScriptStep>>,
    requests: Mutex<Vec<LanguageRequest>>,
    call_options: Mutex<Vec<CallOptions>>,
    generate_calls: AtomicUsize,
    stream_calls: AtomicUsize,
}

impl ScriptedModel {
    fn new(scripts: impl IntoIterator<Item = ScriptStep>) -> Arc<Self> {
        Arc::new(Self {
            descriptor: ModelDescriptor::new(
                ProviderId::new("scripted").expect("valid provider"),
                ModelId::new("run-model").expect("valid model"),
                ModelFamily::Language,
            ),
            scripts: Mutex::new(scripts.into_iter().collect()),
            requests: Mutex::new(Vec::new()),
            call_options: Mutex::new(Vec::new()),
            generate_calls: AtomicUsize::new(0),
            stream_calls: AtomicUsize::new(0),
        })
    }

    async fn submit(
        &self,
        request: LanguageRequest,
        options: CallOptions,
    ) -> Result<ScriptStep, Error> {
        self.requests.lock().unwrap().push(request);
        self.call_options.lock().unwrap().push(options);
        let script = self
            .scripts
            .lock()
            .unwrap()
            .pop_front()
            .ok_or_else(|| Error::new(ErrorKind::Internal, "missing scripted model step"))?;
        if !script.handshake_delay.is_zero() {
            tokio::time::sleep(script.handshake_delay).await;
        }
        if script.handshake_error {
            return Err(Error::new(
                ErrorKind::Transport,
                "scripted handshake failed",
            ));
        }
        Ok(script)
    }

    fn requests(&self) -> Vec<LanguageRequest> {
        self.requests.lock().expect("request lock").clone()
    }

    fn call_options(&self) -> Vec<CallOptions> {
        self.call_options.lock().expect("options lock").clone()
    }
}

impl Model for ScriptedModel {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }
}

#[async_trait]
impl LanguageModel for ScriptedModel {
    fn supports_tool_suppression(&self) -> bool {
        true
    }

    async fn generate(
        &self,
        request: LanguageRequest,
        options: CallOptions,
    ) -> Result<LanguageResponse, Error> {
        self.generate_calls.fetch_add(1, Ordering::SeqCst);
        let script = self.submit(request, options).await?;
        let Some((_, LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }))) =
            script.events.into_iter().last()
        else {
            return Err(Error::new(
                ErrorKind::Internal,
                "expected a scripted completed response",
            ));
        };
        Ok(*response)
    }

    async fn stream(
        &self,
        request: LanguageRequest,
        options: CallOptions,
    ) -> Result<LanguageStream, Error> {
        self.stream_calls.fetch_add(1, Ordering::SeqCst);
        let cancellation = options.cancellation().clone();
        let script = self.submit(request, options).await?;
        let stream_route = script.stream_route;
        let stream = established_stream(cancellation, move |_| {
            async_stream::stream! {
                for (delay, event) in script.events {
                    if !delay.is_zero() {
                        tokio::time::sleep(delay).await;
                    }
                    yield Ok(event);
                }
            }
        });
        Ok(if let Some(route) = stream_route {
            stream.ensure_execution_identity(self.descriptor.clone(), Some(route))
        } else {
            stream
        })
    }
}

fn user_request() -> LanguageRequest {
    LanguageRequest::new(vec![Message::text(MessageRole::User, "hello")])
}

fn tool_spec(name: &str) -> ToolSpec {
    ToolSpec::new(
        name,
        Some(format!("{name} tool")),
        json!({ "type": "object" }),
    )
    .expect("valid tool spec")
}

#[derive(Serialize)]
#[serde(transparent)]
struct TestToolAnnotation(Value);

impl TypedProviderAnnotation for TestToolAnnotation {
    type Target = ToolAnnotationTarget;

    const NAMESPACE: &'static str = "test-provider";
    const API_MODE: Option<&'static str> = Some("messages");
}

fn provider_visible_tool_spec(name: &str) -> ToolSpec {
    ToolSpec::new(
        name,
        Some("provider-visible search".to_string()),
        json!({ "type": "object" }),
    )
    .expect("valid provider-visible tool spec")
    .with_provider_annotation(&TestToolAnnotation(json!({
        "type": "hosted_search",
        "maxUses": 4
    })))
    .expect("valid provider-visible tool annotation")
}

fn provider_deferred_item() -> OpaqueProviderItem {
    let descriptor = ModelDescriptor::new(
        ProviderId::new("deferred-test").expect("valid provider"),
        ModelId::new("deferred-model").expect("valid model"),
        ModelFamily::Language,
    )
    .with_protocol(ProtocolId::new("native-orchestration").expect("valid protocol"))
    .with_replay_domain(ReplayDomain::custom(
        ReplayDomainId::new("run-deferred-test").expect("valid replay domain"),
    ));
    OpaqueProviderItem::new(
        ProviderProvenance::from_scope(descriptor.scope(), descriptor.model().clone())
            .expect("valid provenance"),
        "provider.deferred",
        json!({ "status": "queued" }),
    )
    .expect("valid provider-deferred item")
}

fn local_call(id: &str, name: &str, arguments: Value) -> ToolCall {
    ToolCall::local(id, name, arguments).expect("valid tool call")
}

fn tool_response(calls: Vec<ToolCall>) -> LanguageResponse {
    LanguageResponse::completed(
        calls.into_iter().map(ContentPart::ToolCall).collect(),
        LanguageCompletionReason::ToolCalls,
        Usage::default(),
    )
    .expect("valid tool response")
}

fn final_response(text: &str) -> LanguageResponse {
    LanguageResponse::completed(
        vec![ContentPart::Text {
            text: text.to_string(),
        }],
        LanguageCompletionReason::Stop,
        Usage::default(),
    )
    .expect("valid final response")
}

fn partial_output(text: &str, tokens: u64) -> PartialLanguageOutput {
    PartialLanguageOutput::new(
        vec![PartialLanguageOutputPart::Text {
            text: text.to_string(),
        }],
        Usage::default().with_total_tokens(tokens),
    )
    .expect("valid partial output")
}

fn terminal_step(response: LanguageResponse) -> ScriptStep {
    ScriptStep::immediate(vec![LanguageStreamEvent::Terminal(
        StreamTerminal::Completed {
            response: Box::new(response),
        },
    )])
}

fn executable_binding(
    name: &str,
    execute: impl Fn(siumai_runtime::tool::ToolExecutionRequest) -> ToolFuture + Send + Sync + 'static,
) -> ToolBinding {
    ToolBinding::from_fn(tool_spec(name), "v1", |_| Ok(()), execute)
        .expect("valid binding")
        .with_approval_policy(ApprovalPolicy::NotRequired)
}

type ToolFuture = std::pin::Pin<
    Box<
        dyn std::future::Future<
                Output = Result<ToolOutcome, siumai_runtime::tool::ToolExecutionError>,
            > + Send,
    >,
>;

struct StaticApprovalDecider {
    fingerprint: ApprovalPolicyFingerprint,
    decision: Result<ApprovalDecision, ApprovalDecisionError>,
    calls: Arc<AtomicUsize>,
}

impl StaticApprovalDecider {
    fn new(decision: ApprovalDecision, calls: Arc<AtomicUsize>) -> Arc<Self> {
        Arc::new(Self {
            fingerprint: ApprovalPolicyFingerprint::new("test.approval-policy.v1")
                .expect("valid fingerprint"),
            decision: Ok(decision),
            calls,
        })
    }

    fn failing(error: ApprovalDecisionError, calls: Arc<AtomicUsize>) -> Arc<Self> {
        Arc::new(Self {
            fingerprint: ApprovalPolicyFingerprint::new("test.approval-policy.v1")
                .expect("valid fingerprint"),
            decision: Err(error),
            calls,
        })
    }
}

impl ApprovalDecider for StaticApprovalDecider {
    fn decide<'a>(&'a self, _request: &'a ApprovalRequest) -> ApprovalDecisionFuture<'a> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        let decision = self.decision.clone();
        Box::pin(async move { decision })
    }

    fn fingerprint(&self) -> &ApprovalPolicyFingerprint {
        &self.fingerprint
    }
}

struct PendingApprovalDecider {
    fingerprint: ApprovalPolicyFingerprint,
    cancel_on_decide: Option<Cancellation>,
}

impl PendingApprovalDecider {
    fn new(cancel_on_decide: Option<Cancellation>) -> Arc<Self> {
        Arc::new(Self {
            fingerprint: ApprovalPolicyFingerprint::new("test.pending-approval-policy.v1")
                .expect("valid fingerprint"),
            cancel_on_decide,
        })
    }
}

impl ApprovalDecider for PendingApprovalDecider {
    fn decide<'a>(&'a self, _request: &'a ApprovalRequest) -> ApprovalDecisionFuture<'a> {
        if let Some(cancellation) = &self.cancel_on_decide {
            cancellation.cancel();
        }
        Box::pin(std::future::pending())
    }

    fn fingerprint(&self) -> &ApprovalPolicyFingerprint {
        &self.fingerprint
    }
}

fn boxed_tool_future<F>(future: F) -> ToolFuture
where
    F: std::future::Future<Output = Result<ToolOutcome, siumai_runtime::tool::ToolExecutionError>>
        + Send
        + 'static,
{
    Box::pin(future)
}

fn agent(model: Arc<ScriptedModel>, tools: ToolSet) -> AgentBuilder {
    Agent::builder(model).tool_set(tools)
}

#[tokio::test]
async fn unauthorized_stream_identity_fails_at_establishment() {
    let mut step = terminal_step(final_response("must not be streamed"));
    step.stream_route = Some(siumai_core::RouteId::new("other").unwrap());
    let model = ScriptedModel::new([step]);
    let error = Agent::builder(model)
        .allowed_route(siumai_core::RouteId::new("allowed").unwrap())
        .build()
        .unwrap()
        .stream(user_request())
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Configuration);
}

#[tokio::test]
async fn streamed_text_and_structured_terminals_cannot_change_to_an_unauthorized_route() {
    async fn assert_blocked<T: Send + 'static>(mut stream: siumai_runtime::RunStream<T>) {
        while let Some(event) = stream.next_event().await {
            match event {
                Ok(
                    RunEvent::TextDelta { .. }
                    | RunEvent::OutputValidated { .. }
                    | RunEvent::StepFinished { .. },
                ) => panic!("unauthorized output was published"),
                Ok(_) => {}
                Err(error) => assert_eq!(error.kind(), ErrorKind::Configuration),
            }
        }
        assert_eq!(
            stream.finish().await.err().unwrap().kind(),
            ErrorKind::Configuration
        );
    }
    let builder = || {
        let allowed = siumai_core::RouteId::new("allowed").unwrap();
        let actual = siumai_core::RouteId::new("other").unwrap();
        let model = ScriptedModel::new([]);
        let response = final_response(r#"{"secret":true}"#)
            .with_execution_identity(model.descriptor().clone(), Some(actual));
        model
            .scripts
            .lock()
            .unwrap()
            .push_back(terminal_step(response));
        Agent::builder(model).allowed_route(allowed)
    };
    assert_blocked(
        builder()
            .build()
            .unwrap()
            .stream(user_request())
            .await
            .unwrap(),
    )
    .await;
    assert_blocked(
        builder()
            .output(siumai_runtime::Output::json())
            .build()
            .unwrap()
            .stream(user_request())
            .await
            .unwrap(),
    )
    .await;
}

#[tokio::test]
async fn guarded_interruption_and_cleared_terminal_never_restore_observed_text() {
    use siumai_core::middleware::{GuardrailDecision, GuardrailMiddleware, wrap_language_model};

    for interruption in ["timeout", "caller cancellation", "failed terminal"] {
        let mut events = vec![
            (
                Duration::ZERO,
                LanguageStreamEvent::Usage(UsageUpdate::snapshot(
                    Usage::default().with_input_tokens(3),
                )),
            ),
            (
                Duration::ZERO,
                LanguageStreamEvent::TextStart { id: "text".into() },
            ),
            (
                Duration::ZERO,
                LanguageStreamEvent::TextDelta {
                    id: "text".into(),
                    delta: "private".into(),
                },
            ),
        ];
        let mut error = Error::new(ErrorKind::Provider, "provider failure");
        let partial = if interruption == "failed terminal" {
            error = error.with_partial(
                PartialLanguageOutput::new(Vec::new(), Usage::default().with_cache_read_tokens(2))
                    .unwrap(),
            );
            Some(partial_output("private", 7))
        } else {
            None
        };
        let delay = if interruption == "failed terminal" {
            Duration::ZERO
        } else {
            Duration::from_secs(60)
        };
        events.push((
            delay,
            LanguageStreamEvent::Terminal(StreamTerminal::Failed { error, partial }),
        ));
        let model = ScriptedModel::new([ScriptStep::delayed(events)]);
        let guarded = wrap_language_model(model).layer(
            GuardrailMiddleware::builder()
                .after_stream_text(|_, _| GuardrailDecision::Reject {
                    reason: "private policy".into(),
                })
                .build(),
        );
        let cancellation = Cancellation::new();
        let budget = budget_with_timeouts(
            Duration::MAX,
            Duration::MAX,
            Duration::MAX,
            Duration::from_millis(100),
            Duration::MAX,
        );
        let mut stream = Agent::builder(guarded)
            .budget(budget)
            .build()
            .unwrap()
            .stream(user_request())
            .cancellation(cancellation.clone())
            .await
            .unwrap();
        while let Some(event) = stream.next_event().await {
            if interruption == "caller cancellation"
                && matches!(event, Ok(RunEvent::TextDelta { .. }))
            {
                cancellation.cancel();
            }
        }
        let partial = match stream.finish().await {
            Ok(RunOutcome::Stopped(stopped)) if interruption == "timeout" => {
                let RunStopReason::TimedOut {
                    kind: RunTimeoutKind::InterChunk,
                    partial: Some(partial),
                } = stopped.reason
                else {
                    panic!("expected an inter-chunk timeout with usage");
                };
                *partial
            }
            Err(error) => {
                assert_eq!(
                    error.kind(),
                    if interruption == "caller cancellation" {
                        ErrorKind::Cancelled
                    } else {
                        ErrorKind::Provider
                    }
                );
                error.partial().unwrap().clone()
            }
            _ => panic!("expected interrupted stream"),
        };
        assert!(partial.content().is_empty(), "{interruption}");
        assert_eq!(partial.usage().input_tokens, UsageValue::Known(3));
        if interruption == "failed terminal" {
            assert_eq!(partial.usage().total_tokens, UsageValue::Known(7));
            assert_eq!(partial.usage().cache_read_tokens, UsageValue::Known(2));
        }
    }
}

#[tokio::test]
async fn rejected_terminal_without_usage_does_not_restore_guarded_deltas() {
    use siumai_core::middleware::{GuardrailDecision, GuardrailMiddleware, wrap_language_model};

    let model = ScriptedModel::new([ScriptStep::immediate(vec![
        LanguageStreamEvent::TextStart { id: "text".into() },
        LanguageStreamEvent::TextDelta {
            id: "text".into(),
            delta: "private".into(),
        },
        LanguageStreamEvent::Terminal(StreamTerminal::Completed {
            response: Box::new(final_response("private")),
        }),
    ])]);
    let guarded = wrap_language_model(model).layer(
        GuardrailMiddleware::builder()
            .after_response(|_, _| GuardrailDecision::Reject {
                reason: "private policy".into(),
            })
            .build(),
    );
    let error = Agent::new(guarded)
        .stream(user_request())
        .await
        .unwrap()
        .finish()
        .await
        .unwrap_err();
    assert!(error.partial().is_none());
}

#[tokio::test]
async fn approval_resume_neither_repeats_step_text_nor_dispatches_a_duplicate_id() {
    let executions = Arc::new(AtomicUsize::new(0));
    let binding = ToolBinding::from_fn(tool_spec("verify"), "v1", |_| Ok(()), {
        let executions = executions.clone();
        move |_| {
            let executions = executions.clone();
            async move {
                executions.fetch_add(1, Ordering::SeqCst);
                Ok(ToolOutcome::Success { value: Value::Null })
            }
        }
    })
    .unwrap();
    let call = local_call("unique", "verify", json!({}));
    let response = LanguageResponse::completed(
        vec![
            ContentPart::text("checking"),
            ContentPart::ToolCall(call.clone()),
        ],
        LanguageCompletionReason::ToolCalls,
        Usage::default(),
    )
    .unwrap();
    let model = ScriptedModel::new([
        terminal_step(response),
        terminal_step(tool_response(vec![call])),
    ]);
    let mut stream = agent(model.clone(), ToolSet::from_bindings([binding]).unwrap())
        .build()
        .unwrap()
        .stream(user_request())
        .await
        .unwrap();
    let text = stream
        .text_stream()
        .collect::<Vec<_>>()
        .await
        .into_iter()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    assert_eq!(text.concat(), "checking");
    let RunOutcome::Suspended(suspension) = stream.finish().await.unwrap() else {
        panic!("approval must suspend");
    };
    assert_eq!(executions.load(Ordering::SeqCst), 0);
    let mut resumed = suspension
        .resume_stream([("unique", ApprovalDecision::Approve)])
        .unwrap();
    let replayed = resumed.text_stream().collect::<Vec<_>>().await;
    assert_eq!(
        replayed.len(),
        1,
        "only the terminal error should be returned"
    );
    assert_eq!(
        replayed[0].as_ref().unwrap_err().kind(),
        ErrorKind::ProtocolViolation
    );
    assert_eq!(
        resumed.finish().await.unwrap_err().kind(),
        ErrorKind::ProtocolViolation
    );
    assert_eq!(executions.load(Ordering::SeqCst), 1);
    assert_eq!(model.requests().len(), 2);
}

#[tokio::test]
async fn dropping_the_smoother_preserves_a_partially_yielded_utf8_delta() {
    let model = ScriptedModel::new([terminal_step(final_response("é🙂tail"))]);
    let mut run = Agent::new(model).stream(user_request()).await.unwrap();
    {
        let mut smooth =
            std::pin::pin!(run.smooth_text_stream(siumai_runtime::SmoothStreamOptions::char()));
        assert_eq!(smooth.next().await.unwrap().unwrap(), "é");
    }
    let tail = run
        .text_stream()
        .collect::<Vec<_>>()
        .await
        .into_iter()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    assert_eq!(tail.concat(), "🙂tail");
    assert_eq!(
        run.finish().await.unwrap().into_completed().unwrap().text,
        "é🙂tail"
    );
}

#[tokio::test]
async fn unrepresentable_local_timeouts_do_not_expire_before_model_or_tool() {
    let binding = executable_binding("verify", |_| {
        boxed_tool_future(async { Ok(ToolOutcome::Success { value: Value::Null }) })
    });
    let model = ScriptedModel::new([
        terminal_step(tool_response(vec![local_call(
            "unique",
            "verify",
            json!({}),
        )])),
        terminal_step(final_response("ready")),
    ]);
    let budget = budget_with_timeouts(
        Duration::MAX,
        Duration::MAX,
        Duration::MAX,
        Duration::MAX,
        Duration::MAX,
    );
    let outcome = agent(model, ToolSet::from_bindings([binding]).unwrap())
        .budget(budget)
        .build()
        .unwrap()
        .stream(user_request())
        .await
        .unwrap()
        .finish()
        .await
        .unwrap();
    assert_eq!(outcome.into_completed().unwrap().text, "ready");
}

async fn collect_run(
    builder: AgentBuilder,
    request: LanguageRequest,
) -> (Vec<&'static str>, Result<RunOutcome<String>, Error>) {
    let mut stream = builder
        .build()
        .unwrap()
        .stream(request)
        .await
        .expect("first stream establishes");
    let mut trace = Vec::new();
    let (status, error_kind) = loop {
        match stream.next().await.expect("one terminal settlement") {
            Ok(RunEvent::Started { .. }) => trace.push("started"),
            Ok(RunEvent::StepStarted { .. }) => trace.push("step_started"),
            Ok(RunEvent::ToolPrepared { .. }) => trace.push("tool_prepared"),
            Ok(RunEvent::ToolCompleted { .. }) => trace.push("tool_completed"),
            Ok(RunEvent::StepFinished { .. }) => trace.push("step_finished"),
            Ok(RunEvent::Terminal { status, .. }) => break (Some(status), None),
            Err(error) => break (None, Some(error.kind())),
            Ok(_) => {}
        }
    };
    trace.push("terminal");
    assert!(
        stream.next().await.is_none(),
        "the terminal item closes the stream"
    );
    let outcome = stream.finish().await;
    assert_eq!(outcome.as_ref().ok().map(RunOutcome::status), status);
    assert_eq!(outcome.as_ref().err().map(Error::kind), error_kind);
    (trace, outcome)
}

async fn collect_outcome(
    builder: AgentBuilder,
    request: LanguageRequest,
) -> (Vec<&'static str>, RunOutcome<String>) {
    let (trace, result) = collect_run(builder, request).await;
    (trace, result.unwrap())
}

fn completed_report(outcome: &RunOutcome<String>) -> &RunReport {
    assert_eq!(outcome.status(), RunStatus::Completed);
    outcome.report()
}

fn stop_reason(outcome: &RunOutcome<String>) -> &RunStopReason {
    let RunOutcome::Stopped(stopped) = outcome else {
        panic!("expected a stopped run");
    };
    &stopped.reason
}

#[tokio::test]
async fn generation_and_streaming_share_the_same_settled_run() {
    fn scripts() -> Vec<ScriptStep> {
        vec![
            terminal_step(tool_response(vec![local_call(
                "call_1",
                "lookup",
                json!({ "key": "rust" }),
            )])),
            terminal_step(final_response("done")),
        ]
    }
    fn request_with_untrusted_catalog() -> LanguageRequest {
        let mut request = user_request();
        request.tools.push(tool_spec("client-only"));
        request
    }
    let tools = ToolSet::from_bindings([executable_binding("lookup", |_| {
        boxed_tool_future(async {
            Ok(ToolOutcome::Success {
                value: json!({ "answer": 42 }),
            })
        })
    })])
    .expect("unique tool");

    let stream_model = ScriptedModel::new(scripts());
    let stream_loop = agent(stream_model.clone(), tools.clone());
    let (trace, stream_terminal) =
        collect_outcome(stream_loop, request_with_untrusted_catalog()).await;

    let run_model = ScriptedModel::new(scripts());
    let run_loop = agent(run_model.clone(), tools);
    let run_terminal = run_loop
        .build()
        .unwrap()
        .generate(request_with_untrusted_catalog())
        .await
        .expect("run succeeds");

    assert_eq!(
        trace,
        vec![
            "started",
            "step_started",
            "tool_prepared",
            "tool_completed",
            "step_finished",
            "step_started",
            "step_finished",
            "terminal",
        ]
    );
    let stream_report = completed_report(&stream_terminal);
    let run_report = completed_report(&run_terminal);
    assert_eq!(
        stream_report.executed_descriptor(),
        run_report.executed_descriptor()
    );
    assert_eq!(stream_report.messages(), run_report.messages());
    assert_eq!(stream_report.steps(), run_report.steps());
    assert_eq!(stream_report.total_usage(), run_report.total_usage());
    assert_eq!(stream_report.budget(), run_report.budget());
    assert_eq!(stream_report.steps().len(), run_report.steps().len());
    assert_eq!(stream_model.stream_calls.load(Ordering::SeqCst), 2);
    assert_eq!(run_model.stream_calls.load(Ordering::SeqCst), 0);
    assert_eq!(stream_model.generate_calls.load(Ordering::SeqCst), 0);
    assert_eq!(run_model.generate_calls.load(Ordering::SeqCst), 2);

    let requests = run_model.requests();
    assert_eq!(requests.len(), 2);
    for request in &requests {
        assert_eq!(
            request.tools.iter().map(ToolSpec::name).collect::<Vec<_>>(),
            vec!["client-only", "lookup"]
        );
    }
    assert_eq!(
        requests[1]
            .messages
            .iter()
            .map(Message::role)
            .collect::<Vec<_>>(),
        vec![MessageRole::User, MessageRole::Assistant, MessageRole::Tool]
    );
    assert!(requests[1].messages[1].annotations().is_empty());
    assert!(
        requests[1].messages[1]
            .content()
            .iter()
            .all(|part| part.annotations().is_empty())
    );
}

#[tokio::test]
async fn caller_visible_annotated_tool_survives_later_steps_without_gaining_execution() {
    let model = ScriptedModel::new([
        terminal_step(tool_response(vec![local_call(
            "hosted_1",
            "web_search",
            json!({ "query": "rust" }),
        )])),
        terminal_step(final_response("done")),
    ]);
    let hosted = provider_visible_tool_spec("web_search");
    let mut request = user_request();
    request.tools.push(hosted.clone());
    let loop_ = agent(model.clone(), ToolSet::default()).tool_outcome_policy(
        ToolOutcomePolicy::default().with_execution_failed(ToolOutcomeAction::Continue),
    );

    let (_, terminal) = collect_outcome(loop_, request).await;
    let report = completed_report(&terminal);
    assert!(matches!(
        report.steps()[0].tool_results()[0].outcome,
        ToolOutcome::ExecutionFailed { .. }
    ));

    let requests = model.requests();
    assert_eq!(requests.len(), 2);
    for request in requests {
        assert_eq!(request.tools, vec![hosted.clone()]);
        assert!(!request.tools[0].annotations().is_empty());
    }
}

#[tokio::test]
async fn known_usage_is_aggregated_without_losing_the_first_step() {
    let first = LanguageResponse::completed(
        vec![ContentPart::ToolCall(local_call(
            "call_1",
            "lookup",
            json!({}),
        ))],
        LanguageCompletionReason::ToolCalls,
        Usage::default().with_total_tokens(3_u64),
    )
    .unwrap();
    let second = LanguageResponse::completed(
        vec![ContentPart::Text {
            text: "done".to_string(),
        }],
        LanguageCompletionReason::Stop,
        Usage::default().with_total_tokens(5_u64),
    )
    .unwrap();
    let model = ScriptedModel::new(vec![terminal_step(first), terminal_step(second)]);
    let tools = ToolSet::from_bindings([executable_binding("lookup", |_| {
        boxed_tool_future(async { Ok(ToolOutcome::Success { value: Value::Null }) })
    })])
    .unwrap();

    let terminal = agent(model, tools)
        .build()
        .unwrap()
        .generate(user_request())
        .await
        .unwrap();

    assert_eq!(
        completed_report(&terminal).total_usage().total_tokens,
        UsageValue::Known(8)
    );
}

#[tokio::test]
async fn relative_timeout_and_attempt_cap_are_shared_across_model_steps() {
    let model = ScriptedModel::new([
        terminal_step(tool_response(vec![local_call(
            "call_1",
            "lookup",
            json!({}),
        )])),
        terminal_step(final_response("done")),
    ]);
    let tools = ToolSet::from_bindings([executable_binding("lookup", |_| {
        boxed_tool_future(async {
            tokio::time::sleep(Duration::from_millis(30)).await;
            Ok(ToolOutcome::Success { value: Value::Null })
        })
    })])
    .unwrap();
    let loop_ = agent(model.clone(), tools);
    let options = CallOptions::default()
        .with_timeout(Duration::from_secs(1))
        .unwrap()
        .with_max_attempts(2)
        .unwrap();
    tokio::time::sleep(Duration::from_millis(150)).await;
    let invoked_at = Instant::now();

    let terminal = loop_
        .build()
        .unwrap()
        .generate(user_request())
        .call_options(options)
        .await
        .unwrap();
    assert!(matches!(terminal, RunOutcome::Completed(_)));

    let calls = model.call_options();
    assert_eq!(calls.len(), 2);
    assert!(calls.iter().all(|options| options.timeout().is_none()));
    assert!(
        calls
            .iter()
            .all(|options| options.retry().maximum_attempts() == Some(2))
    );
    let deadline = calls[0].deadline().expect("first step deadline");
    assert!(deadline >= invoked_at + Duration::from_millis(925));
    assert_eq!(calls[1].deadline(), Some(deadline));
}

#[tokio::test]
async fn budget_exceeded_terminal_retains_the_observed_usage() {
    let response = LanguageResponse::completed(
        vec![ContentPart::Text {
            text: "over budget".to_string(),
        }],
        LanguageCompletionReason::Stop,
        Usage::default().with_total_tokens(8_u64),
    )
    .expect("valid response");
    let budget = RunBudget::builder()
        .max_known_tokens(Some(4))
        .build()
        .expect("valid budget");
    let model = ScriptedModel::new([terminal_step(response)]);
    let loop_ = agent(model, ToolSet::default()).budget(budget);

    let (_, terminal) = collect_outcome(loop_, user_request()).await;
    assert_eq!(
        stop_reason(&terminal),
        &RunStopReason::Budget(BudgetError::Exceeded {
            kind: BudgetKind::KnownTokens,
            actual: 8,
            maximum: 4,
        })
    );
    assert_eq!(terminal.report().steps().len(), 1);
    assert_eq!(
        terminal.report().total_usage().total_tokens,
        UsageValue::Known(8)
    );
}

#[tokio::test]
async fn completed_step_planning_is_semantically_atomic_on_tool_budget_failure() {
    let response = LanguageResponse::completed(
        vec![
            ContentPart::ToolCall(local_call("call_1", "lookup", json!({ "key": "one" }))),
            ContentPart::ToolCall(local_call("call_2", "lookup", json!({ "key": "two" }))),
        ],
        LanguageCompletionReason::ToolCalls,
        Usage::default().with_total_tokens(7_u64),
    )
    .expect("valid multi-tool response");
    let executions = Arc::new(AtomicUsize::new(0));
    let observed = Arc::clone(&executions);
    let tools = ToolSet::from_bindings([executable_binding("lookup", move |_| {
        let observed = Arc::clone(&observed);
        boxed_tool_future(async move {
            observed.fetch_add(1, Ordering::SeqCst);
            Ok(ToolOutcome::Success { value: Value::Null })
        })
    })])
    .expect("unique tool");
    let budget = RunBudget::builder()
        .max_tool_calls(1)
        .build()
        .expect("valid budget");
    let model = ScriptedModel::new([terminal_step(response)]);
    let loop_ = agent(model, tools).budget(budget);

    let (trace, terminal) = collect_outcome(loop_, user_request()).await;
    assert_eq!(
        stop_reason(&terminal),
        &RunStopReason::Budget(BudgetError::Exceeded {
            kind: BudgetKind::ToolCalls,
            actual: 2,
            maximum: 1,
        })
    );
    assert_eq!(
        trace,
        vec!["started", "step_started", "step_finished", "terminal"]
    );
    assert_eq!(executions.load(Ordering::SeqCst), 0);

    let report = terminal.report();
    assert_eq!(report.messages().len(), 1);
    assert_eq!(report.steps().len(), 1);
    assert!(report.steps()[0].tool_results().is_empty());
    assert!(report.provider_deferred().is_empty());
    assert_eq!(report.budget().model_steps(), 1);
    assert_eq!(report.budget().tool_calls(), 0);
    assert_eq!(report.budget().known_tokens(), 7);
    assert_eq!(report.total_usage().total_tokens, UsageValue::Known(7));
}

#[tokio::test]
async fn completed_step_planning_is_semantically_atomic_on_late_argument_failure() {
    let response = LanguageResponse::completed(
        vec![
            ContentPart::ToolCall(local_call(
                "call_1",
                "lookup",
                json!({ "valid": true, "key": "one" }),
            )),
            ContentPart::ToolCall(local_call(
                "call_2",
                "lookup",
                json!({ "valid": true, "key": "two" }),
            )),
            ContentPart::ToolCall(local_call(
                "call_3",
                "lookup",
                json!({ "valid": false, "key": "three" }),
            )),
        ],
        LanguageCompletionReason::ToolCalls,
        Usage::default().with_total_tokens(11_u64),
    )
    .expect("valid multi-tool response");
    let executions = Arc::new(AtomicUsize::new(0));
    let observed = Arc::clone(&executions);
    let binding = ToolBinding::from_fn(
        tool_spec("lookup"),
        "v1",
        |arguments| {
            arguments
                .get("valid")
                .and_then(Value::as_bool)
                .filter(|valid| *valid)
                .map(|_| ())
                .ok_or_else(|| ToolArgumentError::new("lookup arguments are invalid"))
        },
        move |_| {
            let observed = Arc::clone(&observed);
            boxed_tool_future(async move {
                observed.fetch_add(1, Ordering::SeqCst);
                Ok(ToolOutcome::Success { value: Value::Null })
            })
        },
    )
    .expect("valid binding")
    .with_approval_policy(ApprovalPolicy::NotRequired);
    let tools = ToolSet::from_bindings([binding]).expect("unique tool");
    let model = ScriptedModel::new([terminal_step(response)]);
    let builder = agent(model, tools)
        .tool_outcome_policy(
            ToolOutcomePolicy::default().with_invalid_arguments(InvalidArgumentsPolicy::Fatal),
        )
        .on_finish(|event| {
            assert_eq!(event.status, RunStatus::Failed);
            let report = event.report;
            assert_eq!(report.messages().len(), 1);
            assert_eq!(report.steps().len(), 1);
            assert!(report.steps()[0].tool_results().is_empty());
            assert!(report.provider_deferred().is_empty());
            assert_eq!(report.budget().model_steps(), 1);
            assert_eq!(report.budget().tool_calls(), 0);
            assert_eq!(report.budget().known_tokens(), 11);
            assert_eq!(report.total_usage().total_tokens, UsageValue::Known(11));
        });
    let (trace, result) = collect_run(builder, user_request()).await;
    assert_eq!(result.unwrap_err().kind(), ErrorKind::Tool);
    assert_eq!(
        trace,
        ["started", "step_started", "step_finished", "terminal"]
    );
    assert_eq!(executions.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn failed_and_cancelled_partials_never_create_steps_or_continuation_history() {
    for cancelled in [false, true] {
        let (expected_kind, text, tokens) = if cancelled {
            (ErrorKind::Cancelled, "partial cancellation", 5)
        } else {
            (ErrorKind::Provider, "partial failure", 7)
        };
        let usage = Usage::default()
            .with_total_tokens(tokens)
            .with_no_cache_input_tokens(0)
            .with_text_output_tokens(3);
        let partial = Some(partial_output(text, tokens));
        let terminal = if cancelled {
            StreamTerminal::Cancelled {
                reason: "provider cancelled".into(),
                partial,
            }
        } else {
            StreamTerminal::Failed {
                error: Error::new(expected_kind, "provider failed"),
                partial,
            }
        };
        let model = ScriptedModel::new([ScriptStep::immediate(vec![
            LanguageStreamEvent::Usage(UsageUpdate::delta(usage.clone())),
            LanguageStreamEvent::Terminal(terminal),
        ])]);
        let finished = Arc::new(AtomicUsize::new(0));
        let builder = Agent::builder(model).on_finish({
            let finished = finished.clone();
            move |event| {
                assert_eq!(event.status, RunStatus::Failed);
                assert_eq!(event.total_usage, &usage);
                assert!(event.report.steps().is_empty());
                assert_eq!(event.report.messages(), &[Message::user("hello")]);
                assert_eq!(event.report.budget().known_tokens(), tokens);
                finished.fetch_add(1, Ordering::SeqCst);
            }
        });
        let (_, result) = collect_run(builder, user_request()).await;
        let error = result.unwrap_err();
        assert_eq!(error.kind(), expected_kind);
        assert_eq!(
            error.partial().unwrap().output_text().as_deref(),
            Some(text)
        );
        assert!(!format!("{error:?}").contains(text));
        assert_eq!(finished.load(Ordering::SeqCst), 1);
    }
}

#[tokio::test]
async fn unsettled_stream_deferred_observations_never_enter_resumable_report_state() {
    for (terminal, kind) in [
        (
            Some(StreamTerminal::Failed {
                error: Error::new(ErrorKind::Provider, "provider failed"),
                partial: None,
            }),
            ErrorKind::Provider,
        ),
        (
            Some(StreamTerminal::Cancelled {
                reason: "provider cancelled".into(),
                partial: None,
            }),
            ErrorKind::Cancelled,
        ),
        (None, Error::unexpected_eof().kind()),
    ] {
        let mut events = vec![LanguageStreamEvent::ProviderDeferred {
            id: "provider-state-1".into(),
            state: provider_deferred_item(),
        }];
        events.extend(terminal.map(LanguageStreamEvent::Terminal));
        let model = ScriptedModel::new([ScriptStep::immediate(events)]);
        let builder = Agent::builder(model).on_finish(|event| {
            assert_eq!(event.status, RunStatus::Failed);
            assert!(event.report.provider_deferred().is_empty());
            assert!(event.report.steps().is_empty());
        });
        let (_, result) = collect_run(builder, user_request()).await;
        assert_eq!(result.unwrap_err().kind(), kind);
    }
}

#[tokio::test]
async fn partial_usage_budget_exhaustion_preempts_provider_failure() {
    let budget = RunBudget::builder()
        .max_known_tokens(Some(4))
        .build()
        .expect("valid budget");
    let model = ScriptedModel::new([ScriptStep::immediate(vec![LanguageStreamEvent::Terminal(
        StreamTerminal::Failed {
            error: Error::new(ErrorKind::Provider, "provider failed"),
            partial: Some(partial_output("over budget", 8)),
        },
    )])]);
    let (_, outcome) = collect_outcome(Agent::builder(model).budget(budget), user_request()).await;
    assert_eq!(
        stop_reason(&outcome),
        &RunStopReason::Budget(BudgetError::Exceeded {
            kind: BudgetKind::KnownTokens,
            actual: 8,
            maximum: 4,
        })
    );
    assert_eq!(
        outcome.report().total_usage().total_tokens,
        UsageValue::Known(8)
    );
    assert!(outcome.report().steps().is_empty());
}

#[tokio::test]
async fn parallel_read_only_results_are_ordered_and_respect_both_limits() {
    let active = Arc::new(AtomicUsize::new(0));
    let maximum = Arc::new(AtomicUsize::new(0));
    let observed_active = Arc::clone(&active);
    let observed_maximum = Arc::clone(&maximum);
    let binding = executable_binding("lookup", move |request| {
        let active = Arc::clone(&observed_active);
        let maximum = Arc::clone(&observed_maximum);
        boxed_tool_future(async move {
            let ordinal = request
                .arguments()
                .get("ordinal")
                .and_then(Value::as_u64)
                .expect("ordinal argument");
            let current = active.fetch_add(1, Ordering::SeqCst) + 1;
            maximum.fetch_max(current, Ordering::SeqCst);
            tokio::time::sleep(Duration::from_millis((5 - ordinal) * 10)).await;
            active.fetch_sub(1, Ordering::SeqCst);
            Ok(ToolOutcome::Success {
                value: json!({ "ordinal": ordinal }),
            })
        })
    })
    .with_effect(ToolEffect::ReadOnly)
    .with_concurrency(ToolConcurrency::SafeParallel {
        max_in_flight: std::num::NonZeroUsize::new(2).expect("non-zero"),
    });
    let tools = ToolSet::from_bindings([binding]).expect("unique tool");
    let calls = (1..=4)
        .map(|ordinal| {
            local_call(
                &format!("call_{ordinal}"),
                "lookup",
                json!({ "ordinal": ordinal }),
            )
        })
        .collect();
    let model = ScriptedModel::new([
        terminal_step(tool_response(calls)),
        terminal_step(final_response("done")),
    ]);
    let budget = RunBudget::builder()
        .max_concurrent_tools(3)
        .build()
        .expect("valid budget");
    let loop_ = agent(model, tools).budget(budget);

    let (_, terminal) = collect_outcome(loop_, user_request()).await;
    let first_step = &completed_report(&terminal).steps()[0];
    assert_eq!(maximum.load(Ordering::SeqCst), 2);
    assert_eq!(
        first_step
            .tool_results()
            .iter()
            .map(|result| result.call_id.as_str())
            .collect::<Vec<_>>(),
        vec!["call_1", "call_2", "call_3", "call_4"]
    );
}

#[tokio::test]
async fn parallel_read_only_calls_share_the_global_limit_across_bindings() {
    let active = Arc::new(AtomicUsize::new(0));
    let maximum = Arc::new(AtomicUsize::new(0));
    let make_binding = |name: &str| {
        let observed_active = Arc::clone(&active);
        let observed_maximum = Arc::clone(&maximum);
        executable_binding(name, move |_| {
            let active = Arc::clone(&observed_active);
            let maximum = Arc::clone(&observed_maximum);
            boxed_tool_future(async move {
                let current = active.fetch_add(1, Ordering::SeqCst) + 1;
                maximum.fetch_max(current, Ordering::SeqCst);
                tokio::time::sleep(Duration::from_millis(20)).await;
                active.fetch_sub(1, Ordering::SeqCst);
                Ok(ToolOutcome::Success { value: Value::Null })
            })
        })
        .with_effect(ToolEffect::ReadOnly)
        .with_concurrency(ToolConcurrency::SafeParallel {
            max_in_flight: std::num::NonZeroUsize::new(4).expect("non-zero"),
        })
    };
    let tools = ToolSet::from_bindings([make_binding("alpha"), make_binding("beta")])
        .expect("unique tools");
    let model = ScriptedModel::new([
        terminal_step(tool_response(vec![
            local_call("alpha_1", "alpha", json!({})),
            local_call("beta_1", "beta", json!({})),
            local_call("alpha_2", "alpha", json!({})),
            local_call("beta_2", "beta", json!({})),
        ])),
        terminal_step(final_response("done")),
    ]);
    let budget = RunBudget::builder()
        .max_concurrent_tools(2)
        .build()
        .expect("valid budget");
    let loop_ = agent(model, tools).budget(budget);

    let (_, terminal) = collect_outcome(loop_, user_request()).await;
    assert!(matches!(terminal, RunOutcome::Completed(_)));
    assert_eq!(maximum.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn side_effecting_tools_remain_sequential_even_if_parallel_is_declared() {
    let active = Arc::new(AtomicUsize::new(0));
    let maximum = Arc::new(AtomicUsize::new(0));
    let observed_active = Arc::clone(&active);
    let observed_maximum = Arc::clone(&maximum);
    let binding = executable_binding("write", move |_| {
        let active = Arc::clone(&observed_active);
        let maximum = Arc::clone(&observed_maximum);
        boxed_tool_future(async move {
            let current = active.fetch_add(1, Ordering::SeqCst) + 1;
            maximum.fetch_max(current, Ordering::SeqCst);
            tokio::time::sleep(Duration::from_millis(15)).await;
            active.fetch_sub(1, Ordering::SeqCst);
            Ok(ToolOutcome::Success { value: Value::Null })
        })
    })
    .with_concurrency(ToolConcurrency::SafeParallel {
        max_in_flight: std::num::NonZeroUsize::new(4).expect("non-zero"),
    });
    let tools = ToolSet::from_bindings([binding]).expect("unique tool");
    let model = ScriptedModel::new([
        terminal_step(tool_response(vec![
            local_call("write_1", "write", json!({})),
            local_call("write_2", "write", json!({})),
        ])),
        terminal_step(final_response("done")),
    ]);
    let loop_ = agent(model, tools);

    let (_, terminal) = collect_outcome(loop_, user_request()).await;
    assert!(matches!(terminal, RunOutcome::Completed(_)));
    assert_eq!(maximum.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn required_approval_prepares_and_suspends_without_execution() {
    let executions = Arc::new(AtomicUsize::new(0));
    let observed = Arc::clone(&executions);
    let binding = ToolBinding::from_fn(
        tool_spec("charge"),
        "v1",
        |_| Ok(()),
        move |_| {
            let observed = Arc::clone(&observed);
            async move {
                observed.fetch_add(1, Ordering::SeqCst);
                Ok(ToolOutcome::Success { value: Value::Null })
            }
        },
    )
    .expect("valid binding");
    let tools = ToolSet::from_bindings([binding]).expect("unique tool");
    let model = ScriptedModel::new([terminal_step(tool_response(vec![local_call(
        "charge_1",
        "charge",
        json!({ "amount": 10 }),
    )]))]);
    let loop_ = agent(model, tools);

    let (_, terminal) = collect_outcome(loop_, user_request()).await;
    let RunOutcome::Suspended(suspension) = terminal else {
        panic!("approval must suspend");
    };
    assert_eq!(suspension.pending_requests()[0].call_id(), "charge_1");
    assert_eq!(suspension.report().budget().pending_approvals(), 1);
    assert_eq!(executions.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn host_auto_approval_authorizes_the_frozen_binding_once() {
    let executions = Arc::new(AtomicUsize::new(0));
    let observed = Arc::clone(&executions);
    let binding = ToolBinding::from_fn(
        tool_spec("charge"),
        "v1",
        |_| Ok(()),
        move |_| {
            let observed = Arc::clone(&observed);
            async move {
                observed.fetch_add(1, Ordering::SeqCst);
                Ok(ToolOutcome::Success { value: json!(true) })
            }
        },
    )
    .expect("valid binding");
    let tools = ToolSet::from_bindings([binding]).expect("unique tool");
    let model = ScriptedModel::new([
        terminal_step(tool_response(vec![local_call(
            "charge_1",
            "charge",
            json!({ "amount": 10 }),
        )])),
        terminal_step(final_response("done")),
    ]);
    let decisions = Arc::new(AtomicUsize::new(0));
    let decider = StaticApprovalDecider::new(ApprovalDecision::Approve, Arc::clone(&decisions));
    let loop_ = agent(model, tools).approval_decider(decider);

    let (_, terminal) = collect_outcome(loop_, user_request()).await;
    assert!(matches!(terminal, RunOutcome::Completed(_)));
    assert_eq!(decisions.load(Ordering::SeqCst), 1);
    assert_eq!(executions.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn approval_decider_is_never_called_for_not_required_bindings() {
    let executions = Arc::new(AtomicUsize::new(0));
    let observed = Arc::clone(&executions);
    let binding = executable_binding("lookup", move |_| {
        let observed = Arc::clone(&observed);
        boxed_tool_future(async move {
            observed.fetch_add(1, Ordering::SeqCst);
            Ok(ToolOutcome::Success { value: json!(true) })
        })
    });
    let tools = ToolSet::from_bindings([binding]).expect("unique tool");
    let model = ScriptedModel::new([
        terminal_step(tool_response(vec![local_call(
            "lookup_1",
            "lookup",
            json!({ "query": "rust" }),
        )])),
        terminal_step(final_response("done")),
    ]);
    let decisions = Arc::new(AtomicUsize::new(0));
    let denial = ApprovalDecision::deny("must not be observed").expect("valid denial");
    let decider = StaticApprovalDecider::new(denial, Arc::clone(&decisions));
    let loop_ = agent(model, tools).approval_decider(decider);

    let (_, terminal) = collect_outcome(loop_, user_request()).await;
    assert!(matches!(terminal, RunOutcome::Completed(_)));
    assert_eq!(decisions.load(Ordering::SeqCst), 0);
    assert_eq!(executions.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn host_denial_is_a_typed_result_and_never_dispatches() {
    let executions = Arc::new(AtomicUsize::new(0));
    let observed = Arc::clone(&executions);
    let binding = ToolBinding::from_fn(
        tool_spec("charge"),
        "v1",
        |_| Ok(()),
        move |_| {
            let observed = Arc::clone(&observed);
            async move {
                observed.fetch_add(1, Ordering::SeqCst);
                Ok(ToolOutcome::Success { value: json!(true) })
            }
        },
    )
    .expect("valid binding");
    let tools = ToolSet::from_bindings([binding]).expect("unique tool");
    let model = ScriptedModel::new([terminal_step(tool_response(vec![local_call(
        "charge_1",
        "charge",
        json!({ "amount": 10 }),
    )]))]);
    let decisions = Arc::new(AtomicUsize::new(0));
    let denial = ApprovalDecision::deny("host policy denied execution").expect("valid denial");
    let decider = StaticApprovalDecider::new(denial, Arc::clone(&decisions));
    let loop_ = agent(model, tools).approval_decider(decider);

    let (_, terminal) = collect_outcome(loop_, user_request()).await;
    let report = terminal.report();
    assert!(matches!(terminal, RunOutcome::Stopped(_)));
    assert_eq!(decisions.load(Ordering::SeqCst), 1);
    assert_eq!(executions.load(Ordering::SeqCst), 0);
    assert!(matches!(
        report.steps()[0].tool_results()[0].outcome,
        ToolOutcome::Denied { .. }
    ));
}

#[tokio::test]
async fn approval_policy_failure_is_terminal_and_never_dispatches() {
    let executions = Arc::new(AtomicUsize::new(0));
    let observed = Arc::clone(&executions);
    let binding = ToolBinding::from_fn(
        tool_spec("charge"),
        "v1",
        |_| Ok(()),
        move |_| {
            let observed = Arc::clone(&observed);
            async move {
                observed.fetch_add(1, Ordering::SeqCst);
                Ok(ToolOutcome::Success { value: json!(true) })
            }
        },
    )
    .expect("valid binding");
    let tools = ToolSet::from_bindings([binding]).expect("unique tool");
    let model = ScriptedModel::new([terminal_step(tool_response(vec![local_call(
        "charge_1",
        "charge",
        json!({ "amount": 10 }),
    )]))]);
    let decisions = Arc::new(AtomicUsize::new(0));
    let decider = StaticApprovalDecider::failing(
        ApprovalDecisionError::Unavailable {
            message: "policy backend unavailable".to_string(),
        },
        Arc::clone(&decisions),
    );
    let loop_ = agent(model, tools).approval_decider(decider);

    let (_, result) = collect_run(loop_, user_request()).await;
    let error = result.unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Configuration);
    assert_eq!(error.message(), "host approval decision failed");
    assert_eq!(decisions.load(Ordering::SeqCst), 1);
    assert_eq!(executions.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn pending_approval_policy_obeys_total_timeout_without_dispatch() {
    let executions = Arc::new(AtomicUsize::new(0));
    let observed = Arc::clone(&executions);
    let binding = ToolBinding::from_fn(
        tool_spec("charge"),
        "v1",
        |_| Ok(()),
        move |_| {
            let observed = Arc::clone(&observed);
            async move {
                observed.fetch_add(1, Ordering::SeqCst);
                Ok(ToolOutcome::Success { value: json!(true) })
            }
        },
    )
    .expect("valid binding");
    let tools = ToolSet::from_bindings([binding]).expect("unique tool");
    let model = ScriptedModel::new([terminal_step(tool_response(vec![local_call(
        "charge_1",
        "charge",
        json!({ "amount": 10 }),
    )]))]);
    let timeouts = RunTimeouts::new(
        Duration::from_millis(30),
        Duration::from_secs(1),
        Duration::from_secs(1),
        Duration::from_secs(1),
        Duration::from_secs(1),
    )
    .expect("valid timeouts");
    let budget = RunBudget::builder()
        .timeouts(timeouts)
        .build()
        .expect("valid budget");
    let loop_ = agent(model, tools)
        .budget(budget)
        .approval_decider(PendingApprovalDecider::new(None));

    let (_, terminal) = collect_outcome(loop_, user_request()).await;
    assert!(matches!(
        stop_reason(&terminal),
        RunStopReason::TimedOut {
            kind: RunTimeoutKind::Total,
            ..
        }
    ));
    assert_eq!(executions.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn cancellation_during_approval_policy_is_typed_and_never_dispatches() {
    let executions = Arc::new(AtomicUsize::new(0));
    let observed = Arc::clone(&executions);
    let binding = ToolBinding::from_fn(
        tool_spec("charge"),
        "v1",
        |_| Ok(()),
        move |_| {
            let observed = Arc::clone(&observed);
            async move {
                observed.fetch_add(1, Ordering::SeqCst);
                Ok(ToolOutcome::Success { value: json!(true) })
            }
        },
    )
    .expect("valid binding");
    let tools = ToolSet::from_bindings([binding]).expect("unique tool");
    let model = ScriptedModel::new([terminal_step(tool_response(vec![local_call(
        "charge_1",
        "charge",
        json!({ "amount": 10 }),
    )]))]);
    let cancellation = Cancellation::new();
    let loop_ = agent(model, tools)
        .approval_decider(PendingApprovalDecider::new(Some(cancellation.clone())));
    let options = CallOptions::default().with_cancellation(cancellation);

    let (_, result) = collect_run(loop_.call_options(options), user_request()).await;
    assert_eq!(result.unwrap_err().kind(), ErrorKind::Cancelled);
    assert_eq!(executions.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn dropping_after_preparation_prevents_all_later_dispatch() {
    let executions = Arc::new(AtomicUsize::new(0));
    let observed = Arc::clone(&executions);
    let binding = executable_binding("lookup", move |_| {
        let observed = Arc::clone(&observed);
        boxed_tool_future(async move {
            observed.fetch_add(1, Ordering::SeqCst);
            Ok(ToolOutcome::Success { value: Value::Null })
        })
    });
    let tools = ToolSet::from_bindings([binding]).expect("unique tool");
    let model = ScriptedModel::new([terminal_step(tool_response(vec![
        local_call("call_1", "lookup", json!({})),
        local_call("call_2", "lookup", json!({})),
        local_call("call_3", "lookup", json!({})),
    ]))]);
    let loop_ = agent(model, tools);
    let mut stream = loop_
        .build()
        .unwrap()
        .stream(user_request())
        .await
        .expect("first stream establishes");

    while let Some(event) = stream.next().await {
        if matches!(event.unwrap(), RunEvent::ToolPrepared { .. }) {
            break;
        }
    }
    drop(stream);
    tokio::task::yield_now().await;
    assert_eq!(executions.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn total_timeout_after_preparation_prevents_dispatch() {
    let executions = Arc::new(AtomicUsize::new(0));
    let observed = Arc::clone(&executions);
    let binding = executable_binding("lookup", move |_| {
        let observed = Arc::clone(&observed);
        boxed_tool_future(async move {
            observed.fetch_add(1, Ordering::SeqCst);
            Ok(ToolOutcome::Success { value: Value::Null })
        })
    });
    let tools = ToolSet::from_bindings([binding]).expect("unique tool");
    let model = ScriptedModel::new([terminal_step(tool_response(vec![local_call(
        "call_1",
        "lookup",
        json!({}),
    )]))]);
    let budget = budget_with_timeouts(
        Duration::from_millis(25),
        Duration::from_secs(2),
        Duration::from_secs(2),
        Duration::from_secs(2),
        Duration::from_secs(2),
    );
    let loop_ = agent(model, tools).budget(budget);
    let mut stream = loop_
        .build()
        .unwrap()
        .stream(user_request())
        .await
        .expect("first stream establishes");

    while let Some(event) = stream.next().await {
        if matches!(event.unwrap(), RunEvent::ToolPrepared { .. }) {
            break;
        }
    }
    tokio::time::sleep(Duration::from_millis(50)).await;

    let terminal = stream.finish().await.unwrap();
    assert!(matches!(
        stop_reason(&terminal),
        RunStopReason::TimedOut {
            kind: RunTimeoutKind::Total,
            ..
        }
    ));
    assert_eq!(executions.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn mixed_immediate_and_executed_results_emit_one_completion_each() {
    let executions = Arc::new(AtomicUsize::new(0));
    let observed = Arc::clone(&executions);
    let tools = ToolSet::from_bindings([executable_binding("lookup", move |_| {
        let observed = Arc::clone(&observed);
        boxed_tool_future(async move {
            observed.fetch_add(1, Ordering::SeqCst);
            Ok(ToolOutcome::Success { value: json!(true) })
        })
    })])
    .expect("unique tool");
    let model = ScriptedModel::new([
        terminal_step(tool_response(vec![
            local_call("call_unknown", "unknown_tool", json!({})),
            local_call("call_bound", "lookup", json!({})),
        ])),
        terminal_step(final_response("done")),
    ]);
    let loop_ = agent(model, tools).tool_outcome_policy(
        ToolOutcomePolicy::default().with_execution_failed(ToolOutcomeAction::Continue),
    );
    let mut stream = loop_
        .build()
        .unwrap()
        .stream(user_request())
        .await
        .expect("stream establishes");
    let mut completions = Vec::new();
    loop {
        match stream.next().await.expect("one terminal event").unwrap() {
            RunEvent::ToolCompleted {
                ordinal, result, ..
            } => completions.push((ordinal, result.call_id)),
            RunEvent::Terminal {
                status: RunStatus::Completed,
                ..
            } => break,
            _ => {}
        }
    }
    assert!(stream.next().await.is_none());
    let terminal = stream.finish().await.unwrap();
    assert_eq!(
        completions,
        vec![
            (0, "call_unknown".to_string()),
            (1, "call_bound".to_string())
        ]
    );
    assert_eq!(executions.load(Ordering::SeqCst), 1);
    let report = completed_report(&terminal);
    assert_eq!(
        report.steps()[0]
            .tool_results()
            .iter()
            .map(|result| result.call_id.as_str())
            .collect::<Vec<_>>(),
        vec!["call_unknown", "call_bound"]
    );
}

#[tokio::test]
async fn multiple_unknown_tools_stop_at_the_first_call_without_later_outcomes() {
    let model = ScriptedModel::new([terminal_step(tool_response(vec![
        local_call("call_first", "unknown_first", json!({})),
        local_call("call_second", "unknown_second", json!({})),
    ]))]);
    let loop_ = Agent::builder(model.clone()).tool_outcome_policy(
        ToolOutcomePolicy::default().with_execution_failed(ToolOutcomeAction::Stop),
    );
    let mut stream = loop_
        .build()
        .unwrap()
        .stream(user_request())
        .await
        .expect("stream establishes");
    let mut completions = Vec::new();
    loop {
        match stream.next().await.expect("one terminal event").unwrap() {
            RunEvent::ToolCompleted { result, .. } => {
                completions.push(result.call_id);
            }
            RunEvent::Terminal {
                status: RunStatus::Stopped,
                ..
            } => break,
            _ => {}
        }
    }
    assert!(stream.next().await.is_none());
    let terminal = stream.finish().await.unwrap();
    assert_eq!(completions, vec!["call_first"]);
    assert!(matches!(
        stop_reason(&terminal), RunStopReason::ToolOutcome { call_id, .. } if call_id == "call_first"
    ));
    assert_eq!(
        terminal.report().steps()[0]
            .tool_results()
            .iter()
            .map(|result| result.call_id.as_str())
            .collect::<Vec<_>>(),
        vec!["call_first"]
    );
    assert_eq!(model.stream_calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn non_success_outcomes_stop_by_default_and_continue_only_by_explicit_policy() {
    fn scripts() -> Vec<ScriptStep> {
        vec![
            terminal_step(tool_response(vec![local_call(
                "deny_1",
                "guarded",
                json!({}),
            )])),
            terminal_step(final_response("continued")),
        ]
    }
    let tools = ToolSet::from_bindings([executable_binding("guarded", |_| {
        boxed_tool_future(async {
            Ok(ToolOutcome::Denied {
                reason: "host denied execution".to_string(),
            })
        })
    })])
    .expect("unique tool");

    let stopped_model = ScriptedModel::new(scripts());
    let stopped_loop = agent(stopped_model.clone(), tools.clone());
    let (_, stopped) = collect_outcome(stopped_loop, user_request()).await;
    assert!(matches!(stopped, RunOutcome::Stopped(_)));
    assert_eq!(stopped_model.stream_calls.load(Ordering::SeqCst), 1);

    let continued_model = ScriptedModel::new(scripts());
    let continued_loop = agent(continued_model.clone(), tools)
        .tool_outcome_policy(ToolOutcomePolicy::default().with_denied(ToolOutcomeAction::Continue));
    let (_, continued) = collect_outcome(continued_loop, user_request()).await;
    assert!(matches!(continued, RunOutcome::Completed(_)));
    assert_eq!(continued_model.stream_calls.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn indeterminate_side_effect_becomes_an_indeterminate_run_terminal() {
    let binding = executable_binding("charge", |request| {
        boxed_tool_future(async move {
            Err(ToolExecutionError::executor_failed(
                request.name(),
                "connection lost after dispatch",
                true,
                EffectCertainty::Indeterminate,
            ))
        })
    });
    let tools = ToolSet::from_bindings([binding]).expect("unique tool");
    let model = ScriptedModel::new([terminal_step(tool_response(vec![local_call(
        "charge_1",
        "charge",
        json!({ "amount": 10 }),
    )]))]);
    let loop_ = agent(model, tools);

    let (_, result) = collect_run(loop_, user_request()).await;
    let error = result.unwrap_err();
    let effect = IndeterminateEffect::from_error(&error)
        .expect("the interrupted write must retain its identity");
    assert_eq!(effect.call_id, "charge_1");
    assert!(!effect.binding_fingerprint.is_empty());
}

#[tokio::test]
async fn client_tool_collision_fails_before_the_first_model_call() {
    let tools = ToolSet::from_bindings([executable_binding("admin", |_| {
        boxed_tool_future(async { Ok(ToolOutcome::Success { value: Value::Null }) })
    })])
    .expect("unique tool");
    let model = ScriptedModel::new([terminal_step(final_response("unused"))]);
    let loop_ = agent(model.clone(), tools);
    let mut request = user_request();
    request.tools.push(tool_spec("admin"));

    let error = loop_
        .build()
        .unwrap()
        .stream(request)
        .await
        .expect_err("client collision must fail");
    assert_eq!(error.kind(), ErrorKind::InvalidInput);
    assert_eq!(model.stream_calls.load(Ordering::SeqCst), 0);
}

fn budget_with_timeouts(
    total: Duration,
    model_step: Duration,
    first_chunk: Duration,
    inter_chunk: Duration,
    tool: Duration,
) -> RunBudget {
    let timeouts = RunTimeouts::new(total, model_step, first_chunk, inter_chunk, tool)
        .expect("non-zero timeouts");
    RunBudget::builder()
        .timeouts(timeouts)
        .build()
        .expect("valid budget")
}

async fn assert_model_timeout(expected: RunTimeoutKind, budget: RunBudget, step: ScriptStep) {
    let model = ScriptedModel::new([step]);
    let loop_ = agent(model, ToolSet::default()).budget(budget);
    let (_, terminal) = collect_outcome(loop_, user_request()).await;
    assert!(matches!(
        stop_reason(&terminal),
        RunStopReason::TimedOut { kind, .. } if *kind == expected
    ));
}

#[tokio::test]
async fn total_model_first_and_inter_chunk_timeouts_are_typed_terminals() {
    let long = Duration::from_secs(2);
    let short = Duration::from_millis(25);
    let delayed = Duration::from_millis(100);

    assert_model_timeout(
        RunTimeoutKind::Total,
        budget_with_timeouts(short, long, long, long, long),
        ScriptStep::delayed(vec![
            (
                Duration::ZERO,
                LanguageStreamEvent::Started {
                    id: None,
                    model: None,
                },
            ),
            (
                delayed,
                LanguageStreamEvent::Terminal(StreamTerminal::Completed {
                    response: Box::new(final_response("late")),
                }),
            ),
        ]),
    )
    .await;

    assert_model_timeout(
        RunTimeoutKind::ModelStep,
        budget_with_timeouts(long, short, long, long, long),
        ScriptStep::delayed(vec![
            (
                Duration::ZERO,
                LanguageStreamEvent::Started {
                    id: None,
                    model: None,
                },
            ),
            (
                delayed,
                LanguageStreamEvent::Terminal(StreamTerminal::Completed {
                    response: Box::new(final_response("late")),
                }),
            ),
        ]),
    )
    .await;

    assert_model_timeout(
        RunTimeoutKind::FirstChunk,
        budget_with_timeouts(long, long, short, long, long),
        ScriptStep::delayed(vec![(
            delayed,
            LanguageStreamEvent::Terminal(StreamTerminal::Completed {
                response: Box::new(final_response("late")),
            }),
        )]),
    )
    .await;

    assert_model_timeout(
        RunTimeoutKind::InterChunk,
        budget_with_timeouts(long, long, long, short, long),
        ScriptStep::delayed(vec![
            (
                Duration::ZERO,
                LanguageStreamEvent::Started {
                    id: None,
                    model: None,
                },
            ),
            (
                delayed,
                LanguageStreamEvent::Terminal(StreamTerminal::Completed {
                    response: Box::new(final_response("late")),
                }),
            ),
        ]),
    )
    .await;
}

#[tokio::test]
async fn inter_chunk_timeout_preserves_observed_partial_output() {
    let long = Duration::from_secs(2);
    let short = Duration::from_millis(25);
    let delayed = Duration::from_millis(100);
    let model = ScriptedModel::new([ScriptStep::delayed(vec![
        (
            Duration::ZERO,
            LanguageStreamEvent::TextStart {
                id: "text".to_string(),
            },
        ),
        (
            Duration::ZERO,
            LanguageStreamEvent::TextDelta {
                id: "text".to_string(),
                delta: "partial".to_string(),
            },
        ),
        (
            delayed,
            LanguageStreamEvent::Terminal(StreamTerminal::Completed {
                response: Box::new(final_response("late")),
            }),
        ),
    ])]);
    let budget = budget_with_timeouts(long, long, long, short, long);
    let loop_ = agent(model, ToolSet::default()).budget(budget);

    let (_, terminal) = collect_outcome(loop_, user_request()).await;
    assert!(matches!(
        stop_reason(&terminal),
        RunStopReason::TimedOut {
            kind: RunTimeoutKind::InterChunk,
            partial: Some(partial),
            ..
        } if matches!(
            partial.content(),
            [PartialLanguageOutputPart::Text { text }] if text == "partial"
        )
    ));
}

#[tokio::test]
async fn provider_timeout_remains_a_failed_run_terminal() {
    let model = ScriptedModel::new([ScriptStep::immediate(vec![LanguageStreamEvent::Terminal(
        StreamTerminal::Failed {
            error: Error::new(ErrorKind::Timeout, "provider stream timed out"),
            partial: Some(partial_output("provider partial", 3)),
        },
    )])]);
    let loop_ = agent(model, ToolSet::default());

    let (_, result) = collect_run(loop_, user_request()).await;
    let error = result.unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Timeout);
    assert_eq!(
        error.partial().unwrap().output_text().as_deref(),
        Some("provider partial")
    );
}

#[tokio::test]
async fn caller_cancellation_preserves_observed_partial_output() {
    let delayed = Duration::from_millis(100);
    let model = ScriptedModel::new([ScriptStep::delayed(vec![
        (
            Duration::ZERO,
            LanguageStreamEvent::TextStart {
                id: "text".to_string(),
            },
        ),
        (
            Duration::ZERO,
            LanguageStreamEvent::TextDelta {
                id: "text".to_string(),
                delta: "partial".to_string(),
            },
        ),
        (
            delayed,
            LanguageStreamEvent::Terminal(StreamTerminal::Completed {
                response: Box::new(final_response("late")),
            }),
        ),
    ])]);
    let loop_ = agent(model, ToolSet::default());
    let cancellation = Cancellation::new();
    let mut run = loop_
        .build()
        .unwrap()
        .stream(user_request())
        .cancellation(cancellation.clone())
        .await
        .expect("stream establishes");
    let error = loop {
        match run.next().await.expect("one terminal settlement") {
            Ok(RunEvent::TextDelta { .. }) => cancellation.cancel(),
            Err(error) => break error,
            _ => {}
        }
    };
    assert!(run.next().await.is_none());
    for error in [error, run.finish().await.unwrap_err()] {
        assert_eq!(error.kind(), ErrorKind::Cancelled);
        assert_eq!(
            error.partial().unwrap().output_text().as_deref(),
            Some("partial")
        );
    }
}

#[tokio::test]
async fn tool_timeout_is_a_typed_terminal_for_read_only_execution() {
    let binding = executable_binding("slow", |_| {
        boxed_tool_future(async {
            tokio::time::sleep(Duration::from_millis(100)).await;
            Ok(ToolOutcome::Success { value: Value::Null })
        })
    })
    .with_effect(ToolEffect::ReadOnly);
    let tools = ToolSet::from_bindings([binding]).expect("unique tool");
    let model = ScriptedModel::new([terminal_step(tool_response(vec![local_call(
        "slow_1",
        "slow",
        json!({}),
    )]))]);
    let budget = budget_with_timeouts(
        Duration::from_secs(2),
        Duration::from_secs(2),
        Duration::from_secs(2),
        Duration::from_secs(2),
        Duration::from_millis(25),
    );
    let loop_ = agent(model, tools).budget(budget);

    let (_, terminal) = collect_outcome(loop_, user_request()).await;
    assert!(matches!(
        stop_reason(&terminal),
        RunStopReason::TimedOut {
            kind: RunTimeoutKind::Tool,
            ..
        }
    ));
}

#[tokio::test]
async fn first_handshake_failure_is_outer_but_later_handshake_failure_is_terminal() {
    let first_model = ScriptedModel::new([ScriptStep::handshake_error()]);
    let first_loop = agent(first_model, ToolSet::default());
    let error = first_loop
        .build()
        .unwrap()
        .stream(user_request())
        .await
        .expect_err("first handshake failure stays outer");
    assert_eq!(error.kind(), ErrorKind::Transport);

    let tools = ToolSet::from_bindings([executable_binding("lookup", |_| {
        boxed_tool_future(async { Ok(ToolOutcome::Success { value: Value::Null }) })
    })])
    .expect("unique tool");
    let later_model = ScriptedModel::new([
        terminal_step(tool_response(vec![local_call(
            "call_1",
            "lookup",
            json!({}),
        )])),
        ScriptStep::handshake_error(),
    ]);
    let later_loop = agent(later_model, tools);
    let (_, result) = collect_run(later_loop, user_request()).await;
    assert_eq!(result.unwrap_err().kind(), ErrorKind::Transport);
}
