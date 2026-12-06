use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use futures::StreamExt;
use serde_json::json;
use siumai_core::stream::established_stream;
use siumai_core::{
    CallOptions, ContentPart, Error, ErrorKind, LanguageCallError, LanguageCompletionReason,
    LanguageModel, LanguageRequest, LanguageResponse, LanguageStream, LanguageStreamEvent, Message,
    Model, ModelDescriptor, ModelFamily, ModelId, ProviderId, ReasoningEffort, StreamTerminal,
    ToolCall, ToolChoice, ToolOutcome, ToolSpec, Usage,
};
use siumai_runtime::tool::{
    ApprovalDecider, ApprovalDecision, ApprovalDecisionFuture, ApprovalPolicy,
    ApprovalPolicyFingerprint, ApprovalRequest, ToolBinding, ToolEffect, ToolSet,
};
use siumai_runtime::{
    Agent, BudgetError, BudgetKind, PrepareStepResult, ProjectionPolicy, RunBudget, RunEvent,
    RunTerminal, Runtime, StepModelContext, StopWhen, ToolLoop,
};

struct RecordingModel {
    descriptor: ModelDescriptor,
    requests: Mutex<Vec<LanguageRequest>>,
}

impl RecordingModel {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            descriptor: ModelDescriptor::new(
                ProviderId::new("agent-test").unwrap(),
                ModelId::new("lookup-model").unwrap(),
                ModelFamily::Language,
            ),
            requests: Mutex::new(Vec::new()),
        })
    }

    fn respond(&self, request: LanguageRequest) -> LanguageResponse {
        let call_id = format!("lookup-{}", request.messages.len());
        self.requests.lock().unwrap().push(request);
        let call = ToolCall::local(call_id, "lookup", json!({})).unwrap();
        LanguageResponse::completed(
            vec![ContentPart::ToolCall(call)],
            LanguageCompletionReason::ToolCalls,
            Usage::default(),
        )
        .unwrap()
    }

    fn take_requests(&self) -> Vec<LanguageRequest> {
        std::mem::take(&mut *self.requests.lock().unwrap())
    }
}

impl Model for RecordingModel {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }
}

#[async_trait]
impl LanguageModel for RecordingModel {
    async fn generate(
        &self,
        request: LanguageRequest,
        _options: CallOptions,
    ) -> Result<LanguageResponse, LanguageCallError> {
        Ok(self.respond(request))
    }

    async fn stream(
        &self,
        request: LanguageRequest,
        options: CallOptions,
    ) -> Result<LanguageStream, Error> {
        let response = self.respond(request);
        Ok(established_stream(
            options.cancellation().clone(),
            move |_| {
                futures::stream::iter([Ok(LanguageStreamEvent::Terminal(
                    StreamTerminal::Completed {
                        response: Box::new(response),
                    },
                ))])
            },
        ))
    }
}

fn tool_spec(name: &str) -> ToolSpec {
    ToolSpec::new(name, None, json!({"type": "object"})).unwrap()
}

fn lookup_tool() -> ToolBinding {
    ToolBinding::from_fn(
        tool_spec("lookup"),
        "v1",
        |_| Ok(()),
        |_| async {
            Ok(ToolOutcome::Success {
                value: json!({"value": 42}),
            })
        },
    )
    .unwrap()
    .with_effect(ToolEffect::ReadOnly)
    .with_approval_policy(ApprovalPolicy::NotRequired)
}

fn assert_model_step_budget(terminal: &RunTerminal, maximum: u32) {
    let RunTerminal::BudgetExceeded { error, report } = terminal else {
        panic!("expected a model-step budget terminal, got {terminal:?}");
    };
    assert_eq!(
        error,
        &BudgetError::Exceeded {
            kind: BudgetKind::ModelSteps,
            actual: u64::from(maximum) + 1,
            maximum: u64::from(maximum),
        }
    );
    assert_eq!(report.budget().model_steps(), maximum);
}

#[tokio::test]
async fn agent_entry_points_share_requests_and_model_step_limit() {
    let model = RecordingModel::new();
    let tool = lookup_tool();
    let raw_tool = tool_spec("raw_lookup");
    let request = LanguageRequest::new(vec![Message::user("look up a value")])
        .with_temperature(0.0)
        .with_top_p(0.8)
        .with_seed(7)
        .with_stop_sequences(["done"])
        .with_tools([raw_tool.clone()])
        .with_tool_choice(ToolChoice::Named {
            name: "lookup".into(),
        });
    let expected_request = request
        .clone()
        .with_system("Use the lookup tool")
        .with_max_output_tokens(128)
        .with_reasoning(ReasoningEffort::Low)
        .with_tools([raw_tool, tool.spec().clone()]);
    let agent = Agent::builder(model.clone())
        .instructions("Use the lookup tool")
        .tool(tool)
        .temperature(0.5)
        .max_tokens(128)
        .reasoning(ReasoningEffort::Low)
        .max_steps(2)
        .build()
        .unwrap();

    let generated = agent.generate(request.clone()).await.unwrap();
    assert_eq!(generated.tool_results().len(), 2);
    let generated_requests = model.take_requests();
    assert_eq!(generated_requests.len(), 2);
    assert_eq!(generated_requests[0], expected_request);
    assert_eq!(
        generated_requests[1].generation,
        expected_request.generation
    );
    assert_eq!(generated_requests[1].tools, expected_request.tools);
    assert_eq!(generated_requests[1].messages.len(), 4);

    let streamed = agent
        .stream_text(request.clone())
        .await
        .unwrap()
        .finish()
        .await
        .unwrap();
    assert_eq!(streamed.tool_results().len(), 2);
    assert_eq!(model.take_requests(), generated_requests);

    let terminal = agent.run(request.clone()).await.unwrap();
    assert_model_step_budget(&terminal, 2);
    assert_eq!(model.take_requests(), generated_requests);

    let events: Vec<_> = agent.stream(request).await.unwrap().collect().await;
    let Some(RunEvent::Terminal(terminal)) = events.last() else {
        panic!("expected the run stream to end with a terminal event");
    };
    assert_model_step_budget(terminal, 2);
    assert_eq!(model.take_requests(), generated_requests);
}

#[tokio::test]
async fn default_agent_constructors_allow_twenty_model_steps() {
    let model = RecordingModel::new();
    let tool = lookup_tool();
    for agent in [
        Agent::builder(model.clone())
            .tool(tool.clone())
            .build()
            .unwrap(),
        Agent::new(model.clone()).with_tools([tool]).unwrap(),
    ] {
        let terminal = agent.run("look up a value").await.unwrap();
        assert_model_step_budget(&terminal, 20);
        assert_eq!(model.take_requests().len(), 20);
    }
}

struct Approve {
    fingerprint: ApprovalPolicyFingerprint,
    decisions: AtomicUsize,
}

impl ApprovalDecider for Approve {
    fn decide<'a>(&'a self, _request: &'a ApprovalRequest) -> ApprovalDecisionFuture<'a> {
        self.decisions.fetch_add(1, Ordering::Relaxed);
        Box::pin(async { Ok(ApprovalDecision::Approve) })
    }

    fn fingerprint(&self) -> &ApprovalPolicyFingerprint {
        &self.fingerprint
    }
}

#[tokio::test]
async fn agent_uses_configured_tool_loop_cap_and_approval() {
    let model = RecordingModel::new();
    let budget = RunBudget::builder().max_model_steps(21).build().unwrap();
    let runtime = Runtime::builder().with_run_budget(budget).build();
    let tools =
        ToolSet::from_bindings([lookup_tool().with_approval_policy(ApprovalPolicy::Required)])
            .unwrap();
    let decider = Arc::new(Approve {
        fingerprint: ApprovalPolicyFingerprint::new("test.approve.v1").unwrap(),
        decisions: AtomicUsize::new(0),
    });
    let agent = Agent::from_tool_loop(
        runtime
            .tool_loop(model.clone(), tools)
            .with_approval_decider(decider.clone()),
    );

    let result = agent.generate("look up a value").await.unwrap();
    assert_eq!(result.tool_results().len(), 21);
    assert_eq!(model.take_requests().len(), 21);
    assert_eq!(decider.decisions.load(Ordering::Relaxed), 21);
}

#[tokio::test]
async fn run_and_stream_reject_prepare_step_and_stop_predicates() {
    let model = RecordingModel::new();
    let prepare = Agent::builder(model.clone())
        .prepare_step(|_| PrepareStepResult::new())
        .build()
        .unwrap();
    let predicate = Agent::builder(model.clone())
        .stop_when(StopWhen::any([
            StopWhen::step_count(2),
            StopWhen::custom(|_| false),
        ]))
        .build()
        .unwrap();

    for (agent, option) in [(prepare, "prepare_step"), (predicate, "StepCount")] {
        let errors = [
            agent.run("look up a value").await.unwrap_err(),
            agent.stream("look up a value").await.unwrap_err(),
        ];
        for error in errors {
            assert_eq!(error.kind(), ErrorKind::Unsupported);
            assert!(error.message().contains(option));
        }
    }
    assert!(model.take_requests().is_empty());
}

#[tokio::test]
async fn ergonomic_calls_reject_tool_loop_model_selection_and_non_strict_projection() {
    let model = RecordingModel::new();
    let tool_loop = ToolLoop::new(model.clone(), ToolSet::default());
    let selected: Arc<dyn LanguageModel> = model.clone();
    let selection = tool_loop
        .clone()
        .with_model_selector(move |_: StepModelContext<'_>| Ok(Arc::clone(&selected)));
    let projection = tool_loop.with_projection_policy(ProjectionPolicy::BestEffort);

    for (tool_loop, policy) in [
        (selection, "model selection"),
        (projection, "history projection"),
    ] {
        let agent = Agent::from_tool_loop(tool_loop);
        let errors = [
            agent.generate("look up a value").await.unwrap_err(),
            agent.stream_text("look up a value").await.unwrap_err(),
        ];
        for error in errors {
            assert_eq!(error.kind(), ErrorKind::Unsupported);
            assert!(error.message().contains(policy));
        }
    }
    assert!(model.take_requests().is_empty());
}

#[tokio::test]
async fn agent_run_and_stream_reject_tool_name_collisions() {
    let model = RecordingModel::new();
    let agent = Agent::builder(model.clone())
        .tool(lookup_tool())
        .build()
        .unwrap();
    let request = LanguageRequest::new(vec![Message::user("look up a value")])
        .with_tools([tool_spec("lookup")]);

    let errors = [
        agent.run(request.clone()).await.unwrap_err(),
        agent.stream(request).await.unwrap_err(),
    ];
    for error in errors {
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
    }
    assert!(model.take_requests().is_empty());
}
