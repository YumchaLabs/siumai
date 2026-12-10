#![deny(unsafe_code)]
#![cfg(feature = "json-schema")]

mod support;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use futures::StreamExt;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::json;
use siumai_core::testing::MockLanguageModel;
use siumai_core::{
    ContentPart, Error, ErrorKind, GenerationConfig, Message, MessageRole, Model, ModelFamily,
    ReasoningEffort, StructuredOutputSchemaRules, ToolChoice, TypedProviderOptions,
};
use siumai_runtime::history::{PruneOptions, prune_messages, split_messages, validate_messages};
use siumai_runtime::tool::{
    ApprovalDecider, ApprovalDecision, ApprovalDecisionFuture, ApprovalPolicyFingerprint,
    ApprovalRequest,
};
use siumai_runtime::{
    Agent, BudgetError, BudgetKind, Conversation, Output, PrepareStepResult, RunBudget, RunEvent,
    RunOutcome, RunStatus, RunStopReason, StepOptions, StopWhen, Tool, ToolOutput, UsageCoverage,
};
use support::FixtureModel;

#[derive(Debug, PartialEq, Deserialize, JsonSchema)]
struct Answer {
    answer: String,
}

#[derive(Serialize)]
struct TestOptions {
    hint: &'static str,
}

impl TypedProviderOptions for TestOptions {
    const NAMESPACE: &'static str = "fixture";
    const MODEL_FAMILY: ModelFamily = ModelFamily::Language;
}

struct ExternalGate {
    called: Arc<AtomicUsize>,
    fingerprint: ApprovalPolicyFingerprint,
}

impl ApprovalDecider for ExternalGate {
    fn decide<'a>(&'a self, request: &'a ApprovalRequest) -> ApprovalDecisionFuture<'a> {
        assert_eq!(request.call().name(), "lookup");
        assert_eq!(request.binding().name, "lookup");
        self.called.fetch_add(1, Ordering::SeqCst);
        Box::pin(async { Ok(ApprovalDecision::AwaitExternal) })
    }

    fn fingerprint(&self) -> &ApprovalPolicyFingerprint {
        &self.fingerprint
    }
}

fn answer_models() -> (FixtureModel, FixtureModel) {
    let primary = MockLanguageModel::new()
        .with_provider_id("fixture")
        .with_model_id("first")
        .with_tool_call_id("discovery", "search_tools", json!({"query": "inventory"}));
    let next = MockLanguageModel::new()
        .with_provider_id("fixture")
        .with_model_id("second")
        .with_tool_call_id("lookup-1", "lookup", json!({}))
        .with_chunks([r#"{"answer":"unverified""#, " trailing"])
        .with_chunks([r#"{"answer":"veri"#, r#"fied"}"#]);
    (
        FixtureModel::new(primary, StructuredOutputSchemaRules::generic()),
        FixtureModel::new(next, StructuredOutputSchemaRules::generic()),
    )
}

fn a_tool(name: &str) -> Tool {
    Tool::dynamic_unvalidated(
        name,
        "An available tool",
        json!({"type": "object"}),
        |_, _| async { Ok(ToolOutput::text("ok")) },
    )
}

#[tokio::test]
async fn both_agent_modes_share_preparation_discovery_approval_repair_and_commit() {
    for streaming in [false, true] {
        let (primary, secondary) = answer_models();
        let stages = Arc::new(Mutex::new(Vec::new()));
        let approvals = Arc::new(AtomicUsize::new(0));
        let executed = Arc::new(AtomicUsize::new(0));
        let mark = |name| {
            let stages = stages.clone();
            move || stages.lock().unwrap().push(name)
        };
        let agent = Agent::builder(primary.clone())
            .instructions("Check the inventory.")
            .with_provider_option(&TestOptions { hint: "default" })
            .temperature(0.2)
            .max_tokens(80)
            .reasoning(ReasoningEffort::Low)
            .budget(
                RunBudget::builder()
                    .max_steps(8)
                    .max_structured_output_bytes(128)
                    .build()
                    .unwrap(),
            )
            .max_steps(4)
            .tool(a_tool("unused"))
            .deferred_tool_with_keywords(
                Tool::dynamic_unvalidated("lookup", "Find stock", json!({"type":"object"}), {
                    let executed = executed.clone();
                    move |_, _| {
                        executed.fetch_add(1, Ordering::SeqCst);
                        async { Ok(ToolOutput::text("in stock")) }
                    }
                })
                .needs_approval()
                .with_revision("inventory-v2"),
                ["inventory"],
            )
            .approval_decider(Arc::new(ExternalGate {
                called: approvals.clone(),
                fingerprint: ApprovalPolicyFingerprint::new("inventory.gate").unwrap(),
            }))
            .prepare_step({
                let secondary = secondary.clone();
                move |context| {
                    let secondary = secondary.clone();
                    async move {
                        tokio::task::yield_now().await;
                        let mut overrides = PrepareStepResult::new();
                        if context.step_index > 0 {
                            overrides = overrides.with_model(secondary.clone());
                        }
                        if context.step_index == 1 {
                            let split = split_messages(&context.messages, 1);
                            assert_eq!(split.older.len(), 2);
                            let compacted = prune_messages(
                                &context.messages,
                                PruneOptions {
                                    keep_last_exchanges: 1,
                                    drop_older_exchanges: true,
                                    ..PruneOptions::default()
                                },
                            );
                            overrides = overrides
                                .with_messages(compacted)
                                .with_active_tools(["lookup"])
                                .with_system("Use the inventory lookup.")
                                .with_generation(GenerationConfig::default().with_temperature(0.3));
                        }
                        if context.is_repair {
                            let options = StepOptions::default().with_provider_options(
                                &secondary,
                                &TestOptions { hint: "repair" },
                            )?;
                            overrides = overrides
                                .with_provider_options(options)
                                .with_active_tools(["lookup"])
                                .with_tool_choice(ToolChoice::Named {
                                    name: "lookup".into(),
                                });
                        }
                        Ok(overrides)
                    }
                }
            })
            .on_start({
                let mark = mark("start");
                move |_| mark()
            })
            .on_step_start({
                let mark = mark("step_start");
                move |_| mark()
            })
            .on_tool_start({
                let mark = mark("tool_start");
                move |_| mark()
            })
            .on_tool_end({
                let mark = mark("tool_end");
                move |_| mark()
            })
            .on_step_finish({
                let mark = mark("step_finish");
                move |_| mark()
            })
            .on_finish({
                let stages = stages.clone();
                move |event| {
                    stages.lock().unwrap().push(match event.status {
                        RunStatus::Suspended => "suspended",
                        RunStatus::Completed => "completed",
                        _ => panic!("unexpected settlement"),
                    })
                }
            })
            .output(
                Output::object::<Answer>()
                    .repair_once()
                    .with_provisional_preview(true),
            )
            .build()
            .unwrap();
        let messages = vec![
            Message::system("Saved instructions"),
            Message::user("Previous question"),
            Message::assistant("Previous answer"),
            Message::user("Check stock"),
        ];
        let suspended = if streaming {
            let mut stream = agent.stream(messages).await.unwrap();
            let mut requested = 0;
            while let Some(event) = stream.full_stream().next().await {
                if let RunEvent::ApprovalRequested { request } = event.unwrap() {
                    assert_eq!(request.call_id(), "lookup-1");
                    requested += 1;
                }
            }
            assert_eq!(requested, 1);
            stream.finish().await.unwrap()
        } else {
            agent.generate(messages).await.unwrap()
        };
        let RunOutcome::Suspended(suspension) = suspended else {
            panic!("approval must suspend");
        };
        assert_eq!(suspension.pending_requests()[0].call_id(), "lookup-1");
        assert_eq!(suspension.continuation().remaining_steps(), 2);
        assert_eq!(suspension.report().budget().pending_approvals(), 1);
        assert_eq!(suspension.report().steps().len(), 1);
        assert_eq!(approvals.load(Ordering::SeqCst), 1);
        assert_eq!(executed.load(Ordering::SeqCst), 0);
        let decisions = [("lookup-1", ApprovalDecision::Approve)];
        let mut repair_events = Vec::new();
        let outcome = if streaming {
            let mut stream = suspension.resume_stream(decisions).unwrap();
            while let Some(event) = stream.full_stream().next().await {
                match event.unwrap() {
                    RunEvent::ApprovalDecided { approved: true, .. } => {
                        repair_events.push("approved")
                    }
                    RunEvent::ProvisionalOutput { attempt: 2, value }
                        if value == json!({"answer":"unverified"})
                            && !repair_events.contains(&"preview") =>
                    {
                        repair_events.push("preview")
                    }
                    RunEvent::RepairStarted { attempt: 3, .. } => repair_events.push("repair"),
                    RunEvent::StepStarted {
                        index: 3,
                        is_repair: true,
                        ..
                    } => repair_events.push("repair_step"),
                    RunEvent::OutputValidated { attempt: 3, value } => {
                        assert_eq!(value, json!({"answer":"verified"}));
                        repair_events.push("validated");
                    }
                    RunEvent::TextDelta { delta, .. } => {
                        assert_eq!(delta, r#"{"answer":"verified"}"#);
                        repair_events.push("text");
                    }
                    RunEvent::Terminal {
                        status: RunStatus::Completed,
                        ..
                    } => repair_events.push("terminal"),
                    _ => {}
                }
            }
            stream.finish().await.unwrap()
        } else {
            suspension.resume(decisions).await.unwrap()
        };
        if streaming {
            assert_eq!(
                repair_events,
                [
                    "approved",
                    "preview",
                    "repair",
                    "repair_step",
                    "validated",
                    "text",
                    "terminal"
                ]
            );
        }
        let RunOutcome::Completed(result) = &outcome else {
            panic!("resumed run must complete");
        };
        assert_eq!(
            result.output,
            Answer {
                answer: "verified".into()
            }
        );
        assert_eq!(result.budget().model_steps(), 4);
        assert_eq!(result.budget().pending_approvals(), 0);
        assert_eq!(result.usage_summary().coverage(), UsageCoverage::Unknown);
        assert_eq!(result.steps().len(), 4);
        assert!(result.steps()[3].is_repair());
        assert_eq!(result.executed_descriptor(), Some(secondary.descriptor()));
        assert_eq!(executed.load(Ordering::SeqCst), 1);
        assert_eq!(primary.mock.recorded_tools_disabled(), [false]);
        assert_eq!(
            secondary.mock.recorded_tools_disabled(),
            [false, false, true]
        );
        let requests = secondary.mock.recorded_requests();
        assert_eq!(
            requests[0]
                .tools
                .iter()
                .map(|tool| tool.name())
                .collect::<Vec<_>>(),
            ["lookup"]
        );
        assert_eq!(requests[0].generation.temperature, Some(0.3));
        assert_eq!(requests[0].generation.max_output_tokens, Some(80));
        assert_eq!(requests[0].generation.reasoning, Some(ReasoningEffort::Low));
        assert_eq!(
            requests[0].messages[0],
            Message::system("Use the inventory lookup.")
        );
        assert!(
            !requests[0]
                .messages
                .contains(&Message::user("Previous question"))
        );
        assert!(requests[2].tools.is_empty());
        assert_eq!(requests[2].tool_choice, Some(ToolChoice::None));
        for (model, expected) in [
            (&primary, vec!["default"]),
            (&secondary, vec!["default", "default", "repair"]),
        ] {
            let options = model.options.lock().unwrap();
            let actual: Vec<_> = options
                .iter()
                .map(|option| {
                    option
                        .provider_options_for(model)
                        .unwrap()
                        .typed()
                        .next()
                        .unwrap()
                        .value()["hint"]
                        .as_str()
                        .unwrap()
                })
                .collect();
            assert_eq!(actual, expected);
            assert!(
                model
                    .mock
                    .recorded_calls()
                    .iter()
                    .all(|call| call.is_stream == streaming)
            );
        }
        assert_eq!(
            *stages.lock().unwrap(),
            [
                "start",
                "step_start",
                "tool_start",
                "tool_end",
                "step_finish",
                "step_start",
                "suspended",
                "tool_start",
                "tool_end",
                "step_finish",
                "step_start",
                "step_finish",
                "step_start",
                "step_finish",
                "completed"
            ]
        );
        let mut conversation = Conversation::new();
        conversation.commit(&outcome).unwrap();
        assert_eq!(conversation.messages(), result.messages());
        assert_eq!(
            conversation.messages()[0],
            Message::system("Saved instructions")
        );
        assert_eq!(
            conversation.messages().last(),
            Some(&Message::assistant(r#"{"answer":"verified"}"#))
        );
        validate_messages(conversation.messages()).unwrap();
    }
}

#[tokio::test]
async fn all_predicates_are_semantic_and_step_budget_enforces_a_separate_cap() {
    for matches in [false, true] {
        let model = MockLanguageModel::new()
            .with_tool_call_id("first", "lookup", json!({}))
            .with_tool_call_id("second", "lookup", json!({}))
            .with_tool_call_id("third", "lookup", json!({}));
        let agent = Agent::builder(model.clone())
            .tool(a_tool("lookup"))
            .max_steps(3)
            .stop_when(StopWhen::all([
                StopWhen::has_tool_call("lookup"),
                StopWhen::custom(move |step| matches && step.steps_completed >= 2),
            ]))
            .build()
            .unwrap();
        let stopped = agent.generate("Check stock").await.unwrap();
        let RunOutcome::Stopped(stopped) = stopped else {
            panic!("expected a stop");
        };
        let expected_steps = if matches { 2 } else { 3 };
        assert_eq!(stopped.report.steps().len(), expected_steps);
        assert_eq!(model.call_count(), expected_steps);
        if matches {
            assert_eq!(stopped.reason, RunStopReason::Predicate);
        } else {
            assert_eq!(
                stopped.reason,
                RunStopReason::Budget(BudgetError::Exceeded {
                    kind: BudgetKind::ModelSteps,
                    actual: 4,
                    maximum: 3,
                })
            );
        }
        validate_messages(stopped.report.messages()).unwrap();
        assert_eq!(stopped.report.total_usage().total_tokens.value(), None);
    }
}

#[tokio::test]
async fn a_step_commits_one_grouped_tool_message_in_call_order() {
    let model = MockLanguageModel::new()
        .with_tool_calls(
            [
                siumai_core::ToolCall::local("z", "first", json!({})).unwrap(),
                siumai_core::ToolCall::local("a", "second", json!({})).unwrap(),
            ]
            .to_vec(),
        )
        .with_text("Done");
    let result = Agent::builder(model.clone())
        .tools([a_tool("first"), a_tool("second")])
        .build()
        .unwrap()
        .stream("Call both")
        .await
        .unwrap()
        .finish()
        .await
        .unwrap()
        .into_completed()
        .unwrap();
    for history in [result.messages(), &model.last_request().unwrap().messages] {
        let tool_messages: Vec<_> = history
            .iter()
            .filter(|message| message.role() == MessageRole::Tool)
            .collect();
        assert_eq!(tool_messages.len(), 1);
        let ids: Vec<_> = tool_messages[0]
            .content()
            .iter()
            .map(|part| match part.content() {
                ContentPart::ToolResult(result) => result.call_id.as_str(),
                _ => panic!("unexpected part"),
            })
            .collect();
        assert_eq!(ids, ["z", "a"]);
        validate_messages(history).unwrap();
    }
}

#[tokio::test]
async fn invalid_frozen_approval_decisions_fail_before_any_tool_dispatch() {
    for decisions in [
        vec![],
        vec![("outside", ApprovalDecision::Approve)],
        vec![
            ("guarded", ApprovalDecision::Approve),
            ("guarded", ApprovalDecision::Approve),
        ],
        vec![("guarded", ApprovalDecision::AwaitExternal)],
    ] {
        let model = MockLanguageModel::new().with_tool_call_id("guarded", "check", json!({}));
        let tool =
            Tool::dynamic_unvalidated("check", "Check", json!({"type": "object"}), |_, _| async {
                panic!("invalid decisions must never reach the tool")
            })
            .needs_approval();
        let outcome = Agent::builder(model.clone())
            .tool(tool)
            .build()
            .unwrap()
            .generate("Check")
            .await
            .unwrap();
        let RunOutcome::Suspended(suspended) = outcome else {
            panic!("expected suspension");
        };
        assert_eq!(
            suspended.resume(decisions).await.unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
        assert_eq!(model.call_count(), 1);
    }
}

#[tokio::test]
async fn async_preparation_errors_reach_the_host_before_first_model_call() {
    let model = MockLanguageModel::new().with_text("unused");
    let agent = Agent::builder(model.clone())
        .prepare_step(|_| async { Err(Error::configuration("history unavailable")) })
        .build()
        .unwrap();
    let errors = [
        agent.generate("go").await.unwrap_err(),
        agent.stream("go").await.unwrap_err(),
    ];
    for error in errors {
        assert_eq!(error.message(), "history unavailable");
    }
    assert_eq!(model.call_count(), 0);
}

#[tokio::test]
async fn an_external_denial_preserves_the_frozen_call_and_honors_the_outcome_policy() {
    for continue_after_denial in [false, true] {
        let model = MockLanguageModel::new()
            .with_tool_call_id("guarded", "lookup", json!({}))
            .with_text("Skipped lookup");
        let tool = Tool::dynamic_unvalidated(
            "lookup",
            "Look up inventory",
            json!({"type":"object"}),
            |_, _| async { panic!("a denied tool must never dispatch") },
        )
        .needs_approval()
        .with_revision("lookup-v4");
        let identity = tool.as_binding().unwrap().identity().clone();
        let action = if continue_after_denial {
            siumai_runtime::ToolOutcomeAction::Continue
        } else {
            siumai_runtime::ToolOutcomeAction::Stop
        };
        let agent = Agent::builder(model.clone())
            .tool(tool)
            .tool_outcome_policy(siumai_runtime::ToolOutcomePolicy::default().with_denied(action))
            .build()
            .unwrap();
        let paused = agent.generate("Check inventory").await.unwrap();
        let RunOutcome::Suspended(suspension) = paused else {
            panic!("the run must pause");
        };
        assert_eq!(suspension.pending_requests()[0].binding(), &identity);
        assert_eq!(suspension.report().budget().pending_approvals(), 1);
        let mut resumed = suspension
            .resume_stream([(
                "guarded",
                ApprovalDecision::deny("Inventory is private").unwrap(),
            )])
            .unwrap();
        let events = resumed
            .full_stream()
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        assert!(matches!(
            events[0],
            RunEvent::ApprovalDecided {
                approved: false,
                ..
            }
        ));
        let outcome = resumed.finish().await.unwrap();
        let denial = siumai_core::ToolOutcome::Denied {
            reason: "Inventory is private".into(),
        };
        assert_eq!(
            outcome.report().steps()[0].tool_results()[0].outcome,
            denial
        );
        assert_eq!(outcome.report().budget().pending_approvals(), 0);
        validate_messages(outcome.report().messages()).unwrap();
        if continue_after_denial {
            assert_eq!(outcome.into_completed().unwrap().text, "Skipped lookup");
            assert_eq!(model.call_count(), 2);
        } else {
            let RunOutcome::Stopped(stopped) = outcome else {
                panic!("denial must stop this run");
            };
            assert_eq!(
                stopped.reason,
                RunStopReason::ToolOutcome {
                    call_id: "guarded".into(),
                    outcome: denial
                }
            );
            assert_eq!(model.call_count(), 1);
        }
    }
}

#[tokio::test]
async fn cancellation_while_suspended_prevents_dispatch_after_approval() {
    let model = MockLanguageModel::new().with_tool_call_id("guarded", "lookup", json!({}));
    let cancellation = siumai_core::Cancellation::new();
    let tool = Tool::dynamic_unvalidated(
        "lookup",
        "Look up inventory",
        json!({"type":"object"}),
        |_, _| async { panic!("a cancelled run must never dispatch") },
    )
    .needs_approval();
    let paused = Agent::builder(model.clone())
        .tool(tool)
        .cancellation(cancellation.clone())
        .build()
        .unwrap()
        .stream("Check inventory")
        .await
        .unwrap()
        .finish()
        .await
        .unwrap();
    let RunOutcome::Suspended(suspension) = paused else {
        panic!("the run must pause");
    };
    cancellation.cancel();
    let error = suspension
        .resume([("guarded", ApprovalDecision::Approve)])
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Cancelled);
    assert_eq!(model.call_count(), 1);
}
