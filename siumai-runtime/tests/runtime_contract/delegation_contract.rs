use std::sync::Arc;
use std::time::Duration;

use serde_json::{Value, json};
use siumai_core::testing::MockLanguageModel;
use siumai_core::{
    Cancellation, ContentPart, Error, ErrorKind, LanguageCompletionReason,
    LanguageIncompleteReason, LanguageResponse, Message, ToolCall, ToolOutcome, Usage,
};
use siumai_runtime::tool::{
    ApprovalDecider, ApprovalDecision, ApprovalDecisionFuture, ApprovalPolicyFingerprint,
    ApprovalRequest, ToolConcurrency, ToolEffect, ToolExecutionError,
};
use siumai_runtime::{
    Agent, IndeterminateEffect, InvalidArgumentsPolicy, Output, RunOutcome, RunStopReason,
    StopWhen, Tool, ToolOutcomeAction, ToolOutcomePolicy, generate_text,
};
use tokio::sync::Notify;

fn parent_model(arguments: Value) -> MockLanguageModel {
    MockLanguageModel::new().with_tool_call_id("delegate-1", "delegate", arguments)
}

async fn delegate_once(tool: Tool, max_steps: u32) -> ToolOutcome {
    let outcome = generate_text(parent_model(json!({"prompt": "child question"})))
        .prompt("delegate")
        .tool(tool)
        .max_steps(max_steps)
        .stop_when(StopWhen::has_tool_call("delegate"))
        .await
        .unwrap();
    let RunOutcome::Stopped(stopped) = outcome else {
        panic!("call predicate should end the parent");
    };
    assert_eq!(stopped.reason, RunStopReason::Predicate);
    stopped.report.steps()[0].tool_results()[0].outcome.clone()
}

struct AutoApprove(ApprovalPolicyFingerprint);

impl ApprovalDecider for AutoApprove {
    fn decide<'a>(&'a self, request: &'a ApprovalRequest) -> ApprovalDecisionFuture<'a> {
        assert_eq!(request.call_id(), "delegate-1");
        Box::pin(async { Ok(ApprovalDecision::Approve) })
    }
    fn fingerprint(&self) -> &ApprovalPolicyFingerprint {
        &self.0
    }
}

#[tokio::test]
async fn agent_tools_validate_a_prompt_and_can_freeze_the_delegation_for_approval() {
    let model = MockLanguageModel::new().with_text("nested answer");
    let child = Agent::builder(model.clone())
        .instructions("Answer independently")
        .build()
        .unwrap();
    let tool = child
        .as_tool("delegate", "Ask another agent")
        .read_only()
        .parallel_safe()
        .needs_approval();
    let binding = tool.as_binding().unwrap();
    assert_eq!(binding.effect(), ToolEffect::ReadOnly);
    assert!(matches!(
        binding.concurrency(),
        ToolConcurrency::SafeParallel { .. }
    ));
    let schema = binding.spec().input_schema();
    assert_eq!(
        schema["properties"],
        json!({
            "prompt": {
                "type": "string",
                "description": "The task or question for the delegated agent."
            }
        })
    );
    assert_eq!(schema["required"], json!(["prompt"]));
    assert_eq!(schema["additionalProperties"], false);

    for invalid in [
        json!({}),
        json!(["hello"]),
        json!({"prompt": 42}),
        json!({"prompt": "ok", "extra": true}),
    ] {
        // Default v0.13.0 policy yields a recoverable ExecutionFailed outcome without running the child.
        let outcome = generate_text(parent_model(invalid.clone()))
            .prompt("delegate")
            .tool(tool.clone())
            .tool_outcome_policy(
                ToolOutcomePolicy::default().with_execution_failed(ToolOutcomeAction::Stop),
            )
            .await
            .unwrap();
        let RunOutcome::Stopped(stopped) = outcome else {
            panic!("stop_on_failure should halt after invalid delegated tool arguments");
        };
        assert!(matches!(
            stopped.report.steps()[0].tool_results()[0].outcome,
            ToolOutcome::ExecutionFailed { .. }
        ));

        // Explicit Fatal policy fails the run with ErrorKind::Tool.
        let error = generate_text(parent_model(invalid))
            .prompt("delegate")
            .tool(tool.clone())
            .tool_outcome_policy(
                ToolOutcomePolicy::default().with_invalid_arguments(InvalidArgumentsPolicy::Fatal),
            )
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Tool);
    }
    assert!(model.recorded_requests().is_empty());

    let outcome = generate_text(parent_model(json!({"prompt": "child question"})))
        .prompt("delegate")
        .tool(tool)
        .approval_decider(Arc::new(AutoApprove(
            ApprovalPolicyFingerprint::new("approve-delegate.v1").unwrap(),
        )))
        .stop_when(StopWhen::has_tool_call("delegate"))
        .await
        .unwrap();
    let RunOutcome::Stopped(stopped) = outcome else {
        panic!("call predicate should end the parent");
    };
    assert_eq!(
        stopped.report.steps()[0].tool_results()[0].outcome,
        ToolOutcome::Success {
            value: json!("nested answer")
        }
    );
    assert_eq!(
        model.last_request().unwrap().messages,
        [
            Message::system("Answer independently"),
            Message::user("child question")
        ]
    );
}

#[tokio::test]
async fn delegation_masks_provider_errors_and_refuses_incomplete_answers() {
    let model =
        MockLanguageModel::new().with_error(Error::new(ErrorKind::Provider, "private diagnostic"));
    assert_eq!(
        delegate_once(Agent::new(model).as_tool("delegate", "delegate"), 3).await,
        ToolOutcome::ExecutionFailed {
            message: "tool execution failed".into(),
            retryable: false,
            details: None
        }
    );
    let response = LanguageResponse::incomplete(
        vec![ContentPart::text("private unfinished answer")],
        LanguageIncompleteReason::MaxOutputTokens,
        Usage::default(),
    )
    .unwrap();
    let model = MockLanguageModel::new().with_response(response);
    assert_eq!(
        delegate_once(Agent::new(model).as_tool("delegate", "delegate"), 3).await,
        ToolOutcome::ExecutionFailed {
            message: "delegated agent did not complete cleanly".into(),
            retryable: false,
            details: None
        }
    );
}

#[tokio::test]
async fn delegated_repair_charges_the_shared_step_budget() {
    for maximum in [2, 3] {
        let model = MockLanguageModel::new()
            .with_text("invalid JSON")
            .with_json(json!({"verified": true}));
        let child = Agent::builder(model.clone())
            .output(Output::json().repair_once())
            .build()
            .unwrap();
        let outcome = delegate_once(child.as_tool("delegate", "delegate"), maximum).await;
        if maximum == 2 {
            assert_eq!(model.call_count(), 1);
            assert_eq!(
                outcome,
                ToolOutcome::ExecutionFailed {
                    message: "delegated agent exceeded its run budget".into(),
                    retryable: false,
                    details: None,
                }
            );
        } else {
            assert_eq!(model.call_count(), 2);
            assert_eq!(
                outcome,
                ToolOutcome::Success {
                    value: json!(r#"{"verified":true}"#)
                }
            );
        }
    }
}

#[tokio::test]
async fn cancelling_a_parent_retains_the_interrupted_child_write_identity() {
    for streaming in [false, true] {
        let entered = Arc::new(Notify::new());
        let write = Tool::dynamic_unvalidated("write", "write", json!({"type": "object"}), {
            let entered = entered.clone();
            move |_, _| {
                entered.notify_one();
                std::future::pending()
            }
        });
        let fingerprint = write.as_binding().unwrap().identity().fingerprint.clone();
        let child = Agent::builder(MockLanguageModel::new().with_tool_call_id(
            "child-write",
            "write",
            json!({}),
        ))
        .tool(write)
        .build()
        .unwrap();
        let outer = Agent::builder(parent_model(json!({"prompt": "child question"})))
            .tool(child.as_tool("delegate", "delegate").read_only())
            .build()
            .unwrap();
        let cancellation = Cancellation::new();
        let task = tokio::spawn({
            let cancellation = cancellation.clone();
            async move {
                if streaming {
                    outer
                        .stream("delegate")
                        .cancellation(cancellation)
                        .await
                        .unwrap()
                        .finish()
                        .await
                } else {
                    outer.generate("delegate").cancellation(cancellation).await
                }
            }
        });
        tokio::time::timeout(Duration::from_secs(3), entered.notified())
            .await
            .unwrap();
        cancellation.cancel();
        let error = tokio::time::timeout(Duration::from_secs(3), task)
            .await
            .unwrap()
            .unwrap()
            .unwrap_err();
        let effect = IndeterminateEffect::from_error(&error)
            .expect("the interrupted child write is indeterminate");
        assert_eq!(effect.call_id, "child-write");
        assert_eq!(effect.binding_fingerprint, fingerprint);
        assert_eq!(effect.reason, "tool execution was cancelled after dispatch");
    }
}

#[tokio::test]
async fn fatal_parallel_tool_stop_retains_the_active_delegated_write_evidence() {
    let entered = Arc::new(Notify::new());
    let write = Tool::dynamic_unvalidated("write", "write", json!({"type": "object"}), {
        let entered = entered.clone();
        move |_, _| {
            entered.notify_one();
            std::future::pending()
        }
    });
    let fingerprint = write.as_binding().unwrap().identity().fingerprint.clone();
    let child = Agent::builder(MockLanguageModel::new().with_tool_call_id(
        "child-write",
        "write",
        json!({}),
    ))
    .tool(write)
    .build()
    .unwrap();
    let fatal =
        Tool::dynamic_unvalidated("fail", "fail", json!({"type": "object"}), move |_, _| {
            let entered = entered.clone();
            async move {
                entered.notified().await;
                Err(ToolExecutionError::fatal(Error::tool("fatal sibling")))
            }
        })
        .read_only()
        .parallel_safe();
    let response = LanguageResponse::completed(
        vec![
            ContentPart::ToolCall(ToolCall::local("failure", "fail", json!({})).unwrap()),
            ContentPart::ToolCall(
                ToolCall::local("delegate-1", "delegate", json!({"prompt": "write"})).unwrap(),
            ),
            ContentPart::ToolCall(
                ToolCall::local("not-started", "delegate", json!({"prompt": "skip"})).unwrap(),
            ),
        ],
        LanguageCompletionReason::ToolCalls,
        Usage::default(),
    )
    .unwrap();
    let agent = Agent::builder(MockLanguageModel::new().with_response(response))
        .tool(fatal)
        .tool(
            child
                .as_tool("delegate", "delegate")
                .read_only()
                .parallel_safe(),
        )
        .budget(
            siumai_runtime::RunBudget::builder()
                .max_concurrent_tools(2)
                .build()
                .unwrap(),
        )
        .on_tool_start(|event| assert_ne!(event.call.id(), "not-started"))
        .build()
        .unwrap();
    let error = tokio::time::timeout(Duration::from_secs(3), agent.generate("delegate"))
        .await
        .unwrap()
        .unwrap_err();
    let effect = IndeterminateEffect::from_error(&error).expect("retain the in-flight child write");
    assert_eq!(effect.call_id, "child-write");
    assert_eq!(effect.binding_fingerprint, fingerprint);
}
