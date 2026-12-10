#![deny(unsafe_code)]
#![cfg(feature = "json-schema")]

mod support;

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use futures::{StreamExt, TryStreamExt};
use serde_json::json;
use siumai_core::testing::MockLanguageModel;
use siumai_core::{
    CallOptions, Cancellation, Error, ErrorKind, GenerationConfig, Message,
    StructuredOutputSchemaRules, ToolChoice,
};
use siumai_runtime::{
    Agent, BudgetError, BudgetKind, Output, PrepareStepResult, RunBudget, RunEvent, RunOutcome,
    RunStatus, RunStopReason, SmoothChunking, SmoothStreamOptions, Tool, ToolOutput, stream_text,
};
use support::FixtureModel;

#[tokio::test]
async fn repair_reuses_the_selected_model_and_its_compacted_history_by_default() {
    let primary = MockLanguageModel::new().with_tool_call_id("lookup", "lookup", json!({}));
    let replacement = FixtureModel::new(
        MockLanguageModel::new()
            .with_model_id("replacement")
            .with_text("invalid JSON")
            .with_json(json!({"repaired": true})),
        StructuredOutputSchemaRules::generic(),
    );
    let deadline = Instant::now() + Duration::from_secs(5);
    let agent = Agent::builder(primary.clone())
        .instructions("Original instructions")
        .tool(Tool::dynamic_unvalidated(
            "lookup",
            "Look up a record",
            json!({"type": "object"}),
            |_, _| async { Ok(ToolOutput::text("ready")) },
        ))
        .call_options(
            CallOptions::default()
                .with_deadline(deadline)
                .with_max_attempts(2)
                .unwrap(),
        )
        .prepare_step({
            let replacement = replacement.clone();
            move |context| {
                let replacement = replacement.clone();
                async move {
                    if context.step_index == 1 {
                        Ok(PrepareStepResult::new()
                            .with_model(replacement)
                            .with_messages(vec![Message::user("compacted input")])
                            .with_system("Replacement instructions")
                            .with_generation(GenerationConfig::default().with_temperature(0.33)))
                    } else {
                        Ok(PrepareStepResult::default())
                    }
                }
            }
        })
        .max_steps(3)
        .output(Output::json().repair_once())
        .build()
        .unwrap();
    let result = agent
        .stream("discarded input")
        .await
        .unwrap()
        .finish()
        .await
        .unwrap()
        .into_completed()
        .unwrap();
    assert_eq!(result.output, json!({"repaired": true}));
    assert_eq!(primary.call_count(), 1);
    assert_eq!(result.budget().model_steps(), 3);
    assert_eq!(
        result.messages(),
        &[
            Message::user("compacted input"),
            Message::assistant(r#"{"repaired":true}"#)
        ]
    );
    let calls = replacement.mock.recorded_calls();
    assert_eq!(calls.len(), 2);
    let first = &calls[0].request;
    let repair = &calls[1].request;
    assert_eq!(repair.messages.len(), first.messages.len() + 2);
    assert_eq!(repair.messages[..2], first.messages);
    assert_eq!(
        repair.messages[0],
        Message::system("Replacement instructions")
    );
    assert_eq!(repair.messages[2], Message::assistant("invalid JSON"));
    assert_eq!(repair.generation.temperature, Some(0.33));
    assert!(repair.tools.is_empty());
    assert_eq!(repair.tool_choice, Some(ToolChoice::None));
    let options = replacement.options.lock().unwrap();
    assert!(options[1].tools_disabled());
    assert!(options.iter().all(
        |call| call.deadline() == Some(deadline) && call.retry().maximum_attempts() == Some(2)
    ));
}

#[tokio::test]
async fn structured_stream_caps_utf8_bytes_before_releasing_text_or_elements() {
    let raw = [r#"[{"title":""#, "éééé", r#""}]"#];
    let maximum = raw[0].len() + raw[1].len() - 1;
    let model = MockLanguageModel::new()
        .with_chunks(raw)
        .with_json(json!([{"title": "unused"}]));
    let mut stream = stream_text(model.clone())
        .prompt("List titles")
        .budget(
            RunBudget::builder()
                .max_structured_output_bytes(maximum)
                .build()
                .unwrap(),
        )
        .output(Output::array::<serde_json::Value>().repair_once())
        .await
        .unwrap();
    assert!(
        stream
            .element_stream()
            .try_collect::<Vec<_>>()
            .await
            .unwrap()
            .is_empty()
    );
    let outcome = stream.finish().await.unwrap();
    let RunOutcome::Stopped(stopped) = outcome else {
        panic!("expected the output byte limit");
    };
    assert_eq!(
        stopped.reason,
        RunStopReason::Budget(BudgetError::Exceeded {
            kind: BudgetKind::StructuredOutputBytes,
            actual: (raw[0].len() + raw[1].len()) as u64,
            maximum: maximum as u64,
        })
    );
    assert_eq!(stopped.report.messages(), &[Message::user("List titles")]);
    assert!(stopped.report.steps().is_empty());
    assert_eq!(stopped.report.budget().model_steps(), 1);
    assert_eq!(model.call_count(), 1);
}

#[tokio::test]
async fn repair_respects_the_same_step_budget_and_preserves_the_rejected_step() {
    let model = MockLanguageModel::new()
        .with_text("invalid JSON")
        .with_json(json!({"valid": true}));
    let mut stream = stream_text(model.clone())
        .prompt("Return JSON")
        .max_steps(1)
        .output(Output::json().repair_once())
        .await
        .unwrap();
    let events = stream.full_stream().try_collect::<Vec<_>>().await.unwrap();
    assert!(!events.iter().any(|event| matches!(
        event,
        RunEvent::TextDelta { .. } | RunEvent::RepairStarted { .. }
    )));
    assert!(matches!(
        events.last(),
        Some(RunEvent::Terminal {
            status: RunStatus::Stopped,
            ..
        })
    ));
    let RunOutcome::Stopped(stopped) = stream.finish().await.unwrap() else {
        panic!("expected a budget stop");
    };
    assert_eq!(
        stopped.reason,
        RunStopReason::Budget(BudgetError::Exceeded {
            kind: BudgetKind::ModelSteps,
            actual: 2,
            maximum: 1
        })
    );
    assert_eq!(stopped.report.steps().len(), 1);
    assert_eq!(stopped.report.messages(), &[Message::user("Return JSON")]);
    assert_eq!(model.call_count(), 1);
}

#[tokio::test]
async fn repair_requires_tool_suppression_support_before_the_second_request() {
    let model = MockLanguageModel::new()
        .with_tool_suppression(false)
        .with_text("invalid JSON")
        .with_json(json!({"valid": true}));
    let mut stream = stream_text(model.clone())
        .prompt("Return JSON")
        .output(Output::json().repair_once())
        .await
        .unwrap();
    let mut repair_started = false;
    let error = loop {
        match stream.next_event().await.expect("terminal repair failure") {
            Ok(RunEvent::RepairStarted { attempt: 1, .. }) => repair_started = true,
            Err(error) => break error,
            _ => {}
        }
    };
    assert!(repair_started);
    assert_eq!(error.kind(), ErrorKind::Unsupported);
    assert!(stream.next_event().await.is_none());
    assert_eq!(
        stream.finish().await.unwrap_err().kind(),
        ErrorKind::Unsupported
    );
    assert_eq!(model.call_count(), 1);
}

#[tokio::test]
async fn repair_handshake_failure_is_terminal_and_the_finish_callback_retains_the_report() {
    let model = MockLanguageModel::new()
        .with_text("invalid JSON")
        .with_error(Error::new(ErrorKind::Transport, "repair handshake failed"));
    let observed = Arc::new(Mutex::new(Vec::new()));
    let mut stream = stream_text(model.clone())
        .prompt("Return JSON")
        .output(Output::json().repair_once())
        .on_finish({
            let observed = observed.clone();
            move |event| {
                assert_eq!(event.status, RunStatus::Failed);
                assert_eq!(event.error.unwrap().kind(), ErrorKind::Transport);
                assert_eq!(event.steps.len(), 1);
                assert_eq!(event.report.budget().model_steps(), 2);
                assert_eq!(event.report.messages(), &[Message::user("Return JSON")]);
                observed.lock().unwrap().push(event.status);
            }
        })
        .await
        .unwrap();
    let error = stream
        .full_stream()
        .try_collect::<Vec<_>>()
        .await
        .unwrap_err();
    assert_eq!(error.message(), "repair handshake failed");
    assert!(stream.next_event().await.is_none());
    assert_eq!(
        stream.finish().await.unwrap_err().kind(),
        ErrorKind::Transport
    );
    assert_eq!(*observed.lock().unwrap(), [RunStatus::Failed]);
    assert_eq!(model.call_count(), 2);
}

#[tokio::test]
async fn cancelling_a_repair_before_its_model_call_preserves_the_first_step() {
    let cancellation = Cancellation::new();
    let model = MockLanguageModel::new()
        .with_text("invalid JSON")
        .with_json(json!({"valid": true}));
    let mut stream = stream_text(model.clone())
        .prompt("Return JSON")
        .output(Output::json().repair_once())
        .cancellation(cancellation.clone())
        .on_finish(|event| {
            assert_eq!(event.status, RunStatus::Failed);
            assert_eq!(event.steps.len(), 1);
            assert_eq!(event.report.budget().model_steps(), 1);
        })
        .await
        .unwrap();
    while let Some(event) = stream.next_event().await {
        if matches!(event.unwrap(), RunEvent::RepairStarted { .. }) {
            cancellation.cancel();
            break;
        }
    }
    assert_eq!(
        stream.finish().await.unwrap_err().kind(),
        ErrorKind::Cancelled
    );
    assert_eq!(model.call_count(), 1);
}

#[tokio::test]
async fn smooth_and_full_views_advance_the_same_cursor_as_finish() {
    let model = MockLanguageModel::new().with_chunks(["First ", "second"]);
    let mut stream = stream_text(model.clone()).prompt("Ready?").await.unwrap();
    assert!(matches!(
        stream.full_stream().next().await.unwrap().unwrap(),
        RunEvent::Started { .. }
    ));
    let options = SmoothStreamOptions {
        chunking: SmoothChunking::Word,
        ..SmoothStreamOptions::default()
    };
    let chunks = stream
        .smooth_text_stream(options)
        .try_collect::<Vec<_>>()
        .await
        .unwrap();
    assert_eq!(chunks.concat(), "First second");
    assert!(stream.next_event().await.is_none());
    assert_eq!(
        stream
            .finish()
            .await
            .unwrap()
            .into_completed()
            .unwrap()
            .text,
        "First second"
    );
    assert_eq!(model.call_count(), 1);
}
