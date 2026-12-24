use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use serde_json::json;
use siumai_core::middleware::{CacheMiddleware, wrap_language_model};
use siumai_core::testing::MockLanguageModel;
use siumai_core::{
    ContentPart, ErrorKind, LanguageCompletionReason, LanguageResponse, LanguageStreamEvent,
    LanguageTermination, Message, MessageRole, ModelDescriptor, ModelFamily, ModelId,
    OpaqueProviderItem, ProtocolId, ProviderId, ProviderProvenance, ReplayDomain, ReplayDomainId,
    StreamTerminal, ToolCall, Usage, UsageUpdate,
};
use siumai_runtime::history::ProjectionPolicy;
use siumai_runtime::tool::ApprovalDecision;
use siumai_runtime::{
    Agent, BudgetError, BudgetKind, Conversation, Output, PrepareStepResult, RunBudget, RunEvent,
    RunOutcome, RunStopReason, StepResetReason, StopWhen, Tool, ToolOutput, generate_text,
    stream_text,
};

fn opaque_for(descriptor: &ModelDescriptor, kind: &str) -> OpaqueProviderItem {
    OpaqueProviderItem::new(
        ProviderProvenance::from_scope(descriptor.scope(), descriptor.model().clone())
            .expect("valid provenance"),
        kind,
        json!({"state": "native"}),
    )
    .expect("valid opaque item")
}

#[tokio::test]
async fn streaming_authoritative_refusal_emits_step_reset_and_settles_once() {
    let refusal = LanguageResponse::completed(
        vec![ContentPart::Refusal {
            reason: Some("declined".to_owned()),
        }],
        LanguageCompletionReason::Refusal,
        Usage::default().with_input_tokens(3).with_output_tokens(1),
    )
    .unwrap();
    let model = MockLanguageModel::new().with_stream_events(vec![
        Ok(LanguageStreamEvent::TextStart { id: "t0".into() }),
        Ok(LanguageStreamEvent::TextDelta {
            id: "t0".into(),
            delta: "draft".into(),
        }),
        Ok(LanguageStreamEvent::TextEnd { id: "t0".into() }),
        Ok(LanguageStreamEvent::Refusal {
            reason: Some("declined".into()),
        }),
        Ok(LanguageStreamEvent::Usage(UsageUpdate::snapshot(
            Usage::default().with_input_tokens(3).with_output_tokens(1),
        ))),
        Ok(LanguageStreamEvent::Terminal(StreamTerminal::Completed {
            response: Box::new(refusal),
        })),
    ]);

    let mut stream = stream_text(model).prompt("test").await.unwrap();
    let mut events = Vec::new();
    while let Some(event) = stream.next_event().await {
        events.push(event.unwrap());
    }
    assert!(events.iter().any(|event| matches!(
        event,
        RunEvent::StepReset {
            step: 0,
            reason: StepResetReason::AuthoritativeRefusal
        }
    )));
    let result = stream.finish().await.unwrap().into_completed().unwrap();
    assert_eq!(
        result.finish_reason,
        LanguageTermination::Completed(LanguageCompletionReason::Refusal)
    );
    assert!(result.text.is_empty());
    assert_eq!(result.total_usage().input_tokens.value(), Some(3));
    assert_eq!(result.total_usage().output_tokens.value(), Some(1));
    assert_eq!(result.steps().len(), 1);
}

#[tokio::test]
async fn streaming_refusal_without_prior_draft_does_not_emit_step_reset() {
    let refusal = LanguageResponse::completed(
        vec![ContentPart::Refusal {
            reason: Some("declined".to_owned()),
        }],
        LanguageCompletionReason::Refusal,
        Usage::default().with_output_tokens(1),
    )
    .unwrap();
    let model = MockLanguageModel::new().with_stream_events(vec![
        Ok(LanguageStreamEvent::Refusal {
            reason: Some("declined".into()),
        }),
        Ok(LanguageStreamEvent::Terminal(StreamTerminal::Completed {
            response: Box::new(refusal),
        })),
    ]);
    let mut stream = stream_text(model).prompt("test").await.unwrap();
    let mut saw_reset = false;
    while let Some(event) = stream.next_event().await {
        if matches!(event.unwrap(), RunEvent::StepReset { .. }) {
            saw_reset = true;
        }
    }
    assert!(!saw_reset);
    let result = stream.finish().await.unwrap().into_completed().unwrap();
    assert_eq!(
        result.finish_reason,
        LanguageTermination::Completed(LanguageCompletionReason::Refusal)
    );
    assert!(result.text.is_empty());
}

#[tokio::test]
async fn ordinary_stop_with_divergent_stream_text_still_fails_as_protocol_violation() {
    let terminal = LanguageResponse::completed(
        vec![ContentPart::text("something else")],
        LanguageCompletionReason::Stop,
        Usage::default(),
    )
    .unwrap();
    let model = MockLanguageModel::new().with_stream_events(vec![
        Ok(LanguageStreamEvent::TextStart { id: "t0".into() }),
        Ok(LanguageStreamEvent::TextDelta {
            id: "t0".into(),
            delta: "draft".into(),
        }),
        Ok(LanguageStreamEvent::TextEnd { id: "t0".into() }),
        Ok(LanguageStreamEvent::Terminal(StreamTerminal::Completed {
            response: Box::new(terminal),
        })),
    ]);
    let stream = stream_text(model).prompt("test").await.unwrap();
    let error = stream.finish().await.unwrap_err();
    assert_eq!(error.kind(), ErrorKind::ProtocolViolation);
    assert_eq!(
        error.message(),
        "model stream text diverged from terminal response"
    );
}

#[tokio::test]
async fn refusal_after_completed_tool_step_resets_only_second_step() {
    let step0 = LanguageResponse::completed(
        vec![ContentPart::ToolCall(
            ToolCall::local("t1", "lookup", json!({})).unwrap(),
        )],
        LanguageCompletionReason::ToolCalls,
        Usage::default().with_total_tokens(5),
    )
    .unwrap();
    let step1_refusal = LanguageResponse::completed(
        vec![ContentPart::Refusal {
            reason: Some("policy".into()),
        }],
        LanguageCompletionReason::Refusal,
        Usage::default().with_total_tokens(4),
    )
    .unwrap();
    let model = MockLanguageModel::new()
        .with_stream_events(vec![Ok(LanguageStreamEvent::Terminal(
            StreamTerminal::Completed {
                response: Box::new(step0),
            },
        ))])
        .with_stream_events(vec![
            Ok(LanguageStreamEvent::TextStart { id: "t1".into() }),
            Ok(LanguageStreamEvent::TextDelta {
                id: "t1".into(),
                delta: "draft answer".into(),
            }),
            Ok(LanguageStreamEvent::TextEnd { id: "t1".into() }),
            Ok(LanguageStreamEvent::Refusal {
                reason: Some("policy".into()),
            }),
            Ok(LanguageStreamEvent::Terminal(StreamTerminal::Completed {
                response: Box::new(step1_refusal),
            })),
        ]);
    let tool = Tool::dynamic_with_validator(
        "lookup",
        "Lookup",
        json!({"type": "object"}),
        |_| Ok(()),
        |_, _| async { Ok(ToolOutput::text("tool-ok")) },
    );
    let mut stream = stream_text(model).prompt("ask").tool(tool).await.unwrap();
    let mut reset_steps = Vec::new();
    while let Some(event) = stream.next_event().await {
        if let RunEvent::StepReset { step, .. } = event.unwrap() {
            reset_steps.push(step);
        }
    }
    assert_eq!(reset_steps, vec![1]);
    let result = stream.finish().await.unwrap().into_completed().unwrap();
    assert_eq!(result.steps().len(), 2);
    assert_eq!(result.steps()[0].tool_results().len(), 1);
    assert!(result.text.is_empty());
    assert_eq!(result.total_usage().total_tokens.value(), Some(9));
}

#[tokio::test]
async fn repair_only_message_override_never_overwrites_committed_history() {
    // 1. Repair succeeds: original prompt stays in committed history.
    let model = MockLanguageModel::new()
        .with_text("invalid")
        .with_json(json!({"ok": true}));
    let agent = Agent::builder(model.clone())
        .prepare_step(|ctx| async move {
            Ok(if ctx.is_repair {
                PrepareStepResult::new().with_messages(vec![Message::user("repair only")])
            } else {
                PrepareStepResult::default()
            })
        })
        .output(Output::json().repair_once())
        .build()
        .unwrap();
    let outcome = agent.generate("original user turn").await.unwrap();
    assert!(matches!(outcome, RunOutcome::Completed(_)));
    let requests = model.recorded_requests();
    assert_eq!(requests[1].messages[0], Message::user("repair only"));
    let mut history = Conversation::new();
    history.commit(&outcome).unwrap();
    assert_eq!(history.messages()[0], Message::user("original user turn"));
    assert_eq!(history.messages()[1], Message::assistant(r#"{"ok":true}"#));

    // 2. Repair fails: committed history still retains original prompt.
    let fail_model = MockLanguageModel::new()
        .with_text("invalid-1")
        .with_text("invalid-2");
    let fail_agent = Agent::builder(fail_model)
        .prepare_step(|ctx| async move {
            Ok(if ctx.is_repair {
                PrepareStepResult::new().with_messages(vec![Message::user("repair only")])
            } else {
                PrepareStepResult::default()
            })
        })
        .output(Output::json().repair_once())
        .build()
        .unwrap();
    let err = fail_agent.generate("original user turn").await.unwrap_err();
    assert_eq!(err.kind(), ErrorKind::StructuredOutput);

    // 3. Repair stopped by predicate: report messages remain the original user turn.
    let stop_model = MockLanguageModel::new()
        .with_text("invalid-1")
        .with_json(json!({"ok": true}));
    let stop_agent = Agent::builder(stop_model)
        .prepare_step(|ctx| async move {
            Ok(if ctx.is_repair {
                PrepareStepResult::new().with_messages(vec![Message::user("repair only")])
            } else {
                PrepareStepResult::default()
            })
        })
        .stop_when(StopWhen::custom(|summary| summary.steps_completed >= 2))
        .output(Output::json().repair_once())
        .build()
        .unwrap();
    let stopped = stop_agent.generate("original user turn").await.unwrap();
    assert!(matches!(stopped, RunOutcome::Stopped(_)));
    assert_eq!(
        stopped.report().messages(),
        &[Message::user("original user turn")]
    );
}

#[tokio::test]
async fn cross_provider_repair_preserves_history_source_and_projects_next_turn() {
    let desc_a = ModelDescriptor::new(
        ProviderId::new("provider-a").unwrap(),
        ModelId::new("model-a").unwrap(),
        ModelFamily::Language,
    )
    .with_protocol(ProtocolId::new("proto-a").unwrap())
    .with_replay_domain(ReplayDomain::custom(
        ReplayDomainId::new("domain-a").unwrap(),
    ));
    let desc_b = ModelDescriptor::new(
        ProviderId::new("provider-b").unwrap(),
        ModelId::new("model-b").unwrap(),
        ModelFamily::Language,
    )
    .with_protocol(ProtocolId::new("proto-b").unwrap())
    .with_replay_domain(ReplayDomain::custom(
        ReplayDomainId::new("domain-b").unwrap(),
    ));

    // Turn 1 on provider A produces native opaque state in Conversation history.
    let turn1_resp = LanguageResponse::completed(
        vec![
            ContentPart::text("hello from A"),
            ContentPart::ProviderOpaque(opaque_for(&desc_a, "state-a")),
        ],
        LanguageCompletionReason::Stop,
        Usage::default(),
    )
    .unwrap();
    let model_a = MockLanguageModel::new()
        .with_descriptor(desc_a.clone())
        .with_response(turn1_resp)
        .with_text("invalid json");
    let turn2_repair_resp = LanguageResponse::completed(
        vec![
            ContentPart::text(r#"{"fixed":true}"#),
            ContentPart::ProviderOpaque(opaque_for(&desc_b, "state-b")),
        ],
        LanguageCompletionReason::Stop,
        Usage::default(),
    )
    .unwrap();
    let model_b = MockLanguageModel::new()
        .with_descriptor(desc_b.clone())
        .with_response(turn2_repair_resp);
    let model_b_arc: Arc<dyn siumai_core::LanguageModel> = Arc::new(model_b.clone());

    let mut conv = Conversation::new();
    let first = generate_text(model_a.clone())
        .prompt("turn 1")
        .await
        .unwrap();
    conv.commit(&first).unwrap();

    // Turn 2: fails on A, repairs on B with custom repair messages.
    let repair_model = model_b_arc.clone();
    let turn2_agent = Agent::builder(model_a.clone())
        .projection_policy(ProjectionPolicy::BestEffort)
        .prepare_step(move |ctx| {
            let repair_model = repair_model.clone();
            async move {
                Ok(if ctx.is_repair {
                    PrepareStepResult::new()
                        .with_model(repair_model)
                        .with_messages(vec![Message::user("repair prompt")])
                } else {
                    PrepareStepResult::default()
                })
            }
        })
        .output(Output::json().repair_once())
        .build()
        .unwrap();
    let second = conv.send_with_agent(&turn2_agent, "turn 2").await.unwrap();
    assert_eq!(second.output, json!({"fixed": true}));

    // Original turn-1 and turn-2 user prompts remain intact; repair-only prompt is absent;
    // provider B's opaque item was NOT mixed into provider A's native history.
    assert!(
        conv.messages()
            .iter()
            .any(|m| m == &Message::user("turn 1"))
    );
    assert!(
        conv.messages()
            .iter()
            .any(|m| m == &Message::user("turn 2"))
    );
    assert!(
        !conv
            .messages()
            .iter()
            .any(|m| m == &Message::user("repair prompt"))
    );
    let has_opaque_b = conv.messages().iter().any(|m| {
        m.content().iter().any(|p| {
            matches!(
                p.content(),
                ContentPart::ProviderOpaque(item) if item.kind() == "state-b"
            )
        })
    });
    assert!(!has_opaque_b);

    // Turn 3 on provider B with Strict projection MUST reject provider A's surviving opaque state
    // (proving history_source stayed provider A rather than being misattributed to provider B).
    let model_b_turn3 = MockLanguageModel::new()
        .with_descriptor(desc_b)
        .with_text("turn 3");
    let turn3_agent = Agent::builder(model_b_turn3)
        .projection_policy(ProjectionPolicy::Strict)
        .build()
        .unwrap();
    let err = conv
        .send_with_agent(&turn3_agent, "turn 3")
        .await
        .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::Unsupported);
}

#[tokio::test]
async fn stopped_and_parallel_tool_results_preserve_model_call_order() {
    // 1. Denied first tool + unknown second tool -> Stopped with [first, second] in both record and messages.
    let model = MockLanguageModel::new().with_tool_calls(vec![
        ToolCall::local("first", "known", json!({})).unwrap(),
        ToolCall::local("second", "unknown", json!({})).unwrap(),
    ]);
    let tool = Tool::dynamic_with_validator(
        "known",
        "Known",
        json!({"type": "object"}),
        |_| Ok(()),
        |_, _| async { Ok(ToolOutput::text("ok")) },
    )
    .needs_approval();
    let agent = Agent::builder(model).tool(tool).build().unwrap();
    let RunOutcome::Suspended(suspended) = agent.generate("Start").await.unwrap() else {
        panic!("expected suspended");
    };
    let outcome = suspended
        .resume([("first", ApprovalDecision::deny("declined").unwrap())])
        .await
        .unwrap();
    assert!(matches!(outcome, RunOutcome::Stopped(_)));
    let step_ids: Vec<_> = outcome.report().steps()[0]
        .tool_results()
        .iter()
        .map(|r| r.call_id.as_str())
        .collect();
    assert_eq!(step_ids, ["first", "second"]);
    let tool_msg = outcome
        .report()
        .messages()
        .iter()
        .find(|m| m.role() == MessageRole::Tool)
        .expect("committed tool message");
    let msg_ids: Vec<_> = tool_msg
        .content()
        .iter()
        .filter_map(|p| match p.content() {
            ContentPart::ToolResult(r) => Some(r.call_id.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(msg_ids, ["first", "second"]);

    // 2. Parallel read-only tools finishing out of order keep live completion events
    //    but settle StepRecord and committed Tool message in model order.
    let slow_first = Tool::dynamic_with_validator(
        "slow",
        "Slow read",
        json!({"type": "object"}),
        |_| Ok(()),
        |_, _| async {
            tokio::time::sleep(Duration::from_millis(40)).await;
            Ok(ToolOutput::text("slow-done"))
        },
    )
    .read_only();
    let fast_second = Tool::dynamic_with_validator(
        "fast",
        "Fast read",
        json!({"type": "object"}),
        |_| Ok(()),
        |_, _| async { Ok(ToolOutput::text("fast-done")) },
    )
    .read_only();
    let parallel_model = MockLanguageModel::new()
        .with_tool_calls(vec![
            ToolCall::local("c1", "slow", json!({})).unwrap(),
            ToolCall::local("c2", "fast", json!({})).unwrap(),
        ])
        .with_text("done");
    let mut stream = stream_text(parallel_model)
        .prompt("go")
        .tool(slow_first)
        .tool(fast_second)
        .await
        .unwrap();
    let mut live_order = Vec::new();
    while let Some(event) = stream.next_event().await {
        if let RunEvent::ToolCompleted { result, .. } = event.unwrap() {
            live_order.push(result.call_id);
        }
    }
    let completed = stream.finish().await.unwrap().into_completed().unwrap();
    assert_eq!(live_order, ["c2", "c1"]);
    let settled_order: Vec<_> = completed.report().steps()[0]
        .tool_results()
        .iter()
        .map(|r| r.call_id.as_str())
        .collect();
    assert_eq!(settled_order, ["c1", "c2"]);
}

#[tokio::test]
async fn pre_step_budget_gate_prevents_extra_model_call_and_aliases_work() {
    let first = LanguageResponse::completed(
        vec![ContentPart::ToolCall(
            ToolCall::local("t1", "lookup", json!({})).unwrap(),
        )],
        LanguageCompletionReason::ToolCalls,
        Usage::default().with_total_tokens(10),
    )
    .unwrap();
    let second = LanguageResponse::completed(
        vec![ContentPart::text("should not be called")],
        LanguageCompletionReason::Stop,
        Usage::default().with_total_tokens(1),
    )
    .unwrap();
    let model = MockLanguageModel::new()
        .with_response(first)
        .with_response(second);
    let tool = Tool::dynamic_with_validator(
        "lookup",
        "Lookup",
        json!({"type": "object"}),
        |_| Ok(()),
        |_, _| async { Ok(ToolOutput::text("ok")) },
    );
    let outcome = generate_text(model.clone())
        .prompt("start")
        .max_output_tokens(32)
        .tool(tool)
        .budget(
            RunBudget::builder()
                .max_known_total_tokens(10)
                .build()
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(model.call_count(), 1);
    assert_eq!(
        model.recorded_requests()[0].generation.max_output_tokens,
        Some(32)
    );
    assert_eq!(
        outcome.report().total_usage().total_tokens.value(),
        Some(10)
    );
    assert_eq!(outcome.report().budget().known_tokens(), 10);
    assert!(matches!(
        outcome,
        RunOutcome::Stopped(ref stop)
            if matches!(
                stop.reason,
                RunStopReason::Budget(BudgetError::Exceeded {
                    kind: BudgetKind::KnownTokens,
                    actual: 10,
                    maximum: 10,
                })
            )
    ));

    // Single-step Stop consuming exact limit still completes normally.
    let exact = LanguageResponse::completed(
        vec![ContentPart::text("exact")],
        LanguageCompletionReason::Stop,
        Usage::default().with_total_tokens(10),
    )
    .unwrap();
    let exact_model = MockLanguageModel::new().with_response(exact);
    let completed = generate_text(exact_model)
        .prompt("single")
        .budget(
            RunBudget::builder()
                .max_known_total_tokens(10)
                .build()
                .unwrap(),
        )
        .await
        .unwrap()
        .into_completed()
        .unwrap();
    assert_eq!(completed.text, "exact");
}

#[tokio::test]
async fn continuation_borrowed_validation_and_try_resume_preserve_ownership_on_bad_input() {
    let tool = Tool::dynamic_with_validator(
        "act",
        "Act",
        json!({"type": "object"}),
        |_| Ok(()),
        |_, _| async { Ok(ToolOutput::text("ran")) },
    )
    .needs_approval();
    let make_agent = || {
        let model = MockLanguageModel::new()
            .with_tool_calls(vec![
                ToolCall::local("a", "act", json!({})).unwrap(),
                ToolCall::local("b", "act", json!({})).unwrap(),
            ])
            .with_text("all done");
        Agent::builder(model).tool(tool.clone()).build().unwrap()
    };

    // 1. try_resume preserves continuation across missing, unknown, duplicate, and AwaitExternal errors.
    let RunOutcome::Suspended(suspended) = make_agent().generate("go").await.unwrap() else {
        panic!("expected suspended");
    };
    let cont = suspended.into_continuation();
    assert!(
        cont.validate_decisions([("a", ApprovalDecision::Approve)])
            .is_err()
    );
    assert!(
        cont.validate_decisions([
            ("a", ApprovalDecision::Approve),
            ("b", ApprovalDecision::Approve),
        ])
        .is_ok()
    );
    let (cont, err) = cont
        .try_resume([("a", ApprovalDecision::Approve)])
        .await
        .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidInput);
    let (cont, err) = cont
        .try_resume([
            ("a", ApprovalDecision::Approve),
            ("bogus", ApprovalDecision::Approve),
        ])
        .await
        .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidInput);
    let (cont, err) = cont
        .try_resume([
            ("a", ApprovalDecision::Approve),
            ("b", ApprovalDecision::AwaitExternal),
        ])
        .await
        .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidInput);

    let result = cont
        .try_resume([
            ("a", ApprovalDecision::Approve),
            ("b", ApprovalDecision::Approve),
        ])
        .await
        .unwrap()
        .unwrap()
        .into_completed()
        .unwrap();
    assert_eq!(result.text, "all done");

    // 2. try_resume_stream also preserves continuation on bad input and succeeds afterwards.
    let RunOutcome::Suspended(suspended) = make_agent().generate("go").await.unwrap() else {
        panic!("expected suspended");
    };
    let cont = suspended.into_continuation();
    let (cont, err) = cont
        .try_resume_stream([
            ("a", ApprovalDecision::Approve),
            ("a", ApprovalDecision::Approve),
        ])
        .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::InvalidInput);
    let stream = cont
        .try_resume_stream([
            ("a", ApprovalDecision::Approve),
            ("b", ApprovalDecision::Approve),
        ])
        .unwrap();
    let result = stream.finish().await.unwrap().into_completed().unwrap();
    assert_eq!(result.text, "all done");
}

#[tokio::test]
async fn provisional_preview_min_bytes_throttles_scans_while_preserving_final_value() {
    let payload = json!({"payload": "x".repeat(1024)}).to_string();
    let mut events = vec![Ok(LanguageStreamEvent::TextStart { id: "t0".into() })];
    for chunk in payload.as_bytes().chunks(8) {
        events.push(Ok(LanguageStreamEvent::TextDelta {
            id: "t0".into(),
            delta: std::str::from_utf8(chunk).unwrap().to_owned(),
        }));
    }
    events.push(Ok(LanguageStreamEvent::TextEnd { id: "t0".into() }));
    events.push(Ok(LanguageStreamEvent::Terminal(
        StreamTerminal::Completed {
            response: Box::new(
                LanguageResponse::completed(
                    vec![ContentPart::text(payload.clone())],
                    LanguageCompletionReason::Stop,
                    Usage::default(),
                )
                .unwrap(),
            ),
        },
    )));

    let model = MockLanguageModel::new().with_stream_events(events);
    let mut stream = stream_text(model)
        .prompt("big json")
        .output(Output::json().with_provisional_preview_min_bytes(256))
        .await
        .unwrap();
    let previews = Arc::new(AtomicUsize::new(0));
    let mut validated = None;
    while let Some(event) = stream.next_event().await {
        match event.unwrap() {
            RunEvent::ProvisionalOutput { .. } => {
                previews.fetch_add(1, Ordering::SeqCst);
            }
            RunEvent::OutputValidated { value, .. } => validated = Some(value),
            _ => {}
        }
    }
    let count = previews.load(Ordering::SeqCst);
    assert!(
        (1..=6).contains(&count),
        "expected throttled preview count in 1..=6, got {count}"
    );
    assert_eq!(validated, Some(json!({"payload": "x".repeat(1024)})));
    let completed = stream.finish().await.unwrap().into_completed().unwrap();
    assert_eq!(completed.output, json!({"payload": "x".repeat(1024)}));
}

#[tokio::test]
async fn structured_output_retries_are_not_pinned_by_default_cache_middleware() {
    let underlying = MockLanguageModel::new()
        .with_text("not JSON")
        .with_json(json!({"valid": true}));
    let model = wrap_language_model(underlying.clone()).layer(CacheMiddleware::in_memory(4));
    let run = || {
        generate_text(model.clone())
            .prompt("same")
            .temperature(0.0)
            .output(Output::json())
    };
    let first = run().await.unwrap_err();
    assert_eq!(first.kind(), ErrorKind::StructuredOutput);
    let second = run().await.unwrap().into_completed().unwrap();
    assert_eq!(second.output, json!({"valid": true}));
    assert_eq!(underlying.call_count(), 2);
}

#[tokio::test]
async fn schema_failure_retracts_only_published_drafts() {
    use siumai_core::{ExecutionOwner, LanguageIncompleteReason};
    for provider in ["anthropic", "bedrock"] {
        for (text, tool) in [(true, false), (false, true), (true, true), (false, false)] {
            let mut events = vec![Ok(LanguageStreamEvent::Started {
                id: (provider == "anthropic").then(|| "msg_test".to_owned()),
                model: Some(ModelId::new("fixture").unwrap()),
            })];
            if text {
                events.extend([
                    Ok(LanguageStreamEvent::TextStart {
                        id: "text-0".into(),
                    }),
                    Ok(LanguageStreamEvent::TextDelta {
                        id: "text-0".into(),
                        delta: "draft".into(),
                    }),
                    Ok(LanguageStreamEvent::TextEnd {
                        id: "text-0".into(),
                    }),
                ]);
            }
            if tool {
                events.extend([
                    Ok(LanguageStreamEvent::ToolInputStart {
                        id: "call-1".into(),
                        name: "lookup".into(),
                        owner: ExecutionOwner::Local,
                    }),
                    Ok(LanguageStreamEvent::ToolInputDelta {
                        id: "call-1".into(),
                        delta: if provider == "anthropic" { "{" } else { "{}" }.into(),
                    }),
                ]);
            }
            let reason = LanguageIncompleteReason::Other("schema_enforcement_failed".into());
            let usage = Usage::default().with_input_tokens(3).with_output_tokens(2);
            let response =
                LanguageResponse::incomplete(vec![], reason.clone(), usage.clone()).unwrap();
            events.push(Ok(LanguageStreamEvent::Usage(UsageUpdate::snapshot(usage))));
            events.push(Ok(LanguageStreamEvent::Terminal(
                StreamTerminal::Completed {
                    response: Box::new(response),
                },
            )));
            let model = MockLanguageModel::new()
                .with_provider_id(provider)
                .with_stream_events(events);
            let mut stream = stream_text(model).prompt("test").await.unwrap();
            let mut resets = Vec::new();
            while let Some(event) = stream.next_event().await {
                if let RunEvent::StepReset { step, reason } = event.unwrap() {
                    resets.push((step, reason));
                }
            }
            assert_eq!(resets.len(), usize::from(text || tool));
            if text || tool {
                assert_eq!(resets[0], (0, StepResetReason::SchemaEnforcementFailed));
            }
            let result = stream.finish().await.unwrap().into_completed().unwrap();
            assert_eq!(
                result.finish_reason,
                LanguageTermination::Incomplete(reason)
            );
            assert!(result.text.is_empty());
            assert_eq!(result.total_usage().input_tokens.value(), Some(3));
            assert_eq!(result.total_usage().output_tokens.value(), Some(2));
        }
    }
}
