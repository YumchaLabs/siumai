use std::borrow::Cow;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use async_trait::async_trait;
use futures::StreamExt;
use schemars::{JsonSchema, Schema, SchemaGenerator, json_schema};
use serde::{Deserialize, Serialize};
use serde_json::json;
use siumai_core::middleware::{
    DefaultSettingsMiddleware, GuardrailDecision, GuardrailMiddleware, LanguageModelMiddleware,
    NextStream, wrap_language_model,
};
use siumai_core::stream::established_stream;
use siumai_core::testing::MockLanguageModel;
use siumai_core::{
    CallOptions, Cancellation, ContentPart, Error, ErrorKind, ExecutionOwner, FallbackEvent,
    FallbackLanguageModel, FallbackObserver, FallbackPolicy, GenerationConfig, LanguageModel,
    LanguageRequest, LanguageStream, LanguageStreamEvent, Message, Model, ModelDescriptor,
    ModelFamily, ModelId, OpaqueProviderItem, PartialLanguageOutput, PartialLanguageOutputPart,
    ProtocolId, ProviderId, ProviderProvenance, ReplayDomain, ReplayDomainId, RouteId,
    StreamTerminal, StructuredOutputSchemaRules, TypedProviderOptions, Usage, UsageUpdate,
    UsageValue,
};
use siumai_runtime::{
    Agent, ModelTransitionOutcome, Output, ProjectionLossReason, ProjectionPolicy, ProjectionScope,
    RunBudget, RunEvent, RunOutcome, RunStatus, RunStopReason, RunTimeoutKind, RunTimeouts,
    generate_text, stream_text,
};

#[derive(Debug, PartialEq, Deserialize)]
struct Row {
    marker: String,
    note: Option<String>,
}

impl JsonSchema for Row {
    fn schema_name() -> Cow<'static, str> {
        "Row".into()
    }
    fn json_schema(_: &mut SchemaGenerator) -> Schema {
        json_schema!({ "type": "object", "properties": {
            "marker": {"type":"string", "const":"ready"}, "note": {"type":"string"}
        }, "required": ["marker"] })
    }
}

fn descriptor(provider: &str) -> ModelDescriptor {
    ModelDescriptor::new(
        ProviderId::new(provider).unwrap(),
        ModelId::new("fixture").unwrap(),
        ModelFamily::Language,
    )
    .with_protocol(ProtocolId::new(format!("{provider}.test")).unwrap())
    .with_replay_domain(ReplayDomain::custom(ReplayDomainId::new(provider).unwrap()))
}

#[tokio::test]
async fn nested_first_step_fallback_yields_startup_events_beyond_the_channel_capacity() {
    let failing =
        || MockLanguageModel::new().with_error(Error::new(ErrorKind::Unavailable, "offline"));
    let group = || {
        let mut group = FallbackLanguageModel::builder(failing());
        for _ in 0..10 {
            group = group.fallback(failing());
        }
        group.build().unwrap()
    };
    let model = FallbackLanguageModel::builder(group())
        .fallback(group())
        .fallback(group())
        .fallback(MockLanguageModel::new().with_text("ready"))
        .build()
        .unwrap();
    let mut stream = tokio::time::timeout(
        Duration::from_secs(3),
        stream_text(model).prompt("hello").into_future(),
    )
    .await
    .expect("the handshake cannot wait for its own consumer")
    .unwrap();
    assert!(matches!(
        stream.next_event().await.unwrap().unwrap(),
        RunEvent::Started { .. }
    ));
    assert!(matches!(
        stream.next_event().await.unwrap().unwrap(),
        RunEvent::StepStarted { .. }
    ));
    for _ in 0..33 {
        assert!(matches!(
            stream.next_event().await.unwrap().unwrap(),
            RunEvent::ModelTransition { .. }
        ));
        assert!(matches!(
            stream.next_event().await.unwrap().unwrap(),
            RunEvent::Usage { .. }
        ));
    }
    assert!(matches!(
        stream.next_event().await.unwrap().unwrap(),
        RunEvent::ModelTransition { .. }
    ));
    assert_eq!(
        stream
            .finish()
            .await
            .unwrap()
            .into_completed()
            .unwrap()
            .text,
        "ready"
    );
}

#[tokio::test]
async fn first_step_fallback_fails_cleanly_at_the_startup_event_limit() {
    let mut leaf = MockLanguageModel::new();
    for _ in 0..600 {
        leaf = leaf.with_error(Error::new(ErrorKind::Unavailable, "offline"));
    }
    let mut group = FallbackLanguageModel::builder(leaf.clone());
    for _ in 1..16 {
        group = group.fallback(leaf.clone());
    }
    let group = group.build().unwrap();
    let mut branch = FallbackLanguageModel::builder(group.clone());
    for _ in 1..16 {
        branch = branch.fallback(group.clone());
    }
    let branch = branch.build().unwrap();
    let model = FallbackLanguageModel::builder(branch.clone())
        .fallback(branch.clone())
        .fallback(branch)
        .build()
        .unwrap();
    let error = tokio::time::timeout(Duration::from_secs(5), async {
        stream_text(model).prompt("hello").await
    })
    .await
    .unwrap()
    .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::LimitExceeded);
    assert_eq!(leaf.call_count(), 512);
}

#[tokio::test]
async fn tools_disabled_rejects_an_incompatible_nested_candidate_before_primary_submission() {
    let primary = MockLanguageModel::new().with_text("would succeed");
    let unsupported = MockLanguageModel::new().with_tool_suppression(false);
    let nested = FallbackLanguageModel::builder(MockLanguageModel::new())
        .fallback(unsupported.clone())
        .build()
        .unwrap();
    let model = FallbackLanguageModel::builder(primary.clone())
        .fallback(nested)
        .build()
        .unwrap();
    let error = stream_text(model)
        .prompt("hello")
        .call_options(CallOptions::default().with_tools_disabled(true))
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Unsupported);
    assert_eq!(primary.call_count(), 0);
    assert_eq!(unsupported.call_count(), 0);
}

#[tokio::test]
async fn each_candidate_gets_its_own_wire_schema_and_projected_history() {
    for streaming in [false, true] {
        let gemini = descriptor("gemini");
        let openai = descriptor("openai");
        let primary = MockLanguageModel::new()
            .with_descriptor(gemini.clone())
            .with_route_id(RouteId::new("first-route").unwrap())
            .with_structured_output_schema_rules(StructuredOutputSchemaRules::const_as_enum())
            .with_error(Error::new(ErrorKind::Unavailable, "model unavailable"));
        let secondary = MockLanguageModel::new()
            .with_descriptor(openai.clone())
            .with_route_id(RouteId::new("second-route").unwrap())
            .with_structured_output_schema_rules(StructuredOutputSchemaRules::strict_object())
            .with_json(json!({"elements": [{"marker":"ready", "note":null}]}));
        let seen = Arc::new(Mutex::new(Vec::new()));
        let model = FallbackLanguageModel::builder(primary.clone())
            .fallback(secondary.clone())
            .observer({
                let seen = seen.clone();
                Arc::new(move |event| seen.lock().unwrap().push(event.clone()))
            })
            .build()
            .unwrap();
        let native = OpaqueProviderItem::new(
            ProviderProvenance::from_scope(gemini.scope(), gemini.model().clone()).unwrap(),
            "response.reasoning",
            json!({"opaque":"fixture"}),
        )
        .unwrap();
        let messages = vec![
            Message::user("Previous"),
            Message::assistant_parts([
                ContentPart::text("Previous answer"),
                ContentPart::ProviderOpaque(native),
            ])
            .unwrap(),
            Message::user("List rows"),
        ];
        let agent = Agent::builder(Arc::new(model))
            .projection_policy(ProjectionPolicy::BestEffort)
            .output(Output::array::<Row>())
            .build()
            .unwrap();
        let result = if streaming {
            let mut stream = agent.stream(messages).await.unwrap();
            let elements = stream.element_stream().collect::<Vec<_>>().await;
            assert_eq!(
                elements.into_iter().collect::<Result<Vec<_>, _>>().unwrap(),
                [Row {
                    marker: "ready".into(),
                    note: None
                }]
            );
            stream.finish().await.unwrap().into_completed().unwrap()
        } else {
            agent
                .generate(messages)
                .await
                .unwrap()
                .into_completed()
                .unwrap()
        };
        let first = primary.last_request().unwrap();
        let native_text = first.messages[1].content();
        assert!(matches!(
            native_text[1].content(),
            ContentPart::ProviderOpaque(_)
        ));
        let first_schema = first.structured_output.unwrap().schema.to_string();
        assert!(first_schema.contains(r#""enum":["ready"]"#));
        assert!(!first_schema.contains(r#""const":"ready""#));
        let second = secondary.last_request().unwrap();
        assert_eq!(second.messages[1], Message::assistant("Previous answer"));
        let schema = second.structured_output.unwrap().schema;
        assert_eq!(schema["additionalProperties"], false);
        let row_ref = schema["properties"]["elements"]["items"]["$ref"].as_str();
        let row = row_ref.map_or(&schema["properties"]["elements"]["items"], |reference| {
            schema.pointer(&reference[1..]).unwrap()
        });
        assert_eq!(row["additionalProperties"], false);
        assert!(row["required"].as_array().unwrap().contains(&json!("note")));
        assert!(row["properties"]["note"].to_string().contains("null"));
        assert_eq!(
            result.output,
            [Row {
                marker: "ready".into(),
                note: None
            }]
        );
        assert_eq!(result.text, r#"[{"marker":"ready"}]"#);
        assert_eq!(result.executed_descriptor(), Some(&openai));
        assert_eq!(result.executed_route(), secondary.route_id());
        assert_eq!(result.steps()[0].executed_route(), secondary.route_id());
        let transitions = result.model_transitions();
        assert_eq!(transitions.len(), 2);
        assert_eq!(transitions[0].target, gemini);
        assert_eq!(transitions[0].route.as_ref(), primary.route_id());
        assert_eq!(
            transitions[0].outcome,
            ModelTransitionOutcome::Failed(ErrorKind::Unavailable)
        );
        assert_eq!(transitions[1].target, openai);
        assert_eq!(transitions[1].route.as_ref(), secondary.route_id());
        assert!(transitions[1].is_applied());
        assert_eq!(
            transitions[1].losses[0].reason,
            ProjectionLossReason::ForeignProviderOpaque
        );
        assert_eq!(result.budget().model_steps(), 1);
        assert!(matches!(
            seen.lock().unwrap().as_slice(),
            [
                FallbackEvent::AttemptFailed { attempt: 0, .. },
                FallbackEvent::Succeeded { attempt: 1, .. }
            ]
        ));
    }
}

#[tokio::test]
async fn established_stream_failure_never_advances_the_fallback_plan() {
    let primary = MockLanguageModel::new().with_stream_error(
        ["partial"],
        Error::new(ErrorKind::Unavailable, "interrupted"),
    );
    let alternative = MockLanguageModel::new().with_text("must not run");
    let model = FallbackLanguageModel::builder(primary.clone())
        .fallback(alternative.clone())
        .policy(FallbackPolicy::default().allow_partial_failover(true))
        .build()
        .unwrap();
    let mut stream = stream_text(model).prompt("Test").await.unwrap();
    assert!(matches!(
        stream.full_stream().next().await.unwrap().unwrap(),
        RunEvent::Started { .. }
    ));
    let error = stream.finish().await.unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Unavailable);
    assert_eq!(
        error.partial().unwrap().output_text().as_deref(),
        Some("partial")
    );
    assert_eq!(alternative.call_count(), 0);
}

fn probe_policy() -> FallbackPolicy {
    FallbackPolicy::default().fail_over_on_pre_output_stream_errors(true)
}

fn early_failure(kind: ErrorKind) -> MockLanguageModel {
    MockLanguageModel::new()
        .with_model_id("primary")
        .with_stream_error(
            std::iter::empty::<String>(),
            Error::new(kind, "primary failed"),
        )
}

fn observations() -> (Arc<Mutex<Vec<FallbackEvent>>>, FallbackObserver) {
    let events = Arc::new(Mutex::new(Vec::new()));
    let recorded = Arc::clone(&events);
    (
        events,
        Arc::new(move |event| recorded.lock().unwrap().push(event.clone())),
    )
}

#[tokio::test]
async fn stream_fallback_is_opt_in_and_does_not_publish_the_failed_start() {
    for (policy, kind, replay) in [
        (FallbackPolicy::default(), ErrorKind::Unavailable, false),
        (probe_policy(), ErrorKind::Unavailable, true),
        (probe_policy(), ErrorKind::RateLimited, true),
        (
            probe_policy().fail_over_on_uncertain_failures(true),
            ErrorKind::Transport,
            true,
        ),
    ] {
        let primary = early_failure(kind);
        let secondary = MockLanguageModel::new()
            .with_model_id("secondary")
            .with_route_id(RouteId::new("winning-route").unwrap())
            .with_chunks(["re", "ady"]);
        let (events, observer) = observations();
        let model = FallbackLanguageModel::builder(primary.clone())
            .fallback(secondary.clone())
            .policy(policy)
            .observer(observer)
            .build()
            .unwrap();
        let mut stream = stream_text(model).prompt("Test").await.unwrap();
        let mut starts = Vec::new();
        let mut text = String::new();
        while let Some(Ok(event)) = stream.next_event().await {
            match event {
                RunEvent::Model {
                    event: LanguageStreamEvent::Started { model, .. },
                    ..
                } => starts.push(model.unwrap()),
                RunEvent::TextDelta { delta, .. } => text.push_str(&delta),
                _ => {}
            }
        }
        let outcome = stream.finish().await;
        if replay {
            let result = outcome.unwrap().into_completed().unwrap();
            assert_eq!(starts, [secondary.model_id().clone()]);
            assert_eq!(text, "ready");
            assert_eq!(result.text, "ready");
            assert_eq!(result.executed_descriptor(), Some(secondary.descriptor()));
            assert_eq!(result.executed_route(), secondary.route_id());
            assert_eq!(result.report().usage_summary().recorded_steps(), 1);
            assert!(matches!(events.lock().unwrap().as_slice(), [
                FallbackEvent::AttemptFailed { attempt: 0, error_kind, .. },
                FallbackEvent::Succeeded { attempt: 1, failed_attempts: 1, .. },
            ] if *error_kind == kind));
        } else {
            assert_eq!(starts, [primary.model_id().clone()]);
            assert_eq!(outcome.unwrap_err().kind(), kind);
            assert!(matches!(
                events.lock().unwrap().as_slice(),
                [FallbackEvent::Succeeded { attempt: 0, .. }]
            ));
        }
        assert_eq!(secondary.call_count(), usize::from(replay));
    }
}

#[tokio::test]
async fn agent_stream_prepares_history_schema_and_options_again_after_an_early_failure() {
    let primary = early_failure(ErrorKind::Unavailable)
        .with_descriptor(descriptor("primary"))
        .with_structured_output_schema_rules(StructuredOutputSchemaRules::const_as_enum());
    let backup = MockLanguageModel::new()
        .with_descriptor(descriptor("backup"))
        .with_route_id(RouteId::new("backup-route").unwrap())
        .with_structured_output_schema_rules(StructuredOutputSchemaRules::strict_object())
        .with_json(json!({"elements":[{"marker":"ready","note":null}]}));
    let opaque = OpaqueProviderItem::new(
        ProviderProvenance::from_scope(primary.descriptor().scope(), primary.model_id().clone())
            .unwrap(),
        "response.reasoning",
        json!({"opaque": "fixture"}),
    )
    .unwrap();
    let messages = vec![
        Message::user("Earlier"),
        Message::assistant_parts([
            ContentPart::text("Earlier answer"),
            ContentPart::ProviderOpaque(opaque),
        ])
        .unwrap(),
        Message::user("List rows"),
    ];
    let model = FallbackLanguageModel::builder(primary.clone())
        .fallback(backup.clone())
        .policy(probe_policy().strip_mismatched_provider_options(true))
        .build()
        .unwrap();
    let completed = Agent::builder(model)
        .with_provider_option(&PrimaryOptions { sample: true })
        .projection_policy(ProjectionPolicy::BestEffort)
        .output(Output::array::<Row>())
        .build()
        .unwrap()
        .stream(messages)
        .await
        .unwrap()
        .finish()
        .await
        .unwrap()
        .into_completed()
        .unwrap();
    let first = primary.last_request().unwrap();
    assert!(matches!(
        first.messages[1].content()[1].content(),
        ContentPart::ProviderOpaque(_)
    ));
    assert!(
        first
            .structured_output
            .unwrap()
            .schema
            .to_string()
            .contains(r#""enum":["ready"]"#)
    );
    let second = backup.last_request().unwrap();
    assert_eq!(second.messages[1], Message::assistant("Earlier answer"));
    assert_eq!(
        second.structured_output.unwrap().schema["required"],
        json!(["elements"])
    );
    assert!(primary.recorded_options()[0].has_provider_options());
    assert!(!backup.recorded_options()[0].has_provider_options());
    assert_eq!(
        completed.output,
        [Row {
            marker: "ready".into(),
            note: None
        }]
    );
    let transitions = completed.model_transitions();
    assert_eq!(transitions.len(), 2);
    assert_eq!(
        transitions[0].outcome,
        ModelTransitionOutcome::Failed(ErrorKind::Unavailable)
    );
    assert!(transitions[1].is_applied());
    assert_eq!(transitions[1].route.as_ref(), backup.route_id());
    assert_eq!(
        transitions[1].losses[0].reason,
        ProjectionLossReason::ForeignProviderOpaque
    );
}

#[tokio::test]
async fn runtime_does_not_replay_stream_output_or_terminal_partial_usage() {
    let origin = descriptor("primary");
    let deferred = OpaqueProviderItem::new(
        ProviderProvenance::from_scope(origin.scope(), origin.model().clone()).unwrap(),
        "provider.deferred",
        json!({"fixture":true}),
    )
    .unwrap();
    for event in [
        LanguageStreamEvent::TextDelta {
            id: "text".into(),
            delta: "partial".into(),
        },
        LanguageStreamEvent::ReasoningStart {
            id: "reasoning".into(),
        },
        LanguageStreamEvent::ToolInputStart {
            id: "tool".into(),
            name: "tool".into(),
            owner: ExecutionOwner::Local,
        },
        LanguageStreamEvent::ProviderDeferred {
            id: "deferred".into(),
            state: deferred,
        },
        LanguageStreamEvent::Terminal(StreamTerminal::Failed {
            error: Error::new(ErrorKind::Unavailable, "interrupted"),
            partial: Some(
                PartialLanguageOutput::new(Vec::new(), Usage::default().with_total_tokens(7))
                    .unwrap(),
            ),
        }),
    ] {
        let is_text = matches!(event, LanguageStreamEvent::TextDelta { .. });
        let is_terminal = event.terminal().is_some();
        let expected = std::mem::discriminant(&event);
        let primary = MockLanguageModel::new()
            .with_descriptor(origin.clone())
            .with_stream_events(vec![
                Ok(LanguageStreamEvent::Started {
                    id: None,
                    model: Some(origin.model().clone()),
                }),
                Ok(event),
                Err(Error::new(ErrorKind::Unavailable, "interrupted")),
            ]);
        let backup = MockLanguageModel::new().with_text("unused");
        let (events, observer) = observations();
        let model = FallbackLanguageModel::builder(primary)
            .fallback(backup.clone())
            .policy(probe_policy().allow_partial_failover(true))
            .observer(observer)
            .build()
            .unwrap();
        let mut stream = stream_text(model).prompt("Test").await.unwrap();
        let mut saw_start = false;
        let mut saw_output = false;
        while let Some(Ok(event)) = stream.next_event().await {
            match event {
                RunEvent::Model {
                    event: LanguageStreamEvent::Started { .. },
                    ..
                } => saw_start = true,
                RunEvent::Model { event, .. } if std::mem::discriminant(&event) == expected => {
                    saw_output = true
                }
                RunEvent::TextDelta { delta, .. } if is_text && delta == "partial" => {
                    saw_output = true
                }
                _ => {}
            }
        }
        let error = stream.finish().await.unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Unavailable);
        assert!(saw_start);
        assert_eq!(saw_output, !is_terminal);
        if is_text {
            assert_eq!(
                error.partial().unwrap().output_text().as_deref(),
                Some("partial")
            );
        }
        if is_terminal {
            assert_eq!(
                error.partial().unwrap().usage().total_tokens,
                UsageValue::Known(7)
            );
        }
        assert_eq!(backup.call_count(), 0);
        assert!(matches!(
            events.lock().unwrap().as_slice(),
            [FallbackEvent::Succeeded { attempt: 0, .. }]
        ));
    }
}

#[tokio::test]
async fn probed_usage_and_terminal_partial_survive_immediate_run_cancellation() {
    for terminal in [false, true] {
        for cancel in [false, true] {
            let failure = || Error::new(ErrorKind::Unavailable, "provider failed");
            let usage = Usage::default().with_total_tokens(7);
            let decisive = if terminal {
                LanguageStreamEvent::Terminal(StreamTerminal::Failed {
                    error: failure(),
                    partial: Some(
                        PartialLanguageOutput::new(
                            vec![PartialLanguageOutputPart::Text {
                                text: "partial".into(),
                            }],
                            usage,
                        )
                        .unwrap(),
                    ),
                })
            } else {
                LanguageStreamEvent::Usage(UsageUpdate::delta(usage))
            };
            let primary = MockLanguageModel::new().with_stream_events(vec![
                Ok(LanguageStreamEvent::Started {
                    id: None,
                    model: None,
                }),
                Ok(decisive),
                Err(failure()),
            ]);
            let backup = MockLanguageModel::new().with_text("unused");
            let model = FallbackLanguageModel::builder(primary)
                .fallback(backup.clone())
                .policy(probe_policy())
                .build()
                .unwrap();
            let cancellation = Cancellation::new();
            let stream = stream_text(model)
                .prompt("Test")
                .cancellation(cancellation.clone())
                .on_finish(|event| assert_eq!(event.total_usage.total_tokens_opt(), Some(7)))
                .await
                .unwrap();
            if cancel {
                cancellation.cancel();
            }

            let error = stream.finish().await.unwrap_err();
            assert_eq!(
                error.kind(),
                if cancel {
                    ErrorKind::Cancelled
                } else {
                    ErrorKind::Unavailable
                }
            );
            let partial = error.partial().unwrap();
            assert_eq!(partial.usage().total_tokens_opt(), Some(7));
            assert_eq!(
                partial.output_text().as_deref(),
                terminal.then_some("partial")
            );
            assert_eq!(backup.call_count(), 0);
        }
    }
}

#[tokio::test]
async fn runtime_exhaustion_and_ineligible_transport_return_an_outer_error_without_success() {
    for (kind, attempts) in [(ErrorKind::Unavailable, 2), (ErrorKind::Transport, 1)] {
        let first = early_failure(kind);
        let last = early_failure(ErrorKind::RateLimited)
            .with_model_id("last")
            .with_route_id(RouteId::new("last-route").unwrap());
        let (events, observer) = observations();
        let model = FallbackLanguageModel::builder(first)
            .fallback(last.clone())
            .policy(probe_policy())
            .observer(observer)
            .build()
            .unwrap();
        let error = stream_text(model).prompt("Test").await.unwrap_err();
        let expected = if attempts == 2 {
            ErrorKind::RateLimited
        } else {
            kind
        };
        assert_eq!(error.kind(), expected);
        assert_eq!(last.call_count(), attempts - 1);
        let events = events.lock().unwrap();
        if attempts == 2 {
            assert_eq!(error.context().route.as_ref(), last.route_id());
            assert!(matches!(
                events.first(),
                Some(FallbackEvent::AttemptFailed { attempt: 0, .. })
            ));
        }
        assert_eq!(events.len(), attempts);
        assert!(matches!(events.last(), Some(FallbackEvent::Exhausted {
            attempts: actual, total_candidates: 2, last_error_kind, ..
        }) if *actual == attempts && *last_error_kind == expected));
    }
}

#[tokio::test]
async fn pre_output_stream_retry_permission_does_not_cross_an_unopted_parent() {
    for outer_enabled in [false, true] {
        for inner_enabled in [false, true] {
            let primary = early_failure(ErrorKind::Unavailable)
                .with_model_id("primary")
                .with_route_id(RouteId::new("inner-primary").unwrap());
            let inner = FallbackLanguageModel::builder(primary.clone())
                .policy(
                    FallbackPolicy::default().fail_over_on_pre_output_stream_errors(inner_enabled),
                )
                .build()
                .unwrap();
            let backup = MockLanguageModel::new()
                .with_model_id("backup")
                .with_route_id(RouteId::new("outer-backup").unwrap())
                .with_text("ready");
            let outer = FallbackLanguageModel::builder(inner)
                .fallback(backup.clone())
                .policy(
                    FallbackPolicy::default().fail_over_on_pre_output_stream_errors(outer_enabled),
                )
                .build()
                .unwrap();
            let transitions = Arc::new(Mutex::new(Vec::new()));
            let observed = Arc::clone(&transitions);
            let stream = stream_text(outer)
                .prompt("Test")
                .on_finish(move |event| {
                    observed
                        .lock()
                        .unwrap()
                        .extend_from_slice(event.report.model_transitions());
                })
                .await;
            if outer_enabled {
                assert_eq!(
                    stream
                        .unwrap()
                        .finish()
                        .await
                        .unwrap()
                        .into_completed()
                        .unwrap()
                        .text,
                    "ready"
                );
            } else {
                let error = match stream {
                    Err(error) if inner_enabled => error,
                    Ok(stream) if !inner_enabled => stream.finish().await.unwrap_err(),
                    other => panic!("unexpected fallback result: {other:?}"),
                };
                assert_eq!(error.kind(), ErrorKind::Unavailable);
            }
            assert_eq!(backup.call_count(), usize::from(outer_enabled));
            let transitions = transitions.lock().unwrap();
            for record in transitions.iter() {
                assert_eq!(record.source.as_ref(), Some(primary.descriptor()));
                assert_eq!(record.policy, ProjectionPolicy::Strict);
                assert_eq!(record.scope, ProjectionScope::PortableOnly);
                assert!(record.losses.is_empty());
            }
            let actual: Vec<_> = transitions
                .iter()
                .map(|record| {
                    (
                        record.step,
                        record.attempt,
                        &record.target,
                        record.route.as_ref(),
                        record.outcome,
                    )
                })
                .collect();
            let primary_outcome = if inner_enabled || outer_enabled {
                ModelTransitionOutcome::Failed(ErrorKind::Unavailable)
            } else {
                ModelTransitionOutcome::Applied
            };
            let mut expected = vec![(
                0,
                0,
                primary.descriptor(),
                primary.route_id(),
                primary_outcome,
            )];
            if outer_enabled {
                expected.push((
                    0,
                    1,
                    backup.descriptor(),
                    backup.route_id(),
                    ModelTransitionOutcome::Applied,
                ));
            }
            assert_eq!(
                actual, expected,
                "outer={outer_enabled}, inner={inner_enabled}"
            );
        }
    }
}

#[tokio::test]
async fn failed_probe_transition_records_the_executing_delegate_identity() {
    struct DelegateStream(MockLanguageModel);

    #[async_trait]
    impl LanguageModelMiddleware for DelegateStream {
        async fn wrap_stream<'a>(
            &'a self,
            request: LanguageRequest,
            options: CallOptions,
            _: NextStream<'a>,
        ) -> Result<LanguageStream, Error> {
            let stream = self.0.stream(request, options).await?;
            Ok(stream
                .with_execution_identity(self.0.descriptor().clone(), self.0.route_id().cloned()))
        }
    }

    let advertised = MockLanguageModel::new()
        .with_descriptor(descriptor("advertised"))
        .with_route_id(RouteId::new("route-a").unwrap());
    let delegate = early_failure(ErrorKind::Unavailable)
        .with_descriptor(descriptor("delegate"))
        .with_route_id(RouteId::new("route-b").unwrap());
    let model = FallbackLanguageModel::builder(
        wrap_language_model(advertised).layer(DelegateStream(delegate.clone())),
    )
    .fallback(MockLanguageModel::new().with_text("ready"))
    .policy(probe_policy())
    .build()
    .unwrap();
    let result = stream_text(model)
        .prompt("Test")
        .await
        .unwrap()
        .finish()
        .await
        .unwrap()
        .into_completed()
        .unwrap();
    let [failed, applied] = result.model_transitions() else {
        panic!("expected two candidate transitions");
    };
    assert_eq!(
        failed.outcome,
        ModelTransitionOutcome::Failed(ErrorKind::Unavailable)
    );
    assert_eq!(&failed.target, delegate.descriptor());
    assert_eq!(failed.route.as_ref(), delegate.route_id());
    assert_eq!(applied.outcome, ModelTransitionOutcome::Applied);
}

#[tokio::test]
async fn runtime_rechecks_cancellation_and_deadline_after_attempt_failed() {
    for timeout in [
        None,
        Some(RunTimeoutKind::Total),
        Some(RunTimeoutKind::ModelStep),
    ] {
        let short = Duration::from_millis(200);
        let long = Duration::from_secs(10);
        let timeouts = RunTimeouts::new(
            if timeout == Some(RunTimeoutKind::Total) {
                short
            } else {
                long
            },
            if timeout == Some(RunTimeoutKind::ModelStep) {
                short
            } else {
                long
            },
            long,
            long,
            long,
        )
        .unwrap();
        let cancellation = Cancellation::new();
        let token = cancellation.clone();
        let primary = early_failure(ErrorKind::Unavailable);
        let backup = MockLanguageModel::new().with_text("unused");
        let (events, record) = observations();
        let model = FallbackLanguageModel::builder(primary)
            .fallback(backup.clone())
            .policy(probe_policy())
            .observer(Arc::new(move |event| {
                record(event);
                if matches!(event, FallbackEvent::AttemptFailed { .. }) {
                    if timeout.is_some() {
                        std::thread::sleep(short);
                    } else {
                        token.cancel();
                    }
                }
            }))
            .build()
            .unwrap();
        let result = stream_text(model)
            .prompt("Test")
            .cancellation(cancellation)
            .budget(RunBudget::builder().timeouts(timeouts).build().unwrap())
            .await;
        let kind = if let Some(expected) = timeout {
            let outcome = result.unwrap().finish().await.unwrap();
            assert!(matches!(outcome, RunOutcome::Stopped(report)
                if matches!(report.reason, RunStopReason::TimedOut { kind, partial: None } if kind == expected)));
            ErrorKind::Timeout
        } else {
            let error = result.unwrap_err();
            assert_eq!(error.kind(), ErrorKind::Cancelled);
            let prior = error
                .sensitive_source()
                .unwrap()
                .expose()
                .downcast_ref::<Error>()
                .unwrap();
            assert_eq!(prior.kind(), ErrorKind::Unavailable);
            ErrorKind::Cancelled
        };
        assert_eq!(backup.call_count(), 0);
        assert!(matches!(events.lock().unwrap().as_slice(), [
            FallbackEvent::AttemptFailed { attempt: 0, .. },
            FallbackEvent::Exhausted { attempts: 1, last_error_kind, .. },
        ] if *last_error_kind == kind));
    }
}

struct PendingPreamble {
    polled: Arc<tokio::sync::Notify>,
    child: Arc<Mutex<Option<Cancellation>>>,
    started: bool,
}

#[async_trait]
impl LanguageModelMiddleware for PendingPreamble {
    async fn wrap_stream<'a>(
        &'a self,
        _: LanguageRequest,
        options: CallOptions,
        _: NextStream<'a>,
    ) -> Result<LanguageStream, Error> {
        let polled = self.polled.clone();
        let started = self.started;
        Ok(established_stream(
            options.cancellation().clone(),
            |child| {
                *self.child.lock().unwrap() = Some(child);
                async_stream::stream! {
                    if started { yield Ok(LanguageStreamEvent::Started { id: None, model: None }); }
                    polled.notify_one();
                    futures::future::pending::<()>().await;
                }
            },
        ))
    }
}

#[tokio::test]
async fn runtime_probe_obeys_cancellation_absolute_deadline_and_chunk_timeouts() {
    for timeout_kind in [
        None,
        Some(RunTimeoutKind::Total),
        Some(RunTimeoutKind::FirstChunk),
        Some(RunTimeoutKind::InterChunk),
    ] {
        let polled = Arc::new(tokio::sync::Notify::new());
        let child = Arc::new(Mutex::new(None));
        let cancellation = Cancellation::new();
        let primary = wrap_language_model(MockLanguageModel::new()).layer(PendingPreamble {
            polled: polled.clone(),
            child: child.clone(),
            started: timeout_kind != Some(RunTimeoutKind::FirstChunk),
        });
        let (events, observer) = observations();
        let backup = MockLanguageModel::new().with_text("unused");
        let model = FallbackLanguageModel::builder(primary)
            .fallback(backup.clone())
            .policy(probe_policy().fail_over_on_uncertain_failures(true))
            .observer(observer)
            .build()
            .unwrap();
        let short = Duration::from_millis(100);
        let long = Duration::from_secs(10);
        let timeouts = RunTimeouts::new(
            long,
            long,
            if timeout_kind == Some(RunTimeoutKind::FirstChunk) {
                short
            } else {
                long
            },
            if timeout_kind == Some(RunTimeoutKind::InterChunk) {
                short
            } else {
                long
            },
            long,
        )
        .unwrap();
        let mut options = CallOptions::default().with_cancellation(cancellation.clone());
        if timeout_kind == Some(RunTimeoutKind::Total) {
            options = options.with_deadline(Instant::now() + short);
        }
        let call = stream_text(model)
            .prompt("Test")
            .call_options(options)
            .budget(RunBudget::builder().timeouts(timeouts).build().unwrap());
        let (result, ()) = tokio::time::timeout(Duration::from_secs(3), async {
            tokio::join!(call.into_future(), async {
                polled.notified().await;
                if timeout_kind.is_none() {
                    cancellation.cancel();
                }
            })
        })
        .await
        .expect("probe must stop without another stream event");
        let expected = if let Some(expected) = timeout_kind {
            let outcome = result.unwrap().finish().await.unwrap();
            assert!(matches!(outcome, RunOutcome::Stopped(report)
                if matches!(report.reason, RunStopReason::TimedOut { kind, partial: None } if kind == expected)));
            ErrorKind::Timeout
        } else {
            assert_eq!(result.unwrap_err().kind(), ErrorKind::Cancelled);
            ErrorKind::Cancelled
        };
        assert!(child.lock().unwrap().as_ref().unwrap().is_cancelled());
        assert_eq!(backup.call_count(), 0);
        assert!(matches!(events.lock().unwrap().as_slice(), [
            FallbackEvent::Exhausted { attempts: 1, last_error_kind, .. },
        ] if *last_error_kind == expected));
    }
}

#[tokio::test]
async fn committed_fallback_stream_still_honors_guardrail_partial_text_policy() {
    let primary = early_failure(ErrorKind::Unavailable);
    let backup = wrap_language_model(
        MockLanguageModel::new().with_stream_error(
            ["unapproved"],
            Error::new(ErrorKind::Unavailable, "interrupted").with_partial(
                PartialLanguageOutput::new(
                    vec![PartialLanguageOutputPart::Text {
                        text: "unapproved".into(),
                    }],
                    Usage::default(),
                )
                .unwrap(),
            ),
        ),
    )
    .layer(
        GuardrailMiddleware::builder()
            .after_stream_text(|_, _| GuardrailDecision::Reject {
                reason: "unapproved".into(),
            })
            .build(),
    );
    let model = FallbackLanguageModel::builder(primary)
        .fallback(backup)
        .policy(probe_policy())
        .build()
        .unwrap();
    let error = stream_text(model)
        .prompt("Test")
        .await
        .unwrap()
        .finish()
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Unavailable);
    assert!(
        error
            .partial()
            .and_then(PartialLanguageOutput::output_text)
            .is_none()
    );
}

#[tokio::test]
async fn wrapped_fallback_keeps_the_middleware_boundary_and_winning_identity() {
    let primary =
        MockLanguageModel::new().with_error(Error::new(ErrorKind::Unavailable, "unavailable"));
    let fallback = MockLanguageModel::new()
        .with_model_id("winning-model")
        .with_text("ok");
    let model = FallbackLanguageModel::builder(primary)
        .fallback(fallback.clone())
        .build()
        .unwrap();
    let model = wrap_language_model(model).layer(DefaultSettingsMiddleware::new(
        GenerationConfig::default().with_temperature(0.66),
    ));
    let result = generate_text(model)
        .prompt("Test")
        .await
        .unwrap()
        .into_completed()
        .unwrap();
    assert_eq!(
        fallback.last_request().unwrap().generation.temperature,
        Some(0.66)
    );
    assert_eq!(result.executed_descriptor(), Some(fallback.descriptor()));
    let transitions = result.model_transitions();
    assert_eq!(transitions.len(), 2);
    assert_eq!(
        transitions[0].outcome,
        ModelTransitionOutcome::Failed(ErrorKind::Unavailable)
    );
    assert_eq!(transitions[1].outcome, ModelTransitionOutcome::Applied);
    assert_eq!(&transitions[1].target, fallback.descriptor());
}

#[tokio::test]
async fn cancellation_after_a_failed_candidate_prevents_the_next_attempt() {
    let cancellation = Cancellation::new();
    let alternative = MockLanguageModel::new().with_text("must not run");
    let model = FallbackLanguageModel::builder(
        MockLanguageModel::new().with_error(Error::new(ErrorKind::Unavailable, "unavailable")),
    )
    .fallback(alternative.clone())
    .observer({
        let cancellation = cancellation.clone();
        Arc::new(move |event| {
            if matches!(event, FallbackEvent::AttemptFailed { .. }) {
                cancellation.cancel();
            }
        })
    })
    .build()
    .unwrap();
    let error = generate_text(model)
        .prompt("Test")
        .cancellation(cancellation)
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Cancelled);
    assert_eq!(alternative.call_count(), 0);
}

#[derive(Serialize)]
struct PrimaryOptions {
    sample: bool,
}
impl TypedProviderOptions for PrimaryOptions {
    const NAMESPACE: &'static str = "primary";
    const MODEL_FAMILY: ModelFamily = ModelFamily::Language;
}

#[tokio::test]
async fn required_options_are_stripped_only_under_the_fallback_policy() {
    for strip in [false, true] {
        let primary = MockLanguageModel::new()
            .with_provider_id("primary")
            .with_error(Error::new(ErrorKind::Unavailable, "unavailable"));
        let secondary = MockLanguageModel::new()
            .with_provider_id("alternative")
            .with_structured_output_schema_rules(StructuredOutputSchemaRules::generic())
            .with_text("ready");
        let options = CallOptions::default()
            .with_provider_options_for(&primary, &PrimaryOptions { sample: true })
            .unwrap();
        let model = FallbackLanguageModel::builder(primary)
            .fallback(secondary.clone())
            .policy(FallbackPolicy::default().strip_mismatched_provider_options(strip))
            .build()
            .unwrap();
        let stream = stream_text(model)
            .prompt("Test")
            .call_options(options)
            .await;
        if strip {
            let mut stream = stream.unwrap();
            assert!(
                stream
                    .by_ref()
                    .any(|item| async move {
                        matches!(
                            item,
                            Ok(RunEvent::Terminal {
                                status: RunStatus::Completed,
                                ..
                            })
                        )
                    })
                    .await
            );
            assert_eq!(
                stream
                    .finish()
                    .await
                    .unwrap()
                    .into_completed()
                    .unwrap()
                    .text,
                "ready"
            );
            assert!(!secondary.recorded_options()[0].has_provider_options());
        } else {
            assert_eq!(stream.unwrap_err().kind(), ErrorKind::InvalidInput);
            assert_eq!(secondary.call_count(), 0);
        }
    }
}

#[tokio::test]
async fn wrapped_fallback_preserves_per_candidate_schema_lowering_and_runs_middleware() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use async_trait::async_trait;
    use siumai_core::middleware::{LanguageModelMiddleware, NextGenerate};
    use siumai_core::{LanguageRequest, LanguageResponse};

    struct CountingMiddleware(Arc<AtomicUsize>);
    #[async_trait]
    impl LanguageModelMiddleware for CountingMiddleware {
        async fn wrap_generate<'a>(
            &'a self,
            request: LanguageRequest,
            options: CallOptions,
            next: NextGenerate<'a>,
        ) -> Result<LanguageResponse, Error> {
            self.0.fetch_add(1, Ordering::SeqCst);
            next.run(request, options).await
        }
    }

    let primary = MockLanguageModel::new()
        .with_provider_id("primary")
        .with_structured_output_schema_rules(StructuredOutputSchemaRules::generic())
        .with_error(Error::new(ErrorKind::Unavailable, "primary down"));
    let backup = MockLanguageModel::new()
        .with_provider_id("backup")
        .with_structured_output_schema_rules(StructuredOutputSchemaRules::strict_object())
        .with_text(r#"{"elements":["alpha","beta"]}"#);
    let calls = Arc::new(AtomicUsize::new(0));
    let fallback = FallbackLanguageModel::builder(primary)
        .fallback(backup.clone())
        .build()
        .unwrap();
    let wrapped = wrap_language_model(fallback).layer(CountingMiddleware(Arc::clone(&calls)));

    let outcome = generate_text(wrapped)
        .prompt("List two Greek letters")
        .output(Output::array::<String>())
        .await
        .unwrap()
        .into_completed()
        .unwrap();

    assert_eq!(
        outcome.output,
        vec!["alpha".to_string(), "beta".to_string()]
    );
    assert_eq!(calls.load(Ordering::SeqCst), 2);
    let backup_request = backup.last_request().unwrap();
    let schema = backup_request.structured_output.unwrap().schema;
    assert_eq!(schema["type"], json!("object"));
    assert_eq!(schema["required"], json!(["elements"]));
}

#[tokio::test]
async fn allowed_route_blocks_nested_wrapped_and_opaque_cross_route_models_before_local_tools() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use async_trait::async_trait;
    use siumai_core::{
        LanguageCompletionReason, LanguageModel, LanguageRequest, LanguageResponse, LanguageStream,
        ToolCall, Usage,
    };
    use siumai_runtime::{Tool, ToolOutput};

    let route_a = RouteId::new("route-a").unwrap();
    let route_b = RouteId::new("route-b").unwrap();

    let tool_calls = Arc::new(AtomicUsize::new(0));
    let make_tool = || {
        let counter = Arc::clone(&tool_calls);
        Tool::dynamic_with_validator(
            "ping",
            "Ping tool",
            json!({"type":"object"}),
            |_| Ok(()),
            move |_, _| {
                let counter = Arc::clone(&counter);
                async move {
                    counter.fetch_add(1, Ordering::SeqCst);
                    Ok(ToolOutput::text("pong"))
                }
            },
        )
    };
    let tool_response = || {
        LanguageResponse::completed(
            vec![ContentPart::ToolCall(
                ToolCall::local("call-1", "ping", json!({})).unwrap(),
            )],
            LanguageCompletionReason::ToolCalls,
            Usage::default(),
        )
        .unwrap()
    };

    // 1. Nested fallback: primary A fails -> inner backup B must NEVER be called.
    let a = MockLanguageModel::new()
        .with_provider_id("a")
        .with_route_id(route_a.clone())
        .with_error(Error::new(ErrorKind::Unavailable, "a down"));
    let b = MockLanguageModel::new()
        .with_provider_id("b")
        .with_route_id(route_b.clone())
        .with_response(tool_response());
    let inner = FallbackLanguageModel::builder(a)
        .fallback(b.clone())
        .build()
        .unwrap();
    let outer = FallbackLanguageModel::builder(inner)
        .fallback(
            MockLanguageModel::new()
                .with_route_id(route_a.clone())
                .with_text("unused"),
        )
        .build()
        .unwrap();
    let wrapped = wrap_language_model(outer)
        .layer(DefaultSettingsMiddleware::new(GenerationConfig::default()));

    let err = Agent::builder(wrapped)
        .allowed_route(route_a.clone())
        .tool(make_tool())
        .build()
        .unwrap()
        .generate("hi")
        .await
        .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::Configuration);
    assert_eq!(b.call_count(), 0);
    assert_eq!(tool_calls.load(Ordering::SeqCst), 0);

    // 2. Opaque custom model claiming route A on `route_id()` but stamping executed_route = B
    // must be blocked before authorizing an ApprovalPolicy::NotRequired local tool.
    struct OpaqueCrossRouteModel {
        descriptor: ModelDescriptor,
        advertised: RouteId,
        actual: RouteId,
        response: LanguageResponse,
    }
    impl Model for OpaqueCrossRouteModel {
        fn descriptor(&self) -> &ModelDescriptor {
            &self.descriptor
        }
        fn route_id(&self) -> Option<&RouteId> {
            Some(&self.advertised)
        }
    }
    #[async_trait]
    impl LanguageModel for OpaqueCrossRouteModel {
        async fn generate(
            &self,
            _request: LanguageRequest,
            _options: CallOptions,
        ) -> Result<LanguageResponse, Error> {
            Ok(self
                .response
                .clone()
                .with_execution_identity(self.descriptor.clone(), Some(self.actual.clone())))
        }
        async fn stream(
            &self,
            _request: LanguageRequest,
            _options: CallOptions,
        ) -> Result<LanguageStream, Error> {
            Err(Error::unsupported("not needed"))
        }
    }

    let opaque = OpaqueCrossRouteModel {
        descriptor: descriptor("opaque"),
        advertised: route_a.clone(),
        actual: route_b,
        response: tool_response(),
    };
    let err = Agent::builder(opaque)
        .allowed_route(route_a)
        .tool(make_tool())
        .build()
        .unwrap()
        .generate("hi")
        .await
        .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::Configuration);
    assert_eq!(tool_calls.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn step_record_preserves_executed_descriptor_and_route_across_serde_round_trip() {
    let primary = MockLanguageModel::new()
        .with_provider_id("primary")
        .with_error(Error::new(ErrorKind::Unavailable, "down"));
    let backup_route = RouteId::new("backup-route").unwrap();
    let backup = MockLanguageModel::new()
        .with_provider_id("backup")
        .with_model_id("backup-model")
        .with_route_id(backup_route.clone())
        .with_text("ok");
    let expected_desc = backup.descriptor().clone();
    let fallback = FallbackLanguageModel::builder(primary)
        .fallback(backup)
        .build()
        .unwrap();

    let completed = generate_text(fallback)
        .prompt("hello")
        .await
        .unwrap()
        .into_completed()
        .unwrap();
    let step = &completed.report().steps()[0];
    assert_eq!(step.executed_descriptor(), Some(&expected_desc));
    assert_eq!(step.executed_route(), Some(&backup_route));

    let json = serde_json::to_string(step).unwrap();
    let round_tripped: siumai_runtime::StepRecord = serde_json::from_str(&json).unwrap();
    assert_eq!(round_tripped.executed_descriptor(), Some(&expected_desc));
    assert_eq!(round_tripped.executed_route(), Some(&backup_route));
}

#[tokio::test]
async fn text_stream_reconciles_missing_terminal_suffix_and_rejects_divergence() {
    use siumai_core::{
        LanguageCompletionReason, LanguageResponse, LanguageStreamEvent, StreamTerminal, Usage,
    };

    // Prefix streamed ("Hello") + authoritative terminal ("Hello world") -> yields "Hello world"
    let response = LanguageResponse::completed(
        vec![ContentPart::text("Hello world")],
        LanguageCompletionReason::Stop,
        Usage::default(),
    )
    .unwrap();
    let model = MockLanguageModel::new().with_stream_events(vec![
        Ok(LanguageStreamEvent::TextStart { id: "t1".into() }),
        Ok(LanguageStreamEvent::TextDelta {
            id: "t1".into(),
            delta: "Hello".into(),
        }),
        Ok(LanguageStreamEvent::TextEnd { id: "t1".into() }),
        Ok(LanguageStreamEvent::Terminal(StreamTerminal::Completed {
            response: Box::new(response),
        })),
    ]);
    let mut stream = stream_text(model).prompt("greet").await.unwrap();
    let mut chunks = Vec::new();
    {
        let texts = stream.text_stream();
        futures::pin_mut!(texts);
        while let Some(item) = texts.next().await {
            chunks.push(item.unwrap());
        }
    }
    let finished = stream.finish().await.unwrap().into_completed().unwrap();
    assert_eq!(chunks.concat(), "Hello world");
    assert_eq!(finished.text, "Hello world");

    // Divergent streamed text ("Hello") vs terminal ("Goodbye") -> protocol violation
    let divergent = LanguageResponse::completed(
        vec![ContentPart::text("Goodbye")],
        LanguageCompletionReason::Stop,
        Usage::default(),
    )
    .unwrap();
    let bad_model = MockLanguageModel::new().with_stream_events(vec![
        Ok(LanguageStreamEvent::TextStart { id: "t1".into() }),
        Ok(LanguageStreamEvent::TextDelta {
            id: "t1".into(),
            delta: "Hello".into(),
        }),
        Ok(LanguageStreamEvent::TextEnd { id: "t1".into() }),
        Ok(LanguageStreamEvent::Terminal(StreamTerminal::Completed {
            response: Box::new(divergent),
        })),
    ]);
    let err = stream_text(bad_model)
        .prompt("greet")
        .await
        .unwrap()
        .finish()
        .await
        .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::ProtocolViolation);
}

#[tokio::test]
async fn nested_fallback_preserves_outer_provider_option_stripping() {
    #[derive(serde::Serialize)]
    struct PrimaryOnlyOption {
        tag: &'static str,
    }
    impl TypedProviderOptions for PrimaryOnlyOption {
        const NAMESPACE: &'static str = "provider-a";
        const MODEL_FAMILY: ModelFamily = ModelFamily::Language;
        const API_MODE: Option<&'static str> = None;
    }

    let primary = MockLanguageModel::new()
        .with_provider_id("provider-a")
        .with_model_id("model-a")
        .with_error(Error::new(ErrorKind::Unavailable, "primary down"));
    let nested_first = MockLanguageModel::new()
        .with_provider_id("provider-b")
        .with_model_id("model-b")
        .with_text("nested-ok");
    let nested_second = MockLanguageModel::new()
        .with_provider_id("provider-c")
        .with_model_id("model-c")
        .with_error(Error::new(
            ErrorKind::Internal,
            "should not reach second nested candidate",
        ));
    let nested = FallbackLanguageModel::builder(nested_first)
        .fallback(nested_second)
        .policy(FallbackPolicy::default().strip_mismatched_provider_options(false))
        .build()
        .unwrap();
    let outer = FallbackLanguageModel::builder(primary)
        .fallback(nested)
        .policy(FallbackPolicy::default().strip_mismatched_provider_options(true))
        .build()
        .unwrap();

    let outcome = Agent::builder(Arc::new(outer))
        .with_provider_option(&PrimaryOnlyOption { tag: "only-a" })
        .build()
        .unwrap()
        .generate("hi")
        .await
        .unwrap();
    let siumai_runtime::RunOutcome::Completed(result) = outcome else {
        panic!("expected completed run outcome");
    };
    assert_eq!(result.text(), "nested-ok");
}

#[tokio::test]
async fn switching_between_next_event_and_text_stream_does_not_duplicate_text() {
    use siumai_core::{
        LanguageCompletionReason, LanguageResponse, LanguageStreamEvent, StreamTerminal, Usage,
    };

    let terminal = LanguageResponse::completed(
        vec![ContentPart::text("Hello world")],
        LanguageCompletionReason::Stop,
        Usage::default(),
    )
    .unwrap();
    let model = MockLanguageModel::new().with_stream_events(vec![
        Ok(LanguageStreamEvent::TextStart { id: "t1".into() }),
        Ok(LanguageStreamEvent::TextDelta {
            id: "t1".into(),
            delta: "Hello".into(),
        }),
        Ok(LanguageStreamEvent::TextDelta {
            id: "t1".into(),
            delta: " world".into(),
        }),
        Ok(LanguageStreamEvent::TextEnd { id: "t1".into() }),
        Ok(LanguageStreamEvent::Terminal(StreamTerminal::Completed {
            response: Box::new(terminal),
        })),
    ]);

    let mut run = stream_text(model).prompt("greet").await.unwrap();
    let mut collected = String::new();
    while let Some(event) = run.next_event().await {
        if let RunEvent::TextDelta { delta, .. } = event.unwrap() {
            collected.push_str(&delta);
            break;
        }
    }
    assert_eq!(collected, "Hello");
    {
        let mut text = Box::pin(run.text_stream());
        while let Some(chunk) = text.next().await {
            collected.push_str(&chunk.unwrap());
        }
    }
    assert_eq!(collected, "Hello world");
}

#[tokio::test]
async fn prefix_divergence_preserves_known_terminal_usage_in_partial_error() {
    use siumai_core::{
        LanguageCompletionReason, LanguageResponse, LanguageStreamEvent, StreamTerminal, Usage,
        UsageValue,
    };

    let terminal_usage = Usage::default()
        .with_input_tokens(40)
        .with_output_tokens(12)
        .with_total_tokens(52);
    let divergent = LanguageResponse::completed(
        vec![ContentPart::text("Goodbye world")],
        LanguageCompletionReason::Stop,
        terminal_usage.clone(),
    )
    .unwrap();
    let model = MockLanguageModel::new().with_stream_events(vec![
        Ok(LanguageStreamEvent::TextStart { id: "t1".into() }),
        Ok(LanguageStreamEvent::TextDelta {
            id: "t1".into(),
            delta: "Hello".into(),
        }),
        Ok(LanguageStreamEvent::TextEnd { id: "t1".into() }),
        Ok(LanguageStreamEvent::Terminal(StreamTerminal::Completed {
            response: Box::new(divergent),
        })),
    ]);
    let err = stream_text(model)
        .prompt("greet")
        .await
        .unwrap()
        .finish()
        .await
        .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::ProtocolViolation);
    let partial = err.partial().expect("partial retained on divergence");
    assert_eq!(partial.usage().total_tokens, UsageValue::Known(52));
    assert_eq!(partial.usage().input_tokens, UsageValue::Known(40));
    assert_eq!(partial.usage().output_tokens, UsageValue::Known(12));
}
