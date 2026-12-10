#![deny(unsafe_code)]
#![cfg(feature = "json-schema")]

mod support;

use std::borrow::Cow;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use futures::StreamExt;
use schemars::{JsonSchema, Schema, SchemaGenerator, json_schema};
use serde::{Deserialize, Serialize};
use serde_json::json;
use siumai_core::middleware::{DefaultSettingsMiddleware, wrap_language_model};
use siumai_core::testing::MockLanguageModel;
use siumai_core::{
    CallOptions, Cancellation, ContentPart, Error, ErrorKind, FallbackEvent, FallbackLanguageModel,
    FallbackPolicy, GenerationConfig, Message, Model, ModelDescriptor, ModelFamily, ModelId,
    OpaqueProviderItem, ProtocolId, ProviderId, ProviderProvenance, ReplayDomain, ReplayDomainId,
    RouteId, StructuredOutputSchemaRules, TypedProviderOptions,
};
use siumai_runtime::{
    Agent, ModelTransitionOutcome, Output, ProjectionLossReason, ProjectionPolicy, RunEvent,
    RunStatus, generate_text, stream_text,
};
use support::FixtureModel;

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
        let mut primary = FixtureModel::new(
            MockLanguageModel::new()
                .with_descriptor(gemini.clone())
                .with_error(Error::new(ErrorKind::Unavailable, "model unavailable")),
            StructuredOutputSchemaRules::const_as_enum(),
        );
        primary.route = Some(RouteId::new("first-route").unwrap());
        let mut secondary = FixtureModel::new(
            MockLanguageModel::new()
                .with_descriptor(openai.clone())
                .with_json(json!({"elements": [{"marker":"ready", "note":null}]})),
            StructuredOutputSchemaRules::strict_object(),
        );
        secondary.route = Some(RouteId::new("second-route").unwrap());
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
        let first = primary.mock.last_request().unwrap();
        let native_text = first.messages[1].content();
        assert!(matches!(
            native_text[1].content(),
            ContentPart::ProviderOpaque(_)
        ));
        let first_schema = first.structured_output.unwrap().schema.to_string();
        assert!(first_schema.contains(r#""enum":["ready"]"#));
        assert!(!first_schema.contains(r#""const":"ready""#));
        let second = secondary.mock.last_request().unwrap();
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
        let secondary = FixtureModel::new(
            MockLanguageModel::new()
                .with_provider_id("alternative")
                .with_text("ready"),
            StructuredOutputSchemaRules::generic(),
        );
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
            assert!(!secondary.options.lock().unwrap()[0].has_provider_options());
        } else {
            assert_eq!(stream.unwrap_err().kind(), ErrorKind::InvalidInput);
            assert_eq!(secondary.mock.call_count(), 0);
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

    let primary = FixtureModel::new(
        MockLanguageModel::new()
            .with_provider_id("primary")
            .with_error(Error::new(ErrorKind::Unavailable, "primary down")),
        StructuredOutputSchemaRules::generic(),
    );
    let backup = FixtureModel::new(
        MockLanguageModel::new()
            .with_provider_id("backup")
            .with_text(r#"{"elements":["alpha","beta"]}"#),
        StructuredOutputSchemaRules::strict_object(),
    );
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
    let backup_request = backup.mock.last_request().unwrap();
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

    struct RoutedWrapper {
        inner: Arc<dyn LanguageModel>,
        route: RouteId,
    }
    impl Model for RoutedWrapper {
        fn descriptor(&self) -> &ModelDescriptor {
            self.inner.descriptor()
        }
        fn route_id(&self) -> Option<&RouteId> {
            Some(&self.route)
        }
    }
    #[async_trait]
    impl LanguageModel for RoutedWrapper {
        async fn generate(
            &self,
            request: LanguageRequest,
            options: CallOptions,
        ) -> Result<LanguageResponse, Error> {
            self.inner.generate(request, options).await.map(|resp| {
                resp.with_execution_identity(self.descriptor().clone(), Some(self.route.clone()))
            })
        }
        async fn stream(
            &self,
            request: LanguageRequest,
            options: CallOptions,
        ) -> Result<LanguageStream, Error> {
            self.inner.stream(request, options).await.map(|stream| {
                stream.with_execution_identity(self.descriptor().clone(), Some(self.route.clone()))
            })
        }
    }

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
        .with_error(Error::new(ErrorKind::Unavailable, "a down"));
    let b = MockLanguageModel::new()
        .with_provider_id("b")
        .with_response(tool_response());
    let inner = FallbackLanguageModel::builder(RoutedWrapper {
        inner: Arc::new(a),
        route: route_a.clone(),
    })
    .fallback(RoutedWrapper {
        inner: Arc::new(b.clone()),
        route: route_b.clone(),
    })
    .build()
    .unwrap();
    let outer = FallbackLanguageModel::builder(inner)
        .fallback(RoutedWrapper {
            inner: Arc::new(MockLanguageModel::new().with_text("unused")),
            route: route_a.clone(),
        })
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
    use async_trait::async_trait;
    use siumai_core::{LanguageModel, LanguageRequest, LanguageResponse, LanguageStream};

    struct RoutedBackup {
        inner: MockLanguageModel,
        route: RouteId,
    }
    impl Model for RoutedBackup {
        fn descriptor(&self) -> &ModelDescriptor {
            self.inner.descriptor()
        }
        fn route_id(&self) -> Option<&RouteId> {
            Some(&self.route)
        }
    }
    #[async_trait]
    impl LanguageModel for RoutedBackup {
        async fn generate(
            &self,
            request: LanguageRequest,
            options: CallOptions,
        ) -> Result<LanguageResponse, Error> {
            self.inner.generate(request, options).await
        }
        async fn stream(
            &self,
            request: LanguageRequest,
            options: CallOptions,
        ) -> Result<LanguageStream, Error> {
            self.inner.stream(request, options).await
        }
    }

    let primary = MockLanguageModel::new()
        .with_provider_id("primary")
        .with_error(Error::new(ErrorKind::Unavailable, "down"));
    let backup_route = RouteId::new("backup-route").unwrap();
    let backup = RoutedBackup {
        inner: MockLanguageModel::new()
            .with_provider_id("backup")
            .with_model_id("backup-model")
            .with_text("ok"),
        route: backup_route.clone(),
    };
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
