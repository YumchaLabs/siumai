#![deny(unsafe_code)]
#![cfg(feature = "json-schema")]

mod support;

use std::borrow::Cow;
use std::sync::{Arc, Mutex};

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
    assert_eq!(result.model_transitions().len(), 1);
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
