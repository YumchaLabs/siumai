#![deny(unsafe_code)]

mod support;

use std::time::{Duration, Instant};

use serde::Serialize;
use serde_json::json;
use siumai_core::testing::MockLanguageModel;
use siumai_core::{
    ApiModeId, CallOptions, ErrorKind, Model, ModelFamily, ProviderOptionError,
    StructuredOutputSchemaRules, TypedProviderOptions,
};
use siumai_runtime::{Agent, StepOptions, generate_text, stream_text};
use support::FixtureModel;

#[derive(Serialize)]
struct TestOptions {
    value: &'static str,
}

impl TypedProviderOptions for TestOptions {
    const NAMESPACE: &'static str = "test";
    const MODEL_FAMILY: ModelFamily = ModelFamily::Language;
}

#[derive(Serialize)]
struct ChatOptions {
    value: &'static str,
}

impl TypedProviderOptions for ChatOptions {
    const NAMESPACE: &'static str = "test";
    const MODEL_FAMILY: ModelFamily = ModelFamily::Language;
    const API_MODE: Option<&'static str> = Some("chat");
}

fn fixture(provider: &str) -> FixtureModel {
    FixtureModel::new(
        MockLanguageModel::new()
            .with_provider_id(provider)
            .with_text("ready"),
        StructuredOutputSchemaRules::generic(),
    )
}

fn values(model: &FixtureModel) -> Vec<String> {
    let calls = model.options.lock().unwrap();
    assert_eq!(calls.len(), 1);
    let selected = calls[0].provider_options_for(model).unwrap();
    selected
        .typed()
        .chain(selected.raw_override())
        .map(|option| option.value()["value"].as_str().unwrap().to_owned())
        .collect()
}

#[tokio::test]
async fn entry_resolves_relative_timeout_and_keeps_the_retry_attempt_cap() {
    let model = fixture("test");
    let options = CallOptions::default()
        .with_timeout(Duration::from_secs(1))
        .unwrap()
        .with_max_attempts(2)
        .unwrap();
    let invoked_at = Instant::now();
    let result = generate_text(model.clone())
        .prompt("Hello")
        .call_options(options)
        .await
        .unwrap()
        .into_completed()
        .unwrap();
    assert_eq!(result.text, "ready");
    {
        let calls = model.options.lock().unwrap();
        let options = calls.first().expect("one model call");
        assert_eq!(options.timeout(), None);
        assert!(options.deadline().unwrap() >= invoked_at + Duration::from_secs(1));
        assert_eq!(options.retry().maximum_attempts(), Some(2));
    }

    let error = generate_text(model.clone())
        .prompt("Hello")
        .call_options(CallOptions::default().with_timeout(Duration::MAX).unwrap())
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidInput);
    assert_eq!(model.mock.call_count(), 1);
}

#[tokio::test]
async fn builders_layer_typed_defaults_and_raw_options_for_provider_owned_merge() {
    for streaming in [false, true] {
        let model = fixture("test");
        let step = StepOptions::default()
            .with_provider_options(&model, &TestOptions { value: "step" })
            .unwrap();
        let call = CallOptions::default()
            .with_provider_options_for(&model, &TestOptions { value: "call" })
            .unwrap()
            .with_raw_provider_options_for(&model, json!({"value": "raw"}))
            .unwrap();
        let agent = Agent::builder(model.clone())
            .with_provider_option(&TestOptions { value: "agent" })
            .step_options(step)
            .call_options(call)
            .build()
            .unwrap();
        let generated = if streaming {
            agent.stream("Hello").await.unwrap().finish().await.unwrap()
        } else {
            agent.generate("Hello").await.unwrap()
        };
        assert_eq!(generated.into_completed().unwrap().text, "ready");
        assert_eq!(values(&model), ["agent", "step", "call", "raw"]);
    }
}

#[tokio::test]
async fn step_options_stay_bound_to_the_exact_configured_handle() {
    let configured = fixture("test");
    let selected = fixture("test");
    assert_eq!(configured.descriptor(), selected.descriptor());
    let step = StepOptions::default()
        .with_provider_options(
            &configured,
            &TestOptions {
                value: "foreign instance",
            },
        )
        .unwrap()
        .with_provider_options(&selected, &TestOptions { value: "selected" })
        .unwrap();
    let result = stream_text(selected.clone())
        .prompt("Hello")
        .step_options(step)
        .await
        .unwrap()
        .finish()
        .await
        .unwrap()
        .into_completed()
        .unwrap();
    assert_eq!(result.text, "ready");
    assert_eq!(values(&selected), ["selected"]);
    assert_eq!(configured.mock.call_count(), 0);
}

#[tokio::test]
async fn configured_defaults_respect_the_call_option_entry_bound() {
    let model = fixture("test");
    let mut call = CallOptions::default();
    for _ in 0..64 {
        call = call
            .with_provider_options_for(&model, &TestOptions { value: "call" })
            .unwrap();
    }
    let error = generate_text(model.clone())
        .prompt("Hello")
        .with_provider_option(&TestOptions { value: "default" })
        .call_options(call)
        .await
        .unwrap_err();
    assert_eq!(model.mock.call_count(), 0);
    assert!(matches!(
        error
            .sensitive_source()
            .unwrap()
            .expose()
            .downcast_ref::<ProviderOptionError>(),
        Some(ProviderOptionError::TooManyEntries { maximum: 64 })
    ));
}

#[tokio::test]
async fn defaults_reject_a_foreign_provider_or_api_mode_before_submission() {
    let foreign = fixture("foreign");
    let model = fixture("test");
    let other_mode = FixtureModel::new(
        MockLanguageModel::new().with_descriptor(
            model
                .descriptor()
                .clone()
                .with_api_mode(ApiModeId::new("responses").unwrap()),
        ),
        StructuredOutputSchemaRules::generic(),
    );
    let namespace_error = generate_text(foreign.clone())
        .prompt("Hello")
        .with_provider_option(&TestOptions { value: "foreign" })
        .await
        .unwrap_err();
    let mode_error = stream_text(other_mode.clone())
        .prompt("Hello")
        .with_provider_option(&ChatOptions {
            value: "foreign mode",
        })
        .await
        .unwrap_err();
    let errors = [namespace_error, mode_error];
    for (index, error) in errors.iter().enumerate() {
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
        let source = error
            .sensitive_source()
            .unwrap()
            .expose()
            .downcast_ref::<ProviderOptionError>()
            .unwrap();
        assert!(matches!(
            (index, source),
            (0, ProviderOptionError::NamespaceMismatch { .. })
                | (1, ProviderOptionError::TargetMismatch { .. })
        ));
    }
    assert_eq!(foreign.mock.call_count(), 0);
    assert_eq!(other_mode.mock.call_count(), 0);
}

#[tokio::test]
async fn a_call_builder_can_clear_input_stop_sequences_and_override_tool_choice() {
    let model = MockLanguageModel::new().with_text("ready");
    let input = siumai_core::LanguageRequest::new(vec![siumai_core::Message::user("Hello")])
        .with_stop_sequences(["STOP"])
        .with_temperature(0.2)
        .with_tool_choice(siumai_core::ToolChoice::Auto);
    let result = generate_text(model.clone())
        .stop_sequences(std::iter::empty::<String>())
        .temperature(0.4)
        .tool_choice(siumai_core::ToolChoice::None)
        .input(input)
        .await
        .unwrap()
        .into_completed()
        .unwrap();
    assert_eq!(result.text, "ready");
    let request = model.last_request().unwrap();
    assert!(request.generation.stop_sequences.is_empty());
    assert_eq!(request.generation.temperature, Some(0.4));
    assert_eq!(request.tool_choice, Some(siumai_core::ToolChoice::None));
}

#[tokio::test]
async fn suppressing_tools_rejects_unexpected_local_calls_in_both_modes() {
    for streaming in [false, true] {
        let model = MockLanguageModel::new().with_tool_call_id("lookup", "lookup", json!({}));
        let tool = siumai_runtime::Tool::dynamic_unvalidated(
            "lookup",
            "Look up data",
            json!({"type": "object"}),
            |_, _| async { panic!("suppressed tools must never dispatch") },
        );
        let agent = Agent::builder(model.clone())
            .tool(tool)
            .tool_choice(siumai_core::ToolChoice::None)
            .build()
            .unwrap();
        let error = if streaming {
            agent
                .stream("Hello")
                .await
                .unwrap()
                .finish()
                .await
                .unwrap_err()
        } else {
            agent.generate("Hello").await.unwrap_err()
        };
        assert_eq!(error.kind(), ErrorKind::Tool);
        let request = model.last_request().unwrap();
        assert_eq!(request.tool_choice, Some(siumai_core::ToolChoice::None));
        assert!(request.tools.is_empty());
    }
}
