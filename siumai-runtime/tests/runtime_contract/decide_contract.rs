use std::time::Duration;

use serde_json::json;
use siumai_core::testing::MockLanguageModel;
use siumai_core::{
    CallOptions, Cancellation, ContentPart, ErrorKind, LanguageCompletionReason, LanguageResponse,
    Message, Model, ReasoningEffort, StructuredOutputSchemaRules, Usage, UsageValue,
};
use siumai_runtime::{DecideCall, DecideChoice, decide, decide_bool};

fn response(text: &str, input_tokens: u64) -> LanguageResponse {
    let mut usage = Usage::default();
    usage.input_tokens = UsageValue::known(input_tokens);
    LanguageResponse::completed(
        vec![ContentPart::text(text)],
        LanguageCompletionReason::Stop,
        usage,
    )
    .unwrap()
}

#[tokio::test]
async fn labeled_routing_forwards_input_settings_and_usage() {
    let model_response = response(r#""billing""#, 7);
    let model = MockLanguageModel::new().with_response(model_response.clone());
    let call: DecideCall<String> = decide(model.clone())
        .system("Route customer tickets.")
        .messages([Message::user("Customer has an account.")])
        .prompt("I was charged twice.")
        .choice("billing", "Questions about payments or charges")
        .choices([DecideChoice::new("support")])
        .temperature(0.2)
        .reasoning(ReasoningEffort::Low)
        .call_options(
            CallOptions::default()
                .with_timeout(Duration::from_secs(5))
                .unwrap(),
        );
    let result = call.await.unwrap();

    assert_eq!(result.value, "billing");
    assert_eq!(result.reason, None);
    assert_eq!(result.usage.input_tokens.value(), Some(7));
    assert!(result.usage.output_tokens.is_unknown());
    assert_eq!(
        result.response,
        model_response.with_execution_identity(model.descriptor().clone(), None)
    );
    let calls = model.recorded_calls();
    assert_eq!(calls.len(), 1);
    assert!(calls[0].has_deadline);
    let request = &calls[0].request;
    assert_eq!(
        request.messages,
        [
            Message::system("Route customer tickets."),
            Message::user("Customer has an account."),
            Message::user("I was charged twice."),
        ]
    );
    assert_eq!(request.generation.temperature, Some(0.2));
    assert_eq!(request.generation.reasoning, Some(ReasoningEffort::Low));
    let spec = request.structured_output.as_ref().unwrap();
    assert_eq!(spec.schema["enum"], json!(["billing", "support"]));
    assert!(
        spec.schema["description"]
            .as_str()
            .unwrap()
            .contains("Questions about payments or charges")
    );
}

#[tokio::test]
async fn reasoning_requires_an_enumerated_choice_and_redacts_payloads() {
    let model = MockLanguageModel::new()
        .with_structured_output_schema_rules(StructuredOutputSchemaRules::strict_object())
        .with_json(json!({
            "choice": "private-billing-label",
            "reason": "private-explanation",
        }));
    let call = decide(model.clone())
        .prompt("private-prompt")
        .choice("private-billing-label", "private-guidance")
        .choice("support", "")
        .with_reason();
    for secret in [
        "private-prompt",
        "private-billing-label",
        "private-guidance",
    ] {
        assert!(!format!("{call:?}").contains(secret));
    }

    let result = call.await.unwrap();
    assert_eq!(result.value, "private-billing-label");
    assert_eq!(result.reason.as_deref(), Some("private-explanation"));
    for secret in ["private-billing-label", "private-explanation"] {
        assert!(!format!("{result:?}").contains(secret));
    }
    let request = model.last_request().unwrap();
    let schema = request.structured_output.unwrap().schema;
    assert_eq!(
        schema["properties"]["choice"]["enum"],
        json!(["private-billing-label", "support"])
    );
    assert_eq!(schema["required"], json!(["choice", "reason"]));
    assert_eq!(schema["properties"]["reason"]["type"], "string");
}

#[tokio::test]
async fn binary_labels_and_bool_use_the_choice_schema() {
    let labels = MockLanguageModel::new().with_json(json!("yes"));
    let call: DecideCall = decide(labels.clone())
        .prompt("Is this paid?")
        .choice("unused", "")
        .binary();
    let result = call.await.unwrap();
    assert_eq!(result.value, "yes");
    assert_eq!(
        labels
            .last_request()
            .unwrap()
            .structured_output
            .unwrap()
            .schema["enum"],
        json!(["yes", "no"])
    );

    let model = MockLanguageModel::new()
        .with_json(json!({"result": "no"}))
        .with_json(json!({"choice": "yes", "reason": "Payment received."}));
    let negative = decide_bool(
        model
            .clone()
            .with_structured_output_schema_rules(StructuredOutputSchemaRules::strict_object()),
    )
    .prompt("Is this paid?")
    .await
    .unwrap();
    assert!(!negative.value);
    assert_eq!(negative.reason, None);
    let positive = decide_bool(model)
        .prompt("Is this paid?")
        .with_reason()
        .await
        .unwrap();
    assert!(positive.value);
    assert_eq!(positive.reason.as_deref(), Some("Payment received."));
}

#[cfg(feature = "json-schema")]
#[tokio::test]
async fn typed_string_still_uses_the_fluent_builder() {
    let model = MockLanguageModel::new().with_json(json!({
        "choice": "billing",
        "reason": "Asks about a charge.",
    }));
    let result = siumai_runtime::decide_typed::<String>(model)
        .prompt("Classify this.")
        .with_reason()
        .send()
        .await
        .unwrap();
    assert_eq!(result.value, "billing");
    assert_eq!(result.reason.as_deref(), Some("Asks about a charge."));
}

#[cfg(feature = "json-schema")]
#[tokio::test]
async fn typed_enum_decodes_serde_labels_with_and_without_reason() {
    use schemars::JsonSchema;
    use serde::Deserialize;
    use siumai_runtime::decide_typed;

    #[derive(Debug, PartialEq, Deserialize, JsonSchema)]
    #[serde(rename_all = "snake_case")]
    enum Route {
        Billing,
        TechnicalSupport,
        Sales,
    }

    let model = MockLanguageModel::new()
        .with_structured_output_schema_rules(StructuredOutputSchemaRules::strict_object())
        .with_json(json!({"result": "technical_support"}))
        .with_json(json!({"choice": "sales", "reason": "Asks for a quote."}));
    let first = decide_typed::<Route>(model.clone())
        .prompt("The dashboard is down.")
        .await
        .unwrap();
    assert_eq!(first.value, Route::TechnicalSupport);
    assert_eq!(first.reason, None);
    let second = decide_typed::<Route>(model)
        .prompt("Can you give me a quote?")
        .with_reason()
        .await
        .unwrap();
    assert_eq!(second.value, Route::Sales);
    assert_eq!(second.reason.as_deref(), Some("Asks for a quote."));
}

#[tokio::test]
async fn invalid_choices_fail_before_a_model_call() {
    let model = MockLanguageModel::new();
    for labels in [vec![], vec!["only"], vec!["billing", " "], vec!["a", "a"]] {
        let error = decide(model.clone())
            .prompt("Classify this.")
            .choices(labels)
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
    }
    let mut consumed = 0;
    let error = decide(model.clone())
        .prompt("Classify this.")
        .choices((0..1_000).map(|value| {
            consumed += 1;
            value.to_string()
        }))
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidInput);
    assert_eq!(consumed, 65);
    assert_eq!(model.call_count(), 0);
}

#[tokio::test]
async fn repair_is_opt_in_and_counts_both_attempts() {
    let model = MockLanguageModel::new()
        .with_response(response(r#"{"choice":"disallowed","reason":"a"}"#, 3))
        .with_response(response(r#"{"choice":"billing","reason":"b"}"#, 5));
    let result = decide(model.clone())
        .prompt("Classify this.")
        .choices(["billing", "support"])
        .with_reason()
        .repair_once()
        .await
        .unwrap();
    assert_eq!(result.value, "billing");
    assert_eq!(result.reason.as_deref(), Some("b"));
    assert_eq!(result.usage.input_tokens.value(), Some(8));
    assert_eq!(result.response.usage().input_tokens.value(), Some(5));
    assert_eq!(model.recorded_tools_disabled(), [false, true]);

    let model = MockLanguageModel::new()
        .with_json(json!({"choice": "billing"}))
        .with_json(json!({"choice": "billing", "reason": "unused"}));
    let error = decide(model.clone())
        .prompt("Classify this.")
        .choices(["billing", "support"])
        .with_reason()
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::StructuredOutput);
    assert_eq!(model.call_count(), 1);
}

#[tokio::test]
async fn cancellation_reaches_the_generation_call() {
    let model = MockLanguageModel::new().with_json(json!("yes"));
    let cancellation = Cancellation::new();
    cancellation.cancel();
    let error = decide_bool(model.clone())
        .prompt("Is this paid?")
        .cancellation(cancellation)
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Cancelled);
    assert_eq!(model.call_count(), 0);
}
