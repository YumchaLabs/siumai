#![deny(unsafe_code)]

use serde::Deserialize;
use serde_json::{Value, json};
use siumai_core::testing::MockLanguageModel;
use siumai_core::{
    ContentPart, Error, ErrorKind, LanguageCompletionReason, LanguageIncompleteReason,
    LanguageResponse, Usage,
};
use siumai_runtime::{
    Output, OutputSchemaValidator, RepairPolicy, RunOutcome, SchemaValidationError,
    StructuredOutputAttemptKind, StructuredOutputError, StructuredOutputFailureKind, generate_text,
};

#[derive(Debug, Deserialize, PartialEq, Eq)]
struct Person {
    name: String,
    age: u8,
}

#[derive(Debug, Deserialize, PartialEq, Eq)]
struct PersonWithCountry {
    name: String,
    age: u8,
    country: String,
}

fn person_schema() -> Value {
    json!({
        "type": "object",
        "required": ["name", "age"],
        "additionalProperties": false,
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer", "minimum": 0, "maximum": 255}
        }
    })
}

fn person_validator() -> impl OutputSchemaValidator {
    |_schema: &Value, instance: &Value| {
        let object = instance
            .as_object()
            .ok_or_else(|| SchemaValidationError::new("expected an object"))?;
        if !object.get("name").is_some_and(Value::is_string) {
            return Err(SchemaValidationError::new("name must be a string"));
        }
        if !object
            .get("age")
            .and_then(Value::as_u64)
            .is_some_and(|age| age <= u8::MAX as u64)
        {
            return Err(SchemaValidationError::new("age must be an unsigned byte"));
        }
        Ok(())
    }
}

fn person_output() -> Output<Person> {
    Output::with_schema("person", person_schema(), person_validator())
}

fn structured_error(error: &Error) -> &StructuredOutputError {
    assert_eq!(error.kind(), ErrorKind::StructuredOutput);
    error
        .sensitive_source()
        .unwrap()
        .expose()
        .downcast_ref()
        .unwrap()
}

#[tokio::test]
async fn caller_validation_checks_local_schema_and_decodes_to_the_requested_type() {
    let model = MockLanguageModel::new().with_text(r#"{ "name": "Ada", "age": 36 }"#);
    let output = person_output();
    let spec = output.spec().unwrap().clone();
    assert_eq!(output.repair_policy(), RepairPolicy::Disabled);
    assert_eq!(output.repair_policy().max_additional_steps(), 0);
    let result = generate_text(model.clone())
        .prompt("Describe Ada")
        .output(output)
        .await
        .unwrap()
        .into_completed()
        .unwrap();
    assert_eq!(model.last_request().unwrap().structured_output, Some(spec));
    assert_eq!(
        result.output,
        Person {
            name: "Ada".into(),
            age: 36
        }
    );
    assert_eq!(result.text, r#"{"name":"Ada","age":36}"#);
    assert!(!result.was_repaired());
}

#[tokio::test]
async fn refusal_content_filter_and_missing_output_never_use_repair() {
    let refusal = LanguageResponse::completed(
        vec![
            ContentPart::Refusal {
                reason: Some("cannot follow the request".into()),
            },
            ContentPart::text(r#"{"name":"Ada","age":36}"#),
        ],
        LanguageCompletionReason::Refusal,
        Usage::default(),
    )
    .unwrap();
    let blocked = LanguageResponse::incomplete(
        Vec::new(),
        LanguageIncompleteReason::ContentFilter,
        Usage::default(),
    )
    .unwrap();
    let missing = LanguageResponse::completed(
        vec![ContentPart::text("   \n")],
        LanguageCompletionReason::Stop,
        Usage::default(),
    )
    .unwrap();
    for (response, kind) in [
        (refusal, StructuredOutputFailureKind::Refusal),
        (blocked, StructuredOutputFailureKind::ContentFilter),
        (missing, StructuredOutputFailureKind::MissingOutput),
    ] {
        let model = MockLanguageModel::new().with_response(response);
        let error = generate_text(model.clone())
            .prompt("Describe Ada")
            .output(person_output().repair_once())
            .await
            .unwrap_err();
        let error = structured_error(&error);
        assert_eq!(error.kind(), kind);
        assert_eq!(error.attempt(), StructuredOutputAttemptKind::Initial);
        assert!(!error.is_repair_eligible());
        assert!(error.response().is_some());
        assert_eq!(model.call_count(), 1);
    }
}

#[tokio::test]
async fn invalid_json_requires_opt_in_and_receives_only_one_repair_attempt() {
    let model = MockLanguageModel::new()
        .with_text("```json\n{}\n```")
        .with_text("{");
    let error = generate_text(model.clone())
        .prompt("Describe Ada")
        .output(person_output())
        .await
        .unwrap_err();
    let error = structured_error(&error);
    assert_eq!(error.kind(), StructuredOutputFailureKind::InvalidJson);
    assert_eq!(error.raw_output(), Some("```json\n{}\n```"));
    assert!(error.is_repair_eligible());
    assert_eq!(model.call_count(), 1);

    let model = MockLanguageModel::new()
        .with_text("not JSON")
        .with_text("{")
        .with_json(json!({"name": "Ada", "age": 36}));
    let error = generate_text(model.clone())
        .prompt("Describe Ada")
        .output(person_output().repair_once())
        .await
        .unwrap_err();
    let error = structured_error(&error);
    assert_eq!(error.kind(), StructuredOutputFailureKind::InvalidJson);
    assert_eq!(error.attempt(), StructuredOutputAttemptKind::Repair);
    assert!(!error.is_repair_eligible());
    assert_eq!(model.call_count(), 2);
    assert_eq!(model.remaining_turns(), 1);
}

#[tokio::test]
async fn schema_validation_errors_preserve_the_parsed_value_for_the_caller() {
    let input = json!({"name":"Ada","age":"old"});
    let error = generate_text(MockLanguageModel::new().with_json(input.clone()))
        .prompt("Describe Ada")
        .output(person_output())
        .await
        .unwrap_err();
    let error = structured_error(&error);
    assert_eq!(error.kind(), StructuredOutputFailureKind::SchemaMismatch);
    assert_eq!(error.parsed_value(), Some(&input));
    assert!(error.is_repair_eligible());
}

#[tokio::test]
async fn schema_valid_typed_decode_mismatch_is_repairable() {
    let model = MockLanguageModel::new()
        .with_json(json!({"name":"Ada","age":36}))
        .with_json(json!({"name":"Ada","age":36,"country":"UK"}));
    let output =
        Output::<PersonWithCountry>::with_schema("person", person_schema(), person_validator());
    let result = generate_text(model.clone())
        .prompt("Describe Ada")
        .max_steps(2)
        .output(output.repair_once())
        .await
        .unwrap()
        .into_completed()
        .unwrap();
    assert_eq!(
        result.output,
        PersonWithCountry {
            name: "Ada".into(),
            age: 36,
            country: "UK".into()
        }
    );
    assert!(result.was_repaired());
    assert_eq!(model.recorded_tools_disabled(), [false, true]);
}

#[tokio::test]
async fn structured_call_errors_remain_provider_errors_with_partial_evidence() {
    let model =
        MockLanguageModel::new().with_error(Error::new(ErrorKind::Transport, "connection failed"));
    let error = generate_text(model.clone())
        .prompt("Describe Ada")
        .output(person_output().repair_once())
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Transport);
    assert_eq!(model.call_count(), 1);

    let model = MockLanguageModel::new().with_stream_error(
        ["invalid fragment"],
        Error::new(ErrorKind::Provider, "provider failed"),
    );
    let mut stream = siumai_runtime::stream_text(model.clone())
        .prompt("Describe Ada")
        .output(person_output().repair_once())
        .await
        .unwrap();
    let mut saw_failure = false;
    while let Some(event) = stream.next_event().await {
        match event {
            Err(error) => {
                assert_eq!(error.kind(), ErrorKind::Provider);
                assert_eq!(
                    error.partial().unwrap().output_text().as_deref(),
                    Some("invalid fragment")
                );
                saw_failure = true;
            }
            Ok(
                siumai_runtime::RunEvent::RepairStarted { .. }
                | siumai_runtime::RunEvent::TextDelta { .. },
            ) => panic!("an interrupted candidate must stay uncommitted"),
            Ok(_) => {}
        }
    }
    assert!(saw_failure);
    assert_eq!(
        stream.finish().await.unwrap_err().kind(),
        ErrorKind::Provider
    );
    assert_eq!(model.call_count(), 1);
}

#[tokio::test]
async fn provider_returned_tool_calls_during_repair_never_dispatch_or_settle_as_output() {
    let model = MockLanguageModel::new()
        .with_text("invalid")
        .with_tool_call("lookup", json!({}));
    let result: Result<RunOutcome<Person>, Error> = generate_text(model.clone())
        .prompt("Describe Ada")
        .output(person_output().repair_once())
        .await;
    let error = result.unwrap_err();
    assert_eq!(
        structured_error(&error).kind(),
        StructuredOutputFailureKind::UnexpectedToolCall
    );
    assert_eq!(
        structured_error(&error).attempt(),
        StructuredOutputAttemptKind::Repair
    );
    assert_eq!(model.recorded_tools_disabled(), [false, true]);
}
