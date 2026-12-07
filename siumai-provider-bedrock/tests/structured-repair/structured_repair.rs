use std::sync::Arc;

use serde_json::{Value, json};
use siumai_core::{CallOptions, LanguageRequest, Message, ReplayDomain, ReplayDomainId};
use siumai_provider_bedrock::{BedrockCredential, BedrockProvider, models};
use siumai_runtime::{
    JsonSchemaValidator, OutputDescriptor, RepairPolicy, StructuredOutputFailureKind,
    StructuredOutputRunner,
};
use siumai_transport::{EndpointConfig, ProviderHttpTransportSettings};
use wiremock::{
    Mock, MockServer,
    matchers::{method, path},
};

#[path = "../bedrock_contract/eventstream.rs"]
mod eventstream;

#[tokio::test]
async fn runtime_repairs_a_bedrock_schema_mismatch_with_a_followup_user_message() {
    let server = MockServer::start().await;
    let provider = BedrockProvider::builder()
        .with_endpoint(EndpointConfig::local_explicit(server.uri()).unwrap())
        .with_replay_domain(ReplayDomain::custom(
            ReplayDomainId::new("repair-fixture").unwrap(),
        ))
        .with_credential(BedrockCredential::unauthenticated())
        .with_http_transport_settings(ProviderHttpTransportSettings::strict_direct())
        .build()
        .unwrap();
    let model = provider.language(models::CLAUDE_SONNET_4_6).unwrap();
    let schema = json!({
        "type":"object", "properties":{"count":{"type":"integer"}},
        "required":["count"], "additionalProperties":false,
    });
    let descriptor = OutputDescriptor::<Value>::new(
        "result",
        schema.clone(),
        JsonSchemaValidator::new(&schema).unwrap(),
    )
    .unwrap()
    .with_repair_policy(RepairPolicy::OneAttempt);
    let target = "/model/anthropic.claude-sonnet-4-6/converse-stream";
    for (turns, text) in [(1, r#"{"count":"two"}"#), (3, r#"{"count":2}"#)] {
        Mock::given(method("POST"))
            .and(path(target))
            .and(move |request: &wiremock::Request| {
                request
                    .body_json::<Value>()
                    .ok()
                    .and_then(|body| Some(body.get("messages")?.as_array()?.len()))
                    == Some(turns)
            })
            .respond_with(eventstream::stream_response(eventstream::text_stream(
                text, "end_turn",
            )))
            .expect(1)
            .mount(&server)
            .await;
    }

    let result = StructuredOutputRunner::new(Arc::new(model), descriptor)
        .generate(
            LanguageRequest::new(vec![Message::user("Count the entries.")]),
            CallOptions::default(),
        )
        .await
        .unwrap();
    assert!(result.was_repaired());
    assert_eq!(
        result.initial_failure().unwrap().kind(),
        StructuredOutputFailureKind::SchemaMismatch
    );
    assert_eq!(result.output().value(), &json!({"count":2}));
    assert_eq!(result.report().steps().len(), 2);

    let requests = server.received_requests().await.unwrap();
    assert_eq!(requests.len(), 2);
    let initial: Value = requests[0].body_json().unwrap();
    let repair: Value = requests[1].body_json().unwrap();
    assert_eq!(
        initial["messages"],
        json!([{"role":"user","content":[{"text":"Count the entries."}]}])
    );
    assert_eq!(repair["messages"][0], initial["messages"][0]);
    assert_eq!(
        repair["messages"][1],
        json!({"role":"assistant","content":[{"text":r#"{"count":"two"}"#}]})
    );
    assert_eq!(repair["messages"][2]["role"], "user");
    assert!(
        repair["messages"][2]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("previous structured-output response was invalid")
    );
    assert_eq!(repair["outputConfig"], initial["outputConfig"]);
    let encoded = repair["outputConfig"]["textFormat"]["structure"]["jsonSchema"]["schema"]
        .as_str()
        .unwrap();
    assert_eq!(serde_json::from_str::<Value>(encoded).unwrap(), schema);
    assert!(repair.get("system").is_none());
    assert!(repair.get("toolConfig").is_none());
}
