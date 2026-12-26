#![deny(unsafe_code)]

use serde_json::{Value, json};
use siumai::core::{LanguageRequest, Message, ReplayDomain, ReplayDomainId};
use siumai::providers::aws_bedrock::{BedrockCredential, BedrockProvider, models};
use siumai::runtime::{Agent, Output, RepairPolicy, json_schema::JsonSchemaValidator};
use siumai::transport::{EndpointConfig, ProviderHttpTransportSettings};
use wiremock::{
    Mock, MockServer,
    matchers::{method, path},
};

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
    let output = Output::<Value>::with_schema(
        "result",
        schema.clone(),
        JsonSchemaValidator::new(&schema).unwrap(),
    )
    .with_repair(RepairPolicy::OneAttempt);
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

    let result = Agent::builder(model)
        .output(output)
        .build()
        .unwrap()
        .stream(LanguageRequest::new(vec![Message::user(
            "Count the entries.",
        )]))
        .await
        .unwrap()
        .finish()
        .await
        .unwrap()
        .into_completed()
        .unwrap();
    assert!(result.was_repaired());
    assert_eq!(result.output, json!({"count":2}));
    assert_eq!(result.steps().len(), 2);
    assert!(result.steps()[1].is_repair());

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

mod eventstream {
    use serde_json::{Value, json};
    use wiremock::ResponseTemplate;

    const STREAM_MIME: &str = "application/vnd.amazon.eventstream";

    pub(super) fn text_stream(text: &str, reason: &str) -> Vec<u8> {
        [
            event("messageStart", json!({"role":"assistant"})),
            event(
                "contentBlockDelta",
                json!({"contentBlockIndex":0,"delta":{"text":text}}),
            ),
            event("contentBlockStop", json!({"contentBlockIndex":0})),
            event("messageStop", json!({"stopReason":reason})),
            event(
                "metadata",
                json!({"usage":{"inputTokens":4,"outputTokens":2},"metrics":{"latencyMs":12}}),
            ),
        ]
        .concat()
    }

    pub(super) fn stream_response(body: Vec<u8>) -> ResponseTemplate {
        ResponseTemplate::new(200).set_body_raw(body, STREAM_MIME)
    }

    fn event(kind: &str, value: Value) -> Vec<u8> {
        frame(
            &[
                (":message-type", "event"),
                (":event-type", kind),
                (":content-type", "application/json"),
            ],
            value,
        )
    }

    fn frame(headers: &[(&str, &str)], value: Value) -> Vec<u8> {
        let mut encoded = Vec::new();
        for (name, value) in headers {
            encoded.push(u8::try_from(name.len()).unwrap());
            encoded.extend_from_slice(name.as_bytes());
            encoded.push(7);
            encoded.extend_from_slice(&u16::try_from(value.len()).unwrap().to_be_bytes());
            encoded.extend_from_slice(value.as_bytes());
        }
        let body = serde_json::to_vec(&value).unwrap();
        let mut wire = Vec::new();
        wire.extend_from_slice(
            &u32::try_from(16 + encoded.len() + body.len())
                .unwrap()
                .to_be_bytes(),
        );
        wire.extend_from_slice(&u32::try_from(encoded.len()).unwrap().to_be_bytes());
        wire.extend_from_slice(&crc(&wire).to_be_bytes());
        wire.extend(encoded);
        wire.extend(body);
        wire.extend_from_slice(&crc(&wire).to_be_bytes());
        wire
    }

    fn crc(input: &[u8]) -> u32 {
        let mut state = u32::MAX;
        for byte in input {
            state ^= u32::from(*byte);
            for _ in 0..8 {
                state = if state & 1 == 1 {
                    (state >> 1) ^ 0xedb8_8320
                } else {
                    state >> 1
                };
            }
        }
        !state
    }
}
