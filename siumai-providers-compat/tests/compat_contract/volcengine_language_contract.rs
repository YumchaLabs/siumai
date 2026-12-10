use futures_util::StreamExt;
use siumai_core::{
    CallOptions, ContentPart, ErrorKind, LanguageModel, LanguageRequest, LanguageStreamEvent,
    Message, MessageRole, ReplayDomain, ReplayDomainId, StreamTerminal,
};
use siumai_providers_compat::volcengine::models::DOUBAO_SEED_2_1_PRO_260628;
use siumai_providers_compat::volcengine::{
    ARK_BETA_KNOWLEDGE_SEARCH_HEADER, ARK_BETA_MCP_HEADER, ArkChatOptions, ArkMcpApproval,
    ArkMcpTool, ArkResponsesOptions, ArkResponsesTool, ArkThinking, VolcengineCredential,
    VolcengineProvider,
};
use siumai_transport::EndpointConfig;
use wiremock::matchers::{body_string_contains, header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

const TEST_MODEL: &str = DOUBAO_SEED_2_1_PRO_260628;

fn test_provider(base_url: &str) -> VolcengineProvider {
    VolcengineProvider::builder(VolcengineCredential::unauthenticated())
        .with_endpoint(EndpointConfig::local_explicit(base_url).expect("local endpoint"))
        .with_replay_domain(ReplayDomain::custom(
            ReplayDomainId::new("volcengine-test-relay").expect("replay domain"),
        ))
        .build()
        .expect("provider")
}

fn user_request(text: &str) -> LanguageRequest {
    LanguageRequest::new(vec![Message::text(MessageRole::User, text)])
}

#[tokio::test]
async fn chat_sends_ark_thinking_and_decodes_reasoning() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(|request: &wiremock::Request| request.url.query().is_none())
        .and(body_string_contains(format!(r#""model":"{TEST_MODEL}""#)))
        .and(body_string_contains(r#""thinking":{"type":"enabled"}"#))
        .and(body_string_contains(r#""stream":false"#))
        .respond_with(ResponseTemplate::new(200).set_body_raw(format!(
            r#"{{"id":"chat-ark","model":"{TEST_MODEL}","choices":[{{"index":0,"message":{{"role":"assistant","content":"answer","reasoning_content":"thought"}},"finish_reason":"stop"}}],"usage":{{"prompt_tokens":1,"completion_tokens":2,"total_tokens":3}}}}"#
        ), "application/json"))
        .expect(1)
        .mount(&server)
        .await;
    let provider = test_provider(&format!("{}/v1", server.uri()));
    let options = ArkChatOptions::new().with_thinking(ArkThinking::enabled());
    let model = provider.chat_completions(TEST_MODEL).expect("model");
    let call_options = CallOptions::default()
        .with_provider_options_for(&model, &options)
        .expect("call options");

    let response = model
        .generate(user_request("hello"), call_options)
        .await
        .expect("response");

    assert!(
        response
            .content()
            .iter()
            .any(|part| matches!(part, ContentPart::Reasoning { text } if text == "thought"))
    );
    server.verify().await;
}

#[tokio::test]
async fn responses_stream_preserves_ark_citation_and_settles_once() {
    let server = MockServer::start().await;
    let response_id = "resp-ark-stream";
    let completed_item = serde_json::json!({
        "id": "msg-1",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{
            "type": "output_text",
            "text": "answer",
            "annotations": [{
                "type": "doc_citation",
                "title": "Doc",
                "url": "https://example.com/doc"
            }]
        }]
    });
    let frames = [
        serde_json::json!({
            "type": "response.created",
            "sequence_number": 0,
            "response": {
                "id": response_id,
                "created_at": 1_785_811_200_i64,
                "model": TEST_MODEL,
                "status": "in_progress",
                "output": [],
                "usage": null,
                "error": null,
                "incomplete_details": null,
                "reasoning": null
            }
        }),
        serde_json::json!({
            "type": "response.output_item.added",
            "sequence_number": 1,
            "output_index": 0,
            "item": {
                "id": "msg-1",
                "type": "message",
                "role": "assistant",
                "status": "in_progress",
                "content": []
            }
        }),
        serde_json::json!({
            "type": "response.output_item.done",
            "sequence_number": 2,
            "output_index": 0,
            "item": completed_item.clone()
        }),
        serde_json::json!({
            "type": "response.completed",
            "sequence_number": 3,
            "response": {
                "id": response_id,
                "created_at": 1_785_811_200_i64,
                "model": TEST_MODEL,
                "status": "completed",
                "output": [completed_item],
                "usage": {
                    "input_tokens": 1,
                    "input_tokens_details": {"cached_tokens": 0},
                    "output_tokens": 1,
                    "output_tokens_details": {"reasoning_tokens": 0},
                    "total_tokens": 2
                },
                "error": null,
                "incomplete_details": null,
                "reasoning": null
            }
        }),
    ];
    let stream_body = frames
        .into_iter()
        .map(|frame| format!("data: {frame}\n\n"))
        .collect::<String>();
    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .and(|request: &wiremock::Request| request.url.query().is_none())
        .and(header(ARK_BETA_KNOWLEDGE_SEARCH_HEADER, "true"))
        .and(body_string_contains(r#""type":"knowledge_search""#))
        .and(body_string_contains(r#""stream":true"#))
        .respond_with(ResponseTemplate::new(200).set_body_raw(stream_body, "text/event-stream"))
        .expect(1)
        .mount(&server)
        .await;
    let provider = test_provider(&format!("{}/v1", server.uri()));
    let options =
        ArkResponsesOptions::new().with_native_tool(ArkResponsesTool::knowledge_search("kb-1"));
    let model = provider.responses(TEST_MODEL).expect("model");
    let call_options = CallOptions::default()
        .with_provider_options_for(&model, &options)
        .expect("call options");

    let events = model
        .stream(user_request("search"), call_options)
        .await
        .expect("stream")
        .collect::<Vec<_>>()
        .await;

    assert_eq!(
        events
            .iter()
            .filter(|event| event.terminal().is_some())
            .count(),
        1
    );
    let response = events.iter().find_map(|event| match event {
        LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }) => {
            Some(response.as_ref())
        }
        _ => None,
    });
    let response = response.unwrap_or_else(|| panic!("unexpected stream events: {events:#?}"));
    assert!(response.content().iter().any(|part| {
        matches!(
            part,
            ContentPart::Citation(citation)
                if citation.title.as_deref() == Some("Doc")
                    && citation.url.as_deref() == Some("https://example.com/doc")
        )
    }));
    server.verify().await;
}

#[tokio::test]
async fn responses_preserves_sanitized_http_error_diagnostics() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .and(|request: &wiremock::Request| request.url.query().is_none())
        .respond_with(ResponseTemplate::new(400)
            .insert_header("x-request-id", "ark-request-42")
            .set_body_raw(
            r#"{"error":{"message":"invalid tool configuration","type":"invalid_request_error","param":"tools.0","code":"invalid_parameter"}}"#,
            "application/json",
        ))
        .expect(1)
        .mount(&server)
        .await;
    let provider = test_provider(&format!("{}/v1", server.uri()));

    let error = provider
        .responses(TEST_MODEL)
        .expect("model")
        .generate(user_request("hello"), CallOptions::default())
        .await
        .expect_err("request should fail");

    let diagnostics = error.diagnostics().expect("diagnostics");
    assert_eq!(error.kind(), ErrorKind::InvalidInput);
    assert_eq!(diagnostics.provider_code(), Some("invalid_parameter"));
    assert_eq!(diagnostics.provider_param(), Some("tools.0"));
    assert_eq!(diagnostics.request_id(), Some("ark-request-42"));
    server.verify().await;
}

#[tokio::test]
async fn responses_remote_mcp_adds_the_required_beta_header_and_typed_controls() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .and(|request: &wiremock::Request| request.url.query().is_none())
        .and(header(ARK_BETA_MCP_HEADER, "true"))
        .and(body_string_contains(r#""type":"mcp""#))
        .and(body_string_contains(r#""server_label":"docs""#))
        .and(body_string_contains(r#""allowed_tools":["search"]"#))
        .and(body_string_contains(r#""require_approval":"always""#))
        .respond_with(ResponseTemplate::new(200).set_body_raw(format!(
            r#"{{"id":"resp-mcp","created_at":1785811200,"model":"{TEST_MODEL}","status":"completed","output":[{{"id":"msg-1","type":"message","role":"assistant","status":"completed","content":[{{"type":"output_text","text":"ok","annotations":[]}}]}}],"usage":{{"input_tokens":1,"input_tokens_details":{{"cached_tokens":0}},"output_tokens":1,"output_tokens_details":{{"reasoning_tokens":0}},"total_tokens":2}},"error":null,"incomplete_details":null,"reasoning":null}}"#
        ), "application/json"))
        .expect(1)
        .mount(&server)
        .await;
    let provider = test_provider(&format!("{}/v1", server.uri()));
    let mcp = ArkMcpTool::new("docs", "https://mcp.example.test/sse")
        .with_allowed_tool("search")
        .with_approval(ArkMcpApproval::Always);
    let options = ArkResponsesOptions::new().with_native_tool(ArkResponsesTool::remote_mcp(mcp));
    let model = provider.responses(TEST_MODEL).expect("model");
    let call_options = CallOptions::default()
        .with_provider_options_for(&model, &options)
        .expect("call options");

    model
        .generate(user_request("search"), call_options)
        .await
        .expect("response");

    server.verify().await;
}
