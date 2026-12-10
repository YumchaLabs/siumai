use futures_util::StreamExt;
use siumai_core::{
    CallOptions, ErrorKind, LanguageModel, LanguageRequest, LanguageStreamEvent, Message,
    MessageRole, ReasoningEffort, ReplayDomain, ReplayDomainId, StreamTerminal, UsageValue,
};
use siumai_providers_compat::moonshotai::{
    KIMI_K3, KimiAssistantPartial, KimiFileUpload, KimiFileUploadPurpose, KimiLanguageOptions,
    KimiReasoningEffort, MoonshotCredential, MoonshotProvider,
};
use siumai_transport::EndpointConfig;
use wiremock::matchers::{body_string_contains, header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

fn provider(base_url: String) -> MoonshotProvider {
    MoonshotProvider::builder(MoonshotCredential::api_key("test-key"))
        .with_endpoint(EndpointConfig::local_explicit(base_url).expect("local endpoint"))
        .with_replay_domain(ReplayDomain::custom(
            ReplayDomainId::new("moonshot-test-endpoint").expect("replay domain"),
        ))
        .build()
        .expect("provider")
}

fn request() -> LanguageRequest {
    LanguageRequest::new(vec![Message::text(MessageRole::User, "hello")])
}

#[tokio::test]
async fn typed_kimi_options_and_cache_usage_survive_direct_generation() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(|request: &wiremock::Request| request.url.query().is_none())
        .and(header("authorization", "Bearer test-key"))
        .and(body_string_contains(r#""model":"kimi-k3""#))
        .and(body_string_contains(r#""reasoning_effort":"high""#))
        .and(body_string_contains(r#""stream":false"#))
        .respond_with(ResponseTemplate::new(200).set_body_raw(
            r#"{"id":"chat-1","model":"kimi-k3","choices":[{"index":0,"message":{"role":"assistant","content":"ok","reasoning_content":"why"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12,"cached_tokens":7}}"#,
            "application/json",
        ))
        .expect(1)
        .mount(&server)
        .await;
    let model = provider(format!("{}/v1", server.uri()))
        .language(KIMI_K3)
        .expect("model");
    let kimi_options = KimiLanguageOptions::new().with_reasoning_effort(KimiReasoningEffort::High);
    let options = CallOptions::default()
        .with_provider_options_for(&model, &kimi_options)
        .expect("call options");

    let mut matching = request();
    matching.generation.reasoning = Some(ReasoningEffort::High);
    let response = model
        .generate(matching, options.clone())
        .await
        .expect("response");

    let mut conflicting = request();
    conflicting.generation.reasoning = Some(ReasoningEffort::Low);
    let error = model.generate(conflicting, options).await.unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidInput);
    assert!(error.to_string().contains("reasoning conflicts"));

    assert_eq!(response.usage().cache_read_tokens, UsageValue::Known(7));
    server.verify().await;
}

#[tokio::test]
async fn trailing_choice_usage_settles_one_completed_stream() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(|request: &wiremock::Request| request.url.query().is_none())
        .and(body_string_contains(r#""stream":true"#))
        .respond_with(ResponseTemplate::new(200).set_body_raw(concat!(
            "data: {\"id\":\"chat-1\",\"model\":\"kimi-k3\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},\"finish_reason\":null}]}\n\n",
            "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\",\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":2,\"total_tokens\":12,\"cached_tokens\":7}}]}\n\n",
            "data: [DONE]\n\n"
        ), "text/event-stream"))
        .expect(1)
        .mount(&server)
        .await;
    let model = provider(format!("{}/v1", server.uri()))
        .language(KIMI_K3)
        .expect("model");

    let events = model
        .stream(request(), CallOptions::default())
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
    assert_eq!(
        response
            .expect("completed response")
            .usage()
            .cache_read_tokens,
        UsageValue::Known(7)
    );
    server.verify().await;
}

#[tokio::test]
async fn provider_error_keeps_typed_sanitized_diagnostics() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(|request: &wiremock::Request| request.url.query().is_none())
        .respond_with(ResponseTemplate::new(400)
            .insert_header("x-request-id", "kimi-request-42")
            .insert_header("retry-after", "2")
            .set_body_raw(
            r#"{"error":{"message":"invalid thinking configuration","type":"invalid_request_error","param":"thinking.keep","code":"invalid_parameter"}}"#,
            "application/json",
        ))
        .expect(1)
        .mount(&server)
        .await;
    let model = provider(format!("{}/v1", server.uri()))
        .language(KIMI_K3)
        .expect("model");

    let error = model
        .generate(request(), CallOptions::default())
        .await
        .expect_err("provider error");
    let diagnostics = error.diagnostics().expect("diagnostics");

    assert_eq!(error.kind(), ErrorKind::InvalidInput);
    assert_eq!(diagnostics.status(), Some(400));
    assert_eq!(diagnostics.provider_code(), Some("invalid_parameter"));
    assert_eq!(diagnostics.provider_type(), Some("invalid_request_error"));
    assert_eq!(diagnostics.provider_param(), Some("thinking.keep"));
    assert_eq!(diagnostics.request_id(), Some("kimi-request-42"));
    assert_eq!(
        diagnostics.retry_after(),
        Some(std::time::Duration::from_secs(2))
    );
    server.verify().await;
}

#[tokio::test]
async fn partial_mode_projects_from_the_final_assistant_annotation() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(|request: &wiremock::Request| request.url.query().is_none())
        .and(body_string_contains(r#""role":"assistant""#))
        .and(body_string_contains(r#""content":"The answer is""#))
        .and(body_string_contains(r#""partial":true"#))
        .respond_with(ResponseTemplate::new(200).set_body_raw(
            r#"{"id":"chat-partial","model":"kimi-k3","choices":[{"index":0,"message":{"role":"assistant","content":" 42"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":2,"total_tokens":12}}"#,
            "application/json",
        ))
        .expect(1)
        .mount(&server)
        .await;
    let partial = Message::assistant("The answer is")
        .with_provider_annotation(&KimiAssistantPartial::new())
        .expect("partial annotation");
    let model = provider(format!("{}/v1", server.uri()))
        .language(KIMI_K3)
        .expect("model");

    model
        .generate(
            LanguageRequest::new(vec![Message::user("continue"), partial]),
            CallOptions::default(),
        )
        .await
        .expect("partial response");

    server.verify().await;
}

#[tokio::test]
async fn partial_mode_rejects_non_final_or_non_text_annotations_before_transport() {
    let server = MockServer::start().await;
    let model = provider(format!("{}/v1", server.uri()))
        .language("kimi-k4-future")
        .expect("future model");
    let partial = Message::assistant("prefix")
        .with_provider_annotation(&KimiAssistantPartial::new())
        .expect("partial annotation");

    let error = model
        .generate(
            LanguageRequest::new(vec![partial, Message::user("not final")]),
            CallOptions::default(),
        )
        .await
        .expect_err("non-final partial must fail");

    assert_eq!(error.kind(), ErrorKind::InvalidInput);
}

#[tokio::test]
async fn files_use_the_provider_owned_lifecycle_and_sanitize_errors() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/files"))
        .and(|request: &wiremock::Request| request.url.query().is_none())
        .and(header("authorization", "Bearer test-key"))
        .and(body_string_contains("file-extract"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(
            r#"{"id":"file-1","object":"file","bytes":5,"created_at":1,"filename":"notes.txt","purpose":"file-extract","status":"ok","status_details":null,"future":true}"#,
            "application/json",
        ))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/v1/files/file-1/content"))
        .and(|request: &wiremock::Request| request.url.query().is_none())
        .respond_with(ResponseTemplate::new(200).set_body_raw("hello", "text/plain"))
        .expect(1)
        .mount(&server)
        .await;
    let provider = provider(format!("{}/v1", server.uri()));
    let file = provider
        .files()
        .upload(
            KimiFileUpload::new(
                "notes.txt",
                "text/plain",
                b"hello".to_vec(),
                KimiFileUploadPurpose::FileExtract,
            )
            .expect("upload"),
        )
        .await
        .expect("file");

    assert_eq!(file.id, "file-1");
    assert_eq!(provider.files().content("file-1").await.unwrap(), "hello");
    server.verify().await;
}
