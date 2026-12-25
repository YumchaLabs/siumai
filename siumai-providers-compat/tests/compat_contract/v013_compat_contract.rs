use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use async_trait::async_trait;
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use futures_util::StreamExt;
use serde_json::{Value, json};
use siumai_core::{
    CallOptions, ContentPart, EmbeddingModel, EmbeddingRequest, ErrorKind, GenerationConfig,
    ImageModel, ImageRequest, LanguageModel, LanguageRequest, LanguageStreamEvent, Message, Model,
    ModelId, ReasoningEffort, ReplayDomain, ReplayDomainId, SpeechModel, SpeechRequest,
    StreamTerminal, StructuredOutputSpec, ToolSpec, UsageValue, VideoModel, VideoRequest,
};
use siumai_providers_compat::{
    AzureCredential, AzureOpenAiProvider, AzureTokenProvider, BearerCredential, CerebrasProvider,
    CredentialRequest, CredentialSourceError, DeepInfraProvider, FireworksProvider,
    LmStudioProvider, MistralProvider, NvidiaProvider, OllamaProvider, OpenAiCompatibleProvider,
    OpenRouterOptions, OpenRouterProvider, PerplexityAgentOptions, PerplexityApiMode,
    PerplexityEmbeddingEncodingFormat, PerplexityEmbeddingOptions, PerplexityProvider,
    SiliconFlowProvider, TogetherProvider, VllmProvider,
};
use siumai_transport::EndpointConfig;
use wiremock::matchers::{body_json, body_partial_json, header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

fn hello_request() -> LanguageRequest {
    LanguageRequest::new(vec![Message::user("hello")])
}

fn ok_chat_body(model: &str, content: &str) -> Value {
    json!({
        "id": "chat-ok",
        "model": model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": content},
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
    })
}

fn custom_replay(name: &str) -> ReplayDomain {
    ReplayDomain::custom(ReplayDomainId::new(name).unwrap())
}

#[test]
fn all_13_presets_accept_lan_custom_endpoint_config() {
    let lan = EndpointConfig::custom("http://192.168.1.42:8080/v1").unwrap();
    let azure_lan = EndpointConfig::custom("http://192.168.1.42:8080/openai/v1").unwrap();

    OllamaProvider::builder()
        .with_endpoint(lan.clone())
        .build()
        .unwrap();
    LmStudioProvider::builder()
        .with_endpoint(lan.clone())
        .build()
        .unwrap();
    VllmProvider::builder()
        .with_endpoint(lan.clone())
        .build()
        .unwrap();
    OpenRouterProvider::builder()
        .with_endpoint(lan.clone())
        .with_api_key("test-key")
        .build()
        .unwrap();
    MistralProvider::builder()
        .with_endpoint(lan.clone())
        .with_api_key("test-key")
        .build()
        .unwrap();
    AzureOpenAiProvider::builder()
        .with_endpoint(azure_lan)
        .with_api_key("test-key")
        .build()
        .unwrap();
    PerplexityProvider::builder()
        .with_endpoint(lan.clone())
        .with_api_key("test-key")
        .build()
        .unwrap();
    CerebrasProvider::builder()
        .with_endpoint(lan.clone())
        .with_api_key("test-key")
        .build()
        .unwrap();
    DeepInfraProvider::builder()
        .with_endpoint(lan.clone())
        .with_api_key("test-key")
        .build()
        .unwrap();
    TogetherProvider::builder()
        .with_endpoint(lan.clone())
        .with_api_key("test-key")
        .build()
        .unwrap();
    FireworksProvider::builder()
        .with_endpoint(lan.clone())
        .with_api_key("test-key")
        .build()
        .unwrap();
    SiliconFlowProvider::builder()
        .with_endpoint(lan.clone())
        .with_api_key("test-key")
        .build()
        .unwrap();
    NvidiaProvider::builder()
        .with_endpoint(lan)
        .with_api_key("test-key")
        .build()
        .unwrap();
}

#[test]
fn localhost_loopback_and_lan_preserve_tool_suppression() {
    for url in [
        "http://localhost:11434/v1",
        "http://127.0.0.1:11434/v1",
        "http://[::1]:11434/v1",
    ] {
        assert!(
            OllamaProvider::builder()
                .with_base_url(url)
                .build()
                .unwrap()
                .language_model("qwen3")
                .unwrap()
                .supports_tool_suppression(),
            "ollama {url}"
        );
        assert!(
            LmStudioProvider::builder()
                .with_base_url(url)
                .build()
                .unwrap()
                .language_model("qwen3")
                .unwrap()
                .supports_tool_suppression(),
            "lmstudio {url}"
        );
        assert!(
            VllmProvider::builder()
                .with_base_url(url)
                .build()
                .unwrap()
                .language_model("qwen3")
                .unwrap()
                .supports_tool_suppression(),
            "vllm {url}"
        );
        assert!(
            OpenAiCompatibleProvider::custom("local", url)
                .unwrap()
                .build()
                .unwrap()
                .language("qwen3")
                .unwrap()
                .supports_tool_suppression(),
            "compat {url}"
        );
    }

    let lan = EndpointConfig::custom("http://192.168.1.99:11434/v1").unwrap();
    assert!(
        OllamaProvider::builder()
            .with_endpoint(lan.clone())
            .build()
            .unwrap()
            .language_model("qwen3")
            .unwrap()
            .supports_tool_suppression()
    );
    assert!(
        OpenAiCompatibleProvider::custom_endpoint("lan", lan)
            .unwrap()
            .build()
            .unwrap()
            .language("qwen3")
            .unwrap()
            .supports_tool_suppression()
    );
}

#[tokio::test]
async fn openrouter_decodes_and_replays_reasoning_details_and_allows_16_models() {
    let server = MockServer::start().await;
    let sse = concat!(
        "data: {\"id\":\"or-1\",\"model\":\"google/gemini-2.5-pro\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"reasoning_details\":[{\"id\":\"g1\",\"type\":\"reasoning.encrypted\",\"data\":\"sig-123\",\"index\":0}]},\"finish_reason\":null}]}\n\n",
        "data: {\"id\":\"or-1\",\"model\":\"google/gemini-2.5-pro\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"answer\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":3,\"total_tokens\":8}}\n\n",
        "data: [DONE]\n\n"
    );
    Mock::given(method("POST"))
        .and(path("/api/v1/chat/completions"))
        .and(body_partial_json(json!({"stream": true})))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_raw(sse, "text/event-stream"),
        )
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/api/v1/chat/completions"))
        .and(body_partial_json(json!({"stream": false})))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(ok_chat_body("google/gemini-2.5-pro", "turn-2")),
        )
        .expect(1)
        .mount(&server)
        .await;

    let provider = OpenRouterProvider::builder()
        .with_endpoint(EndpointConfig::custom(format!("{}/api/v1", server.uri())).unwrap())
        .with_api_key("test-key")
        .build()
        .unwrap();
    let model = provider.language_model("google/gemini-2.5-pro").unwrap();
    let events = model
        .stream(hello_request(), CallOptions::default())
        .await
        .unwrap()
        .collect::<Vec<_>>()
        .await;
    let first = events
        .iter()
        .find_map(|event| match event {
            LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }) => {
                Some(response.as_ref())
            }
            _ => None,
        })
        .expect("completed stream");
    let assistant = first
        .project_assistant_history()
        .message()
        .cloned()
        .unwrap();

    // 1 primary + 15 fallbacks = 16 total models should succeed.
    let options = OpenRouterOptions {
        models: (1..=15).map(|i| format!("vendor/model-{i}")).collect(),
        ..Default::default()
    };
    let call = CallOptions::default()
        .with_provider_options_for(&model, &options)
        .unwrap();
    let turn2 = model
        .generate(
            LanguageRequest::new(vec![
                Message::user("hello"),
                assistant,
                Message::user("more"),
            ]),
            call,
        )
        .await
        .unwrap();
    assert_eq!(turn2.output_text().as_deref(), Some("turn-2"));

    let requests = server.received_requests().await.unwrap();
    let turn2_body: Value = serde_json::from_slice(&requests[1].body).unwrap();
    assert_eq!(
        turn2_body["messages"][1]["reasoning_details"],
        json!([{"id": "g1", "type": "reasoning.encrypted", "data": "sig-123", "index": 0}])
    );
    assert_eq!(turn2_body["models"].as_array().unwrap().len(), 16);
}

#[tokio::test]
async fn mistral_thinking_content_blocks_stream_and_replay() {
    let server = MockServer::start().await;
    let sse = concat!(
        "data: {\"id\":\"mis-1\",\"model\":\"magistral-medium-latest\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":[{\"type\":\"thinking\",\"thinking\":[{\"type\":\"text\",\"text\":\"plan \"}]}]},\"finish_reason\":null}]}\n\n",
        "data: {\"id\":\"mis-1\",\"model\":\"magistral-medium-latest\",\"choices\":[{\"index\":0,\"delta\":{\"content\":[{\"type\":\"thinking\",\"thinking\":[{\"type\":\"text\",\"text\":\"carefully\"}]}]},\"finish_reason\":null}]}\n\n",
        "data: {\"id\":\"mis-1\",\"model\":\"magistral-medium-latest\",\"choices\":[{\"index\":0,\"delta\":{\"content\":[{\"type\":\"text\",\"text\":\"final\"}]},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":6,\"completion_tokens\":4,\"total_tokens\":10}}\n\n",
        "data: [DONE]\n\n"
    );
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_partial_json(json!({"stream": true})))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_raw(sse, "text/event-stream"),
        )
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_partial_json(json!({"stream": false})))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(ok_chat_body("magistral-medium-latest", "ok")),
        )
        .expect(1)
        .mount(&server)
        .await;

    let provider = MistralProvider::builder()
        .with_endpoint(EndpointConfig::custom(format!("{}/v1", server.uri())).unwrap())
        .with_api_key("test-key")
        .build()
        .unwrap();
    let model = provider.language_model("magistral-medium-latest").unwrap();
    let events = model
        .stream(hello_request(), CallOptions::default())
        .await
        .unwrap()
        .collect::<Vec<_>>()
        .await;
    let first = events
        .iter()
        .find_map(|event| match event {
            LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }) => {
                Some(response.as_ref())
            }
            _ => None,
        })
        .expect("completed stream");
    assert!(first.content().iter().any(|part| matches!(
        part,
        ContentPart::Reasoning { text } if text == "plan carefully"
    )));
    assert_eq!(first.output_text().as_deref(), Some("final"));

    let assistant = first
        .project_assistant_history()
        .message()
        .cloned()
        .unwrap();
    model
        .generate(
            LanguageRequest::new(vec![Message::user("hi"), assistant, Message::user("next")]),
            CallOptions::default(),
        )
        .await
        .unwrap();

    let requests = server.received_requests().await.unwrap();
    let turn2_body: Value = serde_json::from_slice(&requests[1].body).unwrap();
    let assistant_content = turn2_body["messages"][1]["content"]
        .as_array()
        .expect("Mistral replays reasoning as content array blocks");
    assert_eq!(assistant_content[0]["type"], "thinking");
    assert_eq!(
        assistant_content[0]["thinking"],
        json!([{"type": "text", "text": "plan carefully"}])
    );
    assert_eq!(
        assistant_content[1],
        json!({"type": "text", "text": "final"})
    );
}

#[tokio::test]
async fn cerebras_sends_max_completion_tokens_and_replays_reasoning_field() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(ok_chat_body("gpt-oss-120b", "ok")))
        .expect(1)
        .mount(&server)
        .await;

    let provider = CerebrasProvider::builder()
        .with_endpoint(EndpointConfig::custom(format!("{}/v1", server.uri())).unwrap())
        .with_api_key("test-key")
        .build()
        .unwrap();
    let model = provider.language_model("gpt-oss-120b").unwrap();

    let assistant = Message::new(
        siumai_core::MessageRole::Assistant,
        vec![
            siumai_core::MessagePart::new(ContentPart::Reasoning {
                text: "chain".to_owned(),
            }),
            siumai_core::MessagePart::new(ContentPart::Text {
                text: "prior".to_owned(),
            }),
        ],
    );
    let mut request =
        LanguageRequest::new(vec![Message::user("hi"), assistant, Message::user("next")]);
    request.generation = GenerationConfig::default().with_max_output_tokens(256);

    model
        .generate(request, CallOptions::default())
        .await
        .unwrap();
    let requests = server.received_requests().await.unwrap();
    let body: Value = serde_json::from_slice(&requests[0].body).unwrap();
    assert_eq!(body["max_completion_tokens"], 256);
    assert!(body.get("max_tokens").is_none());
    assert_eq!(body["messages"][1]["reasoning"], "chain");
    assert!(body["messages"][1].get("reasoning_content").is_none());
}

#[tokio::test]
async fn deepinfra_adds_reasoning_tokens_to_output_tokens_buffered_and_stream() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/openai/chat/completions"))
        .and(body_partial_json(json!({"stream": false})))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "di-1",
            "model": "google/gemini-2.5-flash",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "answer"},
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 12,
                "total_tokens": 62,
                "completion_tokens_details": {"reasoning_tokens": 40}
            }
        })))
        .expect(1)
        .mount(&server)
        .await;
    let sse = concat!(
        "data: {\"id\":\"di-2\",\"model\":\"google/gemini-2.5-flash\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\n",
        "data: {\"id\":\"di-2\",\"model\":\"google/gemini-2.5-flash\",\"choices\":[],\"usage\":{\"prompt_tokens\":10,\"completion_tokens\":8,\"total_tokens\":48,\"completion_tokens_details\":{\"reasoning_tokens\":30}}}\n\n",
        "data: [DONE]\n\n"
    );
    Mock::given(method("POST"))
        .and(path("/v1/openai/chat/completions"))
        .and(body_partial_json(json!({"stream": true})))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_raw(sse, "text/event-stream"),
        )
        .expect(1)
        .mount(&server)
        .await;

    let provider = DeepInfraProvider::builder()
        .with_endpoint(EndpointConfig::custom(format!("{}/v1/openai", server.uri())).unwrap())
        .with_api_key("test-key")
        .build()
        .unwrap();
    let model = provider.language_model("google/gemini-2.5-flash").unwrap();

    let buffered = model
        .generate(hello_request(), CallOptions::default())
        .await
        .unwrap();
    assert_eq!(buffered.usage().output_tokens, UsageValue::Known(52));
    assert_eq!(buffered.usage().reasoning_tokens, UsageValue::Known(40));

    let events = model
        .stream(hello_request(), CallOptions::default())
        .await
        .unwrap()
        .collect::<Vec<_>>()
        .await;
    let streamed = events
        .iter()
        .find_map(|event| match event {
            LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }) => {
                Some(response.as_ref())
            }
            _ => None,
        })
        .expect("completed stream");
    assert_eq!(streamed.usage().output_tokens, UsageValue::Known(38));
    assert_eq!(streamed.usage().reasoning_tokens, UsageValue::Known(30));
}

struct MockEntraTokenProvider {
    calls: AtomicUsize,
}

#[async_trait]
impl AzureTokenProvider for MockEntraTokenProvider {
    async fn acquire_token(
        &self,
        request: CredentialRequest,
    ) -> Result<BearerCredential, CredentialSourceError> {
        let count = self.calls.fetch_add(1, Ordering::SeqCst);
        match (count, request) {
            (0, CredentialRequest::MissingOrExpired) => Ok(BearerCredential::new("entra-token-1")),
            (_, CredentialRequest::AfterUnauthorized) => Ok(BearerCredential::new("entra-token-2")),
            _ => Err(CredentialSourceError::unavailable()),
        }
    }
}

#[tokio::test]
async fn azure_entra_id_refresh_and_newer_api_version_speech_with_instructions() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/openai/deployments/tts-prod/audio/speech"))
        .and(header("authorization", "Bearer entra-token-1"))
        .respond_with(ResponseTemplate::new(401))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/openai/deployments/tts-prod/audio/speech"))
        .and(header("authorization", "Bearer entra-token-2"))
        .and(body_json(json!({
            "input": "hello world",
            "voice": "alloy",
            "response_format": "mp3",
            "instructions": "Speak warmly"
        })))
        .respond_with(ResponseTemplate::new(200).set_body_raw(b"ID3test".to_vec(), "audio/mpeg"))
        .expect(1)
        .mount(&server)
        .await;

    let token_provider = Arc::new(MockEntraTokenProvider {
        calls: AtomicUsize::new(0),
    });
    let endpoint = EndpointConfig::custom(format!(
        "{}/openai/deployments/tts-prod?api-version=2025-06-01-preview",
        server.uri()
    ))
    .unwrap();
    let provider = AzureOpenAiProvider::builder()
        .with_endpoint(endpoint)
        .with_credential(AzureCredential::token_provider(token_provider.clone()))
        .build()
        .unwrap();
    let speech = provider.speech_model("tts-prod").unwrap();
    let response = speech
        .synthesize(
            SpeechRequest::new("hello world")
                .unwrap()
                .with_voice("alloy")
                .unwrap()
                .with_instructions("Speak warmly")
                .unwrap(),
            CallOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(response.audio.as_ref(), b"ID3test");
    assert_eq!(token_provider.calls.load(Ordering::SeqCst), 2);

    let requests = server.received_requests().await.unwrap();
    assert_eq!(requests.len(), 2);
    assert!(!requests[0].headers.contains_key("api-key"));
    assert!(!requests[1].headers.contains_key("api-key"));
    server.verify().await;
}

#[tokio::test]
async fn perplexity_agent_default_buffered_stream_citations_tool_suppression_and_embeddings() {
    let server = MockServer::start().await;

    // 1. Buffered /v1/agent with preset + tools_disabled -> max_tool_calls: 0
    Mock::given(method("POST"))
        .and(path("/v1/agent"))
        .and(header("authorization", "Bearer pplx-key"))
        .and(body_json(json!({
            "preset": "fast",
            "input": [{"type": "message", "role": "user", "content": "hello"}],
            "instructions": "Be concise",
            "max_tool_calls": 0
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "resp-agent-1",
            "created_at": 1700000000,
            "model": "perplexity/sonar",
            "object": "response",
            "status": "completed",
            "output": [
                {
                    "type": "search_results",
                    "queries": ["rust siumai"],
                    "results": [{
                        "id": 1,
                        "title": "Rust Docs",
                        "url": "https://doc.rust-lang.org/book/",
                        "snippet": "The Rust book"
                    }]
                },
                {
                    "type": "message",
                    "id": "msg_1",
                    "content": [{
                        "type": "output_text",
                        "text": "Hello from Agent API",
                        "annotations": [{
                            "type": "url_citation",
                            "url": "https://doc.rust-lang.org/book/",
                            "title": "Rust Docs"
                        }]
                    }]
                }
            ],
            "usage": {
                "input_tokens": 12,
                "output_tokens": 8,
                "total_tokens": 20,
                "output_tokens_details": {"reasoning_tokens": 3}
            }
        })))
        .expect(1)
        .mount(&server)
        .await;

    // 2. Streaming /v1/agent emitting streaming citations before terminal
    let agent_sse = concat!(
        "data: {\"type\":\"response.created\",\"response\":{\"id\":\"resp-agent-2\",\"created_at\":1700000001,\"model\":\"perplexity/sonar\",\"object\":\"response\",\"output\":[],\"status\":\"in_progress\"}}\n\n",
        "data: {\"type\":\"response.reasoning.started\",\"sequence_number\":1,\"thought\":\"searching\"}\n\n",
        "data: {\"type\":\"response.reasoning.search_results\",\"results\":[{\"id\":1,\"title\":\"Live Source\",\"url\":\"https://example.org/live\",\"snippet\":\"live excerpt\"}]}\n\n",
        "data: {\"type\":\"response.reasoning.stopped\"}\n\n",
        "data: {\"type\":\"response.output_text.delta\",\"item_id\":\"m1\",\"output_index\":0,\"content_index\":0,\"delta\":\"Streamed \"}\n\n",
        "data: {\"type\":\"response.output_text.delta\",\"item_id\":\"m1\",\"output_index\":0,\"content_index\":0,\"delta\":\"answer\"}\n\n",
        "data: {\"type\":\"response.output_text.done\",\"item_id\":\"m1\",\"output_index\":0,\"content_index\":0,\"text\":\"Streamed answer\"}\n\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp-agent-2\",\"created_at\":1700000001,\"model\":\"perplexity/sonar\",\"object\":\"response\",\"status\":\"completed\",\"output\":[{\"type\":\"message\",\"id\":\"m1\",\"content\":[{\"type\":\"output_text\",\"text\":\"Streamed answer\"}]}],\"usage\":{\"input_tokens\":5,\"output_tokens\":4,\"total_tokens\":9}}}\n\n"
    );
    Mock::given(method("POST"))
        .and(path("/v1/agent"))
        .and(body_partial_json(
            json!({"model": "perplexity/sonar", "stream": true}),
        ))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_raw(agent_sse, "text/event-stream"),
        )
        .expect(1)
        .mount(&server)
        .await;

    // 3. Perplexity quantized embeddings (/v1/embeddings)
    let int8_b64 = STANDARD.encode([0x01u8, 0xffu8]); // [1, -1]
    let bin_b64 = STANDARD.encode([0x80u8, 0x05u8]); // [128, 5]
    Mock::given(method("POST"))
        .and(path("/v1/embeddings"))
        .and(body_json(json!({
            "model": "pplx-embed-v1-0.6b",
            "input": ["alpha"],
            "encoding_format": "base64_int8"
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": [{"embedding": int8_b64}],
            "usage": {"prompt_tokens": 2}
        })))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/embeddings"))
        .and(body_json(json!({
            "model": "pplx-embed-v1-0.6b",
            "input": ["beta"],
            "encoding_format": "base64_binary"
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": [{"embedding": bin_b64}],
            "usage": {"prompt_tokens": 3}
        })))
        .expect(1)
        .mount(&server)
        .await;

    let provider = PerplexityProvider::builder()
        .with_endpoint(EndpointConfig::custom(server.uri()).unwrap())
        .with_api_key("pplx-key")
        .build()
        .unwrap();
    assert_eq!(provider.api_mode(), PerplexityApiMode::Agent);

    let preset_model = provider.language_model("fast").unwrap();
    assert_eq!(preset_model.api_mode(), PerplexityApiMode::Agent);
    assert!(preset_model.supports_tool_suppression());

    let agent_options = PerplexityAgentOptions {
        instructions: Some("Be concise".to_owned()),
        tools: vec![json!({"type": "web_search"})],
        ..Default::default()
    };
    let req =
        hello_request()
            .with_tools([ToolSpec::new("lookup", None, json!({"type": "object"})).unwrap()]);
    let call = CallOptions::default()
        .with_tools_disabled(true)
        .with_provider_options_for(&preset_model, &agent_options)
        .unwrap();
    let buffered = preset_model.generate(req, call).await.unwrap();
    assert_eq!(buffered.id(), Some("resp-agent-1"));
    assert_eq!(
        buffered.output_text().as_deref(),
        Some("Hello from Agent API")
    );
    assert_eq!(buffered.usage().reasoning_tokens, UsageValue::Known(3));
    assert!(buffered.content().iter().any(|part| matches!(
        part,
        ContentPart::Citation(citation)
            if citation.url.as_deref() == Some("https://doc.rust-lang.org/book/")
                && citation.source_id == "1"
    )));

    let direct_model = provider.language_model("perplexity/sonar").unwrap();
    let events = direct_model
        .stream(hello_request(), CallOptions::default())
        .await
        .unwrap()
        .collect::<Vec<_>>()
        .await;
    let citation_pos = events
        .iter()
        .position(|event| {
            matches!(
                event,
                LanguageStreamEvent::Citation(citation)
                    if citation.url.as_deref() == Some("https://example.org/live")
            )
        })
        .expect("streaming Citation event must arrive before terminal");
    let terminal_pos = events
        .iter()
        .position(|event| event.terminal().is_some())
        .expect("terminal event");
    assert!(citation_pos < terminal_pos);

    let embed_model = provider.embedding("pplx-embed-v1-0.6b").unwrap();
    let int8_resp = embed_model
        .embed(
            EmbeddingRequest::new(["alpha"]).unwrap(),
            CallOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(int8_resp.embeddings, vec![vec![1.0, -1.0]]);

    let bin_opts = PerplexityEmbeddingOptions {
        encoding_format: Some(PerplexityEmbeddingEncodingFormat::Base64Binary),
    };
    let bin_call = CallOptions::default()
        .with_provider_options_for(&embed_model, &bin_opts)
        .unwrap();
    let bin_resp = embed_model
        .embed(EmbeddingRequest::new(["beta"]).unwrap(), bin_call)
        .await
        .unwrap();
    assert_eq!(
        bin_resp.embeddings,
        vec![vec![
            1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0
        ]]
    );
    server.verify().await;
}

#[tokio::test]
async fn branded_compat_providers_accept_safe_raw_options_and_block_protected_fields() {
    use siumai_providers_compat::{
        alibaba::{AlibabaCredential, AlibabaProvider},
        deepseek::{DeepSeekCredential, DeepSeekProvider},
        groq::{GroqCredential, GroqProvider},
        minimax::{MinimaxCredential, MinimaxProvider},
        moonshotai::{MoonshotCredential, MoonshotProvider},
        volcengine::{VolcengineCredential, VolcengineProvider},
        xai::{XaiCredential, XaiProvider},
    };

    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_partial_json(json!({"future_vendor_flag": "enabled"})))
        .respond_with(ResponseTemplate::new(200).set_body_json(ok_chat_body("future-model", "ok")))
        .expect(7)
        .mount(&server)
        .await;

    let endpoint = EndpointConfig::local_explicit(format!("{}/v1", server.uri())).unwrap();

    async fn verify_raw<M: LanguageModel>(model: M) {
        let ok_opts = CallOptions::default()
            .with_raw_provider_options_for(&model, json!({"future_vendor_flag": "enabled"}))
            .unwrap();
        let resp = model.generate(hello_request(), ok_opts).await.unwrap();
        assert_eq!(resp.output_text().as_deref(), Some("ok"));

        for forbidden in [
            json!({"api_key": "steal"}),
            json!({"authorization": "Bearer steal"}),
            json!({"model": "hijacked"}),
            json!({"endpoint": "https://evil.example"}),
        ] {
            let bad_opts = CallOptions::default()
                .with_raw_provider_options_for(&model, forbidden)
                .unwrap();
            let err = model.generate(hello_request(), bad_opts).await.unwrap_err();
            assert_eq!(err.kind(), ErrorKind::InvalidInput);
        }
    }

    verify_raw(
        DeepSeekProvider::builder(DeepSeekCredential::api_key("k"))
            .with_endpoint(endpoint.clone())
            .with_replay_domain(custom_replay("ds"))
            .build()
            .unwrap()
            .chat_completions("future-model")
            .unwrap(),
    )
    .await;
    verify_raw(
        AlibabaProvider::builder(AlibabaCredential::api_key("k"))
            .with_language_endpoint(endpoint.clone())
            .with_replay_domain(custom_replay("ali"))
            .build()
            .unwrap()
            .chat_completions("future-model")
            .unwrap(),
    )
    .await;
    verify_raw(
        VolcengineProvider::builder(VolcengineCredential::api_key("k"))
            .with_endpoint(endpoint.clone())
            .with_replay_domain(custom_replay("volc"))
            .build()
            .unwrap()
            .chat_completions("future-model")
            .unwrap(),
    )
    .await;
    verify_raw(
        MoonshotProvider::builder(MoonshotCredential::api_key("k"))
            .with_endpoint(endpoint.clone())
            .with_replay_domain(custom_replay("kimi"))
            .build()
            .unwrap()
            .language("future-model")
            .unwrap(),
    )
    .await;
    verify_raw(
        MinimaxProvider::builder(MinimaxCredential::api_key("k"))
            .with_openai_endpoint(endpoint.clone())
            .with_openai_replay_domain(custom_replay("mm"))
            .build()
            .unwrap()
            .chat_completions("future-model")
            .unwrap(),
    )
    .await;
    verify_raw(
        XaiProvider::builder(XaiCredential::api_key("k"))
            .with_endpoint(endpoint.clone())
            .with_replay_domain(custom_replay("xai"))
            .build()
            .unwrap()
            .chat_completions("future-model")
            .unwrap(),
    )
    .await;
    verify_raw(
        GroqProvider::builder(GroqCredential::api_key("k"))
            .with_endpoint(endpoint)
            .with_replay_domain(custom_replay("groq"))
            .build()
            .unwrap()
            .chat_completions("future-model")
            .unwrap(),
    )
    .await;

    server.verify().await;
}

#[tokio::test]
async fn alibaba_preserve_thinking_false_omits_reasoning_history() {
    use siumai_providers_compat::alibaba::{
        AlibabaCredential, AlibabaProvider, options::AlibabaChatOptions,
    };

    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(ok_chat_body("qwen-plus", "ok")))
        .expect(1)
        .mount(&server)
        .await;

    let provider = AlibabaProvider::builder(AlibabaCredential::api_key("k"))
        .with_language_endpoint(
            EndpointConfig::local_explicit(format!("{}/v1", server.uri())).unwrap(),
        )
        .with_replay_domain(custom_replay("ali-preserve"))
        .build()
        .unwrap();
    let model = provider.chat_completions("qwen-plus").unwrap();
    let assistant = Message::new(
        siumai_core::MessageRole::Assistant,
        vec![
            siumai_core::MessagePart::new(ContentPart::Reasoning {
                text: "old thoughts".to_owned(),
            }),
            siumai_core::MessagePart::new(ContentPart::Text {
                text: "prior".to_owned(),
            }),
        ],
    );
    let opts = AlibabaChatOptions::new().with_preserve_thinking(false);
    let call = CallOptions::default()
        .with_provider_options_for(&model, &opts)
        .unwrap();
    model
        .generate(
            LanguageRequest::new(vec![Message::user("hi"), assistant, Message::user("next")]),
            call,
        )
        .await
        .unwrap();

    let requests = server.received_requests().await.unwrap();
    let body: Value = serde_json::from_slice(&requests[0].body).unwrap();
    assert_eq!(body["preserve_thinking"], false);
    assert!(body["messages"][1].get("reasoning_content").is_none());
}

#[test]
fn volcengine_byteplus_southeast_region_uses_official_origin_and_replay_domain() {
    use siumai_providers_compat::volcengine::{
        VolcengineCredential, VolcengineProvider, VolcengineRegion,
    };

    assert_eq!(
        VolcengineRegion::BytePlusSoutheast.base_url(),
        "https://ark.ap-southeast.bytepluses.com/api/v3"
    );
    let provider = VolcengineProvider::builder(VolcengineCredential::api_key("test-key"))
        .with_region(VolcengineRegion::BytePlusSoutheast)
        .build()
        .unwrap();
    let model = provider.responses("future-seed").unwrap();
    let replay = model.descriptor().scope().replay_domain().unwrap();
    assert!(replay.audience().is_official());
    assert_eq!(
        replay.audience().id().as_str(),
        "volcengine-byteplus-ap-southeast"
    );
}

#[tokio::test]
async fn moonshotai_maps_minimal_medium_none_and_normalizes_mfjs_schemas() {
    use siumai_providers_compat::moonshotai::{
        KIMI_K2_6, KIMI_K3, MoonshotCredential, MoonshotProvider,
    };

    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(ok_chat_body(KIMI_K3, "ok")))
        .expect(4)
        .mount(&server)
        .await;

    let provider = MoonshotProvider::builder(MoonshotCredential::api_key("test-key"))
        .with_endpoint(EndpointConfig::local_explicit(format!("{}/v1", server.uri())).unwrap())
        .with_replay_domain(custom_replay("kimi-map"))
        .build()
        .unwrap();

    let k3 = provider.language(KIMI_K3).unwrap();
    for (effort, expected_wire) in [
        (ReasoningEffort::Minimal, "low"),
        (ReasoningEffort::Medium, "high"),
        (ReasoningEffort::None, "low"),
    ] {
        let mut req = hello_request();
        req.generation.reasoning = Some(effort);
        if effort == ReasoningEffort::Minimal {
            req = req.with_structured_output(StructuredOutputSpec {
                name: "union_out".to_owned(),
                description: None,
                schema: json!({
                    "anyOf": [
                        {
                            "type": "object",
                            "properties": {
                                "pair": {"type": "array", "items": [{"type": "string"}, {"type": "number"}]},
                                "tag": {"type": "string", "anyOf": [{"const": "a"}, {"const": "b"}]}
                            }
                        },
                        {
                            "type": "object",
                            "properties": {"other": {"type": "boolean"}}
                        }
                    ]
                }),
                strict: true,
            });
        }
        let response = k3.generate(req, CallOptions::default()).await.unwrap();
        assert!(
            !response.warnings().is_empty(),
            "mapped effort {effort:?} should emit compatibility warning"
        );
        let requests = server.received_requests().await.unwrap();
        let body: Value = serde_json::from_slice(&requests.last().unwrap().body).unwrap();
        assert_eq!(body["reasoning_effort"], expected_wire);
        if effort == ReasoningEffort::Minimal {
            let schema = &body["response_format"]["json_schema"]["schema"];
            assert_eq!(schema["type"], "object");
            let pair = &schema["anyOf"][0]["properties"]["pair"];
            assert!(pair.get("items").is_none());
            assert_eq!(pair["prefixItems"].as_array().unwrap().len(), 2);
            let tag = &schema["anyOf"][0]["properties"]["tag"];
            assert!(tag.get("type").is_none());
            assert_eq!(tag["anyOf"][0]["type"], "string");
            assert_eq!(tag["anyOf"][1]["type"], "string");
        }
    }

    // K2.6 maps ReasoningEffort::None to thinking: {"type": "disabled"}
    let k26 = provider.language(KIMI_K2_6).unwrap();
    let mut k26_req = hello_request();
    k26_req.generation.reasoning = Some(ReasoningEffort::None);
    k26.generate(k26_req, CallOptions::default()).await.unwrap();
    let requests = server.received_requests().await.unwrap();
    let k26_body: Value = serde_json::from_slice(&requests.last().unwrap().body).unwrap();
    assert_eq!(k26_body["thinking"], json!({"type": "disabled"}));
}

#[tokio::test]
async fn media_portable_fields_are_encoded_or_explicitly_rejected_never_dropped() {
    use siumai_core::ImageModelProvider;
    use siumai_providers_compat::{
        alibaba::{
            AlibabaCredential, AlibabaProvider, experimental::AlibabaVideoProviderBuilderExt,
        },
        groq::{GroqCredential, GroqProvider},
        minimax::{MinimaxCredential, MinimaxProvider},
        volcengine::{VolcengineCredential, VolcengineProvider},
        xai::{XaiCredential, XaiProvider},
    };

    let server = MockServer::start().await;
    let endpoint = EndpointConfig::local_explicit(format!("{}/v1", server.uri())).unwrap();

    // 1. Speech instructions rejected on Groq, MiniMax, xAI
    let speech_with_instructions = SpeechRequest::new("hello")
        .unwrap()
        .with_voice("alloy")
        .unwrap()
        .with_instructions("cheerful")
        .unwrap();

    let groq_speech = GroqProvider::builder(GroqCredential::api_key("k"))
        .with_endpoint(endpoint.clone())
        .with_replay_domain(custom_replay("groq-media"))
        .build()
        .unwrap()
        .default_speech_model()
        .unwrap();
    assert_eq!(
        groq_speech
            .synthesize(speech_with_instructions.clone(), CallOptions::default())
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::Unsupported
    );

    let minimax = MinimaxProvider::builder(MinimaxCredential::api_key("k"))
        .with_resource_endpoint(endpoint.clone())
        .build()
        .unwrap();
    assert_eq!(
        minimax
            .speech_model(ModelId::new("speech-2.8-hd").unwrap())
            .unwrap()
            .synthesize(speech_with_instructions.clone(), CallOptions::default())
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::Unsupported
    );

    let xai = XaiProvider::builder(XaiCredential::api_key("k"))
        .with_endpoint(endpoint.clone())
        .with_replay_domain(custom_replay("xai-media"))
        .build()
        .unwrap();
    assert_eq!(
        xai.speech()
            .synthesize(speech_with_instructions, CallOptions::default())
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::Unsupported
    );

    // 2. Image aspect_ratio & seed: xAI encodes aspect_ratio & rejects seed; Volcengine rejects both; MiniMax encodes both
    Mock::given(method("POST"))
        .and(path("/v1/images/generations"))
        .and(body_partial_json(json!({"aspect_ratio": "16:9"})))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": [{"url": "https://example.org/xai.png", "mime_type": "image/png"}]
        })))
        .expect(1)
        .mount(&server)
        .await;
    let xai_img = xai
        .image_model(ModelId::new("grok-imagine-image").unwrap())
        .unwrap();
    let img_resp = xai_img
        .generate_image(
            ImageRequest::new("sunset")
                .unwrap()
                .with_aspect_ratio("16:9")
                .unwrap(),
            CallOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(img_resp.images.len(), 1);
    assert_eq!(
        xai_img
            .generate_image(
                ImageRequest::new("sunset").unwrap().with_seed(42),
                CallOptions::default(),
            )
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::Unsupported
    );

    let volcengine = VolcengineProvider::builder(VolcengineCredential::api_key("k"))
        .with_endpoint(endpoint.clone())
        .with_replay_domain(custom_replay("volc-media"))
        .build()
        .unwrap();
    let ark_img = volcengine.image("doubao-seedream").unwrap();
    assert_eq!(
        ark_img
            .generate_image(
                ImageRequest::new("sunset")
                    .unwrap()
                    .with_aspect_ratio("16:9")
                    .unwrap(),
                CallOptions::default(),
            )
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::Unsupported
    );
    assert_eq!(
        ark_img
            .generate_image(
                ImageRequest::new("sunset").unwrap().with_seed(7),
                CallOptions::default(),
            )
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::Unsupported
    );

    let png_b64 = STANDARD.encode(b"\x89PNG\r\n\x1a\nrest");
    Mock::given(method("POST"))
        .and(path("/v1/v1/image_generation"))
        .and(body_partial_json(
            json!({"aspect_ratio": "16:9", "seed": 42}),
        ))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "mm-img-1",
            "data": {"image_base64": [png_b64]},
            "metadata": {"success_count": 1, "failed_count": 0},
            "base_resp": {"status_code": 0, "status_msg": "success"}
        })))
        .expect(1)
        .mount(&server)
        .await;
    let mm_img = minimax.image("image-01").unwrap();
    let mm_resp = mm_img
        .generate_image(
            ImageRequest::new("sunset")
                .unwrap()
                .with_aspect_ratio("16:9")
                .unwrap()
                .with_seed(42),
            CallOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(mm_resp.images.len(), 1);

    // 3. Video resolution / seed / fps across Alibaba, Volcengine, xAI, MiniMax
    let alibaba = AlibabaProvider::builder(AlibabaCredential::api_key("k"))
        .with_video_endpoint(endpoint.clone())
        .build()
        .unwrap();
    let ali_video = alibaba
        .video_model(ModelId::new("wan2.7-t2v").unwrap())
        .unwrap();
    assert_eq!(
        ali_video
            .submit_video(
                VideoRequest::new("waves").unwrap().with_fps(24).unwrap(),
                CallOptions::default(),
            )
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::Unsupported
    );

    let ark_video = volcengine
        .video_model(ModelId::new("doubao-seedance").unwrap())
        .unwrap();
    assert_eq!(
        ark_video
            .submit_video(
                VideoRequest::new("waves").unwrap().with_fps(24).unwrap(),
                CallOptions::default(),
            )
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::Unsupported
    );

    let xai_video = xai
        .video_model(ModelId::new("grok-imagine-video").unwrap())
        .unwrap();
    assert_eq!(
        xai_video
            .submit_video(
                VideoRequest::new("waves").unwrap().with_seed(7),
                CallOptions::default(),
            )
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::Unsupported
    );
    assert_eq!(
        xai_video
            .submit_video(
                VideoRequest::new("waves").unwrap().with_fps(24).unwrap(),
                CallOptions::default(),
            )
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::Unsupported
    );

    let mm_video = minimax
        .video_model(ModelId::new("MiniMax-Hailuo-2.3").unwrap())
        .unwrap();
    assert_eq!(
        mm_video
            .submit_video(
                VideoRequest::new("waves").unwrap().with_seed(7),
                CallOptions::default(),
            )
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::Unsupported
    );
    assert_eq!(
        mm_video
            .submit_video(
                VideoRequest::new("waves").unwrap().with_fps(24).unwrap(),
                CallOptions::default(),
            )
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::Unsupported
    );
    assert_eq!(
        mm_video
            .submit_video(
                VideoRequest::new("waves")
                    .unwrap()
                    .with_resolution("480p")
                    .unwrap(),
                CallOptions::default(),
            )
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::Unsupported
    );

    // Also verify Video resolution+seed encoding on ARK and resolution on xAI
    Mock::given(method("POST"))
        .and(path("/v1/contents/generations/tasks"))
        .and(body_partial_json(
            json!({"resolution": "1080p", "seed": 99}),
        ))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"id": "cgt-1"})))
        .expect(1)
        .mount(&server)
        .await;
    let ark_job = ark_video
        .submit_video(
            VideoRequest::new("waves")
                .unwrap()
                .with_resolution("1080p")
                .unwrap()
                .with_seed(99),
            CallOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(ark_job.id.as_str(), "cgt-1");

    Mock::given(method("POST"))
        .and(path("/v1/videos/generations"))
        .and(body_partial_json(json!({"resolution": "720p"})))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"request_id": "xai-vid-1"})))
        .expect(1)
        .mount(&server)
        .await;
    let xai_job = xai_video
        .submit_video(
            VideoRequest::new("waves")
                .unwrap()
                .with_resolution("720p")
                .unwrap(),
            CallOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(xai_job.id.as_str(), "xai-vid-1");

    server.verify().await;
}

#[tokio::test]
async fn perplexity_agent_stream_emits_started_without_created_and_rejects_post_terminal_frames() {
    let server = MockServer::start().await;

    // 1. Stream omits `response.created` and omits `item.id` inside `response.completed`:
    //    must still emit `Started` first and must not duplicate text.
    let no_created_sse = concat!(
        "data: {\"type\":\"response.output_text.delta\",\"item_id\":\"msg_1\",\"output_index\":0,\"content_index\":0,\"delta\":\"hello\"}\n\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp-2\",\"model\":\"perplexity/sonar\",\"status\":\"completed\",\"output\":[{\"type\":\"message\",\"content\":[{\"type\":\"output_text\",\"text\":\"hello\"}]}]}}\n\n"
    );
    Mock::given(method("POST"))
        .and(path("/v1/agent"))
        .and(body_partial_json(
            json!({"input": [{"type": "message", "role": "user", "content": "case1"}]}),
        ))
        .respond_with(ResponseTemplate::new(200).set_body_raw(no_created_sse, "text/event-stream"))
        .expect(1)
        .mount(&server)
        .await;

    // 2. Stream emits an illegal trailing frame after `response.completed`:
    //    must fail with a single `Protocol` terminal.
    let trailing_after_terminal_sse = concat!(
        "data: {\"type\":\"response.output_text.delta\",\"item_id\":\"msg_1\",\"output_index\":0,\"content_index\":0,\"delta\":\"hello\"}\n\n",
        "data: {\"type\":\"response.completed\",\"response\":{\"id\":\"resp-3\",\"model\":\"perplexity/sonar\",\"status\":\"completed\",\"output\":[{\"type\":\"message\",\"content\":[{\"type\":\"output_text\",\"text\":\"hello\"}]}]}}\n\n",
        "data: {\"type\":\"response.output_text.delta\",\"item_id\":\"msg_1\",\"output_index\":0,\"content_index\":0,\"delta\":\"extra\"}\n\n"
    );
    Mock::given(method("POST"))
        .and(path("/v1/agent"))
        .and(body_partial_json(
            json!({"input": [{"type": "message", "role": "user", "content": "case2"}]}),
        ))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_raw(trailing_after_terminal_sse, "text/event-stream"),
        )
        .expect(1)
        .mount(&server)
        .await;

    let provider = PerplexityProvider::builder()
        .with_endpoint(EndpointConfig::custom(server.uri()).unwrap())
        .with_api_key("pplx-key")
        .build()
        .unwrap();
    let model = provider.language_model("perplexity/sonar").unwrap();

    let ok_events: Vec<_> = model
        .stream(
            LanguageRequest::new(vec![Message::user("case1")]),
            CallOptions::default(),
        )
        .await
        .unwrap()
        .collect()
        .await;
    assert!(matches!(
        ok_events.first(),
        Some(LanguageStreamEvent::Started { .. })
    ));
    assert_eq!(
        ok_events
            .iter()
            .filter(|event| event.terminal().is_some())
            .count(),
        1
    );
    let Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response })) =
        ok_events.last()
    else {
        panic!("expected completed terminal: {ok_events:?}");
    };
    assert_eq!(response.output_text().as_deref(), Some("hello"));

    let bad_events: Vec<_> = model
        .stream(
            LanguageRequest::new(vec![Message::user("case2")]),
            CallOptions::default(),
        )
        .await
        .unwrap()
        .collect()
        .await;
    assert_eq!(
        bad_events
            .iter()
            .filter(|event| event.terminal().is_some())
            .count(),
        1
    );
    assert!(matches!(
        bad_events.last(),
        Some(LanguageStreamEvent::Terminal(StreamTerminal::Failed { error, .. }))
            if error.kind() == ErrorKind::Protocol
    ));
    server.verify().await;
}
