use futures::StreamExt;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::json;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

#[cfg(all(feature = "runtime", feature = "macros"))]
#[siumai::tool(read_only)]
/// Look up the current temperature in Celsius for a city.
async fn get_weather(city: String) -> Result<serde_json::Value, String> {
    Ok(json!({ "city": city, "temp_c": 22 }))
}

#[cfg(all(
    feature = "openai",
    feature = "anthropic",
    feature = "google",
    feature = "ollama",
    feature = "openrouter",
    feature = "azure-openai",
    feature = "openai-compatible"
))]
#[test]
fn siumai_builder_constructs_flagships_presets_and_custom_endpoints_without_stage_ceremony() {
    use siumai::{Provider, Siumai};

    let openai = Siumai::builder()
        .openai("sk-test-key")
        .build()
        .expect("openai hub builds");
    assert_eq!(openai.provider().provider_id().as_str(), "openai");
    assert!(openai.language("gpt-5").is_ok());

    let anthropic = Siumai::builder()
        .anthropic("sk-ant-test-key")
        .build()
        .expect("anthropic hub builds");
    assert_eq!(anthropic.provider().provider_id().as_str(), "anthropic");
    assert!(anthropic.language("claude-sonnet-4-6").is_ok());

    let google = Siumai::builder()
        .google("gem-test-key")
        .build()
        .expect("google hub builds");
    assert_eq!(google.provider().provider_id().as_str(), "google");
    assert!(google.language("gemini-3.5-flash").is_ok());

    // Local Ollama works in 1 line with zero API key or ReplayDomainId ceremony.
    let ollama = Siumai::builder()
        .ollama()
        .build()
        .expect("ollama hub builds");
    assert_eq!(ollama.provider().provider_id().as_str(), "ollama");
    assert!(ollama.language("llama3.3").is_ok());

    // Custom local OpenAI-compatible server works in 1 line with automatic loopback grant.
    let vllm = Siumai::builder()
        .openai_compatible("vllm", "http://127.0.0.1:8000/v1")
        .expect("custom builder parses loopback url")
        .build()
        .expect("custom hub builds");
    assert!(vllm.language("qwen3-32b").is_ok());

    let openrouter = Siumai::builder()
        .openrouter()
        .configure(|b| b.with_api_key("or-test").with_app_name("siumai-test"))
        .build()
        .expect("openrouter hub builds");
    assert!(openrouter.language("anthropic/claude-sonnet-4").is_ok());

    let azure = Siumai::builder()
        .azure_openai()
        .configure(|b| {
            b.with_endpoint("https://demo.openai.azure.com")
                .with_api_key("az-test")
        })
        .build()
        .expect("azure hub builds");
    assert!(azure.language("gpt-5-deploy").is_ok());
}

#[cfg(all(feature = "ollama", feature = "runtime"))]
#[test]
fn lazy_ollama_selector_resolves_and_supports_middleware() {
    use siumai::prelude::*;

    let selector = ollama("llama3.3")
        .with_middleware(DefaultSettingsMiddleware::new(
            GenerationConfig::default().with_temperature(0.2),
        ))
        .with_middleware(ExtractReasoningMiddleware::think());
    let model = selector.resolve().expect("local ollama resolves cleanly");
    assert_eq!(model.descriptor().model().as_str(), "llama3.3");
}

#[cfg(all(feature = "openai", feature = "ollama", feature = "registry"))]
#[test]
fn registry_accepts_flagships_and_presets() {
    use siumai::prelude::*;

    let openai = Siumai::builder().openai("sk-test").build().unwrap();
    let ollama = Siumai::builder().ollama().build().unwrap();

    let mut reg_builder = RegistryBuilder::new();
    reg_builder
        .register_provider("cloud", openai.provider())
        .expect("openai registers");
    reg_builder
        .register_provider("local", ollama.provider())
        .expect("ollama registers");
    let registry = reg_builder.build().expect("registry builds");

    assert!(registry.language_model("cloud:gpt-5").is_ok());
    assert!(registry.language_model("local:llama3.3").is_ok());
}

#[cfg(all(feature = "anthropic-compatible", feature = "registry"))]
#[test]
fn registry_accepts_anthropic_compatible_provider() {
    use siumai::core::{PlatformId, ProfileId, ProviderId, ReplayDomainId};
    use siumai::providers::anthropic_compatible::{
        AnthropicCompatibleCredential, AnthropicCompatibleProfile, AnthropicCompatibleProvider,
    };
    use siumai::registry::{RegistryBuilder, RegistryBuilderExt};

    let profile = AnthropicCompatibleProfile::local_explicit(
        ProfileId::new("relay-anthropic").unwrap(),
        ProviderId::new("relay").unwrap(),
        PlatformId::new("relay").unwrap(),
        "http://127.0.0.1:8080/v1",
        ReplayDomainId::new("relay").unwrap(),
        "2023-06-01",
    )
    .unwrap();
    let provider = AnthropicCompatibleProvider::builder(
        profile,
        AnthropicCompatibleCredential::api_key("sk-test"),
    )
    .build()
    .unwrap();

    let mut reg_builder = RegistryBuilder::new();
    reg_builder
        .register_provider("relay", &provider)
        .expect("anthropic-compatible provider registers directly via facade");
    let registry = reg_builder.build().expect("registry builds");
    let model = registry
        .language_model("relay:claude-sonnet-4-6")
        .expect("model resolves");
    assert_eq!(model.descriptor().model().as_str(), "claude-sonnet-4-6");
}

#[derive(Debug, Deserialize, Serialize, JsonSchema, PartialEq)]
struct WeatherCard {
    city: String,
    temp_c: i32,
}

#[cfg(all(
    feature = "openai-compatible",
    feature = "runtime",
    feature = "macros",
    feature = "server"
))]
#[tokio::test]
async fn end_to_end_wiremock_tool_loop_structured_output_and_ui_stream() {
    use siumai::prelude::*;

    let server = MockServer::start().await;

    // Step 0: model invokes `get_weather`.
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "chatcmpl-1",
            "object": "chat.completion",
            "created": 1700000000,
            "model": "mock-model",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": null,
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": "{\"city\":\"Tokyo\"}"
                        }
                    }]
                },
                "finish_reason": "tool_calls"
            }],
            "usage": { "prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15 }
        })))
        .up_to_n_times(1)
        .mount(&server)
        .await;

    // Step 1: model emits structured WeatherCard JSON.
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "chatcmpl-2",
            "object": "chat.completion",
            "created": 1700000001,
            "model": "mock-model",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "{\"city\":\"Tokyo\",\"temp_c\":22}"
                },
                "finish_reason": "stop"
            }],
            "usage": { "prompt_tokens": 20, "completion_tokens": 8, "total_tokens": 28 }
        })))
        .up_to_n_times(1)
        .mount(&server)
        .await;

    let hub = Siumai::builder()
        .openai_compatible("mock-local", server.uri())
        .expect("loopback mock server allowed")
        .build()
        .expect("hub builds");
    let model = hub.language("mock-model").expect("model handle");

    let res = generate_text(model.clone())
        .system("Use tools when needed and reply with JSON.")
        .prompt("What is the weather in Tokyo?")
        .tool(get_weather)
        .output(Output::object::<WeatherCard>())
        .await
        .expect("tool loop + structured output succeeds");

    assert_eq!(
        res.output,
        WeatherCard {
            city: "Tokyo".into(),
            temp_c: 22
        }
    );
    assert_eq!(res.steps().len(), 2);

    // Step 2: streaming SSE -> Vercel AI SDK UI Message Stream v1 projection!
    let sse_body = concat!(
        "data: {\"id\":\"chatcmpl-3\",\"object\":\"chat.completion.chunk\",\"created\":1700000002,\"model\":\"mock-model\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"Hello \"},\"finish_reason\":null}]}\n\n",
        "data: {\"id\":\"chatcmpl-3\",\"object\":\"chat.completion.chunk\",\"created\":1700000002,\"model\":\"mock-model\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"world!\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":2,\"total_tokens\":7}}\n\n",
        "data: [DONE]\n\n"
    );
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(sse_body),
        )
        .mount(&server)
        .await;

    let stream = stream_text(model)
        .prompt("Say hi")
        .await
        .expect("stream establishes");
    let response = siumai::server::into_ui_message_sse_response(stream);
    assert_eq!(
        response
            .headers()
            .get(siumai::server::UI_MESSAGE_STREAM_HEADER)
            .and_then(|v| v.to_str().ok()),
        Some(siumai::server::UI_MESSAGE_STREAM_VERSION)
    );

    let mut body_stream = response.into_body().into_data_stream();
    let mut collected = String::new();
    while let Some(frame) = body_stream.next().await {
        let bytes = frame.expect("valid body chunk");
        collected.push_str(&String::from_utf8_lossy(&bytes));
    }
    assert!(collected.contains("\"type\":\"text-delta\""));
    assert!(collected.contains("\"delta\":\"Hello \""));
    assert!(collected.contains("\"delta\":\"world!\""));
    assert!(collected.contains("data: [DONE]"));
}

#[tokio::test]
async fn multimodal_parts_and_ergonomic_embeddings_work_end_to_end() {
    use std::sync::Arc;

    use siumai::prelude::*;

    // Multimodal part constructors build valid portable user messages.
    let msg = Message::user_parts([
        ContentPart::text("Inspect these attachments"),
        ContentPart::image_bytes("image/png", b"\x89PNG".as_slice()),
        ContentPart::image_url("image/jpeg", "https://example.test/photo.jpg"),
        ContentPart::pdf_bytes(b"%PDF-1.4".as_slice()),
    ])
    .expect("multimodal user message validates");
    assert_eq!(msg.content().len(), 4);

    // Stub EmbeddingModel proving embed_text, embed_many, cosine_similarity, and redacted Debug.
    struct StubEmbedder(ModelDescriptor);

    impl Model for StubEmbedder {
        fn descriptor(&self) -> &ModelDescriptor {
            &self.0
        }
    }

    #[async_trait::async_trait]
    impl EmbeddingModel for StubEmbedder {
        async fn embed(
            &self,
            request: EmbeddingRequest,
            _options: CallOptions,
        ) -> Result<EmbeddingResponse, Error> {
            let embeddings = request
                .inputs()
                .iter()
                .map(|input| {
                    if input.contains("rust") {
                        vec![1.0_f32, 0.0]
                    } else {
                        vec![0.0_f32, 1.0]
                    }
                })
                .collect();
            Ok(EmbeddingResponse {
                embeddings,
                metadata: ResponseMetadata::default(),
                usage: Usage::default()
                    .with_input_tokens(4)
                    .with_provider_value("private_trace", "PRIVATE_PROVIDER_USAGE_SECRET"),
                warnings: Vec::new(),
                provider: Default::default(),
            })
        }
    }

    let embedder = Arc::new(StubEmbedder(ModelDescriptor::new(
        ProviderId::new("stub").unwrap(),
        ModelId::new("stub-embed").unwrap(),
        ModelFamily::Embedding,
    )));

    let single = embed_text(Arc::clone(&embedder), "rust async")
        .await
        .expect("embed_text succeeds");
    assert_eq!(single.embedding, vec![1.0, 0.0]);
    let debug = format!("{single:?}");
    assert!(debug.contains("dimensions: 2"));
    assert!(debug.contains("usage_provider_fields: 1"));
    assert!(!debug.contains("1.0"));
    assert!(!debug.contains("PRIVATE_PROVIDER_USAGE_SECRET"));

    let batch = embed_many(embedder, ["rust tokio", "banana bread"])
        .await
        .expect("embed_many succeeds");
    assert_eq!(batch.embeddings.len(), 2);
    assert!(
        (cosine_similarity(&single.embedding, &batch.embeddings[0]).unwrap() - 1.0).abs() < 1e-6
    );
    assert!(
        cosine_similarity(&single.embedding, &batch.embeddings[1])
            .unwrap()
            .abs()
            < 1e-6
    );
}

#[cfg(all(feature = "runtime", feature = "macros"))]
#[test]
fn explicit_facade_crate_path_in_tool_macro_compiles() {
    #[siumai::tool(description = "Echo value", crate = "::siumai")]
    async fn echo_via_facade(input: String) -> String {
        input
    }

    let binding = echo_via_facade()
        .try_into_binding()
        .expect("tool builds with explicit facade crate path");
    assert_eq!(binding.spec().name(), "echo_via_facade");
}

#[cfg(feature = "openai")]
#[test]
fn facade_language_client_forwards_tool_suppression() {
    use siumai::{LanguageModel, Siumai};

    let hub = Siumai::builder().openai("sk-test").build().unwrap();
    let client = hub.language("gpt-5").unwrap();
    assert!(client.supports_tool_suppression());
}
