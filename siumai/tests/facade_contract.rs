#![deny(unsafe_code)]

#[cfg(feature = "azure-openai")]
#[test]
fn azure_facade_exports_the_language_mode_without_a_compat_feature() {
    use siumai::azure_openai::{AzureOpenAiProvider, OpenAiCompatibleApiMode};

    let provider = AzureOpenAiProvider::builder()
        .with_endpoint("https://fixture.openai.azure.com")
        .with_api_key("fixture-key")
        .build()
        .unwrap();
    let mode = OpenAiCompatibleApiMode::Responses;
    assert_eq!(
        provider
            .language_model_with_mode(mode, "fixture")
            .unwrap()
            .api_mode(),
        mode,
    );
}

#[cfg(feature = "deepseek")]
#[test]
fn deepseek_facade_exports_the_dynamic_credential_contract() {
    use siumai::deepseek::{
        BearerCredential, CredentialRequest, CredentialSourceError, DeepSeekCredential,
        DeepSeekProvider, DynamicCredentialSource,
    };

    struct FixtureSource;

    #[async_trait::async_trait]
    impl DynamicCredentialSource for FixtureSource {
        async fn load(
            &self,
            _: CredentialRequest,
        ) -> Result<BearerCredential, CredentialSourceError> {
            Ok(BearerCredential::new("fixture-key"))
        }
    }

    let provider = DeepSeekProvider::builder(DeepSeekCredential::dynamic(std::sync::Arc::new(
        FixtureSource,
    )))
    .build()
    .unwrap();
    assert!(
        siumai::Siumai::from_provider(provider)
            .language("fixture")
            .is_ok()
    );
}

#[cfg(feature = "xai")]
#[test]
fn xai_facade_exports_the_credential_contract_and_concrete_video_model() {
    use siumai::xai::{
        BearerCredential, CredentialRequest, CredentialSourceError, DynamicCredentialSource,
        XaiCredential, XaiProvider, XaiSpeechModel, XaiTranscriptionModel, XaiVideoModel,
    };

    struct FixtureSource;

    #[async_trait::async_trait]
    impl DynamicCredentialSource for FixtureSource {
        async fn load(
            &self,
            _: CredentialRequest,
        ) -> Result<BearerCredential, CredentialSourceError> {
            Ok(BearerCredential::new("fixture-key"))
        }
    }

    let provider = XaiProvider::builder(XaiCredential::dynamic(std::sync::Arc::new(FixtureSource)))
        .build()
        .unwrap();
    let hub = siumai::Siumai::from_provider(provider);
    let video: XaiVideoModel = hub.video("fixture").unwrap();
    assert_eq!(
        siumai::Model::descriptor(&video).model().as_str(),
        "fixture"
    );
    let _: XaiSpeechModel = hub.provider().speech();
    let _: XaiTranscriptionModel = hub.provider().transcription();
}

#[cfg(all(feature = "openai-compatible", feature = "runtime", feature = "macros"))]
#[siumai::tool(read_only)]
/// Look up the current temperature in Celsius for a city.
async fn get_weather(city: String) -> Result<serde_json::Value, String> {
    Ok(serde_json::json!({ "city": city, "temp_c": 22 }))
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
    use siumai::openai::{OpenAiProvider, responses::OpenAiResponsesModel};
    use siumai::{Provider, Siumai};

    let openai = Siumai::builder()
        .openai("sk-test-key")
        .build()
        .expect("openai hub builds");
    let _: &OpenAiProvider = openai.provider();
    let _: OpenAiResponsesModel = openai.language("gpt-5").unwrap();
    assert_eq!(openai.provider_id().as_str(), "openai");
    let _files = openai.files();
    let _batches = openai.batches();
    assert!(
        openai
            .registration()
            .supports_family(siumai::ModelFamily::Language)
    );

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
    use siumai::GenerationConfig;
    use siumai::Model;
    use siumai::middleware::{DefaultSettingsMiddleware, ExtractReasoningMiddleware};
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
    use siumai::registry::{RegistryBuilder, RegistryBuilderExt};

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

#[cfg(all(feature = "openai-compatible", feature = "runtime", feature = "macros"))]
#[tokio::test]
async fn wiremock_concrete_model_runs_tools_structured_output_and_streaming() {
    use futures::StreamExt;
    use schemars::JsonSchema;
    use serde::{Deserialize, Serialize};
    use serde_json::json;
    use siumai::prelude::*;
    use siumai::runtime::{SchemaValidationError, schema_for};
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    #[derive(Debug, Deserialize, Serialize, JsonSchema, PartialEq)]
    #[serde(deny_unknown_fields)]
    struct WeatherCard {
        city: String,
        temp_c: i32,
    }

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
    Agent::builder(model.clone()).build().unwrap();
    let output = Output::<WeatherCard>::with_schema(
        "weather_card",
        schema_for::<WeatherCard>(),
        |_: &serde_json::Value, value: &serde_json::Value| {
            WeatherCard::deserialize(value)
                .map(|_| ())
                .map_err(|_| SchemaValidationError::new("expected a weather card"))
        },
    );

    let res = generate_text(model.clone())
        .system("Use tools when needed and reply with JSON.")
        .prompt("What is the weather in Tokyo?")
        .tool(get_weather_tool())
        .output(output)
        .await
        .expect("tool run with structured output succeeds");
    let RunOutcome::Completed(res) = res else {
        panic!("expected a completed structured run");
    };

    assert_eq!(
        res.output,
        WeatherCard {
            city: "Tokyo".into(),
            temp_c: 22
        }
    );
    assert_eq!(res.steps().len(), 2);

    // Stream a separate call through the same configured model.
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

    let mut stream = stream_text(model)
        .prompt("Say hi")
        .await
        .expect("stream establishes");
    let chunks: Vec<_> = stream.text_stream().map(Result::unwrap).collect().await;
    assert_eq!(chunks, ["Hello ", "world!"]);
    let result = stream.finish().await.unwrap().into_completed().unwrap();
    assert_eq!(result.text(), "Hello world!");
}

#[tokio::test]
async fn multimodal_parts_and_ergonomic_embeddings_work_end_to_end() {
    use std::sync::Arc;
    use std::time::Duration;

    use siumai::prelude::*;
    use siumai::{
        EmbeddingModel, EmbeddingRequest, EmbeddingResponse, Model, ModelDescriptor, ModelFamily,
        ModelId, Provider, ProviderId, ResponseMetadata,
    };
    use siumai::{EmbeddingModelProvider, ModelLookupError, TypedProviderOptions};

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
    #[derive(Clone)]
    struct StubEmbedder(ModelDescriptor);

    #[derive(serde::Serialize)]
    struct EmbedOptions<'a> {
        encoding: &'a str,
    }

    impl TypedProviderOptions for EmbedOptions<'_> {
        const NAMESPACE: &'static str = "stub";
        const MODEL_FAMILY: ModelFamily = ModelFamily::Embedding;
    }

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
            options: CallOptions,
        ) -> Result<EmbeddingResponse, Error> {
            assert_eq!(request.dimensions().map(std::num::NonZeroU32::get), Some(2));
            assert!(options.deadline().is_some());
            assert_eq!(options.retry().maximum_attempts(), Some(1));
            let selected = options.provider_options_for(self).unwrap();
            assert_eq!(
                selected.typed().next().unwrap().value()["encoding"],
                "float"
            );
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

    struct StubProvider(ProviderId);

    impl Provider for StubProvider {
        fn provider_id(&self) -> &ProviderId {
            &self.0
        }
    }

    impl EmbeddingModelProvider for StubProvider {
        type Model = StubEmbedder;

        fn embedding_model(&self, model: ModelId) -> Result<Self::Model, ModelLookupError> {
            Ok(StubEmbedder(ModelDescriptor::new(
                self.0.clone(),
                model,
                ModelFamily::Embedding,
            )))
        }
    }

    let hub = Siumai::from_provider(StubProvider(ProviderId::new("stub").unwrap()));
    let model = hub.embedding("stub-embed").unwrap();
    let embedder: Arc<dyn EmbeddingModel> = Arc::new(model.clone());
    let options = CallOptions::default().without_retry();
    let encoding = String::from("float");
    let provider_option = EmbedOptions {
        encoding: &encoding,
    };

    let single = embed_text(embedder, "rust async")
        .dimensions(2)
        .with_options(options.clone())
        .timeout(Duration::from_secs(2))
        .cancellation(Cancellation::new())
        .with_provider_option(&provider_option)
        .await
        .expect("embed_text succeeds");
    assert_eq!(single.embedding, vec![1.0, 0.0]);
    let debug = format!("{single:?}");
    assert!(debug.contains("dimensions: 2"));
    assert!(debug.contains("usage_provider_fields: 1"));
    assert!(!debug.contains("1.0"));
    assert!(!debug.contains("PRIVATE_PROVIDER_USAGE_SECRET"));

    assert_eq!(
        embed_text(model.clone(), "rust async")
            .dimensions(2)
            .with_options(options.clone())
            .timeout(Duration::from_secs(2))
            .with_provider_option(&provider_option)
            .await
            .unwrap(),
        single
    );
    let batch_call = embed_many(model, ["rust tokio", "banana bread"])
        .dimensions(2)
        .with_options(options)
        .timeout(Duration::from_secs(2))
        .with_provider_option(&provider_option);
    drop(encoding);
    let batch = batch_call.await.expect("embed_many succeeds");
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
#[tokio::test]
async fn explicit_facade_crate_path_in_tool_macro_compiles() {
    #[siumai::tool(description = "Echo value", crate = "::siumai")]
    async fn echo_via_facade(input: String) -> String {
        input
    }

    assert_eq!(echo_via_facade("direct call".into()).await, "direct call");
    let binding = echo_via_facade_tool()
        .try_into_binding()
        .expect("tool builds with explicit facade crate path");
    assert_eq!(binding.spec().name(), "echo_via_facade");
}

#[cfg(feature = "openai")]
#[test]
fn direct_language_model_supports_tool_suppression() {
    use siumai::{LanguageModel, Siumai};

    let hub = Siumai::builder().openai("sk-test").build().unwrap();
    let model = hub.language("gpt-5").unwrap();
    assert!(model.supports_tool_suppression());
}

#[cfg(feature = "openai")]
#[test]
fn openai_facade_exports_astra_media_continuation_and_experimental_reasoning()
-> Result<(), Box<dyn std::error::Error>> {
    use siumai::core::{CallOptions, LanguageRequest, Message, MessagePart, MessageRole};
    use siumai::openai::experimental::responses::{
        OpenAiPersistentReasoning, OpenAiPersistentReasoningDeadline,
    };
    use siumai::openai::models::{GPT_6_3_ASTRA, OpenAiModelClass, classify_model};
    use siumai::openai::responses::{
        OpenAiAudioInputFormat, OpenAiAudioInputOptions, OpenAiResponsesContentOptions,
        OpenAiResponsesInput, OpenAiResponsesMediaIntent, OpenAiResponsesOptions,
        OpenAiResponsesTool, OpenAiVideoId, OpenAiVideoReadExecution, OpenAiVideoReadTool,
        OpenAiVideoReference,
    };
    use siumai::openai::{OpenAiCredential, OpenAiProvider};

    let provider = OpenAiProvider::builder(OpenAiCredential::api_key("fixture-key")).build()?;
    let model = provider.responses(GPT_6_3_ASTRA)?;
    assert_eq!(classify_model(GPT_6_3_ASTRA), OpenAiModelClass::Gpt63Astra);
    let video = OpenAiVideoReference::Client(OpenAiVideoId::new("local-clip")?).into_part()?;
    let audio_options =
        OpenAiResponsesContentOptions::new().with_media(OpenAiResponsesMediaIntent::Audio(
            OpenAiAudioInputOptions::inline().with_format(OpenAiAudioInputFormat::Pcm {
                sample_rate: 16_000,
            }),
        ));
    let audio = MessagePart::text("").with_provider_annotation(&audio_options)?;
    assert_eq!(
        audio
            .annotations()
            .decode::<OpenAiResponsesContentOptions>()?,
        Some(audio_options)
    );
    let input = OpenAiResponsesInput::from(LanguageRequest::new(vec![Message::new(
        MessageRole::User,
        [video],
    )]))
    .with_message(Message::user("Describe the clip."));
    let tools = OpenAiResponsesOptions::default()
        .with_tool(OpenAiVideoReadTool::new(OpenAiVideoReadExecution::Client).into())
        .with_tool(OpenAiResponsesTool::Clock);
    let persistent = OpenAiPersistentReasoning::new(OpenAiPersistentReasoningDeadline::HOURS_24);
    let options = CallOptions::default()
        .with_provider_options_for(&model, &tools)?
        .with_provider_options_for(&model, &persistent)?;
    assert_eq!(options.provider_options_for(&model)?.typed().len(), 2);
    drop(model.generate_native_input(input.clone(), options.clone()));
    drop(model.stream_native_input(input.clone(), options.clone()));
    drop(model.create_background_input(input, options));
    Ok(())
}

#[cfg(feature = "openai")]
#[test]
#[allow(clippy::useless_conversion)]
fn openai_native_methods_keep_language_request_conversion_unambiguous() {
    use siumai::core::{CallOptions, LanguageRequest, Message};
    use siumai::openai::{OpenAiCredential, OpenAiProvider};

    let provider = OpenAiProvider::builder(OpenAiCredential::api_key("fixture-key"))
        .build()
        .unwrap();
    let model = provider.responses("gpt-5.6-sol").unwrap();
    let request = LanguageRequest::new(vec![Message::user("hello")]);
    let options = CallOptions::default();
    drop(model.generate_native(request.clone().into(), options.clone()));
    drop(model.stream_native(request.clone().into(), options.clone()));
    drop(model.create_background(request.into(), options));
}

#[test]
fn direct_language_model_preserves_guardrail_cache_policy() {
    use siumai::testing::MockLanguageModel;
    use siumai::{
        GuardrailDecision, GuardrailMiddleware, LanguageModel, LanguageModelProvider, ModelId,
        ModelLookupError, Provider, ProviderId, Siumai, WrappedLanguageModel, wrap_language_model,
    };

    struct GuardedProvider(ProviderId);

    impl Provider for GuardedProvider {
        fn provider_id(&self) -> &ProviderId {
            &self.0
        }
    }

    impl LanguageModelProvider for GuardedProvider {
        type Model = WrappedLanguageModel;

        fn language_model(&self, model: ModelId) -> Result<Self::Model, ModelLookupError> {
            let inner = MockLanguageModel::new()
                .with_provider_id(&self.0)
                .with_model_id(model);
            let guardrail = GuardrailMiddleware::builder()
                .before_request(|_, _| GuardrailDecision::Allow)
                .build();
            Ok(wrap_language_model(inner).layer(guardrail))
        }
    }

    let hub = Siumai::from_provider(GuardedProvider(ProviderId::new("mock").unwrap()));
    let model = hub.language("guarded-model").unwrap();
    assert!(model.requires_uncached_response());
}

mod fluent_modalities {
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use siumai::image_edit::{
        ImageEditInput, ImageEditMask, ImageEditModel, ImageEditModelProvider, ImageEditRequest,
        MaskSemantics,
    };
    use siumai::prelude::*;
    use siumai::testing::{
        MockImageModel, MockRerankModel, MockSpeechModel, MockTranscriptionModel,
    };
    use siumai::video::{
        VideoJobId, VideoJobState, VideoJobStatus, VideoModel, VideoModelProvider, VideoRequest,
        VideoSelector,
    };
    use siumai::{
        ErrorKind, ImageArtifact, ImageLimits, ImageModelProvider, ModelLookupError,
        RerankModelProvider, RerankResult, SpeechModelProvider, TranscriptionModelProvider,
        TypedProviderOptions,
    };
    use siumai::{
        GenerateSpeechCall, ImageModel, ImageModelSource, ImageRequest, ImageResponse, ImageSize,
        MediaData, MediaPart, Model, ModelDescriptor, ModelFamily, ModelId, Provider, ProviderId,
        RerankCandidate, RerankModel, RerankRequest, RerankResponse, ResponseMetadata, SpeechModel,
        SpeechModelSource, SpeechRequest, SpeechResponse, TranscriptionModel, TranscriptionRequest,
        TranscriptionResponse,
    };

    struct MockProvider(ProviderId);
    #[derive(Clone)]
    struct MockModel(ModelDescriptor);

    impl Provider for MockProvider {
        fn provider_id(&self) -> &ProviderId {
            &self.0
        }
    }

    impl Model for MockModel {
        fn descriptor(&self) -> &ModelDescriptor {
            &self.0
        }
    }

    macro_rules! provide_mock_model {
        ($provider_trait:ident, $lookup:ident, $family:ident) => {
            impl $provider_trait for MockProvider {
                type Model = MockModel;

                fn $lookup(&self, model: ModelId) -> Result<Self::Model, ModelLookupError> {
                    Ok(MockModel(ModelDescriptor::new(
                        self.0.clone(),
                        model,
                        ModelFamily::$family,
                    )))
                }
            }
        };
    }

    provide_mock_model!(ImageModelProvider, image_model, Image);
    provide_mock_model!(ImageEditModelProvider, image_edit_model, ImageEdit);
    provide_mock_model!(SpeechModelProvider, speech_model, Speech);
    provide_mock_model!(
        TranscriptionModelProvider,
        transcription_model,
        Transcription
    );
    provide_mock_model!(RerankModelProvider, rerank_model, Rerank);
    provide_mock_model!(VideoModelProvider, video_model, Video);

    fn hub() -> Siumai<MockProvider> {
        Siumai::from_provider(MockProvider(ProviderId::new("mock").unwrap()))
    }

    #[derive(serde::Serialize)]
    struct ImageOptions<'a> {
        quality: &'a str,
    }

    impl TypedProviderOptions for ImageOptions<'_> {
        const NAMESPACE: &'static str = "mock";
        const MODEL_FAMILY: ModelFamily = ModelFamily::Image;
    }

    #[async_trait::async_trait]
    impl ImageEditModel for MockModel {
        fn limits(&self) -> ImageLimits {
            ImageLimits {
                max_outputs_per_call: Some(1),
            }
        }

        fn supported_mask_semantics(&self) -> Option<MaskSemantics> {
            Some(MaskSemantics::TransparentIsEditable)
        }

        async fn edit_image(
            &self,
            request: ImageEditRequest,
            options: CallOptions,
        ) -> Result<ImageResponse, Error> {
            assert_eq!(self.model_id().as_str(), "edit-model");
            assert_eq!(request.prompt(), "Paint the lighthouse red");
            assert_eq!(request.images()[0].media_type, "image/png");
            assert_eq!(
                request.mask().unwrap().semantics,
                MaskSemantics::TransparentIsEditable
            );
            assert!(options.deadline().is_some());
            assert_eq!(options.retry().maximum_attempts(), Some(1));
            Ok(ImageResponse {
                images: vec![ImageArtifact {
                    media_type: "image/png".into(),
                    data: MediaData::Bytes(b"edited-image".as_slice().into()),
                    revised_prompt: None,
                }],
                metadata: ResponseMetadata::default(),
                usage: Usage::default(),
                warnings: Vec::new(),
                provider: Default::default(),
            })
        }
    }

    #[async_trait::async_trait]
    impl VideoModel for MockModel {
        async fn submit_video(
            &self,
            request: VideoRequest,
            options: CallOptions,
        ) -> Result<VideoJobStatus, Error> {
            assert_eq!(request.prompt(), "A rotating lighthouse beacon");
            assert_eq!(request.duration_seconds(), Some(3));
            let mut status = self
                .video_status(&VideoJobId::new("job-42")?, options)
                .await?;
            status.state = VideoJobState::Queued;
            Ok(status)
        }

        async fn video_status(
            &self,
            job_id: &VideoJobId,
            options: CallOptions,
        ) -> Result<VideoJobStatus, Error> {
            assert_eq!(self.model_id().as_str(), "video-model");
            assert_eq!(job_id.as_str(), "job-42");
            assert!(options.deadline().is_some());
            Ok(VideoJobStatus {
                id: job_id.clone(),
                state: VideoJobState::Running,
                progress_percent: Some(30),
                videos: Vec::new(),
                failure_message: None,
                metadata: ResponseMetadata::default(),
                usage: Usage::default(),
                warnings: Vec::new(),
                provider: Default::default(),
            })
        }
    }

    #[tokio::test]
    async fn edit_image_accepts_concrete_models_and_validates_mask_semantics() {
        let model: MockModel = hub().image_edit("edit-model").unwrap();
        let before = ImageEditInput::from_bytes("image/png", b"image".as_slice()).unwrap();
        let mask = ImageEditInput::from_bytes("image/png", b"mask".as_slice()).unwrap();
        let request = ImageEditRequest::new("Paint the lighthouse red", vec![before]).unwrap();
        let error = edit_image(
            model.clone(),
            request.clone().with_mask(ImageEditMask::new(
                mask.clone(),
                MaskSemantics::WhiteIsEditable,
            )),
        )
        .await
        .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);

        let response = edit_image(
            model,
            request.with_mask(ImageEditMask::new(
                mask,
                MaskSemantics::TransparentIsEditable,
            )),
        )
        .with_options(CallOptions::default().without_retry())
        .timeout(Duration::from_secs(2))
        .await
        .unwrap();
        assert_eq!(response.images.len(), 1);
    }

    #[tokio::test]
    async fn video_job_submission_and_status_accept_concrete_and_lazy_models() {
        let hub = hub();
        let model: MockModel = hub.video("video-model").unwrap();
        let job = start_video(
            model,
            VideoRequest::new("A rotating lighthouse beacon")
                .unwrap()
                .with_duration_seconds(3)
                .unwrap(),
        )
        .timeout(Duration::from_secs(2))
        .await
        .unwrap();
        assert_eq!(job.state, VideoJobState::Queued);

        let selector = VideoSelector::new("mock", "video-model", move |id| {
            assert_eq!(id.as_str(), "video-model");
            Ok(Arc::new(hub.video(id.to_string()).unwrap()))
        });
        let status = video_status(selector, &job.id)
            .timeout(Duration::from_secs(2))
            .await
            .unwrap();
        assert_eq!(status.id, job.id);
        assert_eq!(status.state, VideoJobState::Running);
    }

    #[async_trait::async_trait]
    impl ImageModel for MockModel {
        fn limits(&self) -> ImageLimits {
            ImageLimits {
                max_outputs_per_call: Some(2),
            }
        }

        async fn generate_image(
            &self,
            request: ImageRequest,
            options: CallOptions,
        ) -> Result<ImageResponse, Error> {
            assert_eq!(request.prompt(), "A lighthouse");
            assert_eq!(request.size(), Some(ImageSize::new(320, 240)?));
            assert_eq!(request.count(), 2);
            assert_eq!(options.retry().maximum_attempts(), Some(1));
            assert!(options.deadline().is_some());
            assert!(options.timeout().is_none());
            assert!(options.cancellation().is_cancelled());
            let provider_options = options.provider_options_for(self).unwrap();
            assert_eq!(
                provider_options.typed().next().unwrap().value()["quality"],
                "high"
            );

            Ok(ImageResponse {
                images: vec![
                    ImageArtifact {
                        media_type: "image/png".into(),
                        data: MediaData::Bytes(b"fixture-image".as_slice().into()),
                        revised_prompt: None,
                    };
                    2
                ],
                metadata: ResponseMetadata::default(),
                usage: Usage::default(),
                warnings: Vec::new(),
                provider: Default::default(),
            })
        }
    }

    #[async_trait::async_trait]
    impl SpeechModel for MockModel {
        async fn synthesize(
            &self,
            request: SpeechRequest,
            _: CallOptions,
        ) -> Result<SpeechResponse, Error> {
            assert_eq!(request.text(), "Hello from the coast");
            assert_eq!(request.voice(), Some("alloy"));
            assert_eq!(request.format(), Some("wav"));
            assert_eq!(request.speed(), Some(1.25));
            Ok(SpeechResponse {
                media_type: "audio/wav".into(),
                audio: b"fixture-audio".as_slice().into(),
                duration_seconds: None,
                sample_rate_hz: None,
                metadata: ResponseMetadata::default(),
                usage: Usage::default(),
                warnings: Vec::new(),
                provider: Default::default(),
            })
        }
    }

    #[async_trait::async_trait]
    impl TranscriptionModel for MockModel {
        async fn transcribe(
            &self,
            request: TranscriptionRequest,
            _: CallOptions,
        ) -> Result<TranscriptionResponse, Error> {
            assert_eq!(request.audio().as_ref(), b"fixture-audio");
            assert_eq!(request.media_type(), "audio/wav");
            assert_eq!(request.language(), Some("en"));
            assert_eq!(request.prompt(), Some("Coastal radio"));
            Ok(TranscriptionResponse {
                text: "Hello from the coast".into(),
                language: request.language().map(str::to_owned),
                confidence: None,
                duration_seconds: None,
                segments: Vec::new(),
                metadata: ResponseMetadata::default(),
                usage: Usage::default(),
                warnings: Vec::new(),
                provider: Default::default(),
            })
        }
    }

    #[async_trait::async_trait]
    impl RerankModel for MockModel {
        async fn rerank(
            &self,
            request: RerankRequest,
            _: CallOptions,
        ) -> Result<RerankResponse, Error> {
            assert_eq!(request.query(), "lighthouse");
            let documents: Vec<_> = request
                .candidates()
                .iter()
                .map(RerankCandidate::text)
                .collect();
            assert_eq!(documents, ["Orchards", "Lighthouses", "Mountain trails"]);
            assert_eq!(request.top_n(), Some(1));
            Ok(RerankResponse {
                results: vec![RerankResult::new(1, 0.75, None)?],
                metadata: ResponseMetadata::default(),
                usage: Usage::default(),
                warnings: Vec::new(),
                provider: Default::default(),
            })
        }
    }

    #[tokio::test]
    async fn generate_image_applies_options_to_the_concrete_model() {
        let model = hub().image("image-model").unwrap();
        let cancellation = Cancellation::new();
        let call = generate_image(model)
            .prompt("A lighthouse")
            .size(ImageSize::new(320, 240).unwrap())
            .count(2)
            .call_options(CallOptions::default().without_retry())
            .timeout(Duration::from_secs(2))
            .cancellation(cancellation.clone())
            .with_provider_option(&ImageOptions { quality: "high" });
        cancellation.cancel();
        assert_eq!(call.await.unwrap().images.len(), 2);
    }

    #[tokio::test]
    async fn generate_speech_accepts_concrete_and_erased_models() {
        fn call(model: impl SpeechModelSource) -> GenerateSpeechCall {
            generate_speech(model)
                .text("Hello from the coast")
                .voice("alloy")
                .format("wav")
                .speed(1.25)
        }

        let model = hub().speech("speech-model").unwrap();
        let erased: Arc<dyn SpeechModel> = Arc::new(model.clone());
        assert_eq!(call(model).await.unwrap().media_type, "audio/wav");
        let response = tokio::spawn(call(erased).send()).await.unwrap().unwrap();
        assert_eq!(response.audio.as_ref(), b"fixture-audio");
    }

    #[tokio::test]
    async fn transcribe_accepts_byte_backed_media_and_shared_models() {
        let hub = hub();
        let model = hub.transcription("transcription-model").unwrap();
        let response = transcribe(model)
            .audio(MediaPart::bytes("audio/wav", b"fixture-audio".as_slice()))
            .language("en")
            .prompt("Coastal radio")
            .await
            .unwrap();
        assert_eq!(response.text, "Hello from the coast");

        let shared = Arc::new(
            hub.provider()
                .transcription_model(ModelId::new("model").unwrap())
                .unwrap(),
        );
        let response = transcribe(shared)
            .audio_bytes("audio/wav", b"fixture-audio".as_slice())
            .language("en")
            .prompt("Coastal radio")
            .await
            .unwrap();
        assert_eq!(response.language.as_deref(), Some("en"));
    }

    #[cfg(feature = "transport")]
    #[tokio::test]
    async fn transcribe_materializes_audio_urls_inside_the_call() {
        let model = hub().transcription("transcription-model").unwrap();
        for url in [
            "data:AuDiO/WaV;name=fixture;base64,Zml4dHVyZS1hdWRpbw==",
            "data:Application/Octet-Stream;base64,Zml4dHVyZS1hdWRpbw==",
        ] {
            let response = transcribe(model.clone())
                .audio_url("audio/wav", url)
                .language("en")
                .prompt("Coastal radio")
                .await
                .unwrap();
            assert_eq!(response.text, "Hello from the coast");
        }

        let cancellation = Cancellation::new();
        cancellation.cancel();
        let error = transcribe(model)
            .audio_url("audio/wav", "data:audio/wav,fixture-audio")
            .cancellation(cancellation)
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Cancelled);
    }

    #[cfg(feature = "transport")]
    #[tokio::test]
    async fn transcribe_validates_request_fields_before_starting_a_download() {
        let server = wiremock::MockServer::start().await;
        let url = format!("{}/audio", server.uri());
        let model = MockTranscriptionModel::new();
        let valid = || transcribe(model.clone()).audio_url("audio/wav", &url);

        // The field error must win even when the public downloader would reject the URL.
        for (call, message) in [
            (
                transcribe(model.clone()).audio_url("not-a-mime-type", &url),
                "transcription media type must be a valid MIME type",
            ),
            (
                valid().language("  "),
                "transcription language must not be empty",
            ),
            (
                valid().prompt("  "),
                "transcription prompt must not be empty",
            ),
        ] {
            let error = call.await.unwrap_err();
            assert_eq!(error.kind(), ErrorKind::InvalidInput);
            assert_eq!(error.message(), message);
        }
        assert!(server.received_requests().await.unwrap().is_empty());
        assert_eq!(model.call_count(), 0);
    }

    #[cfg(feature = "transport")]
    #[tokio::test]
    async fn transcribe_rejects_mismatched_data_url_mime_before_model_execution() {
        let model = MockTranscriptionModel::new();
        let error = transcribe(model.clone())
            .audio_url("audio/wav", "data:audio/mpeg,fixture-audio")
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
        assert_eq!(model.call_count(), 0);
    }

    #[cfg(feature = "transport")]
    #[tokio::test]
    async fn transcribe_checks_the_model_limit_against_downloaded_audio() {
        let model = MockTranscriptionModel::new().with_limits(siumai::TranscriptionLimits {
            max_audio_bytes: Some(5),
            ..Default::default()
        });
        let error = transcribe(model.clone())
            .audio_url("audio/wav", "data:audio/wav,fixture-audio")
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::LimitExceeded);
        assert_eq!(model.call_count(), 0);
    }

    #[cfg(all(feature = "registry", feature = "transport"))]
    #[tokio::test]
    async fn transcribe_url_preflight_errors_preserve_registry_context() {
        use siumai::core::ProviderScope;
        use siumai::registry::{ProviderRegistration, RouteId};

        let hub = hub();
        let mismatched_options = CallOptions::default()
            .with_provider_options_for(
                &hub.image("image-model").unwrap(),
                &ImageOptions { quality: "high" },
            )
            .unwrap();
        let registration = ProviderRegistration::from_transcription(
            ProviderScope::new(hub.provider().provider_id().clone()),
            Arc::new(move |model| Ok(Arc::new(hub.provider().transcription_model(model)?))),
        );
        let mut registry = Registry::builder();
        registry
            .register_named("primary-transcription", registration)
            .unwrap()
            .alias_named("transcripts", "primary-transcription")
            .unwrap();
        let model = registry
            .build()
            .unwrap()
            .transcription_model("transcripts:transcription-model")
            .unwrap();

        let byte_error = transcribe(model.clone())
            .audio_bytes("audio/wav", b"fixture-audio".as_slice())
            .language("  ")
            .await
            .unwrap_err();
        let context = byte_error.context();
        assert_eq!(
            context.route.as_ref().map(RouteId::as_str),
            Some("primary-transcription")
        );
        assert_eq!(
            context.provider.as_ref().map(ProviderId::as_str),
            Some("mock")
        );
        assert_eq!(
            context.model.as_ref().map(ModelId::as_str),
            Some("transcription-model")
        );

        let cancellation = Cancellation::new();
        cancellation.cancel();
        let url_call =
            || transcribe(model.clone()).audio_url("audio/wav", "data:audio/wav,fixture-audio");
        for (call, kind) in [
            (url_call().language("  "), ErrorKind::InvalidInput),
            (
                url_call().call_options(mismatched_options),
                ErrorKind::InvalidInput,
            ),
            (
                url_call().call_options(CallOptions::default().with_deadline(Instant::now())),
                ErrorKind::Timeout,
            ),
            (url_call().cancellation(cancellation), ErrorKind::Cancelled),
            (
                transcribe(model.clone()).audio_url("audio/wav", "data:audio/wav;base64,!"),
                ErrorKind::InvalidInput,
            ),
        ] {
            let error = call.await.unwrap_err();
            assert_eq!(error.kind(), kind);
            assert_eq!(error.context(), context);
        }
    }

    #[cfg(not(feature = "transport"))]
    #[tokio::test]
    async fn transcribe_url_without_transport_fails_before_model_resolution() {
        use siumai::TranscriptionModelSource;

        struct UnconfiguredSelector;

        impl TranscriptionModelSource for UnconfiguredSelector {
            fn resolve_transcription_model(self) -> Result<Arc<dyn TranscriptionModel>, Error> {
                Err(Error::configuration("missing fixture provider settings"))
            }
        }

        let error = transcribe(UnconfiguredSelector)
            .audio_url("audio/wav", "data:audio/wav,fixture-audio")
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Unsupported);
        assert_eq!(
            error.message(),
            "transcription URL input requires the transport feature"
        );
    }

    #[tokio::test]
    async fn rerank_appends_documents_then_applies_the_result_limit() {
        let model = hub().rerank("rerank-model").unwrap();
        let response = rerank(model)
            .query("lighthouse")
            .document("Orchards")
            .documents(["Lighthouses", "Mountain trails"])
            .top_n(1)
            .await
            .unwrap();
        assert_eq!(response.results[0].index(), 1);
    }

    #[tokio::test]
    async fn fluent_calls_reject_expired_deadlines_before_model_execution() {
        let options = CallOptions::default()
            .with_deadline(Instant::now())
            .with_timeout(Duration::from_secs(1))
            .unwrap();
        let image = MockImageModel::new();
        let speech = MockSpeechModel::new();
        let transcription = MockTranscriptionModel::new();
        let reranker = MockRerankModel::new();

        let errors = [
            generate_image(image.clone())
                .prompt("A lighthouse")
                .call_options(options.clone())
                .await
                .unwrap_err(),
            generate_speech(speech.clone())
                .text("Hello")
                .call_options(options.clone())
                .await
                .unwrap_err(),
            transcribe(transcription.clone())
                .audio_bytes("audio/wav", b"fixture-audio".as_slice())
                .call_options(options.clone())
                .await
                .unwrap_err(),
            rerank(reranker.clone())
                .query("lighthouse")
                .document("Lighthouses")
                .call_options(options)
                .await
                .unwrap_err(),
        ];
        for error in errors {
            assert_eq!(error.kind(), ErrorKind::Timeout);
        }

        let error = generate_image(image.clone())
            .prompt("A lighthouse")
            .timeout(Duration::ZERO)
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
        assert_eq!(image.call_count(), 0);
        assert_eq!(speech.call_count(), 0);
        assert_eq!(transcription.call_count(), 0);
        assert_eq!(reranker.call_count(), 0);
    }

    #[tokio::test]
    async fn image_timeout_includes_lazy_model_resolution() {
        struct SlowImageSource(MockImageModel);

        impl ImageModelSource for SlowImageSource {
            fn resolve_image_model(self) -> Result<Arc<dyn ImageModel>, Error> {
                std::thread::sleep(Duration::from_millis(20));
                Ok(Arc::new(self.0))
            }
        }

        let model = MockImageModel::new();
        let error = generate_image(SlowImageSource(model.clone()))
            .prompt("A lighthouse")
            .timeout(Duration::from_millis(1))
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Timeout);
        assert_eq!(model.call_count(), 0);
    }

    #[tokio::test]
    async fn fluent_calls_keep_existing_request_and_model_limit_checks() {
        let hub = hub();
        let image = hub.image("image-model").unwrap();
        let error = generate_image(image.clone())
            .prompt("Test")
            .count(0)
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
        let error = generate_image(image)
            .prompt("Test")
            .count(3)
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::LimitExceeded);

        let error = generate_speech(hub.speech("speech-model").unwrap())
            .text("Test")
            .speed(f32::NAN)
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
        let error = rerank(hub.rerank("rerank-model").unwrap())
            .query("Test")
            .document("Single document")
            .top_n(2)
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);

        let error = transcribe(hub.transcription("transcription-model").unwrap())
            .audio_url("audio/wav", "http://127.0.0.1/audio?token=private-canary")
            .await
            .unwrap_err();
        #[cfg(feature = "transport")]
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
        #[cfg(not(feature = "transport"))]
        assert_eq!(error.kind(), ErrorKind::Unsupported);
        assert!(!format!("{error:?}").contains("private-canary"));
    }
}

#[cfg(all(feature = "openai", feature = "cohere"))]
#[test]
fn lazy_modalities_share_the_existing_provider_instances() {
    use siumai::Model;
    use siumai::prelude::*;
    use std::{env, process::Command};

    const CHILD: &str = "SIUMAI_FACADE_SHARED_PROVIDER_TEST";
    if env::var_os(CHILD).is_none() {
        let output = Command::new(env::current_exe().unwrap())
            .args([
                "--exact",
                "lazy_modalities_share_the_existing_provider_instances",
            ])
            .env(CHILD, "1")
            .env("OPENAI_API_KEY", "offline-openai-fixture")
            .env("COHERE_API_KEY", "offline-cohere-fixture")
            .env_remove("OPENAI_BASE_URL")
            .env_remove("OPENAI_ORGANIZATION")
            .env_remove("OPENAI_PROJECT")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stdout)
        );
        return;
    }

    let language = openai("language-model").resolve().unwrap();
    let image = openai::image("image-model").resolve().unwrap();
    let speech = openai::speech("speech-model").resolve().unwrap();
    let transcription = openai::transcription("transcription-model")
        .resolve()
        .unwrap();
    let embedding = openai::embedding("embedding-model").resolve().unwrap();
    for descriptor in [
        image.descriptor(),
        speech.descriptor(),
        transcription.descriptor(),
        embedding.descriptor(),
    ] {
        assert_eq!(
            descriptor.instance_id(),
            language.descriptor().instance_id()
        );
    }

    let embedding = cohere::embedding("embedding-model").resolve().unwrap();
    let rerank = cohere::rerank("rerank-model").resolve().unwrap();
    assert_eq!(
        embedding.descriptor().instance_id(),
        rerank.descriptor().instance_id()
    );
}

#[cfg(all(
    feature = "deepinfra",
    feature = "siliconflow",
    feature = "nvidia",
    feature = "lmstudio",
    feature = "vllm"
))]
#[test]
fn facade_presets_build_hubs_and_resolve_lazy_language_models() {
    use siumai::Model;
    use siumai::prelude::*;
    use siumai::registry::{RegistryBuilder, RegistryBuilderExt};
    use std::{env, process::Command};

    const CHILD: &str = "SIUMAI_FACADE_PRESETS_TEST";
    const KEY: &str = "offline-preset-fixture";
    if env::var_os(CHILD).is_none() {
        let output = Command::new(env::current_exe().unwrap())
            .args([
                "--exact",
                "facade_presets_build_hubs_and_resolve_lazy_language_models",
            ])
            .env(CHILD, "1")
            .env("DEEPINFRA_API_KEY", KEY)
            .env("SILICONFLOW_API_KEY", KEY)
            .env("NVIDIA_API_KEY", KEY)
            .env_remove("LMSTUDIO_BASE_URL")
            .env_remove("LMSTUDIO_API_KEY")
            .env_remove("VLLM_BASE_URL")
            .env_remove("VLLM_API_KEY")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stdout)
        );
        return;
    }

    macro_rules! assert_preset {
        ($provider:ident, $explicit:expr, $environment:expr) => {{
            let hub = $explicit.unwrap();
            let env_hub = $environment.unwrap();
            let model = hub.language("future-model").unwrap();
            let env_model = env_hub.language("future-model").unwrap();
            let lazy_model = $provider("future-model").resolve().unwrap();
            assert_eq!(model.provider_id().as_str(), stringify!($provider));
            assert_eq!(env_model.provider_id(), model.provider_id());
            assert_eq!(env_model.model_id(), model.model_id());
            assert_eq!(lazy_model.provider_id(), model.provider_id());
            assert_eq!(lazy_model.model_id(), model.model_id());
            assert!(lazy_model.supports_tool_suppression());

            #[cfg(feature = "registry")]
            {
                let mut registry = RegistryBuilder::new();
                registry
                    .register_provider("preset", hub.provider())
                    .unwrap();
                assert!(
                    registry
                        .build()
                        .unwrap()
                        .language_model("preset:future-model")
                        .is_ok()
                );
            }
        }};
    }

    let builder = Siumai::builder();
    assert_preset!(
        deepinfra,
        builder
            .deepinfra()
            .configure(|b| b.with_api_key(KEY))
            .build(),
        builder.deepinfra_from_env()
    );
    assert_preset!(
        siliconflow,
        builder
            .siliconflow()
            .configure(|b| b.with_api_key(KEY))
            .build(),
        builder.siliconflow_from_env()
    );
    assert_preset!(
        nvidia,
        builder.nvidia().configure(|b| b.with_api_key(KEY)).build(),
        builder.nvidia_from_env()
    );
    assert_preset!(
        lmstudio,
        builder.lmstudio().build(),
        builder.lmstudio_from_env()
    );
    assert_preset!(vllm, builder.vllm().build(), builder.vllm_from_env());
    assert!(
        builder
            .lmstudio_local()
            .unwrap()
            .language("future-model")
            .is_ok()
    );
    assert!(
        builder
            .vllm_local()
            .unwrap()
            .language("future-model")
            .is_ok()
    );
}

#[tokio::test]
async fn testing_mocks_drive_all_five_non_language_facade_builders_directly() {
    use siumai::ImageSize;
    use siumai::RerankResult;
    use siumai::prelude::*;
    use siumai::testing::{
        MockEmbeddingModel, MockImageModel, MockRerankModel, MockSpeechModel,
        MockTranscriptionModel,
    };

    let embed_mock = MockEmbeddingModel::new().with_embedding(vec![1.0, 0.0]);
    let embed_res = embed_text(embed_mock.clone(), "hello").await.unwrap();
    assert_eq!(embed_res.embedding, vec![1.0, 0.0]);
    assert_eq!(embed_mock.call_count(), 1);

    let image_mock = MockImageModel::new().with_image_bytes("image/png", vec![0x89, 0x50]);
    let image_res = generate_image(image_mock.clone())
        .prompt("rustacean")
        .size(ImageSize::new(512, 512).unwrap())
        .await
        .unwrap();
    assert_eq!(image_res.images.len(), 1);
    assert_eq!(image_mock.call_count(), 1);

    let speech_mock = MockSpeechModel::new().with_audio_bytes("audio/mpeg", vec![1, 2, 3]);
    let speech_res = generate_speech(speech_mock.clone())
        .text("hello world")
        .voice("alloy")
        .await
        .unwrap();
    assert_eq!(speech_res.audio.as_ref(), &[1, 2, 3]);
    assert_eq!(speech_mock.call_count(), 1);

    let tx_mock = MockTranscriptionModel::new().with_text("transcribed text");
    let tx_res = transcribe(tx_mock.clone())
        .audio_bytes("audio/wav", vec![4, 5])
        .language("en")
        .await
        .unwrap();
    assert_eq!(tx_res.text, "transcribed text");
    assert_eq!(tx_mock.call_count(), 1);

    let rerank_mock =
        MockRerankModel::new().with_results(vec![RerankResult::new(1, 0.99, None).unwrap()]);
    let rerank_res = rerank(rerank_mock.clone())
        .query("rust ai sdk")
        .documents(["python", "siumai"])
        .top_n(1)
        .await
        .unwrap();
    assert_eq!(rerank_res.results.len(), 1);
    assert_eq!(rerank_res.results[0].index(), 1);
    assert_eq!(rerank_mock.call_count(), 1);
}

#[cfg(feature = "transport")]
#[tokio::test]
async fn transcribe_audio_url_enforces_model_max_bytes_and_decodes_percent_encoded_base64() {
    use siumai::prelude::*;
    use siumai::testing::MockTranscriptionModel;

    let limited = MockTranscriptionModel::new()
        .with_limits(siumai::TranscriptionLimits {
            max_audio_bytes: Some(2),
            ..Default::default()
        })
        .with_text("should-not-run");
    let err = transcribe(limited.clone())
        .audio_url("audio/wav", "data:audio/wav;base64,QUJDRA==")
        .await
        .unwrap_err();
    assert_eq!(err.kind(), siumai::ErrorKind::LimitExceeded);
    assert_eq!(limited.call_count(), 0);

    let pct_mock = MockTranscriptionModel::new().with_text("decoded");
    let res = transcribe(pct_mock.clone())
        .audio_url("audio/wav", "data:audio/wav;base64,%2Bw%3D%3D")
        .await
        .unwrap();
    assert_eq!(res.text, "decoded");
    assert_eq!(pct_mock.recorded_requests()[0].audio().as_ref(), &[0xfb]);
}

#[cfg(all(feature = "runtime", feature = "macros"))]
#[tokio::test]
async fn wave5_cross_track_mock_middlewares_stateful_tools_agents_conversation_and_smooth_stream() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use futures::StreamExt;
    use serde_json::json;
    use siumai::middleware::{
        CacheMiddleware, GuardrailDecision, GuardrailMiddleware, InMemoryResponseCache,
        TelemetryMiddleware, wrap_language_model,
    };
    use siumai::prelude::*;
    use siumai::runtime::SmoothStreamOptions;
    use siumai::testing::MockLanguageModel;

    #[siumai::tool(read_only)]
    fn add_offset(#[state] offset: Arc<AtomicUsize>, value: usize) -> usize {
        value + offset.load(Ordering::Relaxed)
    }

    let telemetry_events = Arc::new(AtomicUsize::new(0));
    let telemetry_counter = Arc::clone(&telemetry_events);
    let cache = Arc::new(InMemoryResponseCache::new(8));

    let specialist_mock = MockLanguageModel::new()
        .with_tool_call("add_offset", json!({"value": 40}))
        .with_text("Specialist computed 42.");
    let specialist = Agent::builder(specialist_mock.clone())
        .instructions("You are a math specialist.")
        .tool(add_offset_tool(Arc::new(AtomicUsize::new(2))))
        .build()
        .unwrap();

    let supervisor_mock = MockLanguageModel::new()
        .with_tool_call("delegate_math", json!({"prompt": "compute 40 + offset"}))
        .with_text("Final answer is 42.")
        .with_chunks(["Hello ", "smooth ", "world!"]);

    let wrapped = wrap_language_model(supervisor_mock.clone())
        .layer(TelemetryMiddleware::new(move |_| {
            telemetry_counter.fetch_add(1, Ordering::Relaxed);
        }))
        .layer(
            GuardrailMiddleware::builder()
                .before_request(|_, _| GuardrailDecision::Allow)
                .build(),
        )
        .layer(CacheMiddleware::new(cache));

    let finish_calls = Arc::new(AtomicUsize::new(0));
    let finish_counter = Arc::clone(&finish_calls);
    let supervisor = Agent::builder(wrapped)
        .instructions("Delegate math questions.")
        .tool(specialist.as_tool("delegate_math", "Delegate math work"))
        .on_finish(move |_| {
            finish_counter.fetch_add(1, Ordering::Relaxed);
        })
        .build()
        .unwrap();

    let mut conv = Conversation::new();
    let res = conv
        .send_with_agent(&supervisor, "What is 40 plus the secret offset?")
        .await
        .unwrap();
    assert_eq!(res.text(), "Final answer is 42.");
    assert_eq!(specialist_mock.call_count(), 2);
    assert_eq!(finish_calls.load(Ordering::Relaxed), 1);
    assert!(telemetry_events.load(Ordering::Relaxed) >= 2);
    assert!(conv.len() >= 2);

    let mut stream = stream_text(supervisor_mock.clone())
        .prompt("stream")
        .await
        .unwrap();
    let chunks: Vec<String> = stream
        .smooth_text_stream(SmoothStreamOptions::word())
        .map(Result::unwrap)
        .collect()
        .await;
    assert_eq!(chunks.concat(), "Hello smooth world!");
}

#[cfg(feature = "google-vertex-gemini")]
#[test]
fn facade_google_vertex_gemini_builds_registers_and_shares_lazy_selector_slot() {
    use siumai::LanguageModel;
    use siumai::Model;
    use siumai::prelude::*;
    use siumai::registry::{RegistryBuilder, RegistryBuilderExt};
    use std::{env, process::Command};

    const CHILD: &str = "SIUMAI_FACADE_VERTEX_GEMINI_TEST";
    if env::var_os(CHILD).is_none() {
        let output = Command::new(env::current_exe().unwrap())
            .args([
                "--exact",
                "facade_google_vertex_gemini_builds_registers_and_shares_lazy_selector_slot",
            ])
            .env(CHILD, "1")
            .env("GOOGLE_VERTEX_PROJECT", "demo-project")
            .env("GOOGLE_VERTEX_LOCATION", "us-central1")
            .env("GOOGLE_VERTEX_ACCESS_TOKEN", "offline-vertex-token")
            .env_remove("GOOGLE_VERTEX_API_KEY")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stdout)
        );
        return;
    }

    let hub = Siumai::builder()
        .google_vertex_gemini()
        .configure(|b| {
            b.with_project_location("demo-project", "global")
                .with_bearer_token("offline-vertex-token")
        })
        .build()
        .unwrap();
    let lang = hub.language("gemini-3.6-flash").unwrap();
    let emb = hub.embedding("gemini-embedding-001").unwrap();
    let img = hub.image("imagen-4.0-generate-001").unwrap();
    assert_eq!(lang.provider_id(), emb.provider_id());
    assert_eq!(lang.provider_id(), img.provider_id());
    assert!(lang.supports_tool_suppression());

    let env_lang = vertex_gemini("gemini-3.6-flash").resolve().unwrap();
    let env_emb = vertex_gemini::embedding("gemini-embedding-001")
        .resolve()
        .unwrap();
    let env_img = vertex_gemini::image("imagen-4.0-generate-001")
        .resolve()
        .unwrap();
    assert_eq!(
        env_lang.descriptor().instance_id(),
        env_emb.descriptor().instance_id()
    );
    assert_eq!(
        env_lang.descriptor().instance_id(),
        env_img.descriptor().instance_id()
    );

    #[cfg(feature = "registry")]
    {
        let mut registry = RegistryBuilder::new();
        registry
            .register_provider("vertex", hub.provider())
            .unwrap();
        let built = registry.build().unwrap();
        assert!(built.language_model("vertex:gemini-3.6-flash").is_ok());
        assert!(built.embedding_model("vertex:gemini-embedding-001").is_ok());
        assert!(built.image_model("vertex:imagen-4.0-generate-001").is_ok());
    }
}

#[cfg(feature = "server")]
#[tokio::test]
async fn facade_server_exposes_anthropic_sse_and_ui_approval_streaming() {
    use futures::StreamExt;
    use siumai::core::{LanguageCompletionReason, LanguageResponse, Usage};
    use siumai::prelude::*;
    use siumai::testing::MockLanguageModel;
    use siumai::{LanguageModel, LanguageRequest};

    let response = LanguageResponse::completed(
        vec![ContentPart::text("Hello Anthropic!")],
        LanguageCompletionReason::Stop,
        Usage::default().with_input_tokens(12).with_output_tokens(4),
    )
    .unwrap();
    let encoded_json =
        siumai::server::encode_language_response_as_anthropic_json(&response, "claude-sonnet-4-6")
            .unwrap();
    assert_eq!(encoded_json["model"], "claude-sonnet-4-6");
    assert_eq!(encoded_json["usage"]["input_tokens"], 12);
    assert_eq!(encoded_json["usage"]["output_tokens"], 4);

    let mock = MockLanguageModel::new().with_response(response);
    let stream = mock
        .stream(
            LanguageRequest::new(vec![Message::user("hi")]),
            CallOptions::default(),
        )
        .await
        .unwrap();
    let frames: Vec<String> =
        siumai::server::encode_language_stream_as_anthropic_sse(stream, "claude-sonnet-4-6")
            .map(|item| String::from_utf8(item.unwrap().to_vec()).unwrap())
            .collect()
            .await;
    let body = frames.concat();
    assert!(body.contains("event: message_start\n"));
    assert!(body.contains("Hello Anthropic!"));
    assert!(body.contains("event: message_stop\n"));

    let ui_messages: Vec<siumai::server::UiMessage> = serde_json::from_str(
        r#"[{
            "id": "msg-approval",
            "role": "assistant",
            "parts": [{
                "type": "tool-deploy",
                "state": "approval-responded",
                "toolCallId": "call-1",
                "input": { "env": "staging" },
                "approval": { "id": "approval-1", "approved": true, "reason": "looks safe" }
            }]
        }]"#,
    )
    .unwrap();
    let decisions = siumai::server::extract_ui_approval_decisions(&ui_messages).unwrap();
    assert_eq!(decisions.len(), 1);
    assert_eq!(decisions[0].approval_id, "approval-1");
    assert_eq!(decisions[0].tool_name, "deploy");
    assert!(decisions[0].approved);
}

#[cfg(feature = "aws-bedrock")]
#[test]
fn facade_aws_bedrock_accepts_a_credential_source_with_facade_types() {
    use siumai::providers::aws_bedrock::{
        AuthRefresh, BedrockCredential, BedrockCredentialSource, BedrockSigV4Credentials,
        CredentialRevision,
    };
    use siumai::{Error, Siumai};

    type CredentialResult = Result<(BedrockSigV4Credentials, CredentialRevision), Error>;

    struct OfflineCredentialSource(BedrockSigV4Credentials);

    impl BedrockCredentialSource for OfflineCredentialSource {
        // Match the boxed future signature emitted by async-trait using the standard library.
        fn credentials<'source, 'future>(
            &'source self,
            _refresh: AuthRefresh,
        ) -> std::pin::Pin<Box<dyn Future<Output = CredentialResult> + Send + 'future>>
        where
            'source: 'future,
            Self: 'future,
        {
            let revision = siumai::transport::CredentialRevision::new(1);
            Box::pin(std::future::ready(Ok((self.0.clone(), revision))))
        }
    }

    let credentials = BedrockSigV4Credentials::new("OFFLINEKEY", "offline-secret")
        .unwrap()
        .with_session_token("offline-session-token")
        .unwrap();
    let source = std::sync::Arc::new(OfflineCredentialSource(credentials));
    let hub = Siumai::builder()
        .aws_bedrock()
        .configure(|builder| {
            builder
                .with_region("us-east-1")
                .with_credential(BedrockCredential::sigv4_provider(source))
        })
        .build()
        .unwrap();
    assert!(hub.language("offline-model").is_ok());
}

#[cfg(any(
    feature = "aws-bedrock",
    feature = "cohere",
    feature = "mistral",
    feature = "azure-openai"
))]
fn in_selector_test_child(test: &str, configure: impl FnOnce(&mut std::process::Command)) -> bool {
    use std::{env, process::Command};

    // Isolate both process-wide environment variables and lazy provider slots.
    const CHILD: &str = "SIUMAI_FACADE_SELECTOR_TEST_CHILD";
    if env::var(CHILD).as_deref() == Ok(test) {
        return true;
    }

    let mut command = Command::new(env::current_exe().unwrap());
    command
        .args(["--exact", test, "--nocapture"])
        .env(CHILD, test);
    configure(&mut command);
    let output = command.output().unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success() && stdout.lines().any(|line| line == "running 1 test"),
        "{stdout}{}",
        String::from_utf8_lossy(&output.stderr),
    );
    false
}

#[cfg(any(
    feature = "aws-bedrock",
    feature = "cohere",
    feature = "mistral",
    feature = "azure-openai"
))]
macro_rules! assert_lazy_selector {
    ($($selector:ident)::+, $model:expr, $shared:expr, $hub_model:expr) => {{
        let shared = siumai::Model::descriptor(&$shared);
        let expected = siumai::Model::descriptor(&$hub_model);
        for selector in [
            siumai::$($selector)::+($model),
            siumai::prelude::$($selector)::+($model),
        ] {
            let model = selector.resolve().unwrap();
            let descriptor = model.descriptor();
            assert_eq!(
                descriptor.instance_id(),
                shared.instance_id(),
                stringify!($($selector)::+)
            );
            assert_eq!(descriptor.provider(), expected.provider());
            assert_eq!(descriptor.model(), expected.model());
            assert_eq!(descriptor.family(), expected.family());
            assert_eq!(descriptor.api_mode(), expected.api_mode());
        }
    }};
}

#[cfg(all(
    feature = "registry",
    any(
        feature = "aws-bedrock",
        feature = "cohere",
        feature = "mistral",
        feature = "azure-openai"
    )
))]
macro_rules! assert_registry_models {
    ($hub:ident, $route:literal, $($lookup:ident => $expected:ident),+ $(,)?) => {{
        use siumai::Model as _;
        use siumai::registry::{RegistryBuilder, RegistryBuilderExt};

        let mut builder = RegistryBuilder::new();
        builder.register_provider($route, $hub.provider()).unwrap();
        let registry = builder.build().unwrap();
        $(
            let model = registry.$lookup(format!("{}:{}", $route, $expected.model_id())).unwrap();
            assert_eq!(model.descriptor(), $expected.descriptor());
            assert_eq!(model.descriptor().instance_id(), $expected.descriptor().instance_id());
            assert_eq!(model.route_id().unwrap().as_str(), $route);
        )+
    }};
}

#[cfg(feature = "aws-bedrock")]
#[test]
fn facade_aws_bedrock_builds_registers_and_shares_lazy_selector_slot() {
    use siumai::LanguageModel;
    use siumai::Model;
    use siumai::prelude::*;
    use siumai::providers::aws_bedrock::{
        BEDROCK_RERANK_API_MODE_ID, BedrockCredential, BedrockRerankModel, models,
        options::{
            BedrockConverseOptions, BedrockReasoningEffort, BedrockRerankOptions,
            BedrockServiceTier,
        },
    };

    const ACCESS_KEY: &str = "OFFLINEKEY";
    const SECRET_KEY: &str = "offline-bedrock-secret";
    if !in_selector_test_child(
        "facade_aws_bedrock_builds_registers_and_shares_lazy_selector_slot",
        |command| {
            command
                .env("AWS_REGION", "us-east-1")
                .env("AWS_ACCESS_KEY_ID", ACCESS_KEY)
                .env("AWS_SECRET_ACCESS_KEY", SECRET_KEY)
                .env_remove("AWS_BEARER_TOKEN_BEDROCK")
                .env_remove("AWS_SESSION_TOKEN");
        },
    ) {
        return;
    }

    let hub = Siumai::builder()
        .aws_bedrock()
        .configure(|b| {
            b.with_region("us-east-1")
                .with_credential(BedrockCredential::sigv4(ACCESS_KEY, SECRET_KEY))
        })
        .build()
        .unwrap();
    let lang = hub.language(models::AMAZON_NOVA_LITE).unwrap();
    let emb = hub.embedding(models::AMAZON_TITAN_EMBED_TEXT_V2).unwrap();
    // Retain the retired Nova Canvas ID to test image handle construction offline.
    let img = hub.image(models::AMAZON_NOVA_CANVAS).unwrap();
    let rerank = hub.rerank(models::AMAZON_RERANK_1_0).unwrap();
    let _: &BedrockRerankModel = &rerank;
    assert_eq!(lang.provider_id(), emb.provider_id());
    assert_eq!(lang.provider_id(), img.provider_id());
    assert_eq!(lang.provider_id(), rerank.provider_id());
    assert_eq!(
        rerank.descriptor().api_mode(),
        Some(BEDROCK_RERANK_API_MODE_ID)
    );
    assert!(lang.supports_tool_suppression());

    let mut rerank_options = BedrockRerankOptions::default();
    rerank_options.next_token = Some("offline-next-page".into());
    CallOptions::default()
        .with_provider_options_for(&rerank, &rerank_options)
        .unwrap();
    let claude = hub.language(models::CLAUDE_FABLE_5_2).unwrap();
    let converse = BedrockConverseOptions::default()
        .with_adaptive_thinking(Some(BedrockReasoningEffort::High))
        .with_service_tier(BedrockServiceTier::Flex);
    CallOptions::default()
        .with_provider_options_for(&claude, &converse)
        .unwrap();

    let env_lang = bedrock(models::AMAZON_NOVA_LITE).resolve().unwrap();
    let env_emb = bedrock::embedding(models::AMAZON_TITAN_EMBED_TEXT_V2)
        .resolve()
        .unwrap();
    let env_img = bedrock::image(models::AMAZON_NOVA_CANVAS)
        .resolve()
        .unwrap();
    assert_eq!(
        env_lang.descriptor().instance_id(),
        env_emb.descriptor().instance_id()
    );
    assert_eq!(
        env_lang.descriptor().instance_id(),
        env_img.descriptor().instance_id()
    );
    assert_lazy_selector!(bedrock::rerank, models::AMAZON_RERANK_1_0, env_lang, rerank);

    #[cfg(feature = "registry")]
    assert_registry_models!(hub, "bedrock",
        language_model => lang,
        embedding_model => emb,
        image_model => img,
        rerank_model => rerank,
    );
}

#[cfg(feature = "aws-bedrock")]
#[test]
fn facade_bedrock_rerank_selector_preserves_bearer_configuration_error() {
    use siumai::prelude::*;
    use siumai::providers::aws_bedrock::models;

    if !in_selector_test_child(
        "facade_bedrock_rerank_selector_preserves_bearer_configuration_error",
        |command| {
            command
                .env("AWS_REGION", "us-east-1")
                .env("AWS_BEARER_TOKEN_BEDROCK", "offline-bearer-token")
                .env_remove("AWS_ACCESS_KEY_ID")
                .env_remove("AWS_SECRET_ACCESS_KEY")
                .env_remove("AWS_SESSION_TOKEN");
        },
    ) {
        return;
    }

    let Err(err) = bedrock::rerank(models::AMAZON_RERANK_1_0).resolve() else {
        panic!("official Bedrock rerank must reject bearer credentials");
    };
    assert_eq!(err.kind(), siumai::ErrorKind::Configuration);
}

#[cfg(feature = "cohere")]
#[test]
fn facade_cohere_chat_shares_the_embedding_and_rerank_selector_slot() {
    use siumai::LanguageModel;
    use siumai::LanguageRequest;
    use siumai::Model;
    use siumai::prelude::*;
    use siumai::providers::cohere::{
        CohereLanguageModel, models,
        options::{
            CohereChatOptions, CohereDocument, CohereResponseFormat, CohereSafetyMode,
            CohereThinking, CohereToolPlan,
        },
    };
    use siumai::{ErrorKind, MessageRole, ToolCall};

    const KEY: &str = "offline-cohere-key";
    if !in_selector_test_child(
        "facade_cohere_chat_shares_the_embedding_and_rerank_selector_slot",
        |command| {
            command.env("COHERE_API_KEY", KEY);
        },
    ) {
        return;
    }

    let hub = Siumai::builder().cohere(KEY).build().unwrap();
    let language = hub.language(models::language::COMMAND_A_PLUS).unwrap();
    let _: &CohereLanguageModel = &language;
    assert_eq!(language.descriptor().api_mode(), Some("v2-chat"));

    let grounded_options = CohereChatOptions::new()
        .with_thinking(CohereThinking::Disabled)
        .with_safety_mode(CohereSafetyMode::Contextual)
        .with_documents(vec![CohereDocument::Text("fixture document".into())]);
    CallOptions::default()
        .with_provider_options_for(&language, &grounded_options)
        .unwrap();
    let formatted_options =
        CohereChatOptions::new().with_response_format(CohereResponseFormat::Text);
    CallOptions::default()
        .with_provider_options_for(&language, &formatted_options)
        .unwrap();

    let mutually_exclusive = CohereChatOptions::new()
        .with_documents(vec![CohereDocument::Text("fixture document".into())])
        .with_response_format(CohereResponseFormat::Text);
    let invalid_call = CallOptions::default()
        .with_provider_options_for(&language, &mutually_exclusive)
        .unwrap();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let err = runtime
        .block_on(language.generate(
            LanguageRequest::new(vec![Message::user("hello")]),
            invalid_call,
        ))
        .expect_err("Cohere must reject documents combined with response_format before submission");
    assert_eq!(err.kind(), ErrorKind::Unsupported);

    let plan = CohereToolPlan::new("Look up the source document");
    let tool_call = ToolCall::local("call_1", "lookup", serde_json::json!({"id": 1})).unwrap();
    Message::new(MessageRole::Assistant, [ContentPart::ToolCall(tool_call)])
        .with_provider_annotation(&plan)
        .unwrap();

    let embedding = cohere::embedding(models::embedding::EMBED_V5_PRO)
        .resolve()
        .unwrap();
    let rerank = cohere::rerank(models::rerank::RERANK_V5_PRO)
        .resolve()
        .unwrap();
    assert_eq!(
        embedding.descriptor().instance_id(),
        rerank.descriptor().instance_id()
    );
    assert_lazy_selector!(
        cohere,
        models::language::COMMAND_A_PLUS,
        embedding,
        language
    );

    #[cfg(feature = "registry")]
    assert_registry_models!(hub, "cohere", language_model => language);
}

#[cfg(feature = "mistral")]
#[test]
fn facade_mistral_hub_and_selectors_expose_three_families() {
    use siumai::prelude::*;
    use siumai::providers::mistral::{
        MistralEmbeddingDtype, MistralEmbeddingModel, MistralEmbeddingOptions, MistralOptions,
        MistralPromptMode, MistralTranscriptionModel, MistralTranscriptionOptions,
    };

    const KEY: &str = "offline-mistral-key";
    const LANGUAGE: &str = "mistral-medium-latest";
    const EMBEDDING: &str = "mistral-embed";
    const TRANSCRIPTION: &str = "voxtral-mini-latest";
    if !in_selector_test_child(
        "facade_mistral_hub_and_selectors_expose_three_families",
        |command| {
            command.env("MISTRAL_API_KEY", KEY);
        },
    ) {
        return;
    }

    let hub = Siumai::builder()
        .mistral()
        .configure(|b| b.with_api_key(KEY))
        .build()
        .unwrap();
    let language = hub.language(LANGUAGE).unwrap();
    let embedding = hub.embedding(EMBEDDING).unwrap();
    let transcription = hub.transcription(TRANSCRIPTION).unwrap();
    let _: &MistralEmbeddingModel = &embedding;
    let _: &MistralTranscriptionModel = &transcription;

    CallOptions::default()
        .with_provider_options_for(
            &language,
            &MistralOptions {
                safe_prompt: Some(true),
                prompt_mode: Some(MistralPromptMode::Reasoning),
                ..Default::default()
            },
        )
        .unwrap();
    CallOptions::default()
        .with_provider_options_for(
            &embedding,
            &MistralEmbeddingOptions {
                output_dtype: Some(MistralEmbeddingDtype::Float),
            },
        )
        .unwrap();
    CallOptions::default()
        .with_provider_options_for(
            &transcription,
            &MistralTranscriptionOptions {
                segment_timestamps: Some(true),
            },
        )
        .unwrap();

    let env_language = mistral(LANGUAGE).resolve().unwrap();
    assert_lazy_selector!(mistral::embedding, EMBEDDING, env_language, embedding);
    assert_lazy_selector!(
        mistral::transcription,
        TRANSCRIPTION,
        env_language,
        transcription
    );

    #[cfg(feature = "registry")]
    assert_registry_models!(hub, "mistral",
        language_model => language,
        embedding_model => embedding,
        transcription_model => transcription,
    );
}

#[cfg(feature = "azure-openai")]
#[test]
fn facade_azure_openai_hub_and_selectors_expose_five_families() {
    use siumai::Model;
    use siumai::prelude::*;
    use siumai::providers::azure_openai::{
        AzureOpenAiImageModel, AzureOpenAiSpeechModel, AzureOpenAiTranscriptionModel,
    };

    const KEY: &str = "offline-azure-key";
    const ENDPOINT: &str = "https://demo.openai.azure.com";
    const LANGUAGE: &str = "chat-deployment";
    const EMBEDDING: &str = "embedding-deployment";
    const IMAGE: &str = "image-deployment";
    const SPEECH: &str = "speech-deployment";
    const TRANSCRIPTION: &str = "transcription-deployment";
    if !in_selector_test_child(
        "facade_azure_openai_hub_and_selectors_expose_five_families",
        |command| {
            command
                .env("AZURE_OPENAI_ENDPOINT", ENDPOINT)
                .env("AZURE_OPENAI_API_KEY", KEY);
        },
    ) {
        return;
    }

    let hub = Siumai::builder()
        .azure_openai()
        .configure(|b| b.with_endpoint(ENDPOINT).with_api_key(KEY))
        .build()
        .unwrap();
    let language = hub.language(LANGUAGE).unwrap();
    let embedding = hub.embedding(EMBEDDING).unwrap();
    let image = hub.image(IMAGE).unwrap();
    let speech = hub.speech(SPEECH).unwrap();
    let transcription = hub.transcription(TRANSCRIPTION).unwrap();
    let _: &AzureOpenAiImageModel = &image;
    let _: &AzureOpenAiSpeechModel = &speech;
    let _: &AzureOpenAiTranscriptionModel = &transcription;

    let env_language = azure_openai(LANGUAGE).resolve().unwrap();
    let env_embedding = azure_openai::embedding(EMBEDDING).resolve().unwrap();
    assert_eq!(
        env_language.descriptor().api_mode(),
        language.descriptor().api_mode()
    );
    assert_eq!(
        env_embedding.descriptor().api_mode(),
        embedding.descriptor().api_mode()
    );
    assert_eq!(
        env_language.descriptor().instance_id(),
        env_embedding.descriptor().instance_id()
    );
    assert_lazy_selector!(azure_openai::image, IMAGE, env_language, image);
    assert_lazy_selector!(azure_openai::speech, SPEECH, env_language, speech);
    assert_lazy_selector!(
        azure_openai::transcription,
        TRANSCRIPTION,
        env_language,
        transcription
    );

    #[cfg(feature = "registry")]
    assert_registry_models!(hub, "azure",
        language_model => language,
        embedding_model => embedding,
        image_model => image,
        speech_model => speech,
        transcription_model => transcription,
    );
}

#[cfg(feature = "anthropic")]
#[test]
fn facade_anthropic_exposes_compaction_and_tool_annotations() {
    use siumai::ProviderOptions;
    use siumai::providers::anthropic::{
        annotations::AnthropicToolOptions,
        messages::{AnthropicTool, OnDemandCompaction, WebFetchToolOptions},
        models::CLAUDE_FABLE_5_2,
        options::{AnthropicMessagesOptions, AnthropicThinking},
    };

    let options = AnthropicMessagesOptions::new().with_compaction(
        OnDemandCompaction::summarize().with_instructions("Preserve the decisions"),
    );
    let patch = ProviderOptions::typed(&options).unwrap();
    assert_eq!(patch.value()["compaction"]["type"], "summarize");
    assert_eq!(CLAUDE_FABLE_5_2, "claude-fable-5-2");

    let thinking = AnthropicMessagesOptions::new().with_thinking(AnthropicThinking::BetweenTools);
    assert_eq!(
        ProviderOptions::typed(&thinking).unwrap().value()["thinking"]["type"],
        "between_tools"
    );
    let annotation = AnthropicToolOptions::new().with_eager_input_streaming(true);
    assert_eq!(annotation.eager_input_streaming(), Some(true));
    assert!(matches!(
        AnthropicTool::web_fetch_20260209(WebFetchToolOptions::default()),
        AnthropicTool::WebFetch20260209(_)
    ));
}

#[cfg(feature = "google-vertex-anthropic")]
#[test]
fn facade_vertex_anthropic_exposes_messages_controls() {
    use siumai::providers::google_vertex_anthropic::{
        annotations::{GoogleVertexAnthropicTool, GoogleVertexAnthropicToolOptions},
        models::CLAUDE_MYTHOS_5_2,
        options::{
            CompactionEdit, ContextManagement, GoogleVertexAnthropicMessagesOptions,
            InferenceSpeed, OnDemandCompaction, TokenTaskBudget,
        },
        tools::WebSearchToolOptions,
    };

    let compact = GoogleVertexAnthropicMessagesOptions::new()
        .with_compaction(OnDemandCompaction::summarize());
    assert_eq!(
        compact.provider_options().unwrap().value()["compaction"]["type"],
        "summarize"
    );
    let options = GoogleVertexAnthropicMessagesOptions::new()
        .with_speed(InferenceSpeed::Standard)
        .with_task_budget(TokenTaskBudget::new(32_768).unwrap())
        .with_context_management(ContextManagement::new().with_edit(CompactionEdit::default()));
    assert_eq!(
        options.provider_options().unwrap().namespace().as_str(),
        "google"
    );
    assert_eq!(options.context_management().unwrap().edits().len(), 1);
    assert_eq!(CLAUDE_MYTHOS_5_2, "claude-mythos-5-2");

    let annotation = GoogleVertexAnthropicToolOptions::new().with_eager_input_streaming(true);
    assert_eq!(annotation.eager_input_streaming(), Some(true));
    assert!(matches!(
        GoogleVertexAnthropicTool::web_search_20250305(WebSearchToolOptions::default()),
        GoogleVertexAnthropicTool::WebSearch20250305(_)
    ));
}

#[cfg(feature = "openai")]
#[test]
fn facade_openai_exposes_typed_language_image_and_audio_controls() {
    use siumai::ProviderOptions;
    use siumai::providers::openai::{
        audio::{
            speech::OpenAiSpeechOptions,
            transcription::{
                OpenAiTranscriptionChunkingStrategy, OpenAiTranscriptionInclude,
                OpenAiTranscriptionOptions, OpenAiTranscriptionResponseFormat,
                OpenAiTranscriptionSpeakerReference,
            },
        },
        chat_completions::{
            OpenAiChatCompletionsOptions, OpenAiChatWebSearchOptions, OpenAiWebSearchContextSize,
        },
        images::{
            GPT_IMAGE_2_6_SUNBURST, OpenAiImageComplexity, OpenAiImageOptions,
            OpenAiImageSvgOptions, OpenAiImageSvgReasoning,
        },
        models::{GPT_6_2_SOL, OpenAiModelShutdown, model_shutdown_advisory},
        responses::{
            OpenAiImageGenerationTool, OpenAiImageOutputFormat, OpenAiReasoningEffort,
            OpenAiResponsesOptions, OpenAiResponsesTool, OpenAiServiceTier,
        },
    };

    let chat =
        OpenAiChatCompletionsOptions::default().with_web_search(OpenAiChatWebSearchOptions {
            search_context_size: Some(OpenAiWebSearchContextSize::Medium),
            ..Default::default()
        });
    assert_eq!(
        ProviderOptions::typed(&chat).unwrap().value()["web_search_options"]["search_context_size"],
        "medium"
    );

    let svg = OpenAiImageSvgOptions {
        model: Some(GPT_6_2_SOL.into()),
        reasoning: Some(OpenAiImageSvgReasoning {
            effort: OpenAiReasoningEffort::Low,
        }),
    };
    let responses = OpenAiResponsesOptions::new()
        .with_service_tier(OpenAiServiceTier::Ultrafast)
        .with_tool(OpenAiResponsesTool::web_search_2025_08_26())
        .with_tool(OpenAiResponsesTool::ImageGeneration(
            OpenAiImageGenerationTool {
                model: Some(GPT_IMAGE_2_6_SUNBURST.into()),
                output_format: Some(OpenAiImageOutputFormat::Svg),
                svg: Some(svg.clone()),
                ..Default::default()
            },
        ));
    let patch = ProviderOptions::typed(&responses).unwrap();
    assert_eq!(patch.value()["service_tier"], "ultrafast");
    assert_eq!(patch.value()["tools"][1]["svg"]["model"], GPT_6_2_SOL);

    let image = OpenAiImageOptions::new()
        .with_complexity(OpenAiImageComplexity::High)
        .with_svg_author(svg)
        .unwrap();
    assert_eq!(
        ProviderOptions::typed(&image).unwrap().value()["output_format"],
        "svg"
    );
    let speech = OpenAiSpeechOptions::new()
        .with_custom_voice("voice_fixture")
        .unwrap();
    assert_eq!(
        ProviderOptions::typed(&speech).unwrap().value()["custom_voice_id"],
        "voice_fixture"
    );
    let transcription =
        OpenAiTranscriptionOptions::new().with_include(OpenAiTranscriptionInclude::Logprobs);
    assert_eq!(
        ProviderOptions::typed(&transcription).unwrap().value()["include"],
        "logprobs"
    );
    let diarization = OpenAiTranscriptionOptions::new()
        .with_response_format(OpenAiTranscriptionResponseFormat::DiarizedJson)
        .with_chunking_strategy(OpenAiTranscriptionChunkingStrategy::Auto)
        .unwrap()
        .with_known_speakers([OpenAiTranscriptionSpeakerReference {
            name: "speaker".into(),
            audio_data_url: "data:audio/wav;base64,AA==".into(),
        }])
        .unwrap();
    assert_eq!(
        ProviderOptions::typed(&diarization).unwrap().value()["known_speakers"][0]["name"],
        "speaker"
    );
    let shutdown: OpenAiModelShutdown = model_shutdown_advisory("gpt-5").unwrap();
    assert!(shutdown.replacements.contains(&GPT_6_2_SOL));
}

#[cfg(feature = "google")]
#[test]
fn facade_google_exposes_interactions_controls_and_speech_style() {
    use siumai::providers::google::{
        models::{GEMINI_3_8_FLASH_TTS, GEMINI_4_NEON},
        options::{
            GeminiInteractionsControls, GeminiInteractionsHostedTool, GeminiInteractionsSearchType,
            GeminiInteractionsServiceTier, GeminiSpeechStyle,
        },
    };
    use siumai::{ModelFamily, ProviderOptions};

    let controls = GeminiInteractionsControls::new()
        .with_service_tier(GeminiInteractionsServiceTier::Flex)
        .with_hosted_tools(vec![GeminiInteractionsHostedTool::GoogleSearch {
            search_types: vec![GeminiInteractionsSearchType::WebSearch],
        }]);
    let patch = ProviderOptions::typed(&controls).unwrap();
    assert_eq!(patch.value()["serviceTier"], "flex");
    assert_eq!(patch.value()["hostedTools"][0]["type"], "google_search");
    let style = GeminiSpeechStyle::new("Speak with a steady pace").unwrap();
    assert_eq!(
        ProviderOptions::typed(&style).unwrap().model_family(),
        Some(ModelFamily::Speech)
    );
    assert_eq!(GEMINI_4_NEON, "gemini-4-neon");
    assert_eq!(GEMINI_3_8_FLASH_TTS, "gemini-3.8-flash-tts");
}

#[cfg(feature = "google-vertex-gemini")]
#[test]
fn facade_vertex_gemini_exposes_generate_content_controls_and_models() {
    use siumai::ProviderOptions;
    use siumai::providers::google_vertex_gemini::{
        models::GEMINI_4_HYDROGEN,
        options::{
            GeminiGenerateContentThinking, GeminiGenerateContentThinkingLevel,
            VertexGeminiGenerateContentOptions,
        },
    };

    let options = VertexGeminiGenerateContentOptions::new().with_thinking(
        GeminiGenerateContentThinking::new().with_level(GeminiGenerateContentThinkingLevel::XHigh),
    );
    assert_eq!(
        ProviderOptions::typed(&options)
            .unwrap()
            .api_mode()
            .unwrap()
            .as_str(),
        "generate-content"
    );
    assert_eq!(GEMINI_4_HYDROGEN, "gemini-4-hydrogen");
}

#[cfg(feature = "openrouter")]
#[test]
fn facade_openrouter_exposes_typed_routing_options() {
    use siumai::ProviderOptions;
    use siumai::providers::openrouter::{
        OpenRouterDataCollection, OpenRouterMaxPrice, OpenRouterOptions,
        OpenRouterProviderPreferences, OpenRouterProviderSort, OpenRouterQuantization,
        OpenRouterReasoningConfig, OpenRouterSortBy, OpenRouterSortPartition,
    };

    let options = OpenRouterOptions {
        provider: Some(OpenRouterProviderPreferences {
            data_collection: Some(OpenRouterDataCollection::Deny),
            quantizations: vec![OpenRouterQuantization::Fp8],
            sort: Some(OpenRouterProviderSort::Partitioned {
                by: OpenRouterSortBy::Price,
                partition: Some(OpenRouterSortPartition::Model),
            }),
            max_price: Some(OpenRouterMaxPrice {
                prompt: Some(2.0),
                ..Default::default()
            }),
            ..Default::default()
        }),
        reasoning: Some(OpenRouterReasoningConfig {
            enabled: Some(true),
            ..Default::default()
        }),
        ..Default::default()
    };
    let patch = ProviderOptions::typed(&options).unwrap();
    assert_eq!(patch.namespace().as_str(), "openrouter");
    assert_eq!(patch.value()["provider"]["sort"]["by"], "price");
}

#[cfg(feature = "perplexity")]
#[test]
fn facade_perplexity_exposes_typed_search_options() {
    use siumai::ProviderOptions;
    use siumai::providers::perplexity::{
        PerplexityOptions, PerplexitySearchContextSize, PerplexitySearchMode,
        PerplexitySearchRecency, PerplexityUserLocation, PerplexityWebSearchOptions,
    };

    let options = PerplexityOptions {
        search_mode: Some(PerplexitySearchMode::Academic),
        search_recency_filter: Some(PerplexitySearchRecency::Month),
        web_search_options: Some(PerplexityWebSearchOptions {
            search_context_size: Some(PerplexitySearchContextSize::Medium),
            user_location: Some(PerplexityUserLocation {
                country: Some("US".into()),
                ..Default::default()
            }),
        }),
        ..Default::default()
    };
    let patch = ProviderOptions::typed(&options).unwrap();
    assert_eq!(patch.namespace().as_str(), "perplexity");
    assert_eq!(patch.value()["search_mode"], "academic");
}

#[cfg(feature = "alibaba")]
#[test]
fn facade_alibaba_exposes_model_hints_and_prompt_cache_controls() {
    use siumai::ProviderOptions;
    use siumai::providers::alibaba::{
        models::{CURRENT_LANGUAGE, QWEN4_MAX},
        options::{
            AlibabaChatOptions, AlibabaPromptCacheMode, AlibabaPromptCacheOptions,
            AlibabaPromptCacheTtl,
        },
    };

    let cache = AlibabaPromptCacheOptions::new(AlibabaPromptCacheMode::Implicit)
        .with_ttl(AlibabaPromptCacheTtl::FiveMinutes);
    let options = AlibabaChatOptions::new().with_prompt_cache_options(cache);
    assert_eq!(
        ProviderOptions::typed(&options).unwrap().value()["prompt_cache_options"]["ttl"],
        "5m"
    );
    assert!(CURRENT_LANGUAGE.contains(&QWEN4_MAX));
}

#[cfg(feature = "deepseek")]
#[test]
fn facade_deepseek_exposes_messages_options() {
    use siumai::ProviderOptions;
    use siumai::providers::deepseek::{
        models::{ALL_CHAT, DEEPSEEK_V4_FLASH_VISION_EXP},
        options::{DeepSeekMessagesEffort, DeepSeekMessagesOptions, DeepSeekMessagesThinking},
    };

    let options = DeepSeekMessagesOptions::new()
        .with_thinking(DeepSeekMessagesThinking::Adaptive)
        .with_output_effort(DeepSeekMessagesEffort::High);
    assert_eq!(
        ProviderOptions::typed(&options).unwrap().value()["thinking"]["type"],
        "adaptive"
    );
    assert!(ALL_CHAT.contains(&DEEPSEEK_V4_FLASH_VISION_EXP));
}

#[cfg(feature = "moonshotai")]
#[test]
fn facade_moonshotai_exposes_cache_and_prediction_options() {
    use siumai::ProviderOptions;
    use siumai::providers::moonshotai::{
        models::KIMI_K3_1_PRO,
        options::{
            KimiLanguageOptions, KimiPrediction, KimiPredictionContent, KimiPredictionPart,
            KimiPromptCacheOptions, KimiPromptCacheTtl,
        },
    };

    let options = KimiLanguageOptions::default()
        .with_prompt_cache_options(KimiPromptCacheOptions::implicit(Some(
            KimiPromptCacheTtl::FiveMinutes,
        )))
        .with_prediction(KimiPrediction::Content {
            content: KimiPredictionContent::Parts(vec![KimiPredictionPart::Text {
                text: "hello".into(),
            }]),
        });
    assert_eq!(
        ProviderOptions::typed(&options).unwrap().value()["prediction"]["content"][0]["text"],
        "hello"
    );
    assert_eq!(KIMI_K3_1_PRO, "kimi-k3.1-pro");
}

#[cfg(feature = "minimax")]
#[test]
fn facade_minimax_exposes_m4_and_h3_image_controls() {
    use siumai::providers::minimax::{
        models::{ALL_LANGUAGE, MINIMAX_M4, image::MINIMAX_H3_IMAGE},
        options::{MinimaxMessagesOptions, MinimaxReasoningEffort},
        resources::{MinimaxImageArea, MinimaxImageOutputFormat, MinimaxImageRequest},
    };

    let options = MinimaxMessagesOptions::new().with_reasoning_effort(MinimaxReasoningEffort::High);
    assert_eq!(
        options.provider_options().unwrap().value()["output_effort"],
        "high"
    );
    let image = MinimaxImageRequest::new_h3(MINIMAX_H3_IMAGE, "A mountain lake")
        .unwrap()
        .with_area(MinimaxImageArea::K1)
        .with_output_format(MinimaxImageOutputFormat::Png);
    assert_eq!(image.model(), MINIMAX_H3_IMAGE);
    assert!(ALL_LANGUAGE.contains(&MINIMAX_M4));
}

#[cfg(feature = "volcengine")]
#[test]
fn facade_volcengine_exposes_reasoning_effort() {
    use siumai::ProviderOptions;
    use siumai::providers::volcengine::{
        models::{DEFAULT_MODEL, DOUBAO_SEED_2_1_PRO_260915},
        options::{ArkChatOptions, ArkReasoningEffort},
    };

    let options = ArkChatOptions::new().with_reasoning_effort(ArkReasoningEffort::High);
    assert_eq!(
        ProviderOptions::typed(&options).unwrap().value()["reasoning_effort"],
        "high"
    );
    assert_eq!(DEFAULT_MODEL, DOUBAO_SEED_2_1_PRO_260915);
}

#[cfg(feature = "xai")]
#[test]
fn facade_xai_exposes_service_tiers_and_hosted_tool_controls() {
    use siumai::ProviderOptions;
    use siumai::providers::xai::{
        models::{language::GROK_4_7, recommended},
        options::{XaiResponsesOptions, XaiServiceTier},
        tools::{
            XaiImageGenerationAction, XaiResponsesTool, XaiWebSearchLocation, XaiWebSearchTool,
            image_generation, web_search_with,
        },
    };

    let options = XaiResponsesOptions::default().with_service_tier(XaiServiceTier::Priority);
    assert_eq!(
        ProviderOptions::typed(&options).unwrap().value()["service_tier"],
        "priority"
    );
    let search = web_search_with(XaiWebSearchTool::new().with_user_location(
        XaiWebSearchLocation {
            country: Some("US".into()),
            ..Default::default()
        },
    ));
    assert_eq!(
        serde_json::to_value(search).unwrap()["options"]["user_location"]["country"],
        "US"
    );
    let image = XaiResponsesTool::image_generation_with(XaiImageGenerationAction::Generate);
    assert_eq!(serde_json::to_value(image).unwrap()["action"], "generate");
    assert_eq!(
        serde_json::to_value(image_generation()).unwrap()["type"],
        "image_generation"
    );
    assert_eq!(recommended::LANGUAGE, GROK_4_7);
}

#[cfg(feature = "groq")]
#[test]
fn facade_groq_exposes_chat_code_execution_options() {
    use siumai::ProviderOptions;
    use siumai::providers::groq::{
        models::language, options::GroqLanguageOptions, tools::code_execution,
    };

    let options: GroqLanguageOptions = code_execution();
    assert_eq!(
        ProviderOptions::typed(&options).unwrap().value()["code_execution"],
        true
    );
    assert!(language::CODE_EXECUTION.contains(&language::GPT_OSS_120B));
}

#[cfg(feature = "deepgram")]
#[test]
fn facade_deepgram_exposes_aura_speech_options() {
    use siumai::ProviderOptions;
    use siumai::providers::deepgram::{
        models::speech::AURA_2_APOLLO_EN, options::DeepgramSpeechOptions,
    };

    let options = DeepgramSpeechOptions::new()
        .with_bit_rate(48_000)
        .with_mip_opt_out(true);
    assert_eq!(
        ProviderOptions::typed(&options).unwrap().value()["bitRate"],
        48_000
    );
    assert_eq!(AURA_2_APOLLO_EN, "aura-2-apollo-en");
}

#[cfg(feature = "elevenlabs")]
#[test]
fn facade_elevenlabs_exposes_batch_transcription_options() {
    use siumai::ProviderOptions;
    use siumai::providers::elevenlabs::{
        models::{SCRIBE_V3, VERIFIED_TRANSCRIPTION},
        options::{ElevenLabsNumbersFormat, ElevenLabsTranscriptionOptions},
    };

    let options =
        ElevenLabsTranscriptionOptions::new().with_numbers_format(ElevenLabsNumbersFormat::Digits);
    assert_eq!(
        ProviderOptions::typed(&options).unwrap().value()["numbers_format"],
        "digits"
    );
    assert!(VERIFIED_TRANSCRIPTION.contains(&SCRIBE_V3));
}

#[tokio::test]
async fn fallback_language_model_facade_export_fails_over_on_transient_error() {
    use siumai::LanguageModel;
    use siumai::LanguageRequest;
    use siumai::fallback::FallbackLanguageModel;
    use siumai::prelude::*;
    use siumai::testing::MockLanguageModel;

    let primary = MockLanguageModel::new().with_error(Error::new(
        siumai::ErrorKind::RateLimited,
        "primary throttled",
    ));
    let secondary = MockLanguageModel::new().with_text("served-by-backup");

    let chain = FallbackLanguageModel::builder(primary)
        .fallback(secondary)
        .build()
        .unwrap();

    let response = chain
        .generate(
            LanguageRequest::new(vec![Message::user("ping")]),
            CallOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(response.output_text().as_deref(), Some("served-by-backup"));
}

#[cfg(feature = "runtime")]
#[tokio::test]
async fn runtime_decide_batch_and_deferred_tool_search_work_through_facade() {
    use serde_json::json;
    use siumai::prelude::*;
    use siumai::runtime::{DeferredTool, batch_map_bounded};
    use siumai::testing::MockLanguageModel;

    // 1. decide + decide_bool
    let router = MockLanguageModel::new().with_json(json!("billing"));
    let routed = decide(router)
        .prompt("Duplicate invoice charge")
        .choice("billing", "Payment and invoice issues")
        .choice("support", "Technical troubleshooting")
        .await
        .unwrap();
    assert_eq!(routed.value, "billing");

    let gate = MockLanguageModel::new().with_json(json!("yes"));
    let allowed = decide_bool(gate).prompt("Is this urgent?").await.unwrap();
    assert!(allowed.value);

    #[cfg(feature = "json-schema")]
    {
        #[derive(Debug, PartialEq, Eq, serde::Deserialize, schemars::JsonSchema)]
        #[serde(rename_all = "snake_case")]
        enum Intent {
            Billing,
            Support,
        }
        let typed_model = MockLanguageModel::new().with_json(json!("support"));
        let typed = decide_typed::<Intent>(typed_model)
            .prompt("My app crashes on login")
            .await
            .unwrap();
        assert_eq!(typed.value, Intent::Support);
    }

    // 2. batch_map_bounded
    let echo = MockLanguageModel::echo();
    let results = batch_map_bounded(["one", "two", "three"], 2, |prompt| {
        generate_text(echo.clone()).prompt(prompt)
    })
    .await
    .unwrap();
    let texts: Vec<String> = results
        .into_iter()
        .map(|r| r.unwrap().into_completed().unwrap().into_output())
        .collect();
    assert_eq!(texts, vec!["one", "two", "three"]);

    // 3. DeferredTool dynamic discovery
    #[derive(serde::Deserialize, schemars::JsonSchema)]
    struct InvoiceArgs {
        id: String,
    }
    let invoice_tool = Tool::typed(
        "lookup_invoice",
        "Fetch invoice status by invoice ID",
        |args: InvoiceArgs| async move {
            Ok::<_, std::convert::Infallible>(json!({ "id": args.id, "status": "paid" }))
        },
    );
    let model = MockLanguageModel::new()
        .with_tool_call("search_tools", json!({ "query": "invoice" }))
        .with_tool_call("lookup_invoice", json!({ "id": "INV-42" }))
        .with_text("Invoice INV-42 is paid.");
    let result = generate_text(model.clone())
        .prompt("Check invoice INV-42")
        .deferred_tool(DeferredTool::new(invoice_tool).with_keywords(["billing", "invoice"]))
        .await
        .unwrap();
    let RunOutcome::Completed(result) = result else {
        panic!("expected the agent to complete after the invoice lookup");
    };
    assert_eq!(result.text(), "Invoice INV-42 is paid.");
    let calls = model.recorded_requests();
    assert_eq!(calls.len(), 3);
    assert!(calls[0].tools.iter().any(|t| t.name() == "search_tools"));
    assert!(!calls[0].tools.iter().any(|t| t.name() == "lookup_invoice"));
    assert!(calls[1].tools.iter().any(|t| t.name() == "lookup_invoice"));
}

#[cfg(feature = "server")]
#[tokio::test]
async fn five_protocol_server_surface_works_through_facade() {
    use futures::StreamExt;
    use siumai::prelude::*;
    use siumai::server::{
        MessagesProjectionMode, decode_anthropic_messages_request,
        decode_gemini_generate_content_request, decode_openai_chat_request,
        decode_openai_responses_request, encode_language_response_as_gemini_json,
        encode_language_response_as_openai_responses_json,
        encode_language_stream_as_anthropic_sse_with_mode, encode_language_stream_as_gemini_sse,
        encode_language_stream_as_openai_responses_sse,
    };
    use siumai::testing::MockLanguageModel;
    use siumai::{LanguageCompletionReason, LanguageModel, LanguageResponse, LanguageTermination};

    // Inbound decoding across all 4 model wire protocols
    let chat = decode_openai_chat_request(
        br#"{"model":"gpt-5","messages":[{"role":"user","content":"hi"}]}"#,
    )
    .unwrap();
    assert_eq!(chat.model.as_str(), "gpt-5");

    let responses =
        decode_openai_responses_request(br#"{"model":"gpt-5","input":"hi","stream":true}"#)
            .unwrap();
    assert_eq!(responses.model.as_str(), "gpt-5");
    assert!(responses.stream);

    let anthropic = decode_anthropic_messages_request(
        br#"{"model":"claude-sonnet-4-6","max_tokens":64,"messages":[{"role":"user","content":"hi"}]}"#,
    )
    .unwrap();
    assert_eq!(anthropic.model.as_str(), "claude-sonnet-4-6");

    let gemini = decode_gemini_generate_content_request(
        br#"{"contents":[{"role":"user","parts":[{"text":"hi"}]}]}"#,
        "gemini-2.5-flash",
        true,
    )
    .unwrap();
    assert_eq!(gemini.model.as_str(), "gemini-2.5-flash");
    assert!(gemini.stream);

    // Outbound JSON and SSE across OpenAI Responses, Anthropic (CrossProtocol), and Gemini
    let mut usage = Usage::default();
    usage.input_tokens = siumai::UsageValue::Known(3);
    usage.output_tokens = siumai::UsageValue::Known(2);
    usage.total_tokens = siumai::UsageValue::Known(5);
    let canned = || {
        LanguageResponse::new(
            LanguageTermination::Completed(LanguageCompletionReason::Stop),
            vec![ContentPart::text("bridge ok")],
            usage.clone(),
        )
        .unwrap()
    };
    let model = MockLanguageModel::new()
        .with_response(canned())
        .with_response(canned())
        .with_response(canned())
        .with_response(canned());
    let response = model
        .generate(responses.request.clone(), CallOptions::default())
        .await
        .unwrap();
    let resp_json = encode_language_response_as_openai_responses_json(&response, "gpt-5").unwrap();
    assert_eq!(resp_json["status"], "completed");
    let gem_json = encode_language_response_as_gemini_json(&response, "gemini-2.5-flash").unwrap();
    assert_eq!(
        gem_json["candidates"][0]["content"]["parts"][0]["text"],
        "bridge ok"
    );

    let parse_sse_json = |raw: &str| -> Vec<serde_json::Value> {
        raw.split("\n\n")
            .filter_map(|frame| {
                let data = frame
                    .lines()
                    .filter_map(|line| line.strip_prefix("data: "))
                    .collect::<Vec<_>>()
                    .join("\n");
                (!data.is_empty() && data != "[DONE]")
                    .then(|| serde_json::from_str::<serde_json::Value>(&data).unwrap())
            })
            .collect()
    };

    let stream1 = model
        .stream(responses.request.clone(), CallOptions::default())
        .await
        .unwrap();
    let resp_sse: String = encode_language_stream_as_openai_responses_sse(stream1, "gpt-5")
        .map(|chunk| String::from_utf8_lossy(&chunk.unwrap()).into_owned())
        .collect::<Vec<_>>()
        .await
        .concat();
    assert!(resp_sse.contains("event: response.completed\n"));
    let resp_text: String = parse_sse_json(&resp_sse)
        .into_iter()
        .filter(|value| value["type"] == "response.output_text.delta")
        .filter_map(|value| value["delta"].as_str().map(str::to_owned))
        .collect();
    assert_eq!(resp_text, "bridge ok");

    let stream2 = model
        .stream(responses.request.clone(), CallOptions::default())
        .await
        .unwrap();
    let anth_sse: String = encode_language_stream_as_anthropic_sse_with_mode(
        stream2,
        "claude-sonnet-4-6",
        MessagesProjectionMode::CrossProtocol,
    )
    .map(|chunk| String::from_utf8_lossy(&chunk.unwrap()).into_owned())
    .collect::<Vec<_>>()
    .await
    .concat();
    assert!(anth_sse.contains("event: message_stop\n"));
    let anth_text: String = parse_sse_json(&anth_sse)
        .into_iter()
        .filter(|value| value["type"] == "content_block_delta")
        .filter_map(|value| value["delta"]["text"].as_str().map(str::to_owned))
        .collect();
    assert_eq!(anth_text, "bridge ok");

    let stream3 = model
        .stream(responses.request, CallOptions::default())
        .await
        .unwrap();
    let gem_sse: String = encode_language_stream_as_gemini_sse(stream3, "gemini-2.5-flash")
        .map(|chunk| String::from_utf8_lossy(&chunk.unwrap()).into_owned())
        .collect::<Vec<_>>()
        .await
        .concat();
    assert!(gem_sse.contains("\"finishReason\":\"STOP\""));
    let gem_text: String = parse_sse_json(&gem_sse)
        .into_iter()
        .flat_map(|value| {
            value["candidates"][0]["content"]["parts"]
                .as_array()
                .cloned()
                .unwrap_or_default()
        })
        .filter_map(|part| part["text"].as_str().map(str::to_owned))
        .collect();
    assert_eq!(gem_text, "bridge ok");
}

#[tokio::test]
async fn fluent_call_with_options_clears_prior_option_validation_error() {
    use std::time::Duration;

    use siumai::testing::MockEmbeddingModel;
    use siumai::{CallOptions, embed_text};

    let model = MockEmbeddingModel::new().with_embedding(vec![1.0, 2.0]);
    let result = embed_text(model, "hello")
        .timeout(Duration::ZERO)
        .with_options(CallOptions::default())
        .await
        .expect("with_options must replace stale option errors");
    assert_eq!(result.embedding, vec![1.0, 2.0]);
}

#[cfg(all(feature = "registry", feature = "server"))]
#[tokio::test]
async fn registry_wrapped_fallback_with_foreign_route_is_rejected_by_server_gateway_before_call() {
    use std::sync::Arc;

    use siumai::core::{ProviderScope, RouteId};
    use siumai::registry::{ProviderRegistration, Registry};
    use siumai::runtime::approval::TrustIdentity;
    use siumai::runtime::tool::{
        ApprovalDecision, ApprovalDecisionError, ApprovalDecisionFuture, ApprovalPolicyFingerprint,
        ApprovalRequest, ToolSet,
    };
    use siumai::server::{
        ServerGateway, ServerGatewayError, ServerTrustContext, TrustedApprovalDecider,
    };
    use siumai::testing::MockLanguageModel;
    use siumai::{
        CallOptions, FallbackLanguageModel, LanguageModel, LanguageRequest, Message, ProviderId,
    };

    struct DenyAll(ApprovalPolicyFingerprint);
    impl TrustedApprovalDecider for DenyAll {
        fn decide<'a>(
            &'a self,
            _trust: &'a ServerTrustContext,
            _request: &'a ApprovalRequest,
        ) -> ApprovalDecisionFuture<'a> {
            Box::pin(async {
                Ok::<ApprovalDecision, ApprovalDecisionError>(ApprovalDecision::AwaitExternal)
            })
        }
        fn fingerprint(&self) -> &ApprovalPolicyFingerprint {
            &self.0
        }
    }

    let sec_scope = ProviderScope::new(ProviderId::new("sec-provider").unwrap());
    let sec_mock = MockLanguageModel::new()
        .with_provider_id("sec-provider")
        .with_model_id("m2")
        .with_text("should-never-run");
    let sec_handle = sec_mock.clone();
    let sec_reg = ProviderRegistration::from_language(
        sec_scope,
        Arc::new(move |_model| Ok(Arc::new(sec_mock.clone()) as Arc<dyn LanguageModel>)),
    );
    let mut sec_builder = Registry::builder();
    sec_builder.register_named("secondary", sec_reg).unwrap();
    let sec_registry = sec_builder.build().unwrap();
    let secondary = sec_registry.language_model("secondary:m2").unwrap();

    let prim_scope = ProviderScope::new(ProviderId::new("prim-provider").unwrap());
    let prim_mock = MockLanguageModel::new()
        .with_provider_id("prim-provider")
        .with_model_id("m1")
        .with_text("should-never-run");
    let prim_handle = prim_mock.clone();
    let prim_reg = ProviderRegistration::from_language(
        prim_scope,
        Arc::new(move |_model| {
            let chain = FallbackLanguageModel::builder(prim_mock.clone())
                .fallback_shared(Arc::clone(&secondary))
                .build()
                .unwrap();
            Ok(Arc::new(chain) as Arc<dyn LanguageModel>)
        }),
    );
    let mut builder = Registry::builder();
    builder.register_named("primary", prim_reg).unwrap();
    let registry = builder.build().unwrap();
    let model = registry.language_model("primary:m1").unwrap();

    let route_primary = RouteId::new("primary").unwrap();
    let trust = ServerTrustContext::new(
        TrustIdentity::new("issuer", "audience", "subject", "tenant").unwrap(),
        route_primary.clone(),
    );
    let gateway = ServerGateway::new(model).enable_local_tools(
        route_primary,
        ToolSet::default(),
        Arc::new(DenyAll(
            ApprovalPolicyFingerprint::new("test.registry-gateway.v1").unwrap(),
        )),
    );
    let error = gateway
        .run(
            &trust,
            LanguageRequest::new(vec![Message::user("hi")]),
            CallOptions::default(),
        )
        .await
        .unwrap_err();
    assert!(matches!(error, ServerGatewayError::ModelRouteMismatch));
    assert_eq!(prim_handle.call_count(), 0);
    assert_eq!(sec_handle.call_count(), 0);
}

#[cfg(all(
    feature = "openai",
    feature = "anthropic",
    feature = "google",
    feature = "cohere",
    feature = "openai-compatible",
    feature = "anthropic-compatible",
    feature = "ollama",
))]
#[tokio::test]
async fn polymorphic_remote_model_catalog_and_connection_probe_across_providers() {
    use std::sync::Arc;
    use std::time::Duration;

    use serde_json::json;
    use siumai::anthropic::resources::{AnthropicModelListRequest, AnthropicModels};
    use siumai::cohere::CohereModels;
    use siumai::core::{PlatformId, ProfileId, ProviderId, ReplayDomain, ReplayDomainId};
    use siumai::google::{GeminiModelListRequest, GeminiModels};
    use siumai::openai::resources::{OpenAiModelObject, OpenAiModels};
    use siumai::providers::anthropic_compatible::{
        AnthropicCompatibleCredential, AnthropicCompatibleProfile, AnthropicCompatibleProvider,
    };
    use siumai::transport::EndpointConfig;
    use siumai::{RemoteModelCatalog, Siumai, list_models, list_models_page, probe_connection};
    use wiremock::matchers::{header, method, path, query_param, query_param_is_missing};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    let openai_server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .and(header("authorization", "Bearer sk-openai-test"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "object": "list",
            "data": [
                { "id": "gpt-6.3-astra", "object": "model", "created": 1765411200, "owned_by": "openai" },
                { "id": "gpt-6.2-sol", "object": "model", "created": 1765000000, "owned_by": "openai" }
            ]
        })))
        .mount(&openai_server)
        .await;
    Mock::given(method("GET"))
        .and(path("/v1/models/gpt-6.3-astra"))
        .and(header("authorization", "Bearer sk-openai-test"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "gpt-6.3-astra",
            "object": "model",
            "created": 1765411200,
            "owned_by": "openai"
        })))
        .mount(&openai_server)
        .await;

    let anthropic_server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .and(header("x-api-key", "sk-ant-test"))
        .and(header("anthropic-version", "2023-06-01"))
        .and(query_param("limit", "1"))
        .and(query_param_is_missing("after_id"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": [
                {
                    "id": "claude-sonnet-4-6",
                    "display_name": "Claude Sonnet 4.6",
                    "created_at": "2026-02-17T00:00:00Z",
                    "type": "model"
                }
            ],
            "first_id": "claude-sonnet-4-6",
            "last_id": "claude-sonnet-4-6",
            "has_more": true
        })))
        .mount(&anthropic_server)
        .await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .and(header("x-api-key", "sk-ant-test"))
        .and(header("anthropic-version", "2023-06-01"))
        .and(query_param_is_missing("limit"))
        .and(query_param_is_missing("after_id"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": [
                {
                    "id": "claude-sonnet-4-6",
                    "display_name": "Claude Sonnet 4.6",
                    "created_at": "2026-02-17T00:00:00Z",
                    "type": "model"
                }
            ],
            "first_id": "claude-sonnet-4-6",
            "last_id": "claude-sonnet-4-6",
            "has_more": true
        })))
        .mount(&anthropic_server)
        .await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .and(header("x-api-key", "sk-ant-test"))
        .and(header("anthropic-version", "2023-06-01"))
        .and(query_param("after_id", "claude-sonnet-4-6"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": [
                {
                    "id": "claude-opus-4-6",
                    "display_name": "Claude Opus 4.6",
                    "created_at": "2026-02-05T00:00:00Z",
                    "type": "model"
                }
            ],
            "first_id": "claude-opus-4-6",
            "last_id": "claude-opus-4-6",
            "has_more": false
        })))
        .mount(&anthropic_server)
        .await;

    let gemini_server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1beta/models"))
        .and(header("x-goog-api-key", "gk-test"))
        .and(query_param("pageSize", "1"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "models": [
                {
                    "name": "models/gemini-3.8-flash",
                    "displayName": "Gemini 3.8 Flash",
                    "supportedGenerationMethods": ["generateContent"]
                }
            ],
            "nextPageToken": "g-page-2"
        })))
        .mount(&gemini_server)
        .await;
    Mock::given(method("GET"))
        .and(path("/v1beta/models"))
        .and(header("x-goog-api-key", "gk-test"))
        .and(query_param_is_missing("pageSize"))
        .and(query_param_is_missing("pageToken"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "models": [
                {
                    "name": "models/gemini-3.8-flash",
                    "displayName": "Gemini 3.8 Flash",
                    "supportedGenerationMethods": ["generateContent"]
                }
            ],
            "nextPageToken": "g-page-2"
        })))
        .mount(&gemini_server)
        .await;
    Mock::given(method("GET"))
        .and(path("/v1beta/models"))
        .and(header("x-goog-api-key", "gk-test"))
        .and(query_param("pageToken", "g-page-2"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "models": [
                {
                    "name": "models/gemini-4-argon",
                    "displayName": "Gemini 4 Argon"
                }
            ]
        })))
        .mount(&gemini_server)
        .await;

    let cohere_server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .and(header("authorization", "Bearer ck-test"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "models": [
                { "name": "command-a-03-2025", "endpoints": ["chat"], "context_length": 256000 }
            ]
        })))
        .mount(&cohere_server)
        .await;

    let compat_server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!([
            { "id": "llama-4-scout", "owned_by": "meta" }
        ])))
        .mount(&compat_server)
        .await;

    let ant_compat_server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .and(header("x-api-key", "relay-ant-key"))
        .and(header("anthropic-version", "2023-06-01"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": [{ "id": "relay-claude", "display_name": "Relay Claude" }]
        })))
        .mount(&ant_compat_server)
        .await;

    let ollama_server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "object": "list",
            "data": [{ "id": "qwen3:32b", "owned_by": "library" }]
        })))
        .mount(&ollama_server)
        .await;

    let test_domain = || ReplayDomain::custom(ReplayDomainId::new("test-catalog").unwrap());

    let openai_hub = Siumai::builder()
        .openai("sk-openai-test")
        .configure(|b| {
            b.with_endpoint(
                EndpointConfig::public_or_loopback(format!("{}/v1", openai_server.uri())).unwrap(),
            )
            .with_replay_domain(test_domain())
        })
        .build()
        .unwrap();
    let openai_models: OpenAiModels = openai_hub.provider().models();
    let retrieved: OpenAiModelObject = openai_models.retrieve("gpt-6.3-astra").await.unwrap();
    assert_eq!(retrieved.id, "gpt-6.3-astra");

    let anthropic_hub = Siumai::builder()
        .anthropic("sk-ant-test")
        .configure(|b| {
            b.with_endpoint(
                EndpointConfig::public_or_loopback(format!("{}/v1", anthropic_server.uri()))
                    .unwrap(),
            )
            .with_replay_domain(test_domain())
        })
        .build()
        .unwrap();
    let anthropic_models: AnthropicModels = anthropic_hub.provider().models();
    let ant_page = anthropic_models
        .list(AnthropicModelListRequest::new().with_limit(1))
        .await
        .unwrap();
    assert_eq!(ant_page.data.len(), 1);
    assert!(ant_page.has_more);

    let gemini_hub = Siumai::builder()
        .google("gk-test")
        .configure(|b| {
            b.with_endpoint(EndpointConfig::public_or_loopback(gemini_server.uri()).unwrap())
                .with_replay_domain(test_domain())
        })
        .build()
        .unwrap();
    let gemini_models: GeminiModels = gemini_hub.provider().models();
    let gem_page = gemini_models
        .list(GeminiModelListRequest::new().with_page_size(1).unwrap())
        .await
        .unwrap();
    assert_eq!(gem_page.models[0].model_id.as_str(), "gemini-3.8-flash");

    let cohere_hub = Siumai::builder()
        .cohere("ck-test")
        .configure(|b| {
            b.with_endpoint(
                EndpointConfig::public_or_loopback(format!("{}/v2", cohere_server.uri())).unwrap(),
            )
        })
        .build()
        .unwrap();
    let _cohere_models: CohereModels = cohere_hub.provider().models();

    let compat_hub = Siumai::builder()
        .openai_compatible("gateway", format!("{}/v1", compat_server.uri()))
        .unwrap()
        .build()
        .unwrap();

    let ant_compat_profile = AnthropicCompatibleProfile::local_explicit(
        ProfileId::new("relay").unwrap(),
        ProviderId::new("anthropic-relay").unwrap(),
        PlatformId::new("relay").unwrap(),
        format!("{}/v1", ant_compat_server.uri()),
        ReplayDomainId::new("relay").unwrap(),
        "2023-06-01",
    )
    .unwrap();
    let ant_compat_hub = Siumai::from_provider(
        AnthropicCompatibleProvider::builder(
            ant_compat_profile,
            AnthropicCompatibleCredential::api_key("relay-ant-key"),
        )
        .build()
        .unwrap(),
    );

    let ollama_hub = Siumai::builder()
        .ollama()
        .configure(|b| b.with_base_url(format!("{}/v1", ollama_server.uri())))
        .build()
        .unwrap();

    // Polymorphic dispatch across 7 distinct providers through one trait object type:
    let catalogs: Vec<(Arc<dyn RemoteModelCatalog>, Vec<&str>)> = vec![
        (
            openai_hub.into_catalog(),
            vec!["gpt-6.3-astra", "gpt-6.2-sol"],
        ),
        (
            anthropic_hub.into_catalog(),
            vec!["claude-sonnet-4-6", "claude-opus-4-6"],
        ),
        (
            gemini_hub.into_catalog(),
            vec!["gemini-3.8-flash", "gemini-4-argon"],
        ),
        (cohere_hub.into_catalog(), vec!["command-a-03-2025"]),
        (compat_hub.into_catalog(), vec!["llama-4-scout"]),
        (ant_compat_hub.into_catalog(), vec!["relay-claude"]),
        (ollama_hub.into_catalog(), vec!["qwen3:32b"]),
    ];

    for (catalog, expected_ids) in catalogs {
        let probe = probe_connection(&catalog)
            .timeout(Duration::from_secs(5))
            .without_retry()
            .await
            .expect("non-billable probe succeeds");
        assert_eq!(
            probe.sample_model_id.as_ref().map(|id| id.as_str()),
            Some(expected_ids[0])
        );

        let page = list_models_page(&catalog)
            .limit(1)
            .timeout(Duration::from_secs(5))
            .await
            .expect("single-page list succeeds");
        assert_eq!(page.models.len(), 1);
        assert_eq!(page.models[0].id.as_str(), expected_ids[0]);

        let all = list_models(&catalog)
            .timeout(Duration::from_secs(5))
            .await
            .expect("bounded full catalog list succeeds");
        let actual_ids: Vec<&str> = all.iter().map(|m| m.id.as_str()).collect();
        assert_eq!(actual_ids, expected_ids);
    }
}

#[cfg(feature = "openai")]
#[test]
fn openai_and_resources_glob_imports_do_not_collide_on_models_module() {
    #[allow(unused_imports)]
    use siumai::openai::resources::*;
    #[allow(unused_imports)]
    use siumai::openai::*;

    assert_eq!(models::GPT_6_3_ASTRA, "gpt-6.3-astra");
    let _ = std::any::TypeId::of::<OpenAiModels>();
    let _ = std::any::TypeId::of::<remote_models::OpenAiModelObject>();
}

#[cfg(feature = "openai-compatible")]
#[tokio::test]
async fn facade_openai_compatible_decodes_reasoning_and_replays_history_by_default()
-> Result<(), Box<dyn std::error::Error>> {
    use serde_json::json;
    use siumai::providers::openai_compatible::{ChatCompletionsDialect, WireFieldName};
    use siumai::{CallOptions, ContentPart, LanguageModel, LanguageRequest, Message, Siumai};
    use wiremock::matchers::{body_partial_json, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    let server = MockServer::start().await;
    for (field, override_dialect) in [
        ("reasoning_content", false),
        ("reasoning", false),
        ("thought", true),
    ] {
        Mock::given(method("POST"))
            .and(path(format!("/{field}/chat/completions")))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        (field): "plan",
                        "content": "answer",
                        "tool_calls": null
                    },
                    "finish_reason": "stop"
                }]
            })))
            .expect(1)
            .mount(&server)
            .await;
        let builder = Siumai::builder()
            .openai_compatible("custom-compatible", format!("{}/{field}", server.uri()))?;
        let builder = if override_dialect {
            let dialect = ChatCompletionsDialect::generic()
                .with_reasoning_output_field(WireFieldName::new(field)?);
            builder.configure(|b| b.with_chat_dialect(dialect))
        } else {
            builder
        };
        let model = builder.build()?.language("future-model")?;
        let response = model
            .generate(
                LanguageRequest::new(vec![Message::user("Hello")]),
                CallOptions::default(),
            )
            .await?;
        assert!(matches!(
            response.content(),
            [ContentPart::Reasoning { text }, ContentPart::Text { text: answer }]
                if text == "plan" && answer == "answer"
        ));

        if !override_dialect && field == "reasoning_content" {
            // Turn 2: replaying assistant history projected from Turn 1 must succeed and send reasoning_content.
            Mock::given(method("POST"))
                .and(path("/replay/chat/completions"))
                .and(body_partial_json(json!({
                    "messages": [
                        {"role": "user", "content": "Hello"},
                        {"role": "assistant", "content": "answer", "reasoning_content": "plan"},
                        {"role": "user", "content": "Follow up"}
                    ]
                })))
                .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": "done"},
                        "finish_reason": "stop"
                    }]
                })))
                .expect(1)
                .mount(&server)
                .await;
            let replay_model = Siumai::builder()
                .openai_compatible("custom-compatible", format!("{}/replay", server.uri()))?
                .build()?
                .language("future-model")?;
            let assistant = response
                .project_assistant_history()
                .into_message()
                .expect("projected assistant history");
            let turn2 = replay_model
                .generate(
                    LanguageRequest::new(vec![
                        Message::user("Hello"),
                        assistant,
                        Message::user("Follow up"),
                    ]),
                    CallOptions::default(),
                )
                .await?;
            assert_eq!(turn2.output_text().as_deref(), Some("done"));
        }
    }
    server.verify().await;
    Ok(())
}

#[cfg(all(feature = "openai-compatible", feature = "server-openai"))]
#[tokio::test]
async fn facade_server_and_openai_compatible_round_trip_reasoning()
-> Result<(), Box<dyn std::error::Error>> {
    use futures::StreamExt;
    use siumai::core::{
        LanguageCompletionReason, LanguageResponse, LanguageStreamEvent, LanguageTermination,
        ModelId, StreamTerminal, Usage,
    };
    use siumai::server::{
        encode_language_response_as_openai_chat_json, encode_language_stream_as_openai_sse,
    };
    use siumai::{CallOptions, ContentPart, LanguageModel, LanguageRequest, Message, Siumai};
    use wiremock::matchers::{body_partial_json, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    let canonical = LanguageResponse::new(
        LanguageTermination::Completed(LanguageCompletionReason::Stop),
        vec![
            ContentPart::Reasoning {
                text: "server thought".to_string(),
            },
            ContentPart::text("server answer"),
        ],
        Usage::default(),
    )?
    .with_id("chatcmpl-roundtrip")
    .with_model(ModelId::new("served-model")?);

    let json_value = encode_language_response_as_openai_chat_json(&canonical, "served-model")?;

    let stream_events = vec![
        LanguageStreamEvent::Started {
            id: Some("chatcmpl-roundtrip".to_string()),
            model: Some(ModelId::new("served-model")?),
        },
        LanguageStreamEvent::ReasoningStart {
            id: "r-0".to_string(),
        },
        LanguageStreamEvent::ReasoningDelta {
            id: "r-0".to_string(),
            delta: "server thought".to_string(),
        },
        LanguageStreamEvent::ReasoningEnd {
            id: "r-0".to_string(),
        },
        LanguageStreamEvent::TextStart {
            id: "t-0".to_string(),
        },
        LanguageStreamEvent::TextDelta {
            id: "t-0".to_string(),
            delta: "server answer".to_string(),
        },
        LanguageStreamEvent::TextEnd {
            id: "t-0".to_string(),
        },
        LanguageStreamEvent::Terminal(StreamTerminal::Completed {
            response: Box::new(canonical.clone()),
        }),
    ];
    let mut sse_body = Vec::new();
    let source =
        siumai::core::stream::established_stream(siumai::core::Cancellation::new(), move |_| {
            futures::stream::iter(stream_events.into_iter().map(Ok))
        });
    let mut sse_stream = encode_language_stream_as_openai_sse(source, "served-model");
    while let Some(chunk) = sse_stream.next().await {
        sse_body.extend_from_slice(&chunk?);
    }

    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_partial_json(serde_json::json!({"stream": false})))
        .respond_with(ResponseTemplate::new(200).set_body_json(json_value))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_partial_json(serde_json::json!({"stream": true})))
        .respond_with(ResponseTemplate::new(200).set_body_raw(sse_body, "text/event-stream"))
        .expect(1)
        .mount(&server)
        .await;

    let model = Siumai::builder()
        .openai_compatible("siumai-gateway", format!("{}/v1", server.uri()))?
        .build()?
        .language("served-model")?;
    let request = LanguageRequest::new(vec![Message::user("Hi")]);

    let decoded = model
        .generate(request.clone(), CallOptions::default())
        .await?;
    assert!(matches!(
        decoded.content(),
        [ContentPart::Reasoning { text }, ContentPart::Text { text: answer }]
            if text == "server thought" && answer == "server answer"
    ));

    let events = model
        .stream(request, CallOptions::default())
        .await?
        .collect::<Vec<_>>()
        .await;
    assert!(events.iter().any(|event| matches!(
        event,
        LanguageStreamEvent::ReasoningDelta { delta, .. } if delta == "server thought"
    )));
    assert!(matches!(
        events.last(),
        Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }))
            if matches!(
                response.content(),
                [ContentPart::Reasoning { text }, ContentPart::Text { text: answer }]
                    if text == "server thought" && answer == "server answer"
            )
    ));
    server.verify().await;
    Ok(())
}

#[tokio::test]
async fn v013_embed_many_auto_chunks_in_order_and_propagates_headers()
-> Result<(), Box<dyn std::error::Error>> {
    use std::collections::BTreeMap;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use async_trait::async_trait;
    use siumai::{
        CallOptions, EmbeddingLimits, EmbeddingModel, EmbeddingRequest, EmbeddingResponse, Model,
        ModelDescriptor, ModelFamily, ModelId, ProviderId, ResponseMetadata, Usage, embed_many,
    };

    struct ChunkedMockEmbedding {
        descriptor: ModelDescriptor,
        calls: Arc<AtomicUsize>,
    }

    impl Model for ChunkedMockEmbedding {
        fn descriptor(&self) -> &ModelDescriptor {
            &self.descriptor
        }
    }

    #[async_trait]
    impl EmbeddingModel for ChunkedMockEmbedding {
        fn limits(&self) -> EmbeddingLimits {
            EmbeddingLimits {
                max_inputs: Some(2),
                max_input_tokens: None,
            }
        }

        async fn embed(
            &self,
            request: EmbeddingRequest,
            options: CallOptions,
        ) -> Result<EmbeddingResponse, siumai::Error> {
            assert_eq!(
                options.headers(),
                &[("x-tenant".to_owned(), "acme".to_owned())]
            );
            assert!(request.inputs().len() <= 2);
            self.calls.fetch_add(1, Ordering::SeqCst);
            let embeddings = request
                .inputs()
                .iter()
                .map(|input| vec![input.len() as f32])
                .collect();
            let count = request.inputs().len() as u64;
            Ok(EmbeddingResponse {
                embeddings,
                metadata: ResponseMetadata::default(),
                usage: Usage::default()
                    .with_input_tokens(count * 10)
                    .with_total_tokens(count * 10),
                warnings: Vec::new(),
                provider: BTreeMap::new(),
            })
        }
    }

    let calls = Arc::new(AtomicUsize::new(0));
    let model = ChunkedMockEmbedding {
        descriptor: ModelDescriptor::new(
            ProviderId::new("mock")?,
            ModelId::new("embed-1")?,
            ModelFamily::Embedding,
        ),
        calls: Arc::clone(&calls),
    };

    let response = embed_many(model, ["a", "bb", "ccc", "dddd", "eeeee"])
        .max_parallel_calls(2)
        .with_header("X-Tenant", "acme")
        .await?;

    assert_eq!(calls.load(Ordering::SeqCst), 3);
    assert_eq!(
        response.embeddings,
        vec![vec![1.0], vec![2.0], vec![3.0], vec![4.0], vec![5.0]]
    );
    assert_eq!(response.usage.input_tokens_opt(), Some(50));
    assert_eq!(response.usage.total_tokens_opt(), Some(50));
    Ok(())
}

#[tokio::test]
async fn v013_generate_video_and_wait_for_video_poll_until_terminal()
-> Result<(), Box<dyn std::error::Error>> {
    use std::collections::BTreeMap;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use async_trait::async_trait;
    use siumai::{
        CallOptions, MediaData, Model, ModelDescriptor, ModelFamily, ModelId, ProviderId,
        ResponseMetadata, Usage, VideoArtifact, VideoJobId, VideoJobState, VideoJobStatus,
        VideoModel, VideoPollOptions, VideoRequest, generate_video, wait_for_video,
    };

    struct PollingMockVideo {
        descriptor: ModelDescriptor,
        polls: Arc<AtomicUsize>,
    }

    impl Model for PollingMockVideo {
        fn descriptor(&self) -> &ModelDescriptor {
            &self.descriptor
        }
    }

    #[async_trait]
    impl VideoModel for PollingMockVideo {
        async fn submit_video(
            &self,
            _request: VideoRequest,
            _options: CallOptions,
        ) -> Result<VideoJobStatus, siumai::Error> {
            Ok(VideoJobStatus {
                id: VideoJobId::new("job-1")?,
                state: VideoJobState::Queued,
                progress_percent: Some(0),
                videos: Vec::new(),
                failure_message: None,
                metadata: ResponseMetadata::default(),
                usage: Usage::default(),
                warnings: Vec::new(),
                provider: BTreeMap::new(),
            })
        }

        async fn video_status(
            &self,
            job_id: &VideoJobId,
            _options: CallOptions,
        ) -> Result<VideoJobStatus, siumai::Error> {
            let poll = self.polls.fetch_add(1, Ordering::SeqCst);
            if poll == 0 {
                Ok(VideoJobStatus {
                    id: job_id.clone(),
                    state: VideoJobState::Running,
                    progress_percent: Some(50),
                    videos: Vec::new(),
                    failure_message: None,
                    metadata: ResponseMetadata::default(),
                    usage: Usage::default(),
                    warnings: Vec::new(),
                    provider: BTreeMap::new(),
                })
            } else {
                Ok(VideoJobStatus {
                    id: job_id.clone(),
                    state: VideoJobState::Succeeded,
                    progress_percent: Some(100),
                    videos: vec![VideoArtifact {
                        media_type: "video/mp4".to_owned(),
                        data: MediaData::Url("https://example.invalid/out.mp4".to_owned()),
                        duration_seconds: Some(4),
                    }],
                    failure_message: None,
                    metadata: ResponseMetadata::default(),
                    usage: Usage::default(),
                    warnings: Vec::new(),
                    provider: BTreeMap::new(),
                })
            }
        }
    }

    let polls = Arc::new(AtomicUsize::new(0));
    let model = Arc::new(PollingMockVideo {
        descriptor: ModelDescriptor::new(
            ProviderId::new("mock")?,
            ModelId::new("video-1")?,
            ModelFamily::Video,
        ),
        polls: Arc::clone(&polls),
    });

    let poll_options = VideoPollOptions {
        poll_interval: Duration::from_millis(1),
        max_wait: Duration::from_secs(5),
        max_polls: 5,
    };
    let done = generate_video(
        Arc::clone(&model),
        VideoRequest::new("A sunset over mountains")?,
    )
    .poll_options(poll_options)
    .await?;
    assert_eq!(done.state, VideoJobState::Succeeded);
    assert_eq!(done.videos.len(), 1);
    assert_eq!(polls.load(Ordering::SeqCst), 2);

    let waited = wait_for_video(model, VideoJobId::new("job-1")?)
        .poll_options(poll_options)
        .await?;
    assert_eq!(waited.state, VideoJobState::Succeeded);
    Ok(())
}

#[cfg(feature = "transport")]
#[test]
fn v013_transport_reexports_trusted_http_client_and_request_headers() {
    let _headers = siumai::transport::RequestHeaders::new();
    assert!(
        std::any::type_name::<siumai::transport::TrustedHttpClient>()
            .ends_with("TrustedHttpClient")
    );
}
