use serde_json::{Value, json};
use siumai_core::{CallOptions, LanguageRequest, Message};
use wiremock::matchers::{header, method, path};
use wiremock::{Mock, MockBuilder, MockServer, ResponseTemplate};

const KEY: &str = "offline-preset-key";

fn request() -> LanguageRequest {
    LanguageRequest::new(vec![Message::user("hello")])
}

fn post(target: &str, auth_header: &str, auth_value: &str) -> MockBuilder {
    Mock::given(method("POST"))
        .and(path(target))
        .and(header(auth_header, auth_value))
}

#[cfg(any(feature = "openrouter", feature = "mistral", feature = "perplexity"))]
fn chat_response() -> Value {
    json!({
        "id": "chat-fixture",
        "model": "future-model",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "Hello"},
            "finish_reason": "stop"
        }]
    })
}

#[cfg(any(feature = "azure-openai", feature = "mistral"))]
fn assert_form_field(body: &str, name: &str, value: &str) {
    assert!(
        body.contains(&format!("name=\"{name}\"\r\n\r\n{value}\r\n")),
        "missing multipart field {name}"
    );
}

#[cfg(feature = "openrouter")]
mod openrouter {
    use futures_util::StreamExt;
    use siumai_core::{
        ErrorKind, LanguageModel, LanguageStreamEvent, ModelFamily, ReasoningEffort,
        StreamTerminal, TypedProviderOptions,
    };
    use siumai_providers_compat::{
        OpenAiCompatibleLanguageModel, OpenRouterDataCollection, OpenRouterMaxPrice,
        OpenRouterOptions, OpenRouterProvider, OpenRouterProviderPreferences,
        OpenRouterProviderSort, OpenRouterQuantization, OpenRouterReasoningConfig,
        OpenRouterSortBy, OpenRouterSortPartition,
    };
    use wiremock::matchers::body_json;

    use super::*;

    fn model(server: &MockServer) -> OpenAiCompatibleLanguageModel {
        OpenRouterProvider::builder()
            .with_api_key(KEY)
            .with_base_url(format!("{}/api/v1", server.uri()))
            .build()
            .unwrap()
            .language_model("future-model")
            .unwrap()
    }

    #[tokio::test]
    async fn routing_and_reasoning_options_map_to_the_openrouter_request() {
        let server = MockServer::start().await;
        post(
            "/api/v1/chat/completions",
            "authorization",
            &format!("Bearer {KEY}"),
        )
        .and(body_json(json!({
            "model": "future-model",
            "models": ["future-model", "vendor/backup-model"],
            "route": "fallback",
            "messages": [{"role": "user", "content": "hello"}],
            "provider": {
                "order": ["provider-a/turbo", "provider-b"],
                "allow_fallbacks": false,
                "require_parameters": true,
                "data_collection": "deny",
                "only": ["provider-a", "provider-b"],
                "ignore": ["provider-c"],
                "quantizations": ["fp8", "int4"],
                "sort": {"by": "exacto", "partition": "model"},
                "max_price": {"prompt": "1.25", "completion": "2.5", "image": "0.1", "request": "0.05", "audio": "0.2"}
            },
            "plugins": [{"id": "context-compression"}],
            "reasoning": {"effort": "high", "exclude": true, "enabled": true},
            "usage": {"include": true},
            "user": "fixture-user-canary",
            "stream": false
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(chat_response()))
        .expect(1)
        .mount(&server)
        .await;
        let model = model(&server);
        let options = OpenRouterOptions {
            provider: Some(OpenRouterProviderPreferences {
                order: vec!["provider-a/turbo".into(), "provider-b".into()],
                allow_fallbacks: Some(false),
                require_parameters: Some(true),
                data_collection: Some(OpenRouterDataCollection::Deny),
                only: vec!["provider-a".into(), "provider-b".into()],
                ignore: vec!["provider-c".into()],
                quantizations: vec![OpenRouterQuantization::Fp8, OpenRouterQuantization::Int4],
                sort: Some(OpenRouterProviderSort::Partitioned {
                    by: OpenRouterSortBy::Exacto,
                    partition: Some(OpenRouterSortPartition::Model),
                }),
                max_price: Some(OpenRouterMaxPrice {
                    prompt: Some(1.25),
                    completion: Some(2.5),
                    image: Some(0.1),
                    request: Some(0.05),
                    audio: Some(0.2),
                }),
            }),
            transforms: vec!["middle-out".into()],
            models: vec!["vendor/backup-model".into()],
            route: Some("fallback".into()),
            reasoning: Some(OpenRouterReasoningConfig {
                effort: Some(ReasoningEffort::High),
                exclude: Some(true),
                enabled: Some(true),
                ..Default::default()
            }),
            include_usage: Some(true),
            user: Some("fixture-user-canary".into()),
        };
        assert!(!format!("{options:?} {:?}", options.provider).contains("fixture-user-canary"));
        let call = CallOptions::default()
            .with_provider_options_for(&model, &options)
            .unwrap();
        let response = model
            .generate(request().with_reasoning(ReasoningEffort::Low), call)
            .await
            .unwrap();
        assert_eq!(response.output_text().as_deref(), Some("Hello"));
    }

    #[tokio::test]
    async fn stream_strips_plugins_when_tools_are_disabled_and_keeps_usage_option() {
        let server = MockServer::start().await;
        post("/api/v1/chat/completions", "authorization", &format!("Bearer {KEY}"))
            .and(body_json(json!({
                "model": "future-model",
                "messages": [{"role": "user", "content": "hello"}],
                "models": ["future-model", "vendor/future-backup"],
                "reasoning": {"max_tokens": 128},
                "usage": {"include": false},
                "stream": true
            })))
            .respond_with(ResponseTemplate::new(200).set_body_raw(
                concat!(
                    "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hello\"},\"finish_reason\":\"stop\"}]}\n\n",
                    "data: [DONE]\n\n"
                ),
                "text/event-stream",
            )).expect(1).mount(&server).await;
        let model = model(&server);
        let options = OpenRouterOptions {
            transforms: vec!["middle-out".into()],
            models: vec!["vendor/future-backup".into()],
            reasoning: Some(OpenRouterReasoningConfig {
                max_tokens: Some(128),
                ..Default::default()
            }),
            include_usage: Some(false),
            ..Default::default()
        };
        let call = CallOptions::default()
            .with_tools_disabled(true)
            .with_provider_options_for(&model, &options)
            .unwrap();
        let events = model
            .stream(request(), call)
            .await
            .unwrap()
            .collect::<Vec<_>>()
            .await;
        assert!(
            matches!(events.last(), Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response })) if response.output_text().as_deref() == Some("Hello"))
        );
        assert_eq!(
            events
                .iter()
                .filter(|event| event.terminal().is_some())
                .count(),
            1
        );
    }

    #[tokio::test]
    async fn invalid_routing_and_protected_fields_fail_before_http() {
        #[derive(serde::Serialize)]
        struct InvalidRouterOptions {
            provider: Value,
        }
        impl TypedProviderOptions for InvalidRouterOptions {
            const NAMESPACE: &'static str = "openrouter";
            const MODEL_FAMILY: ModelFamily = ModelFamily::Language;
        }

        let server = MockServer::start().await;
        let model = model(&server);
        let fallbacks = OpenRouterOptions {
            models: vec!["vendor/backup:online".into()],
            ..Default::default()
        };
        let invalid_calls = [
            CallOptions::default()
                .with_tools_disabled(true)
                .with_provider_options_for(&model, &fallbacks)
                .unwrap(),
            CallOptions::default()
                .with_tools_disabled(true)
                .with_raw_provider_options_for(
                    &model,
                    json!({"models": ["future-model", "@preset/tools"]}),
                )
                .unwrap(),
            CallOptions::default()
                .with_raw_provider_options_for(&model, json!({"models": ["different-model"]}))
                .unwrap(),
            CallOptions::default()
                .with_provider_options_for(
                    &model,
                    &InvalidRouterOptions {
                        provider: json!({"authorization": "forbidden"}),
                    },
                )
                .unwrap(),
            CallOptions::default()
                .with_raw_provider_options_for(&model, json!({ "model": "different-model" }))
                .unwrap(),
            CallOptions::default()
                .with_raw_provider_options_for(
                    &model,
                    json!({ "api_key": "forbidden", "endpoint": "https://other.example" }),
                )
                .unwrap(),
        ];
        for call in invalid_calls {
            let error = model.generate(request(), call).await.unwrap_err();
            assert_eq!(error.kind(), ErrorKind::InvalidInput);
        }
        let invalid_price = OpenRouterOptions {
            provider: Some(OpenRouterProviderPreferences {
                max_price: Some(OpenRouterMaxPrice {
                    prompt: Some(f64::INFINITY),
                    ..Default::default()
                }),
                ..Default::default()
            }),
            ..Default::default()
        };
        assert!(
            CallOptions::default()
                .with_provider_options_for(&model, &invalid_price)
                .is_err()
        );
        let invalid_reasoning = OpenRouterOptions {
            reasoning: Some(OpenRouterReasoningConfig {
                effort: Some(ReasoningEffort::Low),
                max_tokens: Some(1),
                ..Default::default()
            }),
            ..Default::default()
        };
        assert!(
            CallOptions::default()
                .with_provider_options_for(&model, &invalid_reasoning)
                .is_err()
        );
        assert!(server.received_requests().await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn validates_the_final_fallback_list_and_routing_budget() {
        let server = MockServer::start().await;
        let model = model(&server);
        let too_many_fallbacks = OpenRouterOptions {
            models: (1..=16).map(|index| format!("fallback-{index}")).collect(),
            ..Default::default()
        };
        let mut raw_too_many = vec!["future-model".to_owned()];
        raw_too_many.extend((1..=16).map(|index| format!("fallback-{index}")));
        let invalid = [
            CallOptions::default()
                .with_provider_options_for(&model, &too_many_fallbacks)
                .unwrap(),
            CallOptions::default()
                .with_raw_provider_options_for(&model, json!({"models": raw_too_many}))
                .unwrap(),
            CallOptions::default()
                .with_raw_provider_options_for(&model, json!({"models":["future-model",5]}))
                .unwrap(),
            CallOptions::default()
                .with_raw_provider_options_for(&model, json!({"user":"x".repeat(257)}))
                .unwrap(),
            CallOptions::default()
                .with_raw_provider_options_for(
                    &model,
                    json!({"provider":{
                        "order": vec!["x".repeat(200); 50], "ignore": vec!["y".repeat(200); 50]
                    }}),
                )
                .unwrap(),
        ];
        for call in invalid {
            assert_eq!(
                model.generate(request(), call).await.unwrap_err().kind(),
                ErrorKind::InvalidInput
            );
        }
        for options in [
            OpenRouterOptions {
                user: Some("x".repeat(257)),
                ..Default::default()
            },
            OpenRouterOptions {
                provider: Some(OpenRouterProviderPreferences {
                    order: vec!["x".repeat(257)],
                    ..Default::default()
                }),
                ..Default::default()
            },
            OpenRouterOptions {
                provider: Some(OpenRouterProviderPreferences {
                    quantizations: vec![OpenRouterQuantization::Fp16; 13],
                    ..Default::default()
                }),
                ..Default::default()
            },
            OpenRouterOptions {
                provider: Some(OpenRouterProviderPreferences {
                    only: vec!["x".into(); 129],
                    ..Default::default()
                }),
                ..Default::default()
            },
            OpenRouterOptions {
                provider: Some(OpenRouterProviderPreferences {
                    order: vec!["x".repeat(200); 50],
                    ignore: vec!["y".repeat(200); 50],
                    ..Default::default()
                }),
                ..Default::default()
            },
        ] {
            assert!(
                CallOptions::default()
                    .with_provider_options_for(&model, &options)
                    .is_err()
            );
        }
        assert!(server.received_requests().await.unwrap().is_empty());
        post(
            "/api/v1/chat/completions",
            "authorization",
            &format!("Bearer {KEY}"),
        )
        .and(body_json(
            json!({"model":"future-model","models":["future-model","one","two"],
                "messages":[{"role":"user","content":"hello"}],"stream":false}),
        ))
        .respond_with(ResponseTemplate::new(200).set_body_json(chat_response()))
        .expect(3)
        .mount(&server)
        .await;
        for models in [
            vec!["one".into(), "two".into()],
            vec!["one".into(), "future-model".into(), "two".into()],
        ] {
            let typed = OpenRouterOptions {
                models,
                ..Default::default()
            };
            let call = CallOptions::default()
                .with_provider_options_for(&model, &typed)
                .unwrap();
            model.generate(request(), call).await.unwrap();
        }
        let raw = CallOptions::default()
            .with_raw_provider_options_for(&model, json!({"models":["future-model","one","two"]}))
            .unwrap();
        model.generate(request(), raw).await.unwrap();
    }
}

#[cfg(feature = "azure-openai")]
mod azure {
    use futures_util::StreamExt;
    use siumai_core::{
        EmbeddingModel, EmbeddingRequest, ErrorKind, ImageModel, ImageRequest, LanguageModel,
        LanguageStreamEvent, MediaData, Model, ModelFamily, ModelId, ModelLookupError, SpeechModel,
        SpeechRequest, StreamTerminal, StructuredOutputSchemaRules, TranscriptionModel,
        TranscriptionRequest,
    };
    use siumai_providers_compat::{AzureOpenAiProvider, OpenAiCompatibleApiMode};
    use wiremock::matchers::{body_json, body_partial_json};

    use super::*;

    fn provider(server: &MockServer, suffix: &str) -> AzureOpenAiProvider {
        AzureOpenAiProvider::builder()
            .with_endpoint(format!("{}{suffix}", server.uri()))
            .with_api_key(KEY)
            .build()
            .unwrap()
    }

    #[test]
    fn azure_profile_explicitly_applies_strict_schema_rules_to_both_language_modes() {
        let provider = AzureOpenAiProvider::builder()
            .with_endpoint("https://fixture.openai.azure.com")
            .with_api_key(KEY)
            .build()
            .unwrap();
        for mode in [
            OpenAiCompatibleApiMode::ChatCompletions,
            OpenAiCompatibleApiMode::Responses,
        ] {
            let model = provider.language_model_with_mode(mode, "fixture").unwrap();
            assert_eq!(
                model.structured_output_schema_rules(),
                StructuredOutputSchemaRules::strict_object(),
            );
        }
    }

    #[tokio::test]
    async fn responses_uses_the_resource_path_and_registry_keeps_chat_as_default() {
        let server = MockServer::start().await;
        let response = json!({
            "id": "resp-fixture", "created_at": 1785811200, "model": "chat-deployment",
            "status": "completed",
            "output": [{
                "id": "msg-fixture", "type": "message", "role": "assistant", "status": "completed",
                "content": [{ "type": "output_text", "text": "from responses", "annotations": [] }]
            }],
            "usage": {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5}
        });
        post("/openai/v1/responses", "api-key", KEY)
            .and(body_partial_json(
                json!({"model": "chat-deployment", "stream": false}),
            ))
            .respond_with(ResponseTemplate::new(200).set_body_json(&response))
            .expect(1)
            .mount(&server)
            .await;
        post("/openai/v1/responses", "api-key", KEY)
            .and(body_partial_json(json!({"model": "chat-deployment", "stream": true})))
            .respond_with(ResponseTemplate::new(200).set_body_raw(
                format!("data: {}\n\n", json!({ "type": "response.completed", "sequence_number": 0, "response": response })),
                "text/event-stream",
            )).expect(1).mount(&server).await;
        let resource = provider(&server, "");
        let mode = OpenAiCompatibleApiMode::Responses;
        let model = resource
            .language_model_with_mode(mode, "chat-deployment")
            .unwrap();
        assert_eq!(model.api_mode(), mode);
        let output = model
            .generate(request(), CallOptions::default())
            .await
            .unwrap();
        assert_eq!(output.output_text().as_deref(), Some("from responses"));
        let events = model
            .stream(request(), CallOptions::default())
            .await
            .unwrap()
            .collect::<Vec<_>>()
            .await;
        assert!(
            matches!(events.last(), Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response })) if response.output_text().as_deref() == Some("from responses"))
        );
        assert_eq!(
            events
                .iter()
                .filter(|event| event.terminal().is_some())
                .count(),
            1
        );

        let legacy = provider(&server, "/openai/deployments/chat-deployment");
        let error = legacy
            .language_model_with_mode(mode, "chat-deployment")
            .unwrap_err();
        assert!(
            matches!(error, ModelLookupError::Construction { source } if source.kind() == ErrorKind::Unsupported)
        );
        assert!(matches!(
            legacy.speech_model("chat-deployment"),
            Err(ModelLookupError::UnsupportedFamily {
                family: ModelFamily::Speech,
                ..
            })
        ));
        assert!(
            !legacy
                .registration()
                .families()
                .any(|family| family == ModelFamily::Speech)
        );
        let registration = resource.registration();
        assert_eq!(registration.families().count(), 5);
        assert_eq!(
            registration
                .api_mode(ModelFamily::Language)
                .unwrap()
                .as_str(),
            "chat-completions"
        );
        let id = ModelId::new("chat-deployment").unwrap();
        let chat = resource.language_model(id.to_string()).unwrap();
        assert_eq!(chat.api_mode(), OpenAiCompatibleApiMode::ChatCompletions);
        assert_eq!(
            registration.language_model(id).unwrap().descriptor(),
            chat.descriptor()
        );
        let requests = server.received_requests().await.unwrap();
        assert_eq!(requests.len(), 2);
        for request in requests {
            let body: Value = serde_json::from_slice(&request.body).unwrap();
            assert!(body["input"].is_array());
            assert!(body.get("messages").is_none());
            assert!(!request.headers.contains_key("authorization"));
        }
    }

    #[tokio::test]
    async fn media_and_embeddings_use_azure_auth_and_deployment_addressing() {
        let server = MockServer::start().await;
        for (suffix, prefix, query) in [
            ("/openai/v1", "/openai/v1", None),
            (
                "/openai/deployments/future%2Dmodel?api-version=2025-04-01-preview",
                "/openai/deployments/future%2Dmodel",
                Some("api-version=2025-04-01-preview"),
            ),
        ] {
            server.reset().await;
            let legacy = query.is_some();
            let mut image = json!({"prompt": "lighthouse", "size": "1024x1024", "n": 1});
            let mut speech = json!({"input": "hello", "voice": "alloy", "response_format": "wav", "speed": 1.25});
            if !legacy {
                image["model"] = json!("future-model");
                speech["model"] = json!("future-model");
            }
            post(&format!("{prefix}/images/generations"), "api-key", KEY)
                .and(body_json(image))
                .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                    "created": 1785811200,
                    "data": [{"b64_json": "aW1hZ2U="}],
                    "usage": {"input_tokens": 2, "output_tokens": 3, "total_tokens": 5}
                })))
                .expect(1)
                .mount(&server)
                .await;
            post(&format!("{prefix}/audio/speech"), "api-key", KEY)
                .and(header("accept", "audio/*"))
                .and(body_json(speech))
                .respond_with(
                    ResponseTemplate::new(200)
                        .set_body_raw(b"WAV fixture".to_vec(), "audio/wav")
                        .insert_header("x-request-id", "speech-fixture"),
                )
                .expect(1)
                .mount(&server)
                .await;
            post(&format!("{prefix}/audio/transcriptions"), "api-key", KEY)
                .respond_with(ResponseTemplate::new(200).set_body_json(json!({"text": "hello"})))
                .expect(1)
                .mount(&server)
                .await;
            post(&format!("{prefix}/embeddings"), "api-key", KEY)
                .and(body_partial_json(json!({ "input": ["hello"], "dimensions": 2, "encoding_format": "float", "model": "future-model" })))
                .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                    "data": [{"index": 0, "embedding": [0.0, 1.0]}],
                    "usage": {"prompt_tokens": 1, "total_tokens": 1}
                }))).expect(1).mount(&server).await;

            let provider = provider(&server, suffix);
            let registration = provider.registration();
            let id = ModelId::new("future-model").unwrap();
            let model = provider.image_model(id.to_string()).unwrap();
            assert_eq!(
                model.descriptor(),
                registration.image_model(id.clone()).unwrap().descriptor()
            );
            let output = model
                .generate_image(
                    ImageRequest::new("lighthouse")
                        .unwrap()
                        .with_size(1024, 1024)
                        .unwrap(),
                    CallOptions::default(),
                )
                .await
                .unwrap();
            assert!(
                matches!(&output.images[0].data, MediaData::Bytes(bytes) if bytes.as_ref() == b"image")
            );
            let model = provider.speech_model(id.to_string()).unwrap();
            assert_eq!(
                model.descriptor(),
                registration.speech_model(id.clone()).unwrap().descriptor()
            );
            let output = model
                .synthesize(
                    SpeechRequest::new("hello")
                        .unwrap()
                        .with_voice("alloy")
                        .unwrap()
                        .with_format("wav")
                        .unwrap()
                        .with_speed(1.25)
                        .unwrap(),
                    CallOptions::default(),
                )
                .await
                .unwrap();
            assert_eq!(output.audio.as_ref(), b"WAV fixture");
            assert_eq!(output.media_type, "audio/wav");
            assert_eq!(
                output.metadata.request_id.as_deref(),
                Some("speech-fixture")
            );
            let model = provider.transcription_model(id.to_string()).unwrap();
            assert_eq!(
                model.descriptor(),
                registration
                    .transcription_model(id.clone())
                    .unwrap()
                    .descriptor()
            );
            let output = model
                .transcribe(
                    TranscriptionRequest::new(b"audio fixture".to_vec(), "audio/wav")
                        .unwrap()
                        .with_language("en")
                        .unwrap()
                        .with_prompt("Wavelength")
                        .unwrap(),
                    CallOptions::default(),
                )
                .await
                .unwrap();
            assert_eq!(output.text, "hello");
            assert_eq!(output.usage, siumai_core::Usage::default());
            let output = registration
                .embedding_model(id)
                .unwrap()
                .embed(
                    EmbeddingRequest::single("hello")
                        .unwrap()
                        .with_dimensions(2)
                        .unwrap(),
                    CallOptions::default(),
                )
                .await
                .unwrap();
            assert_eq!(output.first(), Some([0.0, 1.0].as_slice()));

            let requests = server.received_requests().await.unwrap();
            assert_eq!(requests.len(), 4);
            for request in &requests {
                assert_eq!(request.url.query(), query);
                assert!(!request.headers.contains_key("authorization"));
            }
            let transcribe = &requests[2];
            assert!(
                transcribe.headers["content-type"]
                    .to_str()
                    .unwrap()
                    .starts_with("multipart/form-data; boundary=")
            );
            let body = std::str::from_utf8(&transcribe.body).unwrap();
            assert!(body.contains("name=\"file\"; filename=\"audio.wav\""));
            assert!(body.contains("audio fixture"));
            assert_form_field(body, "language", "en");
            assert_form_field(body, "prompt", "Wavelength");
            assert_form_field(body, "response_format", "json");
            if legacy {
                assert!(!body.contains("name=\"model\""));
                assert!(provider.image_model("other").is_err());
                assert!(provider.speech_model("other").is_err());
                assert!(provider.transcription_model("other").is_err());
            } else {
                assert_form_field(body, "model", "future-model");
            }
        }
    }

    #[tokio::test]
    async fn invalid_speech_and_oversized_multipart_fail_before_http() {
        use siumai_transport::{ProviderHttpTransportSettings, TransportLimits};

        let server = MockServer::start().await;
        let provider = AzureOpenAiProvider::builder()
            .with_api_key(KEY)
            .with_endpoint(server.uri())
            .with_http_transport_settings(
                ProviderHttpTransportSettings::default()
                    .with_limits(TransportLimits {
                        max_request_bytes: 128,
                        ..TransportLimits::default()
                    })
                    .unwrap(),
            )
            .build()
            .unwrap();
        let speech = provider.speech_model("future-model").unwrap();
        for request in [
            SpeechRequest::new("hello").unwrap(),
            SpeechRequest::new("hello")
                .unwrap()
                .with_voice("alloy")
                .unwrap()
                .with_speed(5.0)
                .unwrap(),
        ] {
            assert_eq!(
                speech
                    .synthesize(request, CallOptions::default())
                    .await
                    .unwrap_err()
                    .kind(),
                ErrorKind::InvalidInput
            );
        }
        let transcription = provider.transcription_model("future-model").unwrap();
        let error = transcription
            .transcribe(
                TranscriptionRequest::new(vec![0; 129], "audio/wav").unwrap(),
                CallOptions::default(),
            )
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::LimitExceeded);
        assert!(server.received_requests().await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn speech_requires_audio_or_an_unspecified_binary_content_type() {
        let server = MockServer::start().await;
        let model = provider(&server, "").speech_model("future-model").unwrap();
        for (content_type, expected) in [
            ("application/json", None),
            ("text/html", None),
            ("application/octet-stream", Some("audio/mpeg")),
            ("Audio/Wav; codec=pcm", Some("audio/wav")),
        ] {
            post("/openai/v1/audio/speech", "api-key", KEY)
                .respond_with(
                    ResponseTemplate::new(200).set_body_raw(b"fixture".to_vec(), content_type),
                )
                .expect(1)
                .mount(&server)
                .await;
            let response = model
                .synthesize(
                    SpeechRequest::new("hello")
                        .unwrap()
                        .with_voice("alloy")
                        .unwrap(),
                    CallOptions::default(),
                )
                .await;
            if let Some(expected) = expected {
                assert_eq!(response.unwrap().media_type, expected);
            } else {
                assert_eq!(response.unwrap_err().kind(), ErrorKind::Protocol);
            }
            server.verify().await;
            server.reset().await;
        }
    }
}

#[cfg(feature = "mistral")]
mod mistral {
    use siumai_core::{
        EmbeddingModel, EmbeddingRequest, ErrorKind, LanguageModel, Model, ModelFamily, ModelId,
        ReasoningEffort, StructuredOutputSpec, TranscriptionModel, TranscriptionRequest, Usage,
    };
    use siumai_providers_compat::{
        MistralEmbeddingDtype, MistralEmbeddingOptions, MistralOptions, MistralPromptMode,
        MistralProvider, MistralTranscriptionOptions,
    };
    use wiremock::matchers::body_json;

    use super::*;

    fn provider(server: &MockServer) -> MistralProvider {
        MistralProvider::builder()
            .with_api_key(KEY)
            .with_base_url(format!("{}/v1", server.uri()))
            .build()
            .unwrap()
    }

    #[tokio::test]
    async fn chat_options_use_mistral_fields_and_nested_schema_strictness() {
        let server = MockServer::start().await;
        let schema = json!({"type": "object", "additionalProperties": false});
        post(
            "/v1/chat/completions",
            "authorization",
            &format!("Bearer {KEY}"),
        )
        .and(body_json(json!({
            "model": "future-model",
            "messages": [{"role": "user", "content": "hello"}],
            "safe_prompt": true,
            "parallel_tool_calls": false,
            "reasoning_effort": "high",
            "prompt_mode": "reasoning",
            "random_seed": 17,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "result", "description": null, "schema": schema, "strict": true}
            },
            "stream": false
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(chat_response()))
        .expect(1)
        .mount(&server)
        .await;

        let provider = provider(&server);
        assert_eq!(
            provider.registration().families().collect::<Vec<_>>(),
            [
                ModelFamily::Language,
                ModelFamily::Embedding,
                ModelFamily::Transcription,
            ]
        );
        let model = provider.language_model("future-model").unwrap();
        let options = MistralOptions {
            safe_prompt: Some(true),
            parallel_tool_calls: Some(false),
            strict_json_schema: Some(true),
            reasoning_effort: Some(ReasoningEffort::High),
            prompt_mode: Some(MistralPromptMode::Reasoning),
            ..Default::default()
        };
        let call = CallOptions::default()
            .with_provider_options_for(&model, &options)
            .unwrap();
        let request = request()
            .with_seed(17)
            .with_reasoning(ReasoningEffort::Low)
            .with_structured_output(StructuredOutputSpec {
                name: "result".to_owned(),
                description: None,
                schema,
                strict: false,
            });
        let output = model.generate(request, call).await.unwrap();
        assert_eq!(output.output_text().as_deref(), Some("Hello"));
    }

    #[tokio::test]
    async fn chat_rejects_unsupported_and_protected_options_before_http() {
        let server = MockServer::start().await;
        let model = provider(&server).language_model("future-model").unwrap();
        for options in [
            MistralOptions {
                document_image_limit: Some(2),
                ..Default::default()
            },
            MistralOptions {
                document_page_limit: Some(2),
                ..Default::default()
            },
        ] {
            assert!(
                CallOptions::default()
                    .with_provider_options_for(&model, &options)
                    .is_err()
            );
        }
        let strict = MistralOptions {
            strict_json_schema: Some(true),
            ..Default::default()
        };
        let calls = [
            CallOptions::default()
                .with_provider_options_for(&model, &strict)
                .unwrap(),
            CallOptions::default()
                .with_raw_provider_options_for(&model, json!({"stream": true}))
                .unwrap(),
        ];
        for call in calls {
            assert_eq!(
                model.generate(request(), call).await.unwrap_err().kind(),
                ErrorKind::InvalidInput
            );
        }
        assert!(server.received_requests().await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn embeddings_use_output_dimension_and_keep_input_order() {
        let server = MockServer::start().await;
        post("/v1/embeddings", "authorization", &format!("Bearer {KEY}"))
            .and(body_json(json!({
                "model": "future-embed", "input": ["first", "second"],
                "output_dimension": 2, "output_dtype": "int8"
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "embed-fixture", "model": "resolved-embed",
                "data": [{"index": 1, "embedding": [0, 127]}, {"index": 0, "embedding": [-128, 4]}],
                "usage": {"prompt_tokens": 4, "total_tokens": 4}
            })).insert_header("x-request-id", "embed-request"))
            .expect(1).mount(&server).await;

        let provider = provider(&server);
        let model = provider.embedding_model("future-embed").unwrap();
        let routed = provider
            .registration()
            .embedding_model(ModelId::new("future-embed").unwrap())
            .unwrap();
        assert_eq!(model.descriptor(), routed.descriptor());
        let options = MistralEmbeddingOptions {
            output_dtype: Some(MistralEmbeddingDtype::Int8),
        };
        let call = CallOptions::default()
            .with_provider_options_for(&model, &options)
            .unwrap();
        let input = EmbeddingRequest::new(["first", "second"])
            .unwrap()
            .with_dimensions(2)
            .unwrap();
        let output = routed.embed(input, call).await.unwrap();
        assert_eq!(output.embeddings, [vec![-128.0, 4.0], vec![0.0, 127.0]]);
        assert_eq!(
            output.metadata.response_id.as_deref(),
            Some("embed-fixture")
        );
        assert_eq!(output.metadata.request_id.as_deref(), Some("embed-request"));
        assert_eq!(output.metadata.model.unwrap().as_str(), "resolved-embed");
        assert_eq!(output.usage.input_tokens_opt(), Some(4));
        assert_eq!(output.usage.output_tokens_opt(), None);
    }

    #[tokio::test]
    async fn packed_embeddings_decode_signed_offset_and_unsigned_bytes() {
        let server = MockServer::start().await;
        let model = provider(&server).embedding_model("future-embed").unwrap();
        let input = EmbeddingRequest::single("text").unwrap();
        for (dtype, wire_dtype, packed) in [
            (MistralEmbeddingDtype::Binary, "binary", [-64, -128]),
            (MistralEmbeddingDtype::Ubinary, "ubinary", [64, 0]),
        ] {
            let options = MistralEmbeddingOptions {
                output_dtype: Some(dtype),
            };
            let call = CallOptions::default()
                .with_provider_options_for(&model, &options)
                .unwrap();
            assert_eq!(
                model
                    .embed(input.clone(), call.clone())
                    .await
                    .unwrap_err()
                    .kind(),
                ErrorKind::InvalidInput
            );

            post("/v1/embeddings", "authorization", &format!("Bearer {KEY}"))
                .and(body_json(json!({
                    "model": "future-embed", "input": ["text"], "output_dtype": wire_dtype, "output_dimension": 9
                })))
                .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                    "data": [{"index": 0, "embedding": packed}]
                }))).expect(1).mount(&server).await;
            let output = model
                .embed(input.clone().with_dimensions(9).unwrap(), call)
                .await
                .unwrap();
            let expected = [-1.0, 1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0];
            assert_eq!(output.first(), Some(expected.as_slice()));
            assert_eq!(output.usage, Usage::default());
        }
        assert_eq!(server.received_requests().await.unwrap().len(), 2);
    }

    #[tokio::test]
    async fn quantized_embeddings_require_exact_in_range_json_integers() {
        let server = MockServer::start().await;
        let model = provider(&server).embedding_model("future-embed").unwrap();
        for (dtype, number) in [
            (MistralEmbeddingDtype::Int8, "127.000001"),
            (MistralEmbeddingDtype::Int8, "127.0"),
            (MistralEmbeddingDtype::Int8, "128"),
            (MistralEmbeddingDtype::Binary, "-129"),
            (MistralEmbeddingDtype::Uint8, "-1"),
            (MistralEmbeddingDtype::Ubinary, "256"),
        ] {
            post("/v1/embeddings", "authorization", &format!("Bearer {KEY}"))
                .respond_with(ResponseTemplate::new(200).set_body_raw(
                    format!(r#"{{"data":[{{"index":0,"embedding":[{number}]}}]}}"#),
                    "application/json",
                ))
                .expect(1)
                .mount(&server)
                .await;
            let call = CallOptions::default()
                .with_provider_options_for(
                    &model,
                    &MistralEmbeddingOptions {
                        output_dtype: Some(dtype),
                    },
                )
                .unwrap();
            let request = EmbeddingRequest::single("text")
                .unwrap()
                .with_dimensions(1)
                .unwrap();
            assert_eq!(
                model.embed(request, call).await.unwrap_err().kind(),
                ErrorKind::ProtocolViolation,
                "{dtype:?} {number}"
            );
            server.verify().await;
            server.reset().await;
        }
    }

    #[tokio::test]
    async fn multipart_transcription_error_preserves_param_and_retry_after() {
        let server = MockServer::start().await;
        post(
            "/v1/audio/transcriptions",
            "authorization",
            &format!("Bearer {KEY}"),
        )
        .respond_with(
            ResponseTemplate::new(429)
                .insert_header("retry-after", "Wed, 21 Oct 2015 07:28:00 GMT")
                .set_body_json(json!({"error": {
                    "code": "rate_limit_exceeded",
                    "type": "rate_limit_error",
                    "param": "file"
                }})),
        )
        .expect(1)
        .mount(&server)
        .await;
        let model = provider(&server)
            .transcription_model("future-voxtral")
            .unwrap();
        let input = TranscriptionRequest::new(b"fixture".to_vec(), "audio/wav").unwrap();
        let error = model
            .transcribe(input, CallOptions::default().without_retry())
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::RateLimited);
        let diagnostics = error.diagnostics().unwrap();
        assert_eq!(diagnostics.provider_param(), Some("file"));
        assert_eq!(diagnostics.provider_type(), Some("rate_limit_error"));
        assert_eq!(diagnostics.provider_code(), Some("rate_limit_exceeded"));
        assert_eq!(diagnostics.retry_after(), Some(std::time::Duration::ZERO));
    }

    #[tokio::test]
    async fn transcription_accepts_explicit_language_and_preserves_mime_parameters() {
        let server = MockServer::start().await;
        post(
            "/v1/audio/transcriptions",
            "authorization",
            &format!("Bearer {KEY}"),
        )
        .respond_with(
            ResponseTemplate::new(200).set_body_json(json!({"text":"hello","language":"en"})),
        )
        .expect(1)
        .mount(&server)
        .await;
        let model = provider(&server)
            .transcription_model("future-voxtral")
            .unwrap();
        let input = TranscriptionRequest::new(
            b"fixture".to_vec(),
            "audio/webm;codecs=opus;profile=CaseSensitive",
        )
        .unwrap()
        .with_language("en")
        .unwrap();
        let response = model
            .transcribe(input, CallOptions::default())
            .await
            .unwrap();
        assert_eq!(response.language.as_deref(), Some("en"));
        let requests = server.received_requests().await.unwrap();
        let body = std::str::from_utf8(&requests[0].body).unwrap();
        assert!(body.contains("name=\"file\"; filename=\"audio.webm\""));
        assert!(body.contains("audio/webm;codecs=opus;profile=CaseSensitive"));
        assert_form_field(body, "language", "en");
        assert!(!body.contains("name=\"timestamp_granularities\""));
    }

    #[tokio::test]
    async fn transcription_rejects_explicit_language_with_timestamps_before_upload() {
        let server = MockServer::start().await;
        let model = provider(&server)
            .transcription_model("future-voxtral")
            .unwrap();
        let call = CallOptions::default()
            .with_provider_options_for(
                &model,
                &MistralTranscriptionOptions {
                    segment_timestamps: Some(true),
                },
            )
            .unwrap();
        let input = TranscriptionRequest::new(b"fixture".to_vec(), "audio/mpeg")
            .unwrap()
            .with_language("en")
            .unwrap();
        let error = model.transcribe(input, call).await.unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
        assert!(server.received_requests().await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn transcription_uploads_audio_and_decodes_timed_segments() {
        let server = MockServer::start().await;
        post(
            "/v1/audio/transcriptions",
            "authorization",
            &format!("Bearer {KEY}"),
        )
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(json!({
                    "text": "Hello, Northwind", "model": "resolved-voxtral", "language": "en",
                    "segments": [
                        {"text": "Hello,", "start": 0.0, "end": 0.75, "speaker_id": "speaker_1"},
                        {"text": " Northwind", "start": null, "end": null}
                    ],
                    "usage": {"prompt_audio_seconds": 2, "total_tokens": 24}
                }))
                .insert_header("x-request-id", "audio-request"),
        )
        .expect(1)
        .mount(&server)
        .await;
        let provider = provider(&server);
        let model = provider.transcription_model("future-voxtral").unwrap();
        let registered = provider
            .registration()
            .transcription_model(ModelId::new("future-voxtral").unwrap())
            .unwrap();
        assert_eq!(model.descriptor(), registered.descriptor());
        let call = CallOptions::default()
            .with_provider_options_for(
                &model,
                &MistralTranscriptionOptions {
                    segment_timestamps: Some(true),
                },
            )
            .unwrap();
        let input = TranscriptionRequest::new(b"transcription fixture".to_vec(), "audio/mpeg")
            .unwrap()
            .with_prompt("Northwind")
            .unwrap();
        let output = model.transcribe(input, call).await.unwrap();
        assert_eq!(output.text, "Hello, Northwind");
        assert_eq!(output.language.as_deref(), Some("en"));
        assert_eq!(output.segments.len(), 1);
        assert_eq!(output.segments[0].end_seconds, 0.75);
        assert_eq!(output.provider["segments"][0]["speaker_id"], "speaker_1");
        assert_eq!(output.provider["segments"][1]["text"], " Northwind");
        assert_eq!(output.provider["prompt_audio_seconds"].as_f64(), Some(2.0));
        assert_eq!(output.usage.total_tokens_opt(), Some(24));
        assert_eq!(output.metadata.request_id.as_deref(), Some("audio-request"));
        assert_eq!(output.metadata.model.unwrap().as_str(), "resolved-voxtral");

        let requests = server.received_requests().await.unwrap();
        let upload = &requests[0];
        assert!(
            upload.headers["content-type"]
                .to_str()
                .unwrap()
                .starts_with("multipart/form-data; boundary=")
        );
        let body = std::str::from_utf8(&upload.body).unwrap();
        assert!(body.contains("name=\"file\"; filename=\"audio.mp3\""));
        assert!(body.contains("transcription fixture"));
        assert_form_field(body, "model", "future-voxtral");
        assert!(!body.contains("name=\"language\""));
        assert_form_field(body, "context_bias", "Northwind");
        assert_form_field(body, "timestamp_granularities", "segment");
    }
}

#[cfg(feature = "perplexity")]
mod perplexity {
    use futures_util::StreamExt;
    use siumai_core::{
        ContentPart, ErrorKind, LanguageModel, LanguageResponse, LanguageStreamEvent,
        ReasoningEffort, StreamTerminal,
    };
    use siumai_providers_compat::{
        OpenAiCompatibleLanguageModel, PerplexityOptions, PerplexityProvider,
        PerplexitySearchContextSize, PerplexitySearchMode, PerplexitySearchRecency,
        PerplexityUserLocation, PerplexityWebSearchOptions,
    };
    use wiremock::matchers::body_json;

    use super::*;

    const SOURCE: &str = "https://example.org/papers/fixture";

    fn model(server: &MockServer) -> OpenAiCompatibleLanguageModel {
        PerplexityProvider::builder()
            .with_api_key(KEY)
            .with_base_url(server.uri())
            .build()
            .unwrap()
            .sonar("future-model")
            .unwrap()
    }

    fn assert_citations(response: &LanguageResponse) {
        assert_eq!(response.model().unwrap().as_str(), "future-model");
        assert_eq!(response.output_text().as_deref(), Some("Hello [1]"));
        let [ContentPart::Text { .. }, ContentPart::Citation(citation)] = response.content() else {
            panic!("expected text followed by a Sonar citation");
        };
        assert_eq!(citation.source_id, "1");
        assert_eq!(citation.url.as_deref(), Some(SOURCE));
        assert_eq!(citation.title.as_deref(), Some("Fixture paper"));
        assert_eq!(
            response.provider_metadata()["perplexity"]["citations"],
            json!([SOURCE])
        );
        assert_eq!(
            response.provider_metadata()["perplexity"]["search_results"][0]["snippet"],
            "A source excerpt"
        );
        assert_eq!(
            response.provider_metadata()["openai"]["citations"],
            json!([SOURCE])
        );
    }

    fn search_results() -> Value {
        json!([{"url": SOURCE, "title": "Fixture paper", "snippet": "A source excerpt"}])
    }

    #[tokio::test]
    async fn sonar_filters_and_location_map_to_the_request_and_sources_to_citations() {
        let server = MockServer::start().await;
        let mut completion = chat_response();
        completion["choices"][0]["message"]["content"] = json!("Hello [1]");
        completion["citations"] = json!([SOURCE]);
        completion["search_results"] = search_results();
        post("/v1/sonar", "authorization", &format!("Bearer {KEY}"))
            .and(body_json(json!({
                "model": "future-model",
                "messages": [{"role": "user", "content": "hello"}],
                "stream": false,
                "search_mode": "academic",
                "search_domain_filter": ["example.org", "https://example.net/papers"],
                "search_after_date_filter": "1/15/2026",
                "search_before_date_filter": "12/5/2026",
                "return_images": true,
                "return_related_questions": true,
                "reasoning_effort": "medium",
                "disable_search": false,
                "web_search_options": {"search_context_size": "high", "user_location": {
                    "country": "US", "region": "New York", "city": "fixture-city", "latitude": 40.0, "longitude": -74.0
                }}
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(completion)).expect(1).mount(&server).await;

        let model = model(&server);
        assert!(!model.supports_tool_suppression());
        let options = PerplexityOptions {
            search_mode: Some(PerplexitySearchMode::Academic),
            search_domain_filter: vec![
                "example.org".to_owned(),
                "https://example.net/papers".to_owned(),
            ],
            search_after_date_filter: Some("1/15/2026".to_owned()),
            search_before_date_filter: Some("12/5/2026".to_owned()),
            return_images: Some(true),
            return_related_questions: Some(true),
            reasoning_effort: Some(ReasoningEffort::Medium),
            disable_search: Some(false),
            web_search_options: Some(PerplexityWebSearchOptions {
                search_context_size: Some(PerplexitySearchContextSize::High),
                user_location: Some(PerplexityUserLocation {
                    country: Some("US".to_owned()),
                    region: Some("New York".to_owned()),
                    city: Some("fixture-city".to_owned()),
                    latitude: Some(40.0),
                    longitude: Some(-74.0),
                }),
            }),
            ..Default::default()
        };
        assert!(!format!("{options:?} {:?}", options.web_search_options).contains("fixture-city"));
        let call = CallOptions::default()
            .with_provider_options_for(&model, &options)
            .unwrap();
        let response = model
            .generate(request().with_reasoning(ReasoningEffort::Low), call)
            .await
            .unwrap();
        assert_eq!(response.id(), Some("chat-fixture"));
        assert_citations(&response);
    }

    #[tokio::test]
    async fn sonar_stream_preserves_citations_and_search_results_in_the_terminal_response() {
        let server = MockServer::start().await;
        let first = json!({
            "id": "sonar-stream", "model": "future-model", "citations": [SOURCE],
            "choices": [{"index": 0, "delta": {"content": "Hello"}, "finish_reason": null}]
        });
        let last = json!({
            "id": "sonar-stream", "model": "future-model", "search_results": search_results(),
            "choices": [{"index": 0, "delta": {"content": " [1]"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
        });
        post("/v1/sonar", "authorization", &format!("Bearer {KEY}"))
            .and(body_json(json!({
                "model": "future-model", "messages": [{"role": "user", "content": "hello"}],
                "stream": true, "search_recency_filter": "week"
            })))
            .respond_with(ResponseTemplate::new(200).set_body_raw(
                format!("data: {first}\n\ndata: {last}\n\ndata: [DONE]\n\n"),
                "text/event-stream",
            ))
            .expect(1)
            .mount(&server)
            .await;
        let model = model(&server);
        let options = PerplexityOptions {
            search_recency_filter: Some(PerplexitySearchRecency::Week),
            ..Default::default()
        };
        let call = CallOptions::default()
            .with_provider_options_for(&model, &options)
            .unwrap();
        let events = model
            .stream(request(), call)
            .await
            .unwrap()
            .collect::<Vec<_>>()
            .await;
        assert_eq!(
            events
                .iter()
                .filter(|event| event.terminal().is_some())
                .count(),
            1
        );
        assert!(events.iter().any(|event| matches!(
            event,
            LanguageStreamEvent::Citation(citation) if citation.url.as_deref() == Some(SOURCE)
        )));
        let Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response })) =
            events.last()
        else {
            panic!("expected a completed Sonar stream");
        };
        assert_eq!(response.id(), Some("sonar-stream"));
        assert_eq!(response.usage().total_tokens_opt(), Some(5));
        assert_citations(response);
    }

    #[tokio::test]
    async fn sonar_citation_validation_is_shared_by_buffered_and_terminal_responses() {
        let server = MockServer::start().await;
        let model = model(&server);
        let assert_sanitized = |response: &LanguageResponse| {
            let [ContentPart::Text { .. }, ContentPart::Citation(citation)] = response.content()
            else {
                panic!("expected one citation")
            };
            assert_eq!(citation.source_id, "2");
            assert_eq!(citation.url.as_deref(), Some(SOURCE));
            assert!(citation.title.is_none());
            assert_eq!(
                response.provider_metadata()["perplexity"]["search_results"][0]["title"],
                "A\nB"
            );
        };
        for (urls, title, expected) in [
            (json!([null, SOURCE]), "A\nB".to_owned(), None),
            (
                json!(vec![SOURCE; 64]),
                "x".repeat(3000),
                Some(ErrorKind::ResponseLimit),
            ),
            (
                json!(vec![SOURCE; 129]),
                String::new(),
                Some(ErrorKind::ResponseLimit),
            ),
            (
                json!([SOURCE]),
                "x".repeat(4097),
                Some(ErrorKind::ResponseLimit),
            ),
            (
                json!([format!("{SOURCE}/{}", "x".repeat(2048))]),
                String::new(),
                Some(ErrorKind::ResponseLimit),
            ),
            (
                json!(["ftp://example.org/file"]),
                String::new(),
                Some(ErrorKind::Protocol),
            ),
            (
                json!(["https://user:pass@example.org/file"]),
                String::new(),
                Some(ErrorKind::Protocol),
            ),
            (
                json!(["https://@example.org/file"]),
                String::new(),
                Some(ErrorKind::Protocol),
            ),
            (
                json!(["https:///file"]),
                String::new(),
                Some(ErrorKind::Protocol),
            ),
        ] {
            let results = json!([{"url":SOURCE,"title":title}]);
            let mut completion = chat_response();
            completion["citations"] = urls.clone();
            completion["search_results"] = results.clone();
            let chunk = json!({"model":"future-model","citations":urls,"search_results":results,
                "choices":[{"index":0,"delta":{"content":"Hello"},"finish_reason":"stop"}]});
            let auth = format!("Bearer {KEY}");
            post("/v1/sonar", "authorization", &auth)
                .and(wiremock::matchers::body_partial_json(
                    json!({"stream":false}),
                ))
                .respond_with(ResponseTemplate::new(200).set_body_json(completion))
                .expect(1)
                .mount(&server)
                .await;
            post("/v1/sonar", "authorization", &auth)
                .and(wiremock::matchers::body_partial_json(
                    json!({"stream":true}),
                ))
                .respond_with(ResponseTemplate::new(200).set_body_raw(
                    format!("data: {chunk}\n\ndata: [DONE]\n\n"),
                    "text/event-stream",
                ))
                .expect(1)
                .mount(&server)
                .await;
            let buffered = model.generate(request(), CallOptions::default()).await;
            let events = model
                .stream(request(), CallOptions::default())
                .await
                .unwrap()
                .collect::<Vec<_>>()
                .await;
            assert_eq!(
                events
                    .iter()
                    .filter(|event| event.terminal().is_some())
                    .count(),
                1
            );
            if let Some(kind) = expected {
                assert_eq!(buffered.unwrap_err().kind(), kind);
                assert!(
                    matches!(events.last(), Some(LanguageStreamEvent::Terminal(StreamTerminal::Failed { error, .. })) if error.kind() == kind),
                    "{events:?}"
                );
            } else {
                assert_sanitized(&buffered.unwrap());
                let Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response })) =
                    events.last()
                else {
                    panic!("expected a completed Sonar stream")
                };
                assert_sanitized(response);
            }
            server.verify().await;
            server.reset().await;
        }
    }

    #[tokio::test]
    async fn sonar_validates_filters_and_exposes_explicit_search_disable() {
        let server = MockServer::start().await;
        let model = model(&server);
        for options in [
            PerplexityOptions {
                search_after_date_filter: Some("02/29/2026".to_owned()),
                ..Default::default()
            },
            PerplexityOptions {
                search_after_date_filter: Some("12/1/2026".to_owned()),
                search_before_date_filter: Some("1/5/2026".to_owned()),
                ..Default::default()
            },
            PerplexityOptions {
                search_recency_filter: Some(PerplexitySearchRecency::Hour),
                search_after_date_filter: Some("1/5/2026".to_owned()),
                ..Default::default()
            },
            PerplexityOptions {
                search_domain_filter: vec!["example.org".to_owned(), "-example.net".to_owned()],
                ..Default::default()
            },
            PerplexityOptions {
                reasoning_effort: Some(ReasoningEffort::Max),
                ..Default::default()
            },
            PerplexityOptions {
                web_search_options: Some(PerplexityWebSearchOptions {
                    user_location: Some(PerplexityUserLocation {
                        latitude: Some(f64::NAN),
                        longitude: Some(1.0),
                        country: Some("US".to_owned()),
                        ..Default::default()
                    }),
                    ..Default::default()
                }),
                ..Default::default()
            },
        ] {
            assert!(
                CallOptions::default()
                    .with_provider_options_for(&model, &options)
                    .is_err()
            );
        }
        assert_eq!(
            model
                .generate(request(), CallOptions::default().with_tools_disabled(true))
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::Unsupported
        );
        let raw = CallOptions::default()
            .with_raw_provider_options_for(&model, json!({"messages": []}))
            .unwrap();
        assert_eq!(
            model.generate(request(), raw).await.unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
        assert!(server.received_requests().await.unwrap().is_empty());

        post("/v1/sonar", "authorization", &format!("Bearer {KEY}"))
            .and(body_json(json!({
                "model": "future-model", "messages": [{"role": "user", "content": "hello"}],
                "stream": false, "disable_search": true
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(chat_response()))
            .expect(1)
            .mount(&server)
            .await;
        let options = PerplexityOptions {
            disable_search: Some(true),
            ..Default::default()
        };
        let call = CallOptions::default()
            .with_provider_options_for(&model, &options)
            .unwrap();
        let response = model.generate(request(), call).await.unwrap();
        assert!(!response.provider_metadata().contains_key("perplexity"));
    }
}
