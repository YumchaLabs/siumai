use serde_json::{Value, json};
use siumai_core::{
    CallOptions, ErrorKind, LanguageModel, LanguageRequest, Message, Model, ProviderOptions,
    ReplayDomain, ReplayDomainId,
};
#[cfg(any(
    feature = "deepseek",
    feature = "minimax",
    feature = "moonshotai",
    feature = "volcengine"
))]
use siumai_core::{ModelLifecycle, ProviderProfile};
use siumai_transport::EndpointConfig;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

const SECRET: &str = "private-provider-option-canary";

fn endpoint(server: &MockServer, suffix: &str) -> EndpointConfig {
    EndpointConfig::local_explicit(format!("{}{suffix}", server.uri())).unwrap()
}

fn replay_domain() -> ReplayDomain {
    ReplayDomain::custom(ReplayDomainId::new("cn-vendor-fixture").unwrap())
}

fn request() -> LanguageRequest {
    let mut request = LanguageRequest::new(vec![Message::user("hello")]);
    request.generation.max_output_tokens = Some(64);
    request
}

#[cfg(any(
    feature = "deepseek",
    feature = "minimax",
    feature = "moonshotai",
    feature = "volcengine"
))]
fn assert_advisory(profile: &ProviderProfile, model: &str, lifecycle: ModelLifecycle) {
    let catalog = profile.catalog().unwrap();
    let advisories: Vec<_> = catalog
        .iter()
        .filter(|entry| entry.model().as_str() == model)
        .collect();
    assert!(!advisories.is_empty(), "missing advisory for {model}");
    for advisory in advisories {
        assert_eq!(advisory.lifecycle(), &lifecycle);
        assert_eq!(
            advisory.evidence().verified_at().value().to_string(),
            "2026-12-07"
        );
    }
}

fn chat_response(model: &str) -> Value {
    json!({
        "id": "chat-fixture", "object": "chat.completion", "created": 1, "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]
    })
}

#[cfg(any(
    feature = "alibaba",
    feature = "deepseek",
    feature = "minimax",
    feature = "volcengine"
))]
fn responses_response(model: &str) -> Value {
    json!({
        "id": "resp-fixture", "object": "response", "created_at": 1,
        "model": model, "status": "completed", "output": []
    })
}

#[cfg(any(feature = "deepseek", feature = "minimax"))]
fn messages_response(model: &str) -> Value {
    json!({
        "id": "msg-fixture", "type": "message", "role": "assistant", "model": model,
        "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn",
        "usage": {"input_tokens": 2, "output_tokens": 1}
    })
}

async fn expect_post(server: &MockServer, target: &str, response: Value) {
    Mock::given(method("POST"))
        .and(path(target))
        .respond_with(ResponseTemplate::new(200).set_body_json(response))
        .expect(1)
        .mount(server)
        .await;
}

async fn bodies(server: &MockServer) -> Vec<Value> {
    server
        .received_requests()
        .await
        .unwrap()
        .iter()
        .map(|request| serde_json::from_slice(&request.body).unwrap())
        .collect()
}

#[cfg(feature = "moonshotai")]
mod moonshotai {
    use super::*;
    use siumai_core::{ModelId, ReasoningEffort, StructuredOutputSpec};
    use siumai_providers_compat::moonshotai::*;

    #[test]
    fn model_lifecycle_and_open_ids() {
        let provider = MoonshotProvider::builder(MoonshotCredential::api_key("test-key"))
            .build()
            .unwrap();
        assert_eq!(KIMI_K3_1_PRO, "kimi-k3.1-pro");
        assert_eq!(KIMI_K3_1_PRO_HIGHSPEED, "kimi-k3.1-pro-highspeed");
        for model in [KIMI_K3, KIMI_K3_1_PRO, KIMI_K3_1_PRO_HIGHSPEED] {
            assert_advisory(provider.profile(), model, ModelLifecycle::Active);
        }
        for model in [KIMI_K2_6, KIMI_K2_7_CODE, KIMI_K2_7_CODE_HIGHSPEED] {
            assert_advisory(
                provider.profile(),
                model,
                ModelLifecycle::Deprecated { replacement: None },
            );
        }
        for model in [
            KIMI_K2_5,
            "moonshot-v1-8k",
            "moonshot-v1-32k",
            "moonshot-v1-128k",
            "moonshot-v1-auto",
            "moonshot-v1-8k-vision-preview",
            "moonshot-v1-32k-vision-preview",
            "moonshot-v1-128k-vision-preview",
        ] {
            assert_advisory(
                provider.profile(),
                model,
                ModelLifecycle::Retired {
                    replacement: Some(ModelId::new(KIMI_K3).unwrap()),
                },
            );
        }
        let future = provider.language("future-kimi-model").unwrap();
        assert_eq!(future.descriptor().model().as_str(), "future-kimi-model");
    }

    #[tokio::test]
    async fn chat_projects_options_and_rejects_conflicts_before_submission() {
        let server = MockServer::start().await;
        let provider = MoonshotProvider::builder(MoonshotCredential::api_key("test-key"))
            .with_endpoint(endpoint(&server, "/v1"))
            .with_replay_domain(replay_domain())
            .build()
            .unwrap();
        let model = provider.language(KIMI_K3_1_PRO).unwrap();
        expect_post(
            &server,
            "/v1/chat/completions",
            chat_response(KIMI_K3_1_PRO),
        )
        .await;
        let options = KimiLanguageOptions::new()
            .with_reasoning_effort(KimiReasoningEffort::Max)
            .with_prompt_cache_key(SECRET)
            .with_prompt_cache_options(KimiPromptCacheOptions::implicit(Some(
                KimiPromptCacheTtl::OneHour,
            )))
            .with_prediction(KimiPrediction::Content {
                content: KimiPredictionContent::Parts(vec![KimiPredictionPart::Text {
                    text: SECRET.into(),
                }]),
            })
            .with_safety_identifier(SECRET)
            .with_strict_json_schema(false)
            .with_logprobs(true)
            .with_top_logprobs(20);
        assert!(!format!("{options:?}").contains(SECRET));
        let call = CallOptions::default()
            .with_provider_options_for(&model, &options)
            .unwrap();
        let mut request = request().with_structured_output(StructuredOutputSpec {
            name: "answer".into(),
            description: None,
            schema: json!({"type": "object"}),
            strict: true,
        });
        model.generate(request.clone(), call.clone()).await.unwrap();
        request.generation.reasoning = Some(ReasoningEffort::Low);
        assert_eq!(
            model.generate(request, call).await.unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
        let bodies = bodies(&server).await;
        assert_eq!(bodies.len(), 1);
        let body = &bodies[0];
        assert_eq!(body["model"], KIMI_K3_1_PRO);
        assert_eq!(body["reasoning_effort"], "max");
        assert_eq!(
            body["prompt_cache_options"],
            json!({"mode": "implicit", "ttl": "1h"})
        );
        assert_eq!(body["prompt_cache_key"], SECRET);
        assert_eq!(
            body["prediction"],
            json!({"type": "content", "content": [{"type": "text", "text": SECRET}]})
        );
        assert_eq!(body["safety_identifier"], SECRET);
        assert_eq!(body["response_format"]["json_schema"]["strict"], false);
        assert_eq!(body["logprobs"], true);
        assert_eq!(body["top_logprobs"], 20);
        assert!(body.get("strict_json_schema").is_none());
        assert!(ProviderOptions::typed(&options.with_thinking(KimiThinking::enabled())).is_err());
        assert!(
            ProviderOptions::typed(
                &KimiLanguageOptions::new()
                    .with_logprobs(true)
                    .with_top_logprobs(21)
            )
            .is_err()
        );
        assert!(ProviderOptions::typed(&KimiLanguageOptions::new().with_top_logprobs(1)).is_err());
    }

    #[tokio::test]
    async fn k2_6_preserved_thinking_uses_the_documented_wire_shape() {
        let server = MockServer::start().await;
        let provider = MoonshotProvider::builder(MoonshotCredential::api_key("test-key"))
            .with_endpoint(endpoint(&server, "/v1"))
            .with_replay_domain(replay_domain())
            .build()
            .unwrap();
        expect_post(&server, "/v1/chat/completions", chat_response(KIMI_K2_6)).await;
        let model = provider.language(KIMI_K2_6).unwrap();
        let options = KimiLanguageOptions::new()
            .with_thinking(KimiThinking::enabled_with_preserved_history());
        let call = CallOptions::default()
            .with_provider_options_for(&model, &options)
            .unwrap();
        model.generate(request(), call).await.unwrap();
        assert_eq!(
            bodies(&server).await[0]["thinking"],
            json!({"type":"enabled","keep":"all"})
        );
    }
}

#[cfg(feature = "deepseek")]
mod deepseek {
    use super::*;
    use siumai_core::{ContentPart, MediaData, MediaPart, MessageRole, ModelId, ReasoningEffort};
    use siumai_providers_compat::deepseek::{models::*, *};

    #[test]
    fn legacy_lifecycle_evidence_keeps_identifiers_open() {
        let provider = DeepSeekProvider::builder(DeepSeekCredential::api_key("test-key"))
            .build()
            .unwrap();
        assert_eq!(DEEPSEEK_V4_FLASH_VISION_EXP, "deepseek-v4-flash-vision-exp");
        for id in [DEEPSEEK_V4_FLASH, DEEPSEEK_V4_FLASH_VISION_EXP] {
            assert_advisory(
                provider.profile(),
                id,
                ModelLifecycle::Deprecated {
                    replacement: Some(ModelId::new(DEEPSEEK_FLASH).unwrap()),
                },
            );
        }
        for id in [DEEPSEEK_CHAT, DEEPSEEK_REASONER] {
            assert_advisory(
                provider.profile(),
                id,
                ModelLifecycle::Retired {
                    replacement: Some(ModelId::new(DEEPSEEK_FLASH).unwrap()),
                },
            );
        }
        let future = provider.responses("future-deepseek-model").unwrap();
        assert_eq!(
            future.descriptor().model().as_str(),
            "future-deepseek-model"
        );
    }

    #[tokio::test]
    async fn reasoning_fields_project_by_api_mode_and_chat_encodes_flash_images() {
        let server = MockServer::start().await;
        let provider = DeepSeekProvider::builder(DeepSeekCredential::api_key("test-key"))
            .with_endpoint(endpoint(&server, "/v1"))
            .with_replay_domain(replay_domain())
            .with_messages_endpoint(endpoint(&server, "/anthropic"))
            .with_messages_replay_domain(replay_domain())
            .build()
            .unwrap();
        expect_post(
            &server,
            "/v1/chat/completions",
            chat_response(DEEPSEEK_FLASH),
        )
        .await;
        expect_post(&server, "/v1/responses", responses_response(DEEPSEEK_FLASH)).await;
        expect_post(
            &server,
            "/anthropic/v1/messages",
            messages_response(DEEPSEEK_FLASH),
        )
        .await;

        let chat = provider.chat_completions(DEEPSEEK_FLASH).unwrap();
        let options = DeepSeekChatOptions::new()
            .with_reasoning_effort(DeepSeekReasoningEffort::None)
            .with_user_id(SECRET)
            .with_logprobs(true)
            .with_top_logprobs(4);
        assert!(!format!("{options:?}").contains(SECRET));
        let call = CallOptions::default()
            .with_provider_options_for(&chat, &options)
            .unwrap();
        let media = LanguageRequest::new(vec![Message::new(
            MessageRole::User,
            [ContentPart::Media(MediaPart {
                media_type: "image/png".into(),
                data: MediaData::Url("https://example.test/image.png".into()),
                name: None,
            })],
        )]);
        chat.generate(media, call.clone()).await.unwrap();
        let mut conflicting = request();
        conflicting.generation.reasoning = Some(ReasoningEffort::High);
        assert_eq!(
            chat.generate(conflicting, call).await.unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
        assert!(ProviderOptions::typed(&options.with_user_id("界".repeat(171))).is_err());

        let responses = provider.responses(DEEPSEEK_FLASH).unwrap();
        let options = DeepSeekResponsesOptions::new()
            .with_reasoning_effort(DeepSeekReasoningEffort::Low)
            .with_user(SECRET);
        assert!(!format!("{options:?}").contains(SECRET));
        let call = CallOptions::default()
            .with_provider_options_for(&responses, &options)
            .unwrap();
        responses.generate(request(), call).await.unwrap();

        let messages = provider.messages(DEEPSEEK_FLASH).unwrap();
        let options = DeepSeekMessagesOptions::new()
            .with_thinking(DeepSeekMessagesThinking::Adaptive)
            .with_output_effort(DeepSeekMessagesEffort::Max);
        let call = CallOptions::default()
            .with_provider_options_for(&messages, &options)
            .unwrap();
        messages.generate(request(), call).await.unwrap();

        let bodies = bodies(&server).await;
        assert_eq!(bodies.len(), 3);
        assert_eq!(bodies[0]["reasoning_effort"], "none");
        assert_eq!(bodies[0]["user_id"], SECRET);
        assert_eq!(bodies[0]["top_logprobs"], 4);
        assert_eq!(
            bodies[0]["messages"][0]["content"][0]["image_url"]["url"],
            "https://example.test/image.png"
        );
        assert_eq!(bodies[1]["reasoning"], json!({"effort": "low"}));
        assert_eq!(bodies[2]["thinking"], json!({"type": "adaptive"}));
        assert_eq!(bodies[2]["output_config"], json!({"effort": "max"}));
    }
}

#[cfg(feature = "minimax")]
mod minimax {
    use super::*;
    use siumai_core::{ImageModel, ImageRequest, ReasoningEffort};
    use siumai_providers_compat::minimax::{
        models::{image::*, video::MINIMAX_H3_MAX},
        resources::*,
        *,
    };

    fn provider(server: &MockServer) -> MinimaxProvider {
        MinimaxProvider::builder(MinimaxCredential::api_key("test-key"))
            .with_messages_endpoint(endpoint(server, "/anthropic/v1"))
            .with_openai_endpoint(endpoint(server, "/v1"))
            .with_resource_endpoint(endpoint(server, "/"))
            .with_language_replay_domain(replay_domain())
            .build()
            .unwrap()
    }

    #[test]
    fn new_models_have_evidence_and_unknown_ids_stay_open() {
        let provider = MinimaxProvider::builder(MinimaxCredential::api_key("test-key"))
            .build()
            .unwrap();
        let profiles = provider.support_manifest().profiles();
        assert_eq!(MINIMAX_M4, "MiniMax-M4");
        assert_eq!(MINIMAX_H3_MAX, "MiniMax-H3-Max");
        assert_eq!(MINIMAX_H3_IMAGE_HIGHSPEED, "MiniMax-H3-Image-Highspeed");
        assert_advisory(&profiles[0], MINIMAX_M4, ModelLifecycle::Active);
        assert_advisory(&profiles[2], MINIMAX_H3_IMAGE, ModelLifecycle::Active);
        let future = provider.chat_completions("future-minimax-model").unwrap();
        assert_eq!(future.descriptor().model().as_str(), "future-minimax-model");
    }

    #[tokio::test]
    async fn reasoning_effort_projects_through_all_three_language_modes() {
        let server = MockServer::start().await;
        let provider = provider(&server);
        expect_post(
            &server,
            "/v1/chat/completions",
            chat_response(MINIMAX_M3_1_FLASH),
        )
        .await;
        expect_post(
            &server,
            "/anthropic/v1/messages",
            messages_response(MINIMAX_M4),
        )
        .await;
        expect_post(&server, "/v1/responses", responses_response(MINIMAX_M4)).await;

        let chat = provider.chat_completions(MINIMAX_M3_1_FLASH).unwrap();
        let options = MinimaxChatCompletionsOptions::new()
            .with_reasoning_effort(MinimaxReasoningEffort::XHigh);
        let call = CallOptions::default()
            .with_provider_options_for(&chat, &options)
            .unwrap();
        chat.generate(request(), call).await.unwrap();
        assert!(ProviderOptions::typed(&options.with_thinking(MinimaxThinking::Disabled)).is_err());

        let messages = provider.messages(MINIMAX_M4).unwrap();
        let mut portable = request();
        portable.generation.reasoning = Some(ReasoningEffort::Low);
        let conflicting =
            MinimaxMessagesOptions::new().with_reasoning_effort(MinimaxReasoningEffort::High);
        let call = CallOptions::default()
            .with_provider_options_for(&messages, &conflicting)
            .unwrap();
        assert_eq!(
            messages
                .generate(portable.clone(), call)
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
        messages
            .generate(portable, CallOptions::default())
            .await
            .unwrap();

        let responses = provider.responses(MINIMAX_M4).unwrap();
        let options = MinimaxResponsesOptions::new()
            .with_reasoning_effort(MinimaxReasoningEffort::Max)
            .with_prompt_cache_key(SECRET)
            .with_metadata("private", SECRET);
        assert!(!format!("{options:?}").contains(SECRET));
        let call = CallOptions::default()
            .with_provider_options_for(&responses, &options)
            .unwrap();
        responses.generate(request(), call).await.unwrap();
        let bodies = bodies(&server).await;
        assert_eq!(bodies.len(), 3);
        assert_eq!(bodies[0]["reasoning_effort"], "xhigh");
        assert_eq!(bodies[1]["output_config"], json!({"effort": "low"}));
        assert_eq!(bodies[2]["reasoning"], json!({"effort": "max"}));
    }

    #[tokio::test]
    async fn h3_image_uses_its_own_wire_and_preserves_partial_results() {
        let server = MockServer::start().await;
        let provider = provider(&server);
        expect_post(&server, "/v1/images/generations", json!({
            "data": [
                {"url": format!("https://example.test/image.png?token={SECRET}"), "size": "2720x1536"},
                {"error": {"type": "server_error", "message": SECRET}}
            ],
            "request_id": "h3-fixture", "output_format": "png"
        })).await;
        let request = MinimaxImageRequest::new(MINIMAX_H3_IMAGE, SECRET)
            .unwrap()
            .with_aspect_ratio(MinimaxImageAspectRatio::Landscape16By9)
            .with_area(MinimaxImageArea::K2)
            .with_disable_prompt_enhanced(true)
            .with_output_format(MinimaxImageOutputFormat::Png)
            .with_output_compression(100)
            .unwrap()
            .with_count(2)
            .unwrap();
        assert!(!format!("{request:?}").contains(SECRET));
        assert_eq!(
            request
                .clone()
                .with_output_compression(101)
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
        let result = provider.images().generate(request.clone()).await.unwrap();
        assert_eq!(result.urls().len(), 1);
        assert_eq!(result.metadata().failed_count(), Some(1));
        assert_eq!(
            result.data_extra()["items"][1]["error"]["type"],
            "server_error"
        );
        assert!(!format!("{result:?}").contains(SECRET));
        let conflicting = request
            .with_dimensions(MinimaxImageDimensions::new_h3(2048, 2048).unwrap())
            .unwrap();
        assert_eq!(
            provider
                .images()
                .generate(conflicting)
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
        let bodies = bodies(&server).await;
        assert_eq!(
            bodies,
            [json!({
                "model": MINIMAX_H3_IMAGE, "prompt": SECRET, "n": 2, "response_format": "url",
                "area": "2K", "aspect_ratio": "16:9", "disable_prompt_enhanced": true,
                "output_format": "png", "output_compression": 100
            })]
        );
    }

    #[test]
    fn h3_image_counts_trailing_whitespace_toward_prompt_limit() {
        let max_prompt = "界".repeat(32_000);
        assert!(MinimaxImageRequest::new(MINIMAX_H3_IMAGE, &max_prompt).is_ok());
        for prompt in [format!("{max_prompt} "), "  \t".to_owned()] {
            let error = MinimaxImageRequest::new(MINIMAX_H3_IMAGE, prompt).unwrap_err();
            assert_eq!(error.kind(), ErrorKind::InvalidInput);
        }
    }

    #[tokio::test]
    async fn portable_image_uses_h3_dimensions_and_base64_representation() {
        let server = MockServer::start().await;
        expect_post(
            &server,
            "/v1/images/generations",
            json!({
                "data": [{"b64_json": "iVBORw0KGgo=", "size": "2720x1536"}], "output_format": "png"
            }),
        )
        .await;
        let model = provider(&server).image(MINIMAX_H3_IMAGE_HIGHSPEED).unwrap();
        let request = ImageRequest::new("hello")
            .unwrap()
            .with_size(2720, 1536)
            .unwrap()
            .with_format("image/png")
            .unwrap();
        let result = model
            .generate_image(request, CallOptions::default())
            .await
            .unwrap();
        assert_eq!(result.images[0].media_type, "image/png");
        let bodies = bodies(&server).await;
        assert_eq!(bodies[0]["response_format"], "b64_json");
        assert_eq!(bodies[0]["output_format"], "png");
        assert_eq!(bodies[0]["size"], "2720x1536");
    }
}

#[cfg(feature = "alibaba")]
mod alibaba {
    use super::*;
    use siumai_core::{MessagePart, MessageRole};
    use siumai_providers_compat::alibaba::{models::*, *};

    #[test]
    fn qwen_model_constants_and_open_ids_remain_callable() {
        let workspace = AlibabaWorkspaceEndpoint::public_origin(
            "https://workspace-id.ap-southeast-1.maas.aliyuncs.com",
        )
        .unwrap();
        let provider = AlibabaProvider::builder(AlibabaCredential::api_key("test-key"))
            .with_language_workspace(&workspace)
            .with_replay_domain(replay_domain())
            .build()
            .unwrap();
        let profile = &provider.support_manifest().profiles()[0];
        assert!(profile.generic_claims().is_some());
        assert_eq!(QWEN4_MAX, "qwen4-max");
        assert_eq!(QWEN3_7_MAX, "qwen3.7-max");
        assert_eq!(QWEN3_MAX, "qwen3-max");
        assert_eq!(QWEN_PLUS, "qwen-plus");
        assert_eq!(QWEN_FLASH, "qwen-flash");
        assert!(CURRENT_LANGUAGE.contains(&QWEN4_MAX));
        let future = provider.chat_completions("future-qwen-model").unwrap();
        assert_eq!(future.descriptor().model().as_str(), "future-qwen-model");
        let future_responses = provider.responses("future-qwen-model").unwrap();
        assert_eq!(
            future_responses.descriptor().model().as_str(),
            "future-qwen-model"
        );
    }

    #[tokio::test]
    async fn qwen4_cache_reasoning_and_search_are_encoded_with_bounds() {
        let server = MockServer::start().await;
        let provider = AlibabaProvider::builder(AlibabaCredential::api_key("test-key"))
            .with_language_endpoint(endpoint(&server, "/v1"))
            .with_replay_domain(replay_domain())
            .build()
            .unwrap();
        expect_post(&server, "/v1/chat/completions", chat_response(QWEN4_MAX)).await;
        let model = provider.chat_completions(QWEN4_MAX).unwrap();
        let options = AlibabaChatOptions::new()
            .with_reasoning_effort(AlibabaReasoningEffort::XHigh)
            .with_enable_search(true)
            .with_search_options(AlibabaSearchOptions::default().with_forced_search(true))
            .with_prompt_cache_options(
                AlibabaPromptCacheOptions::new(AlibabaPromptCacheMode::Explicit)
                    .with_ttl(AlibabaPromptCacheTtl::OneHour),
            );
        let content = MessagePart::text("cached prefix")
            .with_provider_annotation(&AlibabaContentCache::new())
            .unwrap();
        let mut request = request();
        request.messages = vec![Message::new(MessageRole::User, [content])];
        let call = CallOptions::default()
            .with_provider_options_for(&model, &options)
            .unwrap();
        model.generate(request.clone(), call).await.unwrap();
        assert!(ProviderOptions::typed(&options.with_thinking_budget(4096)).is_err());
        let oversized = AlibabaChatOptions::new().with_thinking_budget(262_145);
        let call = CallOptions::default()
            .with_provider_options_for(&model, &oversized)
            .unwrap();
        assert_eq!(
            model.generate(request, call).await.unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
        let bodies = bodies(&server).await;
        assert_eq!(bodies.len(), 1);
        assert_eq!(bodies[0]["reasoning_effort"], "xhigh");
        assert_eq!(
            bodies[0]["prompt_cache_options"],
            json!({"mode": "explicit", "ttl": "1h"})
        );
        assert_eq!(
            bodies[0]["messages"][0]["content"][0]["prompt_cache_breakpoint"],
            json!({"mode": "explicit"})
        );
        assert_eq!(bodies[0]["enable_search"], true);
        assert_eq!(bodies[0]["search_options"], json!({"forced_search": true}));
    }

    #[tokio::test]
    async fn responses_preserves_explicit_cache_breakpoints() {
        let server = MockServer::start().await;
        let provider = AlibabaProvider::builder(AlibabaCredential::api_key("test-key"))
            .with_language_endpoint(endpoint(&server, "/v1"))
            .with_replay_domain(replay_domain())
            .build()
            .unwrap();
        expect_post(&server, "/v1/responses", responses_response(QWEN4_MAX)).await;
        let model = provider.responses(QWEN4_MAX).unwrap();
        let options = AlibabaResponsesOptions::new().with_prompt_cache_options(
            AlibabaPromptCacheOptions::new(AlibabaPromptCacheMode::Explicit)
                .with_ttl(AlibabaPromptCacheTtl::OneHour),
        );
        let private_options = options
            .clone()
            .with_previous_response_id(SECRET)
            .with_native_tool(AlibabaResponsesTool::file_search(SECRET));
        assert!(!format!("{private_options:?}").contains(SECRET));
        let content = MessagePart::text("cached prefix")
            .with_provider_annotation(&AlibabaContentCache::new())
            .unwrap();
        let mut request = request();
        request.messages = vec![Message::new(MessageRole::User, [content])];
        let call = CallOptions::default()
            .with_provider_options_for(&model, &options)
            .unwrap();
        model.generate(request, call).await.unwrap();
        let bodies = bodies(&server).await;
        assert_eq!(bodies.len(), 1);
        assert_eq!(
            bodies[0]["prompt_cache_options"],
            json!({"mode": "explicit", "ttl": "1h"})
        );
        assert_eq!(
            bodies[0]["input"][0]["content"][0]["prompt_cache_breakpoint"],
            json!({"mode": "explicit"})
        );
    }
}

#[cfg(feature = "volcengine")]
mod volcengine {
    use super::*;
    use siumai_core::{ModelId, ReasoningEffort};
    use siumai_providers_compat::volcengine::{models::*, *};

    #[test]
    fn ark_lifecycle_evidence_and_open_ids() {
        let provider = VolcengineProvider::builder(VolcengineCredential::api_key("test-key"))
            .build()
            .unwrap();
        assert_eq!(DOUBAO_SEED_2_1_PRO_260915, "doubao-seed-2-1-pro-260915");
        assert_eq!(DOUBAO_SEED_2_1_LITE_260915, "doubao-seed-2-1-lite-260915");
        assert_advisory(
            provider.profile(),
            DOUBAO_SEED_2_1_PRO_260915,
            ModelLifecycle::Active,
        );
        assert_advisory(
            provider.profile(),
            DOUBAO_SEED_2_0_PRO_260215,
            ModelLifecycle::Deprecated {
                replacement: Some(ModelId::new(DOUBAO_SEED_2_1_LITE_260915).unwrap()),
            },
        );
        let future = provider.responses("ep-future-doubao").unwrap();
        assert_eq!(future.descriptor().model().as_str(), "ep-future-doubao");
    }

    #[tokio::test]
    async fn ark_chat_and_responses_use_distinct_reasoning_fields() {
        let server = MockServer::start().await;
        let provider = VolcengineProvider::builder(VolcengineCredential::api_key("test-key"))
            .with_endpoint(endpoint(&server, "/api/v3"))
            .with_replay_domain(replay_domain())
            .build()
            .unwrap();
        expect_post(
            &server,
            "/api/v3/chat/completions",
            chat_response(DOUBAO_SEED_2_1_PRO_260915),
        )
        .await;
        expect_post(
            &server,
            "/api/v3/responses",
            responses_response("ep-future-doubao"),
        )
        .await;
        let chat = provider
            .chat_completions(DOUBAO_SEED_2_1_PRO_260915)
            .unwrap();
        let options = ArkChatOptions::new().with_reasoning_effort(ArkReasoningEffort::Medium);
        let call = CallOptions::default()
            .with_provider_options_for(&chat, &options)
            .unwrap();
        chat.generate(request(), call.clone()).await.unwrap();
        let mut request_with_effort = request();
        request_with_effort.generation.reasoning = Some(ReasoningEffort::High);
        assert_eq!(
            chat.generate(request_with_effort, call)
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
        assert!(ProviderOptions::typed(&options.with_thinking(ArkThinking::disabled())).is_err());

        let responses = provider.responses("ep-future-doubao").unwrap();
        let options = ArkResponsesOptions::new()
            .with_thinking(ArkThinking::enabled())
            .with_reasoning_effort(ArkReasoningEffort::Low)
            .with_previous_response_id(SECRET);
        assert!(!format!("{options:?}").contains(SECRET));
        let call = CallOptions::default()
            .with_provider_options_for(&responses, &options)
            .unwrap();
        responses.generate(request(), call).await.unwrap();
        let bodies = bodies(&server).await;
        assert_eq!(bodies.len(), 2);
        assert_eq!(bodies[0]["reasoning_effort"], "medium");
        assert_eq!(bodies[0]["max_completion_tokens"], 64);
        assert_eq!(bodies[1]["model"], "ep-future-doubao");
        assert_eq!(bodies[1]["reasoning"], json!({"effort": "low"}));
        assert_eq!(bodies[1]["thinking"], json!({"type": "enabled"}));
        assert!(bodies[1].get("reasoning_effort").is_none());
    }
}
