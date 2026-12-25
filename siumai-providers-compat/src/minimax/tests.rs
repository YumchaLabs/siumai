use futures_util::StreamExt;
use serde::Serialize;
use serde_json::{Value, json};
use siumai_core::{
    ApiModeId, ApiStability, CallOptions, ContentPart, ErrorKind, ImageModel, ImageRequest,
    LanguageModel, LanguageRequest, LanguageStreamEvent, MediaData, MediaPart, Message,
    MessagePart, MessageRole, Model, ModelFamily, ModelId, Provider, ReplayDomain, ReplayDomainId,
    StreamTerminal, ToolOutcome, ToolResult, ToolSpec, TypedProviderOptions,
};
use siumai_transport::{
    EndpointConfig, OfficialOrigin, ProviderHttpTransportSettings, TransportLimits,
};
use std::time::Duration;
use wiremock::matchers::{body_string_contains, header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

use crate::minimax::{
    MINIMAX_M2_7, MINIMAX_M3, MINIMAX_M3_1_FLASH, MINIMAX_REPLAY_AUDIENCE,
    MinimaxChatCompletionsOptions, MinimaxContentCache, MinimaxCredential, MinimaxLanguageApi,
    MinimaxMessageCache, MinimaxMessagesOptions, MinimaxProvider, MinimaxReasoningEffort,
    MinimaxResponsesOptions, MinimaxServiceTier, MinimaxThinking, MinimaxToolCache,
};

fn request(parts: impl IntoIterator<Item = ContentPart>) -> LanguageRequest {
    let mut request = LanguageRequest::new(vec![Message::new(MessageRole::User, parts)]);
    request.generation.max_output_tokens = Some(64);
    request
}

fn text_request(text: &str) -> LanguageRequest {
    request([ContentPart::Text {
        text: text.to_string(),
    }])
}

fn provider(server: &MockServer, credential: MinimaxCredential) -> MinimaxProvider {
    MinimaxProvider::builder(credential)
        .with_messages_endpoint(
            EndpointConfig::local_explicit(format!("{}/anthropic/v1/", server.uri()))
                .expect("messages endpoint"),
        )
        .with_openai_endpoint(
            EndpointConfig::local_explicit(format!("{}/v1/", server.uri()))
                .expect("openai endpoint"),
        )
        .with_resource_endpoint(
            EndpointConfig::local_explicit(format!("{}/", server.uri()))
                .expect("resource endpoint"),
        )
        .with_language_replay_domain(ReplayDomain::custom(
            ReplayDomainId::new("minimax-test-relay").expect("replay domain"),
        ))
        .build()
        .expect("provider")
}

fn messages_response(model: &str) -> Value {
    json!({
        "id": "msg-minimax",
        "type": "message",
        "role": "assistant",
        "content": [{"type": "text", "text": "ok"}],
        "model": model,
        "stop_reason": "end_turn",
        "stop_sequence": null,
        "usage": {"input_tokens": 4, "output_tokens": 2}
    })
}

fn chat_response(model: &str) -> Value {
    json!({
        "id": "chatcmpl-minimax",
        "object": "chat.completion",
        "created": 1_785_811_200_i64,
        "model": model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "ok"},
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6}
    })
}

fn chat_reasoning_response(model: &str) -> Value {
    json!({
        "id": "chatcmpl-minimax-reasoning",
        "object": "chat.completion",
        "created": 1_785_811_200_i64,
        "model": model,
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": "ok",
                "reasoning_content": "inspect the next step",
                "reasoning_details": [{
                    "type": "reasoning.text",
                    "id": "reasoning-text-1",
                    "format": "MiniMax-response-v1",
                    "index": 0,
                    "text": "inspect the next step"
                }]
            },
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6}
    })
}

fn responses_response(model: &str) -> Value {
    json!({
        "id": "resp-minimax",
        "object": "response",
        "created_at": 1_785_811_200_i64,
        "model": model,
        "status": "completed",
        "output": [{
            "id": "msg-minimax",
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "ok", "annotations": []}]
        }],
        "usage": {
            "input_tokens": 4,
            "input_tokens_details": {"cached_tokens": 1},
            "output_tokens": 2,
            "output_tokens_details": {"reasoning_tokens": 1},
            "total_tokens": 6
        },
        "error": null,
        "incomplete_details": null,
        "reasoning": null
    })
}

#[derive(Serialize)]
struct ForgedMinimaxMessagesOptions {
    task_budget: Value,
}

impl TypedProviderOptions for ForgedMinimaxMessagesOptions {
    const NAMESPACE: &'static str = "minimax";
    const MODEL_FAMILY: ModelFamily = ModelFamily::Language;
    const API_MODE: Option<&'static str> = Some("messages");
}

#[test]
fn provider_identity_modes_and_credentials_are_rust_first() {
    let credential = MinimaxCredential::api_key("canary-secret");
    let debug = format!("{credential:?}");
    assert!(!debug.contains("canary-secret"));
    assert!(debug.contains("REDACTED"));

    let provider = MinimaxProvider::builder(MinimaxCredential::api_key("test-key"))
        .build()
        .expect("provider");
    assert_eq!(provider.provider_id().as_str(), "minimax");
    assert_eq!(
        provider
            .registration()
            .api_mode(ModelFamily::Language)
            .map(ApiModeId::as_str),
        Some("messages")
    );
    assert_eq!(
        provider
            .chat_completions_registration()
            .api_mode(ModelFamily::Language)
            .map(ApiModeId::as_str),
        Some("chat-completions")
    );
    assert_eq!(
        provider
            .responses_registration()
            .api_mode(ModelFamily::Language)
            .map(ApiModeId::as_str),
        Some("responses")
    );
    assert_eq!(
        provider
            .registration()
            .api_mode(ModelFamily::Image)
            .map(ApiModeId::as_str),
        Some("image-generation")
    );
    assert_eq!(
        provider
            .registration()
            .api_mode(ModelFamily::Speech)
            .map(ApiModeId::as_str),
        Some("speech-http")
    );
    for registration in [
        provider.messages_registration(),
        provider.chat_completions_registration(),
        provider.responses_registration(),
    ] {
        assert_eq!(
            registration
                .api_mode(ModelFamily::Image)
                .map(ApiModeId::as_str),
            Some("image-generation")
        );
        assert_eq!(
            registration
                .api_mode(ModelFamily::Speech)
                .map(ApiModeId::as_str),
            Some("speech-http")
        );
    }
    assert_eq!(
        provider
            .language("future-model")
            .expect("future model")
            .api(),
        MinimaxLanguageApi::Messages
    );
    let manifest = provider.support_manifest();
    assert_eq!(manifest.profiles().len(), 4);
    assert_eq!(manifest.native_claims().len(), 12);
    assert!(manifest.native_claims().iter().any(|claim| {
        claim
            .scope()
            .binding()
            .surface_id()
            .is_some_and(|surface| surface.as_str() == "video-tasks")
            && claim.stability() == ApiStability::Experimental
    }));
    let messages = provider.language(MINIMAX_M3).expect("Messages model");
    let chat = provider
        .chat_completions(MINIMAX_M3)
        .expect("Chat Completions model");
    let messages_domain = messages
        .descriptor()
        .scope()
        .replay_domain()
        .expect("official Messages replay domain");
    let chat_domain = chat
        .descriptor()
        .scope()
        .replay_domain()
        .expect("official OpenAI replay domain");
    assert!(messages_domain.audience().is_official());
    assert!(chat_domain.audience().is_official());
    assert_eq!(
        messages_domain.audience().id().as_str(),
        MINIMAX_REPLAY_AUDIENCE
    );
    assert_eq!(
        chat_domain.audience().id().as_str(),
        MINIMAX_REPLAY_AUDIENCE
    );
    assert!(
        !messages
            .descriptor()
            .scope()
            .shares_replay_domain(chat.descriptor().scope())
    );
}

#[test]
fn current_model_advisories_have_december_evidence_and_preserve_open_ids() {
    assert_eq!(MINIMAX_M3_1_FLASH, "MiniMax-M3.1-Flash");
    assert!(crate::minimax::models::ALL_LANGUAGE.contains(&MINIMAX_M3_1_FLASH));
    let provider = MinimaxProvider::builder(MinimaxCredential::api_key("test-key"))
        .build()
        .expect("provider");
    for id in [
        crate::minimax::MINIMAX_M4,
        MINIMAX_M3_1_FLASH,
        MINIMAX_M3,
        "future-minimax-model",
    ] {
        for api in [
            MinimaxLanguageApi::Messages,
            MinimaxLanguageApi::ChatCompletions,
            MinimaxLanguageApi::Responses,
        ] {
            let model = provider.language_for(api, id).expect("open model ID");
            assert_eq!(model.descriptor().model().as_str(), id);
            assert_eq!(model.api(), api);
        }
    }

    let flash = ModelId::new(MINIMAX_M3_1_FLASH).unwrap();
    let previous = ModelId::new(MINIMAX_M3).unwrap();
    let mut language_scopes = 0;
    for profile in provider.support_manifest().profiles() {
        for claim in profile.verified_claims().expect("verified claims") {
            if claim.scope().family() != ModelFamily::Language {
                continue;
            }
            language_scopes += 1;
            let catalog = profile.catalog().expect("verified catalog");
            let advisory = catalog
                .get(claim.scope(), &flash)
                .expect("M3.1 Flash advisory");
            assert_eq!(
                advisory.evidence().verified_at().value().to_string(),
                "2026-12-07"
            );
            assert_eq!(advisory.evidence().source(), claim.evidence().source());
            assert_eq!(
                claim.evidence().verified_at().value().to_string(),
                "2026-12-07"
            );
            assert_eq!(
                catalog
                    .get(claim.scope(), &previous)
                    .expect("retained M3 advisory")
                    .evidence(),
                advisory.evidence()
            );
        }
    }
    assert_eq!(language_scopes, 3);
}

#[tokio::test]
async fn m3_1_flash_id_reaches_all_three_existing_wire_formats_unchanged() {
    let server = MockServer::start().await;
    let provider = provider(&server, MinimaxCredential::api_key("test-key"));
    for (api, target, response) in [
        (
            MinimaxLanguageApi::Messages,
            "/anthropic/v1/messages",
            messages_response("MiniMax-M3.1-Flash"),
        ),
        (
            MinimaxLanguageApi::ChatCompletions,
            "/v1/chat/completions",
            chat_response("MiniMax-M3.1-Flash"),
        ),
        (
            MinimaxLanguageApi::Responses,
            "/v1/responses",
            responses_response("MiniMax-M3.1-Flash"),
        ),
    ] {
        Mock::given(method("POST"))
            .and(path(target))
            .respond_with(ResponseTemplate::new(200).set_body_json(response))
            .expect(1)
            .mount(&server)
            .await;
        let response = provider
            .language_for(api, MINIMAX_M3_1_FLASH)
            .expect("M3.1 Flash model")
            .generate(text_request("hello"), CallOptions::default())
            .await
            .expect("basic response");
        assert_eq!(response.output_text().as_deref(), Some("ok"));
    }
    let requests = server.received_requests().await.expect("requests");
    assert_eq!(requests.len(), 3);
    for request in requests {
        let body: Value = serde_json::from_slice(&request.body).expect("request body");
        assert_eq!(body["model"], "MiniMax-M3.1-Flash");
    }
}

#[test]
fn builder_applies_one_http_settings_snapshot_to_native_branches() {
    let limits = TransportLimits {
        max_response_bytes: 96 * 1024,
        ..TransportLimits::default()
    };
    let settings = ProviderHttpTransportSettings::default()
        .with_limits(limits)
        .expect("valid settings");
    let provider = MinimaxProvider::builder(MinimaxCredential::api_key("test-key"))
        .with_http_transport_settings(settings)
        .build()
        .expect("provider");
    let (native_limits, responses_limits) = provider.test_http_transport_limits();

    assert_eq!(native_limits.max_response_bytes, 96 * 1024);
    assert_eq!(responses_limits.max_response_bytes, 96 * 1024);
}

#[tokio::test]
async fn portable_image_resolves_relative_deadline_before_request_mapping() {
    let provider = MinimaxProvider::builder(MinimaxCredential::api_key("test-key"))
        .build()
        .expect("provider");
    let options = CallOptions::default()
        .with_timeout(Duration::MAX)
        .expect("relative timeout is validated at invocation");
    let error = provider
        .image("future-image")
        .unwrap()
        .generate_image(ImageRequest::new("hello").unwrap(), options)
        .await
        .unwrap_err();

    assert_eq!(error.kind(), ErrorKind::InvalidInput);
    assert_eq!(error.message(), "invalid call options");
}

#[tokio::test]
async fn custom_endpoints_do_not_inherit_official_native_claims() {
    let server = MockServer::start().await;
    let provider = provider(&server, MinimaxCredential::unauthenticated());
    let manifest = provider.support_manifest();

    assert!(manifest.native_claims().is_empty());
    assert!(
        manifest
            .profiles()
            .iter()
            .all(|profile| profile.generic_claims().is_some())
    );
}

#[test]
fn official_endpoints_require_authentication() {
    assert!(matches!(
        MinimaxProvider::builder(MinimaxCredential::unauthenticated()).build(),
        Err(crate::minimax::MinimaxConfigError::OfficialEndpointRequiresAuthentication)
    ));
}

#[test]
fn mixed_official_and_custom_language_endpoints_have_independent_replay_domains() {
    let provider = MinimaxProvider::builder(MinimaxCredential::api_key("test-key"))
        .with_openai_endpoint(
            EndpointConfig::local_explicit("http://127.0.0.1:9/v1/").expect("OpenAI endpoint"),
        )
        .with_openai_replay_domain(ReplayDomain::custom(
            ReplayDomainId::new("minimax-openai-relay").expect("replay domain"),
        ))
        .build()
        .expect("mixed provider");

    let messages = provider.messages(MINIMAX_M3).expect("Messages model");
    let chat = provider
        .chat_completions(MINIMAX_M3)
        .expect("Chat Completions model");
    assert!(
        messages
            .descriptor()
            .scope()
            .replay_domain()
            .expect("Messages replay domain")
            .audience()
            .is_official()
    );
    assert!(
        !chat
            .descriptor()
            .scope()
            .replay_domain()
            .expect("OpenAI replay domain")
            .audience()
            .is_official()
    );
    assert_eq!(
        provider
            .support_manifest()
            .profiles()
            .iter()
            .filter(|profile| profile.generic_claims().is_some())
            .count(),
        1
    );
}

#[test]
fn caller_declared_official_endpoints_remain_custom_provider_identity() {
    let openai_endpoint = || {
        EndpointConfig::official(
            "https://relay.example/v1/",
            OfficialOrigin::new("https://relay.example").expect("relay origin"),
        )
        .expect("caller endpoint")
    };

    let missing = MinimaxProvider::builder(MinimaxCredential::api_key("test-key"))
        .with_openai_endpoint(openai_endpoint())
        .build();
    assert!(matches!(
        missing,
        Err(crate::minimax::MinimaxConfigError::CustomOpenAiEndpointRequiresReplayDomain)
    ));

    let mismatched = MinimaxProvider::builder(MinimaxCredential::api_key("test-key"))
        .with_openai_endpoint(openai_endpoint())
        .with_openai_replay_domain(ReplayDomain::official(
            ReplayDomainId::new(MINIMAX_REPLAY_AUDIENCE).expect("replay domain"),
        ))
        .build();
    assert!(matches!(
        mismatched,
        Err(crate::minimax::MinimaxConfigError::OpenAiReplayAudienceMismatch)
    ));

    let provider = MinimaxProvider::builder(MinimaxCredential::api_key("test-key"))
        .with_openai_endpoint(openai_endpoint())
        .with_openai_replay_domain(ReplayDomain::custom(
            ReplayDomainId::new("caller-relay").expect("replay domain"),
        ))
        .build()
        .expect("caller-controlled endpoint");
    assert!(
        !provider
            .chat_completions(MINIMAX_M3)
            .expect("Chat Completions model")
            .descriptor()
            .scope()
            .replay_domain()
            .expect("OpenAI replay domain")
            .audience()
            .is_official()
    );
    assert_eq!(
        provider
            .support_manifest()
            .profiles()
            .iter()
            .filter(|profile| profile.generic_claims().is_some())
            .count(),
        1
    );

    let resource_only = MinimaxProvider::builder(MinimaxCredential::api_key("test-key"))
        .with_resource_endpoint(
            EndpointConfig::official(
                "https://resources.example/",
                OfficialOrigin::new("https://resources.example").expect("resource origin"),
            )
            .expect("caller resource endpoint"),
        )
        .build()
        .expect("provider with caller resource endpoint");
    let native_claims = resource_only.support_manifest().native_claims();
    assert_eq!(native_claims.len(), 1);
    assert!(native_claims.iter().any(|claim| {
        claim
            .scope()
            .binding()
            .surface_id()
            .is_some_and(|surface| surface.as_str() == "responses-input-tokens")
    }));
}

#[tokio::test]
async fn messages_is_recommended_and_uses_minimax_dialect_controls() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/anthropic/v1/messages"))
        .and(header("authorization", "Bearer test-key"))
        .respond_with(ResponseTemplate::new(200).set_body_json(messages_response(MINIMAX_M3)))
        .expect(1)
        .mount(&server)
        .await;

    let options = MinimaxMessagesOptions::new()
        .with_thinking(MinimaxThinking::Adaptive)
        .with_service_tier(MinimaxServiceTier::Priority);
    let mut request = request([
        ContentPart::Text {
            text: "inspect".to_string(),
        },
        ContentPart::Media(MediaPart {
            media_type: "video/mp4".to_string(),
            data: MediaData::Url("https://example.com/input.mp4".to_string()),
            name: None,
        }),
    ]);
    request.generation.temperature = Some(2.0);
    let model = provider(&server, MinimaxCredential::api_key("test-key"))
        .language(MINIMAX_M3)
        .expect("model");
    let call_options = CallOptions::default()
        .with_provider_options_for(&model, &options)
        .expect("call options");
    model
        .generate(request, call_options)
        .await
        .expect("response");

    let requests = server.received_requests().await.expect("requests");
    let headers = &requests[0].headers;
    assert!(!headers.contains_key("anthropic-version"));
    let body: Value = serde_json::from_slice(&requests[0].body).expect("request body");
    assert_eq!(body["temperature"], 2.0);
    assert_eq!(body["thinking"], json!({"type": "adaptive"}));
    assert_eq!(body["service_tier"], "priority");
    assert_eq!(body["messages"][0]["content"][1]["type"], "video");
}

#[tokio::test]
async fn messages_rejects_unverified_anthropic_controls_before_transport() {
    let server = MockServer::start().await;
    let options = ForgedMinimaxMessagesOptions {
        task_budget: json!({"total": 20_000}),
    };
    let model = provider(&server, MinimaxCredential::unauthenticated())
        .messages(MINIMAX_M3)
        .expect("model");
    let call_options = CallOptions::default()
        .with_provider_options_for(&model, &options)
        .expect("call options");
    let error = model
        .generate(text_request("hello"), call_options)
        .await
        .expect_err("Anthropic-only controls must fail closed");

    assert_eq!(error.kind(), ErrorKind::Unsupported);

    let mut request = text_request("hello");
    request.generation.reasoning = Some(siumai_core::ReasoningEffort::High);
    let error = model
        .generate(request, CallOptions::default())
        .await
        .expect_err("unified reasoning must obey the Messages output effort policy");
    assert_eq!(error.kind(), ErrorKind::Unsupported);
    assert!(error.message().contains("output effort"));
    assert!(
        server
            .received_requests()
            .await
            .expect("requests")
            .is_empty()
    );
}

#[tokio::test]
async fn messages_projects_typed_fixed_lifetime_cache_markers() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/anthropic/v1/messages"))
        .respond_with(ResponseTemplate::new(200).set_body_json(messages_response(MINIMAX_M3)))
        .expect(1)
        .mount(&server)
        .await;

    let system = Message::text(MessageRole::System, "Stable policy")
        .with_provider_annotation(&MinimaxMessageCache::new())
        .expect("message cache marker");
    let content = MessagePart::text("Hello")
        .with_provider_annotation(&MinimaxContentCache::new())
        .expect("content cache marker");
    let tool = ToolSpec::new("lookup", None, json!({"type": "object"}))
        .expect("tool")
        .with_provider_annotation(&MinimaxToolCache::new())
        .expect("tool cache marker");
    let mut request =
        LanguageRequest::new(vec![system, Message::new(MessageRole::User, [content])]);
    request.generation.max_output_tokens = Some(64);
    request.tools.push(tool);

    provider(&server, MinimaxCredential::unauthenticated())
        .messages(MINIMAX_M3)
        .expect("model")
        .generate(request, CallOptions::default())
        .await
        .expect("response");

    let requests = server.received_requests().await.expect("requests");
    let body: Value = serde_json::from_slice(&requests[0].body).expect("request body");
    let marker = json!({"type": "ephemeral"});
    assert_eq!(body["system"][0]["cache_control"], marker);
    assert_eq!(body["messages"][0]["content"][0]["cache_control"], marker);
    assert_eq!(body["tools"][0]["cache_control"], marker);
    assert!(body["tools"][0]["cache_control"].get("ttl").is_none());
}

#[tokio::test]
async fn messages_rejects_unverified_mid_conversation_system_before_transport() {
    let server = MockServer::start().await;
    let mut request = LanguageRequest::new(vec![
        Message::text(MessageRole::User, "Start"),
        Message::text(MessageRole::System, "Updated policy"),
    ]);
    request.generation.max_output_tokens = Some(64);

    let error = provider(&server, MinimaxCredential::unauthenticated())
        .messages(MINIMAX_M3)
        .expect("model")
        .generate(request, CallOptions::default())
        .await
        .expect_err("unverified wire shape must fail closed");

    assert_eq!(error.kind(), ErrorKind::Unsupported);
    assert!(
        server
            .received_requests()
            .await
            .expect("requests")
            .is_empty()
    );
}

#[tokio::test]
async fn known_m2_preserves_explicit_disabled_thinking() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/anthropic/v1/messages"))
        .respond_with(ResponseTemplate::new(200).set_body_json(messages_response(MINIMAX_M2_7)))
        .expect(1)
        .mount(&server)
        .await;
    let options = MinimaxMessagesOptions::new().with_thinking(MinimaxThinking::Disabled);
    let model = provider(&server, MinimaxCredential::unauthenticated())
        .messages(MINIMAX_M2_7)
        .expect("model");
    let call_options = CallOptions::default()
        .with_provider_options_for(&model, &options)
        .expect("call options");
    model
        .generate(text_request("hello"), call_options)
        .await
        .expect("explicit disabled thinking must remain callable");
    let requests = server.received_requests().await.expect("requests");
    let body: Value = serde_json::from_slice(&requests[0].body).expect("request body");
    assert_eq!(body["thinking"], json!({"type": "disabled"}));
}

#[tokio::test]
async fn chat_completions_uses_its_own_defaults_and_wire_contract() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(chat_response(MINIMAX_M3)))
        .expect(1)
        .mount(&server)
        .await;

    let options = MinimaxChatCompletionsOptions::new()
        .with_thinking(MinimaxThinking::Adaptive)
        .with_service_tier(MinimaxServiceTier::Standard);
    let mut request = text_request("hello");
    request.generation.max_output_tokens = Some(128);
    request.generation.temperature = Some(2.0);
    let model = provider(&server, MinimaxCredential::unauthenticated())
        .chat_completions(MINIMAX_M3)
        .expect("model");
    let call_options = CallOptions::default()
        .with_provider_options_for(&model, &options)
        .expect("call options");
    model
        .generate(request, call_options)
        .await
        .expect("response");

    let requests = server.received_requests().await.expect("requests");
    let body: Value = serde_json::from_slice(&requests[0].body).expect("request body");
    assert_eq!(body["max_completion_tokens"], 128);
    assert!(body.get("max_tokens").is_none());
    assert_eq!(body["thinking"], json!({"type": "adaptive"}));
    assert_eq!(body["reasoning_split"], true);
    assert_eq!(body["service_tier"], "standard");
}

#[tokio::test]
async fn chat_completions_preserves_and_replays_reasoning_details() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(chat_reasoning_response(MINIMAX_M3)))
        .expect(2)
        .mount(&server)
        .await;

    let provider = provider(&server, MinimaxCredential::unauthenticated());
    let model = provider.chat_completions(MINIMAX_M3).expect("chat model");
    let response = model
        .generate(text_request("first turn"), CallOptions::default())
        .await
        .expect("first response");
    assert!(response.content().iter().any(|part| matches!(
        part,
        ContentPart::ProviderOpaque(item)
            if item.kind()
                == siumai_protocol_openai::chat_completions::REASONING_DETAILS_OPAQUE_KIND
                && item.provenance().provider().as_str() == "minimax"
                && item.provenance().platform().map(|platform| platform.as_str()) == Some("local")
    )));

    let history = LanguageRequest::new(vec![
        Message::text(MessageRole::User, "first turn"),
        Message::new(MessageRole::Assistant, response.content().iter().cloned()),
        Message::text(MessageRole::User, "continue"),
    ]);
    model
        .generate(history, CallOptions::default())
        .await
        .expect("continued response");

    let requests = server.received_requests().await.expect("requests");
    let body: Value = serde_json::from_slice(&requests[1].body).expect("request body");
    assert_eq!(
        body["messages"][1]["reasoning_content"],
        "inspect the next step"
    );
    assert_eq!(
        body["messages"][1]["reasoning_details"][0]["id"],
        "reasoning-text-1"
    );
    assert_eq!(
        body["messages"][1]["reasoning_details"][0]["text"],
        "inspect the next step"
    );
}

#[tokio::test]
async fn chat_stream_clean_eof_after_finish_reason_preserves_tool_identity() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(header("accept", "text/event-stream"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_raw(
                    concat!(
                        "data: {\"id\":\"chat-minimax-tool\",\"model\":\"MiniMax-M3\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call-current-time\",\"type\":\"function\",\"function\":{\"name\":\"current_time\",\"arguments\":\"{\\\"timezone\\\":\"}}]},\"finish_reason\":null}]}\n\n",
                        "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"\",\"function\":{\"name\":\"\",\"arguments\":\"\\\"Asia/Shanghai\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}],\"usage\":{\"prompt_tokens\":8,\"completion_tokens\":4,\"total_tokens\":12}}\n\n"
                    ),
                    "text/event-stream",
                ),
        )
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(body_string_contains(r#""stream":false"#))
        .respond_with(ResponseTemplate::new(200).set_body_json(chat_response(MINIMAX_M3)))
        .expect(1)
        .mount(&server)
        .await;

    let mut request = text_request("What time is it in Shanghai?");
    let tool = ToolSpec::new(
        "current_time",
        Some("Return the current time for a timezone.".to_string()),
        json!({
            "type": "object",
            "properties": {"timezone": {"type": "string"}},
            "required": ["timezone"],
            "additionalProperties": false
        }),
    )
    .expect("tool");
    request.tools.push(tool.clone());
    let model = provider(&server, MinimaxCredential::unauthenticated())
        .chat_completions(MINIMAX_M3)
        .expect("model");
    let events = model
        .stream(request, CallOptions::default())
        .await
        .expect("stream")
        .collect::<Vec<_>>()
        .await;

    let Some(StreamTerminal::Completed { response }) =
        events.iter().find_map(LanguageStreamEvent::terminal)
    else {
        panic!("expected completed terminal")
    };
    let call = response
        .content()
        .iter()
        .find_map(|part| match part {
            ContentPart::ToolCall(call) => Some(call.clone()),
            _ => None,
        })
        .expect("terminal tool call");
    assert_eq!(call.id(), "call-current-time");
    assert_eq!(call.name(), "current_time");
    assert_eq!(call.arguments(), &json!({"timezone": "Asia/Shanghai"}));

    let mut replay = LanguageRequest::new(vec![
        Message::user("What time is it in Shanghai?"),
        response
            .project_assistant_history()
            .into_message()
            .expect("assistant history"),
        Message::tool_result(ToolResult {
            call_id: call.id().to_string(),
            name: call.name().to_string(),
            outcome: ToolOutcome::Success {
                value: json!({"time": "2026-09-03T12:00:00+08:00"}),
            },
        }),
    ]);
    replay.tools.push(tool);
    model
        .generate(replay, CallOptions::default())
        .await
        .expect("replayed response");

    let requests = server.received_requests().await.expect("requests");
    let replay_body = requests
        .iter()
        .map(|request| serde_json::from_slice::<Value>(&request.body).expect("request body"))
        .find(|body| body["stream"] == false)
        .expect("replay request");
    assert_eq!(
        replay_body["messages"][1]["tool_calls"][0]["function"]["name"],
        "current_time"
    );
    assert_eq!(
        replay_body["messages"][2]["tool_call_id"],
        "call-current-time"
    );
}

#[tokio::test]
async fn responses_encodes_video_and_bounded_typed_options() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .respond_with(ResponseTemplate::new(200).set_body_json(responses_response(MINIMAX_M3)))
        .expect(1)
        .mount(&server)
        .await;

    let options = MinimaxResponsesOptions::new()
        .with_reasoning_effort(MinimaxReasoningEffort::High)
        .with_service_tier(MinimaxServiceTier::Priority)
        .with_prompt_cache_key("conversation-1")
        .with_metadata("tenant", "test");
    let mut request = request([ContentPart::Media(MediaPart {
        media_type: "video/mp4".to_string(),
        data: MediaData::Url("https://example.com/input.mp4".to_string()),
        name: None,
    })]);
    request.generation.temperature = Some(1.0);
    let model = provider(&server, MinimaxCredential::unauthenticated())
        .responses(MINIMAX_M3)
        .expect("model");
    let call_options = CallOptions::default()
        .with_provider_options_for(&model, &options)
        .expect("call options");
    model
        .generate(request, call_options)
        .await
        .expect("response");

    let requests = server.received_requests().await.expect("requests");
    let body: Value = serde_json::from_slice(&requests[0].body).expect("request body");
    assert_eq!(body["temperature"], 1.0);
    assert_eq!(body["input"][0]["content"][0]["type"], "input_video");
    assert_eq!(body["reasoning"], json!({"effort": "high"}));
    assert_eq!(body["service_tier"], "priority");
    assert_eq!(body["prompt_cache_key"], "conversation-1");
    assert_eq!(body["metadata"], json!({"tenant": "test"}));
}

#[tokio::test]
async fn unknown_models_remain_open_and_preserve_explicit_controls() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/anthropic/v1/messages"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(messages_response("future-minimax-model")),
        )
        .expect(1)
        .mount(&server)
        .await;
    let provider = provider(&server, MinimaxCredential::unauthenticated());
    let options = MinimaxMessagesOptions::new().with_thinking(MinimaxThinking::Adaptive);
    let model = provider
        .messages("future-minimax-model")
        .expect("future model");
    let call_options = CallOptions::default()
        .with_provider_options_for(&model, &options)
        .expect("call options");
    model
        .generate(text_request("hello"), call_options)
        .await
        .expect("future model with explicit typed control must remain callable");
    let requests = server.received_requests().await.expect("requests");
    let body: Value = serde_json::from_slice(&requests[0].body).expect("request body");
    assert_eq!(body["thinking"], json!({"type": "adaptive"}));
}

#[tokio::test]
async fn streaming_reasoning_details_accumulates_multiple_blocks_and_replays() {
    use futures_util::StreamExt;
    use siumai_core::{LanguageStreamEvent, StreamTerminal};

    let server = MockServer::start().await;
    let sse = concat!(
        "data: {\"id\":\"mm-stream-1\",\"model\":\"MiniMax-M3\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"reasoning_details\":[{\"id\":\"r0\",\"type\":\"reasoning.text\",\"text\":\"step \",\"index\":0}]},\"finish_reason\":null}]}\n\n",
        "data: {\"id\":\"mm-stream-1\",\"model\":\"MiniMax-M3\",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_details\":[{\"id\":\"r0\",\"type\":\"reasoning.text\",\"text\":\"one\",\"index\":0}]},\"finish_reason\":null}]}\n\n",
        "data: {\"id\":\"mm-stream-1\",\"model\":\"MiniMax-M3\",\"choices\":[{\"index\":0,\"delta\":{\"reasoning_details\":[{\"id\":\"r1\",\"type\":\"reasoning.encrypted\",\"data\":\"enc-blob\",\"index\":1}]},\"finish_reason\":null}]}\n\n",
        "data: {\"id\":\"mm-stream-1\",\"model\":\"MiniMax-M3\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"done\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":4,\"completion_tokens\":5,\"total_tokens\":9}}\n\n",
        "data: [DONE]\n\n"
    );
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .and(wiremock::matchers::body_partial_json(
            json!({"stream": true}),
        ))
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
        .and(wiremock::matchers::body_partial_json(
            json!({"stream": false}),
        ))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "mm-turn-2",
            "model": "MiniMax-M3",
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": "continued"},
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}
        })))
        .expect(1)
        .mount(&server)
        .await;

    let model = provider(&server, MinimaxCredential::unauthenticated())
        .chat_completions(MINIMAX_M3)
        .expect("chat model");
    let events = model
        .stream(text_request("solve"), CallOptions::default())
        .await
        .expect("stream")
        .collect::<Vec<_>>()
        .await;
    let response = events
        .iter()
        .find_map(|event| match event {
            LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }) => {
                Some(response.as_ref())
            }
            _ => None,
        })
        .expect("completed terminal");
    let details = response
        .content()
        .iter()
        .find_map(|part| match part {
            ContentPart::ProviderOpaque(item)
                if item.kind()
                    == siumai_protocol_openai::chat_completions::REASONING_DETAILS_OPAQUE_KIND =>
            {
                Some(item.data())
            }
            _ => None,
        })
        .expect("accumulated reasoning_details opaque item");
    let blocks = details
        .as_array()
        .expect("reasoning_details must be a JSON array");
    assert_eq!(
        blocks.len(),
        2,
        "both reasoning_details blocks must survive streaming"
    );
    assert_eq!(blocks[0]["text"], "step one");
    assert_eq!(blocks[1]["data"], "enc-blob");

    let assistant_history = response
        .project_assistant_history()
        .message()
        .cloned()
        .expect("assistant message");
    let turn2 = LanguageRequest::new(vec![
        Message::user("solve"),
        assistant_history,
        Message::user("next"),
    ]);
    let reply = model
        .generate(turn2, CallOptions::default())
        .await
        .expect("turn 2");
    assert_eq!(reply.output_text().as_deref(), Some("continued"));

    let requests = server.received_requests().await.expect("requests");
    let turn2_body: Value = serde_json::from_slice(&requests[1].body).expect("turn 2 body");
    let replayed = turn2_body["messages"][1]["reasoning_details"]
        .as_array()
        .expect("replayed reasoning_details array");
    assert_eq!(replayed.len(), 2);
    assert_eq!(replayed[0]["text"], "step one");
    assert_eq!(replayed[1]["data"], "enc-blob");
}
