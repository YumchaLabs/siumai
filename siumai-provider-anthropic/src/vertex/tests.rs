use std::sync::Arc;

use async_trait::async_trait;
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use serde_json::json;
use siumai_compat_core::anthropic_compatible::{MessagesCallOptions, MessagesRequestPolicy};
use siumai_core::{
    CallOptions, ContentAnnotationTarget, ContentPart, Error, ErrorKind, LanguageModel,
    LanguageRequest, LanguageStreamEvent, MediaData, MediaPart, Message, MessagePart, MessageRole,
    Model, ModelId, ModelLifecycle, Provider, ReasoningEffort, ReplayDomain, ReplayDomainId,
    StreamTerminal, StructuredOutputSpec, ToolSpec, TypedProviderAnnotation, VerifiedFidelity,
};
use siumai_protocol_anthropic::messages::{
    API_MODE_ID, MessagesRequestOptions, OutputEffort, ServerFallback, ServerFallbacks,
    ThinkingConfig, encode_request_with_resolver,
};
use siumai_transport::{
    EndpointConfig, NoAuth, OfficialOrigin, ProviderHttpTransportSettings, TransportLimits,
};
use wiremock::matchers::{body_json, header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

use super::annotations::{
    GoogleVertexAnthropicAnnotationResolver, GoogleVertexAnthropicCacheTtl,
    GoogleVertexAnthropicContentCache, GoogleVertexAnthropicMessageCache,
    GoogleVertexAnthropicTool, GoogleVertexAnthropicToolOptions,
};
use super::auth::{GoogleVertexCredential, GoogleVertexTokenSource};
use super::endpoint::{endpoint_host, official_endpoint};
use super::models::{
    CLAUDE_FABLE_5_2, CLAUDE_MYTHOS_5_1, CLAUDE_MYTHOS_5_2, CLAUDE_OPUS_4_1_20250805,
    CLAUDE_OPUS_4_5_20251101, CLAUDE_OPUS_5, CLAUDE_OPUS_5_5, CLAUDE_OPUS_5_6,
    CLAUDE_SONNET_4_5_20250929, CLAUDE_SONNET_5, CLAUDE_SONNET_5_6, current_models,
};
use super::options::GoogleVertexAnthropicMessagesOptions;
use super::provider::{GOOGLE_VERTEX_ANTHROPIC_REPLAY_AUDIENCE, GoogleVertexAnthropicProvider};
use super::request_policy::GoogleVertexAnthropicRequestPolicy;

fn request(text: &str, max_tokens: u64) -> LanguageRequest {
    let mut request = LanguageRequest::new(vec![Message::text(MessageRole::User, text)]);
    request.generation.max_output_tokens = Some(max_tokens);
    request
}

fn official_replay_domain(caller_scope: &str) -> ReplayDomain {
    ReplayDomain::official(
        ReplayDomainId::new(GOOGLE_VERTEX_ANTHROPIC_REPLAY_AUDIENCE).expect("official audience"),
    )
    .with_caller_scope(ReplayDomainId::new(caller_scope).expect("caller scope"))
}

fn response(model: &str, id: &str, text: &str) -> serde_json::Value {
    json!({
        "id": id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": [{"type": "text", "text": text}],
        "stop_reason": "end_turn",
        "stop_sequence": null,
        "usage": {"input_tokens": 1, "output_tokens": 1}
    })
}

fn projected_body(model: &str, text: &str, max_tokens: u64, stream: bool) -> serde_json::Value {
    let _ = model;
    json!({
        "anthropic_version": "vertex-2023-10-16",
        "max_tokens": max_tokens,
        "messages": [{
            "role": "user",
            "content": [{"type": "text", "text": text}]
        }],
        "stream": stream
    })
}

fn strict_function_tool() -> ToolSpec {
    ToolSpec::new(
        "lookup",
        Some("Look up a value".to_string()),
        json!({
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
            "additionalProperties": false
        }),
    )
    .expect("tool")
    .with_provider_annotation(&GoogleVertexAnthropicToolOptions::new().with_strict(true))
    .expect("strict tool annotation")
}

fn structured_and_strict_request(text: &str) -> LanguageRequest {
    let mut request = request(text, 64);
    request.structured_output = Some(StructuredOutputSpec {
        name: "answer".to_string(),
        description: None,
        schema: json!({
            "type": "object",
            "properties": {"answer": {"type": "string"}},
            "required": ["answer"],
            "additionalProperties": false
        }),
        strict: true,
    });
    request.tools.push(strict_function_tool());
    request
}

fn local_provider(
    server: &MockServer,
    auth: Arc<dyn siumai_transport::AuthApplier>,
) -> GoogleVertexAnthropicProvider {
    local_provider_with_settings(server, auth, ProviderHttpTransportSettings::default())
}

fn local_provider_with_settings(
    server: &MockServer,
    auth: Arc<dyn siumai_transport::AuthApplier>,
    settings: ProviderHttpTransportSettings,
) -> GoogleVertexAnthropicProvider {
    let endpoint = EndpointConfig::local_explicit(format!(
        "{}/v1/projects/test-project/locations/us-central1/publishers/anthropic/",
        server.uri()
    ))
    .expect("local endpoint");
    GoogleVertexAnthropicProvider::builder_with_auth("test-project", "us-central1", auth)
        .with_endpoint(endpoint)
        .with_replay_domain(ReplayDomain::custom(
            ReplayDomainId::new("vertex-test-relay").expect("replay domain"),
        ))
        .with_http_transport_settings(settings)
        .build()
        .expect("provider")
}

#[test]
fn official_endpoint_supports_global_multi_region_and_regional_hosts() {
    assert_eq!(endpoint_host("global"), "aiplatform.googleapis.com");
    assert_eq!(endpoint_host("eu"), "aiplatform.eu.rep.googleapis.com");
    assert_eq!(endpoint_host("us"), "aiplatform.us.rep.googleapis.com");
    assert_eq!(
        endpoint_host("us-central1"),
        "us-central1-aiplatform.googleapis.com"
    );

    for (location, host) in [
        ("global", "aiplatform.googleapis.com"),
        ("eu", "aiplatform.eu.rep.googleapis.com"),
        ("us", "aiplatform.us.rep.googleapis.com"),
        ("us-central1", "us-central1-aiplatform.googleapis.com"),
    ] {
        let endpoint = official_endpoint("test-project", location).expect("official endpoint");
        assert_eq!(endpoint.audience().host(), host);
        assert_eq!(
            endpoint.expose_base_url().as_str(),
            format!(
                "https://{host}/v1/projects/test-project/locations/{location}/publishers/anthropic/"
            )
        );
        assert!(endpoint.policy().official_origin().is_some());
    }

    assert!(official_endpoint("unsafe/project", "global").is_err());
    assert!(official_endpoint("test-project", "us/central1").is_err());
    assert!(official_endpoint("test-project", "-us-central1").is_err());
}

#[test]
fn provider_identity_catalog_and_custom_profile_are_explicit() {
    let provider = GoogleVertexAnthropicProvider::builder(
        "test-project",
        "global",
        GoogleVertexCredential::access_token("offline-token"),
    )
    .with_replay_domain(official_replay_domain("vertex-test-project"))
    .build()
    .expect("network-free provider construction");
    assert_eq!(provider.provider_id().as_str(), "google");
    let claim = &provider
        .profile()
        .provider_profile()
        .verified_claims()
        .expect("verified claim")[0];
    assert_eq!(claim.scope().platform().as_str(), "vertex-ai");
    assert_eq!(claim.scope().api_mode().as_str(), "messages");
    assert_eq!(claim.fidelity(), VerifiedFidelity::Compatible);
    assert_eq!(current_models()[0], CLAUDE_OPUS_5_6);
    assert_eq!(current_models()[1], CLAUDE_SONNET_5_6);
    assert_eq!(current_models()[2], CLAUDE_OPUS_5_5);
    assert_eq!(current_models()[4], "claude-fable-5-2");
    for &model in current_models() {
        assert!(provider.language(model).is_ok());
    }
    let model = provider.language(CLAUDE_SONNET_5).expect("model");
    let replay_domain = model
        .descriptor()
        .scope()
        .replay_domain()
        .expect("official replay domain");
    assert!(replay_domain.audience().is_official());
    assert_eq!(
        replay_domain.audience().id().as_str(),
        GOOGLE_VERTEX_ANTHROPIC_REPLAY_AUDIENCE
    );
    assert_eq!(
        replay_domain.caller_scope().map(ReplayDomainId::as_str),
        Some("vertex-test-project")
    );
    assert!(provider.language("claude-future-2030").is_ok());
    let catalog = provider
        .profile()
        .provider_profile()
        .catalog()
        .expect("verified catalog");
    assert!(
        catalog
            .iter()
            .any(|entry| entry.model().as_str() == CLAUDE_OPUS_4_1_20250805)
    );
    for (model, lifecycle) in [
        (CLAUDE_FABLE_5_2, ModelLifecycle::Active),
        (CLAUDE_MYTHOS_5_1, ModelLifecycle::Active),
        (CLAUDE_MYTHOS_5_2, ModelLifecycle::Active),
        (
            CLAUDE_OPUS_4_5_20251101,
            ModelLifecycle::Deprecated { replacement: None },
        ),
        (
            CLAUDE_SONNET_4_5_20250929,
            ModelLifecycle::Retired { replacement: None },
        ),
    ] {
        let id = ModelId::new(model).unwrap();
        let profile = catalog.get(claim.scope(), &id).unwrap();
        assert_eq!(profile.lifecycle(), &lifecycle);
        assert_eq!(
            profile.evidence().verified_at().value().to_string(),
            "2026-12-10"
        );
        assert!(provider.language(model).is_ok());
    }

    let endpoint =
        EndpointConfig::local_explicit("http://127.0.0.1:9/v1/models/").expect("local endpoint");
    let custom = GoogleVertexAnthropicProvider::builder_with_auth(
        "test-project",
        "global",
        Arc::new(NoAuth),
    )
    .with_endpoint(endpoint)
    .with_replay_domain(ReplayDomain::custom(
        ReplayDomainId::new("vertex-test-relay").expect("replay domain"),
    ))
    .build()
    .expect("custom provider");
    assert!(
        custom
            .profile()
            .provider_profile()
            .verified_claims()
            .is_none()
    );
    assert!(
        custom
            .profile()
            .provider_profile()
            .generic_claim()
            .is_some()
    );
}

#[test]
fn custom_endpoint_replay_domain_is_required_and_must_match_its_audience() {
    let endpoint =
        || EndpointConfig::local_explicit("http://127.0.0.1:9/v1/models/").expect("local endpoint");
    let missing = GoogleVertexAnthropicProvider::builder_with_auth(
        "test-project",
        "global",
        Arc::new(NoAuth),
    )
    .with_endpoint(endpoint())
    .build();
    assert!(matches!(
        missing,
        Err(super::provider::GoogleVertexAnthropicConfigError::CustomEndpointRequiresReplayDomain)
    ));

    let mismatched = GoogleVertexAnthropicProvider::builder_with_auth(
        "test-project",
        "global",
        Arc::new(NoAuth),
    )
    .with_endpoint(endpoint())
    .with_replay_domain(ReplayDomain::official(
        ReplayDomainId::new("google-vertex-anthropic").expect("replay domain"),
    ))
    .build();
    assert!(matches!(
        mismatched,
        Err(super::provider::GoogleVertexAnthropicConfigError::ReplayAudienceMismatch)
    ));
}

#[test]
fn caller_supplied_official_transport_policy_is_still_a_custom_replay_audience() {
    let endpoint = EndpointConfig::official(
        "https://relay.example/v1/models/",
        OfficialOrigin::new("https://relay.example").unwrap(),
    )
    .unwrap();
    let provider = GoogleVertexAnthropicProvider::builder_with_auth(
        "test-project",
        "global",
        Arc::new(NoAuth),
    )
    .with_endpoint(endpoint)
    .with_replay_domain(ReplayDomain::custom(
        ReplayDomainId::new("vertex-relay").unwrap(),
    ))
    .build()
    .unwrap();

    assert!(
        provider
            .profile()
            .provider_profile()
            .verified_claims()
            .is_none()
    );
    assert!(
        !provider
            .language("claude-future")
            .unwrap()
            .descriptor()
            .replay_domain()
            .unwrap()
            .audience()
            .is_official()
    );
}

#[test]
fn official_project_requires_an_explicit_non_secret_caller_scope() {
    let missing = GoogleVertexAnthropicProvider::builder(
        "private-project-name",
        "global",
        GoogleVertexCredential::access_token("offline-token"),
    )
    .build();
    assert!(matches!(
        missing,
        Err(super::provider::GoogleVertexAnthropicConfigError::OfficialProjectRequiresReplayDomain)
    ));

    let missing_scope = GoogleVertexAnthropicProvider::builder(
        "private-project-name",
        "global",
        GoogleVertexCredential::access_token("offline-token"),
    )
    .with_replay_domain(ReplayDomain::official(
        ReplayDomainId::new(GOOGLE_VERTEX_ANTHROPIC_REPLAY_AUDIENCE).unwrap(),
    ))
    .build();
    assert!(matches!(
        missing_scope,
        Err(super::provider::GoogleVertexAnthropicConfigError::OfficialProjectRequiresCallerScope)
    ));
}

#[test]
fn credentials_and_model_paths_are_secret_safe_and_fail_closed() {
    let credential = GoogleVertexCredential::access_token("vertex-canary-secret");
    assert!(!format!("{credential:?}").contains("vertex-canary-secret"));
    let provider = GoogleVertexAnthropicProvider::builder("test-project", "global", credential)
        .with_replay_domain(official_replay_domain("vertex-secret-test"))
        .build()
        .expect("provider");
    assert!(!format!("{provider:?}").contains("vertex-canary-secret"));
    for model in [
        "../escape",
        "model/child",
        "model:rawPredict",
        "model%2fchild",
    ] {
        assert!(provider.language(model).is_err());
    }
}

#[tokio::test]
async fn generate_projects_vertex_target_body_and_bearer_auth() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path(format!(
            "/v1/projects/test-project/locations/us-central1/publishers/anthropic/models/{CLAUDE_SONNET_5}:rawPredict"
        )))
        .and(header("authorization", "Bearer test-google-token"))
        .and(header("accept", "application/json"))
        .and(body_json(projected_body(
            CLAUDE_SONNET_5,
            "hello",
            64,
            false,
        )))
        .respond_with(ResponseTemplate::new(200).set_body_json(response(
            CLAUDE_SONNET_5,
            "msg_vertex",
            "ok",
        )))
        .mount(&server)
        .await;
    let auth = GoogleVertexCredential::access_token("test-google-token")
        .into_auth()
        .expect("auth");
    let provider = local_provider(&server, auth);
    let generated = provider
        .language(CLAUDE_SONNET_5)
        .expect("model")
        .generate(request("hello", 64), CallOptions::default())
        .await
        .expect("generate");
    assert_eq!(generated.id(), Some("msg_vertex"));

    let requests = server.received_requests().await.expect("requests");
    assert_eq!(requests.len(), 1);
    assert!(requests[0].headers.get("anthropic-version").is_none());
    assert!(requests[0].headers.get("anthropic-beta").is_none());
    let body: serde_json::Value = serde_json::from_slice(&requests[0].body).expect("body");
    assert!(body.get("model").is_none());
    assert_eq!(body["anthropic_version"], "vertex-2023-10-16");
}

#[tokio::test]
async fn vertex_applies_the_common_http_transport_settings() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path(format!(
            "/v1/projects/test-project/locations/us-central1/publishers/anthropic/models/{CLAUDE_SONNET_5}:rawPredict"
        )))
        .respond_with(ResponseTemplate::new(200).set_body_json(response(
            CLAUDE_SONNET_5,
            "msg_too_large",
            "this response is deliberately larger than the configured limit",
        )))
        .mount(&server)
        .await;
    let settings = ProviderHttpTransportSettings::default()
        .with_limits(TransportLimits {
            max_response_bytes: 32,
            ..TransportLimits::default()
        })
        .unwrap();
    let provider = local_provider_with_settings(&server, Arc::new(NoAuth), settings);

    let error = provider
        .language(CLAUDE_SONNET_5)
        .unwrap()
        .generate(request("hello", 64), CallOptions::default())
        .await
        .unwrap_err();

    assert_eq!(error.kind(), ErrorKind::ResponseLimit);
}

#[tokio::test]
async fn stream_uses_stream_raw_predict_and_one_terminal_outcome() {
    let server = MockServer::start().await;
    let frames = [
        json!({
            "type": "message_start",
            "message": {
                "id": "msg_stream",
                "type": "message",
                "role": "assistant",
                "model": CLAUDE_SONNET_5,
                "usage": {"input_tokens": 2}
            }
        }),
        json!({
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": ""}
        }),
        json!({
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": "hello"}
        }),
        json!({"type": "content_block_stop", "index": 0}),
        json!({
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": null},
            "usage": {"output_tokens": 1}
        }),
        json!({"type": "message_stop"}),
    ];
    let sse = frames
        .into_iter()
        .map(|frame| format!("data: {frame}\n\n"))
        .collect::<String>();
    Mock::given(method("POST"))
        .and(path(format!(
            "/v1/projects/test-project/locations/us-central1/publishers/anthropic/models/{CLAUDE_SONNET_5}:streamRawPredict"
        )))
        .and(header("accept", "text/event-stream"))
        .and(body_json(projected_body(
            CLAUDE_SONNET_5,
            "hello",
            64,
            true,
        )))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(sse),
        )
        .mount(&server)
        .await;
    let provider = local_provider(&server, Arc::new(NoAuth));
    let events = provider
        .language(CLAUDE_SONNET_5)
        .expect("model")
        .stream(request("hello", 64), CallOptions::default())
        .await
        .expect("stream")
        .collect::<Vec<_>>()
        .await;
    assert!(events.iter().any(|event| matches!(
        event,
        LanguageStreamEvent::TextDelta { delta, .. } if delta == "hello"
    )));
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event, LanguageStreamEvent::Terminal(_)))
            .count(),
        1
    );
    assert!(matches!(
        events.last(),
        Some(LanguageStreamEvent::Terminal(
            StreamTerminal::Completed { .. }
        ))
    ));
}

#[derive(Debug)]
struct FailingTokenSource;

#[async_trait]
impl GoogleVertexTokenSource for FailingTokenSource {
    async fn token(&self) -> Result<String, Error> {
        Err(Error::new(
            ErrorKind::Configuration,
            "vertex-token-canary-secret",
        ))
    }
}

#[tokio::test]
async fn token_provider_failures_are_sanitized_before_network() {
    let server = MockServer::start().await;
    let auth = GoogleVertexCredential::dynamic(Arc::new(FailingTokenSource))
        .into_auth()
        .expect("auth");
    let provider = local_provider(&server, auth);
    let error = provider
        .language(CLAUDE_SONNET_5)
        .expect("model")
        .generate(request("hello", 64), CallOptions::default())
        .await
        .expect_err("token failure");
    assert_eq!(error.kind(), ErrorKind::Authentication);
    assert!(!format!("{error:?}").contains("vertex-token-canary-secret"));
    assert!(
        server
            .received_requests()
            .await
            .expect("requests")
            .is_empty()
    );
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ForeignAnthropicCache {
    enabled: bool,
}

impl TypedProviderAnnotation for ForeignAnthropicCache {
    type Target = ContentAnnotationTarget;

    const NAMESPACE: &'static str = "anthropic";
    const API_MODE: Option<&'static str> = Some(API_MODE_ID);
}

#[test]
fn google_annotations_encode_cache_and_ignore_foreign_namespaces() {
    let google = MessagePart::text("google cache")
        .with_provider_annotation(&GoogleVertexAnthropicContentCache::five_minutes())
        .expect("annotation");
    let foreign = MessagePart::text("foreign cache")
        .with_provider_annotation(&ForeignAnthropicCache { enabled: true })
        .expect("annotation");
    let tool = ToolSpec::new("lookup", None, json!({"type": "object"}))
        .expect("tool")
        .with_provider_annotation(
            &GoogleVertexAnthropicToolOptions::new()
                .with_cache_ttl(GoogleVertexAnthropicCacheTtl::OneHour)
                .with_strict(true),
        )
        .expect("tool annotation");
    let memory =
        GoogleVertexAnthropicToolOptions::for_tool(GoogleVertexAnthropicTool::memory_20250818())
            .into_tool_spec()
            .expect("memory tool");
    let mut request =
        LanguageRequest::new(vec![Message::new(MessageRole::User, [google, foreign])]);
    request.generation.max_output_tokens = Some(64);
    request.tools.push(tool);
    request.tools.push(memory);
    let body = encode_request_with_resolver(
        &ModelId::new(CLAUDE_SONNET_5).expect("model"),
        &request,
        &MessagesRequestOptions::new(false),
        &GoogleVertexAnthropicAnnotationResolver,
    )
    .expect("encoded");
    assert_eq!(
        body["messages"][0]["content"][0]["cache_control"]["ttl"],
        "5m"
    );
    assert!(
        body["messages"][0]["content"][1]
            .get("cache_control")
            .is_none()
    );
    assert_eq!(body["tools"][0]["cache_control"]["ttl"], "1h");
    assert_eq!(body["tools"][0]["strict"], true);
    assert_eq!(body["tools"][1]["type"], "memory_20250818");
}

#[test]
fn request_policy_preserves_structural_and_exact_model_restrictions() {
    let policy = GoogleVertexAnthropicRequestPolicy;
    let url_media = MessagePart::new(ContentPart::Media(MediaPart {
        media_type: "image/png".to_string(),
        data: MediaData::Url("https://example.com/private.png".to_string()),
        name: None,
    }));
    let mut url_request = LanguageRequest::new(vec![Message::new(MessageRole::User, [url_media])]);
    url_request.generation.max_output_tokens = Some(64);
    let error = policy
        .prepare(
            &ModelId::new(CLAUDE_SONNET_5).expect("model"),
            &url_request,
            &mut MessagesCallOptions::new(),
        )
        .expect_err("URL media must fail locally");
    assert_eq!(error.kind(), ErrorKind::Unsupported);

    let mut effort = MessagesCallOptions::new().with_output_effort(OutputEffort::Max);
    assert!(
        policy
            .prepare(
                &ModelId::new(CLAUDE_OPUS_5).expect("model"),
                &request("effort", 64),
                &mut effort,
            )
            .is_ok()
    );
    let mut unsupported_effort = MessagesCallOptions::new().with_output_effort(OutputEffort::High);
    assert!(
        policy
            .prepare(
                &ModelId::new("claude-haiku-4-5@20251001").expect("model"),
                &request("effort", 64),
                &mut unsupported_effort,
            )
            .is_err()
    );

    let mut top_k = MessagesCallOptions::new().with_top_k(10);
    assert!(
        policy
            .prepare(
                &ModelId::new(CLAUDE_OPUS_5).expect("model"),
                &request("sampling", 64),
                &mut top_k,
            )
            .is_err()
    );

    let fallback = ServerFallback::new(CLAUDE_SONNET_5).expect("fallback");
    let mut fallbacks = MessagesCallOptions::new()
        .with_fallbacks(ServerFallbacks::explicit(vec![fallback]).expect("fallback chain"));
    assert!(
        policy
            .prepare(
                &ModelId::new(CLAUDE_OPUS_5).expect("model"),
                &request("fallback", 64),
                &mut fallbacks,
            )
            .is_err()
    );

    let mut manual_thinking =
        MessagesCallOptions::new().with_thinking(ThinkingConfig::enabled(1_024));
    assert!(
        policy
            .prepare(
                &ModelId::new(CLAUDE_OPUS_5).expect("model"),
                &request("thinking", 4_096),
                &mut manual_thinking,
            )
            .is_err()
    );

    let mut mid_conversation = request("hello", 64);
    mid_conversation
        .messages
        .push(Message::text(MessageRole::System, "late system"));
    assert!(
        policy
            .prepare(
                &ModelId::new(CLAUDE_SONNET_5).expect("model"),
                &mid_conversation,
                &mut MessagesCallOptions::new(),
            )
            .is_err()
    );

    assert!(
        serde_json::from_value::<GoogleVertexAnthropicToolOptions>(json!({
            "anthropic_tool": {"type": "code_execution_20260521"}
        }))
        .is_err()
    );
}

#[tokio::test]
async fn unified_reasoning_is_rejected_by_the_same_vertex_model_policy_as_native_effort() {
    use siumai_core::GenerationConfig;

    let server = MockServer::start().await;
    let provider = local_provider(&server, Arc::new(NoAuth));
    let model = provider.language("claude-haiku-4-5@20251001").unwrap();
    let native = GoogleVertexAnthropicMessagesOptions::new().with_output_effort(OutputEffort::High);
    let native_call = CallOptions::default()
        .with_provider_options_for(&model, &native)
        .unwrap();
    let native_error = model
        .generate(request("hello", 64), native_call)
        .await
        .unwrap_err();
    let mut unified = request("hello", 64);
    unified.generation = GenerationConfig::default()
        .with_max_output_tokens(64)
        .with_reasoning(ReasoningEffort::High);
    let unified_error = model
        .generate(unified, CallOptions::default())
        .await
        .unwrap_err();
    assert_eq!(native_error.kind(), ErrorKind::InvalidInput);
    assert_eq!(unified_error.kind(), native_error.kind());
    assert_eq!(unified_error.message(), native_error.message());
    assert!(server.received_requests().await.unwrap().is_empty());
}

#[tokio::test]
async fn vertex_fable_projects_fast_mode_and_independent_reasoning_without_beta() {
    use crate::InferenceSpeed;

    let server = MockServer::start().await;
    let mut body = projected_body(CLAUDE_FABLE_5_2, "think", 4_096, false);
    body["speed"] = json!("fast");
    body["thinking"] = json!({"type": "adaptive"});
    body["output_config"] = json!({"effort": "high"});
    Mock::given(method("POST"))
        .and(path(format!(
            "/v1/projects/test-project/locations/us-central1/publishers/anthropic/models/{CLAUDE_FABLE_5_2}:rawPredict"
        )))
        .and(body_json(body))
        .respond_with(ResponseTemplate::new(200).set_body_json(response(
            CLAUDE_FABLE_5_2,
            "msg_fast",
            "ok",
        )))
        .expect(1)
        .mount(&server)
        .await;
    let provider = local_provider(&server, Arc::new(NoAuth));
    let model = provider.language(CLAUDE_FABLE_5_2).unwrap();
    let options = GoogleVertexAnthropicMessagesOptions::new()
        .with_speed(InferenceSpeed::Fast)
        .with_adaptive_thinking();
    let call = CallOptions::default()
        .with_provider_options_for(&model, &options)
        .unwrap();
    model
        .generate(
            request("think", 4_096).with_reasoning(ReasoningEffort::High),
            call,
        )
        .await
        .unwrap();
    let requests = server.received_requests().await.unwrap();
    assert!(!requests[0].headers.contains_key("anthropic-beta"));
}

#[tokio::test]
async fn vertex_revalidates_raw_reasoning_and_checks_exact_model_controls() {
    use crate::{InferenceSpeed, request_policy::THINKING_UPDATES_BETA};
    use siumai_protocol_anthropic::messages::ThinkingConfig;

    let server = MockServer::start().await;
    let provider = local_provider(&server, Arc::new(NoAuth));
    let model_id = "claude-future-2030";
    Mock::given(method("POST"))
        .and(header("anthropic-beta", THINKING_UPDATES_BETA))
        .respond_with(ResponseTemplate::new(200).set_body_json(response(
            model_id,
            "msg_updates",
            "ok",
        )))
        .expect(1)
        .mount(&server)
        .await;
    let model = provider.language(model_id).unwrap();
    let raw = json!({"thinking": {"type": "adaptive", "display": "updates", "future_field": true}});
    let call = CallOptions::default()
        .with_raw_provider_options_for(&model, raw.clone())
        .unwrap();
    model.generate(request("think", 4_096), call).await.unwrap();

    let between_tools =
        GoogleVertexAnthropicMessagesOptions::new().with_thinking(ThinkingConfig::BetweenTools);
    let call = CallOptions::default()
        .with_provider_options_for(&model, &between_tools)
        .unwrap()
        .with_raw_provider_options_for(&model, json!({"output_config": {"effort": "max"}}))
        .unwrap();
    assert_eq!(
        model
            .generate(request("think", 4_096), call)
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );

    let haiku = provider.language("claude-haiku-4-5@20251001").unwrap();
    let call = CallOptions::default()
        .with_provider_options_for(&haiku, &between_tools)
        .unwrap();
    assert_eq!(
        haiku
            .generate(request("think", 4_096), call)
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );

    let opus = provider.language(CLAUDE_OPUS_5).unwrap();
    let fast = GoogleVertexAnthropicMessagesOptions::new().with_speed(InferenceSpeed::Fast);
    let call = CallOptions::default()
        .with_provider_options_for(&opus, &fast)
        .unwrap();
    assert_eq!(
        opus.generate(request("think", 4_096), call)
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::Unsupported
    );

    let received = server.received_requests().await.unwrap();
    assert_eq!(received.len(), 1);
    let body: serde_json::Value = serde_json::from_slice(&received[0].body).unwrap();
    assert_eq!(body["thinking"], raw["thinking"]);
}

#[tokio::test]
async fn vertex_forwards_verified_beta_headers_and_suppresses_tool_betas() {
    use crate::{
        CompactionEdit, ComputerToolOptions, ContextManagement, OnDemandCompaction,
        TokenTaskBudget, WebSearchToolOptions,
    };

    let server = MockServer::start().await;
    let model_id = "claude-future-2030";
    Mock::given(method("POST"))
        .and(path(format!(
            "/v1/projects/test-project/locations/us-central1/publishers/anthropic/models/{model_id}:rawPredict"
        )))
        .respond_with(ResponseTemplate::new(200).set_body_json(response(model_id, "msg_beta", "ok")))
        .expect(3)
        .mount(&server)
        .await;
    let model = local_provider(&server, Arc::new(NoAuth))
        .language(model_id)
        .unwrap();
    let compaction = OnDemandCompaction::summarize().with_instructions("summarize privately");
    let options = GoogleVertexAnthropicMessagesOptions::new()
        .with_task_budget(TokenTaskBudget::new(20_000).unwrap())
        .with_compaction(compaction);
    assert!(!format!("{options:?}").contains("summarize privately"));
    let call = CallOptions::default()
        .with_provider_options_for(&model, &options)
        .unwrap();
    let search = GoogleVertexAnthropicTool::web_search_20250305(WebSearchToolOptions::default());
    let computer = GoogleVertexAnthropicTool::computer_20250124(ComputerToolOptions::new(800, 600));
    let tool_specs = [search, computer].map(|tool| {
        GoogleVertexAnthropicToolOptions::for_tool(tool)
            .into_tool_spec()
            .unwrap()
    });
    let input = request("summarize", 64).with_tools(tool_specs);
    model.generate(input.clone(), call.clone()).await.unwrap();
    model
        .generate(input, call.with_tools_disabled(true))
        .await
        .unwrap();

    let context = ContextManagement::new().with_edit(CompactionEdit::new());
    let options = GoogleVertexAnthropicMessagesOptions::new().with_context_management(context);
    let call = CallOptions::default()
        .with_provider_options_for(&model, &options)
        .unwrap();
    let tool = ToolSpec::new("lookup", None, json!({"type": "object"}))
        .unwrap()
        .with_provider_annotation(
            &GoogleVertexAnthropicToolOptions::new().with_eager_input_streaming(true),
        )
        .unwrap();
    model
        .generate(request("use a tool", 64).with_tools([tool]), call)
        .await
        .unwrap();

    let requests = server.received_requests().await.unwrap();
    let body: serde_json::Value = serde_json::from_slice(&requests[0].body).unwrap();
    assert_eq!(
        body["compaction"],
        json!({"type": "summarize", "instructions": "summarize privately"})
    );
    assert_eq!(
        body["output_config"]["task_budget"],
        json!({"type": "tokens", "total": 20_000})
    );
    assert_eq!(body["tools"][0]["type"], "web_search_20250305");
    assert_eq!(body["tools"][1]["type"], "computer_20250124");
    assert_eq!(
        requests[0].headers["anthropic-beta"],
        "compact-2026-09-04,computer-use-2025-01-24,task-budgets-2026-03-13"
    );
    let suppressed: serde_json::Value = serde_json::from_slice(&requests[1].body).unwrap();
    assert!(suppressed.get("tools").is_none());
    assert_eq!(
        requests[1].headers["anthropic-beta"],
        "compact-2026-09-04,task-budgets-2026-03-13"
    );
    let threshold: serde_json::Value = serde_json::from_slice(&requests[2].body).unwrap();
    assert_eq!(
        threshold["context_management"]["edits"][0]["type"],
        "compact_20260112"
    );
    assert_eq!(threshold["tools"][0]["eager_input_streaming"], true);
    assert_eq!(requests[2].headers["anthropic-beta"], "compact-2026-01-12");
}

#[tokio::test]
async fn vertex_rejects_anthropic_only_options_before_submission() {
    let server = MockServer::start().await;
    let model = local_provider(&server, Arc::new(NoAuth))
        .language(CLAUDE_FABLE_5_2)
        .unwrap();
    for raw in [
        json!({"service_tier": "auto"}),
        json!({"inference_geo": "us"}),
        json!({"fallbacks": "default"}),
        json!({"mcp_servers": [{"type": "url", "url": "https://mcp.example.test", "name": "remote"}]}),
    ] {
        let call = CallOptions::default()
            .with_raw_provider_options_for(&model, raw)
            .unwrap();
        let error = model
            .generate(request("hello", 64), call)
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Unsupported);
    }
    let old_search =
        GoogleVertexAnthropicTool::web_search_20260318(crate::WebSearchToolOptions::default());
    let tool = GoogleVertexAnthropicToolOptions::for_tool(old_search)
        .into_tool_spec()
        .unwrap();
    let error = model
        .generate(
            request("hello", 64).with_tools([tool]),
            CallOptions::default(),
        )
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Unsupported);
    assert!(server.received_requests().await.unwrap().is_empty());
}

#[tokio::test]
async fn future_model_projects_one_hour_cache_at_message_content_and_tool_targets() {
    const FUTURE_MODEL: &str = "claude-private-2030";

    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path(format!(
            "/v1/projects/test-project/locations/us-central1/publishers/anthropic/models/{FUTURE_MODEL}:rawPredict"
        )))
        .respond_with(ResponseTemplate::new(200).set_body_json(response(
            FUTURE_MODEL,
            "msg_future_cache",
            "ok",
        )))
        .expect(1)
        .mount(&server)
        .await;

    let system = Message::text(MessageRole::System, "stable policy")
        .with_provider_annotation(&GoogleVertexAnthropicMessageCache::one_hour())
        .expect("message cache annotation");
    let content = MessagePart::text("cache this content")
        .with_provider_annotation(&GoogleVertexAnthropicContentCache::one_hour())
        .expect("content cache annotation");
    let tool = ToolSpec::new(
        "lookup",
        None,
        json!({
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
            "additionalProperties": false
        }),
    )
    .expect("tool")
    .with_provider_annotation(
        &GoogleVertexAnthropicToolOptions::new()
            .with_cache_ttl(GoogleVertexAnthropicCacheTtl::OneHour),
    )
    .expect("tool cache annotation");
    let mut request =
        LanguageRequest::new(vec![system, Message::new(MessageRole::User, [content])]);
    request.generation.max_output_tokens = Some(64);
    request.tools.push(tool);

    let provider = local_provider(&server, Arc::new(NoAuth));
    provider
        .language(FUTURE_MODEL)
        .expect("future model")
        .generate(request, CallOptions::default())
        .await
        .expect("future model cache request");

    let requests = server.received_requests().await.expect("requests");
    assert_eq!(requests.len(), 1);
    let body: serde_json::Value = serde_json::from_slice(&requests[0].body).expect("body");
    assert_eq!(body["system"][0]["cache_control"]["ttl"], "1h");
    assert_eq!(
        body["messages"][0]["content"][0]["cache_control"]["ttl"],
        "1h"
    );
    assert_eq!(body["tools"][0]["cache_control"]["ttl"], "1h");
}

#[tokio::test]
async fn known_and_future_models_project_structured_output_and_strict_tools() {
    const FUTURE_MODEL: &str = "claude-private-structured-2030";

    let server = MockServer::start().await;
    for (model, id) in [
        (CLAUDE_SONNET_5, "msg_known_structured"),
        (FUTURE_MODEL, "msg_future_structured"),
    ] {
        Mock::given(method("POST"))
            .and(path(format!(
                "/v1/projects/test-project/locations/us-central1/publishers/anthropic/models/{model}:rawPredict"
            )))
            .respond_with(ResponseTemplate::new(200).set_body_json(response(model, id, "{}")))
            .expect(1)
            .mount(&server)
            .await;
    }

    let provider = local_provider(&server, Arc::new(NoAuth));
    for model in [CLAUDE_SONNET_5, FUTURE_MODEL] {
        provider
            .language(model)
            .expect("model")
            .generate(
                structured_and_strict_request("return a structured answer"),
                CallOptions::default(),
            )
            .await
            .expect("structured response");
    }

    let requests = server.received_requests().await.expect("requests");
    assert_eq!(requests.len(), 2);
    for model in [CLAUDE_SONNET_5, FUTURE_MODEL] {
        let suffix = format!("/models/{model}:rawPredict");
        let request = requests
            .iter()
            .find(|request| request.url.path().ends_with(&suffix))
            .expect("model request");
        let body: serde_json::Value = serde_json::from_slice(&request.body).expect("body");
        assert_eq!(body["output_config"]["format"]["type"], "json_schema");
        assert_eq!(
            body["output_config"]["format"]["schema"]["required"],
            json!(["answer"])
        );
        assert_eq!(body["tools"][0]["strict"], true);
    }
}

#[tokio::test]
async fn non_strict_structured_output_fails_before_vertex_submission() {
    let server = MockServer::start().await;
    let provider = local_provider(&server, Arc::new(NoAuth));
    let mut request = request("return a structured answer", 64);
    request.structured_output = Some(StructuredOutputSpec {
        name: "answer".to_string(),
        description: None,
        schema: json!({"type": "object"}),
        strict: false,
    });

    let error = provider
        .language("claude-private-structured-2030")
        .expect("future model")
        .generate(request, CallOptions::default())
        .await
        .expect_err("non-strict constrained output must fail locally");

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
async fn vertex_claude_5_6_policy_block_binding_and_labels_encode_cleanly() {
    use super::options::GoogleVertexAnthropicMessagesOptions;
    use siumai_protocol_anthropic::messages::ThinkingPrefixMismatchBehavior;

    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path(format!(
            "/v1/projects/test-project/locations/us-central1/publishers/anthropic/models/{CLAUDE_OPUS_5_6}:rawPredict"
        )))
        .and(header(
            "anthropic-beta",
            "thinking-binding-controls-2026-08-01",
        ))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "msg_vertex_56",
            "type": "message",
            "role": "assistant",
            "model": CLAUDE_OPUS_5_6,
            "content": [{"type": "text", "text": "ok"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 5, "output_tokens": 2}
        })))
        .expect(1)
        .mount(&server)
        .await;

    let provider = local_provider(&server, Arc::new(NoAuth));
    let model = provider.language(CLAUDE_OPUS_5_6).unwrap();

    // 128k max output limit and strict top_k rejection on Claude 5.6 Vertex.
    assert_eq!(
        model
            .generate(request("too many tokens", 128_001), CallOptions::default())
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    let mut with_top_k = request("strict sampling", 1024);
    with_top_k.generation.top_k = Some(20);
    assert_eq!(
        model
            .generate(with_top_k, CallOptions::default())
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );

    // Invalid Vertex label fails option validation locally.
    assert!(
        GoogleVertexAnthropicMessagesOptions::new()
            .with_label("INVALID_KEY", "ok")
            .provider_options()
            .is_err()
    );

    let options = GoogleVertexAnthropicMessagesOptions::new()
        .with_thinking_prefix_mismatch_behavior(ThinkingPrefixMismatchBehavior::Error)
        .with_label("team", "platform-core")
        .with_label("env", "prod");
    model
        .generate(
            request("hello", 1024),
            CallOptions::default()
                .with_provider_options_for(&model, &options)
                .unwrap(),
        )
        .await
        .unwrap();

    let body: serde_json::Value = server.received_requests().await.unwrap()[0]
        .body_json()
        .unwrap();
    assert_eq!(
        body["thinking"],
        json!({"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "error"}})
    );
    assert_eq!(
        body["labels"],
        json!({"env": "prod", "team": "platform-core"})
    );
}
