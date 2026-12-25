use std::time::Duration;

use futures_util::StreamExt;
use serde_json::json;
use siumai_core::{
    ApiStability, CallOptions, ErrorKind, LanguageModel, LanguageRequest, LanguageStreamEvent,
    Message, MessagePart, MessageRole, Model, ModelId, ModelLifecycle, ModelOperation, Provider,
    ReasoningEffort, ReplayDomain, ReplayDomainId, StreamTerminal, ToolSpec,
};
use siumai_protocol_anthropic::messages::{
    MessagesCodecError, MessagesRequestOptions, encode_request_with_resolver,
};
use siumai_transport::{
    EndpointConfig, OfficialOrigin, ProviderHttpTransportSettings, TransportLimits,
};
use wiremock::matchers::{body_json, body_string_contains, header, method, path, query_param};
use wiremock::{Mock, MockServer, ResponseTemplate};

use crate::resources::{
    AnthropicBatchItem, AnthropicBatchRequest, AnthropicFileUpload, AnthropicSkillFile,
    AnthropicSkillUpload,
};
use crate::{
    AdvisorToolOptions, AnthropicAnnotationResolver, AnthropicCacheTtl, AnthropicContentOptions,
    AnthropicCredential, AnthropicMessageCache, AnthropicMessageFile, AnthropicMessagesOptions,
    AnthropicProvider, AnthropicThinking, AnthropicTokenCountOptions, AnthropicTool,
    AnthropicToolOptions, CLAUDE_FABLE_5, CLAUDE_FABLE_5_1, CLAUDE_FABLE_5_2, CLAUDE_HAIKU_4_5,
    CLAUDE_HAIKU_5_5, CLAUDE_OPUS_4_1_20250805, CLAUDE_OPUS_4_6, CLAUDE_OPUS_4_7, CLAUDE_OPUS_4_8,
    CLAUDE_OPUS_5, CLAUDE_OPUS_5_5, CLAUDE_SONNET_4_6, CLAUDE_SONNET_5, CLAUDE_SONNET_5_5,
    MessagesMetadata, OutputEffort, ServerFallbacks, ThinkingDisplay, TokenTaskBudget,
    current_models,
};

mod models;

const API_VERSION: &str = "2023-06-01";

fn request(text: &str, max_tokens: u64) -> LanguageRequest {
    let mut request = LanguageRequest::new(vec![Message::text(MessageRole::User, text)]);
    request.generation.max_output_tokens = Some(max_tokens);
    request
}

#[test]
fn retired_and_future_model_ids_remain_callable() {
    let provider = AnthropicProvider::builder(AnthropicCredential::api_key("offline-test-key"))
        .build()
        .expect("provider");
    assert!(provider.language(CLAUDE_OPUS_4_1_20250805).is_ok());
    assert!(provider.language("claude-future-2030").is_ok());
}

#[tokio::test]
async fn explicit_options_are_encoded_without_model_name_gating() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .and(body_json(json!({
            "model": "claude-opus-4-7-future",
            "max_tokens": 4_096,
            "messages": [{
                "role": "user",
                "content": [{"type": "text", "text": "caller intent"}]
            }],
            "stream": false,
            "temperature": 0.4,
            "top_p": 0.5,
            "top_k": 32,
            "thinking": {"type": "enabled", "budget_tokens": 2_048},
            "output_config": {"effort": "max"}
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(response(
            "claude-opus-4-7-future",
            "msg_caller_intent",
            "ok",
        )))
        .expect(1)
        .mount(&server)
        .await;
    let provider = local_provider(&server, AnthropicCredential::unauthenticated());
    let mut explicit = request("caller intent", 4_096);
    explicit.generation.temperature = Some(0.4);
    explicit.generation.top_p = Some(0.5);
    let model = provider.language("claude-opus-4-7-future").expect("model");
    let options = AnthropicMessagesOptions::new()
        .with_enabled_thinking(2_048)
        .with_output_effort(OutputEffort::Max)
        .with_top_k(32);
    let call_options = CallOptions::default()
        .with_provider_options_for(&model, &options)
        .expect("call options");

    let response = model
        .generate(explicit, call_options)
        .await
        .expect("explicit caller options must reach the wire");
    assert_eq!(response.id(), Some("msg_caller_intent"));
}

#[tokio::test]
async fn portable_effort_and_native_thinking_are_independent() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(200).set_body_json(response(
            CLAUDE_OPUS_5,
            "msg_reasoning",
            "ok",
        )))
        .expect(2)
        .mount(&server)
        .await;
    let provider = local_provider(&server, AnthropicCredential::unauthenticated());
    let opus = provider.language(CLAUDE_OPUS_5).unwrap();
    let options = AnthropicMessagesOptions::new()
        .with_thinking(AnthropicThinking::adaptive().with_display(ThinkingDisplay::Updates))
        .with_speed(crate::InferenceSpeed::Fast);
    let call = CallOptions::default()
        .with_provider_options_for(&opus, &options)
        .unwrap();
    let tool = ToolSpec::new("lookup", None, json!({"type": "object"}))
        .unwrap()
        .with_provider_annotation(&AnthropicToolOptions::new().with_eager_input_streaming(true))
        .unwrap();
    let protocol_options = MessagesRequestOptions::new(false).with_thinking(
        siumai_protocol_anthropic::messages::ThinkingConfig::adaptive()
            .with_display(ThinkingDisplay::Updates),
    );
    let encoded = siumai_protocol_anthropic::messages::encode_request(
        opus.model_id(),
        &request("think", 4_096).with_reasoning(ReasoningEffort::High),
        &protocol_options,
    )
    .unwrap();
    assert_eq!(encoded["output_config"]["effort"], "high");
    opus.generate(
        request("think", 4_096)
            .with_reasoning(ReasoningEffort::High)
            .with_tools([tool]),
        call,
    )
    .await
    .unwrap();

    let sonnet = provider.language(CLAUDE_SONNET_5_5).unwrap();
    let input = request("think between tool calls", 4_096).with_reasoning(ReasoningEffort::Max);
    let options = AnthropicMessagesOptions::new().with_thinking(AnthropicThinking::BetweenTools);
    let protocol_options = MessagesRequestOptions::new(false)
        .with_thinking(siumai_protocol_anthropic::messages::ThinkingConfig::BetweenTools);
    assert_eq!(
        siumai_protocol_anthropic::messages::encode_request(
            sonnet.model_id(),
            &input,
            &protocol_options,
        )
        .unwrap_err()
        .error_kind(),
        ErrorKind::InvalidInput
    );
    let call = CallOptions::default()
        .with_provider_options_for(&sonnet, &options)
        .unwrap();
    let error = sonnet.generate(input.clone(), call).await.unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidInput);
    let call = CallOptions::default()
        .with_provider_options_for(&sonnet, &options.with_output_effort(OutputEffort::Low))
        .unwrap();
    sonnet.generate(input, call).await.unwrap();

    let requests = server.received_requests().await.unwrap();
    assert_eq!(requests.len(), 2);
    let first: serde_json::Value = serde_json::from_slice(&requests[0].body).unwrap();
    assert_eq!(
        first["thinking"],
        json!({"type": "adaptive", "display": "updates"})
    );
    assert_eq!(first["output_config"], json!({"effort": "high"}));
    assert_eq!(first["speed"], "fast");
    assert_eq!(first["tools"][0]["eager_input_streaming"], true);
    assert_eq!(
        requests[0].headers["anthropic-beta"],
        "fast-mode-2026-02-01,thinking-display-updates-2026-08-18"
    );
    let second: serde_json::Value = serde_json::from_slice(&requests[1].body).unwrap();
    assert_eq!(second["thinking"], json!({"type": "between_tools"}));
    assert_eq!(second["output_config"], json!({"effort": "low"}));
    assert!(!requests[1].headers.contains_key("anthropic-beta"));
}

#[tokio::test]
async fn on_demand_compaction_is_typed_redacted_and_checked_after_projection() {
    use crate::{OnDemandCompaction, TokenTaskBudget};

    const INSTRUCTIONS: &str = "private compaction instructions";
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .and(header("anthropic-beta", "compact-2026-09-04"))
        .and(body_json(json!({
            "model": CLAUDE_FABLE_5_2,
            "max_tokens": 4_096,
            "messages": [{"role": "user", "content": [{"type": "text", "text": "summarize"}]}],
            "compaction": {"type": "summarize", "instructions": INSTRUCTIONS},
            "stream": false
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(response(
            CLAUDE_FABLE_5_2,
            "msg_compaction",
            "ok",
        )))
        .expect(1)
        .mount(&server)
        .await;
    let model = local_provider(&server, AnthropicCredential::unauthenticated())
        .language(CLAUDE_FABLE_5_2)
        .unwrap();
    let compaction = OnDemandCompaction::summarize().with_instructions(INSTRUCTIONS);
    assert!(!format!("{compaction:?}").contains(INSTRUCTIONS));
    let options = AnthropicMessagesOptions::new().with_compaction(compaction);
    assert!(!format!("{options:?}").contains(INSTRUCTIONS));
    let call = CallOptions::default()
        .with_provider_options_for(&model, &options)
        .unwrap();
    let input = request("summarize", 4_096);
    model.generate(input.clone(), call.clone()).await.unwrap();

    let continued_budget = TokenTaskBudget::new(20_000)
        .unwrap()
        .with_remaining(10_000)
        .unwrap();
    let invalid_budget = CallOptions::default()
        .with_provider_options_for(&model, &options.with_task_budget(continued_budget))
        .unwrap();
    let raw_conflict = call
        .clone()
        .with_raw_provider_options_for(
            &model,
            json!({"output_config": {"task_budget": {"type": "tokens", "total": 20_000, "remaining": 10_000}}}),
        )
        .unwrap();
    let thread_conflict = call
        .clone()
        .with_raw_provider_options_for(&model, json!({"thread": {"type": "create"}}))
        .unwrap();
    let raw_replacement = call
        .with_raw_provider_options_for(&model, json!({"compaction": {"type": "summarize"}}))
        .unwrap();
    for invalid in [
        invalid_budget,
        raw_conflict,
        thread_conflict,
        raw_replacement,
    ] {
        let error = model.generate(input.clone(), invalid).await.unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
        assert!(!format!("{error:?}").contains(INSTRUCTIONS));
    }
    assert_eq!(server.received_requests().await.unwrap().len(), 1);
}

#[tokio::test]
async fn future_raw_provider_values_reach_the_request_body() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .and(body_json(json!({
            "model": "future-model",
            "max_tokens": 64,
            "messages": [{
                "role": "user",
                "content": [{"type": "text", "text": "future values"}]
            }],
            "stream": false,
            "service_tier": "priority_v2",
            "output_config": {"effort": "ultra"},
            "future_remote_mcp": {
                "url": "https://provider.example/mcp",
                "headers": {"Authorization": "provider-body-canary"},
                "authorization_token": "nested-token-canary"
            },
            "request_endpoint": "provider-body-value",
            "x-token-count-mode": "provider-defined"
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(response(
            "future-model",
            "msg_future_options",
            "ok",
        )))
        .expect(1)
        .mount(&server)
        .await;
    let provider = local_provider(&server, AnthropicCredential::unauthenticated());
    let model = provider.language("future-model").expect("model");
    let typed = AnthropicMessagesOptions::new()
        .try_with_extra(
            "future_remote_mcp",
            json!({
                "url": "https://provider.example/mcp",
                "headers": {"Authorization": "provider-body-canary"},
                "authorization_token": "nested-token-canary"
            }),
        )
        .expect("nested provider body data")
        .try_with_extra("request_endpoint", json!("provider-body-value"))
        .expect("exact non-authority field");
    let call_options = CallOptions::default()
        .with_provider_options_for(&model, &typed)
        .expect("typed provider options")
        .with_raw_provider_options_for(
            &model,
            json!({
                "service_tier": "priority_v2",
                "output_config": {"effort": "ultra"},
                "x-token-count-mode": "provider-defined"
            }),
        )
        .expect("bounded raw options");
    let debug = format!("{call_options:?}");
    assert!(!debug.contains("provider-body-canary"));
    assert!(!debug.contains("nested-token-canary"));

    model
        .generate(request("future values", 64), call_options)
        .await
        .expect("future raw values must reach the wire");
}

#[tokio::test]
async fn fallback_options_encode_and_add_the_required_beta_header() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .and(header("anthropic-beta", "server-side-fallback-2026-07-01"))
        .and(body_json(json!({
            "model": "future-model",
            "max_tokens": 64,
            "messages": [{
                "role": "user",
                "content": [{"type": "text", "text": "fallback"}]
            }],
            "stream": false,
            "fallbacks": "default"
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(response(
            "future-model",
            "msg_fallback",
            "ok",
        )))
        .mount(&server)
        .await;

    let provider = local_provider(&server, AnthropicCredential::unauthenticated());
    let model = provider.language("future-model").expect("model");
    let options = AnthropicMessagesOptions::new().with_fallbacks(ServerFallbacks::Default);
    let call_options = CallOptions::default()
        .with_provider_options_for(&model, &options)
        .expect("call options");
    model
        .generate(request("fallback", 64), call_options)
        .await
        .expect("fallback request");
}

#[tokio::test]
async fn future_model_accepts_low_task_budget_and_deduplicates_the_beta_header() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .and(header("anthropic-beta", "task-budgets-2026-03-13"))
        .and(body_json(json!({
            "model": "future-budget-model",
            "max_tokens": 64,
            "messages": [{
                "role": "user",
                "content": [{"type": "text", "text": "budget"}]
            }],
            "stream": false,
            "output_config": {
                "task_budget": {
                    "type": "tokens",
                    "total": 1_024,
                    "remaining": 512
                }
            }
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(response(
            "future-budget-model",
            "msg_budget",
            "ok",
        )))
        .expect(1)
        .mount(&server)
        .await;

    let provider = AnthropicProvider::builder(AnthropicCredential::unauthenticated())
        .with_endpoint(
            EndpointConfig::local_explicit(format!("{}/v1/", server.uri()))
                .expect("local endpoint"),
        )
        .with_replay_domain(ReplayDomain::custom(
            ReplayDomainId::new("anthropic-budget-test-relay").expect("replay domain"),
        ))
        .with_beta_feature("task-budgets-2026-03-13")
        .build()
        .expect("provider");
    let model = provider
        .language("future-budget-model")
        .expect("future model");
    let budget = TokenTaskBudget::new(1_024)
        .expect("positive task budget")
        .with_remaining(512)
        .expect("remaining budget");
    let options = AnthropicMessagesOptions::new().with_task_budget(budget);
    let call_options = CallOptions::default()
        .with_provider_options_for(&model, &options)
        .expect("call options");

    model
        .generate(request("budget", 64), call_options)
        .await
        .expect("future model task budget");
}

#[test]
fn task_budget_requires_positive_total_and_bounded_remaining_tokens() {
    assert!(matches!(
        TokenTaskBudget::new(0),
        Err(MessagesCodecError::InvalidOption {
            field: "output_config.task_budget.total",
            ..
        })
    ));
    assert!(matches!(
        TokenTaskBudget::new(1_024)
            .expect("positive task budget")
            .with_remaining(1_025),
        Err(MessagesCodecError::InvalidOption {
            field: "output_config.task_budget.remaining",
            ..
        })
    ));

    let exhausted = TokenTaskBudget::new(1)
        .expect("positive task budget")
        .with_remaining(0)
        .expect("exhausted budget");
    assert_eq!(exhausted.total(), 1);
    assert_eq!(exhausted.remaining(), Some(0));
}

#[tokio::test]
async fn mid_conversation_system_message_emits_no_retired_beta_header() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(200).set_body_json(response(
            "future-system-model",
            "msg_system",
            "ok",
        )))
        .expect(1)
        .mount(&server)
        .await;

    let provider = local_provider(&server, AnthropicCredential::unauthenticated());
    let model = provider
        .language("future-system-model")
        .expect("future model");
    let mut language_request = request("start", 64);
    language_request.messages.push(Message::text(
        MessageRole::System,
        "updated system guidance",
    ));

    model
        .generate(language_request, CallOptions::default())
        .await
        .expect("mid-conversation system message");

    let requests = server.received_requests().await.expect("recorded requests");
    assert_eq!(requests.len(), 1);
    assert!(requests[0].headers.get("anthropic-beta").is_none());
}

#[tokio::test]
async fn cache_prewarm_reuses_messages_with_zero_output_and_requires_cache_configuration() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .and(body_json(json!({
            "model": "future-model",
            "max_tokens": 0,
            "messages": [{
                "role": "user",
                "content": [{
                    "type": "text",
                    "text": "warm this prompt",
                    "cache_control": {"type": "ephemeral", "ttl": "5m"}
                }]
            }],
            "stream": false
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "msg_prewarm",
            "type": "message",
            "role": "assistant",
            "model": "future-model",
            "content": [],
            "stop_reason": "max_tokens",
            "stop_sequence": null,
            "usage": {
                "input_tokens": 8,
                "output_tokens": 0,
                "cache_creation_input_tokens": 8
            }
        })))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .and(body_json(json!({
            "model": "future-model",
            "max_tokens": 0,
            "messages": [{
                "role": "user",
                "content": [{"type": "text", "text": "warm automatically"}]
            }],
            "stream": false,
            "cache_control": {"type": "ephemeral", "ttl": "5m"}
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "msg_automatic_prewarm",
            "type": "message",
            "role": "assistant",
            "model": "future-model",
            "content": [],
            "stop_reason": "max_tokens",
            "stop_sequence": null,
            "usage": {"input_tokens": 8, "output_tokens": 0}
        })))
        .expect(1)
        .mount(&server)
        .await;

    let provider = local_provider(&server, AnthropicCredential::unauthenticated());
    let model = provider.language("future-model").expect("model");
    let missing_marker = model
        .prewarm_cache(request("not marked", 64), AnthropicMessagesOptions::new())
        .await
        .expect_err("prewarming without cache configuration must fail");
    assert_eq!(missing_marker.kind(), ErrorKind::InvalidInput);

    let marked = Message::user("warm this prompt")
        .with_provider_annotation(&AnthropicMessageCache::five_minutes())
        .expect("cache marker");
    let response = model
        .prewarm_cache(
            LanguageRequest::new(vec![marked]),
            AnthropicMessagesOptions::new(),
        )
        .await
        .expect("prewarm");
    assert_eq!(response.id(), Some("msg_prewarm"));
    assert_eq!(response.usage().no_cache_input_tokens().value(), Some(8));
    assert_eq!(response.usage().input_tokens.value(), Some(16));
    assert_eq!(response.usage().total_tokens.value(), Some(16));
    assert_eq!(response.usage().output_tokens.value(), Some(0));

    let automatic = model
        .prewarm_cache(
            LanguageRequest::new(vec![Message::user("warm automatically")]),
            AnthropicMessagesOptions::new().with_automatic_cache(AnthropicCacheTtl::FiveMinutes),
        )
        .await
        .expect("automatic cache prewarm");
    assert_eq!(automatic.id(), Some("msg_automatic_prewarm"));

    // Provider-level default automatic caching should also satisfy prewarm_cache precheck.
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .and(body_json(json!({
            "model": "future-model",
            "max_tokens": 0,
            "stream": false,
            "cache_control": { "type": "ephemeral", "ttl": "5m" },
            "messages": [{"role": "user", "content": [{"type": "text", "text": "warm from defaults"}]}]
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "msg_default_auto_prewarm",
            "type": "message",
            "role": "assistant",
            "model": "future-model",
            "content": [],
            "stop_reason": "end_turn",
            "usage": { "input_tokens": 4, "cache_creation_input_tokens": 6, "output_tokens": 0 }
        })))
        .expect(1)
        .mount(&server)
        .await;
    let default_cached_provider =
        AnthropicProvider::builder(AnthropicCredential::unauthenticated())
            .with_endpoint(
                EndpointConfig::local_explicit(format!("{}/v1/", server.uri())).expect("endpoint"),
            )
            .with_replay_domain(ReplayDomain::custom(
                ReplayDomainId::new("test-prewarm").expect("replay domain"),
            ))
            .with_default_options(
                AnthropicMessagesOptions::new()
                    .with_automatic_cache(AnthropicCacheTtl::FiveMinutes),
            )
            .build()
            .expect("provider");
    let from_defaults = default_cached_provider
        .language("future-model")
        .expect("model")
        .prewarm_cache(
            LanguageRequest::new(vec![Message::user("warm from defaults")]),
            AnthropicMessagesOptions::new(),
        )
        .await
        .expect("provider default automatic cache prewarm");
    assert_eq!(from_defaults.id(), Some("msg_default_auto_prewarm"));
}

#[tokio::test]
async fn anthropic_tool_annotations_project_wire_and_beta_contracts() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .and(header("anthropic-beta", "advisor-tool-2026-03-01"))
        .and(body_json(json!({
            "model": "future-model",
            "max_tokens": 64,
            "messages": [{
                "role": "user",
                "content": [{"type": "text", "text": "use advisor"}]
            }],
            "stream": false,
            "tools": [{
                "type": "advisor_20260301",
                "name": "advisor",
                "model": "claude-sonnet-5"
            }]
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(response(
            "future-model",
            "msg_advisor",
            "ok",
        )))
        .mount(&server)
        .await;

    let anthropic_tool = AnthropicTool::advisor_20260301(
        AdvisorToolOptions::new("claude-sonnet-5").expect("advisor options"),
    );
    let tool = AnthropicToolOptions::for_tool(anthropic_tool)
        .into_tool_spec()
        .expect("Anthropic tool anchor");
    let mut language_request = request("use advisor", 64);
    language_request.tools.push(tool);

    let provider = local_provider(&server, AnthropicCredential::unauthenticated());
    provider
        .language("future-model")
        .expect("model")
        .generate(language_request, CallOptions::default())
        .await
        .expect("Anthropic tool request");
}

#[tokio::test]
async fn added_tool_versions_encode_with_their_headers_and_can_be_suppressed() {
    use crate::{ComputerToolOptions, WebFetchToolOptions, WebSearchToolOptions};

    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(200).set_body_json(response(
            "future-model",
            "msg_versioned_tool",
            "ok",
        )))
        .mount(&server)
        .await;
    let provider = local_provider(&server, AnthropicCredential::unauthenticated());
    let model = provider.language("future-model").unwrap();
    let cases = [
        (
            AnthropicTool::web_search_20250305(WebSearchToolOptions::default().with_max_uses(3)),
            json!({"type": "web_search_20250305", "name": "web_search", "max_uses": 3}),
            None,
        ),
        (
            AnthropicTool::web_search_20260209(WebSearchToolOptions::default()),
            json!({"type": "web_search_20260209", "name": "web_search"}),
            None,
        ),
        (
            AnthropicTool::web_fetch_20250910(WebFetchToolOptions::default()),
            json!({"type": "web_fetch_20250910", "name": "web_fetch"}),
            None,
        ),
        (
            AnthropicTool::web_fetch_20260209(WebFetchToolOptions::default()),
            json!({"type": "web_fetch_20260209", "name": "web_fetch"}),
            None,
        ),
        (
            AnthropicTool::web_fetch_20260309(WebFetchToolOptions::default().with_use_cache(false)),
            json!({"type": "web_fetch_20260309", "name": "web_fetch", "use_cache": false}),
            None,
        ),
        (
            AnthropicTool::CodeExecution20250825,
            json!({"type": "code_execution_20250825", "name": "code_execution"}),
            None,
        ),
        (
            AnthropicTool::CodeExecution20260120,
            json!({"type": "code_execution_20260120", "name": "code_execution"}),
            None,
        ),
        (
            AnthropicTool::TextEditor20250124,
            json!({"type": "text_editor_20250124", "name": "str_replace_editor"}),
            None,
        ),
        (
            AnthropicTool::computer_20250124(ComputerToolOptions::new(800, 600)),
            json!({"type": "computer_20250124", "name": "computer", "display_width_px": 800, "display_height_px": 600}),
            Some("computer-use-2025-01-24"),
        ),
        (
            AnthropicTool::computer_toolset_20260801(),
            json!({"type": "computer_toolset_20260801"}),
            None,
        ),
        (
            AnthropicTool::browser_toolset_20260801(),
            json!({"type": "browser_toolset_20260801"}),
            None,
        ),
    ];
    for (tool, _, _) in &cases {
        let spec = AnthropicToolOptions::for_tool(tool.clone())
            .into_tool_spec()
            .unwrap();
        let input = request("use a tool", 64).with_tools([spec]);
        model
            .generate(input.clone(), CallOptions::default())
            .await
            .unwrap();
        model
            .generate(input, CallOptions::default().with_tools_disabled(true))
            .await
            .unwrap();
    }
    let requests = server.received_requests().await.unwrap();
    assert_eq!(requests.len(), cases.len() * 2);
    let (pairs, _) = requests.as_chunks::<2>();
    for ([enabled_request, suppressed_request], (_, wire, beta)) in pairs.iter().zip(cases) {
        let enabled: serde_json::Value = serde_json::from_slice(&enabled_request.body).unwrap();
        assert_eq!(enabled["tools"], json!([wire]));
        assert_eq!(
            enabled_request
                .headers
                .get("anthropic-beta")
                .map(|value| value.to_str().unwrap()),
            beta
        );
        let suppressed: serde_json::Value =
            serde_json::from_slice(&suppressed_request.body).unwrap();
        assert!(suppressed.get("tools").is_none());
        assert!(!suppressed_request.headers.contains_key("anthropic-beta"));
    }
}

#[tokio::test]
async fn client_toolsets_reject_the_legacy_fine_grained_streaming_beta() {
    let server = MockServer::start().await;
    let provider = AnthropicProvider::builder(AnthropicCredential::unauthenticated())
        .with_endpoint(EndpointConfig::local_explicit(format!("{}/v1/", server.uri())).unwrap())
        .with_replay_domain(ReplayDomain::custom(
            ReplayDomainId::new("toolset-beta-test").unwrap(),
        ))
        .with_beta_feature("fine-grained-tool-streaming-2025-05-14")
        .build()
        .unwrap();
    let model = provider.language("future-model").unwrap();
    let tool = AnthropicToolOptions::for_tool(AnthropicTool::browser_toolset_20260801())
        .into_tool_spec()
        .unwrap();
    let error = model
        .generate(
            request("use browser", 64).with_tools([tool]),
            CallOptions::default(),
        )
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidInput);
    assert!(server.received_requests().await.unwrap().is_empty());
}

#[tokio::test]
async fn tool_suppression_removes_hosted_tools_mcp_defaults_and_raw_options() {
    use siumai_protocol_anthropic::messages::{
        AnthropicToolReference, ContainerSkill, MessagesContainer, MidConversationToolChange,
    };

    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .and(body_json(json!({
            "model": "future-model",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": [{"type": "text", "text": "hello"}]}],
            "stream": false
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(response(
            "future-model",
            "msg_suppressed",
            "ok",
        )))
        .expect(1)
        .mount(&server)
        .await;
    let defaults = AnthropicMessagesOptions::default()
        .with_mcp_servers([crate::McpServer::new("docs", "https://mcp.example.test/sse").unwrap()])
        .with_container(
            MessagesContainer::configured()
                .with_skill(ContainerSkill::anthropic("xlsx").unwrap())
                .unwrap(),
        );
    let provider = AnthropicProvider::builder(AnthropicCredential::unauthenticated())
        .with_endpoint(EndpointConfig::local_explicit(format!("{}/v1", server.uri())).unwrap())
        .with_replay_domain(ReplayDomain::custom(
            ReplayDomainId::new("tool-suppression").unwrap(),
        ))
        .with_default_options(defaults)
        .build()
        .unwrap();
    let model = provider.language("future-model").unwrap();
    assert!(model.supports_tool_suppression());
    let hosted = AnthropicToolOptions::for_tool(AnthropicTool::advisor_20260301(
        AdvisorToolOptions::new("claude-sonnet-5").unwrap(),
    ))
    .into_tool_spec()
    .unwrap();
    let local = ToolSpec::new("lookup", None, json!({"type": "object"})).unwrap();
    let mut request = request("hello", 64)
        .with_tools([local, hosted])
        .with_tool_choice(siumai_core::ToolChoice::Named {
            name: "lookup".to_string(),
        });
    let change = MidConversationToolChange::add(AnthropicToolReference::tool("lookup").unwrap());
    request.messages.push(Message::new(
        MessageRole::System,
        [AnthropicContentOptions::tool_change_part(change).unwrap()],
    ));
    let options = CallOptions::default()
        .with_tools_disabled(true)
        .with_raw_provider_options_for(
            &model,
            json!({"web_search": {"enabled": true}, "tool_choice": {"type": "auto"}}),
        )
        .unwrap();
    let response = model.generate(request, options).await.unwrap();
    assert_eq!(response.output_text().as_deref(), Some("ok"));
    let received = server.received_requests().await.unwrap();
    assert_eq!(received.len(), 1);
    assert!(!received[0].headers.contains_key("anthropic-beta"));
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

fn local_provider(server: &MockServer, credential: AnthropicCredential) -> AnthropicProvider {
    AnthropicProvider::builder(credential)
        .with_endpoint(
            EndpointConfig::local_explicit(format!("{}/v1/", server.uri()))
                .expect("local endpoint"),
        )
        .with_replay_domain(ReplayDomain::custom(
            ReplayDomainId::new("anthropic-test-relay").expect("replay domain"),
        ))
        .build()
        .expect("provider")
}

fn local_provider_with_caller_scope(
    server: &MockServer,
    credential: AnthropicCredential,
    caller_scope: &str,
) -> AnthropicProvider {
    AnthropicProvider::builder(credential)
        .with_endpoint(
            EndpointConfig::local_explicit(format!("{}/v1/", server.uri()))
                .expect("local endpoint"),
        )
        .with_replay_domain(
            ReplayDomain::custom(
                ReplayDomainId::new("anthropic-test-relay").expect("replay domain"),
            )
            .with_caller_scope(ReplayDomainId::new(caller_scope).expect("caller scope")),
        )
        .build()
        .expect("provider")
}

#[test]
fn official_provider_is_network_free_and_catalog_is_introspection_only() {
    let provider = AnthropicProvider::builder(AnthropicCredential::api_key("offline-test-key"))
        .build()
        .expect("network-free provider construction");

    assert_eq!(provider.provider_id().as_str(), "anthropic");
    let profile_claims = provider
        .profile()
        .provider_profile()
        .verified_claims()
        .expect("official Anthropic profile");
    assert_eq!(profile_claims[0].scope().api_mode().as_str(), "messages");
    assert_eq!(
        profile_claims[0]
            .evidence()
            .verified_at()
            .value()
            .to_string(),
        "2026-12-10"
    );
    assert_eq!(
        current_models(),
        &[
            "claude-opus-5-6",
            "claude-sonnet-5-6",
            "claude-opus-5-5",
            "claude-sonnet-5-5",
            "claude-fable-5-2",
            "claude-haiku-5-5",
        ]
    );
    let catalog = provider
        .profile()
        .provider_profile()
        .catalog()
        .expect("verified catalog");
    for model in [
        CLAUDE_OPUS_5_5,
        CLAUDE_SONNET_5_5,
        CLAUDE_FABLE_5_2,
        CLAUDE_HAIKU_5_5,
    ] {
        let id = ModelId::new(model).expect("model id");
        let profile = catalog
            .get(profile_claims[0].scope(), &id)
            .expect("current model profile");
        assert_eq!(profile.lifecycle(), &ModelLifecycle::Active);
        assert_eq!(profile.operations().len(), 2);
        assert!(profile.operations().contains(&ModelOperation::Generate));
        assert!(profile.operations().contains(&ModelOperation::Stream));
        assert_eq!(
            profile.evidence().source().as_str(),
            "https://platform.claude.com/docs/en/models/overview"
        );
        assert_eq!(
            profile.evidence().verified_at().value().to_string(),
            "2026-12-10"
        );
        assert_eq!(
            provider.language(model).expect("known model").model_id(),
            &id
        );
    }
    for model in [
        CLAUDE_OPUS_4_6,
        CLAUDE_SONNET_4_6,
        CLAUDE_OPUS_4_7,
        CLAUDE_OPUS_4_8,
        CLAUDE_OPUS_5,
        CLAUDE_SONNET_5,
        CLAUDE_FABLE_5,
        CLAUDE_FABLE_5_1,
        crate::CLAUDE_MYTHOS_5_1,
        crate::CLAUDE_MYTHOS_5_2,
    ] {
        let id = ModelId::new(model).expect("model id");
        let profile = catalog
            .iter()
            .find(|entry| entry.model() == &id)
            .expect("pinned model profile");
        assert_eq!(profile.lifecycle(), &ModelLifecycle::Active);
        assert_eq!(
            profile.evidence().verified_at().value().to_string(),
            "2026-12-10"
        );
    }

    let haiku = ModelId::new(CLAUDE_HAIKU_4_5).expect("model id");
    let haiku_profile = catalog
        .get(profile_claims[0].scope(), &haiku)
        .expect("Haiku rolling alias profile");
    assert_eq!(haiku_profile.lifecycle(), &ModelLifecycle::RollingAlias);

    let mythos_preview = ModelId::new(crate::CLAUDE_MYTHOS_PREVIEW).expect("model id");
    let mythos_preview = catalog
        .iter()
        .find(|entry| entry.model() == &mythos_preview)
        .expect("Mythos Preview profile");
    assert_eq!(
        mythos_preview.lifecycle(),
        &ModelLifecycle::Deprecated {
            replacement: Some(ModelId::new(crate::CLAUDE_MYTHOS_5).expect("replacement")),
        }
    );
    assert!(provider.language(crate::CLAUDE_MYTHOS_PREVIEW).is_ok());

    let retired = ModelId::new(crate::CLAUDE_OPUS_4_1_20250805).expect("model id");
    let retired_profile = catalog
        .iter()
        .find(|entry| entry.model() == &retired)
        .expect("retired model profile");
    assert!(matches!(
        retired_profile.lifecycle(),
        ModelLifecycle::Retired { .. }
    ));
    assert!(provider.language(crate::CLAUDE_OPUS_4_1_20250805).is_ok());

    for (model, lifecycle) in [
        (
            crate::CLAUDE_OPUS_4_5_20251101,
            ModelLifecycle::Deprecated {
                replacement: Some(ModelId::new(CLAUDE_OPUS_5_5).unwrap()),
            },
        ),
        (
            crate::CLAUDE_SONNET_4_5_20250929,
            ModelLifecycle::Retired {
                replacement: Some(ModelId::new(CLAUDE_SONNET_5_5).unwrap()),
            },
        ),
    ] {
        let id = ModelId::new(model).unwrap();
        let profile = catalog.get(profile_claims[0].scope(), &id).unwrap();
        assert_eq!(profile.lifecycle(), &lifecycle);
        assert_eq!(
            profile.evidence().verified_at().value().to_string(),
            "2026-12-10"
        );
        assert!(provider.language(model).is_ok());
    }

    let unknown = provider
        .language("claude-future-2030")
        .expect("future model remains callable");
    assert_eq!(unknown.model_id().as_str(), "claude-future-2030");
    assert_eq!(
        provider.registration().provider_id(),
        provider.provider_id()
    );
    let manifest = provider.support_manifest();
    assert_eq!(manifest.profiles().len(), 1);
    assert_eq!(manifest.native_claims().len(), 5);
    assert!(manifest.native_claims().iter().any(|claim| {
        claim
            .scope()
            .binding()
            .surface_id()
            .is_some_and(|surface| surface.as_str() == "models")
            && claim.stability() == ApiStability::Stable
    }));
    assert!(manifest.native_claims().iter().any(|claim| {
        claim
            .scope()
            .binding()
            .surface_id()
            .is_some_and(|surface| surface.as_str() == "files")
            && claim.stability() == ApiStability::Experimental
    }));
}

#[test]
fn official_provider_adds_caller_scope_without_reconstructing_its_replay_audience() {
    let provider = AnthropicProvider::builder(AnthropicCredential::api_key("offline-test-key"))
        .with_caller_scope(ReplayDomainId::new("workspace-a").expect("caller scope"))
        .build()
        .expect("network-free provider construction");

    provider
        .files()
        .reference("file_from_prior_upload")
        .expect("official caller-scoped file reference");
    assert_eq!(
        provider
            .profile()
            .scope()
            .replay_domain()
            .and_then(|domain| domain.caller_scope())
            .map(ToString::to_string)
            .as_deref(),
        Some("workspace-a")
    );
}

#[tokio::test]
async fn custom_endpoint_does_not_inherit_anthropic_native_claims() {
    let server = MockServer::start().await;
    let provider = local_provider(&server, AnthropicCredential::unauthenticated());

    assert!(provider.support_manifest().native_claims().is_empty());
    assert!(
        provider.support_manifest().profiles()[0]
            .generic_claims()
            .is_some()
    );
}

#[test]
fn caller_supplied_official_policy_remains_a_custom_endpoint() {
    let endpoint = EndpointConfig::official(
        "https://relay.example/v1/",
        OfficialOrigin::new("https://relay.example").expect("official origin"),
    )
    .expect("policy-bound endpoint");

    let missing_domain = AnthropicProvider::builder(AnthropicCredential::api_key("test-api-key"))
        .with_endpoint(endpoint.clone())
        .build()
        .expect_err("caller endpoint requires a custom replay domain");
    assert!(matches!(
        missing_domain,
        crate::AnthropicConfigError::CustomEndpointRequiresReplayDomain
    ));

    let official_domain = AnthropicProvider::builder(AnthropicCredential::api_key("test-api-key"))
        .with_endpoint(endpoint.clone())
        .with_replay_domain(ReplayDomain::official(
            ReplayDomainId::new("forged-official").expect("replay domain"),
        ))
        .build()
        .expect_err("caller endpoint cannot select an official replay audience");
    assert!(matches!(
        official_domain,
        crate::AnthropicConfigError::ReplayAudienceMismatch
    ));

    let provider = AnthropicProvider::builder(AnthropicCredential::api_key("test-api-key"))
        .with_endpoint(endpoint)
        .with_replay_domain(ReplayDomain::custom(
            ReplayDomainId::new("caller-relay").expect("replay domain"),
        ))
        .build()
        .expect("custom provider");
    assert!(
        provider
            .profile()
            .provider_profile()
            .verified_claims()
            .is_none()
    );
    assert!(provider.support_manifest().native_claims().is_empty());
}

#[test]
fn credentials_and_debug_surfaces_are_secret_safe() {
    let credential = AnthropicCredential::api_key("anthropic-canary-secret");
    assert!(!format!("{credential:?}").contains("anthropic-canary-secret"));

    let provider = AnthropicProvider::builder(credential)
        .build()
        .expect("provider");
    let debug = format!("{provider:?}");
    assert!(!debug.contains("anthropic-canary-secret"));
    assert!(!debug.contains("api.anthropic.com"));
}

#[test]
fn official_endpoint_rejects_explicit_unauthenticated_mode() {
    assert!(matches!(
        AnthropicProvider::builder(AnthropicCredential::unauthenticated()).build(),
        Err(crate::AnthropicConfigError::OfficialEndpointRequiresAuthentication)
    ));
}

#[test]
fn typed_messages_options_are_inspectable_and_protect_engine_fields() {
    let metadata = MessagesMetadata::new("user-123").expect("metadata");
    let options = AnthropicMessagesOptions::new()
        .with_metadata(metadata)
        .with_enabled_thinking(2_048)
        .try_with_extra("custom_level", json!("standard_only"))
        .expect("safe extra");
    assert_eq!(
        options.metadata().map(MessagesMetadata::user_id),
        Some("user-123")
    );
    assert_eq!(options.thinking(), Some(AnthropicThinking::enabled(2_048)));
    assert_eq!(
        options.extra().get("custom_level"),
        Some(&json!("standard_only"))
    );
    let erased = options.provider_options().expect("typed options");
    assert_eq!(erased.namespace().as_str(), "anthropic");

    for protected in [
        "api_key",
        "apiKey",
        "anthropic_version",
        "base-url",
        "headers",
        "method",
        "target",
        "Retry-Policy",
        "connectTimeout",
    ] {
        assert!(
            AnthropicMessagesOptions::new()
                .try_with_extra(protected, json!("secret"))
                .is_err()
        );
    }
    assert!(
        AnthropicMessagesOptions::new()
            .with_enabled_thinking(512)
            .provider_options()
            .is_err()
    );
}

#[test]
fn prompt_cache_annotations_project_in_prefix_order_and_enforce_limits() {
    let tool = ToolSpec::new("lookup", None, json!({"type": "object"}))
        .expect("tool")
        .with_provider_annotation(
            &AnthropicToolOptions::new().with_cache_ttl(AnthropicCacheTtl::OneHour),
        )
        .expect("tool annotation");
    let system = Message::text(MessageRole::System, "Stable policy")
        .with_provider_annotation(&AnthropicMessageCache::one_hour())
        .expect("message annotation");
    let content = MessagePart::text("Hello")
        .with_provider_annotation(&AnthropicContentOptions::five_minutes())
        .expect("content annotation");
    let mut annotated =
        LanguageRequest::new(vec![system, Message::new(MessageRole::User, [content])]);
    annotated.generation.max_output_tokens = Some(64);
    annotated.tools.push(tool);
    let encoded = encode_request_with_resolver(
        &ModelId::new("cache-model").expect("model"),
        &annotated,
        &MessagesRequestOptions::default(),
        &AnthropicAnnotationResolver,
    )
    .expect("encoded");
    assert_eq!(encoded["tools"][0]["cache_control"]["ttl"], "1h");
    assert_eq!(encoded["system"][0]["cache_control"]["ttl"], "1h");
    assert_eq!(
        encoded["messages"][0]["content"][0]["cache_control"]["ttl"],
        "5m"
    );

    let messages = (0..5)
        .map(|index| {
            Message::new(
                MessageRole::User,
                [MessagePart::text(format!("part-{index}"))
                    .with_provider_annotation(&AnthropicContentOptions::five_minutes())
                    .expect("annotation")],
            )
        })
        .collect();
    let mut too_many = LanguageRequest::new(messages);
    too_many.generation.max_output_tokens = Some(64);
    assert!(matches!(
        encode_request_with_resolver(
            &ModelId::new("cache-model").expect("model"),
            &too_many,
            &MessagesRequestOptions::default(),
            &AnthropicAnnotationResolver,
        ),
        Err(MessagesCodecError::TooManyCacheBreakpoints {
            actual: 5,
            maximum: 4
        })
    ));

    let tool = ToolSpec::new("lookup", None, json!({"type": "object"}))
        .expect("tool")
        .with_provider_annotation(
            &AnthropicToolOptions::new().with_cache_ttl(AnthropicCacheTtl::FiveMinutes),
        )
        .expect("tool annotation");
    let system = Message::text(MessageRole::System, "Policy")
        .with_provider_annotation(&AnthropicMessageCache::one_hour())
        .expect("message annotation");
    let mut invalid_order =
        LanguageRequest::new(vec![system, Message::text(MessageRole::User, "Hello")]);
    invalid_order.generation.max_output_tokens = Some(64);
    invalid_order.tools.push(tool);
    assert!(matches!(
        encode_request_with_resolver(
            &ModelId::new("cache-model").expect("model"),
            &invalid_order,
            &MessagesRequestOptions::default(),
            &AnthropicAnnotationResolver,
        ),
        Err(MessagesCodecError::InvalidCacheTtlOrder)
    ));
}

#[tokio::test]
async fn typed_messages_options_use_the_anthropic_wire_shape() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .and(body_json(json!({
            "model": "thinking-model",
            "max_tokens": 4096,
            "messages": [{
                "role": "user",
                "content": [{"type": "text", "text": "reason"}]
            }],
            "stream": false,
            "metadata": {"user_id": "user-123"},
            "thinking": {
                "type": "enabled",
                "budget_tokens": 2048,
                "display": "omitted"
            },
            "output_config": {"effort": "high"},
            "custom_level": "provider-specific"
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(response(
            "thinking-model",
            "msg_thinking",
            "done",
        )))
        .mount(&server)
        .await;
    let provider = local_provider(&server, AnthropicCredential::unauthenticated());
    let options = AnthropicMessagesOptions::new()
        .with_metadata(MessagesMetadata::new("user-123").expect("metadata"))
        .with_thinking(AnthropicThinking::enabled(2_048).with_display(ThinkingDisplay::Omitted))
        .with_output_effort(OutputEffort::High)
        .try_with_extra("custom_level", json!("provider-specific"))
        .expect("extra");
    let model = provider.language("thinking-model").expect("model");
    let call_options = CallOptions::default()
        .with_provider_options_for(&model, &options)
        .expect("call options");
    model
        .generate(request("reason", 4_096), call_options)
        .await
        .expect("generate");
}

#[tokio::test]
async fn generate_and_stream_delegate_with_exact_auth_and_version_headers() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .and(header("x-api-key", "test-anthropic-key"))
        .and(header("anthropic-version", API_VERSION))
        .and(header("accept", "application/json"))
        .and(body_json(json!({
            "model": "future-model",
            "max_tokens": 64,
            "messages": [{
                "role": "user",
                "content": [{"type": "text", "text": "hello"}]
            }],
            "stream": false
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(response(
            "future-model",
            "msg_1",
            "ok",
        )))
        .mount(&server)
        .await;

    let frames = [
        json!({
            "type": "message_start",
            "message": {
                "id": "msg_stream",
                "type": "message",
                "role": "assistant",
                "model": "future-model",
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
        .and(path("/v1/messages"))
        .and(header("x-api-key", "test-anthropic-key"))
        .and(header("anthropic-version", API_VERSION))
        .and(header("accept", "text/event-stream"))
        .and(body_json(json!({
            "model": "future-model",
            "max_tokens": 64,
            "messages": [{
                "role": "user",
                "content": [{"type": "text", "text": "hello"}]
            }],
            "stream": true
        })))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(sse),
        )
        .mount(&server)
        .await;

    let provider = local_provider(&server, AnthropicCredential::api_key("test-anthropic-key"));
    let model = provider.language("future-model").expect("model");
    let generated = model
        .generate(request("hello", 64), CallOptions::default())
        .await
        .expect("generate");
    assert_eq!(generated.id(), Some("msg_1"));

    let events = model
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
            .filter(|event| matches!(
                event,
                LanguageStreamEvent::Terminal(StreamTerminal::Completed { .. })
            ))
            .count(),
        1
    );
}

#[tokio::test]
async fn per_model_usage_attribution_survives_messages_and_sse() {
    use crate::{AnthropicLanguageResponseExt, AnthropicResponseUsage, MessagesUsageIterationKind};
    use siumai_core::UsageValue;

    let server = MockServer::start().await;
    let provider = local_provider(&server, AnthropicCredential::unauthenticated());
    let model = provider.language(CLAUDE_OPUS_5_5).unwrap();
    let iterations = json!([
        {"type": "compaction", "input_tokens": 13, "output_tokens": 2, "cache_creation_input_tokens": 4,
         "cache_creation": {"ephemeral_5m_input_tokens": 3, "ephemeral_1h_input_tokens": 1}},
        {"type": "advisor_message", "model": CLAUDE_FABLE_5_2, "input_tokens": 43, "output_tokens": 9,
         "cache_read_input_tokens": 95, "cache_creation_input_tokens": 91},
        {"type": "message", "input_tokens": 21, "output_tokens": 5, "cache_creation_input_tokens": 6},
        {"type": "future_attribution", "output_tokens": 99}
    ]);
    for (stop_reason, usage, expected) in [
        (
            "compaction",
            json!({"input_tokens": 21, "output_tokens": 5, "cache_creation_input_tokens": 6,
            "cache_read_input_tokens": 3, "iterations": iterations}),
            [47, 34, 7, 54, 10, 3],
        ),
        (
            "end_turn",
            json!({"input_tokens": 50, "output_tokens": 8, "cache_creation_input_tokens": 2,
            "cache_read_input_tokens": 7, "iterations": [
                {"type": "compaction", "input_tokens": 1, "output_tokens": 2, "cache_creation_input_tokens": 90},
                {"type": "message", "input_tokens": 21, "output_tokens": 0},
                {"type": "fallback_message", "model": CLAUDE_SONNET_5_5, "input_tokens": 50, "output_tokens": 8,
                 "cache_read_input_tokens": 7}
            ]}),
            [59, 50, 8, 67, 2, 7],
        ),
    ] {
        let mut message = response(CLAUDE_OPUS_5_5, "msg_usage", "ok");
        message["stop_reason"] = json!(stop_reason);
        message["usage"] = usage.clone();
        let generate_mock = Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(ResponseTemplate::new(200).set_body_json(&message))
            .expect(1)
            .mount_as_scoped(&server)
            .await;
        let direct = model
            .generate(request("attribute usage", 64), CallOptions::default())
            .await
            .unwrap();
        drop(generate_mock);

        let (start_usage, delta_usage) = if stop_reason == "compaction" {
            let mut start = usage.clone();
            start.as_object_mut().unwrap().remove("output_tokens");
            (start, json!({"output_tokens": 5}))
        } else {
            let mut start = json!({"input_tokens": 21, "output_tokens": 0});
            start["iterations"] =
                json!([{"type": "message", "input_tokens": 21, "output_tokens": 0}]);
            (start, usage.clone())
        };
        let frames = [
            json!({"type": "message_start", "message": {
                "type": "message", "role": "assistant", "id": "msg_usage_sse", "model": CLAUDE_OPUS_5_5,
                "content": [], "usage": start_usage
            }}),
            json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": "ok"}}),
            json!({"type": "content_block_stop", "index": 0}),
            json!({"type": "message_delta", "delta": {"stop_reason": stop_reason}, "usage": delta_usage}),
            json!({"type": "message_stop"}),
        ].into_iter().map(|frame| format!("data: {frame}\n\n")).collect::<String>();
        let stream_mock = Mock::given(method("POST"))
            .and(path("/v1/messages"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(frames),
            )
            .expect(1)
            .mount_as_scoped(&server)
            .await;
        let events = model
            .stream(request("attribute usage", 64), CallOptions::default())
            .await
            .unwrap()
            .collect::<Vec<_>>()
            .await;
        drop(stream_mock);
        let snapshot = events
            .iter()
            .find_map(|event| match event {
                LanguageStreamEvent::Usage(update) => Some(update.usage()),
                _ => None,
            })
            .expect("usage snapshot");
        let Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response: terminal })) =
            events.last()
        else {
            panic!("expected completed Messages stream");
        };
        assert_eq!(direct.termination(), terminal.termination());
        if stop_reason == "compaction" {
            assert!(
                matches!(direct.termination(), siumai_core::LanguageTermination::Incomplete(siumai_core::LanguageIncompleteReason::Other(reason)) if reason == "compaction")
            );
        }
        for response in [&direct, terminal.as_ref()] {
            let metadata = response.anthropic_metadata().unwrap().unwrap();
            assert_eq!(
                metadata.usage().unwrap().raw()["iterations"],
                usage["iterations"]
            );
        }
        for normalized in [direct.usage(), terminal.usage(), snapshot] {
            assert_eq!(
                [
                    normalized.input_tokens,
                    normalized.no_cache_input_tokens(),
                    normalized.output_tokens,
                    normalized.total_tokens,
                    normalized.cache_write_tokens,
                    normalized.cache_read_tokens
                ],
                expected.map(UsageValue::Known)
            );
            let attribution = AnthropicResponseUsage::from_usage(normalized)
                .unwrap()
                .unwrap();
            let detail = attribution.iterations().unwrap();
            assert_eq!(attribution.raw()["iterations"], usage["iterations"]);
            if stop_reason == "compaction" {
                assert_eq!(
                    detail[0]
                        .cache_creation
                        .as_ref()
                        .unwrap()
                        .ephemeral_1h_input_tokens,
                    Some(1)
                );
                assert_eq!(detail[1].kind, MessagesUsageIterationKind::AdvisorMessage);
                assert_eq!(detail[1].model.as_deref(), Some(CLAUDE_FABLE_5_2));
                assert_eq!(
                    detail[3].kind,
                    MessagesUsageIterationKind::Other("future_attribution".to_string())
                );
                assert_eq!(detail[3].input_tokens, None);
            } else {
                assert_eq!(detail[2].kind, MessagesUsageIterationKind::FallbackMessage);
                assert_eq!(detail[2].model.as_deref(), Some(CLAUDE_SONNET_5_5));
            }
        }
    }
}

#[tokio::test]
async fn native_resources_share_auth_transport_and_canonical_message_encoding() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/files/file_123"))
        .and(header("x-api-key", "resource-key"))
        .and(header("anthropic-version", API_VERSION))
        .and(header("anthropic-beta", "files-api-2025-04-14"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "file_123",
            "type": "file",
            "filename": "fixture.txt"
        })))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/messages/count_tokens"))
        .and(header("x-api-key", "resource-key"))
        .and(body_json(json!({
            "model": "future-model",
            "messages": [{
                "role": "user",
                "content": [{"type": "text", "text": "count me"}]
            }]
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"input_tokens": 7})))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/messages/batches"))
        .and(header("x-api-key", "resource-key"))
        .and(body_json(json!({
            "requests": [{
                "custom_id": "request_1",
                "params": {
                    "model": "future-model",
                    "max_tokens": 64,
                    "messages": [{
                        "role": "user",
                        "content": [{"type": "text", "text": "batch me"}]
                    }]
                }
            }]
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "msgbatch_123",
            "type": "message_batch",
            "processing_status": "in_progress"
        })))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/skills"))
        .and(query_param("beta", "true"))
        .and(header("x-api-key", "resource-key"))
        .and(header("anthropic-beta", "skills-2025-10-02"))
        .and(body_string_contains(
            "name=\"files[]\"; filename=\"fixture/SKILL.md\"",
        ))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "skill_123",
            "type": "skill",
            "display_title": "Fixture",
            "latest_version": "1"
        })))
        .mount(&server)
        .await;

    let provider = local_provider(&server, AnthropicCredential::api_key("resource-key"));
    let file = provider.files().retrieve("file_123").await.expect("file");
    assert_eq!(file.filename.as_deref(), Some("fixture.txt"));

    let count = provider
        .tokens()
        .count(
            "future-model",
            LanguageRequest::new(vec![Message::user("count me")]),
            AnthropicTokenCountOptions::default(),
        )
        .await
        .expect("count");
    assert_eq!(count.input_tokens, 7);

    let batch = AnthropicBatchRequest::new(vec![
        AnthropicBatchItem::new("request_1", "future-model", request("batch me", 64))
            .expect("batch item"),
    ])
    .expect("batch request");
    assert_eq!(
        provider
            .message_batches()
            .create(batch)
            .await
            .expect("batch")
            .id,
        "msgbatch_123"
    );

    let skill = AnthropicSkillUpload::new(vec![
        AnthropicSkillFile::new(
            "fixture/SKILL.md",
            "text/markdown",
            "---\nname: fixture\n---",
        )
        .expect("skill file"),
    ])
    .expect("skill upload")
    .with_display_title("Fixture")
    .expect("title");
    assert_eq!(
        provider
            .skills()
            .create(skill)
            .await
            .expect("skill")
            .skill
            .id,
        "skill_123"
    );
}

#[tokio::test]
async fn messages_and_resources_share_one_admission_budget() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_delay(Duration::from_millis(250))
                .set_body_json(response("future-model", "msg_slow", "ok")),
        )
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/v1/files/file_slow"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_delay(Duration::from_millis(250))
                .set_body_json(json!({
                    "id": "file_slow",
                    "type": "file",
                    "filename": "slow.txt"
                })),
        )
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/v1/files/file_third"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "file_third",
            "type": "file",
            "filename": "third.txt"
        })))
        .mount(&server)
        .await;
    let limits = TransportLimits {
        max_idle_connections_per_host: 1,
        max_in_flight_requests: 1,
        max_queued_requests: 1,
        ..TransportLimits::default()
    };
    let provider = AnthropicProvider::builder(AnthropicCredential::unauthenticated())
        .with_endpoint(
            EndpointConfig::local_explicit(format!("{}/v1/", server.uri()))
                .expect("local endpoint"),
        )
        .with_replay_domain(ReplayDomain::custom(
            ReplayDomainId::new("shared-admission-test").expect("replay domain"),
        ))
        .with_http_transport_settings(
            ProviderHttpTransportSettings::default()
                .with_limits(limits)
                .expect("transport limits"),
        )
        .build()
        .expect("provider");

    let language_provider = provider.clone();
    let language = tokio::spawn(async move {
        language_provider
            .language("future-model")
            .expect("model")
            .generate(request("slow", 64), CallOptions::default())
            .await
            .expect("language response");
    });
    tokio::time::sleep(Duration::from_millis(40)).await;
    let resource_provider = provider.clone();
    let resource = tokio::spawn(async move {
        resource_provider
            .files()
            .retrieve("file_slow")
            .await
            .expect("file response");
    });

    tokio::time::sleep(Duration::from_millis(20)).await;
    let error = provider
        .files()
        .retrieve("file_third")
        .await
        .expect_err("the shared provider queue should be full");
    assert_eq!(error.kind(), ErrorKind::Transport);
    assert_eq!(error.message(), "transport request queue is full");

    language.await.expect("language task");
    resource.await.expect("resource task");
}

#[tokio::test]
async fn scoped_file_references_encode_messages_blocks_and_files_beta_once() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .and(header("anthropic-beta", "files-api-2025-04-14"))
        .and(body_json(json!({
            "model": "future-model",
            "max_tokens": 64,
            "messages": [{
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {"type": "file", "file_id": "file/image?#资源"}
                    },
                    {
                        "type": "document",
                        "source": {"type": "file", "file_id": "file_document"},
                        "title": "A title",
                        "context": "A bounded context",
                        "citations": {"enabled": true}
                    }
                ]
            }],
            "stream": false
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(response(
            "future-model",
            "msg_files",
            "file-aware",
        )))
        .expect(1)
        .mount(&server)
        .await;

    let provider = local_provider_with_caller_scope(
        &server,
        AnthropicCredential::unauthenticated(),
        "workspace-a",
    );
    let files = provider.files();
    let image = AnthropicContentOptions::file_part(AnthropicMessageFile::image(
        files
            .reference("file/image?#资源")
            .expect("image reference"),
    ))
    .expect("image annotation");
    let document = AnthropicMessageFile::document(
        files
            .reference("file_document")
            .expect("document reference"),
    )
    .with_title("A title")
    .expect("document title")
    .with_context("A bounded context")
    .expect("document context")
    .with_citations(true)
    .expect("document citations");
    let document = AnthropicContentOptions::file_part(document).expect("document annotation");
    let mut request =
        LanguageRequest::new(vec![Message::new(MessageRole::User, [image, document])]);
    request.generation.max_output_tokens = Some(64);

    let model = provider.language("future-model").expect("model");
    let response = model
        .generate(request, CallOptions::default())
        .await
        .expect("file-aware request");
    assert_eq!(response.id(), Some("msg_files"));
}

#[tokio::test]
async fn file_references_require_caller_scope_and_allow_same_scope_replay_across_instances() {
    let first_server = MockServer::start().await;
    let first_provider = local_provider(&first_server, AnthropicCredential::unauthenticated());
    assert!(
        first_provider
            .files()
            .reference("file_without_workspace")
            .is_err()
    );

    let second_server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .and(body_json(json!({
            "model": "future-model",
            "max_tokens": 64,
            "messages": [{
                "role": "user",
                "content": [{
                    "type": "image",
                    "source": {"type": "file", "file_id": "file_shared"}
                }]
            }],
            "stream": false
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(response(
            "future-model",
            "msg_shared_file",
            "ok",
        )))
        .expect(1)
        .mount(&second_server)
        .await;

    let first_provider = local_provider_with_caller_scope(
        &first_server,
        AnthropicCredential::unauthenticated(),
        "workspace-a",
    );
    let second_provider = local_provider_with_caller_scope(
        &second_server,
        AnthropicCredential::unauthenticated(),
        "workspace-a",
    );
    let reference = first_provider
        .files()
        .reference("file_shared")
        .expect("reference");
    let part = AnthropicContentOptions::file_part(AnthropicMessageFile::image(reference))
        .expect("file annotation");
    let mut request = LanguageRequest::new(vec![Message::new(MessageRole::User, [part])]);
    request.generation.max_output_tokens = Some(64);
    second_provider
        .language("future-model")
        .expect("model")
        .generate(request, CallOptions::default())
        .await
        .expect("same durable scope should replay across instances");
}

#[tokio::test]
async fn protected_raw_options_fail_before_network() {
    let server = MockServer::start().await;
    let provider = local_provider(&server, AnthropicCredential::unauthenticated());
    let model = provider.language("future-model").expect("model");
    for field in [
        "Mo-De_L",
        "Mes-Sa_Ges",
        "To-Ol_S",
        "End-Point",
        "Authorization",
        "authorization-token",
        "API-Key",
        "Base-Url",
        "Head-Er_S",
        "Me-Th_Od",
        "Tar-Get",
        "Retry-Policy",
        "Connect-Time_Out",
        "Read-Time_Out",
        "Call-Time_Out",
    ] {
        let mut raw = serde_json::Map::new();
        raw.insert(field.to_string(), json!("canary-secret"));
        let call_options = CallOptions::default()
            .with_raw_provider_options_for(&model, serde_json::Value::Object(raw))
            .expect("checked raw layer");
        let error = model
            .generate(request("hello", 64), call_options)
            .await
            .expect_err("engine-owned protected field");
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
        assert!(!format!("{error:?}").contains("canary-secret"));
    }

    let invalid = AnthropicMessagesOptions::new().with_enabled_thinking(512);
    assert!(invalid.provider_options().is_err());
    assert!(
        server
            .received_requests()
            .await
            .expect("requests")
            .is_empty()
    );
}

#[tokio::test]
async fn resource_errors_keep_bounded_sensitive_material_off_default_surfaces() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/files/file_error"))
        .respond_with(
            ResponseTemplate::new(400)
                .insert_header("request-id", "req_resource_123")
                .set_body_json(json!({
                    "type": "error",
                    "error": {
                        "type": "invalid_request_error",
                        "message": "private-resource-canary"
                    }
                })),
        )
        .mount(&server)
        .await;
    let provider = local_provider(&server, AnthropicCredential::unauthenticated());
    let error = provider
        .files()
        .retrieve("file_error")
        .await
        .expect_err("resource error");

    assert_eq!(error.kind(), ErrorKind::InvalidInput);
    let diagnostics = error.diagnostics().expect("diagnostics");
    assert_eq!(diagnostics.status(), Some(400));
    assert_eq!(diagnostics.provider_type(), Some("invalid_request_error"));
    assert_eq!(diagnostics.request_id(), Some("req_resource_123"));
    assert!(!format!("{error}").contains("private-resource-canary"));
    assert!(!format!("{error:?}").contains("private-resource-canary"));
    assert!(
        !serde_json::to_string(&error)
            .expect("serialize error")
            .contains("private-resource-canary")
    );
    let (_, sensitive_body) = error
        .sensitive_response()
        .expect("explicit sensitive response")
        .expose();
    assert!(
        std::str::from_utf8(sensitive_body)
            .expect("utf8 fixture")
            .contains("private-resource-canary")
    );
}

#[test]
fn upload_inputs_are_bounded_before_transport() {
    assert!(AnthropicFileUpload::new("", "text/plain", "data").is_err());
    assert!(AnthropicSkillFile::new("../secret", "text/plain", "data").is_err());
    assert_eq!(
        AnthropicBatchRequest::new(Vec::new())
            .expect_err("empty batch")
            .kind(),
        ErrorKind::InvalidInput
    );
}

#[test]
fn official_signed_compaction_is_bound_to_its_provider_instance_or_explicit_scope() {
    use siumai_protocol_anthropic::messages::{decode_response, encode_request_for_scope};

    let make_provider = |key, caller_scope: Option<&str>| {
        let mut builder = AnthropicProvider::builder(AnthropicCredential::api_key(key));
        if let Some(caller_scope) = caller_scope {
            builder = builder.with_caller_scope(ReplayDomainId::new(caller_scope).unwrap());
        }
        builder.build().unwrap()
    };
    for (caller_scope, cross_instance_allowed) in [(None, false), (Some("shared-account"), true)] {
        let first = make_provider("offline-key-a", caller_scope);
        let second = make_provider("offline-key-b", caller_scope);
        let source = first.language("future-model").unwrap();
        let source_scope = source.descriptor().scope();
        let mut body = response("future-model", "msg_summary", "unused");
        let summary =
            json!({"type": "compaction", "content": "summary", "signature": "signed-summary"});
        body["content"] = json!([summary]);
        body["stop_reason"] = json!("compaction");
        let decoded = decode_response(
            &serde_json::to_vec(&body).unwrap(),
            source_scope,
            source.model_id(),
        )
        .unwrap();
        let replay = LanguageRequest::new(vec![
            decoded.project_assistant_history().into_message().unwrap(),
            Message::user("continue"),
        ])
        .with_max_output_tokens(64);
        let cloned = first.clone().language("future-model").unwrap();
        let encode = |model: &crate::AnthropicLanguageModel| {
            encode_request_for_scope(
                model.descriptor().scope(),
                model.model_id(),
                &replay,
                &MessagesRequestOptions::default(),
            )
        };
        assert_eq!(
            encode(&cloned).unwrap()["messages"][0]["content"][0],
            summary
        );
        let foreign = encode(&second.language("future-model").unwrap());
        if cross_instance_allowed {
            assert_eq!(foreign.unwrap()["messages"][0]["content"][0], summary);
        } else {
            assert!(matches!(
                foreign,
                Err(MessagesCodecError::Unsupported { .. })
            ));
        }
    }
}

#[tokio::test]
async fn token_count_and_each_batch_item_suppress_tools_before_validation_and_betas() {
    use crate::{ComputerToolOptions, McpServer, McpToolsetOptions};
    use siumai_protocol_anthropic::messages::{AnthropicToolReference, MidConversationToolChange};

    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages/count_tokens"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"input_tokens": 7})))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST")).and(path("/v1/messages/batches"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "msgbatch_tools_disabled", "type": "message_batch", "processing_status": "in_progress"
        }))).expect(1).mount(&server).await;
    let provider = local_provider(&server, AnthropicCredential::unauthenticated());
    let mut input = LanguageRequest::new(vec![Message::user("hello")])
        .with_tools([
            AnthropicToolOptions::for_tool(AnthropicTool::computer_20251124(
                ComputerToolOptions::new(800, 600),
            ))
            .into_tool_spec()
            .unwrap(),
            AnthropicToolOptions::for_tool(AnthropicTool::mcp_toolset(
                McpToolsetOptions::new("docs").unwrap(),
            ))
            .into_tool_spec()
            .unwrap(),
            ToolSpec::new("lookup", None, json!({"type": "object"})).unwrap(),
        ])
        .with_tool_choice(siumai_core::ToolChoice::Named {
            name: "lookup".into(),
        });
    let change = MidConversationToolChange::add(AnthropicToolReference::tool("lookup").unwrap());
    input.messages.push(Message::new(
        MessageRole::System,
        [AnthropicContentOptions::tool_change_part(change).unwrap()],
    ));
    let mcp = McpServer::new("docs", "https://mcp.example.test/sse").unwrap();
    let disabled = CallOptions::default().with_tools_disabled(true);
    provider
        .tokens()
        .count_with_options(
            "future-model",
            input.clone(),
            AnthropicTokenCountOptions::new().with_mcp_servers([mcp.clone()]),
            disabled.clone(),
        )
        .await
        .unwrap();

    let batch_options = AnthropicMessagesOptions::new().with_mcp_servers([mcp]);
    let batch = AnthropicBatchRequest::new(
        ["first", "second"]
            .into_iter()
            .map(|id| {
                AnthropicBatchItem::new(
                    id,
                    "future-model",
                    input.clone().with_max_output_tokens(64),
                )
                .unwrap()
                .with_options(batch_options.clone())
            })
            .collect(),
    )
    .unwrap();
    provider
        .message_batches()
        .create_with_options(batch, disabled)
        .await
        .unwrap();

    let received = server.received_requests().await.unwrap();
    assert_eq!(received.len(), 2);
    for request in &received {
        assert!(!request.headers.contains_key("anthropic-beta"));
    }
    let count: serde_json::Value = serde_json::from_slice(&received[0].body).unwrap();
    let batch: serde_json::Value = serde_json::from_slice(&received[1].body).unwrap();
    let params = batch["requests"].as_array().unwrap();
    assert_eq!(params.len(), 2);
    for body in std::iter::once(&count).chain(params.iter().map(|item| &item["params"])) {
        for field in ["tools", "tool_choice", "mcp_servers"] {
            assert!(body.get(field).is_none(), "suppressed field {field}");
        }
        assert_eq!(
            body["messages"],
            json!([{"role": "user", "content": [{"type": "text", "text": "hello"}]}])
        );
    }
}

#[tokio::test]
async fn forced_tool_choice_rejects_members_of_declared_toolsets_in_messages_and_count() {
    let server = MockServer::start().await;
    let provider = local_provider(&server, AnthropicCredential::unauthenticated());
    let model = provider.language("future-model").unwrap();
    for (toolset, member) in [
        (AnthropicTool::browser_toolset_20260801(), "screenshot"),
        (
            AnthropicTool::computer_toolset_20260801(),
            "cursor_position",
        ),
    ] {
        let input = LanguageRequest::new(vec![Message::user("tool choice")])
            .with_tools([
                AnthropicToolOptions::for_tool(toolset)
                    .into_tool_spec()
                    .unwrap(),
                ToolSpec::new(member, None, json!({"type": "object"})).unwrap(),
            ])
            .with_tool_choice(siumai_core::ToolChoice::Named {
                name: member.into(),
            });
        assert_eq!(
            model
                .generate(
                    input.clone().with_max_output_tokens(64),
                    CallOptions::default()
                )
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::Unsupported
        );
        assert_eq!(
            provider
                .tokens()
                .count("future-model", input, AnthropicTokenCountOptions::new())
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::Unsupported
        );
    }
    assert!(server.received_requests().await.unwrap().is_empty());
}

#[tokio::test]
async fn projected_reasoning_preserves_extensions_and_applies_final_beta_and_conflicts() {
    use crate::request_policy::THINKING_UPDATES_BETA;

    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(200).set_body_json(response(
            "future-model",
            "msg_updates",
            "ok",
        )))
        .expect(1)
        .mount(&server)
        .await;
    let provider = AnthropicProvider::builder(AnthropicCredential::unauthenticated())
        .with_endpoint(EndpointConfig::local_explicit(format!("{}/v1/", server.uri())).unwrap())
        .with_replay_domain(ReplayDomain::custom(
            ReplayDomainId::new("raw-reasoning").unwrap(),
        ))
        .with_beta_feature("message-threads-2026-11-01")
        .build()
        .unwrap();
    let model = provider.language("future-model").unwrap();
    let input = request("reasoning", 4_096);
    let raw = json!({"thinking": {"type": "adaptive", "display": "updates", "future_field": true},
        "output_config": {"effort": "ultra"}});
    let call = CallOptions::default()
        .with_raw_provider_options_for(&model, raw.clone())
        .unwrap();
    model.generate(input.clone(), call).await.unwrap();
    let call = CallOptions::default()
        .with_provider_options_for(
            &model,
            &AnthropicMessagesOptions::new().with_thinking(AnthropicThinking::BetweenTools),
        )
        .unwrap()
        .with_raw_provider_options_for(&model, json!({"output_config": {"effort": "max"}}))
        .unwrap();
    assert_eq!(
        model
            .generate(input.clone(), call)
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );

    let opus = provider.language(CLAUDE_OPUS_4_7).unwrap();
    let manual = AnthropicMessagesOptions::new().with_enabled_thinking(2_048);
    let typed = CallOptions::default()
        .with_provider_options_for(&opus, &manual)
        .unwrap();
    let raw_manual = CallOptions::default()
        .with_raw_provider_options_for(
            &opus,
            json!({"thinking": {"type": "enabled", "budget_tokens": 2048}}),
        )
        .unwrap();
    for call in [typed, raw_manual] {
        assert_eq!(
            opus.generate(input.clone(), call).await.unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
    }
    let received = server.received_requests().await.unwrap();
    assert_eq!(received.len(), 1);
    assert_eq!(
        received[0].headers["anthropic-beta"],
        format!("message-threads-2026-11-01,{THINKING_UPDATES_BETA}"),
    );
    let body: serde_json::Value = serde_json::from_slice(&received[0].body).unwrap();
    assert_eq!(body["thinking"], raw["thinking"]);
    assert_eq!(body["output_config"], raw["output_config"]);
}

#[tokio::test]
async fn explicit_fallback_reasoning_is_checked_against_the_fallback_model() {
    use crate::{FallbackOutputConfig, ServerFallback};
    use siumai_protocol_anthropic::messages::ThinkingConfig;

    let server = MockServer::start().await;
    let model = local_provider(&server, AnthropicCredential::unauthenticated())
        .language(CLAUDE_OPUS_5)
        .unwrap();
    let fallback = ServerFallback::new(CLAUDE_SONNET_5_5)
        .unwrap()
        .with_thinking(ThinkingConfig::BetweenTools)
        .with_output_config(FallbackOutputConfig::new().with_effort(OutputEffort::Max));
    assert!(ServerFallbacks::explicit([fallback.clone()]).is_err());
    // Only the fallback model constraint rules out this otherwise valid thinking mode.
    let fallback = fallback.with_thinking(ThinkingConfig::Disabled);
    let options = AnthropicMessagesOptions::new()
        .with_fallbacks(ServerFallbacks::explicit([fallback]).unwrap());
    let call = CallOptions::default()
        .with_provider_options_for(&model, &options)
        .unwrap();
    assert_eq!(
        model
            .generate(request("fallback", 4_096), call)
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert!(server.received_requests().await.unwrap().is_empty());
}

#[tokio::test]
async fn titles_display_sets_the_beta_once_and_merges_fallback_displays() {
    assert_eq!(crate::CLAUDE_OPUS_5_6, "claude-opus-5-6");
    assert_eq!(crate::CLAUDE_SONNET_5_6, "claude-sonnet-5-6");
    let server = MockServer::start().await;
    let beta = "thinking-display-titles-2026-12-01";
    let expected_beta = format!("thinking-binding-controls-2026-08-01,{beta}");
    Mock::given(method("POST"))
        .respond_with(ResponseTemplate::new(200).set_body_json(response(
            crate::CLAUDE_OPUS_5_6,
            "msg_titles",
            "ok",
        )))
        .expect(1)
        .mount(&server)
        .await;
    let provider = local_provider(&server, AnthropicCredential::unauthenticated());
    let model = provider.language(crate::CLAUDE_OPUS_5_6).unwrap();
    let options = AnthropicMessagesOptions::new()
        .with_thinking(AnthropicThinking::adaptive().with_display(ThinkingDisplay::Titles));
    model
        .generate(
            request("think", 4096),
            CallOptions::default()
                .with_provider_options_for(&model, &options)
                .unwrap(),
        )
        .await
        .unwrap();
    let requests = server.received_requests().await.unwrap();
    assert_eq!(
        requests[0].headers["anthropic-beta"],
        expected_beta.as_str()
    );
    let body: serde_json::Value = requests[0].body_json().unwrap();
    assert_eq!(body["thinking"]["display"], "titles");
    assert_eq!(
        body["thinking"]["block_binding"]["prefix_mismatch_behavior"],
        "drop_block"
    );
    let projected = crate::projection::projected_reasoning_beta(
        &json!({"thinking":{"display":"updates"},"fallbacks":[{"thinking":{"display":"titles"}}]}),
        None,
    )
    .unwrap();
    assert_eq!(
        projected,
        format!("{beta},thinking-display-updates-2026-08-18")
    );
}

#[tokio::test]
async fn claude_5_6_policy_enforces_adaptive_task_budget_and_block_binding() {
    use crate::{
        CLAUDE_OPUS_5_6, CLAUDE_SONNET_5_6, ThinkingBlockBinding, ThinkingPrefixMismatchBehavior,
        TokenTaskBudget,
    };

    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(header(
            "anthropic-beta",
            "thinking-binding-controls-2026-08-01",
        ))
        .respond_with(ResponseTemplate::new(200).set_body_json(response(
            CLAUDE_SONNET_5_6,
            "msg_56",
            "ok",
        )))
        .expect(2)
        .mount(&server)
        .await;

    let provider = local_provider(&server, AnthropicCredential::unauthenticated());
    for model_id in [CLAUDE_OPUS_5_6, CLAUDE_SONNET_5_6] {
        let model = provider.language(model_id).unwrap();
        // Disabled / manual budget / forced tool / <20k task budget rejected locally before network.
        for bad_options in [
            AnthropicMessagesOptions::new().without_thinking(),
            AnthropicMessagesOptions::new().with_enabled_thinking(2_048),
            AnthropicMessagesOptions::new().with_task_budget(TokenTaskBudget::new(10_000).unwrap()),
        ] {
            let call = CallOptions::default()
                .with_provider_options_for(&model, &bad_options)
                .unwrap();
            assert_eq!(
                model
                    .generate(request("bad", 4_096), call)
                    .await
                    .unwrap_err()
                    .kind(),
                ErrorKind::InvalidInput
            );
        }
        let mut forced = request("forced", 4_096);
        forced
            .tools
            .push(ToolSpec::new("lookup", None, json!({"type": "object"})).unwrap());
        forced.tool_choice = Some(siumai_core::ToolChoice::Required);
        assert_eq!(
            model
                .generate(forced, CallOptions::default())
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
    }

    // Explicit Error block_binding overrides default DropBlock on Claude 5.6.
    let sonnet = provider.language(CLAUDE_SONNET_5_6).unwrap();
    sonnet
        .generate(request("default", 4_096), CallOptions::default())
        .await
        .unwrap();
    let explicit = AnthropicMessagesOptions::new().with_thinking(
        AnthropicThinking::adaptive().with_block_binding(ThinkingBlockBinding::new(
            ThinkingPrefixMismatchBehavior::Error,
        )),
    );
    sonnet
        .generate(
            request("explicit", 4_096),
            CallOptions::default()
                .with_provider_options_for(&sonnet, &explicit)
                .unwrap(),
        )
        .await
        .unwrap();

    let received = server.received_requests().await.unwrap();
    let body0: serde_json::Value = received[0].body_json().unwrap();
    assert_eq!(
        body0["thinking"],
        json!({"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "drop_block"}})
    );
    let body1: serde_json::Value = received[1].body_json().unwrap();
    assert_eq!(
        body1["thinking"],
        json!({"type": "adaptive", "block_binding": {"prefix_mismatch_behavior": "error"}})
    );
}

#[tokio::test]
async fn explicit_mcp_client_beta_supersedes_default_and_rejects_multiple_locally() {
    use crate::{McpServer, McpToolsetOptions};

    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(header("anthropic-beta", "mcp-client-2025-04-04"))
        .respond_with(ResponseTemplate::new(200).set_body_json(response(
            "future-claude",
            "msg_mcp",
            "ok",
        )))
        .expect(1)
        .mount(&server)
        .await;

    let provider = AnthropicProvider::builder(AnthropicCredential::unauthenticated())
        .with_endpoint(EndpointConfig::local_explicit(server.uri()).unwrap())
        .with_replay_domain(ReplayDomain::custom(
            ReplayDomainId::new("mcp-override-test").unwrap(),
        ))
        .with_beta_feature("mcp-client-2025-04-04")
        .build()
        .unwrap();
    let model = provider.language("future-claude").unwrap();
    let mut req = request("use mcp", 512);
    req.tools.push(
        AnthropicToolOptions::for_tool(AnthropicTool::mcp_toolset(
            McpToolsetOptions::new("docs").unwrap(),
        ))
        .into_tool_spec()
        .unwrap(),
    );
    let options = AnthropicMessagesOptions::new().with_mcp_servers([McpServer::new(
        "docs",
        "https://mcp.example.test/sse",
    )
    .unwrap()]);
    model
        .generate(
            req.clone(),
            CallOptions::default()
                .with_provider_options_for(&model, &options)
                .unwrap(),
        )
        .await
        .unwrap();

    // Two distinct explicit mcp-client-* betas must fail locally before network send.
    let conflicting = AnthropicProvider::builder(AnthropicCredential::unauthenticated())
        .with_endpoint(EndpointConfig::local_explicit(server.uri()).unwrap())
        .with_replay_domain(ReplayDomain::custom(
            ReplayDomainId::new("mcp-conflict-test").unwrap(),
        ))
        .with_beta_feature("mcp-client-2025-04-04")
        .with_beta_feature("mcp-client-2025-11-20")
        .build()
        .unwrap();
    let conflict_model = conflicting.language("future-claude").unwrap();
    assert_eq!(
        conflict_model
            .generate(request("conflict", 256), CallOptions::default())
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(server.received_requests().await.unwrap().len(), 1);
}

#[tokio::test]
async fn portable_tool_examples_and_disable_parallel_tool_use_flow_through_provider() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(header("anthropic-beta", "advanced-tool-use-2025-11-20"))
        .respond_with(ResponseTemplate::new(200).set_body_json(response(
            "future-claude",
            "msg_adv_tools",
            "ok",
        )))
        .expect(1)
        .mount(&server)
        .await;

    let provider = local_provider(&server, AnthropicCredential::unauthenticated());
    let model = provider.language("future-claude").unwrap();
    let mut req = request("tools", 512);
    req.tools.push(
        ToolSpec::new("lookup", None, json!({"type": "object"}))
            .unwrap()
            .with_strict(true)
            .with_input_examples(vec![json!({"q": "rust"})])
            .unwrap()
            .with_allowed_callers(["direct", "code_execution_20260521"])
            .unwrap(),
    );
    let options = AnthropicMessagesOptions::new().with_disable_parallel_tool_use(true);
    model
        .generate(
            req,
            CallOptions::default()
                .with_provider_options_for(&model, &options)
                .unwrap(),
        )
        .await
        .unwrap();
    let body: serde_json::Value = server.received_requests().await.unwrap()[0]
        .body_json()
        .unwrap();
    assert_eq!(body["tools"][0]["strict"], true);
    assert_eq!(body["tools"][0]["input_examples"], json!([{"q": "rust"}]));
    assert_eq!(
        body["tools"][0]["allowed_callers"],
        json!(["direct", "code_execution_20260521"])
    );
    assert_eq!(
        body["tool_choice"],
        json!({"type": "auto", "disable_parallel_tool_use": true})
    );
}
