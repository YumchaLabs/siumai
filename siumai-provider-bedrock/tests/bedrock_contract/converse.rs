use base64::{Engine, engine::general_purpose::STANDARD};
use futures::StreamExt;
use serde_json::json;
use siumai_core::{
    CallOptions, ContentPart, ErrorKind, LanguageCompletionReason, LanguageIncompleteReason,
    LanguageModel, LanguageRequest, LanguageStreamEvent, LanguageTermination, MediaPart, Message,
    MessagePart, MessageRole, Model, ReasoningEffort, StreamTerminal, StructuredOutputSpec,
    ToolCall, ToolChoice, ToolOutcome, ToolResult, ToolSpec, TypedProviderOptions, UsageValue,
};
use siumai_provider_bedrock::{
    BedrockCachePoint, BedrockCacheTtl, BedrockConverseOptions, BedrockCredential,
    BedrockGuardrailConfig, BedrockGuardrailTrace, BedrockPerformanceLatency,
    BedrockReasoningConfig, BedrockReasoningEffort, BedrockServiceTier, BedrockToolResultContent,
    models,
};
use siumai_transport::{ProviderHttpTransportSettings, TransportLimits};
use wiremock::{
    Mock, MockServer, ResponseTemplate,
    matchers::{body_json, header, path},
};

use super::{PNG, custom_builder, custom_provider, prompt};
use crate::eventstream::{STREAM_MIME, event, frame, stream_response, text_stream};

pub(super) fn text_response() -> ResponseTemplate {
    ResponseTemplate::new(200).set_body_json(json!({
        "output": {"message":{"role":"assistant","content":[{"text":"fixture answer"}]}},
        "stopReason": "end_turn",
    }))
}

#[tokio::test]
async fn converse_encodes_multimodal_tools_checkpoints_and_structured_output() {
    let server = MockServer::start().await;
    let provider = custom_provider(&server);
    let model = provider.language(models::CLAUDE_SONNET_4_6).unwrap();
    let system = Message::system("fixture instructions")
        .with_provider_annotation(&BedrockCachePoint::default())
        .unwrap();
    let user = Message::user_parts([
        MessagePart::text("Review attachments")
            .with_provider_annotation(
                &BedrockCachePoint::default().with_ttl(BedrockCacheTtl::FiveMinutes),
            )
            .unwrap(),
        MessagePart::image_bytes("image/png", STANDARD.decode(PNG).unwrap()),
        MessagePart::new(ContentPart::Media(
            MediaPart::bytes("application/pdf", vec![3_u8]).with_name("_Q2_[budget]   (draft).pdf"),
        )),
    ])
    .unwrap();
    let assistant = Message::assistant_parts(["call-1", "call-2", "call-3"].map(|id| {
        ContentPart::ToolCall(ToolCall::local(id, "lookup", json!({"q":"file"})).unwrap())
    }))
    .unwrap();
    let success = BedrockToolResultContent::success(
        "call-1",
        "lookup",
        [
            BedrockToolResultContent::Text("Found".to_owned()),
            BedrockToolResultContent::Json(json!({"rows": 3})),
            BedrockToolResultContent::Image(MediaPart::bytes(
                "image/png",
                STANDARD.decode(PNG).unwrap(),
            )),
        ],
    )
    .unwrap();
    let failure = ToolResult {
        call_id: "call-2".to_owned(),
        name: "lookup".to_owned(),
        outcome: ToolOutcome::Denied {
            reason: "denied".to_owned(),
        },
    };
    let tool = ToolSpec::new(
        "lookup",
        Some("Find a document".to_owned()),
        json!({"type":"object"}),
    )
    .unwrap()
    .with_provider_annotation(&BedrockCachePoint::default().with_ttl(BedrockCacheTtl::OneHour))
    .unwrap();
    let application_result = json!({"bedrockToolResultContent": [{"text": "application data"}]});
    let schema = json!({"type":"object","properties":{"status":{"type":"string"}},"required":["status"],"additionalProperties":false});
    let request = LanguageRequest::new(vec![
        system,
        user,
        assistant,
        Message::new(MessageRole::Tool, [success]),
        Message::tool_result(failure),
        Message::tool_result(ToolResult {
            call_id: "call-3".to_owned(),
            name: "lookup".to_owned(),
            outcome: ToolOutcome::Success {
                value: application_result.clone(),
            },
        }),
    ])
    .with_tools([tool])
    .with_tool_choice(ToolChoice::Named {
        name: "lookup".to_owned(),
    })
    .with_max_output_tokens(4096)
    .with_temperature(0.5)
    .with_top_p(0.75)
    .with_stop_sequences(["END"])
    .with_reasoning(ReasoningEffort::Low)
    .with_structured_output(StructuredOutputSpec {
        name: "result".to_owned(),
        description: Some("Result schema".to_owned()),
        schema: schema.clone(),
        strict: true,
    });
    let mut native = BedrockConverseOptions::default()
        .with_performance_latency(BedrockPerformanceLatency::Optimized)
        .with_service_tier(BedrockServiceTier::Flex)
        .with_adaptive_thinking(Some(BedrockReasoningEffort::Low));
    let mut guardrail = BedrockGuardrailConfig::new("fixtureguardrail", "2");
    guardrail.trace = Some(BedrockGuardrailTrace::EnabledFull);
    native.guardrail_config = Some(guardrail);
    native
        .additional_model_request_fields
        .insert("top_k".to_owned(), json!(10));
    native
        .additional_model_response_field_paths
        .push("/stop_sequence".to_owned());
    native
        .request_metadata
        .insert("request-purpose".to_owned(), "fixture".to_owned());
    let options = CallOptions::default()
        .with_provider_options_for(&model, &native)
        .unwrap();
    Mock::given(path("/model/anthropic.claude-sonnet-4-6/converse"))
        .and(body_json(json!({
            "system":[{"text":"fixture instructions"},{"cachePoint":{"type":"default"}}],
            "messages":[
                {"role":"user","content":[{"text":"Review attachments"},{"cachePoint":{"type":"default","ttl":"5m"}},{"image":{"format":"png","source":{"bytes":PNG}}},{"document":{"format":"pdf","name":"Q2 [budget] (draft) pdf","source":{"bytes":"Aw=="}}}]},
                {"role":"assistant","content":[
                    {"toolUse":{"toolUseId":"call-1","name":"lookup","input":{"q":"file"}}},
                    {"toolUse":{"toolUseId":"call-2","name":"lookup","input":{"q":"file"}}},
                    {"toolUse":{"toolUseId":"call-3","name":"lookup","input":{"q":"file"}}},
                ]},
                {"role":"user","content":[
                    {"toolResult":{"toolUseId":"call-1","content":[{"text":"Found"},{"json":{"rows":3}},{"image":{"format":"png","source":{"bytes":PNG}}}]}},
                    {"toolResult":{"toolUseId":"call-2","status":"error","content":[{"text":"denied"}]}},
                    {"toolResult":{"toolUseId":"call-3","content":[{"json":application_result}]}},
                ]}
            ],
            "inferenceConfig":{"maxTokens":4096,"temperature":0.5,"topP":0.75,"stopSequences":["END"]},
            "toolConfig":{"tools":[{"toolSpec":{"name":"lookup","description":"Find a document","inputSchema":{"json":{"type":"object"}}}},{"cachePoint":{"type":"default","ttl":"1h"}}],"toolChoice":{"tool":{"name":"lookup"}}},
            "outputConfig":{"textFormat":{"type":"json_schema","structure":{"jsonSchema":{"schema":schema.to_string(),"name":"result","description":"Result schema"}}}},
            "guardrailConfig":{"guardrailIdentifier":"fixtureguardrail","guardrailVersion":"2","trace":"enabled_full"},
            "performanceConfig":{"latency":"optimized"}, "serviceTier":{"type":"flex"},
            "additionalModelRequestFields":{"top_k":10,"thinking":{"type":"adaptive"},"output_config":{"effort":"low"}},
            "additionalModelResponseFieldPaths":["/stop_sequence"],"requestMetadata":{"request-purpose":"fixture"},
        })))
        .respond_with(ResponseTemplate::new(200).insert_header("x-amzn-requestid", "fixture-request-id").set_body_json(json!({
            "output":{"message":{"role":"assistant","content":[{"text":"fixture answer"}]}},"stopReason":"stop_sequence",
            "usage":{"inputTokens":100,"outputTokens":9,"totalTokens":109,"cacheReadInputTokens":80,"cacheWriteInputTokens":10},
            "additionalModelResponseFields":{"stop_sequence":"END"}
        }))).expect(1).mount(&server).await;
    let response = model.generate(request, options).await.unwrap();
    assert_eq!(response.id(), Some("fixture-request-id"));
    assert_eq!(response.output_text().as_deref(), Some("fixture answer"));
    assert_eq!(
        response.termination(),
        &LanguageTermination::Completed(LanguageCompletionReason::Stop)
    );
    let usage = response.usage();
    assert_eq!(usage.input_tokens_opt(), Some(190));
    assert_eq!(usage.no_cache_input_tokens(), UsageValue::Known(100));
    assert_eq!(usage.output_tokens_opt(), Some(9));
    assert_eq!(usage.cache_read_tokens_opt(), Some(80));
    assert_eq!(usage.cache_write_tokens_opt(), Some(10));
    assert_eq!(usage.total_tokens_opt(), Some(199));
    assert_eq!(usage.text_output_tokens(), UsageValue::Unknown);
    assert_eq!(
        response.provider_metadata()["bedrock"]["additionalModelResponseFields"]["stop_sequence"],
        "END"
    );
}

#[tokio::test]
async fn typed_claude_betas_and_default_adaptive_thinking_preserve_tool_suppression() {
    let server = MockServer::start().await;
    let model = custom_provider(&server)
        .language(models::CLAUDE_SONNET_4_6)
        .unwrap();
    let mut native = BedrockConverseOptions::default().with_adaptive_thinking(None);
    let flag = "interleaved-thinking-2025-05-14";
    native.anthropic_beta.push(flag.into());
    assert!(!format!("{native:?}").contains(flag));
    let call = CallOptions::default()
        .with_tools_disabled(true)
        .with_provider_options_for(&model, &native)
        .unwrap();
    let tool = ToolSpec::new("lookup", None, json!({"type":"object"})).unwrap();
    let request = prompt()
        .with_tools([tool])
        .with_tool_choice(ToolChoice::Required);

    let mut conflict = native.clone();
    conflict
        .additional_model_request_fields
        .insert("anthropic_beta".into(), json!([flag]));
    assert!(conflict.validate().is_err());
    let mut invalid = native.clone();
    invalid.anthropic_beta.push("fixture\r\ncanary".into());
    assert!(invalid.validate().is_err());
    let mut conflict = native;
    conflict
        .additional_model_request_fields
        .insert("thinking".into(), json!({"type":"disabled"}));
    let conflict = CallOptions::default()
        .with_provider_options_for(&model, &conflict)
        .unwrap();
    assert_eq!(
        model.generate(prompt(), conflict).await.unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert!(server.received_requests().await.unwrap().is_empty());

    Mock::given(path("/model/anthropic.claude-sonnet-4-6/converse"))
        .and(body_json(json!({
            "messages":[{"role":"user","content":[{"text":"fixture prompt"}]}],
            "additionalModelRequestFields":{"anthropic_beta":[flag],"thinking":{"type":"adaptive"}}
        })))
        .respond_with(text_response())
        .expect(1)
        .mount(&server)
        .await;
    model.generate(request, call).await.unwrap();
}

#[tokio::test]
async fn suppress_tools_clears_tools_and_choice_before_validation() {
    let server = MockServer::start().await;
    let model = custom_provider(&server)
        .language("fixture.model-v1")
        .unwrap();
    assert!(model.supports_tool_suppression());
    Mock::given(path("/model/fixture.model-v1/converse"))
        .and(body_json(
            json!({"messages":[{"role":"user","content":[{"text":"fixture prompt"}]}]}),
        ))
        .respond_with(text_response())
        .expect(5)
        .mount(&server)
        .await;
    let tool = ToolSpec::new("lookup", None, json!({"type":"object"})).unwrap();
    let request = prompt().with_tools([tool]);
    for choice in [
        ToolChoice::Auto,
        ToolChoice::None,
        ToolChoice::Required,
        ToolChoice::Named {
            name: "undefined".to_owned(),
        },
    ] {
        model
            .generate(
                request.clone().with_tool_choice(choice),
                CallOptions::default().with_tools_disabled(true),
            )
            .await
            .unwrap();
    }
    model
        .generate(
            prompt().with_tool_choice(ToolChoice::None),
            CallOptions::default(),
        )
        .await
        .unwrap();
    let no_none = model
        .generate(
            request.clone().with_tool_choice(ToolChoice::None),
            CallOptions::default(),
        )
        .await
        .unwrap_err();
    assert_eq!(no_none.kind(), ErrorKind::Unsupported);
    let error = model
        .generate(
            prompt().with_tool_choice(ToolChoice::Required),
            CallOptions::default(),
        )
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidInput);
    assert_eq!(server.received_requests().await.unwrap().len(), 5);
}

#[tokio::test]
async fn managed_prompts_allow_template_only_requests_and_reject_overrides() {
    let server = MockServer::start().await;
    let model = custom_provider(&server)
        .language("arn:aws:bedrock:us-east-1:123456789012:prompt/ABCDEFGHIJ:1")
        .unwrap();
    assert!(!model.supports_tool_suppression());
    let target = "/model/arn%3Aaws%3Abedrock%3Aus-east-1%3A123456789012%3Aprompt%2FABCDEFGHIJ%3A1";
    for (action, response) in [
        ("converse", text_response()),
        (
            "converse-stream",
            stream_response(text_stream("fixture answer", "end_turn")),
        ),
    ] {
        Mock::given(path(format!("{target}/{action}")))
            .and(body_json(json!({})))
            .respond_with(response)
            .expect(1)
            .mount(&server)
            .await;
    }
    let empty = LanguageRequest::new(Vec::new());
    let defaults = CallOptions::default();
    let disabled = defaults.clone().with_tools_disabled(true);
    assert_eq!(
        model
            .generate(empty.clone(), disabled.clone())
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::Unsupported
    );
    let Err(error) = model.stream(prompt(), disabled).await else {
        panic!("managed prompt accepted a tool-free stream request");
    };
    assert_eq!(error.kind(), ErrorKind::Unsupported);
    let tool = ToolSpec::new("lookup", None, json!({"type":"object"})).unwrap();
    for request in [
        empty.clone().with_system("override"),
        empty.clone().with_max_output_tokens(2),
        empty.clone().with_tools([tool]),
    ] {
        assert_eq!(
            model
                .generate(request, defaults.clone())
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
    }
    let mut native = BedrockConverseOptions::default();
    native
        .additional_model_request_fields
        .insert("top_k".into(), json!(8));
    let options = defaults
        .clone()
        .with_provider_options_for(&model, &native)
        .unwrap();
    assert_eq!(
        model
            .generate(empty.clone(), options)
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );

    assert_eq!(
        model
            .generate(empty.clone(), defaults.clone())
            .await
            .unwrap()
            .output_text()
            .as_deref(),
        Some("fixture answer")
    );
    let events = model
        .stream(empty, defaults)
        .await
        .unwrap()
        .collect::<Vec<_>>()
        .await;
    assert!(
        matches!(events.last(), Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response })) if response.output_text().as_deref() == Some("fixture answer"))
    );
    assert_eq!(server.received_requests().await.unwrap().len(), 2);
}

#[tokio::test]
async fn unsafe_or_ambiguous_request_inputs_fail_before_submission() {
    let server = MockServer::start().await;
    let model = custom_provider(&server)
        .language(models::CLAUDE_SONNET_4_6)
        .unwrap();
    let image = LanguageRequest::new(vec![
        Message::user_parts([MessagePart::image_url(
            "image/png",
            "https://fixture.invalid/private",
        )])
        .unwrap(),
    ]);
    let error = model
        .generate(image, CallOptions::default())
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Unsupported);
    assert!(!format!("{error:?}").contains("fixture.invalid"));
    let doc = LanguageRequest::new(vec![
        Message::user_parts([MessagePart::pdf_bytes(vec![1_u8])]).unwrap(),
    ]);
    assert_eq!(
        model
            .generate(doc, CallOptions::default())
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    let invalid_tool = LanguageRequest::new(vec![
        Message::assistant_parts([ContentPart::ToolCall(
            ToolCall::local("call", "lookup", json!(42)).unwrap(),
        )])
        .unwrap(),
    ]);
    assert_eq!(
        model
            .generate(invalid_tool, CallOptions::default())
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    let mut native = BedrockConverseOptions::default();
    native.reasoning = Some(BedrockReasoningConfig::Disabled);
    let options = CallOptions::default()
        .with_provider_options(&native)
        .unwrap();
    let error = model
        .generate(prompt().with_reasoning(ReasoningEffort::High), options)
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidInput);
    native.additional_model_request_fields.insert(
        "model_settings".to_owned(),
        json!({"aws-internal":{"x-amz-security-token":"secret-canary"}}),
    );
    let error = CallOptions::default()
        .with_provider_options_for(&model, &native)
        .unwrap_err();
    assert!(!format!("{error:?} {error}").contains("secret-canary"));
    native.additional_model_request_fields.clear();
    native
        .additional_model_request_fields
        .insert("large".to_owned(), json!("x".repeat(32 * 1024)));
    assert!(
        CallOptions::default()
            .with_provider_options_for(&model, &native)
            .is_err()
    );
    native.additional_model_request_fields.clear();
    native.additional_model_response_field_paths = vec!["/bad~2pointer".to_owned()];
    assert!(
        CallOptions::default()
            .with_provider_options_for(&model, &native)
            .is_err()
    );
    assert!(server.received_requests().await.unwrap().is_empty());
}

#[tokio::test]
async fn tool_results_must_settle_distinct_calls_from_the_preceding_wire_turn() {
    let server = MockServer::start().await;
    let model = custom_provider(&server).language("fixture").unwrap();
    let call = ContentPart::ToolCall(ToolCall::local("pending", "lookup", json!({})).unwrap());
    let calls = Message::assistant_parts([call.clone()]).unwrap();
    let result = |id: &str| {
        Message::tool_result(ToolResult {
            call_id: id.to_owned(),
            name: "lookup".to_owned(),
            outcome: ToolOutcome::Success {
                value: json!("done"),
            },
        })
    };
    for history in [
        vec![result("pending")],
        vec![calls.clone(), result("orphan")],
        vec![calls.clone(), result("pending"), result("pending")],
        vec![
            calls.clone(),
            Message::user("next"),
            Message::assistant("answer"),
            result("pending"),
        ],
        vec![
            Message::assistant_parts([call.clone(), call]).unwrap(),
            result("pending"),
        ],
    ] {
        let error = model
            .generate(LanguageRequest::new(history), CallOptions::default())
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
    }
    assert!(server.received_requests().await.unwrap().is_empty());
}

#[tokio::test]
async fn validates_tool_schema_type_and_documented_structured_output_constraints() {
    let server = MockServer::start().await;
    let model = custom_provider(&server).language("fixture").unwrap();
    let tool = ToolSpec::new("lookup", None, json!({"type":"array"})).unwrap();
    let error = model
        .generate(prompt().with_tools([tool]), CallOptions::default())
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidInput);

    let with_schema = |schema| {
        prompt().with_structured_output(StructuredOutputSpec {
            name: "fixture".to_owned(),
            description: None,
            schema,
            strict: true,
        })
    };
    for schema in [
        json!({"type":"object"}),
        json!({"type":"object","additionalProperties":true}),
        json!({"anyOf":[{"type":"null"},{"type":"string","maxLength":5}]}),
        json!({"type":"array","items":{"type":"integer","minimum":0}}),
        json!({"type":"array","minItems":2}),
        json!({"type":"string","pattern":"a(?=b)"}),
        json!({"$ref":"https://fixture.invalid/schema"}),
        json!({"$ref":"#/$defs/loop","$defs":{"loop":{"$ref":"#/$defs/loop"}}}),
    ] {
        let error = model
            .generate(with_schema(schema), CallOptions::default())
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
    }
    assert!(server.received_requests().await.unwrap().is_empty());
    let schema = json!({"type":"object","additionalProperties":false,"properties":{"nullable":{"enum":[null, "known"]}}});
    Mock::given(path("/model/fixture/converse"))
        .respond_with(text_response())
        .expect(1)
        .mount(&server)
        .await;
    model
        .generate(with_schema(schema), CallOptions::default())
        .await
        .unwrap();
}

#[tokio::test]
async fn merged_turns_enforce_document_count_and_encoded_request_budget() {
    let server = MockServer::start().await;
    let document = MessagePart::pdf_bytes(vec![7_u8; 16]);
    let documents =
        |count| Message::user_parts(std::iter::repeat_n(document.clone(), count)).unwrap();
    let request = LanguageRequest::new(vec![Message::user("é"), documents(1)]);
    let expected = json!({"messages":[{"role":"user","content":[{"text":"é"},
        {"document":{"format":"pdf","name":"document","source":{"bytes":STANDARD.encode([7_u8; 16])}}}]}]});
    let exact_budget = serde_json::to_vec(&expected).unwrap().len();
    let configured_model = |max_request_bytes| {
        custom_builder(&server, "fixture-media")
            .with_credential(BedrockCredential::unauthenticated())
            .with_http_transport_settings(
                ProviderHttpTransportSettings::strict_direct()
                    .with_limits(TransportLimits {
                        max_request_bytes,
                        ..TransportLimits::default()
                    })
                    .unwrap(),
            )
            .build()
            .unwrap()
            .language("fixture")
            .unwrap()
    };
    let oversized = configured_model(exact_budget - 1)
        .generate(request.clone(), CallOptions::default())
        .await
        .unwrap_err();
    assert_eq!(oversized.kind(), ErrorKind::InvalidInput);
    let model = custom_provider(&server).language("fixture").unwrap();
    let error = model
        .generate(
            LanguageRequest::new(vec![Message::user("read"), documents(3), documents(3)]),
            CallOptions::default(),
        )
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidInput);
    assert!(server.received_requests().await.unwrap().is_empty());

    Mock::given(path("/model/fixture/converse"))
        .and(body_json(expected))
        .respond_with(text_response())
        .expect(1)
        .mount(&server)
        .await;
    configured_model(exact_budget)
        .generate(request, CallOptions::default())
        .await
        .unwrap();
}

#[tokio::test]
async fn cache_checkpoints_validate_wire_order_count_and_placement() {
    let server = MockServer::start().await;
    let provider = custom_provider(&server);
    let claude = provider.language(models::CLAUDE_SONNET_4_6).unwrap();
    let tool = ToolSpec::new("lookup", None, json!({"type":"object"}))
        .unwrap()
        .with_provider_annotation(
            &BedrockCachePoint::default().with_ttl(BedrockCacheTtl::FiveMinutes),
        )
        .unwrap();
    let system = Message::system("instructions")
        .with_provider_annotation(&BedrockCachePoint::default().with_ttl(BedrockCacheTtl::OneHour))
        .unwrap();
    let checkpointed_text = || {
        MessagePart::text("text")
            .with_provider_annotation(&BedrockCachePoint::default())
            .unwrap()
    };
    let visible_reasoning = MessagePart::new(ContentPart::Reasoning {
        text: "observed".to_owned(),
    })
    .with_provider_annotation(&BedrockCachePoint::default())
    .unwrap();
    for request in [
        LanguageRequest::new(vec![system, Message::user("question")]).with_tools([tool.clone()]),
        LanguageRequest::new(vec![
            Message::user_parts(std::iter::repeat_with(checkpointed_text).take(5)).unwrap(),
        ]),
        LanguageRequest::new(vec![
            Message::new(MessageRole::Assistant, [visible_reasoning]),
            Message::user("next"),
        ]),
        LanguageRequest::new(vec![
            Message::user_parts([checkpointed_text()])
                .unwrap()
                .with_provider_annotation(&BedrockCachePoint::default())
                .unwrap(),
        ]),
    ] {
        let error = claude
            .generate(request, CallOptions::default())
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
    }
    let nova = provider.language(models::AMAZON_NOVA_LITE).unwrap();
    let error = nova
        .generate(prompt().with_tools([tool]), CallOptions::default())
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Unsupported);
    assert!(server.received_requests().await.unwrap().is_empty());
}

#[test]
fn validates_guardrail_ids_and_counts_unicode_field_paths_by_character() {
    let mut native = BedrockConverseOptions::default();
    for (id, valid) in [
        ("guardrail012", true),
        ("Guardrail012", false),
        ("guardrail-012", false),
        (
            "arn:aws-eusc:bedrock:eusc-de-east-1:123456789012:guardrail/gr012",
            true,
        ),
        (
            "arn:aws:bedrock:us-east-1:123456789012:guardrail/GR012",
            false,
        ),
    ] {
        native.guardrail_config = Some(BedrockGuardrailConfig::new(id, "2"));
        assert_eq!(native.validate().is_ok(), valid, "{id}");
    }
    native.guardrail_config = None;
    native.additional_model_response_field_paths = vec![format!("/{}", "🦀".repeat(255))];
    native
        .request_metadata
        .insert("request".to_owned(), format!("{}\t\n", "x".repeat(254)));
    assert!(native.validate().is_ok());
    native.additional_model_response_field_paths[0].push('é');
    assert!(native.validate().is_err());
    native.additional_model_response_field_paths.clear();
    native
        .request_metadata
        .get_mut("request")
        .unwrap()
        .push('x');
    assert!(native.validate().is_err());
    native
        .request_metadata
        .insert("request".to_owned(), "x\u{a0}y".to_owned());
    assert!(native.validate().is_err());
}

#[tokio::test]
async fn reasoning_replays_only_for_the_original_scope_and_model() {
    let server = MockServer::start().await;
    let provider = custom_provider(&server);
    let first = provider.language("future.language").unwrap();
    let other_model = provider.language("other.language").unwrap();
    let other_scope = custom_builder(&server, "other-replay-domain")
        .with_credential(siumai_provider_bedrock::BedrockCredential::unauthenticated())
        .build()
        .unwrap()
        .language("future.language")
        .unwrap();
    let signed = json!({"reasoningContent":{"reasoningText":{"text":"reasoning detail","signature":"fixture-signature"}}});
    let redacted = json!({"reasoningContent":{"redactedContent":"aGlkZGVu"}});
    let unsigned = json!({"reasoningContent":{"reasoningText":{"text":"observation"}}});
    let mut parts = vec![
        signed.clone(),
        redacted.clone(),
        unsigned,
        json!({"text":"answer"}),
    ];
    Mock::given(path("/model/future.language/converse"))
        .and(body_json(json!({"messages":[{"role":"user","content":[{"text":"fixture prompt"}]}]})))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"output":{"message":{"role":"assistant","content":parts}},"stopReason":"max_tokens"})))
        .expect(1).mount(&server).await;
    let response = first
        .generate(prompt(), CallOptions::default())
        .await
        .unwrap();
    assert_eq!(
        response.termination(),
        &LanguageTermination::Incomplete(LanguageIncompleteReason::MaxOutputTokens)
    );
    assert_eq!(response.usage().input_tokens, UsageValue::Unknown);
    let history = response.project_assistant_history().into_message().unwrap();
    let items = history
        .content()
        .iter()
        .filter_map(|part| match part.content() {
            ContentPart::ProviderOpaque(item) => Some(item),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(items.len(), 2);
    assert_eq!(items[0].provenance().scope(), first.descriptor().scope());
    assert!(!format!("{:?}", items[0]).contains("fixture-signature"));
    assert!(history.content().iter().any(
        |part| matches!(part.content(), ContentPart::Reasoning {text} if text == "observation")
    ));
    parts = vec![signed, redacted, json!({"text":"answer"})];
    for (model, expected) in [
        (&first, parts),
        (&other_scope, vec![json!({"text":"answer"})]),
        (&other_model, vec![json!({"text":"answer"})]),
    ] {
        Mock::given(path(format!("/model/{}/converse", model.model_id().as_str())))
            .and(body_json(json!({"messages":[{"role":"assistant","content":expected},{"role":"user","content":[{"text":"next"}]}]})))
            .respond_with(text_response()).expect(1).mount(&server).await;
        let request = || LanguageRequest::new(vec![history.clone(), Message::user("next")]);
        let response = model
            .generate(request(), CallOptions::default())
            .await
            .unwrap();
        assert_eq!(response.output_text().as_deref(), Some("fixture answer"));
        assert_eq!(response.warnings().len(), usize::from(expected.len() == 1));
        assert!(!format!("{:?}", response.warnings()).contains("fixture-signature"));
        Mock::given(path(format!(
            "/model/{}/converse-stream",
            model.model_id().as_str()
        )))
        .and(body_json(json!({"messages":[{"role":"assistant","content":expected},{"role":"user","content":[{"text":"next"}]}]})))
        .respond_with(stream_response(text_stream("ok", "end_turn")))
        .expect(1)
        .mount(&server)
        .await;
        let events = model
            .stream(request(), CallOptions::default())
            .await
            .unwrap()
            .collect::<Vec<_>>()
            .await;
        let Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response: streamed })) =
            events.last()
        else {
            panic!("missing terminal")
        };
        assert_eq!(response.warnings(), streamed.warnings());
    }
}

#[tokio::test]
async fn claude_reasoning_follows_the_selected_model_contract() {
    let server = MockServer::start().await;
    let provider = custom_provider(&server);
    for (model, effort, fields) in [
        (
            models::CLAUDE_HAIKU_5_5,
            ReasoningEffort::None,
            json!({"thinking":{"type":"disabled"}}),
        ),
        (
            "ca.anthropic.claude-sonnet-5-5",
            ReasoningEffort::Low,
            json!({"thinking":{"type":"adaptive"}, "output_config":{"effort":"low"}}),
        ),
        (
            models::CLAUDE_FABLE_5_2,
            ReasoningEffort::High,
            json!({"thinking":{"type":"adaptive"}, "output_config":{"effort":"high"}}),
        ),
        (
            models::CLAUDE_MYTHOS_5_2,
            ReasoningEffort::High,
            json!({"thinking":{"type":"adaptive"}, "output_config":{"effort":"high"}}),
        ),
    ] {
        Mock::given(path(format!("/model/{model}/converse")))
            .and(body_json(json!({
                "messages": [{"role":"user", "content":[{"text":"fixture prompt"}]}],
                "additionalModelRequestFields": fields,
            })))
            .respond_with(text_response())
            .expect(1)
            .mount(&server)
            .await;
        provider
            .language(model)
            .unwrap()
            .generate(prompt().with_reasoning(effort), CallOptions::default())
            .await
            .unwrap();
    }
    for model in [
        models::CLAUDE_SONNET_5_5,
        models::CLAUDE_OPUS_5_5,
        models::CLAUDE_FABLE_5_2,
        models::CLAUDE_MYTHOS_5_2,
    ] {
        let model = provider.language(model).unwrap();
        let error = model
            .generate(
                prompt().with_reasoning(ReasoningEffort::None),
                CallOptions::default(),
            )
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Unsupported);

        let mut native = BedrockConverseOptions::default();
        native.reasoning = Some(BedrockReasoningConfig::BudgetTokens(1024));
        let options = CallOptions::default()
            .with_provider_options(&native)
            .unwrap();
        let error = model.generate(prompt(), options).await.unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Unsupported);
    }
    for id in [
        models::CLAUDE_HAIKU_4_5,
        "us.anthropic.claude-opus-4-5-20251101-v1:0",
    ] {
        let model = provider.language(id).unwrap();
        for effort in [None, Some(BedrockReasoningEffort::High)] {
            let native = BedrockConverseOptions::default().with_adaptive_thinking(effort);
            let options = CallOptions::default()
                .with_provider_options(&native)
                .unwrap();
            assert_eq!(
                model.generate(prompt(), options).await.unwrap_err().kind(),
                ErrorKind::Unsupported
            );
        }
    }
    assert_eq!(server.received_requests().await.unwrap().len(), 4);
}

#[tokio::test]
async fn claude_betas_reject_known_nova_but_allow_unknown_models() {
    let server = MockServer::start().await;
    let provider = custom_provider(&server);
    let mut native = BedrockConverseOptions::default();
    native.anthropic_beta.push("fixture-beta-2025-05-14".into());
    for id in [models::AMAZON_NOVA_LITE, "us.amazon.nova-2-lite-v1:0"] {
        let model = provider.language(id).unwrap();
        let options = CallOptions::default()
            .with_provider_options_for(&model, &native)
            .unwrap();
        let error = model.generate(prompt(), options).await.unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Unsupported);
        assert!(error.message().contains("anthropic_beta"));
    }
    assert!(server.received_requests().await.unwrap().is_empty());

    native.reasoning = Some(BedrockReasoningConfig::Adaptive);
    let future = provider.language("amazon.future-model-v1:0").unwrap();
    Mock::given(path("/model/amazon.future-model-v1%3A0/converse"))
        .and(body_json(json!({
            "messages":[{"role":"user","content":[{"text":"fixture prompt"}]}],
            "additionalModelRequestFields":{"anthropic_beta":["fixture-beta-2025-05-14"], "thinking":{"type":"adaptive"}}
        })))
        .respond_with(text_response())
        .expect(1).mount(&server).await;
    let options = CallOptions::default()
        .with_provider_options_for(&future, &native)
        .unwrap();
    future.generate(prompt(), options).await.unwrap();
}

#[tokio::test]
async fn validates_model_combinations_after_merging_portable_and_native_options() {
    let server = MockServer::start().await;
    let provider = custom_provider(&server);
    let defaults = CallOptions::default();
    let tool = ToolSpec::new("lookup", None, json!({"type":"object"})).unwrap();
    let nova = provider.language(models::AMAZON_NOVA_2_LITE).unwrap();
    let mut native = BedrockConverseOptions::default();
    native.reasoning = Some(BedrockReasoningConfig::NovaEffort(
        BedrockReasoningEffort::High,
    ));
    let error = nova
        .generate(
            prompt().with_max_output_tokens(2048),
            defaults.clone().with_provider_options(&native).unwrap(),
        )
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidInput);

    let sonnet = provider.language(models::CLAUDE_SONNET_5_5).unwrap();
    let request = prompt()
        .with_tools([tool.clone()])
        .with_tool_choice(ToolChoice::Named {
            name: "lookup".to_owned(),
        });
    let error = sonnet
        .generate(request, defaults.clone())
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Unsupported);

    let haiku = provider.language(models::CLAUDE_HAIKU_4_5).unwrap();
    let request = prompt().with_temperature(0.5).with_top_p(0.75);
    let error = haiku.generate(request, defaults.clone()).await.unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidInput);
    native.reasoning = None;
    native
        .additional_model_request_fields
        .insert("top_p".into(), json!(0.75));
    let error = haiku
        .generate(
            prompt().with_temperature(0.5),
            defaults
                .clone()
                .with_provider_options_for(&haiku, &native)
                .unwrap(),
        )
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidInput);

    let sonnet = provider.language(models::CLAUDE_SONNET_4_6).unwrap();
    native.additional_model_request_fields.clear();
    native.reasoning = Some(BedrockReasoningConfig::BudgetTokens(2048));
    let request = prompt().with_tools([tool]).with_max_output_tokens(1024);
    let error = sonnet
        .generate(
            request.clone(),
            defaults.clone().with_provider_options(&native).unwrap(),
        )
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidInput);
    assert!(server.received_requests().await.unwrap().is_empty());

    native.additional_model_request_fields.insert(
        "anthropic_beta".into(),
        json!(["interleaved-thinking-2025-05-14"]),
    );
    Mock::given(path("/model/anthropic.claude-sonnet-4-6/converse"))
        .and(body_json(json!({
            "messages":[{"role":"user","content":[{"text":"fixture prompt"}]}],
            "toolConfig":{"tools":[{"toolSpec":{"name":"lookup","inputSchema":{"json":{"type":"object"}}}}]},
            "inferenceConfig":{"maxTokens":1024},
            "additionalModelRequestFields":{
                "anthropic_beta":["interleaved-thinking-2025-05-14"],
                "thinking":{"type":"enabled","budget_tokens":2048},
            },
        })))
        .respond_with(text_response()).expect(1).mount(&server).await;
    sonnet
        .generate(
            request,
            defaults
                .clone()
                .with_provider_options_for(&sonnet, &native)
                .unwrap(),
        )
        .await
        .unwrap();

    let nova = provider.language(models::AMAZON_NOVA_LITE).unwrap();
    let mut native = BedrockConverseOptions::default();
    native.nova_top_k = Some(128);
    Mock::given(path("/model/amazon.nova-lite-v1%3A0/converse"))
        .and(body_json(json!({
            "messages":[{"role":"user","content":[{"text":"fixture prompt"}]}],
            "additionalModelRequestFields":{"inferenceConfig":{"topK":128}},
        })))
        .respond_with(text_response())
        .expect(1)
        .mount(&server)
        .await;
    nova.generate(
        prompt(),
        defaults.clone().with_provider_options(&native).unwrap(),
    )
    .await
    .unwrap();
    native.nova_top_k = Some(129);
    assert!(native.validate().is_err());
    native.nova_top_k = None;
    native
        .additional_model_request_fields
        .insert("inferenceConfig".into(), json!({"topK":128}));
    assert!(native.validate().is_err());
}

#[tokio::test]
async fn converse_stream_orders_content_and_flushes_usage_after_message_stop() {
    let server = MockServer::start().await;
    let model = custom_provider(&server)
        .language("fixture.stream:0")
        .unwrap();
    let events = [
        event("messageStart", json!({"role":"assistant"})),
        event("contentBlockDelta", json!({"contentBlockIndex":0,"delta":{"reasoningContent":{"text":"consider"}}})),
        event("contentBlockDelta", json!({"contentBlockIndex":0,"delta":{"reasoningContent":{"signature":"fixture-proof"}}})),
        event("contentBlockStop", json!({"contentBlockIndex":0})),
        event("contentBlockDelta", json!({"contentBlockIndex":1,"delta":{"reasoningContent":{"redactedContent":"YQ=="}}})),
        event("contentBlockDelta", json!({"contentBlockIndex":1,"delta":{"reasoningContent":{"redactedContent":"Yg=="}}})),
        event("contentBlockStop", json!({"contentBlockIndex":1})),
        event("contentBlockDelta", json!({"contentBlockIndex":2,"delta":{"text":"answer"}})),
        event("contentBlockStart", json!({"contentBlockIndex":3,"start":{"toolUse":{"toolUseId":"stream-tool.1","name":"lookup"}}})),
        event("contentBlockDelta", json!({"contentBlockIndex":3,"delta":{"toolUse":{"input":"{\"q\":"}}})),
        event("contentBlockDelta", json!({"contentBlockIndex":3,"delta":{"toolUse":{"input":"\"file\"}"}}})),
        event("contentBlockStop", json!({"contentBlockIndex":3})),
        event("contentBlockStop", json!({"contentBlockIndex":2})),
        event("messageStop", json!({"stopReason":"tool_use","additionalModelResponseFields":{"flag":true}})),
        event("metadata", json!({"usage":{"inputTokens":11,"outputTokens":7,"cacheReadInputTokens":13}})),
    ].concat();
    Mock::given(path("/model/fixture.stream%3A0/converse-stream"))
        .and(header("content-type", "application/json"))
        .and(header("accept", STREAM_MIME))
        .respond_with(stream_response(events))
        .expect(1)
        .mount(&server)
        .await;
    let mut stream_options = BedrockConverseOptions::default();
    let mut guardrail = BedrockGuardrailConfig::new("fixtureguardrail", "DRAFT");
    guardrail.stream_processing_mode =
        Some(siumai_provider_bedrock::BedrockGuardrailStreamProcessingMode::Async);
    stream_options.guardrail_config = Some(guardrail);
    let stream = model
        .stream(
            prompt(),
            CallOptions::default()
                .with_provider_options_for(&model, &stream_options)
                .unwrap(),
        )
        .await
        .unwrap();
    let received = stream.collect::<Vec<_>>().await;
    assert!(matches!(
        received.first(),
        Some(LanguageStreamEvent::Started { .. })
    ));
    assert!(matches!(
        received.get(1),
        Some(LanguageStreamEvent::ReasoningStart { .. })
    ));
    assert!(
        matches!(received.get(2), Some(LanguageStreamEvent::ReasoningDelta { delta, .. }) if delta == "consider")
    );
    assert!(matches!(
        received.get(3),
        Some(LanguageStreamEvent::ReasoningEnd { .. })
    ));
    assert!(
        received
            .iter()
            .any(|event| matches!(event, LanguageStreamEvent::TextStart { .. }))
    );
    assert!(received.iter().any(
        |event| matches!(event, LanguageStreamEvent::TextDelta { delta, .. } if delta == "answer")
    ));
    assert!(
        received
            .iter()
            .any(|event| matches!(event, LanguageStreamEvent::TextEnd { .. }))
    );
    assert!(received.iter().any(|event| matches!(event, LanguageStreamEvent::ToolInputStart { id, .. } if id == "stream-tool.1")));
    assert_eq!(
        received
            .iter()
            .filter(|event| matches!(event, LanguageStreamEvent::ToolInputDelta { .. }))
            .count(),
        2
    );
    assert!(received.iter().any(|event| matches!(event, LanguageStreamEvent::ToolCall(call) if call.arguments() == &json!({"q":"file"}))));
    assert!(
        matches!(&received[received.len() - 2], LanguageStreamEvent::Usage(usage) if usage.usage().input_tokens_opt() == Some(24))
    );
    let Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response })) =
        received.last()
    else {
        panic!("expected a completed stream: {received:?}");
    };
    assert_eq!(
        received
            .iter()
            .filter(|event| event.terminal().is_some())
            .count(),
        1
    );
    assert_eq!(
        response.termination(),
        &LanguageTermination::Completed(LanguageCompletionReason::ToolCalls)
    );
    assert_eq!(response.usage().total_tokens_opt(), Some(31));
    assert_eq!(response.usage().cache_write_tokens_opt(), None);
    let parts = response.content();
    assert!(
        matches!(&parts[1], ContentPart::ProviderOpaque(item) if item.data()["reasoningText"]["signature"] == "fixture-proof")
    );
    assert!(
        matches!(&parts[2], ContentPart::ProviderOpaque(item) if item.data()["redactedContent"] == "YWI=")
    );
    assert!(matches!(&parts[3], ContentPart::Text { text } if text == "answer"));
    assert!(matches!(&parts[4], ContentPart::ToolCall(call) if call.id() == "stream-tool.1"));
    assert_eq!(
        response.provider_metadata()["bedrock"]["additionalModelResponseFields"]["flag"],
        true
    );
}

#[tokio::test]
async fn buffered_and_streaming_tool_identity_fails_closed() {
    let server = MockServer::start().await;
    let provider = custom_provider(&server);
    let server_tool = json!({"toolUseId":"server-call","name":"lookup","type":"server_tool_use"});
    let local_tool = json!({"toolUseId":"local-call","name":"lookup"});
    for (name, identities, kind) in [
        ("server-tool", vec![server_tool], ErrorKind::Unsupported),
        (
            "duplicate-tool",
            vec![local_tool.clone(), local_tool],
            ErrorKind::ProtocolViolation,
        ),
    ] {
        let mut content = Vec::new();
        let mut events = vec![event("messageStart", json!({"role":"assistant"}))];
        for (index, identity) in identities.into_iter().enumerate() {
            events.extend([
                event(
                    "contentBlockStart",
                    json!({"contentBlockIndex":index,"start":{"toolUse":identity}}),
                ),
                event(
                    "contentBlockDelta",
                    json!({"contentBlockIndex":index,"delta":{"toolUse":{"input":"{}"}}}),
                ),
                event("contentBlockStop", json!({"contentBlockIndex":index})),
            ]);
            let mut tool = identity;
            tool["input"] = json!({});
            content.push(json!({"toolUse":tool}));
        }
        Mock::given(path(format!("/model/{name}/converse")))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"output":{"message":{"role":"assistant","content":content}},"stopReason":"tool_use"})))
            .expect(1).mount(&server).await;
        Mock::given(path(format!("/model/{name}/converse-stream")))
            .respond_with(stream_response(events.concat()))
            .expect(1)
            .mount(&server)
            .await;

        let model = provider.language(name).unwrap();
        let error = model
            .generate(prompt(), CallOptions::default())
            .await
            .unwrap_err();
        assert_eq!(error.kind(), kind);
        let events = model
            .stream(prompt(), CallOptions::default())
            .await
            .unwrap()
            .collect::<Vec<_>>()
            .await;
        assert!(
            matches!(events.last(), Some(LanguageStreamEvent::Terminal(StreamTerminal::Failed { error, .. })) if error.kind() == kind)
        );
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, LanguageStreamEvent::ToolCall(_)))
        );
        if kind == ErrorKind::Unsupported {
            assert!(!events.iter().any(|event| matches!(
                event,
                LanguageStreamEvent::ToolInputStart { .. }
                    | LanguageStreamEvent::ToolInputDelta { .. }
            )));
        }
    }
}

#[tokio::test]
async fn incomplete_stops_discard_failed_schema_output_and_never_release_tools() {
    let server = MockServer::start().await;
    let provider = custom_provider(&server);
    for (reason, input) in [
        ("schema_enforcement_failed", "{}"),
        ("malformed_tool_use", "{"),
        ("malformed_model_output", "{}"),
        ("model_context_window_exceeded", "{"),
        ("max_tokens", "{"),
    ] {
        let text = "observable partial answer";
        let mut tool = json!({"toolUseId":"call","name":"lookup"});
        let events = [
            event("messageStart", json!({"role":"assistant"})),
            event(
                "contentBlockDelta",
                json!({"contentBlockIndex":0,"delta":{"text":text}}),
            ),
            event("contentBlockStop", json!({"contentBlockIndex":0})),
            event(
                "contentBlockStart",
                json!({"contentBlockIndex":1,"start":{"toolUse":tool}}),
            ),
            event(
                "contentBlockDelta",
                json!({"contentBlockIndex":1,"delta":{"toolUse":{"input":input}}}),
            ),
            event("contentBlockStop", json!({"contentBlockIndex":1})),
            event("messageStop", json!({"stopReason":reason})),
            event("metadata", json!({})),
        ];
        tool["input"] = serde_json::from_str(input).unwrap_or_else(|_| json!(input));
        let content = json!([{"text":text}, {"toolUse":tool}]);
        Mock::given(path(format!("/model/{reason}/converse")))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"output":{"message":{"role":"assistant","content":content}},"stopReason":reason})))
            .expect(1).mount(&server).await;
        Mock::given(path(format!("/model/{reason}/converse-stream")))
            .respond_with(stream_response(events.concat()))
            .expect(1)
            .mount(&server)
            .await;
        let model = provider.language(reason).unwrap();
        let buffered = model
            .generate(prompt(), CallOptions::default())
            .await
            .unwrap();
        let events = model
            .stream(prompt(), CallOptions::default())
            .await
            .unwrap()
            .collect::<Vec<_>>()
            .await;
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, LanguageStreamEvent::ToolCall(_)))
        );
        let Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed {
            response: streaming,
        })) = events.last()
        else {
            panic!("expected an incomplete terminal response");
        };
        let expected = LanguageTermination::Incomplete(if reason == "max_tokens" {
            LanguageIncompleteReason::MaxOutputTokens
        } else {
            LanguageIncompleteReason::Other(reason.to_owned())
        });
        for response in [&buffered, streaming.as_ref()] {
            assert_eq!(response.termination(), &expected);
            if reason == "schema_enforcement_failed" {
                assert!(response.content().is_empty());
            } else {
                assert_eq!(response.content(), &[ContentPart::text(text)]);
            }
        }
    }
}

#[tokio::test]
async fn responses_retain_citations_native_content_and_redacted_trace() {
    let server = MockServer::start().await;
    let model = custom_provider(&server).language("fixture.cited").unwrap();
    let citation = json!({
        "title":"Reference", "location":{"documentChar":{"documentIndex":0,"start":5,"end":12}},
        "sourceContent":[{"text":"excerpt"}],
    });
    let metadata = json!({
        "trace":{"guardrail":{"inputAssessment":{"fixture":"private-trace-canary"}}},
        "metrics":{"latencyMs":14}, "serviceTier":{"type":"flex"},
        "performanceConfig":{"latency":"optimized"}, "usage":{"inputTokens":2,"outputTokens":3},
    });
    let mut body = metadata.clone();
    body["output"] = json!({"message":{"role":"assistant","content":[
        {"citationsContent":{"content":[{"text":"Cited answer"}],"citations":[citation]}},
        {"image":{"format":"png","source":{"bytes":PNG}}},
    ]}});
    body["stopReason"] = json!("end_turn");
    Mock::given(path("/model/fixture.cited/converse"))
        .respond_with(ResponseTemplate::new(200).set_body_json(body))
        .expect(1)
        .mount(&server)
        .await;
    let events = [
        event("messageStart", json!({"role":"assistant"})),
        event(
            "contentBlockDelta",
            json!({"contentBlockIndex":0,"delta":{"text":"Cited answer"}}),
        ),
        event(
            "contentBlockDelta",
            json!({"contentBlockIndex":0,"delta":{"citation":citation}}),
        ),
        event("contentBlockStop", json!({"contentBlockIndex":0})),
        event(
            "contentBlockStart",
            json!({"contentBlockIndex":1,"start":{"image":{"format":"png"}}}),
        ),
        event(
            "contentBlockDelta",
            json!({"contentBlockIndex":1,"delta":{"image":{"source":{"bytes":PNG}}}}),
        ),
        event("contentBlockStop", json!({"contentBlockIndex":1})),
        event("messageStop", json!({"stopReason":"end_turn"})),
        event("metadata", metadata.clone()),
    ]
    .concat();
    Mock::given(path("/model/fixture.cited/converse-stream"))
        .respond_with(stream_response(events))
        .expect(1)
        .mount(&server)
        .await;

    let buffered = model
        .generate(prompt(), CallOptions::default())
        .await
        .unwrap();
    let events = model
        .stream(prompt(), CallOptions::default())
        .await
        .unwrap()
        .collect::<Vec<_>>()
        .await;
    let Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed {
        response: streaming,
    })) = events.last()
    else {
        panic!("expected cited response");
    };
    assert!(events.iter().any(|event| matches!(event, LanguageStreamEvent::Citation(citation) if citation.source_id == "document-0")));
    assert!(events.iter().any(|event| matches!(event, LanguageStreamEvent::ProviderOpaque(item) if item.kind() == "bedrock-image")));
    assert!(!format!("{events:?}").contains("private-trace-canary"));
    for response in [&buffered, streaming.as_ref()] {
        assert_eq!(response.output_text().as_deref(), Some("Cited answer"));
        assert!(matches!(&response.content()[1], ContentPart::Citation(part)
            if part.source_id == "document-0" && part.title.as_deref() == Some("Reference")
                && part.start == Some(5) && part.end == Some(12)
                && part.provider["bedrock"]["sourceContent"] == citation["sourceContent"]));
        assert!(
            matches!(&response.content()[2], ContentPart::ProviderOpaque(item)
            if item.kind() == "bedrock-image" && item.provenance().matches_replay_target(model.descriptor().scope()))
        );
        assert!(
            matches!(&response.content()[3], ContentPart::ProviderOpaque(item)
            if item.kind() == "bedrock-converse-trace" && item.data() == &metadata["trace"])
        );
        let native = &response.provider_metadata()["bedrock"];
        for key in ["metrics", "serviceTier", "performanceConfig"] {
            assert_eq!(native[key], metadata[key]);
        }
        assert_eq!(native["trace"]["opaqueItemKind"], "bedrock-converse-trace");
        assert!(!format!("{response:?}").contains("private-trace-canary"));
    }
}

#[tokio::test]
async fn stream_errors_preserve_partial_text_and_fail_closed_on_trailing_frames() {
    let server = MockServer::start().await;
    let provider = custom_provider(&server);
    let start = [
        event("messageStart", json!({"role":"assistant"})),
        event(
            "contentBlockDelta",
            json!({"contentBlockIndex":0,"delta":{"text":"partial answer"}}),
        ),
    ]
    .concat();
    let stop = [
        event("contentBlockStop", json!({"contentBlockIndex":0})),
        event("messageStop", json!({"stopReason":"end_turn"})),
    ]
    .concat();
    let metadata = event(
        "metadata",
        json!({"usage":{"inputTokens":5,"outputTokens":2}}),
    );
    let complete = [start.as_slice(), stop.as_slice(), metadata.as_slice()].concat();
    let cases = [
        ("early", start.clone(), ErrorKind::UnexpectedEof),
        (
            "missing-metadata",
            [start.as_slice(), stop.as_slice()].concat(),
            ErrorKind::UnexpectedEof,
        ),
        (
            "truncated-metadata",
            [
                start.as_slice(),
                stop.as_slice(),
                &metadata[..metadata.len() - 1],
            ]
            .concat(),
            ErrorKind::UnexpectedEof,
        ),
        (
            "early-metadata",
            [
                start.clone(),
                event(
                    "metadata",
                    json!({"usage":{"inputTokens":5,"outputTokens":2}}),
                ),
            ]
            .concat(),
            ErrorKind::ProtocolViolation,
        ),
        (
            "partial",
            [complete.as_slice(), b"unfinished"].concat(),
            ErrorKind::ProtocolViolation,
        ),
        (
            "exception",
            [
                start.as_slice(),
                exception("exception", ":exception-type", "throttlingException").as_slice(),
            ]
            .concat(),
            ErrorKind::RateLimited,
        ),
        (
            "after-stop",
            [
                complete.as_slice(),
                exception("error", ":error-code", "validationException").as_slice(),
            ]
            .concat(),
            ErrorKind::InvalidInput,
        ),
    ];
    for (name, body, kind) in cases {
        Mock::given(path(format!("/model/{name}/converse-stream")))
            .respond_with(stream_response(body))
            .expect(1)
            .mount(&server)
            .await;
        let stream = provider
            .language(name)
            .unwrap()
            .stream(
                prompt(),
                CallOptions::default().with_max_attempts(3).unwrap(),
            )
            .await
            .unwrap();
        let events = stream.collect::<Vec<_>>().await;
        assert_eq!(
            events
                .iter()
                .filter(|event| event.terminal().is_some())
                .count(),
            1
        );
        let Some(LanguageStreamEvent::Terminal(StreamTerminal::Failed {
            error,
            partial: Some(partial),
        })) = events.last()
        else {
            panic!("expected failed stream with partial output: {events:?}");
        };
        assert_eq!(error.kind(), kind);
        assert_eq!(partial.output_text().as_deref(), Some("partial answer"));
        assert!(!format!("{error:?} {error} {partial:?}").contains("fixture-private-exception"));
        if name == "partial" || name == "after-stop" {
            assert_eq!(partial.usage().output_tokens_opt(), Some(2));
        }
    }
}

#[tokio::test]
async fn stream_setup_errors_and_in_band_aws_exceptions_have_distinct_boundaries() {
    let server = MockServer::start().await;
    let provider = custom_provider(&server);
    Mock::given(path("/model/setup/converse-stream"))
        .respond_with(
            ResponseTemplate::new(403).insert_header("x-amzn-errortype", "AccessDeniedException"),
        )
        .expect(1)
        .mount(&server)
        .await;
    let model = provider.language("setup").unwrap();
    assert_eq!(
        model
            .stream(prompt(), CallOptions::default())
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::Authorization
    );
    Mock::given(path("/model/mime/converse-stream"))
        .respond_with(text_response())
        .expect(1)
        .mount(&server)
        .await;
    assert_eq!(
        provider
            .language("mime")
            .unwrap()
            .stream(prompt(), CallOptions::default())
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::ProtocolViolation
    );
    for (name, kind) in [
        ("accessDeniedException", ErrorKind::Authorization),
        ("modelTimeoutException", ErrorKind::Timeout),
        ("serviceUnavailableException", ErrorKind::Unavailable),
        ("internalServerException", ErrorKind::Provider),
        ("modelStreamErrorException", ErrorKind::Provider),
    ] {
        Mock::given(path(format!("/model/{name}/converse-stream")))
            .respond_with(stream_response(exception(
                "exception",
                ":exception-type",
                name,
            )))
            .expect(1)
            .mount(&server)
            .await;
        let events = provider
            .language(name)
            .unwrap()
            .stream(prompt(), CallOptions::default())
            .await
            .unwrap()
            .collect::<Vec<_>>()
            .await;
        assert!(
            matches!(events.as_slice(), [LanguageStreamEvent::Terminal(StreamTerminal::Failed { error, partial: None })] if error.kind() == kind)
        );
    }
}

fn exception(kind: &str, header: &str, code: &str) -> Vec<u8> {
    frame(
        &[(":message-type", kind), (header, code)],
        json!({"message":"fixture-private-exception"}),
    )
}

#[tokio::test]
async fn cited_documents_use_utf8_only_for_plain_text() {
    use siumai_provider_bedrock::BedrockDocumentCitations;
    assert_eq!(models::CLAUDE_OPUS_5_6, "anthropic.claude-opus-5-6");
    assert_eq!(models::CLAUDE_SONNET_5_6, "anthropic.claude-sonnet-5-6");
    let server = MockServer::start().await;
    let model = custom_provider(&server)
        .language(models::CLAUDE_SONNET_5_6)
        .unwrap();
    let cited = |part: MessagePart| {
        part.with_provider_annotation(&BedrockDocumentCitations::enabled())
            .unwrap()
    };
    let request = |parts: Vec<MessagePart>| {
        LanguageRequest::new(vec![
            Message::user("read"),
            Message::user_parts(parts).unwrap(),
        ])
    };
    for invalid in [
        MessagePart::file_bytes("text/plain", vec![0xff]),
        MessagePart::text("invalid"),
    ] {
        let error = model
            .generate(request(vec![cited(invalid)]), CallOptions::default())
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
    }
    Mock::given(path("/model/anthropic.claude-sonnet-5-6/converse"))
        .and(body_json(json!({"messages":[{"role":"user","content":[{"text":"read"},
            {"document":{"format":"txt","name":"document","citations":{"enabled":true},"source":{"text":"café"}}},
            {"document":{"format":"txt","name":"document-2","source":{"bytes":"/w=="}}},
            {"document":{"format":"pdf","name":"document-3","citations":{"enabled":true},"source":{"bytes":"Aw=="}}}]}]})))
        .respond_with(text_response()).expect(1).mount(&server).await;
    model
        .generate(
            request(vec![
                cited(MessagePart::file_bytes("text/plain", "café".as_bytes())),
                MessagePart::file_bytes("text/plain", vec![0xff]),
                cited(MessagePart::pdf_bytes(vec![3])),
            ]),
            CallOptions::default(),
        )
        .await
        .unwrap();
}

#[tokio::test]
async fn reasoning_events_require_visible_text_and_keep_replay_state() {
    let server = MockServer::start().await;
    let model = custom_provider(&server)
        .language("fixture.thinking")
        .unwrap();
    let mut frames = vec![event("messageStart", json!({"role":"assistant"}))];
    for (index, deltas) in [
        vec![json!({"text":""})],
        vec![json!({"signature":"proof"})],
        vec![json!({"redactedContent":"YQ=="})],
        vec![
            json!({"text":""}),
            json!({"text":"visible"}),
            json!({"text":""}),
        ],
    ]
    .into_iter()
    .enumerate()
    {
        for delta in deltas {
            frames.push(event(
                "contentBlockDelta",
                json!({"contentBlockIndex":index,"delta":{"reasoningContent":delta}}),
            ));
        }
        frames.push(event(
            "contentBlockStop",
            json!({"contentBlockIndex":index}),
        ));
    }
    frames.push(event(
        "messageStop",
        json!({"stopReason":"schema_enforcement_failed"}),
    ));
    frames.push(event("metadata", json!({})));
    Mock::given(path("/model/fixture.thinking/converse-stream"))
        .respond_with(stream_response(frames.concat()))
        .mount(&server)
        .await;
    let events = model
        .stream(prompt(), CallOptions::default())
        .await
        .unwrap()
        .collect::<Vec<_>>()
        .await;
    let visible = events
        .iter()
        .filter(|e| {
            matches!(
                e,
                LanguageStreamEvent::ReasoningStart { .. }
                    | LanguageStreamEvent::ReasoningDelta { .. }
                    | LanguageStreamEvent::ReasoningEnd { .. }
            )
        })
        .collect::<Vec<_>>();
    assert!(
        matches!(visible.as_slice(),[LanguageStreamEvent::ReasoningStart{..},LanguageStreamEvent::ReasoningDelta{delta,..},LanguageStreamEvent::ReasoningEnd{..}] if delta=="visible")
    );
    let Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response })) = events.last()
    else {
        panic!("missing terminal")
    };
    assert!(
        matches!(response.content(),[ContentPart::ProviderOpaque(signed),ContentPart::ProviderOpaque(redacted),ContentPart::Reasoning{text}] if signed.data()["reasoningText"]["signature"]=="proof" && redacted.data()["redactedContent"]=="YQ==" && text=="visible")
    );
}

#[tokio::test]
async fn empty_blocks_do_not_break_buffered_or_streamed_second_turns() {
    let server = MockServer::start().await;
    let model = custom_provider(&server).language("fixture.text").unwrap();
    Mock::given(path("/model/fixture.text/converse"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "output":{"message":{"role":"assistant","content":[{"text":""},{"text":" \nanswer"}]}},
            "stopReason":"end_turn"
        })))
        .mount(&server)
        .await;
    let mut frames = vec![event("messageStart", json!({"role":"assistant"}))];
    for (index, text) in ["", " \nanswer"].into_iter().enumerate() {
        frames.push(event(
            "contentBlockDelta",
            json!({"contentBlockIndex":index,"delta":{"text":text}}),
        ));
        frames.push(event(
            "contentBlockStop",
            json!({"contentBlockIndex":index}),
        ));
    }
    frames.push(event("messageStop", json!({"stopReason":"end_turn"})));
    frames.push(event("metadata", json!({})));
    Mock::given(path("/model/fixture.text/converse-stream"))
        .respond_with(stream_response(frames.concat()))
        .mount(&server)
        .await;
    let buffered = model
        .generate(prompt(), CallOptions::default())
        .await
        .unwrap();
    let events = model
        .stream(prompt(), CallOptions::default())
        .await
        .unwrap()
        .collect::<Vec<_>>()
        .await;
    let visible = events
        .iter()
        .filter(|event| {
            matches!(
                event,
                LanguageStreamEvent::TextStart { .. }
                    | LanguageStreamEvent::TextDelta { .. }
                    | LanguageStreamEvent::TextEnd { .. }
            )
        })
        .collect::<Vec<_>>();
    assert!(
        matches!(visible.as_slice(),[LanguageStreamEvent::TextStart{..}, LanguageStreamEvent::TextDelta{delta,..},LanguageStreamEvent::TextEnd{..}] if delta==" \nanswer")
    );
    let Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response })) = events.last()
    else {
        panic!("missing completion")
    };
    for result in [&buffered, response.as_ref()] {
        assert_eq!(result.content(), &[ContentPart::text(" \nanswer")]);
        let history = result.project_assistant_history().into_message().unwrap();
        model
            .generate(
                LanguageRequest::new(vec![
                    Message::user("first"),
                    history,
                    Message::user("second"),
                ]),
                CallOptions::default(),
            )
            .await
            .unwrap();
    }
}

#[tokio::test]
async fn claude_5_6_thinking_display_between_tools_and_cache_checkpoints() {
    use siumai_provider_bedrock::BedrockThinkingDisplay;

    let server = MockServer::start().await;
    let provider = custom_provider(&server);

    let opus = provider.language(models::CLAUDE_OPUS_5_6).unwrap();
    let sonnet = provider.language(models::CLAUDE_SONNET_5_6).unwrap();

    // Adaptive thinking + omitted display on Claude Opus 5.6
    let omitted = BedrockConverseOptions::default()
        .with_adaptive_thinking(Some(BedrockReasoningEffort::High))
        .with_thinking_display(BedrockThinkingDisplay::Omitted);
    Mock::given(path("/model/anthropic.claude-opus-5-6/converse"))
        .and(body_json(json!({
            "messages": [{"role":"user","content":[{"text":"fixture prompt"}]}],
            "additionalModelRequestFields": {
                "thinking": {"type": "adaptive", "display": "omitted"},
                "output_config": {"effort": "high"}
            }
        })))
        .respond_with(text_response())
        .expect(1)
        .mount(&server)
        .await;
    opus.generate(
        prompt().with_reasoning(ReasoningEffort::High),
        CallOptions::default()
            .with_provider_options_for(&opus, &omitted)
            .unwrap(),
    )
    .await
    .unwrap();

    // between_tools mode on Claude Sonnet 5.6
    let between_tools = BedrockConverseOptions::default().with_between_tools_thinking();
    Mock::given(path("/model/anthropic.claude-sonnet-5-6/converse"))
        .and(body_json(json!({
            "messages": [{"role":"user","content":[{"text":"fixture prompt"}]}],
            "additionalModelRequestFields": {"thinking": {"type": "between_tools"}}
        })))
        .respond_with(text_response())
        .expect(1)
        .mount(&server)
        .await;
    sonnet
        .generate(
            prompt(),
            CallOptions::default()
                .with_provider_options_for(&sonnet, &between_tools)
                .unwrap(),
        )
        .await
        .unwrap();

    // Manual thinking + summarized display on Claude Sonnet 4.6
    let sonnet46 = provider.language(models::CLAUDE_SONNET_4_6).unwrap();
    let mut manual_summarized =
        BedrockConverseOptions::default().with_thinking_display(BedrockThinkingDisplay::Summarized);
    manual_summarized.reasoning = Some(BedrockReasoningConfig::BudgetTokens(1024));
    Mock::given(path("/model/anthropic.claude-sonnet-4-6/converse"))
        .and(body_json(json!({
            "messages": [{"role":"user","content":[{"text":"fixture prompt"}]}],
            "additionalModelRequestFields": {
                "thinking": {"type": "enabled", "budget_tokens": 1024, "display": "summarized"}
            }
        })))
        .respond_with(text_response())
        .expect(1)
        .mount(&server)
        .await;
    sonnet46
        .generate(
            prompt(),
            CallOptions::default()
                .with_provider_options_for(&sonnet46, &manual_summarized)
                .unwrap(),
        )
        .await
        .unwrap();

    // Claude 5.6 rejects disabled thinking, manual budget, and >4 cache checkpoints
    for model in [&opus, &sonnet] {
        assert_eq!(
            model
                .generate(
                    prompt().with_reasoning(ReasoningEffort::None),
                    CallOptions::default()
                )
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::Unsupported
        );
        let mut manual = BedrockConverseOptions::default();
        manual.reasoning = Some(BedrockReasoningConfig::BudgetTokens(1024));
        assert_eq!(
            model
                .generate(
                    prompt(),
                    CallOptions::default()
                        .with_provider_options(&manual)
                        .unwrap()
                )
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::Unsupported
        );
        let five_checkpoints = LanguageRequest::new(vec![
            Message::user_parts(
                std::iter::repeat_with(|| {
                    MessagePart::text("x")
                        .with_provider_annotation(&BedrockCachePoint::default())
                        .unwrap()
                })
                .take(5),
            )
            .unwrap(),
        ]);
        assert_eq!(
            model
                .generate(five_checkpoints, CallOptions::default())
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
    }
    assert_eq!(server.received_requests().await.unwrap().len(), 3);
}

#[tokio::test]
async fn language_with_family_resolves_portable_reasoning_and_top_k_for_arns() {
    use siumai_provider_bedrock::BedrockModelFamily;

    let server = MockServer::start().await;
    let provider = custom_provider(&server);
    let arn = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/myprofile123";
    let encoded_path = "/model/arn%3Aaws%3Abedrock%3Aus-east-1%3A123456789012%3Aapplication-inference-profile%2Fmyprofile123/converse";

    // Contradictory family hint fails synchronously
    assert!(
        provider
            .language_with_family(models::AMAZON_NOVA_LITE, BedrockModelFamily::Anthropic)
            .is_err()
    );
    assert!(
        provider
            .language_with_family(models::CLAUDE_OPUS_5_6, BedrockModelFamily::AmazonNova)
            .is_err()
    );

    let claude_arn = provider
        .language_with_family(arn, BedrockModelFamily::Anthropic)
        .unwrap();
    assert_eq!(
        claude_arn.model_family(),
        Some(BedrockModelFamily::Anthropic)
    );
    Mock::given(path(encoded_path))
        .and(body_json(json!({
            "messages": [{"role":"user","content":[{"text":"fixture prompt"}]}],
            "additionalModelRequestFields": {
                "thinking": {"type": "adaptive"},
                "output_config": {"effort": "high"},
                "top_k": 40
            }
        })))
        .respond_with(text_response())
        .expect(1)
        .mount(&server)
        .await;
    claude_arn
        .generate(
            prompt()
                .with_reasoning(ReasoningEffort::High)
                .with_top_k(40),
            CallOptions::default(),
        )
        .await
        .unwrap();

    let nova_arn = provider
        .language_with_family(
            "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/novaprofile",
            BedrockModelFamily::AmazonNova,
        )
        .unwrap();
    Mock::given(path(
        "/model/arn%3Aaws%3Abedrock%3Aus-east-1%3A123456789012%3Aapplication-inference-profile%2Fnovaprofile/converse",
    ))
    .and(body_json(json!({
        "messages": [{"role":"user","content":[{"text":"fixture prompt"}]}],
        "additionalModelRequestFields": {
            "reasoningConfig": {"type": "enabled", "maxReasoningEffort": "medium"},
            "inferenceConfig": {"topK": 32}
        }
    })))
    .respond_with(text_response())
    .expect(1)
    .mount(&server)
    .await;
    nova_arn
        .generate(
            prompt()
                .with_reasoning(ReasoningEffort::Medium)
                .with_top_k(32),
            CallOptions::default(),
        )
        .await
        .unwrap();
}

#[tokio::test]
async fn media_deduplicates_document_names_and_supports_video_and_s3_locations() {
    use siumai_provider_bedrock::BedrockS3SourceAnnotation;

    let server = MockServer::start().await;
    let model = custom_provider(&server)
        .language(models::CLAUDE_SONNET_5_6)
        .unwrap();

    let s3_owner = BedrockS3SourceAnnotation::new().with_bucket_owner("123456789012");
    let request = LanguageRequest::new(vec![
        Message::user_parts([
            MessagePart::text("inspect all media"),
            MessagePart::pdf_bytes(vec![1_u8]),
            MessagePart::pdf_bytes(vec![2_u8]),
            MessagePart::new(ContentPart::Media(
                MediaPart::bytes("application/pdf", vec![3_u8]).with_name("report.pdf"),
            )),
            MessagePart::new(ContentPart::Media(
                MediaPart::bytes("application/pdf", vec![4_u8]).with_name("report.pdf"),
            )),
            MessagePart::file_bytes("video/mp4", vec![5_u8, 6_u8]),
            MessagePart::new(ContentPart::Media(MediaPart::url(
                "video/quicktime",
                "s3://media-bucket/clips/demo.mov",
            )))
            .with_provider_annotation(&s3_owner)
            .unwrap(),
            MessagePart::new(ContentPart::Media(MediaPart::url(
                "image/png",
                "s3://media-bucket/img/frame.png",
            ))),
        ])
        .unwrap(),
    ]);

    Mock::given(path("/model/anthropic.claude-sonnet-5-6/converse"))
        .and(body_json(json!({
            "messages": [{
                "role": "user",
                "content": [
                    {"text": "inspect all media"},
                    {"document": {"format": "pdf", "name": "document", "source": {"bytes": "AQ=="}}},
                    {"document": {"format": "pdf", "name": "document-2", "source": {"bytes": "Ag=="}}},
                    {"document": {"format": "pdf", "name": "report pdf", "source": {"bytes": "Aw=="}}},
                    {"document": {"format": "pdf", "name": "report pdf-2", "source": {"bytes": "BA=="}}},
                    {"video": {"format": "mp4", "source": {"bytes": "BQY="}}},
                    {"video": {"format": "mov", "source": {"s3Location": {"uri": "s3://media-bucket/clips/demo.mov", "bucketOwner": "123456789012"}}}},
                    {"image": {"format": "png", "source": {"s3Location": {"uri": "s3://media-bucket/img/frame.png"}}}}
                ]
            }]
        })))
        .respond_with(text_response())
        .expect(1)
        .mount(&server)
        .await;
    model
        .generate(request, CallOptions::default())
        .await
        .unwrap();

    // Ordinary HTTP(S) URLs remain rejected with Unsupported
    let http_video = LanguageRequest::new(vec![
        Message::user_parts([MessagePart::new(ContentPart::Media(MediaPart::url(
            "video/mp4",
            "https://example.invalid/clip.mp4",
        )))])
        .unwrap(),
    ]);
    assert_eq!(
        model
            .generate(http_video, CallOptions::default())
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::Unsupported
    );

    // Invalid S3 bucket owner rejected by annotation validation
    assert!(
        MessagePart::new(ContentPart::Media(MediaPart::url(
            "image/png",
            "s3://media-bucket/img/frame.png",
        )))
        .with_provider_annotation(&BedrockS3SourceAnnotation::new().with_bucket_owner("bad"))
        .is_err()
    );
}

#[tokio::test]
async fn tool_outcome_parts_strict_tools_generation_controls_and_redacted_reasoning() {
    use siumai_core::ToolResultPart;

    let server = MockServer::start().await;
    let provider = custom_provider(&server);
    let claude = provider.language(models::CLAUDE_SONNET_5_6).unwrap();

    let strict_tool = ToolSpec::new(
        "inspect",
        Some("Inspect data".to_owned()),
        json!({
            "type": "object",
            "properties": {"id": {"type": "string"}},
            "required": ["id"],
            "additionalProperties": false
        }),
    )
    .unwrap()
    .with_strict(true);

    let assistant = Message::assistant_parts([ContentPart::ToolCall(
        ToolCall::local("call-parts", "inspect", json!({"id": "1"})).unwrap(),
    )])
    .unwrap();
    let multimodal_result = Message::tool_result(ToolResult {
        call_id: "call-parts".to_owned(),
        name: "inspect".to_owned(),
        outcome: ToolOutcome::parts(vec![
            ToolResultPart::text("summary"),
            ToolResultPart::json(json!({"ok": true})),
            ToolResultPart::media(MediaPart::bytes("image/png", STANDARD.decode(PNG).unwrap())),
            ToolResultPart::media(MediaPart::bytes("application/pdf", vec![9_u8])),
        ]),
    });

    let redacted_reasoning =
        json!({"reasoningContent": {"redactedReasoning": {"data": "opaque-redacted-payload"}}});
    Mock::given(path("/model/anthropic.claude-sonnet-5-6/converse"))
        .and(body_json(json!({
            "messages": [
                {"role": "user", "content": [{"text": "go"}]},
                {"role": "assistant", "content": [{"toolUse": {"toolUseId": "call-parts", "name": "inspect", "input": {"id": "1"}}}]},
                {"role": "user", "content": [{
                    "toolResult": {
                        "toolUseId": "call-parts",
                        "content": [
                            {"text": "summary"},
                            {"json": {"ok": true}},
                            {"image": {"format": "png", "source": {"bytes": PNG}}},
                            {"document": {"format": "pdf", "name": "document", "source": {"bytes": "CQ=="}}}
                        ]
                    }
                }]}
            ],
            "toolConfig": {
                "tools": [{
                    "toolSpec": {
                        "name": "inspect",
                        "description": "Inspect data",
                        "strict": true,
                        "inputSchema": {
                            "json": {
                                "type": "object",
                                "properties": {"id": {"type": "string"}},
                                "required": ["id"],
                                "additionalProperties": false
                            }
                        }
                    }
                }]
            },
            "additionalModelRequestFields": {"top_k": 25}
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "output": {
                "message": {
                    "role": "assistant",
                    "content": [redacted_reasoning, {"text": "done"}]
                }
            },
            "stopReason": "end_turn"
        })))
        .expect(1)
        .mount(&server)
        .await;

    let response = claude
        .generate(
            LanguageRequest::new(vec![Message::user("go"), assistant, multimodal_result])
                .with_tools([strict_tool.clone()])
                .with_top_k(25),
            CallOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(response.output_text().as_deref(), Some("done"));
    assert!(matches!(
        &response.content()[0],
        ContentPart::ProviderOpaque(item)
            if item.data()["redactedReasoning"]["data"] == "opaque-redacted-payload"
    ));

    // Presence / frequency penalties are rejected explicitly instead of silently dropped
    assert_eq!(
        claude
            .generate(prompt().with_presence_penalty(0.5), CallOptions::default())
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::Unsupported
    );
    assert_eq!(
        claude
            .generate(prompt().with_frequency_penalty(0.5), CallOptions::default())
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::Unsupported
    );

    // Strict tool without additionalProperties: false fails validation
    let open_strict_tool = ToolSpec::new("open", None, json!({"type": "object"}))
        .unwrap()
        .with_strict(true);
    assert_eq!(
        claude
            .generate(
                prompt().with_tools([open_strict_tool]),
                CallOptions::default()
            )
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );

    // Nova rejects strict: true
    let nova = provider.language(models::AMAZON_NOVA_LITE).unwrap();
    assert_eq!(
        nova.generate(prompt().with_tools([strict_tool]), CallOptions::default())
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::Unsupported
    );
}

#[tokio::test]
async fn stream_errors_preserve_provider_code_request_id_and_truncated_tool_partial() {
    use siumai_core::PartialLanguageOutputPart;

    let server = MockServer::start().await;
    let model = custom_provider(&server)
        .language(models::CLAUDE_SONNET_5_6)
        .unwrap();

    let body = [
        event("messageStart", json!({"role": "assistant"})),
        event(
            "contentBlockDelta",
            json!({"contentBlockIndex": 0, "delta": {"text": "partial text"}}),
        ),
        event("contentBlockStop", json!({"contentBlockIndex": 0})),
        event(
            "contentBlockStart",
            json!({"contentBlockIndex": 1, "start": {"toolUse": {"toolUseId": "call-cut", "name": "lookup"}}}),
        ),
        event(
            "contentBlockDelta",
            json!({"contentBlockIndex": 1, "delta": {"toolUse": {"input": "{\"q\":\"par"}}}),
        ),
        exception("exception", ":exception-type", "throttlingException"),
    ]
    .concat();

    Mock::given(path("/model/anthropic.claude-sonnet-5-6/converse-stream"))
        .respond_with(stream_response(body).insert_header("x-amzn-requestid", "req-stream-err-1"))
        .expect(1)
        .mount(&server)
        .await;

    let events = model
        .stream(prompt(), CallOptions::default())
        .await
        .unwrap()
        .collect::<Vec<_>>()
        .await;

    let Some(LanguageStreamEvent::Terminal(StreamTerminal::Failed {
        error,
        partial: Some(partial),
    })) = events.last()
    else {
        panic!("expected failed stream terminal with partial output: {events:?}");
    };
    assert_eq!(error.kind(), ErrorKind::RateLimited);
    assert_eq!(error.provider_code(), Some("throttlingException"));
    assert_eq!(error.request_id(), Some("req-stream-err-1"));
    assert!(error.partial().is_some());
    assert_eq!(
        error.partial().unwrap().output_text().as_deref(),
        Some("partial text")
    );
    assert_eq!(partial.output_text().as_deref(), Some("partial text"));
    assert!(partial.content().iter().any(|part| matches!(
        part,
        PartialLanguageOutputPart::TruncatedToolCall { call_id, name, raw_arguments }
            if call_id.as_deref() == Some("call-cut")
                && name == "lookup"
                && raw_arguments == "{\"q\":\"par"
    )));
}
