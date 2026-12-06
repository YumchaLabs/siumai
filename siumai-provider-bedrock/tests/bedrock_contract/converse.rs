use futures::StreamExt;
use serde_json::{Value, json};
use siumai_core::{
    CallOptions, ContentPart, ErrorKind, LanguageCompletionReason, LanguageIncompleteReason,
    LanguageModel, LanguageRequest, LanguageStreamEvent, LanguageTermination, MediaPart, Message,
    MessagePart, Model, ReasoningEffort, StreamTerminal, StructuredOutputSpec, ToolCall,
    ToolChoice, ToolOutcome, ToolResult, ToolSpec, UsageValue,
};
use siumai_provider_bedrock::{
    BedrockCachePoint, BedrockCacheTtl, BedrockConverseOptions, BedrockGuardrailConfig,
    BedrockGuardrailTrace, BedrockPerformanceLatency, BedrockReasoningConfig,
    BedrockReasoningEffort, BedrockServiceTier, BedrockToolResultContent, models,
};
use wiremock::{
    Mock, MockServer, ResponseTemplate,
    matchers::{body_json, header, path},
};

use super::{custom_builder, custom_provider, prompt};

const STREAM_MIME: &str = "application/vnd.amazon.eventstream";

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
                &BedrockCachePoint::default().with_ttl(BedrockCacheTtl::OneHour),
            )
            .unwrap(),
        MessagePart::image_bytes("image/webp", vec![2_u8]),
        MessagePart::new(ContentPart::Media(
            MediaPart::bytes("application/pdf", vec![3_u8]).with_name("_Q2_[budget]   (draft).pdf"),
        )),
    ])
    .unwrap();
    let assistant = Message::assistant_parts([ContentPart::ToolCall(
        ToolCall::local("call-1", "lookup", json!({"q":"file"})).unwrap(),
    )])
    .unwrap();
    let success = BedrockToolResultContent::success(
        "call-1",
        "lookup",
        [
            BedrockToolResultContent::Text("Found".to_owned()),
            BedrockToolResultContent::Json(json!({"rows": 3})),
            BedrockToolResultContent::Image(MediaPart::bytes("image/png", vec![4_u8])),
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
    .with_provider_annotation(&BedrockCachePoint::default().with_ttl(BedrockCacheTtl::FiveMinutes))
    .unwrap();
    let schema = json!({"type":"object","properties":{"status":{"type":"string"}},"required":["status"],"additionalProperties":false});
    let request = LanguageRequest::new(vec![
        system,
        user,
        assistant,
        Message::tool_result(success),
        Message::tool_result(failure),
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
    let mut native = BedrockConverseOptions::default();
    let mut guardrail = BedrockGuardrailConfig::new("fixtureguardrail", "2");
    guardrail.trace = Some(BedrockGuardrailTrace::EnabledFull);
    native.guardrail_config = Some(guardrail);
    native.performance_config = Some(BedrockPerformanceLatency::Optimized);
    native.service_tier = Some(BedrockServiceTier::Flex);
    native.reasoning = Some(BedrockReasoningConfig::Effort(BedrockReasoningEffort::Low));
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
                {"role":"user","content":[{"text":"Review attachments"},{"cachePoint":{"type":"default","ttl":"1h"}},{"image":{"format":"webp","source":{"bytes":"Ag=="}}},{"document":{"format":"pdf","name":"Q2 [budget] (draft) pdf","source":{"bytes":"Aw=="}}}]},
                {"role":"assistant","content":[{"toolUse":{"toolUseId":"call-1","name":"lookup","input":{"q":"file"}}}]},
                {"role":"user","content":[
                    {"toolResult":{"toolUseId":"call-1","status":"success","content":[{"text":"Found"},{"json":{"rows":3}},{"image":{"format":"png","source":{"bytes":"BA=="}}}]}},
                    {"toolResult":{"toolUseId":"call-2","status":"error","content":[{"text":"denied"}]}},
                ]}
            ],
            "inferenceConfig":{"maxTokens":4096,"temperature":0.5,"topP":0.75,"stopSequences":["END"]},
            "toolConfig":{"tools":[{"toolSpec":{"name":"lookup","description":"Find a document","inputSchema":{"json":{"type":"object"}}}},{"cachePoint":{"type":"default","ttl":"5m"}}],"toolChoice":{"tool":{"name":"lookup"}}},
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
async fn suppress_tools_omits_config_and_rejects_incompatible_choices() {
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
        .expect(3)
        .mount(&server)
        .await;
    let tool = ToolSpec::new("lookup", None, json!({"type":"object"})).unwrap();
    let request = prompt().with_tools([tool]);
    for choice in [ToolChoice::Auto, ToolChoice::None] {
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
    for (request, disabled) in [
        (request.with_tool_choice(ToolChoice::Required), true),
        (prompt().with_tool_choice(ToolChoice::Required), false),
    ] {
        let error = model
            .generate(
                request,
                CallOptions::default().with_tools_disabled(disabled),
            )
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
    }
    assert_eq!(server.received_requests().await.unwrap().len(), 3);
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
        assert_eq!(
            model
                .generate(
                    LanguageRequest::new(vec![history.clone(), Message::user("next")]),
                    CallOptions::default()
                )
                .await
                .unwrap()
                .output_text()
                .as_deref(),
            Some("fixture answer")
        );
    }
}

#[tokio::test]
async fn claude_5_5_reasoning_follows_the_selected_model_contract() {
    let server = MockServer::start().await;
    let provider = custom_provider(&server);
    for (model, effort, fields) in [
        (
            models::CLAUDE_HAIKU_5_5,
            ReasoningEffort::None,
            json!({"thinking":{"type":"disabled"}}),
        ),
        (
            "global.anthropic.claude-sonnet-5-5",
            ReasoningEffort::Low,
            json!({"thinking":{"type":"adaptive"}, "output_config":{"effort":"low"}}),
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
    for model in [models::CLAUDE_SONNET_5_5, models::CLAUDE_OPUS_5_5] {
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
    assert_eq!(server.received_requests().await.unwrap().len(), 2);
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
    let tail = [
        event("contentBlockStop", json!({"contentBlockIndex":0})),
        event("messageStop", json!({"stopReason":"end_turn"})),
        event(
            "metadata",
            json!({"usage":{"inputTokens":5,"outputTokens":2}}),
        ),
    ]
    .concat();
    let cases = [
        ("early", start.clone(), ErrorKind::UnexpectedEof),
        (
            "partial",
            [start.as_slice(), tail.as_slice(), b"unfinished"].concat(),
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
                start.as_slice(),
                tail.as_slice(),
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

fn stream_response(body: Vec<u8>) -> ResponseTemplate {
    ResponseTemplate::new(200).set_body_raw(body, STREAM_MIME)
}

fn event(kind: &str, value: Value) -> Vec<u8> {
    frame(
        &[
            (":message-type", "event"),
            (":event-type", kind),
            (":content-type", "application/json"),
        ],
        value,
    )
}

fn exception(kind: &str, header: &str, code: &str) -> Vec<u8> {
    frame(
        &[(":message-type", kind), (header, code)],
        json!({"message":"fixture-private-exception"}),
    )
}

fn frame(headers: &[(&str, &str)], value: Value) -> Vec<u8> {
    let mut encoded = Vec::new();
    for (name, value) in headers {
        encoded.push(u8::try_from(name.len()).unwrap());
        encoded.extend_from_slice(name.as_bytes());
        encoded.push(7);
        encoded.extend_from_slice(&u16::try_from(value.len()).unwrap().to_be_bytes());
        encoded.extend_from_slice(value.as_bytes());
    }
    let body = serde_json::to_vec(&value).unwrap();
    let mut wire = Vec::new();
    wire.extend_from_slice(
        &u32::try_from(16 + encoded.len() + body.len())
            .unwrap()
            .to_be_bytes(),
    );
    wire.extend_from_slice(&u32::try_from(encoded.len()).unwrap().to_be_bytes());
    wire.extend_from_slice(&crc(&wire).to_be_bytes());
    wire.extend(encoded);
    wire.extend(body);
    wire.extend_from_slice(&crc(&wire).to_be_bytes());
    wire
}

fn crc(input: &[u8]) -> u32 {
    let mut state = u32::MAX;
    for byte in input {
        state ^= u32::from(*byte);
        for _ in 0..8 {
            state = if state & 1 == 1 {
                (state >> 1) ^ 0xedb8_8320
            } else {
                state >> 1
            };
        }
    }
    !state
}
