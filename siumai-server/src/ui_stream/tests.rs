use serde_json::json;
use siumai_core::{ContentPart, MediaData, MediaPart, Message, MessageRole};

use super::*;

#[test]
fn every_chunk_matches_the_v1_sse_schema() {
    let cases = [
        json!({"type":"start","messageId":"msg-1","messageMetadata":{"version":1}}),
        json!({"type":"start-step"}),
        json!({"type":"reset-step"}),
        json!({"type":"text-start","id":"part-1","providerMetadata":{"vendor":{"type":"source"}}}),
        json!({"type":"text-delta","id":"part-1","delta":"line one\nline two"}),
        json!({"type":"text-end","id":"part-1","citations":[{"url":"https://example.test/article"}]}),
        json!({"type":"reasoning-start","id":"part-1"}),
        json!({"type":"reasoning-delta","id":"part-1","delta":"considering"}),
        json!({"type":"reasoning-end","id":"part-1"}),
        json!({"type":"tool-input-start","toolCallId":"call-1","toolName":"lookup","inputEncoding":"text","providerExecuted":true,"title":"Lookup"}),
        json!({"type":"tool-input-delta","toolCallId":"call-1","inputTextDelta":"{"}),
        json!({"type":"tool-input-available","toolCallId":"call-1","toolName":"lookup","input":{"city":"Oslo"},"providerExecuted":false}),
        json!({"type":"tool-input-error","toolCallId":"call-1","toolName":"lookup","input":null,"errorText":"Invalid arguments","providerExecuted":false,"dynamic":true}),
        json!({"type":"tool-approval-request","approvalId":"approval-1","toolCallId":"call-1","isAutomatic":false}),
        json!({"type":"tool-approval-response","approvalId":"approval-1","approved":false,"reason":"Declined"}),
        json!({"type":"tool-output-available","toolCallId":"call-1","output":{"found":true},"preliminary":true}),
        json!({"type":"tool-output-error","toolCallId":"call-1","errorText":"Tool failed","providerExecuted":false}),
        json!({"type":"tool-output-denied","toolCallId":"call-1"}),
        json!({"type":"source-url","sourceId":"source-1","url":"https://example.test/article","title":"Article"}),
        json!({"type":"source-document","sourceId":"doc-1","mediaType":"application/pdf","title":"Report","filename":"report.pdf","providerMetadata":{"vendor":{"page":1}}}),
        json!({"type":"file","url":"https://example.test/file","mediaType":"image/png","filename":"diagram.png"}),
        json!({"type":"reasoning-file","url":"https://example.test/file","mediaType":"image/png"}),
        json!({"type":"custom","kind":"vendor.custom"}),
        json!({"type":"steering-message","id":"follow-up","parts":[{"type":"text","text":"Continue"}]}),
        json!({"type":"data-run_status","id":"run-1","data":{"step":1},"transient":true}),
        json!({"type":"data-app.status","data":{"ok":true}}),
        json!({"type":"data-ns:progress","data":{"pct":50}}),
        json!({"type":"message-metadata","messageMetadata":{"status":"ready"}}),
        json!({"type":"finish-step"}),
        json!({"type":"finish-step","runningToolResults":[{"type":"tool-result","toolCallId":"call-1","toolName":"lookup","output":{"type":"text","value":"running"}}],"lateToolCallIds":["call-1"]}),
        json!({"type":"finish","finishReason":"tool-calls","messageMetadata":null}),
        json!({"type":"abort","reason":"cancelled"}),
        json!({"type":"error","errorText":"Stream failed"}),
    ];
    for expected in cases {
        let chunk: UiMessageChunk = serde_json::from_value(expected.clone()).unwrap();
        let frame = encode_ui_message_chunk_sse(&chunk).unwrap();
        let data = frame
            .strip_prefix("data: ")
            .unwrap()
            .strip_suffix("\n\n")
            .unwrap();
        assert!(!data.contains('\n'));
        assert_eq!(serde_json::from_str::<Value>(data).unwrap(), expected);
    }
}

#[test]
fn data_chunk_identifiers_allow_dots_and_colons_and_reject_invalid_names() {
    for valid in ["app.status", "ns:progress", "v1.app:step_2-ok"] {
        let chunk = UiMessageChunk::Data {
            data_type: valid.to_owned(),
            id: None,
            data: json!({"ok": true}),
            transient: None,
        };
        let frame = encode_ui_message_chunk_sse(&chunk).unwrap();
        let data = frame
            .strip_prefix("data: ")
            .unwrap()
            .strip_suffix("\n\n")
            .unwrap();
        let wire: Value = serde_json::from_str(data).unwrap();
        assert_eq!(wire["type"], format!("data-{valid}"));
        assert_eq!(
            serde_json::from_value::<UiMessageChunk>(wire.clone()).unwrap(),
            chunk
        );
        let part: UiMessagePart = serde_json::from_value(wire).unwrap();
        assert!(matches!(part, UiMessagePart::Data { data_type, .. } if data_type == valid));
    }

    for invalid in ["", "bad name", "é", "bad\nname", &"a".repeat(65)] {
        let chunk = UiMessageChunk::Data {
            data_type: invalid.to_owned(),
            id: None,
            data: Value::Null,
            transient: None,
        };
        let error = encode_ui_message_chunk_sse(&chunk).unwrap_err();
        assert!(matches!(error, JsonEncodingError::Serialization(_)));
        let wire = json!({"type": format!("data-{invalid}"), "data": null});
        assert!(serde_json::from_value::<UiMessageChunk>(wire.clone()).is_err());
        assert!(serde_json::from_value::<UiMessagePart>(wire).is_err());
    }
}

#[test]
fn omitted_undefined_json_fields_default_to_null_and_input_streaming_preserves_raw_input() {
    let chunk_cases = [
        json!({"type": "tool-input-available", "toolCallId": "c1", "toolName": "lookup"}),
        json!({"type": "tool-input-error", "toolCallId": "c2", "toolName": "lookup", "errorText": "bad"}),
        json!({"type": "tool-output-available", "toolCallId": "c3"}),
        json!({"type": "data-app.ping"}),
        json!({"type": "message-metadata"}),
    ];
    for wire in chunk_cases {
        let chunk: UiMessageChunk = serde_json::from_value(wire).unwrap();
        match chunk {
            UiMessageChunk::ToolInputAvailable { input, .. }
            | UiMessageChunk::ToolInputError { input, .. } => assert_eq!(input, Value::Null),
            UiMessageChunk::ToolOutputAvailable { output, .. } => assert_eq!(output, Value::Null),
            UiMessageChunk::Data { data, .. } => assert_eq!(data, Value::Null),
            UiMessageChunk::MessageMetadata { message_metadata } => {
                assert_eq!(message_metadata, Value::Null)
            }
            other => panic!("unexpected chunk: {other:?}"),
        }
    }

    let message: UiMessage = serde_json::from_value(json!({
        "id": "m-undefined",
        "role": "assistant",
        "parts": [
            {"type": "tool-lookup", "toolCallId": "s0", "state": "input-streaming"},
            {"type": "tool-lookup", "toolCallId": "s1", "state": "input-streaming", "rawInput": "{\"city\":", "inputEncoding": "json"},
            {"type": "tool-lookup", "toolCallId": "c1", "state": "input-available"},
            {"type": "tool-lookup", "toolCallId": "c2", "state": "approval-requested", "approval": {"id": "a1"}},
            {"type": "tool-lookup", "toolCallId": "c3", "state": "approval-responded", "approval": {"id": "a2", "approved": true}},
            {"type": "tool-lookup", "toolCallId": "c4", "state": "output-available"},
            {"type": "tool-lookup", "toolCallId": "c5", "state": "output-denied"},
            {"type": "data-ns:empty"}
        ]
    }))
    .unwrap();
    assert!(matches!(
        &message.parts[0],
        UiMessagePart::Tool {
            state: UiToolState::InputStreaming {
                input: None,
                raw_input: None,
                input_encoding: None,
            },
            ..
        }
    ));
    assert!(matches!(
        &message.parts[1],
        UiMessagePart::Tool {
            state: UiToolState::InputStreaming {
                raw_input: Some(raw),
                input_encoding: Some(UiToolInputEncoding::Json),
                ..
            },
            ..
        } if raw == "{\"city\":"
    ));
    assert_eq!(
        serde_json::to_value(&message.parts[1]).unwrap()["rawInput"],
        "{\"city\":"
    );
    let converted = convert_ui_messages_to_model_messages(&[message]).unwrap();
    assert_eq!(converted.len(), 2);
}

#[test]
fn ui_file_chunks_accept_public_urls_and_inline_bytes_but_reject_credential_urls() {
    let public =
        MediaPart::url("image/png", "https://example.test/image.png").with_name("image.png");
    assert!(matches!(
        super::run::file_chunk(&public, DEFAULT_SSE_EVENT_LIMIT_BYTES),
        Ok(UiMessageChunk::File {
            filename: Some(ref name),
            ..
        }) if name == "image.png"
    ));

    let signed = MediaPart::url("image/png", "https://example.test/image.png?token=private");
    assert!(super::run::file_chunk(&signed, DEFAULT_SSE_EVENT_LIMIT_BYTES).is_err());
    let credential = MediaPart::url("image/png", "https://user:secret@example.test/image.png");
    assert!(super::run::file_chunk(&credential, DEFAULT_SSE_EVENT_LIMIT_BYTES).is_err());

    let inline = MediaPart::bytes("image/png", bytes::Bytes::from_static(b"image"));
    assert!(
        matches!(super::run::file_chunk(&inline, DEFAULT_SSE_EVENT_LIMIT_BYTES), Ok(UiMessageChunk::File { url, .. })
        if url == "data:image/png;base64,aW1hZ2U=")
    );
}

#[test]
fn v7_history_round_trips_wire_parts_and_omits_display_only_data_from_the_model() {
    let wire = json!([{
        "id":"assistant-1", "role":"assistant", "metadata":{"state":"ready"}, "parts":[
            {"type":"file", "mediaType":"image/png", "url":"data:image/png;base64,YQ==", "filename":"image.png", "providerMetadata":{"fixture":{"kind":"attachment"}}},
            {"type":"source-document", "sourceId":"doc-1", "mediaType":"application/pdf", "title":"Report", "filename":"report.pdf", "providerMetadata":{"fixture":{"page":1}}},
            {"type":"data-stage", "id":"stage-1", "data":{"state":"ready"}},
            {"type":"tool-lookup", "toolCallId":"invalid-call", "state":"output-error", "rawInput":null, "errorText":"PRIVATE_INPUT_ERROR", "providerExecuted":false},
            {"type":"dynamic-tool", "toolName":"lookup", "toolCallId":"denied-call", "state":"output-denied", "input":{}, "approval":{"id":"denied-approval","approved":false}},
            {"type":"tool-lookup", "toolCallId":"progress-call", "state":"output-available", "input":{}, "output":{"progress":1}, "preliminary":true},
            {"type":"tool-lookup", "toolCallId":"pending-call", "state":"approval-responded", "input":{}, "approval":{"id":"next-approval","approved":false}}
        ]
    }]);
    let history: Vec<UiMessage> = serde_json::from_value(wire.clone()).unwrap();
    assert_eq!(serde_json::to_value(&history).unwrap(), wire);

    let decisions = extract_ui_approval_decisions(&history).unwrap();
    assert_eq!(decisions.len(), 1);
    assert_eq!(decisions[0].approval_id, "next-approval");
    assert_eq!(decisions[0].tool_call_id, "pending-call");
    assert!(!decisions[0].approved);

    let messages = convert_ui_messages_to_model_messages(&history).unwrap();
    assert_eq!(messages.len(), 2);
    let parts = messages[0].content();
    assert_eq!(parts.len(), 4);
    assert!(matches!(parts[0].content(), ContentPart::Media(media)
        if media.data == MediaData::Bytes(bytes::Bytes::from_static(b"a"))));
    assert!(matches!(parts[1].content(), ContentPart::ToolCall(call)
        if call.id() == "invalid-call" && call.arguments().is_null()));
    let results = messages[1].content();
    assert_eq!(results.len(), 3);
    assert!(
        matches!(results[0].content(), ContentPart::ToolResult(result)
        if matches!(&result.outcome, ToolOutcome::ExecutionFailed { message, .. }
            if message == TOOL_EXECUTION_FAILED_TEXT))
    );
    assert!(
        matches!(results[1].content(), ContentPart::ToolResult(result)
        if result.call_id == "denied-call" && matches!(result.outcome, ToolOutcome::Denied { .. }))
    );
}

#[test]
fn ui_chunk_omits_unset_fields_and_bounds_escaped_frames() {
    for json in [
        r#"{"type":"start"}"#,
        r#"{"type":"finish"}"#,
        r#"{"type":"tool-approval-request","approvalId":"approval-1","toolCallId":"call-1"}"#,
        r#"{"type":"tool-approval-response","approvalId":"approval-1","approved":true}"#,
    ] {
        let chunk: UiMessageChunk = serde_json::from_str(json).unwrap();
        assert_eq!(
            encode_ui_message_chunk_sse(&chunk).unwrap(),
            format!("data: {json}\n\n")
        );
    }

    let oversized = UiMessageChunk::TextDelta {
        id: "part-1".to_owned(),
        delta: "\n".repeat(DEFAULT_SSE_EVENT_LIMIT_BYTES / 2),
        provider_metadata: None,
    };
    assert!(matches!(
        encode_ui_message_chunk_sse(&oversized),
        Err(JsonEncodingError::LimitExceeded { .. })
    ));
    let oversized_approval: UiMessageChunk = serde_json::from_value(json!({
        "type":"tool-approval-response","approvalId":"approval-1","approved":false,
        "reason":"\n".repeat(DEFAULT_SSE_EVENT_LIMIT_BYTES / 2),
    }))
    .unwrap();
    assert!(matches!(
        encode_ui_message_chunk_sse(&oversized_approval),
        Err(JsonEncodingError::LimitExceeded { .. })
    ));
}

#[test]
fn tool_failures_and_chunk_debug_redact_payloads() {
    let marker = "PRIVATE_TOOL_DIAGNOSTIC";
    let result = |outcome| ToolResult {
        call_id: "call-1".to_owned(),
        name: "lookup".to_owned(),
        outcome,
    };

    // By default (`send_tool_errors = false`), local tool failures stay masked even when retryable.
    let default_masked = tool_result_chunk(
        &result(ToolOutcome::ExecutionFailed {
            message: format!("db failed: {marker}"),
            retryable: true,
            details: Some(json!({"body": marker})),
        }),
        None,
        false,
        DEFAULT_SSE_EVENT_LIMIT_BYTES,
    )
    .unwrap();
    let default_json = serde_json::to_value(&default_masked).unwrap();
    assert_eq!(
        default_json,
        json!({"type": "tool-output-error", "toolCallId": "call-1", "errorText": "The tool execution failed."})
    );
    assert!(!default_json.to_string().contains(marker));

    // Explicit opt-in (`send_tool_errors = true`) exposes sanitized local tool error text.
    let opted_in = tool_result_chunk(
        &result(ToolOutcome::ExecutionFailed {
            message: "choose a supported city\nnow".to_owned(),
            retryable: false,
            details: Some(json!({"body": marker})),
        }),
        None,
        true,
        DEFAULT_SSE_EVENT_LIMIT_BYTES,
    )
    .unwrap();
    let opted_in_json = serde_json::to_value(&opted_in).unwrap();
    assert_eq!(
        opted_in_json,
        json!({"type": "tool-output-error", "toolCallId": "call-1", "errorText": "choose a supported city now"})
    );
    assert!(!opted_in_json.to_string().contains(marker));

    // Provider-executed failures stay masked even when `send_tool_errors = true`.
    let provider_failed = tool_result_chunk(
        &result(ToolOutcome::ExecutionFailed {
            message: format!("provider raw: {marker}"),
            retryable: true,
            details: None,
        }),
        Some(true),
        true,
        DEFAULT_SSE_EVENT_LIMIT_BYTES,
    )
    .unwrap();
    assert_eq!(
        serde_json::to_value(&provider_failed).unwrap(),
        json!({
            "type": "tool-output-error",
            "toolCallId": "call-1",
            "errorText": "The tool execution failed.",
            "providerExecuted": true,
        })
    );

    let blank_failed = tool_result_chunk(
        &result(ToolOutcome::ExecutionFailed {
            message: "   ".to_owned(),
            retryable: false,
            details: Some(json!({"body": marker})),
        }),
        Some(true),
        true,
        DEFAULT_SSE_EVENT_LIMIT_BYTES,
    )
    .unwrap();
    assert_eq!(
        serde_json::to_value(&blank_failed).unwrap(),
        json!({
            "type": "tool-output-error",
            "toolCallId": "call-1",
            "errorText": "The tool execution failed.",
            "providerExecuted": true,
        })
    );

    assert_eq!(
        tool_result_chunk(
            &result(ToolOutcome::Denied {
                reason: marker.to_owned()
            }),
            None,
            false,
            DEFAULT_SSE_EVENT_LIMIT_BYTES,
        )
        .unwrap(),
        UiMessageChunk::ToolOutputDenied {
            tool_call_id: "call-1".to_owned()
        }
    );
    let output = tool_result_chunk(
        &result(ToolOutcome::Success {
            value: json!(marker),
        }),
        Some(true),
        false,
        DEFAULT_SSE_EVENT_LIMIT_BYTES,
    )
    .unwrap();
    assert_eq!(format!("{output:?}"), "ToolOutputAvailable");
    assert_eq!(
        serde_json::to_value(&output).unwrap()["providerExecuted"],
        true
    );
    let approval = UiMessageChunk::ToolApprovalRequest {
        approval_id: "approval-1".to_owned(),
        tool_call_id: "call-1".to_owned(),
        reason: Some(marker.to_owned()),
        approval_descriptor: None,
        input_schema_input: None,
        is_automatic: None,
        signature: None,
    };
    assert_eq!(format!("{approval:?}"), "ToolApprovalRequest");
    assert_eq!(
        format!("{:?}", UiMessageChunk::Abort { reason: None }),
        "Abort"
    );
}

#[test]
fn multimodal_tool_outcome_parts_project_to_bounded_ui_output() {
    let result = ToolResult {
        call_id: "call-mm".to_owned(),
        name: "render_chart".to_owned(),
        outcome: ToolOutcome::Parts {
            parts: vec![
                ToolResultPart::text("Chart ready"),
                ToolResultPart::media(
                    MediaPart::bytes("image/png", bytes::Bytes::from_static(b"png"))
                        .with_name("chart.png"),
                ),
                ToolResultPart::media(MediaPart::url(
                    "application/pdf",
                    "https://cdn.example.test/report.pdf",
                )),
                ToolResultPart::json(json!({"series": 2})),
            ],
        },
    };
    let chunk =
        tool_result_chunk(&result, Some(true), false, DEFAULT_SSE_EVENT_LIMIT_BYTES).unwrap();
    assert_eq!(
        serde_json::to_value(&chunk).unwrap(),
        json!({
            "type": "tool-output-available",
            "toolCallId": "call-mm",
            "providerExecuted": true,
            "output": [
                {"type": "text", "text": "Chart ready"},
                {"type": "file", "mediaType": "image/png", "url": "data:image/png;base64,cG5n", "filename": "chart.png"},
                {"type": "file", "mediaType": "application/pdf", "url": "https://cdn.example.test/report.pdf"},
                {"type": "json", "value": {"series": 2}}
            ]
        })
    );

    for blocked_url in [
        "https://cdn.example.test/chart.png?sig=PRIVATE",
        "https://localhost/internal.png",
        "https://127.0.0.1/secret.png",
        "https://169.254.169.254/latest/meta-data",
        "https://100.64.0.1/cgnat.png",
        "https://10.0.0.5/private.png",
        "https://[::ffff:127.0.0.1]/mapped.png",
        "https://cdn.example.test\\@evil.test/x.png",
    ] {
        let blocked = ToolResult {
            call_id: "call-bad-url".to_owned(),
            name: "render_chart".to_owned(),
            outcome: ToolOutcome::Parts {
                parts: vec![ToolResultPart::media(MediaPart::url(
                    "image/png",
                    blocked_url,
                ))],
            },
        };
        assert!(
            tool_result_chunk(&blocked, None, false, DEFAULT_SSE_EVENT_LIMIT_BYTES).is_err(),
            "expected blocked file URL: {blocked_url}"
        );
    }
}

#[test]
fn provider_executed_tool_parts_on_turn_one_convert_cleanly_on_turn_two() {
    let history: Vec<UiMessage> = serde_json::from_value(json!([
        {"id": "u1", "role": "user", "parts": [{"type": "text", "text": "Latest Rust news?"}]},
        {"id": "a1", "role": "assistant", "parts": [
            {
                "type": "tool-web_search_preview",
                "toolCallId": "srvtoolu_1",
                "providerExecuted": true,
                "state": "output-available",
                "input": {"query": "Rust 2026"},
                "output": {"hits": 3}
            },
            {
                "type": "dynamic-tool",
                "toolName": "google.search",
                "toolCallId": "srvtoolu_2",
                "providerExecuted": true,
                "state": "output-error",
                "errorText": "rate limited"
            },
            {
                "type": "tool-lookup",
                "toolCallId": "local-1",
                "providerExecuted": false,
                "state": "output-available",
                "input": {"city": "Oslo"},
                "output": {"temp": 12}
            },
            {"type": "text", "text": "Here is the summary."}
        ]},
        {"id": "u2", "role": "user", "parts": [{"type": "text", "text": "Tell me more."}]}
    ]))
    .unwrap();

    let converted = convert_ui_messages_to_model_messages(&history).unwrap();
    assert_eq!(
        converted.iter().map(Message::role).collect::<Vec<_>>(),
        [
            MessageRole::User,
            MessageRole::Assistant,
            MessageRole::Tool,
            MessageRole::User,
        ]
    );
    // Assistant message preserves the local tool call + text and omits provider-executed calls.
    assert_eq!(converted[1].content().len(), 2);
    assert!(matches!(
        converted[1].content()[0].content(),
        ContentPart::ToolCall(call) if call.id() == "local-1"
    ));
    assert_eq!(
        converted[1].content()[1].content(),
        &ContentPart::Text {
            text: "Here is the summary.".to_owned()
        }
    );
    assert_eq!(converted[2].content().len(), 1);
    assert!(matches!(
        converted[2].content()[0].content(),
        ContentPart::ToolResult(result) if result.call_id == "local-1"
    ));

    // Hosted-tool-only assistant message (no text) produces no empty invalid message.
    let hosted_only: Vec<UiMessage> = serde_json::from_value(json!([
        {"id": "a-only", "role": "assistant", "parts": [
            {"type": "tool-web_search", "toolCallId": "ws-1", "providerExecuted": true, "state": "input-available", "input": {"q": "test"}}
        ]},
        {"id": "u-next", "role": "user", "parts": [{"type": "text", "text": "Continue"}]}
    ]))
    .unwrap();
    let converted_only = convert_ui_messages_to_model_messages(&hosted_only).unwrap();
    assert_eq!(converted_only, [Message::user("Continue")]);
}

#[test]
fn converts_roles_text_files_and_legacy_content() {
    let messages: Vec<UiMessage> = serde_json::from_value(json!([
        {"id":"s", "role":"system", "parts":[{"type":"text", "text":"Be "}, {"type":"text", "text":"brief."}]},
        {"id":"u", "role":"user", "content":"ignored", "parts":[
            {"type":"text", "text":"Describe this"},
            {"type":"file", "mediaType":"image/png", "url":"data:image/png;base64,AA==", "filename":"sample.png"}
        ]},
        {"id":"a", "role":"assistant", "parts":[
            {"type":"reasoning", "text":"Observing"},
            {"type":"text", "text":"A sample"},
            {"type":"source-url", "sourceId":"ref", "url":"https://example.test/reference"}
        ]},
        {"id":"old", "role":"user", "content":"Legacy user message"}
    ])).unwrap();

    let model = convert_ui_messages_to_model_messages(&messages).unwrap();
    assert_eq!(model.len(), 4);
    assert_eq!(model[0], Message::system("Be brief."));
    assert_eq!(model[1].role(), MessageRole::User);
    assert_eq!(
        model[1].content()[0].content(),
        &ContentPart::Text {
            text: "Describe this".to_owned()
        }
    );
    assert!(
        matches!(model[1].content()[1].content(), ContentPart::Media(media)
        if media.media_type == "image/png"
            && media.name.as_deref() == Some("sample.png")
            && media.data == MediaData::Bytes(bytes::Bytes::from_static(&[0])))
    );
    assert_eq!(
        model[2],
        Message::assistant_parts([
            ContentPart::Reasoning {
                text: "Observing".to_owned()
            },
            ContentPart::Text {
                text: "A sample".to_owned()
            },
        ])
        .unwrap()
    );
    assert_eq!(model[3], Message::user("Legacy user message"));
}

#[test]
fn ui_tool_history_preserves_step_order_and_json_null() {
    let parts = json!([
        {"type":"step-start"},
        {"type":"tool-lookup", "toolCallId":"first", "state":"output-available", "input":{"n":1}, "output":null},
        {"type":"step-start"},
        {"type":"dynamic-tool", "toolCallId":"next", "toolName":"search", "state":"output-denied", "input":null},
        {"type":"step-start"},
        {"type":"text", "text":"Done"}
    ]);
    let message: UiMessage =
        serde_json::from_value(json!({"id":"reply", "role":"assistant", "parts":parts})).unwrap();
    assert_eq!(serde_json::to_value(&message).unwrap()["parts"], parts);

    let model = convert_ui_messages_to_model_messages(&[message]).unwrap();
    assert_eq!(
        model.iter().map(Message::role).collect::<Vec<_>>(),
        [
            MessageRole::Assistant,
            MessageRole::Tool,
            MessageRole::Assistant,
            MessageRole::Tool,
            MessageRole::Assistant,
        ]
    );
    assert!(
        matches!(model[0].content()[0].content(), ContentPart::ToolCall(call)
        if call.name() == "lookup" && call.id() == "first" && call.arguments() == &json!({"n": 1}))
    );
    assert!(
        matches!(model[1].content()[0].content(), ContentPart::ToolResult(result)
        if result.call_id == "first" && result.outcome == (ToolOutcome::Success { value: Value::Null }))
    );
    assert!(
        matches!(model[2].content()[0].content(), ContentPart::ToolCall(call)
        if call.name() == "search" && call.id() == "next" && call.arguments().is_null())
    );
    assert!(
        matches!(model[3].content()[0].content(), ContentPart::ToolResult(result)
        if result.call_id == "next" && matches!(result.outcome, ToolOutcome::Denied { .. }))
    );
    assert_eq!(model[4], Message::assistant("Done"));
}

#[test]
fn invalid_ui_history_is_rejected_without_echoing_input() {
    let marker = "PRIVATE_UI_PAYLOAD";
    let invalid_messages = [
        json!({"id":"", "role":"user", "content":marker}),
        json!({"id":"u", "role":"user", "parts":[]}),
        json!({"id":"u", "role":"user", "parts":[{"type":"reasoning", "text":marker}]}),
        json!({"id":"u", "role":"user", "parts":[{"type":"file", "mediaType":"image/png", "url":"relative.png"}]}),
        json!({"id":"a", "role":"assistant", "parts":[{"type":"tool-in valid", "toolCallId":"c", "state":"input-available", "input":marker}]}),
    ];
    for invalid in invalid_messages {
        let message: UiMessage = serde_json::from_value(invalid).unwrap();
        assert!(!format!("{message:?}").contains(marker));
        let error = convert_ui_messages_to_model_messages(&[message]).unwrap_err();
        assert!(!format!("{error} {error:?}").contains(marker));
    }
    assert!(
        serde_json::from_value::<UiMessage>(json!({"id":"m", "role":"tool", "content":"invalid"}))
            .is_err()
    );
    assert!(
        serde_json::from_value::<UiMessage>(
            json!({"id":"m", "role":"user", "parts":[{"type":"text"}]})
        )
        .is_err()
    );
    assert!(matches!(
        convert_ui_messages_to_model_messages(&[UiMessage {
            id: "oversize".to_owned(),
            metadata: None,
            role: UiMessageRole::User,
            parts: Vec::new(),
            content: Some("x".repeat(crate::DEFAULT_REQUEST_BODY_LIMIT_BYTES)),
        }]),
        Err(UiMessageError::JsonLimit)
    ));
}

#[test]
fn ui_tool_approvals_round_trip_and_extract_only_submitted_decisions() {
    let marker = "PRIVATE_APPROVAL_PAYLOAD";
    let history = json!([{
        "id": "assistant-1", "role": "assistant", "parts": [
            {"type": "tool-lookup", "toolCallId": "call-0", "state": "input-available", "input": null},
            {"type": "tool-lookup", "toolCallId": "call-1", "state": "approval-requested", "input": {"data": marker},
                "approval": {"id": "approval-1"}},
            {"type": "dynamic-tool", "toolName": "lookup", "toolCallId": "call-2", "state": "approval-responded", "input": {"data": marker},
                "approval": {"id": "approval-2", "approved": false, "reason": marker}},
            {"type": "tool-lookup", "toolCallId": "call-3", "state": "approval-responded", "input": null,
                "approval": {"id": "approval-3", "approved": true}},
            {"type": "tool-lookup", "toolCallId": "call-4", "state": "output-available", "input": {}, "output": null,
                "approval": {"id": "approval-4", "approved": true}}
        ]
    }]);
    let messages: Vec<UiMessage> = serde_json::from_value(history.clone()).unwrap();
    assert_eq!(serde_json::to_value(&messages).unwrap(), history);
    let decisions = extract_ui_approval_decisions(&messages).unwrap();
    assert_eq!(
        decisions,
        [
            UiApprovalDecision {
                approval_id: "approval-2".to_owned(),
                tool_call_id: "call-2".to_owned(),
                tool_name: "lookup".to_owned(),
                approved: false,
                reason: Some(marker.to_owned()),
            },
            UiApprovalDecision {
                approval_id: "approval-3".to_owned(),
                tool_call_id: "call-3".to_owned(),
                tool_name: "lookup".to_owned(),
                approved: true,
                reason: None,
            },
        ]
    );
    assert!(!format!("{decisions:?} {:?}", messages[0].parts).contains(marker));
    if let UiMessagePart::Tool { approval, .. } = &messages[0].parts[2] {
        assert!(!format!("{approval:?}").contains(marker));
    }
    let model = convert_ui_messages_to_model_messages(&messages).unwrap();
    assert_eq!(model.len(), 2);
    let calls: Vec<_> = model[0]
        .content()
        .iter()
        .filter_map(|part| match part.content() {
            ContentPart::ToolCall(call) => Some(call.id()),
            _ => None,
        })
        .collect();
    assert_eq!(calls, ["call-0", "call-2", "call-3", "call-4"]);
    assert_eq!(model[1].role(), MessageRole::Tool);
    assert_eq!(model[1].content().len(), 2);
    assert!(
        matches!(model[1].content()[0].content(), ContentPart::ToolResult(result)
            if result.call_id == "call-2" && result.outcome == ToolOutcome::Denied { reason: "Tool execution was denied.".into() })
    );
    assert!(
        matches!(model[1].content()[1].content(), ContentPart::ToolResult(result) if result.call_id == "call-4")
    );
}

#[test]
fn pending_approvals_are_omitted_even_when_superseded_by_a_user_turn() {
    let history: Vec<UiMessage> = serde_json::from_value(json!([
        {"id":"a", "role":"assistant", "parts":[
            {"type":"text", "text":"Let me check."},
            {"type":"tool-lookup", "state":"approval-requested", "toolCallId":"pending", "input":{"private":"PRIVATE_INPUT"}, "approval":{"id":"approval-a"}}
        ]},
        {"id":"u", "role":"user", "parts":[{"type":"text", "text":"Use a different city."}]}
    ])).unwrap();
    let expected = [
        Message::assistant("Let me check."),
        Message::user("Use a different city."),
    ];
    assert_eq!(
        convert_ui_messages_to_model_messages(&history).unwrap(),
        expected
    );
    assert_eq!(
        convert_ui_messages_to_model_messages(&history[..1]).unwrap(),
        expected[..1]
    );
}

#[test]
fn approval_decisions_allow_reused_call_ids_across_steps() {
    let history: Vec<UiMessage> = serde_json::from_value(json!([{
        "id":"a", "role":"assistant", "parts":[
            {"type":"tool-lookup", "state":"approval-responded", "toolCallId":"reused", "input":{}, "approval":{"id":"approval-a", "approved":true}},
            {"type":"step-start"},
            {"type":"tool-lookup", "state":"approval-responded", "toolCallId":"reused", "input":{}, "approval":{"id":"approval-b", "approved":false}}
        ]
    }])).unwrap();
    let decisions = extract_ui_approval_decisions(&history).unwrap();
    assert_eq!(
        decisions
            .iter()
            .map(|decision| decision.approval_id.as_str())
            .collect::<Vec<_>>(),
        ["approval-a", "approval-b"]
    );
    assert!(
        decisions
            .iter()
            .all(|decision| decision.tool_call_id == "reused")
    );
}

#[test]
fn contradictory_tool_approvals_are_rejected_by_history_entry_points() {
    let marker = "PRIVATE_APPROVAL";
    for (state, approved) in [
        ("output-available", Some(false)),
        ("output-available", None),
        ("output-error", Some(false)),
        ("output-denied", Some(true)),
        ("output-denied", None),
        ("input-available", Some(true)),
    ] {
        let mut approval = json!({"id":"approval-a", "reason":marker});
        if let Some(approved) = approved {
            approval["approved"] = json!(approved);
        }
        let history: Vec<UiMessage> = serde_json::from_value(json!([{
            "id":"a", "role":"assistant", "parts":[{
                "type":"tool-lookup", "state":state, "toolCallId":"tool-a", "input":marker,
                "output":marker, "errorText":marker, "approval":approval
            }]
        }]))
        .unwrap();
        for error in [
            convert_ui_messages_to_model_messages(&history).unwrap_err(),
            extract_ui_approval_decisions(&history).unwrap_err(),
        ] {
            assert!(matches!(
                error,
                UiMessageError::InvalidApproval {
                    message_index: 0,
                    part_index: 0
                }
            ));
            assert!(!format!("{error:?} {error}").contains(marker));
        }
    }
}

#[test]
fn malformed_or_unbounded_approval_history_has_redacted_errors() {
    let marker = "PRIVATE_APPROVAL_PAYLOAD";
    let part = |approval: Value| {
        json!({
            "type": "tool-lookup", "toolCallId": "call-0", "state": "approval-responded",
            "input": {"data": marker}, "approval": approval,
        })
    };
    let history = |parts: Vec<Value>| {
        serde_json::from_value::<UiMessage>(json!({
            "id": "assistant-1", "role": "assistant", "parts": parts,
        }))
    };
    let missing_decision = part(json!({"id": "approval-1", "reason": marker}));
    let responded = part(json!({"id": "approval-1", "approved":true, "reason": marker}));
    let mut other_call = responded.clone();
    other_call["toolCallId"] = json!("call-1");
    let mut provider = responded.clone();
    provider["providerExecuted"] = json!(true);
    let invalid_type =
        history(vec![part(json!({"id": "approval-1", "approved": marker}))]).unwrap_err();
    assert!(!format!("{invalid_type} {invalid_type:?}").contains(marker));

    for parts in [
        vec![missing_decision],
        vec![provider],
        vec![responded, other_call],
    ] {
        let message = history(parts).unwrap();
        let error = extract_ui_approval_decisions(&[message]).unwrap_err();
        assert!(matches!(error, UiMessageError::InvalidApproval { .. }));
        assert!(!format!("{error} {error:?}").contains(marker));
    }
    let oversized = history(vec![part(json!({"id":"approval-1", "approved":true,
        "reason": "\n".repeat(crate::DEFAULT_REQUEST_BODY_LIMIT_BYTES / 2)}))])
    .unwrap();
    assert!(matches!(
        extract_ui_approval_decisions(&[oversized]),
        Err(UiMessageError::JsonLimit)
    ));
}

#[test]
fn inline_data_urls_decode_to_bytes_and_http_urls_stay_urls() {
    let messages: Vec<UiMessage> = serde_json::from_value(json!([
        {"id": "u1", "role": "user", "parts": [
            {"type": "file", "mediaType": "text/plain", "url": "data:text/plain,hello%20world"},
            {"type": "file", "mediaType": "image/png", "url": "https://cdn.example.test/pic.png"},
            {"type": "file", "mediaType": "application/octet-stream", "url": "data:application/octet-stream;base64,%2Bw%3D%3D"}
        ]}
    ]))
    .unwrap();
    let converted = convert_ui_messages_to_model_messages(&messages).unwrap();
    assert!(matches!(
        converted[0].content()[0].content(),
        ContentPart::Media(media)
            if media.media_type == "text/plain"
                && media.data == MediaData::Bytes(bytes::Bytes::from_static(b"hello world"))
    ));
    assert!(matches!(
        converted[0].content()[1].content(),
        ContentPart::Media(media)
            if media.media_type == "image/png"
                && media.data == MediaData::Url("https://cdn.example.test/pic.png".to_owned())
    ));
    assert!(matches!(
        converted[0].content()[2].content(),
        ContentPart::Media(media)
            if media.media_type == "application/octet-stream"
                && media.data == MediaData::Bytes(bytes::Bytes::from_static(&[0xfb]))
    ));

    // Reject mismatched media type and invalid base64.
    for bad in [
        json!([{"id": "b1", "role": "user", "parts": [{"type": "file", "mediaType": "image/png", "url": "data:text/html;base64,AA=="}]}]),
        json!([{"id": "b2", "role": "user", "parts": [{"type": "file", "mediaType": "image/png", "url": "data:image/png;base64,%%%not-base64"}]}]),
        json!([{"id": "b3", "role": "user", "parts": [{"type": "file", "mediaType": "text/plain", "url": "data:text/plain,bad%ZZescape"}]}]),
    ] {
        let msgs: Vec<UiMessage> = serde_json::from_value(bad).unwrap();
        assert!(convert_ui_messages_to_model_messages(&msgs).is_err());
    }
}
