use serde_json::json;
use siumai_core::{ContentPart, MediaData, Message, MessageRole};

use super::*;

#[test]
fn every_chunk_matches_the_v1_sse_schema() {
    let id = || "part-1".to_owned();
    let call_id = || "call-1".to_owned();
    let tool_name = || "lookup".to_owned();
    let cases = [
        (
            UiMessageChunk::Start {
                message_id: Some("msg-1".to_owned()),
                message_metadata: Some(json!({"version": 1})),
            },
            json!({"type": "start", "messageId": "msg-1", "messageMetadata": {"version": 1}}),
        ),
        (UiMessageChunk::StartStep, json!({"type": "start-step"})),
        (
            UiMessageChunk::TextStart { id: id() },
            json!({"type": "text-start", "id": "part-1"}),
        ),
        (
            UiMessageChunk::TextDelta {
                id: id(),
                delta: "line one\nline two".to_owned(),
            },
            json!({"type": "text-delta", "id": "part-1", "delta": "line one\nline two"}),
        ),
        (
            UiMessageChunk::TextEnd { id: id() },
            json!({"type": "text-end", "id": "part-1"}),
        ),
        (
            UiMessageChunk::ReasoningStart { id: id() },
            json!({"type": "reasoning-start", "id": "part-1"}),
        ),
        (
            UiMessageChunk::ReasoningDelta {
                id: id(),
                delta: "considering".to_owned(),
            },
            json!({"type": "reasoning-delta", "id": "part-1", "delta": "considering"}),
        ),
        (
            UiMessageChunk::ReasoningEnd { id: id() },
            json!({"type": "reasoning-end", "id": "part-1"}),
        ),
        (
            UiMessageChunk::ToolInputStart {
                tool_call_id: call_id(),
                tool_name: tool_name(),
                provider_executed: Some(true),
            },
            json!({"type": "tool-input-start", "toolCallId": "call-1", "toolName": "lookup", "providerExecuted": true}),
        ),
        (
            UiMessageChunk::ToolInputDelta {
                tool_call_id: call_id(),
                input_text_delta: "{".to_owned(),
            },
            json!({"type": "tool-input-delta", "toolCallId": "call-1", "inputTextDelta": "{"}),
        ),
        (
            UiMessageChunk::ToolInputAvailable {
                tool_call_id: call_id(),
                tool_name: tool_name(),
                input: json!({"city": "Oslo"}),
                provider_executed: Some(false),
            },
            json!({"type": "tool-input-available", "toolCallId": "call-1", "toolName": "lookup", "input": {"city": "Oslo"}, "providerExecuted": false}),
        ),
        (
            UiMessageChunk::ToolApprovalRequest {
                approval_id: "approval-1".to_owned(),
                tool_call_id: call_id(),
                reason: None,
            },
            json!({"type": "tool-approval-request", "approvalId": "approval-1", "toolCallId": "call-1"}),
        ),
        (
            UiMessageChunk::ToolApprovalResponse {
                approval_id: "approval-1".to_owned(),
                approved: false,
                reason: Some("Declined".to_owned()),
            },
            json!({"type": "tool-approval-response", "approvalId": "approval-1", "approved": false, "reason": "Declined"}),
        ),
        (
            UiMessageChunk::ToolOutputAvailable {
                tool_call_id: call_id(),
                output: json!({"found": true}),
                provider_executed: None,
            },
            json!({"type": "tool-output-available", "toolCallId": "call-1", "output": {"found": true}}),
        ),
        (
            UiMessageChunk::ToolOutputError {
                tool_call_id: call_id(),
                error_text: "Tool failed".to_owned(),
                provider_executed: Some(false),
            },
            json!({"type": "tool-output-error", "toolCallId": "call-1", "errorText": "Tool failed", "providerExecuted": false}),
        ),
        (
            UiMessageChunk::ToolOutputDenied {
                tool_call_id: call_id(),
            },
            json!({"type": "tool-output-denied", "toolCallId": "call-1"}),
        ),
        (
            UiMessageChunk::SourceUrl {
                source_id: "source-1".to_owned(),
                url: "https://example.test/article".to_owned(),
                title: Some("Article".to_owned()),
            },
            json!({"type": "source-url", "sourceId": "source-1", "url": "https://example.test/article", "title": "Article"}),
        ),
        (UiMessageChunk::FinishStep, json!({"type": "finish-step"})),
        (
            UiMessageChunk::Finish {
                finish_reason: Some("tool-calls".to_owned()),
                message_metadata: Some(Value::Null),
            },
            json!({"type": "finish", "finishReason": "tool-calls", "messageMetadata": null}),
        ),
        (UiMessageChunk::Abort, json!({"type": "abort"})),
        (
            UiMessageChunk::Error {
                error_text: "Stream failed".to_owned(),
            },
            json!({"type": "error", "errorText": "Stream failed"}),
        ),
    ];

    for (chunk, expected) in cases {
        assert_eq!(
            encode_ui_message_chunk_sse(&chunk).unwrap(),
            format!("data: {expected}\n\n")
        );
        assert_eq!(
            serde_json::from_value::<UiMessageChunk>(expected).unwrap(),
            chunk
        );
    }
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
    };
    assert!(encode_ui_message_chunk_sse(&oversized).unwrap_err().is_io());
    let oversized_approval = UiMessageChunk::ToolApprovalResponse {
        approval_id: "approval-1".to_owned(),
        approved: false,
        reason: Some("\n".repeat(DEFAULT_SSE_EVENT_LIMIT_BYTES / 2)),
    };
    assert!(
        encode_ui_message_chunk_sse(&oversized_approval)
            .unwrap_err()
            .is_io()
    );
}

#[test]
fn tool_failures_and_chunk_debug_redact_payloads() {
    let marker = "PRIVATE_TOOL_DIAGNOSTIC";
    let result = |outcome| ToolResult {
        call_id: "call-1".to_owned(),
        name: "lookup".to_owned(),
        outcome,
    };

    let failed = tool_result_chunk(result(ToolOutcome::ExecutionFailed {
        message: marker.to_owned(),
        retryable: false,
        details: Some(json!({"body": marker})),
    }));
    assert_eq!(
        serde_json::to_value(failed).unwrap(),
        json!({"type": "tool-output-error", "toolCallId": "call-1", "errorText": "The tool execution failed."})
    );
    assert_eq!(
        tool_result_chunk(result(ToolOutcome::Denied {
            reason: marker.to_owned()
        })),
        UiMessageChunk::ToolOutputDenied {
            tool_call_id: "call-1".to_owned()
        }
    );
    let output = tool_result_chunk(result(ToolOutcome::Success {
        value: json!(marker),
    }));
    assert_eq!(format!("{output:?}"), "ToolOutputAvailable");
    let approval = UiMessageChunk::ToolApprovalRequest {
        approval_id: "approval-1".to_owned(),
        tool_call_id: "call-1".to_owned(),
        reason: Some(marker.to_owned()),
    };
    assert_eq!(format!("{approval:?}"), "ToolApprovalRequest");
    assert_eq!(format!("{:?}", UiMessageChunk::Abort), "Abort");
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
        json!({"id":"a", "role":"assistant", "parts":[{"type":"tool-lookup", "toolCallId":"c", "providerExecuted":true, "state":"input-available", "input":marker}]}),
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
