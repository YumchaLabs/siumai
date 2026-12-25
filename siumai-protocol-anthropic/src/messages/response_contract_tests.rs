use serde_json::{Value, json};
use siumai_core::{
    ApiModeId, ContentPart, ErrorKind, ExecutionOwner, LanguageCompletionReason,
    LanguageIncompleteReason, LanguageRequest, LanguageStreamDecoder, LanguageStreamEvent,
    LanguageTermination, Message, MessageRole, ModelId, PlatformId, ProtocolId, ProviderId,
    ProviderScope, ReplayDomain, ReplayDomainId, StreamTerminal, ToolCall, ToolOutcome, ToolResult,
    UsageValue,
};

use super::*;

fn model() -> ModelId {
    ModelId::new("claude-fable-5").expect("valid test model")
}

fn scope() -> ProviderScope {
    ProviderScope::new(ProviderId::new("anthropic").expect("valid provider"))
        .with_protocol(ProtocolId::new(PROTOCOL_ID).expect("valid protocol"))
        .with_api_mode(ApiModeId::new(API_MODE_ID).expect("valid API mode"))
        .with_replay_domain(ReplayDomain::official(
            ReplayDomainId::new("anthropic-test").expect("valid replay domain"),
        ))
}

#[test]
fn thinking_requires_a_signature_in_json_and_at_stream_block_stop() {
    let model = model();
    let start = json!({
        "id": "msg_gateway", "type": "message", "role": "assistant", "model": model.as_str(),
        "content": []
    });
    let block = json!({"type":"thinking", "thinking":"considering"});
    let expected = [ContentPart::Reasoning {
        text: "considering".into(),
    }];
    let mut body = start.clone();
    body["content"] = json!([block]);
    body["stop_reason"] = json!("end_turn");
    assert!(decode_response(body.to_string().as_bytes(), &scope(), &model).is_err());
    for invalid in [json!(""), json!(null), json!(123)] {
        body["content"][0]["signature"] = invalid;
        assert!(decode_response(body.to_string().as_bytes(), &scope(), &model).is_err());
    }
    body["content"][0]["signature"] = json!("native-signature");
    let signed = decode_response(body.to_string().as_bytes(), &scope(), &model).unwrap();
    assert_eq!(&signed.content()[..1], &expected);
    assert!(matches!(
        signed.content()[1],
        ContentPart::ProviderOpaque(_)
    ));

    for signed in [false, true] {
        let mut decoder = MessagesStreamDecoder::new(scope(), model.clone());
        for frame in [
            json!({"type":"message_start", "message":start}),
            json!({"type":"content_block_start", "index":0, "content_block":{"type":"thinking", "thinking":"", "signature":""}}),
            json!({"type":"content_block_delta", "index":0, "delta":{"type":"thinking_delta", "thinking":"considering"}}),
        ] {
            decoder.decode(&frame.to_string()).unwrap();
        }
        if signed {
            decoder.decode(&json!({"type":"content_block_delta", "index":0, "delta":{"type":"signature_delta", "signature":"native-signature"}}).to_string()).unwrap();
        }
        let stopped = decoder.decode(r#"{"type":"content_block_stop","index":0}"#);
        if signed {
            assert!(
                stopped
                    .unwrap()
                    .iter()
                    .any(|event| matches!(event, LanguageStreamEvent::ProviderOpaque(_)))
            );
            decoder
                .decode(r#"{"type":"message_delta","delta":{"stop_reason":"end_turn"}}"#)
                .unwrap();
            let terminal = decoder.decode(r#"{"type":"message_stop"}"#).unwrap();
            assert!(
                matches!(terminal.last(), Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response })) if &response.content()[..1] == expected.as_slice())
            );
        } else {
            assert_eq!(stopped.unwrap_err().kind(), ErrorKind::Protocol);
        }
    }
}

fn scoped_replay_domain(caller_scope: &str) -> ProviderScope {
    ProviderScope::new(ProviderId::new("anthropic").expect("valid provider"))
        .with_platform(PlatformId::new("anthropic-api").expect("valid platform"))
        .with_protocol(ProtocolId::new(PROTOCOL_ID).expect("valid protocol"))
        .with_api_mode(ApiModeId::new(API_MODE_ID).expect("valid API mode"))
        .with_replay_domain(
            ReplayDomain::official(
                ReplayDomainId::new("anthropic-compaction").expect("valid replay domain"),
            )
            .with_caller_scope(
                ReplayDomainId::new(caller_scope).expect("valid caller replay scope"),
            ),
        )
}

fn compaction_response_body(summary: &str) -> Vec<u8> {
    serde_json::to_vec(&json!({
        "id": "msg_compaction",
        "type": "message",
        "role": "assistant",
        "model": "claude-fable-5",
        "content": [{
            "type": "compaction",
            "content": summary,
            "encrypted_content": "encrypted-compaction-state"
        }],
        "stop_reason": "compaction",
        "stop_sequence": null,
        "usage": {
            "input_tokens": 120,
            "output_tokens": 4,
            "cache_read_input_tokens": 0,
            "cache_creation_input_tokens": 0,
            "output_tokens_details": {"thinking_tokens": 0},
            "iterations": [
                {
                    "type": "compaction",
                    "input_tokens": 30,
                    "output_tokens": 2,
                    "cache_read_input_tokens": 5,
                    "cache_creation_input_tokens": 7
                },
                {"type": "message", "input_tokens": 120, "output_tokens": 4}
            ]
        }
    }))
    .expect("serialize compaction fixture")
}

fn response_with_content(content: serde_json::Value, stop_reason: &str) -> Vec<u8> {
    serde_json::to_vec(&json!({
        "id": "msg_native_tools",
        "type": "message",
        "role": "assistant",
        "model": "claude-fable-5",
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": null,
        "usage": {"input_tokens": 12, "output_tokens": 6}
    }))
    .expect("serialize native tool fixture")
}

#[test]
fn messages_usage_distinguishes_uncached_input_and_non_thinking_output() {
    for (thinking, text_output) in [
        (Some(7), UsageValue::Known(13)),
        (None, UsageValue::Unknown),
        (Some(21), UsageValue::Unknown),
    ] {
        let response = json!({
            "id": "msg_usage",
            "type": "message",
            "role": "assistant",
            "model": model().as_str(),
            "content": [{"type": "text", "text": "result"}],
            "stop_reason": "end_turn",
            "usage": {
                "input_tokens": 10,
                "cache_read_input_tokens": 4,
                "cache_creation_input_tokens": 2,
                "output_tokens": 20,
                "output_tokens_details": {"thinking_tokens": thinking}
            }
        });
        let response =
            decode_response(&serde_json::to_vec(&response).unwrap(), &scope(), &model()).unwrap();
        assert_eq!(
            response.usage().no_cache_input_tokens(),
            UsageValue::Known(10)
        );
        assert_eq!(response.usage().text_output_tokens(), text_output);
    }
}

#[test]
fn direct_hosted_tools_remain_provider_owned_and_replay_exactly_in_scope() {
    let source_scope = scoped_replay_domain("workspace-a");
    let blocks = json!([
        {
            "type": "server_tool_use",
            "id": "srv_web",
            "name": "web_search",
            "input": {"query": "siumai"},
            "future_state": {"retained": true}
        },
        {
            "type": "web_search_tool_result",
            "tool_use_id": "srv_web",
            "content": [{
                "type": "web_search_result",
                "title": "Siumai",
                "url": "https://example.invalid/siumai"
            }]
        },
        {
            "type": "web_fetch_tool_result",
            "tool_use_id": "srv_fetch",
            "content": {"type": "web_fetch_result", "future": "preserved"}
        },
        {
            "type": "code_execution_tool_result",
            "tool_use_id": "srv_code",
            "content": {"type": "code_execution_result", "stdout": "ok"}
        },
        {
            "type": "bash_code_execution_tool_result",
            "tool_use_id": "srv_bash",
            "content": {"type": "bash_code_execution_result", "stdout": "ok"}
        },
        {
            "type": "text_editor_code_execution_tool_result",
            "tool_use_id": "srv_editor",
            "content": {"type": "text_editor_code_execution_result", "path": "notes.md"}
        },
        {
            "type": "tool_search_tool_result",
            "tool_use_id": "srv_search",
            "content": {"type": "tool_search_tool_result", "names": ["lookup"]}
        },
        {
            "type": "advisor_tool_result",
            "tool_use_id": "srv_advisor",
            "content": {"type": "advisor_result", "answer": "bounded"}
        },
        {
            "type": "mcp_tool_use",
            "id": "mcp_use",
            "name": "lookup",
            "server_name": "knowledge",
            "input": {
                "query": "siumai",
                "headers": {"authorization": "hosted-secret-sentinel"}
            }
        },
        {
            "type": "mcp_tool_result",
            "tool_use_id": "mcp_use",
            "content": "MCP result",
            "is_error": false
        }
    ]);
    let response = decode_response(
        &response_with_content(blocks.clone(), "end_turn"),
        &source_scope,
        &model(),
    )
    .expect("decode hosted-tool response");

    assert!(
        response
            .content()
            .iter()
            .all(|part| !matches!(part, ContentPart::ToolCall(_) | ContentPart::ToolResult(_)))
    );
    let native = response
        .content()
        .iter()
        .filter_map(|part| match part {
            ContentPart::ProviderOpaque(item) => Some(item),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(
        native.len(),
        blocks.as_array().expect("fixture array").len()
    );
    assert!(matches!(
        native[0]
            .anthropic_hosted_tool()
            .expect("inspect server tool"),
        Some(AnthropicHostedToolBlockRef::ServerToolUse(value))
            if value.id() == "srv_web"
                && value.name() == "web_search"
                && value.input() == &json!({"query": "siumai"})
    ));
    assert!(matches!(
        native[8]
            .anthropic_hosted_tool()
            .expect("inspect MCP tool"),
        Some(AnthropicHostedToolBlockRef::McpToolUse(value))
            if value.id() == "mcp_use"
                && value.server_name() == "knowledge"
    ));
    assert!(matches!(
        native[9]
            .anthropic_hosted_tool()
            .expect("inspect MCP result"),
        Some(AnthropicHostedToolBlockRef::Result(value))
            if value.kind() == AnthropicHostedToolResultKind::Mcp
                && value.tool_use_id() == "mcp_use"
                && value.content() == &json!("MCP result")
                && value.is_error() == Some(false)
    ));
    let expected_results = [
        AnthropicHostedToolResultKind::WebSearch,
        AnthropicHostedToolResultKind::WebFetch,
        AnthropicHostedToolResultKind::CodeExecution,
        AnthropicHostedToolResultKind::BashCodeExecution,
        AnthropicHostedToolResultKind::TextEditorCodeExecution,
        AnthropicHostedToolResultKind::ToolSearch,
        AnthropicHostedToolResultKind::Advisor,
    ];
    for (item, expected) in native[1..8].iter().zip(expected_results) {
        assert!(matches!(
            item.anthropic_hosted_tool()
                .expect("inspect hosted-tool result"),
            Some(AnthropicHostedToolBlockRef::Result(value)) if value.kind() == expected
        ));
    }
    assert_eq!(native[1].relations()[0].kind(), "related_item");
    assert_eq!(native[1].relations()[0].target_id(), "srv_web");
    let opaque_debug = format!("{:?}", native[8]);
    let inspection_debug = format!(
        "{:?}",
        native[8]
            .anthropic_hosted_tool()
            .expect("inspect for diagnostics")
    );
    let response_debug = format!("{response:?}");
    for sensitive in ["mcp_use", "knowledge", "siumai", "hosted-secret-sentinel"] {
        assert!(!opaque_debug.contains(sensitive));
        assert!(!inspection_debug.contains(sensitive));
        assert!(!response_debug.contains(sensitive));
    }

    let history = response
        .project_assistant_history()
        .into_message()
        .expect("hosted tools project to assistant history");
    let mut continuation = LanguageRequest::new(vec![history, Message::user("Continue")]);
    continuation.generation.max_output_tokens = Some(2_048);
    let encoded = encode_request_for_scope(
        &source_scope,
        &model(),
        &continuation,
        &MessagesRequestOptions::default(),
    )
    .expect("replay hosted tools in the source scope");
    assert_eq!(encoded["messages"][0]["content"], blocks);

    assert!(matches!(
        encode_request_for_scope(
            &scoped_replay_domain("workspace-b"),
            &model(),
            &continuation,
            &MessagesRequestOptions::default(),
        ),
        Err(MessagesCodecError::Unsupported { .. })
    ));
}

#[test]
fn arbitrary_json_tool_inputs_preserve_direct_and_replay_semantics() {
    let source_scope = scoped_replay_domain("workspace-a");
    for (index, input) in [
        Value::Null,
        json!(["array", 1]),
        json!("scalar"),
        json!(7),
        json!(true),
    ]
    .into_iter()
    .enumerate()
    {
        let mcp_id = format!("mcp_{index}");
        let call_id = format!("call_{index}");
        let blocks = json!([
            {
                "type": "mcp_tool_use",
                "id": mcp_id,
                "name": "lookup",
                "server_name": "knowledge",
                "input": input.clone()
            },
            {
                "type": "tool_use",
                "id": call_id,
                "name": "local_lookup",
                "input": input.clone(),
                "caller": {
                    "type": "code_execution_20250825",
                    "tool_id": "srv_code"
                }
            }
        ]);
        let response = decode_response(
            &response_with_content(blocks.clone(), "tool_use"),
            &source_scope,
            &model(),
        )
        .expect("decode arbitrary tool inputs");

        assert!(response.content().iter().any(|part| matches!(
            part,
            ContentPart::ToolCall(call)
                if call.id() == call_id && call.arguments() == &input
        )));
        assert!(response.content().iter().any(|part| matches!(
            part,
            ContentPart::ProviderOpaque(item)
                if matches!(
                    item.anthropic_hosted_tool().expect("inspect MCP input"),
                    Some(AnthropicHostedToolBlockRef::McpToolUse(value))
                        if value.id() == mcp_id && value.input() == &input
                )
        )));

        let history = response
            .project_assistant_history()
            .into_message()
            .expect("arbitrary tool inputs project to history");
        let mut continuation = LanguageRequest::new(vec![history, Message::user("Continue")]);
        continuation.generation.max_output_tokens = Some(2_048);
        let encoded = encode_request_for_scope(
            &source_scope,
            &model(),
            &continuation,
            &MessagesRequestOptions::default(),
        )
        .expect("replay arbitrary tool inputs");
        assert_eq!(encoded["messages"][0]["content"], blocks);
    }
}

#[test]
fn ordinary_local_tool_inputs_round_trip_direct_history_and_request() {
    let source_scope = scoped_replay_domain("workspace-a");
    for (index, input) in [
        Value::Null,
        json!(["array", 1]),
        json!("scalar"),
        json!(7),
        json!(true),
    ]
    .into_iter()
    .enumerate()
    {
        let block = json!({
            "type": "tool_use",
            "id": format!("local_{index}"),
            "name": "lookup",
            "input": input.clone()
        });
        let response = decode_response(
            &response_with_content(json!([block.clone()]), "tool_use"),
            &source_scope,
            &model(),
        )
        .expect("decode ordinary local tool input");
        assert!(matches!(
            response.content(),
            [ContentPart::ToolCall(call)] if call.arguments() == &input
        ));

        let history = response
            .project_assistant_history()
            .into_message()
            .expect("local tool input projects to history");
        let mut continuation = LanguageRequest::new(vec![history, Message::user("Continue")]);
        continuation.generation.max_output_tokens = Some(2_048);
        let encoded = encode_request_for_scope(
            &source_scope,
            &model(),
            &continuation,
            &MessagesRequestOptions::default(),
        )
        .expect("replay ordinary local tool input");
        assert_eq!(encoded["messages"][0]["content"], json!([block]));
    }
}

#[test]
fn hosted_replay_rejects_incomplete_foreign_and_unknown_native_state() {
    let source_scope = scoped_replay_domain("workspace-a");
    let response = decode_response(
        &response_with_content(
            json!([{
                "type": "server_tool_use",
                "id": "srv_replay",
                "name": "web_search",
                "input": {"query": "siumai"}
            }]),
            "end_turn",
        ),
        &source_scope,
        &model(),
    )
    .expect("decode hosted replay fixture");
    let history = response
        .project_assistant_history()
        .into_message()
        .expect("hosted replay history");
    let mut continuation = LanguageRequest::new(vec![history, Message::user("Continue")]);
    continuation.generation.max_output_tokens = Some(2_048);

    let base_scope = || {
        ProviderScope::new(ProviderId::new("anthropic").expect("provider"))
            .with_platform(PlatformId::new("anthropic-api").expect("platform"))
            .with_protocol(ProtocolId::new(PROTOCOL_ID).expect("protocol"))
            .with_api_mode(ApiModeId::new(API_MODE_ID).expect("API mode"))
    };
    let foreign_scopes = [
        base_scope().with_replay_domain(
            ReplayDomain::official(
                ReplayDomainId::new("different-audience").expect("replay domain"),
            )
            .with_caller_scope(ReplayDomainId::new("workspace-a").expect("caller scope")),
        ),
        base_scope().with_replay_domain(
            ReplayDomain::official(
                ReplayDomainId::new("anthropic-compaction").expect("replay domain"),
            )
            .with_caller_scope(ReplayDomainId::new("workspace-b").expect("caller scope")),
        ),
        base_scope()
            .with_protocol(ProtocolId::new("other-protocol").expect("protocol"))
            .with_replay_domain(
                ReplayDomain::official(
                    ReplayDomainId::new("anthropic-compaction").expect("replay domain"),
                )
                .with_caller_scope(ReplayDomainId::new("workspace-a").expect("caller scope")),
            ),
        base_scope()
            .with_api_mode(ApiModeId::new("other-mode").expect("API mode"))
            .with_replay_domain(
                ReplayDomain::official(
                    ReplayDomainId::new("anthropic-compaction").expect("replay domain"),
                )
                .with_caller_scope(ReplayDomainId::new("workspace-a").expect("caller scope")),
            ),
        base_scope().with_replay_domain(ReplayDomain::official(
            ReplayDomainId::new("anthropic-compaction").expect("replay domain"),
        )),
        base_scope(),
    ];
    for foreign_scope in foreign_scopes {
        assert!(matches!(
            encode_request_for_scope(
                &foreign_scope,
                &model(),
                &continuation,
                &MessagesRequestOptions::default(),
            ),
            Err(MessagesCodecError::Unsupported { .. })
        ));
    }

    let future = decode_response(
        &response_with_content(
            json!([{
                "type": "future_hosted_tool_result",
                "tool_use_id": "future_use",
                "content": {"future": true}
            }]),
            "end_turn",
        ),
        &source_scope,
        &model(),
    )
    .expect("unknown future native output remains observable");
    let future_native = future
        .content()
        .iter()
        .find_map(|part| match part {
            ContentPart::ProviderOpaque(item) => Some(item),
            _ => None,
        })
        .expect("future native block");
    assert!(
        future_native
            .anthropic_hosted_tool()
            .expect("inspect future block")
            .is_none()
    );
    let history = future
        .project_assistant_history()
        .into_message()
        .expect("future block projects to bounded history");
    let mut request = LanguageRequest::new(vec![history, Message::user("Continue")]);
    request.generation.max_output_tokens = Some(2_048);
    assert!(matches!(
        encode_request_for_scope(
            &source_scope,
            &model(),
            &request,
            &MessagesRequestOptions::default(),
        ),
        Err(MessagesCodecError::Unsupported { .. })
    ));
}

#[test]
fn hosted_replay_rejects_tampered_retained_identity_metadata() {
    let source_scope = scoped_replay_domain("workspace-a");
    let response = decode_response(
        &response_with_content(
            json!([{
                "type": "web_search_tool_result",
                "tool_use_id": "srv_expected",
                "content": [{"type": "web_search_result", "title": "Siumai"}]
            }]),
            "end_turn",
        ),
        &source_scope,
        &model(),
    )
    .expect("decode hosted result");
    let native = response
        .content()
        .iter()
        .find_map(|part| match part {
            ContentPart::ProviderOpaque(item) => Some(item.clone()),
            _ => None,
        })
        .expect("native result");
    let mut wire = serde_json::to_value(native).expect("serialize retained item");
    wire["relations"][0]["target_id"] = json!("srv_tampered");
    let tampered = serde_json::from_value::<siumai_core::OpaqueProviderItem>(wire)
        .expect("structurally valid tampered item");
    let mut request = LanguageRequest::new(vec![
        Message::new(
            MessageRole::Assistant,
            [ContentPart::ProviderOpaque(tampered)],
        ),
        Message::user("Continue"),
    ]);
    request.generation.max_output_tokens = Some(2_048);

    assert!(matches!(
        encode_request_for_scope(
            &source_scope,
            &model(),
            &request,
            &MessagesRequestOptions::default(),
        ),
        Err(MessagesCodecError::InvalidOption {
            field: "messages.native.relations",
            ..
        })
    ));

    let response = decode_response(
        &response_with_content(
            json!([{
                "type": "server_tool_use",
                "id": "srv_without_caller",
                "name": "web_search",
                "input": {"query": "siumai"}
            }]),
            "end_turn",
        ),
        &source_scope,
        &model(),
    )
    .expect("decode hosted use without caller");
    let native = response
        .content()
        .iter()
        .find_map(|part| match part {
            ContentPart::ProviderOpaque(item) => Some(item.clone()),
            _ => None,
        })
        .expect("native hosted use");
    let mut wire = serde_json::to_value(native).expect("serialize retained use");
    wire["relations"] = json!([{"kind": "caller", "target_id": "forged-caller"}]);
    let tampered = serde_json::from_value::<siumai_core::OpaqueProviderItem>(wire)
        .expect("structurally valid forged caller relation");
    let mut request = LanguageRequest::new(vec![
        Message::new(
            MessageRole::Assistant,
            [ContentPart::ProviderOpaque(tampered)],
        ),
        Message::user("Continue"),
    ]);
    request.generation.max_output_tokens = Some(2_048);
    assert!(matches!(
        encode_request_for_scope(
            &source_scope,
            &model(),
            &request,
            &MessagesRequestOptions::default(),
        ),
        Err(MessagesCodecError::InvalidOption {
            field: "messages.native.relations",
            ..
        })
    ));

    assert!(matches!(
        decode_response(
            &response_with_content(
                json!([{
                    "type": "tool_use",
                    "id": "missing_caller_tool_id",
                    "name": "lookup",
                    "input": null,
                    "caller": {"type": "code_execution_20250825"}
                }]),
                "tool_use",
            ),
            &source_scope,
            &model(),
        ),
        Err(MessagesCodecError::ProtocolViolation { .. })
    ));
}

#[test]
fn caller_linked_tool_use_keeps_one_local_call_and_one_native_replay_block() {
    let source_scope = scoped_replay_domain("workspace-a");
    let raw = json!({
        "type": "tool_use",
        "id": "local_call",
        "name": "lookup",
        "input": {"query": "siumai"},
        "caller": {"type": "code_execution_20250825", "tool_id": "srv_code"},
        "future_state": {"retained": true}
    });
    let response = decode_response(
        &response_with_content(json!([raw.clone()]), "tool_use"),
        &source_scope,
        &model(),
    )
    .expect("decode caller-linked tool use");

    let local = response
        .content()
        .iter()
        .find_map(|part| match part {
            ContentPart::ToolCall(call) => Some(call),
            _ => None,
        })
        .expect("local tool call");
    assert_eq!(local.owner(), &ExecutionOwner::Local);
    assert_eq!(local.id(), "local_call");
    let native = response
        .content()
        .iter()
        .find_map(|part| match part {
            ContentPart::ProviderOpaque(item) => Some(item),
            _ => None,
        })
        .expect("native caller replay");
    assert_eq!(native.item_id(), Some("local_call"));
    assert_eq!(native.relations()[0].kind(), "caller");
    assert_eq!(native.relations()[0].target_id(), "srv_code");

    let history = response
        .project_assistant_history()
        .into_message()
        .expect("caller-linked call projects to history");
    let mut continuation = LanguageRequest::new(vec![history.clone(), Message::user("Continue")]);
    continuation.generation.max_output_tokens = Some(2_048);
    let encoded = encode_request_for_scope(
        &source_scope,
        &model(),
        &continuation,
        &MessagesRequestOptions::default(),
    )
    .expect("replay caller-linked tool use");
    assert_eq!(encoded["messages"][0]["content"], json!([raw]));

    let mismatched = Message::new(
        MessageRole::Assistant,
        [
            ContentPart::ToolCall(
                ToolCall::local("local_call", "different", json!({"query": "siumai"}))
                    .expect("local call"),
            ),
            history.content()[1].content().clone(),
        ],
    );
    let mut invalid = LanguageRequest::new(vec![mismatched, Message::user("Continue")]);
    invalid.generation.max_output_tokens = Some(2_048);
    assert!(matches!(
        encode_request_for_scope(
            &source_scope,
            &model(),
            &invalid,
            &MessagesRequestOptions::default(),
        ),
        Err(MessagesCodecError::InvalidOption {
            field: "messages.tool_use",
            ..
        })
    ));
}

#[test]
fn json_and_sse_keep_same_name_toolset_calls_opaque_and_replay_results() {
    let source_scope = scoped_replay_domain("workspace-a");
    let calls = [
        json!({"type": "tool_use", "id": "tool_browser", "name": "screenshot",
            "input": {"tab_id": "tab_a"}, "toolset_name": "browser"}),
        json!({"type": "tool_use", "id": "tool_computer", "name": "screenshot",
            "input": {}, "toolset_name": "computer"}),
    ];
    let direct = decode_response(
        &response_with_content(json!(calls), "tool_use"),
        &source_scope,
        &model(),
    )
    .unwrap();
    let start = json!({
        "id": "msg_toolset", "type": "message", "role": "assistant", "model": model().as_str(),
        "content": []
    });
    let mut decoder = MessagesStreamDecoder::new(source_scope.clone(), model());
    decoder
        .decode(&json!({"type": "message_start", "message": start}).to_string())
        .unwrap();
    for (index, call) in calls.iter().enumerate() {
        let mut start = call.clone();
        start["input"] = json!({});
        for frame in [
            json!({"type": "content_block_start", "index": index, "content_block": start}),
            json!({"type": "content_block_delta", "index": index,
                "delta": {"type": "input_json_delta", "partial_json": call["input"].to_string()}}),
        ] {
            assert!(decoder.decode(&frame.to_string()).unwrap().is_empty());
        }
        let events = decoder
            .decode(&json!({"type": "content_block_stop", "index": index}).to_string())
            .unwrap();
        assert!(
            matches!(&events[..], [LanguageStreamEvent::ProviderOpaque(item)] if item.data() == call)
        );
    }
    decoder
        .decode(r#"{"type":"message_delta","delta":{"stop_reason":"tool_use"}}"#)
        .unwrap();
    let terminal = decoder.decode(r#"{"type":"message_stop"}"#).unwrap();
    let [
        LanguageStreamEvent::Usage(_),
        LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }),
    ] = terminal.as_slice()
    else {
        panic!("completed toolset response expected");
    };
    assert_eq!(response.content(), direct.content());
    let [
        ContentPart::ProviderOpaque(browser),
        ContentPart::ProviderOpaque(computer),
    ] = response.content()
    else {
        panic!("only provider-native calls expected");
    };
    let items = [browser, computer];
    let mut results = Vec::new();
    for (item, call) in items.into_iter().zip(&calls) {
        assert_eq!(item.data(), call);
        assert_eq!(
            item.anthropic_client_toolset_name().unwrap(),
            call["toolset_name"].as_str()
        );
        results.push(ContentPart::ToolResult(ToolResult {
            call_id: item.item_id().unwrap().to_string(),
            name: "screenshot".to_string(),
            outcome: ToolOutcome::Success {
                value: json!("captured"),
            },
        }));
    }
    let assistant = response.project_assistant_history().into_message().unwrap();
    let result = Message::new(MessageRole::Tool, results);
    let continuation = LanguageRequest::new(vec![Message::user("capture"), assistant, result])
        .with_max_output_tokens(64);
    let encoded = encode_request_for_scope(
        &source_scope,
        &model(),
        &continuation,
        &MessagesRequestOptions::default(),
    )
    .unwrap();
    assert_eq!(encoded["messages"][1]["content"], json!(calls));
    assert_eq!(
        encoded["messages"][2]["content"],
        json!([
            {"type": "tool_result", "tool_use_id": "tool_browser", "content": "captured", "toolset_name": "browser"},
            {"type": "tool_result", "tool_use_id": "tool_computer", "content": "captured", "toolset_name": "computer"},
        ])
    );

    // Histories produced by older versions can include the redundant local projection.
    let legacy = &mut continuation.clone();
    legacy.messages[1].content_mut().insert(
        0,
        ContentPart::ToolCall(
            ToolCall::local("tool_browser", "screenshot", calls[0]["input"].clone()).unwrap(),
        )
        .into(),
    );
    assert_eq!(
        encode_request_for_scope(
            &source_scope,
            &model(),
            legacy,
            &MessagesRequestOptions::default(),
        )
        .unwrap(),
        encoded
    );
}

#[test]
fn unknown_native_callers_remain_observable_but_are_not_executable_or_replayable() {
    let source_scope = scoped_replay_domain("workspace-a");
    for (raw, stop_reason) in [
        (
            json!({
                "type": "tool_use",
                "id": "future_local_caller",
                "name": "lookup",
                "input": ["future"],
                "caller": {"type": "future_caller", "tool_id": "future_parent"}
            }),
            "tool_use",
        ),
        (
            json!({
                "type": "server_tool_use",
                "id": "future_hosted_caller",
                "name": "web_search",
                "input": "future",
                "caller": {"type": "future_caller", "tool_id": "future_parent"}
            }),
            "end_turn",
        ),
    ] {
        let response = decode_response(
            &response_with_content(json!([raw]), stop_reason),
            &source_scope,
            &model(),
        )
        .expect("unknown caller remains observable");
        assert!(
            response
                .content()
                .iter()
                .all(|part| !matches!(part, ContentPart::ToolCall(_)))
        );
        let history = response
            .project_assistant_history()
            .into_message()
            .expect("unknown caller projects as opaque history");
        let mut continuation = LanguageRequest::new(vec![history, Message::user("Continue")]);
        continuation.generation.max_output_tokens = Some(2_048);
        assert!(matches!(
            encode_request_for_scope(
                &source_scope,
                &model(),
                &continuation,
                &MessagesRequestOptions::default(),
            ),
            Err(MessagesCodecError::Unsupported { .. })
        ));
    }
}

#[test]
fn streamed_unknown_tool_caller_stays_opaque_without_local_events() {
    let source_scope = scoped_replay_domain("workspace-a");
    let mut decoder = MessagesStreamDecoder::new(source_scope, model());
    let frames = [
        json!({
            "type": "message_start",
            "message": {
                "id": "msg_future_caller",
                "type": "message",
                "role": "assistant",
                "model": "claude-fable-5",
                "usage": {"input_tokens": 3}
            }
        }),
        json!({
            "type": "content_block_start",
            "index": 0,
            "content_block": {
                "type": "tool_use",
                "id": "future_local_caller",
                "name": "lookup",
                "input": {},
                "caller": {"type": "future_caller", "tool_id": "future_parent"}
            }
        }),
        json!({
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "input_json_delta", "partial_json": "[\"future\"]"}
        }),
        json!({"type": "content_block_stop", "index": 0}),
        json!({
            "type": "message_delta",
            "delta": {"stop_reason": "tool_use", "stop_sequence": null},
            "usage": {"output_tokens": 2}
        }),
        json!({"type": "message_stop"}),
    ];

    let mut events = Vec::new();
    for frame in frames {
        events.extend(decoder.decode(&frame.to_string()).expect("decode frame"));
    }
    assert!(events.iter().all(|event| !matches!(
        event,
        LanguageStreamEvent::ToolInputStart { .. }
            | LanguageStreamEvent::ToolInputDelta { .. }
            | LanguageStreamEvent::ToolCall(_)
    )));
    let native = events
        .iter()
        .find_map(|event| match event {
            LanguageStreamEvent::ProviderOpaque(item) => Some(item),
            _ => None,
        })
        .expect("unknown caller remains observable as native content");
    assert_eq!(native.data()["input"], json!(["future"]));

    let terminal = events
        .iter()
        .find_map(|event| match event {
            LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }) => Some(response),
            _ => None,
        })
        .expect("terminal response");
    assert!(matches!(
        terminal.content(),
        [ContentPart::ProviderOpaque(item)] if item.data()["input"] == json!(["future"])
    ));
}

#[test]
fn streamed_known_tool_caller_is_validated_before_local_events() {
    let mut valid = MessagesStreamDecoder::new(scoped_replay_domain("workspace-a"), model());
    valid
        .decode(
            &json!({
                "type": "message_start",
                "message": {
                    "id": "msg_valid_caller",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-fable-5",
                    "usage": {}
                }
            })
            .to_string(),
        )
        .expect("decode message start");
    let events = valid
        .decode(
            &json!({
                "type": "content_block_start",
                "index": 0,
                "content_block": {
                    "type": "tool_use",
                    "id": "local_from_code",
                    "name": "lookup",
                    "input": {},
                    "caller": {
                        "type": "code_execution_20250825",
                        "tool_id": "srv_code"
                    }
                }
            })
            .to_string(),
        )
        .expect("known caller is executable");
    assert!(matches!(
        events.as_slice(),
        [LanguageStreamEvent::ToolInputStart {
            id,
            name,
            owner: ExecutionOwner::Local,
        }] if id == "local_from_code" && name == "lookup"
    ));
    let events = valid
        .decode(
            &json!({
                "type": "content_block_delta",
                "index": 0,
                "delta": {
                    "type": "input_json_delta",
                    "partial_json": "{\"query\":\"siumai\"}"
                }
            })
            .to_string(),
        )
        .expect("known caller input delta remains local");
    assert!(matches!(
        events.as_slice(),
        [LanguageStreamEvent::ToolInputDelta { id, .. }] if id == "local_from_code"
    ));
    let events = valid
        .decode(&json!({"type": "content_block_stop", "index": 0}).to_string())
        .expect("known caller completes as a local call");
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, LanguageStreamEvent::ToolCall(_)))
    );
    valid
        .decode(r#"{"type":"message_delta","delta":{"stop_reason":"tool_use"}}"#)
        .unwrap();
    let events = valid.decode(r#"{"type":"message_stop"}"#).unwrap();
    assert!(events.iter().any(|event| matches!(
        event,
        LanguageStreamEvent::ToolCall(call)
            if call.id() == "local_from_code"
                && call.arguments() == &json!({"query": "siumai"})
    )));

    let mut invalid = MessagesStreamDecoder::new(scoped_replay_domain("workspace-a"), model());
    invalid
        .decode(
            &json!({
                "type": "message_start",
                "message": {
                    "id": "msg_invalid_caller",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-fable-5",
                    "usage": {}
                }
            })
            .to_string(),
        )
        .expect("decode message start");
    let error = invalid
        .decode(
            &json!({
                "type": "content_block_start",
                "index": 0,
                "content_block": {
                    "type": "tool_use",
                    "id": "invalid_code_caller",
                    "name": "lookup",
                    "input": {},
                    "caller": {"type": "code_execution_20250825"}
                }
            })
            .to_string(),
        )
        .expect_err("known caller without tool_id must fail before publication");
    assert_eq!(error.kind(), ErrorKind::Protocol);
}

#[test]
fn streamed_hosted_tool_input_never_enters_the_local_tool_event_lane() {
    let source_scope = scoped_replay_domain("workspace-a");
    let mut decoder = MessagesStreamDecoder::new(source_scope, model());
    let frames = [
        json!({
            "type": "message_start",
            "message": {
                "id": "msg_hosted_stream",
                "type": "message",
                "role": "assistant",
                "model": "claude-fable-5",
                "usage": {"input_tokens": 3}
            }
        }),
        json!({
            "type": "content_block_start",
            "index": 0,
            "content_block": {
                "type": "server_tool_use",
                "id": "srv_stream",
                "name": "web_search",
                "input": {}
            }
        }),
        json!({
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "input_json_delta", "partial_json": "{\"query\":"}
        }),
        json!({
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "input_json_delta", "partial_json": "\"siumai\"}"}
        }),
        json!({"type": "content_block_stop", "index": 0}),
        json!({
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": null},
            "usage": {"output_tokens": 2}
        }),
        json!({"type": "message_stop"}),
    ];

    let mut events = Vec::new();
    for frame in frames {
        events.extend(decoder.decode(&frame.to_string()).expect("decode frame"));
    }
    assert!(events.iter().all(|event| !matches!(
        event,
        LanguageStreamEvent::ToolInputStart { .. }
            | LanguageStreamEvent::ToolInputDelta { .. }
            | LanguageStreamEvent::ToolCall(_)
    )));
    let native = events
        .iter()
        .find_map(|event| match event {
            LanguageStreamEvent::ProviderOpaque(item) => Some(item),
            _ => None,
        })
        .expect("provider-owned streamed tool item");
    assert_eq!(native.data()["input"], json!({"query": "siumai"}));
    assert!(matches!(
        native
            .anthropic_hosted_tool()
            .expect("inspect streamed hosted tool"),
        Some(AnthropicHostedToolBlockRef::ServerToolUse(value))
            if value.id() == "srv_stream"
    ));

    let terminal = events
        .iter()
        .find_map(|event| match event {
            LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }) => Some(response),
            _ => None,
        })
        .expect("terminal response");
    assert!(
        terminal
            .content()
            .iter()
            .all(|part| !matches!(part, ContentPart::ToolCall(_) | ContentPart::ToolResult(_)))
    );
}

#[test]
fn streamed_hosted_tool_inputs_preserve_arbitrary_json_values() {
    for (index, input) in [
        Value::Null,
        json!(["array", 1]),
        json!("scalar"),
        json!(7),
        json!(true),
    ]
    .into_iter()
    .enumerate()
    {
        for use_delta in [false, true] {
            let mut decoder =
                MessagesStreamDecoder::new(scoped_replay_domain("workspace-a"), model());
            let mut frames = vec![
                json!({
                    "type": "message_start",
                    "message": {
                        "id": format!("msg_arbitrary_{index}_{use_delta}"),
                        "type": "message",
                        "role": "assistant",
                        "model": "claude-fable-5",
                        "usage": {"input_tokens": 1}
                    }
                }),
                json!({
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {
                        "type": "mcp_tool_use",
                        "id": format!("mcp_arbitrary_{index}_{use_delta}"),
                        "name": "lookup",
                        "server_name": "knowledge",
                        "input": if use_delta { json!({}) } else { input.clone() }
                    }
                }),
            ];
            if use_delta {
                frames.push(json!({
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {
                        "type": "input_json_delta",
                        "partial_json": serde_json::to_string(&input).expect("encode input delta")
                    }
                }));
            }
            frames.extend([
                json!({"type": "content_block_stop", "index": 0}),
                json!({
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn", "stop_sequence": null},
                    "usage": {"output_tokens": 1}
                }),
                json!({"type": "message_stop"}),
            ]);

            let mut events = Vec::new();
            for frame in frames {
                events.extend(
                    decoder
                        .decode(&frame.to_string())
                        .expect("decode arbitrary input"),
                );
            }
            let native = events
                .iter()
                .find_map(|event| match event {
                    LanguageStreamEvent::ProviderOpaque(item) => Some(item),
                    _ => None,
                })
                .expect("streamed MCP item");
            assert_eq!(native.data()["input"], input);
            assert!(events.iter().all(|event| !matches!(
                event,
                LanguageStreamEvent::ToolInputStart { .. }
                    | LanguageStreamEvent::ToolInputDelta { .. }
                    | LanguageStreamEvent::ToolCall(_)
            )));
        }
    }
}

#[test]
fn streamed_hosted_tool_input_is_bounded_before_native_publication() {
    let mut decoder = MessagesStreamDecoder::new(scoped_replay_domain("workspace-a"), model());
    decoder
        .decode(
            &json!({
                "type": "message_start",
                "message": {
                    "id": "msg_hosted_bounded",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-fable-5",
                    "usage": {}
                }
            })
            .to_string(),
        )
        .expect("decode message start");
    decoder
        .decode(
            &json!({
                "type": "content_block_start",
                "index": 0,
                "content_block": {
                    "type": "mcp_tool_use",
                    "id": "mcp_bounded",
                    "name": "lookup",
                    "server_name": "knowledge",
                    "input": {}
                }
            })
            .to_string(),
        )
        .expect("decode hosted tool start");
    let error = decoder
        .decode(
            &json!({
                "type": "content_block_delta",
                "index": 0,
                "delta": {
                    "type": "input_json_delta",
                    "partial_json": " ".repeat(siumai_core::DEFAULT_TOOL_INPUT_BYTE_LIMIT + 1)
                }
            })
            .to_string(),
        )
        .expect_err("oversized hosted input must fail before publication");
    assert_eq!(error.kind(), ErrorKind::ResponseLimit);
}

#[test]
fn streamed_native_items_are_bounded_and_redacted_before_publication() {
    let sentinel = "private-hosted-input-sentinel";
    let mut decoder = MessagesStreamDecoder::new(scoped_replay_domain("workspace-a"), model());
    decoder
        .decode(
            &json!({
                "type": "message_start",
                "message": {
                    "id": "msg_native_budget",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-fable-5",
                    "usage": {}
                }
            })
            .to_string(),
        )
        .expect("decode message start");
    decoder
        .decode(
            &json!({
                "type": "content_block_start",
                "index": 0,
                "content_block": {
                    "type": "mcp_tool_use",
                    "id": "mcp_redacted",
                    "name": "lookup",
                    "server_name": "knowledge",
                    "input": sentinel
                }
            })
            .to_string(),
        )
        .expect("decode redacted block start");
    assert!(!format!("{decoder:?}").contains(sentinel));
    decoder
        .decode(&json!({"type": "content_block_stop", "index": 0}).to_string())
        .expect("decode first native block");

    for index in 1..=siumai_core::DEFAULT_OPAQUE_ITEM_COUNT_LIMIT {
        decoder
            .decode(
                &json!({
                    "type": "content_block_start",
                    "index": index,
                    "content_block": {
                        "type": "future_native_block",
                        "value": index
                    }
                })
                .to_string(),
            )
            .expect("decode native block start");
        let result =
            decoder.decode(&json!({"type": "content_block_stop", "index": index}).to_string());
        if index < siumai_core::DEFAULT_OPAQUE_ITEM_COUNT_LIMIT {
            assert!(matches!(
                result.as_deref(),
                Ok([LanguageStreamEvent::ProviderOpaque(_)])
            ));
        } else {
            let error = result.expect_err("aggregate opaque budget must fail before publication");
            assert_eq!(error.kind(), ErrorKind::Protocol);
        }
    }
}

#[test]
fn response_projects_refusal_and_preserves_current_usage_metadata() {
    let body = serde_json::to_vec(&json!({
        "id": "msg_refusal",
        "type": "message",
        "role": "assistant",
        "model": "claude-fable-5",
        "content": [{"type": "text", "text": "provisional text"}],
        "stop_reason": "refusal",
        "stop_sequence": null,
        "stop_details": {
            "type": "refusal",
            "category": "cyber",
            "explanation": "blocked by policy",
            "recommended_model": "claude-fable-5"
        },
        "usage": {
            "input_tokens": 10,
            "output_tokens": 5,
            "output_tokens_details": {"thinking_tokens": 3, "future_tokens": 2},
            "cache_read_input_tokens": 4,
            "iterations": [{"type": "message", "input_tokens": 10, "output_tokens": 5}],
            "service_tier": "standard",
            "speed": "fast",
            "inference_geo": "us"
        },
        "container": {"id": "container-1"}
    }))
    .expect("serialize fixture");

    let response = decode_response(&body, &scope(), &model()).expect("decode response");

    assert_eq!(
        response.termination(),
        &LanguageTermination::Completed(LanguageCompletionReason::Refusal)
    );
    assert!(matches!(
        response.content(),
        [ContentPart::Refusal { reason: Some(reason) }] if reason == "blocked by policy"
    ));
    assert_eq!(response.usage().reasoning_tokens, UsageValue::Known(3));

    let metadata = response
        .provider_metadata()
        .get(PROTOCOL_ID)
        .and_then(serde_json::Value::as_object)
        .expect("Anthropic response metadata");
    assert_eq!(metadata["stop_details"]["category"], "cyber");
    assert_eq!(metadata["iterations"][0]["type"], "message");
    assert_eq!(
        metadata["usage"]["output_tokens_details"]["future_tokens"],
        2
    );
    assert_eq!(metadata["usage"]["service_tier"], "standard");
    assert_eq!(metadata["usage"]["speed"], "fast");
    assert_eq!(metadata["usage"]["inference_geo"], "us");
    assert_eq!(metadata["container"]["id"], "container-1");
}

#[test]
fn unknown_assigned_service_tier_remains_forward_compatible_metadata() {
    let body = serde_json::to_vec(&json!({
        "id": "msg_future_tier",
        "type": "message",
        "role": "assistant",
        "model": "claude-fable-5",
        "content": [{"type": "text", "text": "ok"}],
        "stop_reason": "end_turn",
        "stop_sequence": null,
        "usage": {
            "input_tokens": 1,
            "output_tokens": 1,
            "service_tier": "future_tier"
        }
    }))
    .expect("serialize fixture");

    let response = decode_response(&body, &scope(), &model()).expect("decode response");
    let metadata = response
        .provider_metadata()
        .get(PROTOCOL_ID)
        .and_then(serde_json::Value::as_object)
        .expect("Anthropic response metadata");
    assert_eq!(metadata["usage"]["service_tier"], "future_tier");
}

#[test]
fn assigned_service_tier_uses_response_only_values() {
    let assigned = serde_json::from_value::<MessagesAssignedServiceTier>(json!("batch"))
        .expect("decode assigned tier");
    assert_eq!(assigned, MessagesAssignedServiceTier::Batch);
    assert!(
        serde_json::from_value::<MessagesAssignedServiceTier>(json!("auto")).is_err(),
        "request-only preferences must not decode as assigned tiers"
    );
}

#[test]
fn direct_compaction_is_incomplete_and_replays_only_in_the_same_scope() {
    let source_scope = scoped_replay_domain("workspace-a");
    let response = decode_response(
        &compaction_response_body("Keep the verified decisions."),
        &source_scope,
        &model(),
    )
    .expect("decode direct compaction");

    assert_eq!(
        response.termination(),
        &LanguageTermination::Incomplete(LanguageIncompleteReason::Other("compaction".to_string()))
    );
    let native = response
        .content()
        .iter()
        .find_map(|part| match part {
            ContentPart::ProviderOpaque(item) if item.data()["type"] == "compaction" => Some(item),
            _ => None,
        })
        .expect("retained compaction block");
    assert_eq!(native.data()["content"], "Keep the verified decisions.");
    assert_eq!(
        native.data()["encrypted_content"],
        "encrypted-compaction-state"
    );
    assert_eq!(response.usage().input_tokens, UsageValue::Known(162));
    assert_eq!(
        response.usage().no_cache_input_tokens(),
        UsageValue::Known(150)
    );
    assert_eq!(response.usage().output_tokens, UsageValue::Known(6));
    assert_eq!(response.usage().total_tokens, UsageValue::Known(168));
    assert_eq!(response.usage().reasoning_tokens, UsageValue::Known(0));
    assert_eq!(response.usage().cache_read_tokens, UsageValue::Known(5));
    assert_eq!(response.usage().cache_write_tokens, UsageValue::Known(7));

    let history = response
        .project_assistant_history()
        .into_message()
        .expect("compaction projects to assistant history");
    let mut continuation = LanguageRequest::new(vec![history, Message::user("Continue")]);
    continuation.generation.max_output_tokens = Some(2_048);
    let encoded = encode_request_for_scope(
        &source_scope,
        &model(),
        &continuation,
        &MessagesRequestOptions::default(),
    )
    .expect("replay compaction in the source scope");
    assert_eq!(
        encoded["messages"][0]["content"][0],
        json!({
            "type": "compaction",
            "content": "Keep the verified decisions.",
            "encrypted_content": "encrypted-compaction-state"
        })
    );

    let foreign_scope = scoped_replay_domain("workspace-b");
    assert!(matches!(
        encode_request_for_scope(
            &foreign_scope,
            &model(),
            &continuation,
            &MessagesRequestOptions::default(),
        ),
        Err(MessagesCodecError::Unsupported { .. })
    ));
}

#[test]
fn streamed_signed_compaction_replays_at_the_start_of_its_source_conversation() {
    let source_scope = scoped_replay_domain("workspace-a");
    let raw = json!({
        "type": "compaction", "content": "verified summary", "signature": "summary-signature"
    });
    let direct = decode_response(
        &response_with_content(json!([raw]), "compaction"),
        &source_scope,
        &model(),
    )
    .unwrap();
    let mut decoder = MessagesStreamDecoder::new(source_scope.clone(), model());
    let events = [
        json!({"type": "message_start", "message": {
            "type": "message", "role": "assistant", "model": model().as_str(),
            "id": "msg_native_tools", "content": []
        }}),
        json!({"type": "content_block_start", "index": 0, "content_block": raw}),
        json!({"type": "content_block_stop", "index": 0}),
        json!({"type": "message_delta", "delta": {"stop_reason": "compaction"}}),
        json!({"type": "message_stop"}),
    ]
    .iter()
    .flat_map(|frame| decoder.decode(&frame.to_string()).unwrap())
    .collect::<Vec<_>>();
    let terminal_count = events
        .iter()
        .filter(|event| matches!(event, LanguageStreamEvent::Terminal(_)))
        .count();
    assert_eq!(terminal_count, 1);
    let Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response })) = events.last()
    else {
        panic!("completed compaction response expected");
    };
    assert_eq!(response.content(), direct.content());
    assert!(decoder.finish().unwrap().is_empty());
    assert!(!format!("{:?}", response.content()[0]).contains("summary-signature"));
    let lead = response.project_assistant_history().into_message().unwrap();
    let mut continuation =
        LanguageRequest::new(vec![lead, Message::user("continue")]).with_max_output_tokens(64);
    let options = MessagesRequestOptions::default();
    let encoded =
        encode_request_for_scope(&source_scope, &model(), &continuation, &options).unwrap();
    assert_eq!(encoded["messages"][0]["content"][0], raw);
    assert!(
        encode_request_for_scope(
            &scoped_replay_domain("workspace-b"),
            &model(),
            &continuation,
            &options,
        )
        .is_err()
    );
    continuation.messages.swap(0, 1);
    assert!(matches!(
        encode_request_for_scope(&source_scope, &model(), &continuation, &options),
        Err(MessagesCodecError::InvalidOption {
            field: "compaction",
            ..
        })
    ));
}

#[test]
fn null_compaction_state_round_trips_only_in_the_same_scope() {
    let source_scope = scoped_replay_domain("workspace-a");
    let body = serde_json::to_vec(&json!({
        "id": "msg_failed_compaction",
        "type": "message",
        "role": "assistant",
        "model": "claude-fable-5",
        "content": [{"type": "compaction", "content": null, "encrypted_content": null}],
        "stop_reason": "compaction",
        "stop_sequence": null,
        "usage": {"input_tokens": 120, "output_tokens": 0}
    }))
    .expect("serialize failed compaction fixture");
    let response = decode_response(&body, &source_scope, &model())
        .expect("failed compaction remains an inspectable incomplete response");
    assert_eq!(
        response.termination(),
        &LanguageTermination::Incomplete(LanguageIncompleteReason::Other("compaction".to_string()))
    );
    let native = response
        .content()
        .iter()
        .find_map(|part| match part {
            ContentPart::ProviderOpaque(item) if item.data()["type"] == "compaction" => Some(item),
            _ => None,
        })
        .expect("null compaction block is retained");
    assert!(native.data()["content"].is_null());

    let history = response
        .project_assistant_history()
        .into_message()
        .expect("native failure remains inspectable in history projection");
    let mut continuation = LanguageRequest::new(vec![history, Message::user("Continue")]);
    continuation.generation.max_output_tokens = Some(2_048);
    let encoded = encode_request_for_scope(
        &source_scope,
        &model(),
        &continuation,
        &MessagesRequestOptions::default(),
    )
    .expect("replay null compaction state in the source scope");
    assert_eq!(
        encoded["messages"][0]["content"][0],
        json!({"type": "compaction", "content": null, "encrypted_content": null})
    );

    assert!(matches!(
        encode_request_for_scope(
            &scoped_replay_domain("workspace-b"),
            &model(),
            &continuation,
            &MessagesRequestOptions::default(),
        ),
        Err(MessagesCodecError::Unsupported { .. })
    ));
}

#[test]
fn streamed_compaction_delta_matches_direct_and_keeps_terminal_lifecycle_strict() {
    let source_scope = scoped_replay_domain("workspace-a");
    let direct = decode_response(
        &compaction_response_body("Keep the verified decisions."),
        &source_scope,
        &model(),
    )
    .expect("decode direct compaction");
    let mut decoder = MessagesStreamDecoder::new(source_scope, model());
    let frames = [
        json!({
            "type": "message_start",
            "message": {
                "id": "msg_compaction",
                "type": "message",
                "role": "assistant",
                "model": "claude-fable-5",
                "usage": {"input_tokens": 120}
            }
        }),
        json!({
            "type": "content_block_start",
            "index": 0,
            "content_block": {
                "type": "compaction",
                "content": null,
                "encrypted_content": null
            }
        }),
        json!({
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "compaction_delta"}
        }),
        json!({
            "type": "content_block_delta",
            "index": 0,
            "delta": {
                "type": "compaction_delta",
                "content": null,
                "encrypted_content": null
            }
        }),
        json!({
            "type": "content_block_delta",
            "index": 0,
            "delta": {
                "type": "compaction_delta",
                "content": "Keep the verified ",
                "encrypted_content": "superseded-encrypted-state"
            }
        }),
        json!({
            "type": "content_block_delta",
            "index": 0,
            "delta": {
                "type": "compaction_delta",
                "content": "decisions.",
                "encrypted_content": "encrypted-compaction-state"
            }
        }),
        json!({"type": "content_block_stop", "index": 0}),
        json!({
            "type": "message_delta",
            "delta": {"stop_reason": "compaction", "stop_sequence": null},
            "usage": {
                "input_tokens": 120,
                "output_tokens": 4,
                "cache_read_input_tokens": 0,
                "cache_creation_input_tokens": 0,
                "output_tokens_details": {"thinking_tokens": 0},
                "iterations": [
                    {
                        "type": "compaction",
                        "input_tokens": 30,
                        "output_tokens": 2,
                        "cache_read_input_tokens": 5,
                        "cache_creation_input_tokens": 7
                    },
                    {"type": "message", "input_tokens": 120, "output_tokens": 4}
                ]
            }
        }),
        json!({"type": "message_stop"}),
    ];
    let mut events = Vec::new();
    for frame in frames {
        events.extend(
            decoder
                .decode(&frame.to_string())
                .expect("decode compaction frame"),
        );
    }

    let opaque_events = events
        .iter()
        .filter_map(|event| match event {
            LanguageStreamEvent::ProviderOpaque(item) if item.data()["type"] == "compaction" => {
                Some(item)
            }
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(opaque_events.len(), 1, "compaction closes exactly once");
    assert_eq!(
        opaque_events[0].data()["content"],
        "Keep the verified decisions."
    );
    assert_eq!(
        opaque_events[0].data()["encrypted_content"],
        "encrypted-compaction-state"
    );

    let terminal = events
        .iter()
        .find_map(|event| match event {
            LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }) => Some(response),
            _ => None,
        })
        .expect("completed stream terminal");
    assert_eq!(terminal.termination(), direct.termination());
    assert_eq!(terminal.usage(), direct.usage());
    let terminal_compaction = terminal
        .content()
        .iter()
        .find_map(|part| match part {
            ContentPart::ProviderOpaque(item) if item.data()["type"] == "compaction" => Some(item),
            _ => None,
        })
        .expect("terminal retained compaction block");
    assert_eq!(terminal_compaction, opaque_events[0]);
    let direct_compaction = direct
        .content()
        .iter()
        .find_map(|part| match part {
            ContentPart::ProviderOpaque(item) if item.data()["type"] == "compaction" => Some(item),
            _ => None,
        })
        .expect("direct response retained compaction block");
    assert_eq!(terminal_compaction, direct_compaction);

    let duplicate_terminal = decoder
        .decode(&json!({"type": "message_stop"}).to_string())
        .expect_err("duplicate terminal frame must fail");
    assert_eq!(duplicate_terminal.kind(), ErrorKind::Protocol);
    let event_after_terminal = decoder
        .decode(&json!({"type": "ping"}).to_string())
        .expect_err("event after terminal must fail");
    assert_eq!(event_after_terminal.kind(), ErrorKind::Protocol);
    assert!(decoder.finish().expect("finish after terminal").is_empty());
    assert_eq!(
        decoder
            .finish()
            .expect_err("duplicate finish must fail")
            .kind(),
        ErrorKind::Protocol
    );

    let mut eof = MessagesStreamDecoder::new(scoped_replay_domain("workspace-a"), model());
    eof.decode(
        &json!({
            "type": "message_start",
            "message": {
                "id": "msg_compaction_eof",
                "type": "message",
                "role": "assistant",
                "model": "claude-fable-5",
                "usage": {"input_tokens": 120}
            }
        })
        .to_string(),
    )
    .expect("decode message start");
    eof.decode(
        &json!({
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "compaction", "content": null}
        })
        .to_string(),
    )
    .expect("decode compaction start");
    assert_eq!(
        eof.finish()
            .expect_err("EOF before message_stop must fail")
            .kind(),
        ErrorKind::UnexpectedEof
    );
}

#[test]
fn streamed_null_encrypted_compaction_state_clears_and_replays_in_scope() {
    let source_scope = scoped_replay_domain("workspace-a");
    let mut decoder = MessagesStreamDecoder::new(source_scope.clone(), model());
    let frames = [
        json!({
            "type": "message_start",
            "message": {
                "id": "msg_null_encrypted_compaction",
                "type": "message",
                "role": "assistant",
                "model": "claude-fable-5",
                "usage": {"input_tokens": 120}
            }
        }),
        json!({
            "type": "content_block_start",
            "index": 0,
            "content_block": {
                "type": "compaction",
                "content": null,
                "encrypted_content": null
            }
        }),
        json!({
            "type": "content_block_delta",
            "index": 0,
            "delta": {
                "type": "compaction_delta",
                "encrypted_content": "superseded-encrypted-state"
            }
        }),
        json!({
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "compaction_delta", "encrypted_content": null}
        }),
        json!({"type": "content_block_stop", "index": 0}),
        json!({
            "type": "message_delta",
            "delta": {"stop_reason": "compaction", "stop_sequence": null},
            "usage": {"output_tokens": 0}
        }),
        json!({"type": "message_stop"}),
    ];

    let mut events = Vec::new();
    for frame in frames {
        events.extend(decoder.decode(&frame.to_string()).expect("decode frame"));
    }
    let terminal = events
        .iter()
        .find_map(|event| match event {
            LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }) => Some(response),
            _ => None,
        })
        .expect("completed stream terminal");
    let native = terminal
        .content()
        .iter()
        .find_map(|part| match part {
            ContentPart::ProviderOpaque(item) if item.data()["type"] == "compaction" => Some(item),
            _ => None,
        })
        .expect("retained compaction block");
    assert!(native.data()["content"].is_null());
    assert!(native.data()["encrypted_content"].is_null());

    let history = terminal
        .project_assistant_history()
        .into_message()
        .expect("project compaction history");
    let mut continuation = LanguageRequest::new(vec![history, Message::user("Continue")]);
    continuation.generation.max_output_tokens = Some(2_048);
    encode_request_for_scope(
        &source_scope,
        &model(),
        &continuation,
        &MessagesRequestOptions::default(),
    )
    .expect("replay streamed null compaction state in source scope");
    assert!(matches!(
        encode_request_for_scope(
            &scoped_replay_domain("workspace-b"),
            &model(),
            &continuation,
            &MessagesRequestOptions::default(),
        ),
        Err(MessagesCodecError::Unsupported { .. })
    ));
}

#[test]
fn streamed_compaction_content_is_bounded_before_native_retention() {
    let mut decoder = MessagesStreamDecoder::new(scoped_replay_domain("workspace-a"), model());
    decoder
        .decode(
            &json!({
                "type": "message_start",
                "message": {
                    "id": "msg_compaction_bounded",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-fable-5",
                    "usage": {}
                }
            })
            .to_string(),
        )
        .expect("decode message start");
    decoder
        .decode(
            &json!({
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "compaction", "content": null}
            })
            .to_string(),
        )
        .expect("decode compaction start");

    let oversized = json!({
        "type": "content_block_delta",
        "index": 0,
        "delta": {
            "type": "compaction_delta",
            "content": "x".repeat(siumai_core::DEFAULT_OPAQUE_ITEM_LIMIT + 1)
        }
    })
    .to_string();
    assert_eq!(
        decoder
            .decode(&oversized)
            .expect_err("oversized compaction delta must fail")
            .kind(),
        ErrorKind::Protocol
    );
}

#[test]
fn streamed_refusal_clears_provisional_content_from_terminal_response() {
    let mut decoder = MessagesStreamDecoder::new(scope(), model());
    let frames = [
        json!({
            "type": "message_start",
            "message": {
                "id": "msg_stream_refusal",
                "type": "message",
                "role": "assistant",
                "model": "claude-fable-5",
                "usage": {"input_tokens": 10}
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
            "delta": {"type": "text_delta", "text": "provisional text"}
        }),
        json!({"type": "content_block_stop", "index": 0}),
        json!({
            "type": "message_delta",
            "delta": {
                "stop_reason": "refusal",
                "stop_sequence": null,
                "stop_details": {"type": "refusal", "explanation": "blocked"}
            },
            "usage": {
                "output_tokens": 5,
                "output_tokens_details": {"thinking_tokens": 2}
            }
        }),
        json!({"type": "message_stop"}),
    ];

    let mut events = Vec::new();
    for frame in frames {
        events.extend(decoder.decode(&frame.to_string()).expect("decode frame"));
    }

    assert!(events.iter().any(|event| matches!(
        event,
        LanguageStreamEvent::Refusal { reason: Some(reason) } if reason == "blocked"
    )));
    let terminal = events
        .iter()
        .find_map(|event| match event {
            LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }) => Some(response),
            _ => None,
        })
        .expect("completed terminal");
    assert_eq!(
        terminal.termination(),
        &LanguageTermination::Completed(LanguageCompletionReason::Refusal)
    );
    assert!(matches!(
        terminal.content(),
        [ContentPart::Refusal { reason: Some(reason) }] if reason == "blocked"
    ));
    assert_eq!(terminal.usage().reasoning_tokens, UsageValue::Known(2));
}

#[test]
fn streamed_fallback_updates_served_model_and_keeps_iteration_metadata() {
    let mut decoder = MessagesStreamDecoder::new(scope(), model());
    let frames = [
        json!({
            "type": "message_start",
            "message": {
                "id": "msg_stream_fallback",
                "type": "message",
                "role": "assistant",
                "model": "claude-fable-5",
                "usage": {"input_tokens": 408}
            }
        }),
        json!({
            "type": "content_block_start",
            "index": 0,
            "content_block": {
                "type": "fallback",
                "from": {"model": "claude-fable-5"},
                "to": {"model": "claude-opus-5"}
            }
        }),
        json!({"type": "content_block_stop", "index": 0}),
        json!({
            "type": "content_block_start",
            "index": 1,
            "content_block": {"type": "text", "text": ""}
        }),
        json!({
            "type": "content_block_delta",
            "index": 1,
            "delta": {"type": "text_delta", "text": "served"}
        }),
        json!({"type": "content_block_stop", "index": 1}),
        json!({
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": null},
            "usage": {
                "input_tokens": 412,
                "output_tokens": 264,
                "speed": "standard",
                "inference_geo": "global",
                "iterations": [
                    {"type": "message", "model": "claude-fable-5", "input_tokens": 408, "output_tokens": 0},
                    {"type": "fallback_message", "model": "claude-opus-5", "input_tokens": 412, "output_tokens": 264}
                ]
            }
        }),
        json!({"type": "message_stop"}),
    ];

    let mut events = Vec::new();
    for frame in frames {
        events.extend(decoder.decode(&frame.to_string()).expect("decode frame"));
    }
    let terminal = events
        .iter()
        .find_map(|event| match event {
            LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }) => Some(response),
            _ => None,
        })
        .expect("completed terminal");
    assert_eq!(terminal.model().map(ModelId::as_str), Some("claude-opus-5"));
    assert_eq!(terminal.usage().input_tokens, UsageValue::Known(412));
    assert_eq!(terminal.usage().output_tokens, UsageValue::Known(264));
    assert_eq!(terminal.usage().total_tokens, UsageValue::Known(676));
    assert!(terminal.content().iter().any(|part| matches!(
        part,
        ContentPart::ProviderOpaque(item) if item.data()["type"] == "fallback"
    )));
    let metadata = terminal
        .provider_metadata()
        .get(PROTOCOL_ID)
        .and_then(serde_json::Value::as_object)
        .expect("Anthropic response metadata");
    assert_eq!(metadata["iterations"][1]["type"], "fallback_message");
    assert_eq!(metadata["usage"]["speed"], "standard");
    assert_eq!(metadata["usage"]["inference_geo"], "global");
}

#[test]
fn iteration_aggregation_keeps_missing_executor_fields_unknown() {
    let wire = serde_json::from_value(json!({
        "input_tokens": 100,
        "iterations": [
            {"type": "compaction", "input_tokens": 10, "output_tokens": 2},
            {"type": "message", "output_tokens": 0},
            {"type": "advisor_message", "input_tokens": 1, "output_tokens": 5, "cache_read_input_tokens": 3}
        ]
    })).expect("decode usage wire");
    let usage = super::response::decode_usage(&wire);
    assert_eq!(usage.input_tokens, UsageValue::Unknown);
    assert_eq!(usage.output_tokens, UsageValue::Known(2));
    assert_eq!(usage.cache_read_tokens, UsageValue::Unknown);
    assert_eq!(usage.cache_write_tokens, UsageValue::Unknown);
    assert_eq!(usage.total_tokens, UsageValue::Unknown);
}

#[test]
fn iteration_cache_creation_ttl_breakdowns_keep_unknown_counts_and_wire_evidence() {
    for (breakdown, explicit, writes, input, total) in [
        (
            json!({"ephemeral_5m_input_tokens": 3, "ephemeral_1h_input_tokens": 5}),
            None,
            Some(8),
            Some(18),
            Some(20),
        ),
        (
            json!({"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0}),
            None,
            Some(0),
            Some(10),
            Some(12),
        ),
        (
            json!({"ephemeral_5m_input_tokens": 3}),
            None,
            None,
            None,
            None,
        ),
        (
            json!({"ephemeral_5m_input_tokens": 3, "ephemeral_1h_input_tokens": 5, "ephemeral_24h_input_tokens": 11}),
            None,
            None,
            None,
            None,
        ),
        (
            json!({"ephemeral_5m_input_tokens": 3, "ephemeral_1h_input_tokens": "unquantified"}),
            None,
            None,
            None,
            None,
        ),
        (
            json!({"ephemeral_5m_input_tokens": u64::MAX, "ephemeral_1h_input_tokens": 1}),
            None,
            None,
            None,
            None,
        ),
        (
            json!({"ephemeral_24h_input_tokens": 11}),
            Some(11),
            Some(11),
            Some(21),
            Some(23),
        ),
        (json!({}), None, None, Some(10), Some(12)),
    ] {
        let wire = serde_json::from_value(json!({
            "input_tokens": 10,
            "output_tokens": 2,
            "iterations": [{"type": "message", "input_tokens": 10, "output_tokens": 2,
                "cache_creation_input_tokens": explicit, "cache_creation": breakdown}]
        }))
        .unwrap();
        let usage = super::response::decode_usage(&wire);
        assert_eq!(usage.cache_write_tokens, UsageValue::from(writes));
        assert_eq!(usage.input_tokens, UsageValue::from(input));
        assert_eq!(usage.total_tokens, UsageValue::from(total));
        assert_eq!(
            usage.provider[PROTOCOL_ID]["iterations"][0]["cache_creation"],
            breakdown
        );
    }
}

#[test]
fn streamed_fallback_attributes_only_its_own_cache_usage() {
    for (fallback_read, terminal_read, expected_read, input) in [
        (Some(0), None, Some(0), 412),
        (None, None, None, 412),
        (Some(0), Some(2), Some(2), 414),
    ] {
        let mut decoder = MessagesStreamDecoder::new(scope(), model());
        let start = json!({"type": "message_start", "message": {
            "id": "msg_fallback_cache", "type": "message", "role": "assistant", "model": model().as_str(),
            "usage": {"input_tokens": 408, "cache_read_input_tokens": 7, "cache_creation_input_tokens": 9}
        }});
        let mut delta = json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {
            "input_tokens": 412,
            "output_tokens": 264,
            "iterations": [
                {"type": "message", "input_tokens": 408, "cache_read_input_tokens": 7, "cache_creation_input_tokens": 9},
                {"type": "fallback_message", "input_tokens": 412, "output_tokens": 264, "cache_read_input_tokens": fallback_read}
            ]
        }});
        if let Some(read) = terminal_read {
            delta["usage"]["cache_read_input_tokens"] = json!(read);
        }
        decoder.decode(&start.to_string()).unwrap();
        decoder.decode(&delta.to_string()).unwrap();
        let events = decoder.decode(r#"{"type":"message_stop"}"#).unwrap();
        let Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response })) =
            events.last()
        else {
            panic!("expected completed fallback response");
        };
        let usage = response.usage();
        assert_eq!(usage.cache_read_tokens, UsageValue::from(expected_read));
        assert_eq!(usage.cache_write_tokens, UsageValue::Unknown);
        assert_eq!(usage.input_tokens, UsageValue::Known(input));
        assert_eq!(usage.total_tokens, UsageValue::Known(input + 264));
        assert!(
            usage.provider[PROTOCOL_ID]
                .get("cache_creation_input_tokens")
                .is_none()
        );
    }
}

#[test]
fn truncated_tool_json_is_resolved_by_the_message_stop_reason() {
    let assert_invalid_json = |error: siumai_core::Error| {
        assert_eq!(error.kind(), ErrorKind::Protocol);
        assert!(matches!(
            error
                .sensitive_source()
                .and_then(|source| source.expose().downcast_ref::<MessagesCodecError>()),
            Some(MessagesCodecError::ProtocolViolation {
                reason: "streamed tool input was not valid JSON"
            })
        ));
    };
    for (partial_json, stop_reason, truncated) in [
        (r#"{"city":"Os"#, "max_tokens", true),
        (r#"{"city":"Os"#, "end_turn", true),
        (r#"{"city":"Os"#, "tool_use", true),
        (r#"{"city":]"#, "max_tokens", false),
    ] {
        let mut decoder = MessagesStreamDecoder::new(scope(), model());
        for frame in [
            json!({"type":"message_start", "message":{"id":"msg_truncated", "type":"message", "role":"assistant", "model":model().as_str(), "usage":{"input_tokens":7}}}),
            json!({"type":"content_block_start", "index":0, "content_block":{"type":"text", "text":"Before the tool call"}}),
            json!({"type":"content_block_stop", "index":0}),
            json!({"type":"content_block_start", "index":1, "content_block":{"type":"tool_use", "id":"toolu_truncated", "name":"lookup", "input":{}}}),
            json!({"type":"content_block_delta", "index":1, "delta":{"type":"input_json_delta", "partial_json":partial_json}}),
        ] {
            decoder.decode(&frame.to_string()).unwrap();
        }
        let block_stop = decoder.decode(r#"{"type":"content_block_stop","index":1}"#);
        if !truncated {
            assert_invalid_json(block_stop.unwrap_err());
            continue;
        }
        assert!(block_stop.unwrap().is_empty());
        let delta = json!({"type":"message_delta", "delta":{"stop_reason":stop_reason}, "usage":{"output_tokens": 13}});
        decoder.decode(&delta.to_string()).unwrap();
        let terminal = decoder.decode(r#"{"type":"message_stop"}"#);
        if stop_reason == "max_tokens" {
            let events = terminal.unwrap();
            let Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response })) =
                events.last()
            else {
                panic!("expected incomplete response");
            };
            assert_eq!(
                response.termination(),
                &LanguageTermination::Incomplete(LanguageIncompleteReason::MaxOutputTokens)
            );
            assert_eq!(response.content().len(), 2);
            assert_eq!(
                response.content()[0],
                ContentPart::text("Before the tool call")
            );
            let ContentPart::ProviderOpaque(truncated) = &response.content()[1] else {
                panic!("expected bounded truncated tool call opaque marker");
            };
            assert_eq!(truncated.kind(), super::OPAQUE_TRUNCATED_TOOL_CALL_KIND);
            assert_eq!(
                super::decode_truncated_tool_call(truncated),
                Some(siumai_core::PartialLanguageOutputPart::TruncatedToolCall {
                    call_id: Some("toolu_truncated".to_string()),
                    name: "lookup".to_string(),
                    raw_arguments: r#"{"city":"Os"#.to_string(),
                })
            );
            assert!(
                response
                    .warnings()
                    .iter()
                    .any(|warning| *warning.kind() == siumai_core::WarningKind::PartialResult)
            );
            assert_eq!(response.usage().input_tokens, UsageValue::Known(7));
            assert_eq!(response.usage().output_tokens, UsageValue::Known(13));
            assert_eq!(response.usage().total_tokens, UsageValue::Known(20));
        } else {
            assert_invalid_json(terminal.unwrap_err());
        }
    }
}

#[test]
fn unclosed_client_tool_use_at_max_tokens_finalizes_or_retains_truncated_marker() {
    // Recorded Anthropic behavior: max_tokens can end a stream inside a tool_use block
    // without emitting content_block_stop.
    for (partial_json, expect_call) in [("", true), (r#"{"city":"Os"#, false)] {
        let mut decoder = MessagesStreamDecoder::new(scope(), model());
        for frame in [
            json!({"type":"message_start", "message":{"id":"msg_unclosed", "type":"message", "role":"assistant", "model":model().as_str(), "usage":{"input_tokens":10}}}),
            json!({"type":"content_block_start", "index":0, "content_block":{"type":"tool_use", "id":"toolu_1", "name":"final_result", "input":{}}}),
            json!({"type":"content_block_delta", "index":0, "delta":{"type":"input_json_delta", "partial_json":partial_json}}),
            json!({"type":"message_delta", "delta":{"stop_reason":"max_tokens"}, "usage":{"output_tokens":40}}),
        ] {
            decoder.decode(&frame.to_string()).unwrap();
        }
        let events = decoder.decode(r#"{"type":"message_stop"}"#).unwrap();
        let Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response })) =
            events.last()
        else {
            panic!("expected completed terminal response");
        };
        assert_eq!(
            response.termination(),
            &LanguageTermination::Incomplete(LanguageIncompleteReason::MaxOutputTokens)
        );
        if expect_call {
            assert!(events.iter().any(|event| matches!(
                event,
                LanguageStreamEvent::ToolCall(call)
                    if call.id() == "toolu_1"
                        && call.name() == "final_result"
                        && call.arguments() == &json!({})
            )));
            assert!(matches!(
                response.content(),
                [ContentPart::ToolCall(call)] if call.id() == "toolu_1" && call.arguments() == &json!({})
            ));
        } else {
            assert_eq!(response.content().len(), 1);
            let ContentPart::ProviderOpaque(truncated) = &response.content()[0] else {
                panic!("expected bounded truncated tool call opaque marker");
            };
            assert_eq!(
                super::decode_truncated_tool_call(truncated),
                Some(siumai_core::PartialLanguageOutputPart::TruncatedToolCall {
                    call_id: Some("toolu_1".to_string()),
                    name: "final_result".to_string(),
                    raw_arguments: r#"{"city":"Os"#.to_string(),
                })
            );
            assert!(
                response
                    .warnings()
                    .iter()
                    .any(|warning| *warning.kind() == siumai_core::WarningKind::PartialResult)
            );
        }
    }

    // Non-max_tokens stop_reason must still reject unclosed blocks.
    let mut decoder = MessagesStreamDecoder::new(scope(), model());
    for frame in [
        json!({"type":"message_start", "message":{"id":"msg_err", "type":"message", "role":"assistant", "model":model().as_str(), "usage":{"input_tokens":5}}}),
        json!({"type":"content_block_start", "index":0, "content_block":{"type":"tool_use", "id":"toolu_2", "name":"lookup", "input":{}}}),
        json!({"type":"message_delta", "delta":{"stop_reason":"tool_use"}, "usage":{"output_tokens":5}}),
    ] {
        decoder.decode(&frame.to_string()).unwrap();
    }
    assert_eq!(
        decoder
            .decode(r#"{"type":"message_stop"}"#)
            .unwrap_err()
            .kind(),
        ErrorKind::Protocol
    );

    // Real Anthropic SSE streams emit empty partial_json / thinking / text deltas;
    // they must be accepted without emitting spurious empty delta events.
    let mut decoder = MessagesStreamDecoder::new(scope(), model());
    for frame in [
        json!({"type":"message_start", "message":{"id":"msg_empty_deltas", "type":"message", "role":"assistant", "model":model().as_str(), "usage":{"input_tokens":5}}}),
        json!({"type":"content_block_start", "index":0, "content_block":{"type":"thinking", "thinking":"", "signature":""}}),
        json!({"type":"content_block_delta", "index":0, "delta":{"type":"thinking_delta", "thinking":""}}),
        json!({"type":"content_block_delta", "index":0, "delta":{"type":"thinking_delta", "thinking":"Plan"}}),
        json!({"type":"content_block_delta", "index":0, "delta":{"type":"signature_delta", "signature":"sig_123"}}),
        json!({"type":"content_block_stop", "index":0}),
        json!({"type":"content_block_start", "index":1, "content_block":{"type":"tool_use", "id":"toolu_3", "name":"lookup", "input":{}}}),
        json!({"type":"content_block_delta", "index":1, "delta":{"type":"input_json_delta", "partial_json":""}}),
        json!({"type":"content_block_delta", "index":1, "delta":{"type":"input_json_delta", "partial_json":"{\"city\":\"Tokyo\"}"}}),
        json!({"type":"content_block_stop", "index":1}),
        json!({"type":"message_delta", "delta":{"stop_reason":"tool_use"}, "usage":{"output_tokens":9}}),
    ] {
        let events = decoder.decode(&frame.to_string()).unwrap();
        assert!(!events.iter().any(|event| matches!(
            event,
            LanguageStreamEvent::TextDelta { delta, .. }
                | LanguageStreamEvent::ReasoningDelta { delta, .. }
                | LanguageStreamEvent::ToolInputDelta { delta, .. }
                if delta.is_empty()
        )));
    }
    let events = decoder.decode(r#"{"type":"message_stop"}"#).unwrap();
    let Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response })) = events.last()
    else {
        panic!("expected completed response after empty deltas");
    };
    assert!(response.content().iter().any(|part| matches!(
        part,
        ContentPart::ToolCall(call)
            if call.id() == "toolu_3" && call.arguments() == &json!({"city": "Tokyo"})
    )));
}

#[test]
fn json_type_errors_redact_private_values_from_the_entire_source_chain() {
    use std::error::Error;

    fn assert_redacted(error: &dyn Error) -> bool {
        let mut source = Some(error);
        let mut saw_serde_diagnostics = false;
        while let Some(error) = source {
            let diagnostic = format!("{error:?} {error}");
            assert!(!diagnostic.contains("PRIVATE_TOKEN_VALUE"));
            saw_serde_diagnostics |= diagnostic.contains("invalid JSON (Data,")
                && diagnostic.contains("line")
                && diagnostic.contains("column");
            source = error.source();
        }
        saw_serde_diagnostics
    }

    let message = json!({"id":"msg_invalid_usage", "type":"message", "role":"assistant", "model":model().as_str(),
        "usage":{"input_tokens":"PRIVATE_TOKEN_VALUE"}});
    let error = decode_response(message.to_string().as_bytes(), &scope(), &model()).unwrap_err();
    assert!(matches!(error, MessagesCodecError::JsonDecode(_)));
    assert!(assert_redacted(&error));

    let mut decoder = MessagesStreamDecoder::new(scope(), model());
    let frame = json!({"type":"message_start", "message":message});
    let error = decoder.decode(&frame.to_string()).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Protocol);
    assert!(!assert_redacted(&error));
    assert!(assert_redacted(error.sensitive_source().unwrap().expose()));
}

#[test]
fn advisor_iterations_do_not_duplicate_top_level_usage() {
    let body = serde_json::to_vec(&json!({
        "id": "msg_advisor_usage",
        "type": "message",
        "role": "assistant",
        "model": "claude-fable-5",
        "content": [{"type": "text", "text": "done"}],
        "stop_reason": "end_turn",
        "stop_sequence": null,
        "usage": {
            "input_tokens": 20,
            "output_tokens": 3,
            "iterations": [
                {"type": "advisor_message", "input_tokens": 7, "output_tokens": 2},
                {"type": "message", "input_tokens": 20, "output_tokens": 3}
            ]
        }
    }))
    .expect("serialize advisor usage fixture");

    let response = decode_response(&body, &scope(), &model()).expect("decode response");
    assert_eq!(response.usage().input_tokens, UsageValue::Known(20));
    assert_eq!(response.usage().output_tokens, UsageValue::Known(3));
    assert_eq!(response.usage().total_tokens, UsageValue::Known(23));
}

#[test]
fn malformed_stop_details_are_rejected() {
    let body = json!({
        "id": "msg_bad_stop_details",
        "type": "message",
        "role": "assistant",
        "model": "claude-fable-5",
        "content": [],
        "stop_reason": "end_turn",
        "stop_sequence": null,
        "stop_details": "not-an-object",
        "usage": {"input_tokens": 1, "output_tokens": 1}
    });
    let error = decode_response(
        &serde_json::to_vec(&body).expect("serialize fixture"),
        &scope(),
        &model(),
    )
    .expect_err("malformed stop details must fail");
    assert_eq!(error.error_kind(), ErrorKind::Protocol);
}

#[test]
fn signed_compaction_can_lead_a_user_turn_with_complete_scope() {
    let complete = scoped_replay_domain("workspace-a");
    let incomplete = scope();
    let raw = json!({"type": "compaction", "content": "summary", "signature": "signature"});
    let body = response_with_content(json!([raw]), "compaction");
    for (scope, allowed) in [(&complete, true), (&incomplete, false)] {
        let response = decode_response(&body, scope, &model()).unwrap();
        let summary = response.content()[0].clone();
        let user = Message::new(
            MessageRole::User,
            [summary.clone(), ContentPart::text("continue")],
        );
        let request =
            LanguageRequest::new(vec![Message::text(MessageRole::System, "preamble"), user])
                .with_max_output_tokens(64);
        let options = MessagesRequestOptions::default();
        let encoded = encode_request_for_scope(scope, &model(), &request, &options);
        if allowed {
            let encoded = encoded.unwrap();
            assert_eq!(encoded["messages"][0]["role"], "user");
            assert_eq!(encoded["messages"][0]["content"][0], raw);
            let misplaced = LanguageRequest::new(vec![Message::new(
                MessageRole::User,
                [ContentPart::text("earlier"), summary.clone()],
            )])
            .with_max_output_tokens(64);
            assert!(encode_request_for_scope(scope, &model(), &misplaced, &options).is_err());
            let thread = options.with_extra(std::collections::BTreeMap::from([(
                "thread".into(),
                json!({"type": "create"}),
            )]));
            assert!(matches!(
                encode_request_for_scope(scope, &model(), &request, &thread),
                Err(MessagesCodecError::InvalidOption {
                    field: "compaction",
                    ..
                })
            ));
        } else {
            assert!(matches!(
                encoded,
                Err(MessagesCodecError::Unsupported { .. })
            ));
        }
    }
    let response =
        decode_response(&compaction_response_body("threshold"), &complete, &model()).unwrap();
    let request = LanguageRequest::new(vec![Message::new(
        MessageRole::User,
        response.content().iter().cloned(),
    )])
    .with_max_output_tokens(64);
    assert!(matches!(
        encode_request_for_scope(
            &complete,
            &model(),
            &request,
            &MessagesRequestOptions::default()
        ),
        Err(MessagesCodecError::Unsupported { .. })
    ));
}

#[test]
fn streamed_signed_compaction_rejects_deltas_but_threshold_compaction_accumulates() {
    for signed in [true, false] {
        let mut decoder = MessagesStreamDecoder::new(scoped_replay_domain("workspace-a"), model());
        decoder.decode(&json!({"type": "message_start", "message": {
            "id": "msg_summary", "type": "message", "role": "assistant", "model": model().as_str(), "content": []
        }}).to_string()).unwrap();
        let mut block = json!({"type": "compaction", "content": "summary"});
        if signed {
            block["signature"] = json!("signature");
        }
        decoder
            .decode(
                &json!({"type": "content_block_start", "index": 0, "content_block": block})
                    .to_string(),
            )
            .unwrap();
        let delta = decoder.decode(r#"{"type":"content_block_delta","index":0,"delta":{"type":"compaction_delta","content":" continued"}}"#);
        if signed {
            assert_eq!(delta.unwrap_err().kind(), ErrorKind::Protocol);
        } else {
            assert!(delta.unwrap().is_empty());
            let stopped = decoder
                .decode(r#"{"type":"content_block_stop","index":0}"#)
                .unwrap();
            assert!(
                matches!(&stopped[..], [LanguageStreamEvent::ProviderOpaque(item)] if item.data()["content"] == "summary continued")
            );
        }
    }
}

#[test]
fn decode_usage_includes_cache_buckets_handles_partial_iterations_and_preserves_extra_cache_fields()
{
    let body = json!({
        "id": "msg_cache_totals",
        "type": "message",
        "role": "assistant",
        "model": model().as_str(),
        "content": [{"type": "text", "text": "ok"}],
        "stop_reason": "end_turn",
        "usage": {
            "input_tokens": 20,
            "cache_read_input_tokens": 100,
            "cache_creation_input_tokens": 5,
            "output_tokens": 10
        }
    });
    let decoded = decode_response(
        &serde_json::to_vec(&body).unwrap(),
        &scoped_replay_domain("workspace-a"),
        &model(),
    )
    .unwrap();
    assert_eq!(
        decoded.usage().no_cache_input_tokens(),
        UsageValue::Known(20)
    );
    assert_eq!(decoded.usage().input_tokens, UsageValue::Known(125));
    assert_eq!(decoded.usage().cache_read_tokens, UsageValue::Known(100));
    assert_eq!(decoded.usage().cache_write_tokens, UsageValue::Known(5));
    assert_eq!(decoded.usage().output_tokens, UsageValue::Known(10));
    assert_eq!(decoded.usage().total_tokens, UsageValue::Known(135));

    // Partial cache reporting across executor iterations must remain Unknown rather than inventing a total.
    let partial_body = json!({
        "id": "msg_partial_cache",
        "type": "message",
        "role": "assistant",
        "model": model().as_str(),
        "content": [{"type": "text", "text": "ok"}],
        "stop_reason": "end_turn",
        "usage": {
            "input_tokens": 21,
            "output_tokens": 5,
            "iterations": [
                {
                    "type": "compaction",
                    "input_tokens": 13,
                    "output_tokens": 2,
                    "cache_read_input_tokens": 7,
                    "cache_creation": {
                        "ephemeral_5m_input_tokens": 3,
                        "ephemeral_24h_input_tokens": 11
                    }
                },
                {
                    "type": "message",
                    "input_tokens": 21,
                    "output_tokens": 5
                }
            ]
        }
    });
    let partial = decode_response(
        &serde_json::to_vec(&partial_body).unwrap(),
        &scoped_replay_domain("workspace-a"),
        &model(),
    )
    .unwrap();
    assert_eq!(
        partial.usage().no_cache_input_tokens(),
        UsageValue::Known(34)
    );
    assert_eq!(partial.usage().cache_read_tokens, UsageValue::Unknown);
    assert_eq!(partial.usage().input_tokens, UsageValue::Unknown);
    assert_eq!(partial.usage().total_tokens, UsageValue::Unknown);
    assert_eq!(partial.usage().output_tokens, UsageValue::Known(7));
    assert_eq!(
        partial.usage().provider[PROTOCOL_ID]["iterations"][0]["cache_creation"]["ephemeral_24h_input_tokens"],
        json!(11)
    );

    // If a compaction iteration omits cache_read while the message iteration and top-level
    // usage report it, top-level usage cannot backfill compaction, so the total remains Unknown.
    let compaction_missing_body = json!({
        "id": "msg_compaction_missing_cache",
        "type": "message",
        "role": "assistant",
        "model": model().as_str(),
        "content": [{"type": "text", "text": "ok"}],
        "stop_reason": "end_turn",
        "usage": {
            "input_tokens": 21,
            "output_tokens": 5,
            "cache_read_input_tokens": 7,
            "iterations": [
                {"type": "compaction", "input_tokens": 13, "output_tokens": 2},
                {"type": "message", "input_tokens": 21, "output_tokens": 5, "cache_read_input_tokens": 7}
            ]
        }
    });
    let compaction_missing = decode_response(
        &serde_json::to_vec(&compaction_missing_body).unwrap(),
        &scoped_replay_domain("workspace-a"),
        &model(),
    )
    .unwrap();
    assert_eq!(
        compaction_missing.usage().cache_read_tokens,
        UsageValue::Unknown
    );
    assert_eq!(compaction_missing.usage().input_tokens, UsageValue::Unknown);
    assert_eq!(compaction_missing.usage().total_tokens, UsageValue::Unknown);

    // Overflowing input + cache sum preserves Unknown instead of wrapping.
    let overflow_body = json!({
        "id": "msg_overflow",
        "type": "message",
        "role": "assistant",
        "model": model().as_str(),
        "content": [{"type": "text", "text": "ok"}],
        "stop_reason": "end_turn",
        "usage": {
            "input_tokens": u64::MAX,
            "cache_read_input_tokens": 1,
            "output_tokens": 1
        }
    });
    let overflow = decode_response(
        &serde_json::to_vec(&overflow_body).unwrap(),
        &scoped_replay_domain("workspace-a"),
        &model(),
    )
    .unwrap();
    assert_eq!(
        overflow.usage().no_cache_input_tokens(),
        UsageValue::Known(u64::MAX)
    );
    assert_eq!(overflow.usage().input_tokens, UsageValue::Unknown);
    assert_eq!(overflow.usage().total_tokens, UsageValue::Unknown);
}

#[test]
fn text_citations_accept_null_and_reject_wrong_types() {
    for citations in [json!(null), json!([]), json!(false), json!({})] {
        let block = json!({"type":"text","text":"answer","citations":citations});
        let message = json!({"type":"message","role":"assistant","model":model().as_str(),"id":"msg_text","usage":{}});
        let mut body = message.clone();
        body["content"] = json!([block]);
        body["stop_reason"] = json!("end_turn");
        let response = decode_response(body.to_string().as_bytes(), &scope(), &model());
        let mut decoder = MessagesStreamDecoder::new(scope(), model());
        let frames = [
            json!({"type":"message_start","message":message}),
            json!({"type":"content_block_start","index":0,"content_block":block}),
            json!({"type":"content_block_delta","index":0,"delta":{"type":"citations_delta","citation":{"type":"char_location","document_index":0}}}),
            json!({"type":"content_block_stop","index":0}),
        ];
        let streamed = frames
            .iter()
            .map(|frame| decoder.decode(&frame.to_string()))
            .collect::<Result<Vec<_>, _>>();
        if citations.is_null() || citations.is_array() {
            assert_eq!(response.unwrap().content(), &[ContentPart::text("answer")]);
            assert!(
                streamed
                    .unwrap()
                    .iter()
                    .flatten()
                    .any(|e| matches!(e, LanguageStreamEvent::Citation(_)))
            );
        } else {
            assert!(response.is_err());
            assert_eq!(streamed.unwrap_err().kind(), ErrorKind::Protocol);
        }
    }
}

#[test]
fn schema_failure_never_releases_text_or_callable_tools_in_terminal_output() {
    let reason = "schema_enforcement_failed";
    let message = json!({"type":"message","role":"assistant","model":model().as_str(),"id":"msg_schema","usage":{"input_tokens":4}});
    let text = json!({"type":"text","text":"{","citations":null});
    let tool = json!({"type":"tool_use","id":"u1","name":"lookup","input":{}});
    let mut body = message.clone();
    body["content"] = json!([text, tool]);
    body["stop_reason"] = json!(reason);
    let buffered = decode_response(body.to_string().as_bytes(), &scope(), &model()).unwrap();
    for input in ["{}", "{"] {
        let mut decoder = MessagesStreamDecoder::new(scope(), model());
        let mut events = Vec::new();
        for frame in [
            json!({"type":"message_start","message":message}),
            json!({"type":"content_block_start","index":0,"content_block":text}),
            json!({"type":"content_block_stop","index":0}),
            json!({"type":"content_block_start","index":1,"content_block":tool}),
            json!({"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":input}}),
            json!({"type":"content_block_stop","index":1}),
            json!({"type":"message_delta","delta":{"stop_reason":reason,"stop_details":{"type":reason}}}),
            json!({"type":"message_stop"}),
        ] {
            events.extend(decoder.decode(&frame.to_string()).unwrap());
        }
        assert!(
            !events
                .iter()
                .any(|e| matches!(e, LanguageStreamEvent::ToolCall(_)))
        );
        let Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response })) =
            events.last()
        else {
            panic!("missing terminal")
        };
        for result in [&buffered, response.as_ref()] {
            assert_eq!(
                result.termination(),
                &LanguageTermination::Incomplete(LanguageIncompleteReason::Other(reason.into()))
            );
            assert!(result.content().is_empty());
            assert_eq!(result.usage().input_tokens, UsageValue::Known(4));
        }
    }
}

fn schema_failure_with_open_block(
    block: Value,
) -> Result<Vec<LanguageStreamEvent>, siumai_core::Error> {
    let mut decoder = MessagesStreamDecoder::new(scope(), model());
    let mut events = Vec::new();
    for frame in [
        json!({"type":"message_start","message":{"type":"message","role":"assistant","model":model().as_str(),"id":"msg_open","usage":{"input_tokens":4}}}),
        json!({"type":"content_block_start","index":0,"content_block":block}),
        json!({"type":"message_delta","delta":{"stop_reason":"schema_enforcement_failed"}}),
        json!({"type":"message_stop"}),
    ] {
        events.extend(decoder.decode(&frame.to_string())?);
    }
    Ok(events)
}

#[test]
fn schema_failure_rejects_unclosed_text() {
    assert_eq!(
        schema_failure_with_open_block(json!({"type":"text","text":"draft"}))
            .unwrap_err()
            .kind(),
        ErrorKind::Protocol
    );
}

#[test]
fn schema_failure_rejects_unclosed_unsigned_thinking() {
    assert_eq!(
        schema_failure_with_open_block(json!({"type":"thinking","thinking":"draft"}))
            .unwrap_err()
            .kind(),
        ErrorKind::Protocol
    );
}

#[test]
fn schema_failure_discards_unclosed_tool_input() {
    let events = schema_failure_with_open_block(
        json!({"type":"tool_use","id":"u1","name":"lookup","input":{}}),
    )
    .unwrap();
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, LanguageStreamEvent::ToolCall(_)))
    );
    assert!(
        matches!(events.last(),Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed{response})) if response.content().is_empty())
    );
}

#[test]
fn schema_failure_keeps_signed_thinking_in_both_decoders() {
    let thinking = json!({"type":"thinking","thinking":"plan","signature":"proof"});
    let reason = "schema_enforcement_failed";
    let buffered = decode_response(
        &response_with_content(json!([thinking]), reason),
        &scope(),
        &model(),
    )
    .unwrap();
    let mut decoder = MessagesStreamDecoder::new(scope(), model());
    for frame in [
        json!({"type":"message_start","message":{"type":"message","role":"assistant","model":model().as_str(),"id":"msg_signed","usage":{"input_tokens":4}}}),
        json!({"type":"content_block_start","index":0,"content_block":thinking}),
        json!({"type":"content_block_stop","index":0}),
        json!({"type":"message_delta","delta":{"stop_reason":reason}}),
    ] {
        decoder.decode(&frame.to_string()).unwrap();
    }
    let events = decoder.decode(r#"{"type":"message_stop"}"#).unwrap();
    let Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response })) = events.last()
    else {
        panic!("missing completion")
    };
    assert!(
        matches!(buffered.content(),[ContentPart::Reasoning{text},ContentPart::ProviderOpaque(item)] if text=="plan" && item.data()["signature"]=="proof")
    );
    assert_eq!(buffered.content(), response.content());
}

#[test]
fn code_execution_20260521_caller_and_mcp_tool_listing_decode_in_buffered_and_streaming() {
    use super::{AnthropicHostedToolBlockRef, AnthropicOpaqueContentExt};

    let tool_use = json!({
        "type": "tool_use",
        "id": "toolu_ce_20260521",
        "name": "query_db",
        "input": {"sql": "select 1"},
        "caller": {"type": "code_execution_20260521", "tool_id": "srvtoolu_99"}
    });
    let listing = json!({
        "type": "mcp_tool_listing",
        "mcp_server_name": "docs-server",
        "tools": [{"name": "read_doc"}]
    });

    let buffered = decode_response(
        &response_with_content(json!([listing, tool_use]), "tool_use"),
        &scope(),
        &model(),
    )
    .unwrap();
    assert!(matches!(
        &buffered.content()[0],
        ContentPart::ProviderOpaque(item)
            if matches!(
                item.anthropic_hosted_tool().unwrap(),
                Some(AnthropicHostedToolBlockRef::McpToolListing(listing))
                    if listing.mcp_server_name() == "docs-server" && listing.tools().len() == 1
            )
    ));
    assert!(matches!(
        &buffered.content()[1],
        ContentPart::ToolCall(call) if call.id() == "toolu_ce_20260521" && call.name() == "query_db"
    ));
    assert!(matches!(
        &buffered.content()[2],
        ContentPart::ProviderOpaque(item) if item.item_id() == Some("toolu_ce_20260521")
    ));

    // Missing tool_id on code_execution_20260521 must be rejected as protocol violation.
    let missing_tool_id = json!({
        "type": "tool_use",
        "id": "toolu_bad",
        "name": "query_db",
        "input": {},
        "caller": {"type": "code_execution_20260521"}
    });
    assert!(
        decode_response(
            &response_with_content(json!([missing_tool_id]), "tool_use"),
            &scope(),
            &model(),
        )
        .is_err()
    );

    // Streaming path must emit ContentPart::ToolCall for code_execution_20260521.
    let mut decoder = MessagesStreamDecoder::new(scope(), model());
    for frame in [
        json!({"type":"message_start","message":{"id":"msg_ce","type":"message","role":"assistant","model":model().as_str(),"usage":{"input_tokens":5}}}),
        json!({"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_ce_20260521","name":"query_db","input":{},"caller":{"type":"code_execution_20260521","tool_id":"srvtoolu_99"}}}),
        json!({"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{\"sql\":\"select 1\"}"}}),
        json!({"type":"content_block_stop","index":0}),
        json!({"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":7}}),
    ] {
        decoder.decode(&frame.to_string()).unwrap();
    }
    let events = decoder.decode(r#"{"type":"message_stop"}"#).unwrap();
    assert!(events.iter().any(|event| matches!(
        event,
        LanguageStreamEvent::ToolCall(call)
            if call.id() == "toolu_ce_20260521" && call.arguments() == &json!({"sql": "select 1"})
    )));
}

#[test]
fn lenient_mode_tolerates_unsigned_thinking_and_unknown_sse_events_while_strict_rejects() {
    use super::{MessagesDecodeMode, decode_response_with_mode};

    let unsigned_body = response_with_content(
        json!([
            {"type": "thinking", "thinking": "unsigned thoughts"},
            {"type": "text", "text": "hello"}
        ]),
        "end_turn",
    );
    assert!(decode_response(&unsigned_body, &scope(), &model()).is_err());
    let lenient = decode_response_with_mode(
        &unsigned_body,
        &scope(),
        &model(),
        MessagesDecodeMode::Lenient,
    )
    .unwrap();
    assert_eq!(
        lenient.content(),
        &[
            ContentPart::Reasoning {
                text: "unsigned thoughts".to_string()
            },
            ContentPart::text("hello")
        ]
    );

    // Strict streaming rejects unknown SSE event; lenient ignores it and accepts unsigned thinking.
    let mut strict_stream = MessagesStreamDecoder::new(scope(), model());
    strict_stream
        .decode(&json!({"type":"message_start","message":{"id":"msg_s","type":"message","role":"assistant","model":model().as_str(),"usage":{"input_tokens":1}}}).to_string())
        .unwrap();
    assert_eq!(
        strict_stream
            .decode(r#"{"type":"custom_proxy_keepalive","seq":1}"#)
            .unwrap_err()
            .kind(),
        ErrorKind::Unsupported
    );

    let mut lenient_stream =
        MessagesStreamDecoder::new(scope(), model()).with_decode_mode(MessagesDecodeMode::Lenient);
    for frame in [
        json!({"type":"message_start","message":{"id":"msg_l","type":"message","role":"assistant","model":model().as_str(),"usage":{"input_tokens":1}}}),
        json!({"type":"custom_proxy_keepalive","seq":1}),
        json!({"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}),
        json!({"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"plan"}}),
        json!({"type":"content_block_stop","index":0}),
        json!({"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":3}}),
    ] {
        lenient_stream.decode(&frame.to_string()).unwrap();
    }
    let events = lenient_stream.decode(r#"{"type":"message_stop"}"#).unwrap();
    let Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response })) = events.last()
    else {
        panic!("expected completion");
    };
    assert_eq!(
        response.content(),
        &[ContentPart::Reasoning {
            text: "plan".to_string()
        }]
    );
}
