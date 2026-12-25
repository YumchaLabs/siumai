use base64::Engine as _;
use serde_json::{Value, json};
use siumai_core::{
    ContentPart, ErrorKind, MediaData, Message, MessageRole, ReasoningEffort, ToolChoice,
    ToolOutcome,
};

use super::{
    CacheControl, CacheTtl, CustomToolConstraints, DecodedMessagesRequest,
    MAX_INBOUND_REQUEST_BYTES, MessagesRequestOptions, MessagesServiceTierPreference,
    ThinkingConfig, ThinkingDisplay, decode_messages_request, encode_request,
};

fn request(messages: Value) -> Value {
    json!({"model":"future:claude-test", "max_tokens":2048, "messages":messages})
}

fn user_content(content: Value) -> Value {
    request(json!([{"role":"user", "content":content}]))
}

fn decode(body: &Value) -> DecodedMessagesRequest {
    decode_messages_request(body.to_string().as_bytes()).unwrap()
}

fn assert_error(body: &Value, kind: ErrorKind) {
    let result = decode_messages_request(body.to_string().as_bytes()).unwrap_err();
    assert_eq!(result.kind(), kind, "{result}");
    let source = std::error::Error::source(&result);
    assert!(!format!("{result:?} {result} {source:?}").contains("PRIVATE_"));
    assert!(!serde_json::to_string(&result).unwrap().contains("PRIVATE_"));
}

#[test]
fn string_forms_decode_system_turns_and_generation_controls() {
    let result = decode(&json!({
        "model":"future:Claude-test", "max_tokens":u64::MAX, "stream":true,
        "system":"Answer concisely.",
        "messages":[{"role":"user","content":"Continue."}, {"role":"assistant","content":"Starting with"}],
        "temperature":0.3, "top_p":0.8, "stop_sequences":["\nEND"]
    }));
    assert_eq!(result.model.as_str(), "future:Claude-test");
    assert!(result.stream);
    assert_eq!(result.max_tokens, u64::MAX);
    assert_eq!(result.request.generation.max_output_tokens, Some(u64::MAX));
    assert_eq!(result.request.generation.stop_sequences, ["\nEND"]);
    assert_eq!(result.request.generation.temperature, Some(0.3));
    assert_eq!(result.request.generation.top_p, Some(0.8));
    assert_eq!(result.request.generation.reasoning, None);
    assert_eq!(
        result.request.messages,
        [
            Message::system("Answer concisely."),
            Message::user("Continue."),
            Message::assistant("Starting with")
        ]
    );
}

#[test]
fn system_block_order_and_cache_breakpoints_are_preserved() {
    let mut body = user_content(json!([{"type":"text", "text":"Question"}]));
    body["system"] = json!([
        {"type":"text","text":"First","cache_control":{"type":"ephemeral","ttl":"1h"}},
        {"type":"text","text":"Second","cache_control":{"type":"ephemeral"}},
        {"type":"text","text":"Third"}
    ]);
    let result = decode(&body);
    assert!(!result.stream);
    assert_eq!(result.request.messages.len(), 2);
    let system = &result.request.messages[0];
    assert_eq!(system.role(), MessageRole::System);
    for (part, (text, ttl)) in system.content().iter().zip([
        ("First", Some(CacheTtl::OneHour)),
        ("Second", Some(CacheTtl::FiveMinutes)),
        ("Third", None),
    ]) {
        assert_eq!(part.content(), &ContentPart::text(text));
        assert_eq!(
            part.annotations().decode::<CacheControl>().unwrap(),
            ttl.map(CacheControl::new)
        );
    }
    assert_eq!(system.content().len(), 3);
    assert_eq!(result.request.messages[1], Message::user("Question"));
}

#[test]
fn image_and_document_sources_project_to_ordered_media_and_text() {
    let result = decode(&user_content(json!([
        {"type":"text", "text":"Inspect these attachments."},
        {"type":"image", "source":{"type":"base64", "media_type":"image/png", "data":"iVBORw0KGgo="}},
        {"type":"image", "source":{"type":"url", "url":"https://example.test/image?token=PRIVATE_URL"}},
        {"type":"document", "title":"Report", "source":{"type":"base64", "media_type":"application/pdf", "data":"JVBERg=="}},
        {"type":"document", "source":{"type":"base64", "media_type":"text/plain", "data":"dGV4dA=="}},
        {"type":"document", "title":"Linked PDF", "source":{"type":"url", "url":"https://example.test/doc"}},
        {"type":"document", "source":{"type":"text", "media_type":"text/plain", "data":"Plain text"}}
    ])));
    let parts = result.request.messages[0].content();
    assert_eq!(
        parts[0].content(),
        &ContentPart::text("Inspect these attachments.")
    );
    assert_eq!(
        parts[1].content(),
        &ContentPart::image_bytes("image/png", &[137, 80, 78, 71, 13, 10, 26, 10][..])
    );
    let ContentPart::Media(image_url) = parts[2].content() else {
        panic!("expected linked image");
    };
    assert_eq!(image_url.media_type, "image/*");
    assert_eq!(
        image_url.data,
        MediaData::Url("https://example.test/image?token=PRIVATE_URL".into())
    );
    let ContentPart::Media(pdf) = parts[3].content() else {
        panic!("expected inline PDF");
    };
    assert_eq!(pdf.name.as_deref(), Some("Report"));
    assert_eq!(pdf.media_type, "application/pdf");
    assert_eq!(pdf.data, MediaData::Bytes(b"%PDF".as_slice().into()));
    assert_eq!(
        parts[4].content(),
        &ContentPart::file_bytes("text/plain", b"text".as_slice())
    );
    let ContentPart::Media(pdf_url) = parts[5].content() else {
        panic!("expected linked PDF");
    };
    assert_eq!(pdf_url.name.as_deref(), Some("Linked PDF"));
    assert_eq!(pdf_url.media_type, "application/pdf");
    assert_eq!(
        pdf_url.data,
        MediaData::Url("https://example.test/doc".into())
    );
    assert_eq!(parts[6].content(), &ContentPart::text("Plain text"));
    assert!(!format!("{result:?}").contains("PRIVATE_URL"));
}

#[test]
fn media_urls_reject_raw_controls_and_malformed_syntax() {
    for url in [
        "https://exam\tple.test/image.png",
        "https://example.test/im\nage.png",
        "https://example.test/image.png?q=\u{0085}",
        "https://example.test:70000/image.png",
        "https://[invalid]/image.png",
        "https://example.test/image%2Q.png",
        "https:///example.test/image.png",
    ] {
        assert_error(
            &user_content(json!([{
                "type":"image", "source":{"type":"url", "url":url}
            }])),
            ErrorKind::InvalidInput,
        );
    }
    let url = "HTTPS://[2001:db8::1]:443/file%20name.pdf?signature=a%2Bb%3D#view";
    let decoded = decode(&user_content(json!([{
        "type":"document", "source":{"type":"url", "url":url}
    }])));
    assert!(
        matches!(decoded.request.messages[0].content()[0].content(), ContentPart::Media(media)
        if matches!(&media.data, MediaData::Url(actual) if actual == url))
    );
}

#[test]
fn result_blocks_resolve_call_names_and_split_from_user_content() {
    let image = json!({"type":"image", "source":{"type":"base64", "media_type":"image/jpeg", "data":"/9j/"}});
    let failed = json!([{"type":"text", "text":"camera unavailable"}, image.clone()]);
    let success = json!([{"type":"text", "text":"image captured"}, image.clone()]);
    let result = decode(&request(json!([
        {"role":"user", "content":"Check the site."},
        {"role":"assistant", "content":[
            {"type":"tool_use", "id":"toolu_do", "name":"check", "input":{"location":"Oslo"}},
            {"type":"tool_use", "id":"toolu_camera", "name":"camera", "input":{}},
            {"type":"tool_use", "id":"toolu_backup", "name":"backup_camera", "input":{}}
        ]},
        {"role":"user", "content":[
            {"type":"tool_result", "tool_use_id":"toolu_camera", "content":failed, "is_error":true},
            {"type":"tool_result", "tool_use_id":"toolu_do", "content":"all clear"},
            {"type":"tool_result", "tool_use_id":"toolu_backup", "content":success},
            {"type":"text", "text":"Summarize."}, image
        ]}
    ])));
    result.request.validate().unwrap();
    let messages = &result.request.messages;
    assert_eq!(
        messages.iter().map(Message::role).collect::<Vec<_>>(),
        [
            MessageRole::User,
            MessageRole::Assistant,
            MessageRole::Tool,
            MessageRole::User
        ]
    );
    let ContentPart::ToolCall(call) = messages[1].content()[0].content() else {
        panic!("expected local call");
    };
    assert_eq!(call.id(), "toolu_do");
    assert_eq!(call.name(), "check");
    assert_eq!(call.arguments(), &json!({"location":"Oslo"}));

    let [camera, check, backup] = messages[2].content() else {
        panic!("expected three results");
    };
    let ContentPart::ToolResult(camera) = camera.content() else {
        panic!("expected camera result");
    };
    assert_eq!(
        (&*camera.call_id, &*camera.name),
        ("toolu_camera", "camera")
    );
    assert_eq!(
        camera.outcome,
        ToolOutcome::ExecutionFailed {
            message: "camera unavailable".into(),
            retryable: false,
            details: Some(failed),
        }
    );
    let ContentPart::ToolResult(check) = check.content() else {
        panic!("expected check result");
    };
    assert_eq!((&*check.call_id, &*check.name), ("toolu_do", "check"));
    assert_eq!(
        check.outcome,
        ToolOutcome::Success {
            value: json!("all clear")
        }
    );
    let ContentPart::ToolResult(backup) = backup.content() else {
        panic!("expected backup camera result");
    };
    assert_eq!(backup.name, "backup_camera");
    assert_eq!(backup.outcome, ToolOutcome::Success { value: success });
    assert_eq!(
        messages[3].content()[0].content(),
        &ContentPart::text("Summarize.")
    );
    assert_eq!(
        messages[3].content()[1].content(),
        &ContentPart::image_bytes("image/jpeg", &[255, 216, 255][..])
    );
}

#[test]
fn result_only_turns_accept_missing_content_and_reject_unmatched_or_repeated_results() {
    let call = json!({"type":"tool_use", "id":"toolu_1", "name":"lookup", "input":{}});
    let result = json!({"type":"tool_result", "tool_use_id":"toolu_1"});
    let body = request(json!([
        {"role":"assistant", "content":[call.clone()]},
        {"role":"user", "content":[result.clone()]}
    ]));
    let decoded = decode(&body);
    assert_eq!(decoded.request.messages.len(), 2);
    let tool_message = &decoded.request.messages[1];
    assert_eq!(tool_message.role(), MessageRole::Tool);
    let ContentPart::ToolResult(result_part) = tool_message.content()[0].content() else {
        panic!("expected tool result");
    };
    assert_eq!(
        result_part.outcome,
        ToolOutcome::Success { value: json!("") }
    );

    let mut repeated = body.clone();
    repeated["messages"][1]["content"]
        .as_array_mut()
        .unwrap()
        .push(result);
    assert_error(&repeated, ErrorKind::InvalidInput);
    let mut unknown = body.clone();
    unknown["messages"][1]["content"][0]["tool_use_id"] = json!("PRIVATE_UNKNOWN_CALL");
    assert_error(&unknown, ErrorKind::InvalidInput);
    let mut repeated_call = body.clone();
    repeated_call["messages"][0]["content"]
        .as_array_mut()
        .unwrap()
        .push(call);
    assert_error(&repeated_call, ErrorKind::InvalidInput);

    let mut reused = body;
    reused["messages"].as_array_mut().unwrap().extend([
        json!({"role":"assistant", "content":[
            {"type":"tool_use", "id":"toolu_1", "name":"different_tool", "input":{}}
        ]}),
        json!({"role":"user", "content":[
            {"type":"tool_result", "tool_use_id":"toolu_1", "content":"done"}
        ]}),
    ]);
    assert_error(&reused, ErrorKind::InvalidInput);
}

#[test]
fn tool_history_accepts_direct_callers_and_rejects_non_direct_callers() {
    let mut body = request(json!([{"role":"assistant", "content":[{
        "type":"tool_use", "id":"toolu_1", "name":"lookup", "input":{}, "caller":{"type":"direct"}
    }]}]));
    let decoded = decode(&body);
    assert!(
        matches!(decoded.request.messages[0].content()[0].content(), ContentPart::ToolCall(call)
        if call.id() == "toolu_1" && matches!(call.owner(), siumai_core::ExecutionOwner::Local))
    );
    for kind in ["code_execution_20260120", "PRIVATE_CALLER"] {
        body["messages"][0]["content"][0]["caller"] = json!({"type":kind,"tool_id":"PRIVATE_ID"});
        assert_error(&body, ErrorKind::Unsupported);
    }
    body["messages"][0]["content"][0]["caller"] = json!({"type":"direct","tool_id":"PRIVATE_ID"});
    assert_error(&body, ErrorKind::InvalidInput);
}

#[test]
fn custom_tool_constraints_and_disabled_parallelism_are_preserved() {
    let mut body = user_content(json!("Question"));
    body["tool_choice"] = json!({"type":"auto", "disable_parallel_tool_use":true});
    body["tools"] = json!([
        {"name":"lookup", "input_schema":{"type":"object"}, "strict":true, "allowed_callers":["direct"]},
        {"name":"fallback", "input_schema":{"type":"object"}, "strict":false}
    ]);
    let decoded = decode(&body);
    assert_eq!(decoded.disable_parallel_tool_use, Some(true));
    for (tool, expected) in decoded.request.tools.iter().zip([
        CustomToolConstraints {
            strict: Some(true),
            direct_only: true,
        },
        CustomToolConstraints {
            strict: Some(false),
            direct_only: false,
        },
    ]) {
        assert_eq!(
            tool.annotations()
                .decode::<CustomToolConstraints>()
                .unwrap(),
            Some(expected)
        );
    }
    let encoded = encode_request(
        &decoded.model,
        &decoded.request,
        &MessagesRequestOptions::default(),
    )
    .unwrap();
    assert_eq!(encoded["tools"][0]["strict"], true);
    assert_eq!(encoded["tools"][0]["allowed_callers"], json!(["direct"]));
    assert_eq!(encoded["tools"][1]["strict"], false);

    body["tool_choice"]["disable_parallel_tool_use"] = json!(false);
    assert_eq!(decode(&body).disable_parallel_tool_use, Some(false));
    for callers in [
        json!(["code_execution_20260120"]),
        json!(["direct", "PRIVATE_CALLER"]),
    ] {
        body["tools"][0]["allowed_callers"] = callers;
        assert_error(&body, ErrorKind::Unsupported);
    }
}

#[test]
fn tool_choice_variants_and_custom_tool_definitions_are_decoded() {
    let schema = json!({"type":"object", "properties":{"city":{"type":"string"}}});
    let mut body = user_content(json!("Question"));
    body["tools"] = json!([
        {"type":"custom", "name":"lookup", "description":"Search by city", "input_schema":schema},
        {"name":"fallback", "input_schema":{"type":"object"}}
    ]);
    for (wire, expected) in [
        (json!({"type":"auto"}), ToolChoice::Auto),
        (json!({"type":"any"}), ToolChoice::Required),
        (json!({"type":"none"}), ToolChoice::None),
        (
            json!({"type":"tool","name":"lookup"}),
            ToolChoice::Named {
                name: "lookup".into(),
            },
        ),
    ] {
        body["tool_choice"] = wire;
        let decoded = decode(&body);
        assert_eq!(decoded.request.tool_choice, Some(expected));
        assert_eq!(decoded.request.tools[0].name(), "lookup");
        assert_eq!(
            decoded.request.tools[0].description(),
            Some("Search by city")
        );
        assert_eq!(decoded.request.tools[0].input_schema(), &schema);
        assert_eq!(decoded.request.tools[1].name(), "fallback");
        assert_eq!(decoded.request.tools[1].description(), None);
    }
    body["tool_choice"]["name"] = json!("PRIVATE_MISSING_TOOL");
    assert_error(&body, ErrorKind::InvalidInput);
}

#[test]
fn thinking_modes_and_output_config_map_to_portable_controls() {
    let mut body = user_content(json!("Return a city."));
    let schema = json!({"type":"object","properties":{"city":{"type":"string"}}, "additionalProperties":false});
    body["thinking"] = json!({"type":"adaptive", "display":"omitted"});
    body["top_k"] = json!(10);
    body["service_tier"] = json!("standard_only");
    body["metadata"] = json!({"user_id":"PRIVATE_USER"});
    body["output_config"] =
        json!({"effort":"xhigh","format":{"type":"json_schema","schema":schema}});
    let result = decode(&body);
    assert_eq!(
        result.thinking,
        Some(ThinkingConfig::adaptive().with_display(ThinkingDisplay::Omitted))
    );
    assert_eq!(result.top_k, Some(10));
    assert_eq!(
        result.service_tier,
        Some(MessagesServiceTierPreference::StandardOnly)
    );
    assert_eq!(result.metadata_user_id.as_deref(), Some("PRIVATE_USER"));
    assert_eq!(
        result.request.generation.reasoning,
        Some(ReasoningEffort::XHigh)
    );
    let output = result.request.structured_output.unwrap();
    assert_eq!(output.name, "response");
    assert_eq!(output.schema, schema);
    assert!(output.strict);

    body["thinking"] = json!({"type":"enabled", "budget_tokens":1024});
    body["output_config"] = Value::Null;
    let result = decode(&body);
    assert_eq!(result.thinking, Some(ThinkingConfig::enabled(1024)));
    assert_eq!(
        result.request.generation.reasoning,
        Some(ReasoningEffort::Medium)
    );
    body["thinking"] = json!({"type":"disabled"});
    body["output_config"] = json!({"effort":"low"});
    assert_eq!(
        decode(&body).request.generation.reasoning,
        Some(ReasoningEffort::None)
    );
    body["thinking"] = Value::Null;
    assert_eq!(
        decode(&body).request.generation.reasoning,
        Some(ReasoningEffort::Low)
    );
}

#[test]
fn assistant_thinking_preserves_signature_and_redacted_data_via_opaque() {
    let mut body = request(json!([{"role":"assistant", "content":[
        {"type":"thinking", "thinking":"Visible summary", "signature":"PRIVATE_SIGNATURE"},
        {"type":"thinking", "thinking":"", "signature":"PRIVATE_SIGNATURE"},
        {"type":"redacted_thinking", "data":"PRIVATE_SEALED"},
        {"type":"text", "text":"Answer"}
    ]}]));
    let result = decode(&body);
    let parts: Vec<&ContentPart> = result.request.messages[0]
        .content()
        .iter()
        .map(|part| part.content())
        .collect();
    assert_eq!(parts.len(), 6);
    assert_eq!(
        parts[0],
        &ContentPart::Reasoning {
            text: "Visible summary".into()
        }
    );
    assert!(matches!(
        parts[1],
        ContentPart::ProviderOpaque(item)
            if item.kind() == crate::messages::OPAQUE_CONTENT_BLOCK_KIND
                && item.data() == &json!({"type":"thinking", "thinking":"Visible summary", "signature":"PRIVATE_SIGNATURE"})
    ));
    assert_eq!(
        parts[2],
        &ContentPart::Reasoning {
            text: String::new()
        }
    );
    assert!(matches!(
        parts[3],
        ContentPart::ProviderOpaque(item)
            if item.kind() == crate::messages::OPAQUE_CONTENT_BLOCK_KIND
                && item.data() == &json!({"type":"thinking", "thinking":"", "signature":"PRIVATE_SIGNATURE"})
    ));
    assert!(matches!(
        parts[4],
        ContentPart::ProviderOpaque(item)
            if item.kind() == crate::messages::OPAQUE_CONTENT_BLOCK_KIND
                && item.data() == &json!({"type":"redacted_thinking", "data":"PRIVATE_SEALED"})
    ));
    assert_eq!(parts[5], &ContentPart::text("Answer"));
    let debug = format!("{result:?}");
    assert!(!debug.contains("PRIVATE_SIGNATURE") && !debug.contains("PRIVATE_SEALED"));
    let part_debug = format!("{parts:?}");
    assert!(!part_debug.contains("PRIVATE_SIGNATURE") && !part_debug.contains("PRIVATE_SEALED"));
    body["messages"][0]["content"][2]["data"] = json!("");
    assert_error(&body, ErrorKind::InvalidInput);
    body["messages"][0]["content"][2]["data"] = json!("PRIVATE_SEALED");
    body["messages"][0]["content"][0]
        .as_object_mut()
        .unwrap()
        .remove("signature");
    assert_error(&body, ErrorKind::InvalidInput);
}

#[test]
fn zero_max_tokens_uses_the_non_generating_messages_rules() {
    let mut body = user_content(json!("Cache this prompt"));
    body["max_tokens"] = json!(0);
    let decoded = decode(&body);
    assert_eq!(decoded.max_tokens, 0);
    assert_eq!(decoded.request.generation.max_output_tokens, Some(0));
    body["thinking"] = json!({"type":"disabled"});
    assert_eq!(decode(&body).thinking, Some(ThinkingConfig::Disabled));
    body["tools"] = json!([{"name":"lookup", "input_schema":{"type":"object"}}]);
    for (field, constraint) in [
        ("stream", json!(true)),
        ("thinking", json!({"type":"enabled", "budget_tokens":1024})),
        ("thinking", json!({"type":"adaptive"})),
        ("tool_choice", json!({"type":"any"})),
        ("tool_choice", json!({"type":"tool", "name":"lookup"})),
        (
            "output_config",
            json!({"format":{"type":"json_schema", "schema":{"type":"object"}}}),
        ),
    ] {
        let mut invalid = body.clone();
        invalid[field] = constraint;
        assert_error(&invalid, ErrorKind::InvalidInput);
    }
}

#[test]
fn malformed_and_unsupported_requests_use_sanitized_errors() {
    for (key, value) in [
        ("model", json!(" PRIVATE_MODEL")),
        ("max_tokens", json!(-1)),
        ("max_tokens", json!(1.5)),
        ("messages", json!([])),
        (
            "messages",
            json!([{"role":"PRIVATE_ROLE", "content":"hello"}]),
        ),
        ("stream", json!("PRIVATE_STREAM")),
        (
            "system",
            json!([{"type":"image", "source":{"type":"url", "url":"https://example.test/image"}}]),
        ),
        ("temperature", json!(1.01)),
        ("top_p", json!(-0.1)),
        ("top_k", json!(0)),
        ("stop_sequences", json!([""])),
        ("thinking", json!({"type":"enabled","budget_tokens":2048})),
        ("thinking", json!({"type":"enabled","budget_tokens":100})),
        (
            "output_config",
            json!({"format":{"type":"json_schema","schema":[]}}),
        ),
        ("metadata", json!({"user_id":7})),
        ("service_tier", json!("PRIVATE_TIER")),
        ("tools", json!([{"name":"PRIVATE TOOL", "input_schema":{}}])),
        (
            "tools",
            json!([{"name":"PRIVATE_TOOL", "input_schema":{}}, {"name":"PRIVATE_TOOL", "input_schema":{}}]),
        ),
    ] {
        let mut body = user_content(json!("prompt"));
        body[key] = value;
        assert_error(&body, ErrorKind::InvalidInput);
    }
    for key in ["model", "max_tokens", "messages"] {
        let mut body = user_content(json!("prompt"));
        body.as_object_mut().unwrap().remove(key);
        assert_error(&body, ErrorKind::InvalidInput);
    }
    for (block, kind) in [
        (
            json!({"type":"text", "text":"prompt", "cache_control":{"type":"ephemeral","ttl":"PRIVATE_TTL"}}),
            ErrorKind::InvalidInput,
        ),
        (
            json!({"type":"image", "source":{"type":"base64", "media_type":"image/png", "data":"PRIVATE_INVALID_BASE64!"}}),
            ErrorKind::InvalidInput,
        ),
        (
            json!({"type":"image", "source":{"type":"url", "url":"ftp://example.test/PRIVATE_URL"}}),
            ErrorKind::InvalidInput,
        ),
        (
            json!({"type":"image", "source":{"type":"base64", "media_type":"application/pdf", "data":"JVBERg=="}}),
            ErrorKind::Unsupported,
        ),
        (
            json!({"type":"image", "source":{"type":"file", "file_id":"PRIVATE_FILE"}}),
            ErrorKind::Unsupported,
        ),
        (
            json!({"type":"tool_use", "id":"toolu_1", "name":"lookup", "input":{}}),
            ErrorKind::InvalidInput,
        ),
        (json!({"type":"PRIVATE_BLOCK"}), ErrorKind::Unsupported),
    ] {
        assert_error(&user_content(json!([block])), kind);
    }
    let mut body = request(json!([{"role":"assistant", "content":[
        {"type":"tool_use", "id":"toolu_1", "name":"lookup", "input":["PRIVATE_INPUT"]}
    ]}]));
    assert_error(&body, ErrorKind::InvalidInput);
    body = user_content(json!("prompt"));
    body["tools"] = json!([{"type":"web_search_20250305", "name":"PRIVATE_TOOL"}]);
    assert_error(&body, ErrorKind::Unsupported);
    body["tools"] = json!([]);
    body["output_config"] = json!({"format":{"type":"PRIVATE_FORMAT"}});
    assert_error(&body, ErrorKind::Unsupported);
    let error = decode_messages_request(b"{\"model\": \"PRIVATE_BROKEN").unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidInput);
    assert!(!format!("{error:?} {error}").contains("PRIVATE_BROKEN"));
}

#[test]
fn wire_objects_cannot_be_supplied_as_positional_arrays() {
    assert_error(
        &json!([
            "future:test", 32, [{"role":"user","content":"prompt"}],
            null, null, null, null, null, null, null, null, null, [], [], false
        ]),
        ErrorKind::InvalidInput,
    );
    for (key, value) in [
        ("messages", json!([["user", "PRIVATE_PROMPT"]])),
        (
            "messages",
            json!([{"role":"user","content":[["text","PRIVATE_PROMPT"]]}]),
        ),
        ("metadata", json!(["PRIVATE_USER"])),
        ("tool_choice", json!(["none"])),
        ("tools", json!([["lookup", "PRIVATE_DESCRIPTION", {}]])),
    ] {
        let mut body = user_content(json!("prompt"));
        body[key] = value;
        assert_error(&body, ErrorKind::InvalidInput);
    }
}

#[test]
fn decoded_request_debug_redacts_models_prompts_and_native_hints() {
    let result = decode(&json!({
        "model":"PRIVATE_MODEL", "max_tokens":1024, "system":"PRIVATE_SYSTEM",
        "messages":[{"role":"user", "content":"PRIVATE_PROMPT"}],
        "metadata":{"user_id":"PRIVATE_USER"},
        "tools":[{"name":"PRIVATE_TOOL","description":"PRIVATE_DESCRIPTION","input_schema":{"const":"PRIVATE_SCHEMA"}}]
    }));
    assert_eq!(result.metadata_user_id.as_deref(), Some("PRIVATE_USER"));
    assert!(format!("{result:?}").contains("DecodedMessagesRequest"));
    assert!(!format!("{result:#?}").contains("PRIVATE_"));
}

#[test]
fn body_and_json_nesting_limits_apply_before_projection() {
    let text = format!("\\\"{}", "[{".repeat(80));
    let mut body = user_content(json!(text)).to_string().into_bytes();
    body.resize(MAX_INBOUND_REQUEST_BYTES, b' ');
    let result = decode_messages_request(&body).unwrap();
    assert_eq!(result.request.messages, [Message::user(text)]);
    body.push(b' ');
    assert_eq!(
        decode_messages_request(&body).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    for (depth, is_valid) in [(63, true), (64, false)] {
        let body = format!(
            r#"{{"model":"future:test","max_tokens":32,"messages":[{{"role":"user","content":"hello"}}],"ignored":{}0{}}}"#,
            "[".repeat(depth),
            "]".repeat(depth)
        );
        assert_eq!(decode_messages_request(body.as_bytes()).is_ok(), is_valid);
    }
}

#[test]
fn turn_block_and_tool_counts_are_bounded() {
    let text = json!({"type":"text", "text":"hello"});
    assert_error(
        &request(json!(vec![json!({"role":"user","content":"hello"}); 513])),
        ErrorKind::InvalidInput,
    );
    assert_error(
        &user_content(json!(vec![text.clone(); 257])),
        ErrorKind::InvalidInput,
    );
    let full_turn = json!({"role":"user", "content":vec![text.clone(); 256]});
    assert_eq!(
        decode(&request(json!(vec![full_turn.clone(); 16])))
            .request
            .messages
            .len(),
        16
    );
    assert_error(
        &request(json!(vec![full_turn; 17])),
        ErrorKind::InvalidInput,
    );
    let tool_result = request(json!([
        {"role":"assistant", "content":[{"type":"tool_use","id":"toolu_1","name":"lookup","input":{}}]},
        {"role":"user", "content":[{"type":"tool_result","tool_use_id":"toolu_1","content":vec![text; 257]}]}
    ]));
    assert_error(&tool_result, ErrorKind::InvalidInput);

    let mut body = user_content(json!("prompt"));
    body["tools"] = json!(
        (0..257)
            .map(|i| json!({"name":format!("tool_{i}"), "input_schema":{}}))
            .collect::<Vec<_>>()
    );
    assert_error(&body, ErrorKind::InvalidInput);
}

#[test]
fn inline_media_decoded_size_limit_is_enforced() {
    const LIMIT: usize = 8 * 1024 * 1024;
    for size in [LIMIT, LIMIT + 1] {
        let data = base64::engine::general_purpose::STANDARD.encode(vec![0; size]);
        let body = user_content(
            json!([{"type":"document", "source":{"type":"base64","media_type":"application/pdf","data":data}}]),
        );
        if size == LIMIT {
            let result = decode(&body);
            let ContentPart::Media(media) = result.request.messages[0].content()[0].content()
            else {
                panic!("expected inline PDF");
            };
            assert!(matches!(&media.data, MediaData::Bytes(bytes) if bytes.len() == LIMIT));
        } else {
            assert_error(&body, ErrorKind::InvalidInput);
        }
    }
}
