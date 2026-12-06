use base64::Engine as _;
use siumai_core::MediaData;

use super::*;

fn decode(body: Value) -> Result<DecodedGenerateContentRequest, Error> {
    decode_generate_content_request(body.to_string().as_bytes(), "route-model", true)
}

fn text_request() -> Value {
    json!({"contents":[{"role":"user", "parts":[{"text":"payload marker"}]}]})
}

#[test]
fn snake_case_controls_and_media_decode_without_rewriting_schemas() {
    let schema =
        json!({"type":"object", "properties":{"item_id":{"type":"string", "user_format":"plain"}}});
    let data = vec![9; 4097];
    let encoded = base64::engine::general_purpose::STANDARD.encode(&data);
    let decoded = decode(json!({
        "model":"ignored-body-model",
        "system_instruction":{"parts":[{"text":"instructions"}]},
        "contents":[
            {"role":"user", "parts":[{"inline_data":{"mime_type":"image/png", "data":encoded}},
                {"file_data":{"mime_type":"application/pdf", "file_uri":"https://example.test/a.pdf"}}]},
            {"role":"assistant", "parts":[{"text":"thought", "thought":true}, {"text":"answer"}]}
        ],
        "tools":[
            {"function_declarations":[{"name":"lookup", "parameters_json_schema":schema}]},
            {"google_search":{"search_types":{"web_search":{}}}, "code_execution":{}},
            {"url_context":{}, "google_maps":{"enable_widget":true}}
        ],
        "tool_config":{"function_calling_config":{"mode":"ANY", "allowed_function_names":["lookup"]}},
        "cached_content":"cachedContents/context",
        "safety_settings":[{"category":"HARM_CATEGORY_HARASSMENT", "threshold":"BLOCK_MEDIUM_AND_ABOVE"}],
        "generation_config":{
            "maxOutputTokens":16, "max_output_tokens":999, "temperature":0.5, "top_p":0.75,
            "top_k":20, "stop_sequences":["end"], "response_mime_type":"application/json",
            "response_json_schema":schema, "media_resolution":"MEDIA_RESOLUTION_HIGH",
            "thinking_config":{"thinking_level":"LOW", "include_thoughts":true}
        }
    })).unwrap();
    assert_eq!(decoded.model.as_str(), "route-model");
    assert!(decoded.stream);
    assert_eq!(decoded.top_k, Some(20));
    assert_eq!(
        decoded.cached_content.as_deref(),
        Some("cachedContents/context")
    );
    assert_eq!(decoded.safety_settings.len(), 1);
    assert_eq!(
        decoded.media_resolution,
        Some(GenerateContentMediaResolution::High)
    );
    assert_eq!(decoded.hosted_tools.len(), 4);
    let thinking = decoded.thinking.unwrap();
    assert_eq!(thinking.level(), Some(GenerateContentThinkingLevel::Low));
    assert_eq!(thinking.include_thoughts(), Some(true));
    let request = decoded.request;
    assert_eq!(request.generation.max_output_tokens, Some(16));
    assert_eq!(request.generation.temperature, Some(0.5));
    assert_eq!(request.generation.top_p, Some(0.75));
    assert_eq!(request.generation.stop_sequences, ["end"]);
    assert_eq!(request.generation.reasoning, Some(ReasoningEffort::Low));
    assert_eq!(
        request.tool_choice,
        Some(ToolChoice::Named {
            name: "lookup".into()
        })
    );
    assert_eq!(request.tools[0].input_schema(), &schema);
    let output = request.structured_output.unwrap();
    assert!(output.strict);
    assert_eq!(output.schema, schema);
    assert_eq!(request.messages[0], Message::system("instructions"));
    let media = request.messages[1].content();
    assert!(
        matches!(media[0].content(), ContentPart::Media(part) if matches!(&part.data, MediaData::Bytes(bytes) if bytes.as_ref() == data))
    );
    assert!(
        matches!(media[1].content(), ContentPart::Media(part) if matches!(&part.data, MediaData::Url(uri) if uri == "https://example.test/a.pdf"))
    );
    assert_eq!(request.messages[2].role(), MessageRole::Assistant);
    assert!(
        matches!(request.messages[2].content()[0].content(), ContentPart::Reasoning { text } if text == "thought")
    );
}

#[test]
fn pairs_both_explicit_and_fifo_tool_responses_without_id_collisions() {
    let args =
        json!({"caller_key":"value", "nested_payload":[{"inline_data":true, "inlineData":false}]});
    let schema = json!({"type":"object", "properties":{"my_field":{"type":"string"}}});
    let decoded = decode(json!({
        "systemInstruction":"system text",
        "contents":[
            {"role":"model", "parts":[
                {"function_call":{"name":"lookup", "args":args}},
                {"functionCall":{"name":"lookup"}},
                {"functionCall":{"id":"call_0", "name":"lookup"}}
            ]},
            {"role":"model", "parts":[
                {"function_response":{"id":"call_0", "name":"lookup", "response":{"snake_result":"explicit"}}},
                {"function_response":{"name":"lookup", "response":{"snake_result":"first"}}},
                {"function_response":{"name":"lookup", "response":{"snake_result":"second"}}},
                {"text":"user follow-up"}
            ]}
        ],
        "tools":[{"functionDeclarations":[{"name":"lookup", "parameters":schema}]}]
    })).unwrap();
    let messages = &decoded.request.messages;
    assert_eq!(messages[0], Message::system("system text"));
    assert_eq!(messages[1].role(), MessageRole::Assistant);
    let calls: Vec<_> = messages[1]
        .content()
        .iter()
        .map(|part| match part.content() {
            ContentPart::ToolCall(call) => call,
            other => panic!("expected tool call, got {other:?}"),
        })
        .collect();
    assert_eq!(
        calls.iter().map(|call| call.id()).collect::<Vec<_>>(),
        ["call_1", "call_2", "call_0"]
    );
    assert_eq!(calls[0].arguments(), &args);
    assert_eq!(calls[1].arguments(), &json!({}));
    assert_eq!(messages[2].role(), MessageRole::Tool);
    for (part, (id, value)) in messages[2].content().iter().zip([
        ("call_0", "explicit"),
        ("call_1", "first"),
        ("call_2", "second"),
    ]) {
        assert_eq!(
            part.content(),
            &ContentPart::ToolResult(ToolResult {
                call_id: id.into(),
                name: "lookup".into(),
                outcome: ToolOutcome::Success {
                    value: json!({"snake_result":value})
                },
            })
        );
    }
    assert_eq!(messages[2].content().len(), 3);
    assert_eq!(messages[3], Message::user("user follow-up"));
    assert_eq!(decoded.request.tools[0].input_schema(), &schema);
}

#[test]
fn normalizes_only_protocol_keys_and_keeps_camel_case_in_either_order() {
    let mut wire: Value = serde_json::from_str(
        r#"{
        "generation_config":{"top_p":0.1}, "generationConfig":{"topP":0.9},
        "systemInstruction":"A", "system_instruction":"B",
        "labels":{"retry_count":1,"retryCount":2},
        "response_schema":{"properties":{"inline_data":{"property_name":1}}}
    }"#,
    )
    .unwrap();
    normalize_proto_keys(&mut wire);
    assert_eq!(
        wire,
        json!({
            "generationConfig":{"topP":0.9}, "systemInstruction":"A",
            "labels":{"retry_count":1,"retryCount":2},
            "responseSchema":{"properties":{"inline_data":{"property_name":1}}}
        })
    );
}

#[test]
fn maps_legacy_and_current_structured_output_and_budget_controls() {
    let schema = json!({"type":"object", "properties":{"some_key":{"type":"integer"}}});
    for config in [
        json!({"response_mime_type":"application/json","response_schema":schema}),
        json!({"response_format":{"text":{"mime_type":"APPLICATION_JSON","schema":schema}}}),
    ] {
        let mut request = text_request();
        request["generation_config"] = config;
        assert_eq!(
            decode(request)
                .unwrap()
                .request
                .structured_output
                .unwrap()
                .schema,
            schema
        );
    }
    for (budget, effort) in [
        (-1, None),
        (0, Some(ReasoningEffort::None)),
        (1024, Some(ReasoningEffort::Medium)),
    ] {
        let mut request = text_request();
        request["generation_config"] = json!({"thinking_config":{"thinking_budget":budget}});
        let decoded = decode(request).unwrap();
        assert_eq!(decoded.thinking.unwrap().budget(), Some(budget));
        assert_eq!(decoded.request.generation.reasoning, effort);
    }
    let mut request = text_request();
    request["generationConfig"] = json!({"thinkingConfig":{"thinkingLevel":"XHIGH"}});
    let decoded = decode(request).unwrap();
    assert_eq!(
        decoded.thinking.unwrap().level(),
        Some(GenerateContentThinkingLevel::XHigh)
    );
    assert_eq!(
        decoded.request.generation.reasoning,
        Some(ReasoningEffort::XHigh)
    );
}

#[test]
fn maps_tool_modes_and_preserves_a_multi_function_allowlist() {
    for (mode, expected, tool_count) in [
        ("AUTO", ToolChoice::Auto, 3),
        ("NONE", ToolChoice::None, 3),
        ("ANY", ToolChoice::Required, 2),
    ] {
        let mut request = text_request();
        request["tools"] =
            json!([{"functionDeclarations":[{"name":"a"}, {"name":"b"}, {"name":"c"}]}]);
        request["toolConfig"] =
            json!({"functionCallingConfig":{"mode":mode,"allowedFunctionNames":["a","b"]}});
        let decoded = decode(request).unwrap();
        assert_eq!(decoded.request.tool_choice, Some(expected));
        assert_eq!(decoded.request.tools.len(), tool_count);
    }
}

#[test]
fn rejects_bad_pairing_and_invalid_payloads_with_redacted_diagnostics() {
    for (call, response) in [
        (
            json!({"id":"private-marker", "name":"lookup"}),
            json!({"id":"unknown", "name":"lookup"}),
        ),
        (
            json!({"id":"private-marker", "name":"lookup"}),
            json!({"id":"private-marker", "name":"other"}),
        ),
        (
            json!({"name":"lookup", "args":["private-marker"]}),
            json!({"name":"lookup"}),
        ),
    ] {
        let error = decode(json!({"contents":[
            {"role":"model", "parts":[{"functionCall":call}]},
            {"role":"user", "parts":[{"functionResponse":response}]}
        ]}))
        .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
        assert!(!format!("{error:?} {error}").contains("private-marker"));
    }
    let mut request = text_request();
    request["generationConfig"] =
        json!({"thinkingConfig":{"thinkingBudget":-2,"thinkingLevel":"HIGH"}});
    assert_eq!(decode(request).unwrap_err().kind(), ErrorKind::InvalidInput);
    let error = decode(json!({"contents":[{"parts":[{"inlineData":{"mimeType":"image/png","data":"!private-marker!"}}]}]})).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidInput);
    assert!(!format!("{error:?} {error}").contains("private-marker"));
    let debug = format!("{:?}", decode(text_request()).unwrap());
    assert!(!debug.contains("payload marker"));
    assert!(!debug.contains("route-model"));
}

#[test]
fn checks_bounds_on_body_depth_contents_parts_and_tools() {
    let mut oversized = vec![b' '; MAX_INBOUND_REQUEST_BYTES + 1];
    let body = br#"{"contents":[{"parts":[{"text":"at limit"}]}]}"#;
    oversized[..body.len()].copy_from_slice(body);
    assert!(
        decode_generate_content_request(&oversized[..MAX_INBOUND_REQUEST_BYTES], "m", false)
            .is_ok()
    );
    assert_eq!(
        decode_generate_content_request(&oversized, "m", false)
            .unwrap_err()
            .kind(),
        ErrorKind::LimitExceeded
    );
    drop(oversized);

    let content = json!({"parts":[{"text":"x"}]});
    let tools = vec![json!({"name":"tool"}); MAX_INBOUND_TOOLS + 1];
    let parts = vec![json!({"text":"x"}); MAX_PARTS_PER_CONTENT + 1];
    for body in [
        json!({"contents": vec![content.clone(); MAX_CONTENTS + 1]}),
        json!({"contents":[{"parts":parts}]}),
        json!({"contents":vec![json!({"parts":&parts[..MAX_PARTS_PER_CONTENT]}); MAX_INBOUND_PARTS / MAX_PARTS_PER_CONTENT + 1]}),
        json!({"contents":[content], "tools":[{"functionDeclarations":tools}]}),
    ] {
        assert_eq!(decode(body).unwrap_err().kind(), ErrorKind::LimitExceeded);
    }
    let deep = format!(
        r#"{{"contents":[{{"parts":[{{"text":"x"}}]}}],"labels":{}0{}}}"#,
        "[".repeat(140),
        "]".repeat(140)
    );
    assert_eq!(
        decode_generate_content_request(deep.as_bytes(), "m", false)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
}
