use std::collections::BTreeMap;
use std::error::Error as _;

use serde_json::{Value, json};
use siumai_core::{
    ContentPart, DEFAULT_PARTIAL_LANGUAGE_OUTPUT_ITEM_BYTE_LIMIT, Error, ErrorKind, ExecutionOwner,
    LanguageCompletionReason, LanguageIncompleteReason, LanguageResponse, LanguageStreamEvent,
    LanguageTermination, MediaData, MessageRole, ModelId, OpaqueProviderItem,
    PartialLanguageOutputPart, ProtocolId, ProviderId, ProviderProvenance, ProviderScope,
    ReasoningEffort, ReplayDomain, ReplayDomainId, StreamTerminal, ToolCall, ToolChoice,
    ToolOutcome, Usage, UsageUpdate, UsageValue,
};
use siumai_protocol_openai::chat_completions::{
    AssistantRefusal, ChatCompletionsDialect, ChatCompletionsSseEncoder,
    ChatCompletionsStreamDecoder, FunctionToolStrict, MAX_INBOUND_REQUEST_BYTES, WireFieldName,
    decode_chat_completions_request, decode_response, encode_chat_completions_response,
    encode_request,
};

fn scope() -> ProviderScope {
    ProviderScope::new(ProviderId::new("openai").unwrap())
        .with_protocol(ProtocolId::new("openai").unwrap())
        .with_replay_domain(ReplayDomain::custom(
            ReplayDomainId::new("gateway").unwrap(),
        ))
}

fn model() -> ModelId {
    ModelId::new("gateway-model").unwrap()
}

fn reasoning_dialect() -> ChatCompletionsDialect {
    ChatCompletionsDialect::generic()
        .with_reasoning_output_field(WireFieldName::new("reasoning_content").unwrap())
}

fn sse_data(frame: &[u8]) -> &str {
    std::str::from_utf8(frame)
        .unwrap()
        .strip_prefix("data: ")
        .unwrap()
        .strip_suffix("\n\n")
        .unwrap()
}

fn gemini_part() -> OpaqueProviderItem {
    let scope = ProviderScope::new(ProviderId::new("google").unwrap())
        .with_protocol(ProtocolId::new("google.generate_content").unwrap())
        .with_replay_domain(ReplayDomain::custom(
            ReplayDomainId::new("upstream").unwrap(),
        ));
    OpaqueProviderItem::new(
        ProviderProvenance::from_scope(&scope, model()).unwrap(),
        "google.generate_content.part",
        json!({"type": "function", "id": "forged", "thoughtSignature": "PRIVATE_SIGNATURE"}),
    )
    .unwrap()
}

#[test]
fn chat_search_response_decodes_nested_url_citations() {
    let bytes = include_bytes!("../fixtures/chat_completions/web-search-response.json");
    let dialect = ChatCompletionsDialect::generic();
    let response = decode_response(&scope(), &model(), bytes, &dialect).unwrap();
    let [ContentPart::Text { .. }, ContentPart::Citation(citation)] = response.content() else {
        panic!("expected a text part and a citation");
    };
    assert_eq!(response.output_text().as_deref(), Some("Café guide"));
    assert_eq!(citation.url(), Some("https://example.com/cafes"));
    assert_eq!(citation.title.as_deref(), Some("Cafe guide"));
    assert_eq!((citation.start, citation.end), (Some(5), Some(10)));

    for (field, value) in [
        ("url", json!("javascript:private-url")),
        ("start_index", json!(-1)),
    ] {
        let mut response: Value = serde_json::from_slice(bytes).unwrap();
        response["choices"][0]["message"]["annotations"][0]["url_citation"][field] = value;
        let error = decode_response(
            &scope(),
            &model(),
            &serde_json::to_vec(&response).unwrap(),
            &dialect,
        )
        .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Protocol);
        assert!(!error.to_string().contains("private-url"));
    }

    let mut out_of_bounds: Value = serde_json::from_slice(bytes).unwrap();
    out_of_bounds["choices"][0]["message"]["annotations"][0]["url_citation"]["end_index"] =
        json!(11);
    let sanitized = decode_response(
        &scope(),
        &model(),
        &serde_json::to_vec(&out_of_bounds).unwrap(),
        &dialect,
    )
    .unwrap();
    let [ContentPart::Text { .. }, ContentPart::Citation(citation)] = sanitized.content() else {
        panic!("expected a text part and a sanitized citation");
    };
    assert_eq!(citation.url(), Some("https://example.com/cafes"));
    assert_eq!((citation.start, citation.end), (None, None));
}

fn chat_search_frames() -> impl Iterator<Item = &'static str> {
    include_str!("../fixtures/chat_completions/web-search-stream.sse")
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
}

#[test]
fn chat_search_stream_decodes_nested_url_citations_and_preserves_them_in_the_terminal() {
    let expected = decode_response(
        &scope(),
        &model(),
        include_bytes!("../fixtures/chat_completions/web-search-response.json"),
        &ChatCompletionsDialect::generic(),
    )
    .unwrap();
    let mut stream =
        ChatCompletionsStreamDecoder::new(scope(), model(), ChatCompletionsDialect::generic());
    let events: Vec<_> = chat_search_frames()
        .flat_map(|frame| stream.decode(frame).unwrap())
        .collect();
    let citations: Vec<_> = events
        .iter()
        .filter_map(|event| match event {
            LanguageStreamEvent::Citation(citation) => {
                Some(ContentPart::Citation(citation.clone()))
            }
            _ => None,
        })
        .collect();
    assert_eq!(citations, expected.content()[1..]);
    let Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response })) = events.last()
    else {
        panic!("expected completed terminal")
    };
    assert_eq!(response.content(), expected.content());
}

#[test]
fn chat_search_stream_sanitizes_out_of_bounds_citations_and_bounds_buffers() {
    let mut stream =
        ChatCompletionsStreamDecoder::new(scope(), model(), ChatCompletionsDialect::generic());
    let mut out_of_bounds: Value =
        serde_json::from_str(chat_search_frames().next().unwrap()).unwrap();
    out_of_bounds["choices"][0]["delta"]["annotations"][0]["url_citation"]["end_index"] = json!(11);
    stream.decode(&out_of_bounds.to_string()).unwrap();
    stream.decode(chat_search_frames().nth(1).unwrap()).unwrap();
    let terminal = stream.decode("[DONE]").unwrap();
    let citation = terminal.iter().find_map(|event| match event {
        LanguageStreamEvent::Citation(citation) => Some(citation),
        _ => None,
    });
    assert!(matches!(
        citation,
        Some(citation)
            if citation.url() == Some("https://example.com/cafes")
                && citation.start.is_none()
                && citation.end.is_none()
    ));

    let mut stream =
        ChatCompletionsStreamDecoder::new(scope(), model(), ChatCompletionsDialect::generic());
    let mut frame: Value = serde_json::from_str(chat_search_frames().next().unwrap()).unwrap();
    let citation = frame["choices"][0]["delta"]["annotations"][0].clone();
    frame["choices"][0]["delta"]["annotations"] = json!(vec![citation; 128]);
    stream.decode(&frame.to_string()).unwrap();
    assert_eq!(
        stream
            .decode(chat_search_frames().next().unwrap())
            .unwrap_err()
            .kind(),
        ErrorKind::ResponseLimit
    );
}

#[test]
fn decodes_all_message_roles_and_multimodal_content_with_tool_history() {
    let body = br#"{
        "model":"future:chat", "stream":true,"stream_options":{"include_usage":true},
        "store":false, "parallel_tool_calls":false,
        "messages":[
            {"role":"system","content":"System"},
            {"role":"developer","content":[{"type":"text","text":"Developer"}]},
            {"role":"user","content":[
                {"type":"text","text":"PRIVATE_PROMPT"},
                {"type":"image_url","image_url":{"url":"data:image/png;base64,AQI="}},
                {"type":"image_url","image_url":{"url":"https://example.com/p.jpg?PRIVATE_URL"}},
                {"type":"input_audio","input_audio":{"format":"wav","data":"AwQ="}},
                {"type":"file","file":{"filename":"PRIVATE_FILE.pdf","file_data":"BQY="}}
            ]},
            {"role":"assistant","content":null,"tool_calls":[
                {"type":"function","id":"call_1","function":{"name":"lookup","arguments":"{\"query\":\"PRIVATE_ARGS\"}"}}
            ]},
            {"role":"tool","tool_call_id":"call_1","content":[{"type":"text","text":"{\"ok\":true}"}]}
        ],
        "tools":[{"type":"function","function":{"name":"lookup","description":"PRIVATE_DESCRIPTION","parameters":{"type":"object"},"strict":false}}],
        "tool_choice":{"type":"function","function":{"name":"lookup"}},
        "response_format":{"type":"json_schema","json_schema":{"name":"result","description":"Shape","schema":{"type":"object"},"strict":true}},
        "reasoning_effort":"xhigh","max_completion_tokens":200,"temperature":0.5,"top_p":0.8,"stop":["END","STOP"]
    }"#;
    let decoded = decode_chat_completions_request(body).unwrap();
    assert_eq!(decoded.model.as_str(), "future:chat");
    assert!(decoded.stream && decoded.include_usage);
    assert_eq!(decoded.store, Some(false));
    assert_eq!(decoded.parallel_tool_calls, Some(false));
    assert!(!format!("{decoded:?}").contains("PRIVATE_"));
    let request = &decoded.request;
    let roles: Vec<_> = request
        .messages
        .iter()
        .map(|message| message.role())
        .collect();
    assert_eq!(
        roles,
        [
            MessageRole::System,
            MessageRole::Developer,
            MessageRole::User,
            MessageRole::Assistant,
            MessageRole::Tool
        ]
    );
    let parts = request.messages[2].content();
    assert!(matches!(parts[0].content(), ContentPart::Text { text } if text == "PRIVATE_PROMPT"));
    assert!(matches!(parts[1].content(), ContentPart::Media(media)
        if media.media_type == "image/png" && matches!(&media.data, MediaData::Bytes(bytes) if bytes.as_ref() == [1, 2])));
    assert!(matches!(parts[2].content(), ContentPart::Media(media)
        if media.media_type == "image/jpeg" && matches!(&media.data, MediaData::Url(url) if url.ends_with("PRIVATE_URL"))));
    assert!(matches!(parts[3].content(), ContentPart::Media(media)
        if media.media_type == "audio/wav" && matches!(&media.data, MediaData::Bytes(bytes) if bytes.as_ref() == [3, 4])));
    assert!(matches!(parts[4].content(), ContentPart::Media(media)
        if media.media_type == "application/pdf" && media.name.as_deref() == Some("PRIVATE_FILE.pdf")));
    assert!(
        matches!(request.messages[3].content()[0].content(), ContentPart::ToolCall(call)
        if call.id() == "call_1" && call.arguments() == &json!({"query":"PRIVATE_ARGS"}))
    );
    assert!(
        matches!(request.messages[4].content()[0].content(), ContentPart::ToolResult(result)
        if result.name == "lookup" && result.outcome == ToolOutcome::Success { value: json!({"ok": true}) })
    );
    assert_eq!(
        request.tools[0]
            .annotations()
            .decode::<FunctionToolStrict>()
            .unwrap(),
        Some(FunctionToolStrict { strict: false })
    );
    assert_eq!(
        request.tool_choice,
        Some(ToolChoice::Named {
            name: "lookup".to_owned()
        })
    );
    let output = request.structured_output.as_ref().unwrap();
    assert_eq!(output.name, "result");
    assert!(output.strict);
    assert_eq!(request.generation.reasoning, Some(ReasoningEffort::XHigh));
    assert_eq!(request.generation.max_output_tokens, Some(200));
    assert_eq!(request.generation.temperature, Some(0.5));
    assert_eq!(request.generation.top_p, Some(0.8));
    assert_eq!(request.generation.stop_sequences, ["END", "STOP"]);
}

#[test]
fn preserves_inbound_strictness_and_refusal_when_openai_request_is_reencoded() {
    let decoded = decode_chat_completions_request(
        br#"{
        "model":"model","messages":[{"role":"assistant","refusal":"No access"}],
        "tools":[{"type":"function","function":{"name":"lookup","strict":true}}],
        "response_format":{"type":"json_object"},"max_tokens":20,"stop":"end"
    }"#,
    )
    .unwrap();
    let request = &decoded.request;
    assert!(!decoded.stream && !decoded.include_usage);
    assert_eq!(decoded.store, None);
    assert_eq!(decoded.parallel_tool_calls, None);
    assert_eq!(request.generation.max_output_tokens, Some(20));
    assert_eq!(request.generation.stop_sequences, ["end"]);
    assert_eq!(
        request.structured_output.as_ref().unwrap().schema,
        json!({"type":"object"})
    );
    assert!(
        request.messages[0].content()[0]
            .annotations()
            .decode::<AssistantRefusal>()
            .unwrap()
            .is_some()
    );
    let wire = encode_request(
        &scope(),
        &decoded.model,
        request,
        false,
        &ChatCompletionsDialect::generic(),
        &BTreeMap::new(),
    )
    .unwrap();
    assert_eq!(wire["messages"][0]["refusal"], "No access");
    assert_eq!(wire["tools"][0]["function"]["strict"], true);
}

#[test]
fn rejects_malformed_or_ambiguous_chat_input_without_payload_diagnostics() {
    for (body, kind) in [
        (
            json!({"model":"m","messages":[{"role":"user","content":"PRIVATE","tool_calls":[]}]}),
            ErrorKind::InvalidInput,
        ),
        (
            json!({"model":"m","messages":[{"role":"user","content":"PRIVATE"}],"max_tokens":10,"max_completion_tokens":11}),
            ErrorKind::InvalidInput,
        ),
        (
            json!({"model":"m","messages":[{"role":"user","content":"PRIVATE"}],"stream_options":{"include_usage":"PRIVATE"}}),
            ErrorKind::InvalidInput,
        ),
        (
            json!({"model":"m","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,PRIVATE!!"}}]}]}),
            ErrorKind::InvalidInput,
        ),
        (
            json!({"model":"m","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"PRIVATE malformed media URL"}}]}]}),
            ErrorKind::InvalidInput,
        ),
        (
            json!({"model":"m","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.test/PRIVATE image"}}]}]}),
            ErrorKind::InvalidInput,
        ),
        (
            json!({"model":"m","messages":[{"role":"user","content":"PRIVATE"}],"n":2}),
            ErrorKind::Unsupported,
        ),
        (
            json!({"model":"m","messages":[{"role":"user","content":[{"type":"file","file":{"file_id":"PRIVATE"}}]}]}),
            ErrorKind::Unsupported,
        ),
        (
            json!({"model":"m","messages":[{"role":"PRIVATE","content":"PRIVATE"}]}),
            ErrorKind::Unsupported,
        ),
    ] {
        let error =
            decode_chat_completions_request(&serde_json::to_vec(&body).unwrap()).unwrap_err();
        assert_eq!(error.kind(), kind);
        assert!(!format!("{error:?} {error}").contains("PRIVATE"));
    }
}

#[test]
fn enforces_chat_body_and_decoded_media_byte_limits() {
    let body = vec![b' '; MAX_INBOUND_REQUEST_BYTES + 1];
    assert_eq!(
        decode_chat_completions_request(&body).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    let oversized = json!({"model":"m","messages":[{"role":"user","content":[{
        "type":"image_url","image_url":{"url":format!("data:image/png;base64,{}", "AAAA".repeat(1_400_000))}
    }]}]});
    let body = serde_json::to_vec(&oversized).unwrap();
    assert!(body.len() < MAX_INBOUND_REQUEST_BYTES);
    assert_eq!(
        decode_chat_completions_request(&body).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
}

#[test]
fn chat_rejects_excess_array_elements_before_deserializing_their_payloads() {
    let mut messages = vec![json!({"role":"user","content":"x"}); 1024];
    messages.push(json!("invalid message"));
    for body in [
        json!({"model":"m","messages":messages}),
        json!({"model":"m","messages":[{"role":"user","content":vec![json!({"type":"text","text":"x"}); 4097]}]}),
        json!({"model":"m","messages":[{"role":"user","content":"x"}],"tools":vec![json!({"type":"function","function":{"name":"lookup"}}); 129]}),
    ] {
        let error =
            decode_chat_completions_request(&serde_json::to_vec(&body).unwrap()).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
        assert_eq!(
            error.message(),
            "OpenAI request exceeded an item count limit"
        );
    }
}

#[test]
fn chat_tool_results_require_an_earlier_unanswered_call() {
    let call = json!({"role":"assistant","tool_calls":[
        {"type":"function","id":"call_1","function":{"name":"lookup","arguments":"{}"}}
    ]});
    let result = json!({"role":"tool","tool_call_id":"call_1","content":"ok"});
    let orphan = json!({"role":"tool","tool_call_id":"call_unknown","content":"ok"});
    for messages in [
        vec![result.clone(), call.clone()],
        vec![call.clone(), orphan],
        vec![call, result.clone(), result],
    ] {
        let body = json!({"model":"m","messages":messages});
        let error =
            decode_chat_completions_request(&serde_json::to_vec(&body).unwrap()).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
        assert!(error.message().contains("function call"));
    }
}

#[test]
fn chat_media_urls_require_valid_http_syntax() {
    for url in [
        "https://exam\tple.test/image.png",
        "https://example.test/im\nage.png",
        "https://example.test/image.png?q=\u{0085}",
        "https://example.test:70000/image.png",
        "https://[invalid]/image.png",
        "https://example.test/image%2Q.png",
        "ftp://example.test/image.png",
    ] {
        let body = json!({"model":"m","messages":[{"role":"user","content":[{
            "type":"image_url","image_url":{"url":url}
        }]}]});
        let error =
            decode_chat_completions_request(&serde_json::to_vec(&body).unwrap()).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput, "{url:?}");
    }
    let url = "HTTPS://[2001:db8::1]:443/image%20file.png?signature=a%2Bb%3D#view";
    let body = json!({"model":"m","messages":[{"role":"user","content":[{
        "type":"image_url","image_url":{"url":url}
    }]}]});
    let decoded = decode_chat_completions_request(&serde_json::to_vec(&body).unwrap()).unwrap();
    assert!(
        matches!(decoded.request.messages[0].content()[0].content(), ContentPart::Media(media)
        if matches!(&media.data, MediaData::Url(actual) if actual == url))
    );
}

#[test]
fn chat_json_round_trips_portable_output_and_ignores_opaque_payloads() {
    let call = ToolCall::local("call_1", "lookup", json!({"id": 1})).unwrap();
    let refusal = ContentPart::Refusal {
        reason: Some("No access".to_owned()),
    };
    let reasoning = ContentPart::Reasoning {
        text: "A summary".to_owned(),
    };
    let response = LanguageResponse::completed(
        vec![
            ContentPart::text("first"),
            ContentPart::ProviderOpaque(gemini_part()),
            ContentPart::text(" second"),
            reasoning.clone(),
            refusal.clone(),
            ContentPart::ToolCall(call.clone()),
        ],
        LanguageCompletionReason::ToolCalls,
        Usage::default()
            .with_input_tokens(0)
            .with_reasoning_tokens(2)
            .with_provider_value("raw", "PRIVATE_USAGE"),
    )
    .unwrap()
    .with_id("chatcmpl_upstream");
    let wire = encode_chat_completions_response(&response, model().as_str()).unwrap();
    assert_eq!(wire["id"], "chatcmpl_upstream");
    assert_eq!(wire["object"], "chat.completion");
    assert!(wire["created"].as_u64().unwrap() > 0);
    assert_eq!(wire["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(wire["usage"]["prompt_tokens"], 0);
    assert!(wire["usage"].get("completion_tokens").is_none());
    assert_eq!(
        wire["usage"]["completion_tokens_details"]["reasoning_tokens"],
        2
    );
    assert!(!wire.to_string().contains("PRIVATE_"));
    let decoded = decode_response(
        &scope(),
        &model(),
        &serde_json::to_vec(&wire).unwrap(),
        &ChatCompletionsDialect::openai_compatible(),
    )
    .unwrap();
    assert_eq!(
        decoded.content(),
        [
            reasoning,
            ContentPart::text("first second"),
            refusal,
            ContentPart::ToolCall(call)
        ]
    );
    assert_eq!(decoded.termination(), response.termination());
    assert_eq!(decoded.usage().input_tokens_opt(), Some(0));
    assert_eq!(decoded.usage().output_tokens_opt(), None);
}

#[test]
fn chat_json_round_trips_refusal_and_incomplete_without_inventing_usage() {
    for (response, finish_reason) in [
        (
            LanguageResponse::completed(
                vec![],
                LanguageCompletionReason::Refusal,
                Usage::default(),
            )
            .unwrap(),
            "stop",
        ),
        (
            LanguageResponse::incomplete(
                vec![],
                LanguageIncompleteReason::MaxOutputTokens,
                Usage::default(),
            )
            .unwrap(),
            "length",
        ),
        (
            LanguageResponse::incomplete(
                vec![],
                LanguageIncompleteReason::ContentFilter,
                Usage::default(),
            )
            .unwrap(),
            "content_filter",
        ),
    ] {
        let wire = encode_chat_completions_response(&response, model().as_str()).unwrap();
        assert!(wire["id"].as_str().unwrap().starts_with("chatcmpl-"));
        assert_eq!(wire["choices"][0]["finish_reason"], finish_reason);
        assert!(wire.get("usage").is_none());
        let decoded = decode_response(
            &scope(),
            &model(),
            &serde_json::to_vec(&wire).unwrap(),
            &reasoning_dialect(),
        )
        .unwrap();
        assert_eq!(decoded.termination(), response.termination());
    }
}

#[test]
fn chat_json_omits_truncated_tool_arguments_only_at_the_output_limit() {
    let mut wire = json!({
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": "Some output",
                "tool_calls": [
                    {"id": "valid", "type": "function", "function": {"name": "lookup", "arguments": "{}"}},
                    {"id": "truncated", "type": "function", "function": {"name": "lookup", "arguments": "{\"key\":"}}
                ]
            },
            "finish_reason": "length"
        }],
        "usage": {"completion_tokens": 10}
    });
    let decode = |wire: &Value| {
        decode_response(
            &scope(),
            &model(),
            &serde_json::to_vec(wire).unwrap(),
            &reasoning_dialect(),
        )
    };
    let response = decode(&wire).unwrap();
    assert_eq!(response.output_text().as_deref(), Some("Some output"));
    assert_eq!(response.usage().output_tokens_opt(), Some(10));
    assert_eq!(
        response.termination(),
        &LanguageTermination::Incomplete(LanguageIncompleteReason::MaxOutputTokens)
    );
    assert!(matches!(
        response.content(),
        [ContentPart::Text { .. }, ContentPart::ToolCall(call)] if call.id() == "valid"
    ));

    wire["choices"][0]["finish_reason"] = json!("tool_calls");
    assert_eq!(decode(&wire).unwrap_err().kind(), ErrorKind::Protocol);
}

#[test]
fn chat_sse_round_trips_truncated_tool_arguments_only_at_the_output_limit() {
    let mut encoder = ChatCompletionsSseEncoder::new();
    let mut decoder = ChatCompletionsStreamDecoder::new(scope(), model(), reasoning_dialect());
    let mut strict_decoder =
        ChatCompletionsStreamDecoder::new(scope(), model(), reasoning_dialect());
    let valid_call = ToolCall::local("valid", "lookup", json!({})).unwrap();
    for event in [
        LanguageStreamEvent::Started {
            id: None,
            model: Some(model()),
        },
        LanguageStreamEvent::TextStart { id: "text".into() },
        LanguageStreamEvent::TextDelta {
            id: "text".into(),
            delta: "Some output".into(),
        },
        LanguageStreamEvent::TextEnd { id: "text".into() },
        LanguageStreamEvent::ToolCall(valid_call.clone()),
        LanguageStreamEvent::ToolInputStart {
            id: "truncated".into(),
            name: "lookup".into(),
            owner: ExecutionOwner::Local,
        },
        LanguageStreamEvent::ToolInputDelta {
            id: "truncated".into(),
            delta: "{\"key\":".into(),
        },
    ] {
        for frame in encoder.encode(&event).unwrap() {
            decoder.decode(sse_data(&frame)).unwrap();
            strict_decoder.decode(sse_data(&frame)).unwrap();
        }
    }
    let strict = LanguageResponse::completed(
        vec![ContentPart::ToolCall(valid_call)],
        LanguageCompletionReason::ToolCalls,
        Usage::default(),
    )
    .unwrap();
    assert_eq!(
        encoder
            .encode(&LanguageStreamEvent::Terminal(StreamTerminal::Completed {
                response: Box::new(strict)
            }))
            .unwrap_err()
            .kind(),
        ErrorKind::ProtocolViolation
    );
    strict_decoder
        .decode(r#"{"choices":[{"index":0,"finish_reason":"tool_calls"}]}"#)
        .unwrap();
    assert_eq!(
        strict_decoder.decode("[DONE]").unwrap_err().kind(),
        ErrorKind::Protocol
    );

    let truncated = LanguageResponse::incomplete(
        vec![
            ContentPart::text("Some output"),
            ContentPart::ToolCall(ToolCall::local("truncated", "lookup", json!({})).unwrap()),
        ],
        LanguageIncompleteReason::MaxOutputTokens,
        Usage::default().with_output_tokens(10),
    )
    .unwrap();
    let events: Vec<_> = encoder
        .encode(&LanguageStreamEvent::Terminal(StreamTerminal::Completed {
            response: Box::new(truncated),
        }))
        .unwrap()
        .iter()
        .flat_map(|frame| decoder.decode(sse_data(frame)).unwrap())
        .collect();
    let calls: Vec<_> = events
        .iter()
        .filter_map(|event| match event {
            LanguageStreamEvent::ToolCall(call) => Some(call.id()),
            _ => None,
        })
        .collect();
    assert_eq!(calls, ["valid"]);
    let Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response })) = events.last()
    else {
        panic!("expected length terminal");
    };
    assert_eq!(response.output_text().as_deref(), Some("Some output"));
    assert_eq!(response.usage().output_tokens_opt(), Some(10));
    assert_eq!(
        response.termination(),
        &LanguageTermination::Incomplete(LanguageIncompleteReason::MaxOutputTokens)
    );
    assert!(matches!(
        response.content(),
        [ContentPart::Text { .. }, ContentPart::ToolCall(call)] if call.id() == "valid"
    ));
}

#[test]
fn chat_in_band_failed_and_cancelled_terminals_keep_delivered_text_reasoning_and_usage() {
    for code in ["server_error", "cancelled"] {
        let mut decoder = ChatCompletionsStreamDecoder::new(scope(), model(), reasoning_dialect());
        decoder
            .decode(r#"{"choices":[{"index":0,"delta":{"reasoning_content":"Think "}}]}"#)
            .unwrap();
        let delivered = decoder.decode(r#"{"usage":{"prompt_tokens":0,"completion_tokens":4,"private_detail":"PRIVATE_USAGE"},"choices":[{"index":0,"delta":{"content":"Some output","reasoning_content":"first","tool_calls":[{"index":0,"id":"unconfirmed","function":{"name":"lookup","arguments":"{}"}}]}}]}"#).unwrap();
        assert!(
            delivered
                .iter()
                .any(|event| matches!(event, LanguageStreamEvent::ToolInputDelta { .. }))
        );
        let terminal = decoder
            .decode(&json!({"error":{"code":code,"message":"PRIVATE_ERROR"}}).to_string())
            .unwrap();
        let partial = match terminal.as_slice() {
            [
                LanguageStreamEvent::Terminal(StreamTerminal::Failed {
                    error,
                    partial: Some(partial),
                }),
            ] if code == "server_error" => {
                assert_eq!(error.kind(), ErrorKind::Unavailable);
                partial
            }
            [
                LanguageStreamEvent::Terminal(StreamTerminal::Cancelled {
                    reason,
                    partial: Some(partial),
                }),
            ] if code == "cancelled" => {
                assert!(!reason.contains("PRIVATE_ERROR"));
                partial
            }
            _ => panic!("unexpected terminal: {terminal:?}"),
        };
        assert_eq!(
            partial.content(),
            [
                PartialLanguageOutputPart::Reasoning {
                    text: "Think first".into()
                },
                PartialLanguageOutputPart::Text {
                    text: "Some output".into()
                },
            ]
        );
        assert_eq!(partial.usage().input_tokens_opt(), Some(0));
        assert_eq!(partial.usage().output_tokens_opt(), Some(4));
        assert!(partial.usage().provider.is_empty());
        assert!(decoder.terminal_seen());
        assert!(decoder.finish().unwrap().is_empty());
    }
}

#[test]
fn chat_failed_partial_output_respects_encoded_byte_and_utf8_boundaries() {
    let text = "é\u{1}\n".repeat(DEFAULT_PARTIAL_LANGUAGE_OUTPUT_ITEM_BYTE_LIMIT / 4);
    let mut decoder = ChatCompletionsStreamDecoder::new(scope(), model(), reasoning_dialect());
    decoder
        .decode(
            &json!({"choices":[{"index":0,"delta":{"content":text,"reasoning_content":"keep"}}]})
                .to_string(),
        )
        .unwrap();
    let terminal = decoder
        .decode(r#"{"error":{"code":"server_error"}}"#)
        .unwrap();
    let [
        LanguageStreamEvent::Terminal(StreamTerminal::Failed {
            partial: Some(partial),
            ..
        }),
    ] = terminal.as_slice()
    else {
        panic!("expected bounded partial output");
    };
    partial.validate().unwrap();
    let [
        PartialLanguageOutputPart::Reasoning { text: reasoning },
        PartialLanguageOutputPart::Text { text: prefix },
    ] = partial.content()
    else {
        panic!("expected both text and reasoning");
    };
    assert!(!prefix.is_empty());
    assert!(prefix.len() < text.len());
    assert!(text.starts_with(prefix));
    assert_eq!(reasoning, "keep");
}

#[test]
fn chat_json_type_errors_redact_values_from_error_sources() {
    const PRIVATE: &str = "PRIVATE_JSON_VALUE";
    let response = decode_response(
        &scope(),
        &model(),
        br#"{"choices":[{"index":"PRIVATE_JSON_VALUE","message":{},"finish_reason":"stop"}]}"#,
        &reasoning_dialect(),
    )
    .unwrap_err();
    let mut decoder = ChatCompletionsStreamDecoder::new(scope(), model(), reasoning_dialect());
    let stream = decoder
        .decode(r#"{"choices":[{"index":"PRIVATE_JSON_VALUE","delta":{}}]}"#)
        .unwrap_err();
    for error in [response, stream] {
        assert_eq!(error.kind(), ErrorKind::Protocol);
        assert!(!format!("{error:?} {error}").contains(PRIVATE));
        let mut source = error.source();
        while let Some(cause) = source {
            assert!(!format!("{cause:?} {cause}").contains(PRIVATE));
            source = cause.source();
        }
        let cause = error.sensitive_source().unwrap().expose();
        assert!(!format!("{cause:?} {cause}").contains(PRIVATE));
        assert!(cause.to_string().contains("JSON Data error at line"));
    }
}

#[test]
fn chat_sse_rate_limit_and_cancellation_round_trip_as_typed_terminals() {
    for terminal in [
        StreamTerminal::Failed {
            error: Error::new(ErrorKind::RateLimited, "rate limit"),
            partial: None,
        },
        StreamTerminal::Cancelled {
            reason: "cancelled".into(),
            partial: None,
        },
    ] {
        let mut encoder = ChatCompletionsSseEncoder::new();
        let mut decoder = ChatCompletionsStreamDecoder::new(scope(), model(), reasoning_dialect());
        for frame in encoder
            .encode(&LanguageStreamEvent::Started {
                id: None,
                model: Some(model()),
            })
            .unwrap()
        {
            decoder.decode(sse_data(&frame)).unwrap();
        }
        let expect_cancelled = matches!(&terminal, StreamTerminal::Cancelled { .. });
        let frames = encoder
            .encode(&LanguageStreamEvent::Terminal(terminal))
            .unwrap();
        let decoded = decoder.decode(sse_data(&frames[0])).unwrap();
        if expect_cancelled {
            assert!(matches!(
                decoded.as_slice(),
                [LanguageStreamEvent::Terminal(StreamTerminal::Cancelled {
                    partial: None,
                    ..
                })]
            ));
        } else {
            assert!(
                matches!(decoded.as_slice(), [LanguageStreamEvent::Terminal(StreamTerminal::Failed { error, partial: None })] if error.kind() == ErrorKind::RateLimited)
            );
        }
        assert_eq!(sse_data(&frames[1]), "[DONE]");
        assert!(decoder.terminal_seen());
        assert!(decoder.finish().unwrap().is_empty());
    }
}

#[test]
fn chat_sse_unavailable_errors_round_trip_with_openai_provider_codes() {
    use siumai_core::{PublicDiagnosticText, ResponseDiagnostics};

    for (provider_code, expected) in [
        (Some("server_is_overloaded"), "server_is_overloaded"),
        (Some("server_error"), "server_error"),
        (None, "server_error"),
    ] {
        let mut error = Error::new(ErrorKind::Unavailable, "PRIVATE_UPSTREAM_DETAIL");
        if let Some(code) = provider_code {
            error = error.with_diagnostics(
                ResponseDiagnostics::default()
                    .with_provider_code(PublicDiagnosticText::new(code).unwrap()),
            );
        }
        let mut encoder = ChatCompletionsSseEncoder::new();
        let mut decoder = ChatCompletionsStreamDecoder::new(scope(), model(), reasoning_dialect());
        for frame in encoder
            .encode(&LanguageStreamEvent::Started {
                id: None,
                model: Some(model()),
            })
            .unwrap()
        {
            decoder.decode(sse_data(&frame)).unwrap();
        }
        let frames = encoder
            .encode(&LanguageStreamEvent::Terminal(StreamTerminal::Failed {
                error,
                partial: None,
            }))
            .unwrap();
        let data = sse_data(&frames[0]);
        assert!(!data.contains("PRIVATE_UPSTREAM_DETAIL"));
        let events = decoder.decode(data).unwrap();
        assert!(
            matches!(events.as_slice(), [LanguageStreamEvent::Terminal(StreamTerminal::Failed { error, partial: None })]
            if error.kind() == ErrorKind::Unavailable && error.provider_code() == Some(expected))
        );
        assert_eq!(sse_data(&frames[1]), "[DONE]");
    }
}

#[test]
fn chat_audio_usage_round_trips_through_json_and_sse() {
    let usage = Usage::default()
        .with_audio_input_tokens(3)
        .with_output_tokens(12)
        .with_audio_output_tokens(5)
        .with_reasoning_tokens(2);
    let response =
        LanguageResponse::completed(vec![], LanguageCompletionReason::Stop, usage).unwrap();
    let json_response = encode_chat_completions_response(&response, model().as_str()).unwrap();
    assert_eq!(
        json_response["usage"]["prompt_tokens_details"]["audio_tokens"],
        3
    );
    let decoded = decode_response(
        &scope(),
        &model(),
        &serde_json::to_vec(&json_response).unwrap(),
        &reasoning_dialect(),
    )
    .unwrap();
    assert_eq!(decoded.usage().audio_input_tokens, UsageValue::Known(3));
    assert_eq!(decoded.usage().audio_output_tokens, UsageValue::Known(5));
    assert_eq!(decoded.usage().text_output_tokens(), UsageValue::Known(5));

    let mut encoder = ChatCompletionsSseEncoder::new();
    let mut decoder = ChatCompletionsStreamDecoder::new(scope(), model(), reasoning_dialect());
    for frame in encoder
        .encode(&LanguageStreamEvent::Started {
            id: None,
            model: Some(model()),
        })
        .unwrap()
    {
        decoder.decode(sse_data(&frame)).unwrap();
    }
    let frames = encoder
        .encode(&LanguageStreamEvent::Usage(UsageUpdate::snapshot(
            Usage::default().with_audio_input_tokens(0),
        )))
        .unwrap();
    assert_eq!(frames.len(), 1);
    let decoded = decoder.decode(sse_data(&frames[0])).unwrap();
    assert!(
        matches!(decoded.as_slice(), [LanguageStreamEvent::Usage(update)] if update.usage().audio_input_tokens == UsageValue::Known(0))
    );
    let frames = encoder
        .encode(&LanguageStreamEvent::Terminal(StreamTerminal::Completed {
            response: Box::new(response),
        }))
        .unwrap();
    let mut events = frames
        .iter()
        .flat_map(|frame| decoder.decode(sse_data(frame)).unwrap());
    let Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response })) =
        events.find(|event| event.terminal().is_some())
    else {
        panic!("expected completed terminal");
    };
    assert_eq!(response.usage().audio_input_tokens, UsageValue::Known(3));
    assert_eq!(response.usage().audio_output_tokens, UsageValue::Known(5));
    assert_eq!(response.usage().text_output_tokens(), UsageValue::Known(5));
}

#[test]
fn chat_preserves_unknown_text_usage_when_audio_output_has_no_token_count() {
    let response = decode_response(
        &scope(),
        &model(),
        br#"{"choices":[{"index":0,"message":{"content":"hi","audio":{"id":"audio-1"}},"finish_reason":"stop"}],"usage":{"completion_tokens":8,"completion_tokens_details":{"reasoning_tokens":2}}}"#,
        &reasoning_dialect(),
    )
    .unwrap();
    assert_eq!(response.usage().audio_output_tokens, UsageValue::Unknown);
    assert_eq!(response.usage().text_output_tokens(), UsageValue::Unknown);

    let mut decoder = ChatCompletionsStreamDecoder::new(scope(), model(), reasoning_dialect());
    decoder.decode(r#"{"choices":[{"index":0,"delta":{"content":"hi","audio":{"id":"audio-1"}},"finish_reason":"stop"}]}"#).unwrap();
    let usage = decoder.decode(r#"{"choices":[],"usage":{"completion_tokens":8,"completion_tokens_details":{"reasoning_tokens":2}}}"#).unwrap();
    assert!(
        matches!(usage.as_slice(), [LanguageStreamEvent::Usage(update)] if update.usage().text_output_tokens() == UsageValue::Unknown)
    );
    let terminal = decoder.decode("[DONE]").unwrap();
    assert!(matches!(
        terminal.as_slice(),
        [.., LanguageStreamEvent::Terminal(StreamTerminal::Completed { response })]
            if response.usage().text_output_tokens() == UsageValue::Unknown
    ));
}

#[test]
fn chat_sse_ignores_foreign_events_and_keeps_terminal_only_text() {
    let id = "part-1".to_owned();
    let reasoning_id = "reason-1".to_owned();
    let response = LanguageResponse::completed(
        vec![
            ContentPart::Reasoning {
                text: "thinking".to_owned(),
            },
            ContentPart::text("first second"),
            ContentPart::ProviderOpaque(gemini_part()),
        ],
        LanguageCompletionReason::Stop,
        Usage::default(),
    )
    .unwrap();
    let events = [
        LanguageStreamEvent::Started {
            id: None,
            model: Some(model()),
        },
        LanguageStreamEvent::ReasoningStart {
            id: reasoning_id.clone(),
        },
        LanguageStreamEvent::ReasoningDelta {
            id: reasoning_id.clone(),
            delta: "thinking".to_owned(),
        },
        LanguageStreamEvent::ReasoningEnd { id: reasoning_id },
        LanguageStreamEvent::TextStart { id: id.clone() },
        LanguageStreamEvent::TextDelta {
            id: id.clone(),
            delta: "first".to_owned(),
        },
        LanguageStreamEvent::TextEnd { id },
        LanguageStreamEvent::ProviderOpaque(gemini_part()),
        LanguageStreamEvent::Terminal(StreamTerminal::Completed {
            response: Box::new(response),
        }),
    ];
    let mut encoder = ChatCompletionsSseEncoder::new();
    let mut decoder = ChatCompletionsStreamDecoder::new(
        scope(),
        model(),
        ChatCompletionsDialect::openai_compatible(),
    );
    let mut terminal = Vec::new();
    for event in events {
        let frames = encoder.encode(&event).unwrap();
        if matches!(event, LanguageStreamEvent::ProviderOpaque(_)) {
            assert!(frames.is_empty());
        }
        for frame in frames {
            let frame = std::str::from_utf8(&frame).unwrap();
            assert!(!frame.contains("PRIVATE_SIGNATURE"));
            let data = frame
                .strip_prefix("data: ")
                .unwrap()
                .strip_suffix("\n\n")
                .unwrap();
            terminal.extend(decoder.decode(data).unwrap().into_iter().filter_map(
                |event| match event {
                    LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }) => {
                        Some(response)
                    }
                    _ => None,
                },
            ));
        }
    }
    assert_eq!(terminal.len(), 1);
    assert_eq!(terminal[0].output_text().as_deref(), Some("first second"));
    assert!(
        matches!(&terminal[0].content()[0], ContentPart::Reasoning { text } if text == "thinking")
    );
    assert!(encoder.finish().is_ok());
}

#[test]
fn chat_sse_round_trips_empty_refusal_once() {
    for content in [Vec::new(), vec![ContentPart::Refusal { reason: None }; 2]] {
        let mut encoder = ChatCompletionsSseEncoder::new();
        let mut decoder = ChatCompletionsStreamDecoder::new(scope(), model(), reasoning_dialect());
        let response = LanguageResponse::completed(
            content,
            LanguageCompletionReason::Refusal,
            Usage::default(),
        )
        .unwrap();
        let mut refusals = 0;
        let mut terminations = Vec::new();
        for event in [
            LanguageStreamEvent::Started {
                id: None,
                model: Some(model()),
            },
            LanguageStreamEvent::Terminal(StreamTerminal::Completed {
                response: Box::new(response),
            }),
        ] {
            for frame in encoder.encode(&event).unwrap() {
                let data = std::str::from_utf8(&frame).unwrap().trim_end();
                for event in decoder
                    .decode(data.strip_prefix("data: ").unwrap())
                    .unwrap()
                {
                    match event {
                        LanguageStreamEvent::Refusal { .. } => refusals += 1,
                        LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }) => {
                            terminations.push(response.termination().clone());
                        }
                        _ => {}
                    }
                }
            }
        }
        assert_eq!(refusals, 1);
        assert_eq!(
            terminations,
            [LanguageTermination::Completed(
                LanguageCompletionReason::Refusal
            )]
        );
    }
}

#[test]
fn chat_json_rejects_duplicate_tool_ids_and_oversized_encoded_output() {
    let call = ToolCall::local("call_1", "lookup", Value::Null).unwrap();
    let response = LanguageResponse::completed(
        vec![
            ContentPart::ToolCall(call.clone()),
            ContentPart::ToolCall(call),
        ],
        LanguageCompletionReason::ToolCalls,
        Usage::default(),
    )
    .unwrap();
    assert_eq!(
        encode_chat_completions_response(&response, "model")
            .unwrap_err()
            .kind(),
        ErrorKind::ProtocolViolation
    );
    let large_text = "\u{0}".repeat(1_400_000);
    let response = LanguageResponse::completed(
        vec![ContentPart::text(large_text)],
        LanguageCompletionReason::Stop,
        Usage::default(),
    )
    .unwrap();
    assert_eq!(
        encode_chat_completions_response(&response, "model")
            .unwrap_err()
            .kind(),
        ErrorKind::ResponseLimit
    );
}

fn decode_chat_message(
    message: &Value,
    dialect: &ChatCompletionsDialect,
) -> Result<LanguageResponse, Error> {
    let body = json!({"choices":[{"index":0,"message":message,"finish_reason":"stop"}]});
    decode_response(
        &scope(),
        &model(),
        &serde_json::to_vec(&body).unwrap(),
        dialect,
    )
}

#[test]
fn compatible_reasoning_uses_one_ordered_nonempty_string_in_json_and_sse() {
    let dialect = ChatCompletionsDialect::openai_compatible();
    for (mut message, expected) in [
        (json!({"reasoning_content":"primary"}), Some("primary")),
        (json!({"reasoning":"alias"}), Some("alias")),
        (
            json!({"reasoning":"alias","reasoning_content":"primary"}),
            Some("primary"),
        ),
        (
            json!({"reasoning_content":null,"reasoning":"alias"}),
            Some("alias"),
        ),
        (
            json!({"reasoning_content":"","reasoning":"alias"}),
            Some("alias"),
        ),
        (
            json!({"reasoning_content":{},"reasoning":"alias"}),
            Some("alias"),
        ),
        (
            json!({"reasoning_content":[],"reasoning":"alias"}),
            Some("alias"),
        ),
        (
            json!({"reasoning_content":42,"reasoning":"alias"}),
            Some("alias"),
        ),
        (
            json!({"reasoning_content":" ","reasoning":"alias"}),
            Some(" "),
        ),
        (json!({"reasoning_content":"","reasoning":""}), None),
        (json!({"reasoning":{"text":"ignored"}}), None),
    ] {
        message["content"] = json!("answer");
        message["tool_calls"] = Value::Null;
        message["function_call"] = Value::Null;
        let response = decode_chat_message(&message, &dialect).unwrap();
        let mut parts = Vec::new();
        if let Some(text) = expected {
            parts.push(ContentPart::Reasoning { text: text.into() });
        }
        parts.push(ContentPart::text("answer"));
        assert_eq!(response.content(), parts);
        let mut stream = ChatCompletionsStreamDecoder::new(scope(), model(), dialect.clone());
        let events = stream
            .decode(
                &json!({"choices":[{"index":0,"delta":message,"finish_reason":"stop"}]})
                    .to_string(),
            )
            .unwrap();
        let deltas: Vec<_> = events
            .iter()
            .filter_map(|event| match event {
                LanguageStreamEvent::ReasoningDelta { delta, .. }
                | LanguageStreamEvent::TextDelta { delta, .. } => Some(delta.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(
            deltas,
            expected.into_iter().chain(["answer"]).collect::<Vec<_>>()
        );
        let end = stream.decode("[DONE]").unwrap();
        assert!(
            matches!(end.last(), Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed {response})) if response.content() == parts)
        );
    }
}

#[test]
fn strict_reasoning_and_legacy_function_calls_fail_in_json_and_sse() {
    let compatible = ChatCompletionsDialect::openai_compatible();
    let strict = compatible
        .clone()
        .with_reasoning_output_field(WireFieldName::new("reasoning").unwrap());
    for (dialect, message, kind) in [
        (strict, json!({"reasoning":{}}), ErrorKind::Protocol),
        (
            compatible,
            json!({"function_call":{"name":"lookup","arguments":"{}"}}),
            ErrorKind::Unsupported,
        ),
    ] {
        let error = decode_chat_message(&message, &dialect).unwrap_err();
        assert_eq!(error.kind(), kind);
        let mut stream = ChatCompletionsStreamDecoder::new(scope(), model(), dialect);
        let error = stream
            .decode(
                &json!({"choices":[{"index":0,"delta":message,"finish_reason":"function_call"}]})
                    .to_string(),
            )
            .unwrap_err();
        assert_eq!(error.kind(), kind);
    }
}

#[test]
fn empty_chat_deltas_do_not_start_lanes_or_drop_usage_and_whitespace() {
    let mut stream = ChatCompletionsStreamDecoder::new(
        scope(),
        model(),
        ChatCompletionsDialect::openai_compatible(),
    );
    let first = stream
        .decode(r#"{"choices":[{"index":0,"delta":{"content":"","reasoning_content":"Think"}}]}"#)
        .unwrap();
    assert!(matches!(first.as_slice(), [
            LanguageStreamEvent::Started { .. },
            LanguageStreamEvent::ReasoningStart { .. },
            LanguageStreamEvent::ReasoningDelta { delta, .. }
        ] if delta == "Think"));
    let next = stream
        .decode(r#"{"choices":[{"index":0,"delta":{"content":" ","reasoning_content":"\n"}}]}"#)
        .unwrap();
    assert!(matches!(next.as_slice(), [
            LanguageStreamEvent::ReasoningDelta { delta: reasoning, .. },
            LanguageStreamEvent::TextStart { .. },
            LanguageStreamEvent::TextDelta { delta, .. }
        ] if reasoning == "\n" && delta == " "));
    assert!(
        stream
            .decode(r#"{"choices":[{"index":0,"delta":{"content":"","reasoning_content":""}}]}"#)
            .unwrap()
            .is_empty()
    );
    stream
        .decode(r#"{"choices":[{"index":0,"delta":null,"finish_reason":"stop"}]}"#)
        .unwrap();
    stream
        .decode(r#"{"choices":null,"usage":{"completion_tokens":3}}"#)
        .unwrap();
    let end = stream.decode("[DONE]").unwrap();
    assert!(
        matches!(end.last(), Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed {response})) if response.usage().output_tokens == UsageValue::Known(3))
    );
}

#[test]
fn empty_deltas_keep_annotations_and_finish_reason() {
    let mut stream = ChatCompletionsStreamDecoder::new(
        scope(),
        model(),
        ChatCompletionsDialect::openai_compatible(),
    );
    let mut frame: Value = serde_json::from_str(chat_search_frames().next().unwrap()).unwrap();
    let choice = &mut frame["choices"][0];
    choice["delta"]["content"] = json!("");
    choice["delta"]["reasoning_content"] = json!("");
    choice["finish_reason"] = json!("stop");
    stream
        .decode(r#"{"choices":[{"index":0,"delta":{"content":"0123456789"}}]}"#)
        .unwrap();
    let events = stream.decode(&frame.to_string()).unwrap();
    assert!(events.is_empty());
    let events = stream.decode("[DONE]").unwrap();
    assert!(
        events
            .iter()
            .any(|event| matches!(event, LanguageStreamEvent::Citation(_)))
    );
}

#[test]
fn reasoning_and_tools_round_trip_through_projected_assistant_history() {
    use siumai_core::{LanguageRequest, Message, ToolResult};
    let dialect = ChatCompletionsDialect::openai_compatible();
    let mut body = json!({"choices":[{"index":0,"finish_reason":"tool_calls","message": {
        "reasoning":"plan", "tool_calls":[{"id":"call_1","type":"function","function":{"name":"lookup","arguments":"{}"}}]
    }}]});
    let decode = |body: &Value| {
        decode_response(
            &scope(),
            &model(),
            &serde_json::to_vec(body).unwrap(),
            &dialect,
        )
    };
    let response = decode(&body).unwrap();
    let history = response.project_assistant_history().into_message().unwrap();
    let request = LanguageRequest::new(vec![
        Message::assistant("previous"),
        Message::user("next"),
        history,
        Message::tool_result(ToolResult {
            call_id: "call_1".into(),
            name: "lookup".into(),
            outcome: ToolOutcome::Success {
                value: json!("found"),
            },
        }),
    ]);
    let wire = encode_request(
        &scope(),
        &model(),
        &request,
        false,
        &dialect,
        &BTreeMap::new(),
    )
    .unwrap();
    assert!(wire["messages"][0].get("reasoning_content").is_none());
    assert_eq!(wire["messages"][2]["reasoning_content"], "plan");
    assert_eq!(wire["messages"][2]["tool_calls"][0]["id"], "call_1");
    assert_eq!(wire["messages"][3]["tool_call_id"], "call_1");
    let omit = dialect.clone().without_reasoning_input_field();
    let omitted =
        encode_request(&scope(), &model(), &request, false, &omit, &BTreeMap::new()).unwrap();
    assert!(omitted["messages"][2].get("reasoning_content").is_none());
    assert_eq!(
        omitted["messages"][2]["tool_calls"],
        wire["messages"][2]["tool_calls"]
    );
    assert_eq!(omitted["messages"][3], wire["messages"][3]);
    body["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = Value::Null;
    assert_eq!(decode(&body).unwrap_err().kind(), ErrorKind::Protocol);
    body["choices"] = Value::Null;
    assert_eq!(decode(&body).unwrap_err().kind(), ErrorKind::Protocol);
}

#[test]
fn inbound_reasoning_alias_precedes_assistant_text() {
    for (primary, fallback, expected) in [
        (Value::Null, json!("alias"), "alias"),
        (json!(""), json!("alias"), "alias"),
        (json!({}), json!("alias"), "alias"),
        (json!("primary"), json!([]), "primary"),
        (json!("primary"), json!("alias"), "primary"),
        (json!(" "), json!("alias"), " "),
        (json!(false), json!("\n"), "\n"),
    ] {
        let body = json!({"model":"test","messages":[{"role":"assistant","content":"answer","reasoning_content":primary,"reasoning":fallback}]});
        let decoded = decode_chat_completions_request(&serde_json::to_vec(&body).unwrap()).unwrap();
        let parts = decoded.request.messages[0].content();
        assert!(matches!(parts[0].content(),ContentPart::Reasoning {text} if text == expected));
        assert_eq!(parts[1].content(), &ContentPart::text("answer"));
        assert_eq!(parts.len(), 2);
    }
}

#[test]
fn disabled_reasoning_replay_keeps_second_turn_plain_history_encodable() {
    use siumai_core::{LanguageRequest, Message};
    let dialect = ChatCompletionsDialect::openai_compatible().without_reasoning_input_field();
    for content in [json!("answer"), Value::Null] {
        let response =
            decode_chat_message(&json!({"content": content,"reasoning":"draft"}), &dialect)
                .unwrap();
        let history = response.project_assistant_history().into_message().unwrap();
        let request = LanguageRequest::new(vec![
            Message::user("first"),
            history,
            Message::user("second"),
        ]);
        let wire = encode_request(
            &scope(),
            &model(),
            &request,
            false,
            &dialect,
            &BTreeMap::new(),
        )
        .unwrap();
        assert_eq!(
            wire["messages"][1],
            json!({"role":"assistant","content":content.as_str().unwrap_or_default()})
        );
        assert_eq!(wire["messages"][2]["content"], "second");
    }
}

#[test]
fn legacy_finish_and_missing_tool_calls_fail_in_json_and_sse() {
    for (reason, kind) in [
        ("function_call", ErrorKind::Unsupported),
        ("tool_calls", ErrorKind::Protocol),
    ] {
        for message in [
            json!({}),
            json!({"tool_calls":null}),
            json!({"tool_calls":[]}),
        ] {
            let body = json!({"choices":[{"index":0,"message":message,"finish_reason":reason}]});
            let dialect = ChatCompletionsDialect::openai_compatible();
            assert_eq!(
                decode_response(&scope(), &model(), body.to_string().as_bytes(), &dialect)
                    .unwrap_err()
                    .kind(),
                kind
            );
            let mut stream = ChatCompletionsStreamDecoder::new(scope(), model(), dialect);
            let frame = json!({"choices":[{"index":0,"delta":message,"finish_reason":reason}]});
            let error = stream
                .decode(&frame.to_string())
                .and_then(|_| stream.decode("[DONE]"))
                .unwrap_err();
            assert_eq!(error.kind(), kind);
        }
    }
}
