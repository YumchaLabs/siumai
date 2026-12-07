use std::collections::BTreeMap;

use serde_json::{Value, json};
use siumai_core::{
    ContentPart, ErrorKind, LanguageCompletionReason, LanguageIncompleteReason, LanguageResponse,
    LanguageStreamEvent, LanguageTermination, MediaData, MessageRole, ModelId, OpaqueProviderItem,
    ProtocolId, ProviderId, ProviderProvenance, ProviderScope, ReasoningEffort, ReplayDomain,
    ReplayDomainId, StreamTerminal, ToolCall, ToolChoice, ToolOutcome, Usage,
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
    let bytes = include_bytes!("fixtures/chat_completions/web-search-response.json");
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
        ("end_index", json!(11)),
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
}

fn chat_search_frames() -> impl Iterator<Item = &'static str> {
    include_str!("fixtures/chat_completions/web-search-stream.sse")
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
}

#[test]
fn chat_search_stream_decodes_nested_url_citations_and_preserves_them_in_the_terminal() {
    let expected = decode_response(
        &scope(),
        &model(),
        include_bytes!("fixtures/chat_completions/web-search-response.json"),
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
fn chat_search_stream_rejects_citations_outside_the_final_text_and_bounds_buffers() {
    let mut stream =
        ChatCompletionsStreamDecoder::new(scope(), model(), ChatCompletionsDialect::generic());
    let mut invalid: Value = serde_json::from_str(chat_search_frames().next().unwrap()).unwrap();
    invalid["choices"][0]["delta"]["annotations"][0]["url_citation"]["end_index"] = json!(11);
    stream.decode(&invalid.to_string()).unwrap();
    stream.decode(chat_search_frames().nth(1).unwrap()).unwrap();
    assert_eq!(
        stream.decode("[DONE]").unwrap_err().kind(),
        ErrorKind::Protocol
    );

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
        &reasoning_dialect(),
    )
    .unwrap();
    assert_eq!(
        decoded.content(),
        [
            ContentPart::text("first second"),
            reasoning,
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
    let mut decoder = ChatCompletionsStreamDecoder::new(scope(), model(), reasoning_dialect());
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
