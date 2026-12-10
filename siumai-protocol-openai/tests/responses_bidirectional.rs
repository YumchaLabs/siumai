#![cfg(feature = "openai-responses")]

use std::collections::BTreeMap;

use bytes::Bytes;
use serde_json::{Value, json};
use siumai_core::{
    ApiModeId, Citation, ContentPart, DEFAULT_PARTIAL_LANGUAGE_OUTPUT_ITEM_BYTE_LIMIT, Error,
    ErrorKind, ExecutionOwner, LanguageCompletionReason, LanguageIncompleteReason, LanguageRequest,
    LanguageResponse, LanguageStreamEvent, LanguageTermination, MediaData, Message, MessageRole,
    ModelId, OpaqueProviderItem, PartialLanguageOutput, PartialLanguageOutputPart, ProtocolId,
    ProviderId, ProviderProvenance, ProviderScope, ReasoningEffort, ReplayDomain, ReplayDomainId,
    StreamTerminal, ToolCall, ToolChoice, ToolOutcome, Usage, UsageUpdate, UsageValue,
};
use siumai_protocol_openai::responses::{
    AssistantRefusal, FunctionToolStrict, MAX_INBOUND_REQUEST_BYTES, ResponsesSseEncoder,
    ResponsesStreamDecoder, decode_response, decode_responses_request, encode_request,
    encode_responses_response,
};

fn model() -> ModelId {
    ModelId::new("gateway-model").unwrap()
}

fn scope(provider: &str, protocol: &str, mode: &str) -> ProviderScope {
    ProviderScope::new(ProviderId::new(provider).unwrap())
        .with_protocol(ProtocolId::new(protocol).unwrap())
        .with_api_mode(ApiModeId::new(mode).unwrap())
        .with_replay_domain(ReplayDomain::custom(
            ReplayDomainId::new("gateway").unwrap(),
        ))
}

fn responses_scope() -> ProviderScope {
    scope("openai", "openai.responses", "responses")
}

fn tool_call() -> ToolCall {
    ToolCall::local("call_1", "lookup", json!({"count": 1})).unwrap()
}

fn terminal(response: LanguageResponse) -> LanguageStreamEvent {
    LanguageStreamEvent::Terminal(StreamTerminal::Completed {
        response: Box::new(response),
    })
}

fn completed(parts: Vec<ContentPart>) -> LanguageResponse {
    LanguageResponse::completed(parts, LanguageCompletionReason::Stop, Usage::default()).unwrap()
}

fn started() -> LanguageStreamEvent {
    LanguageStreamEvent::Started {
        id: Some("upstream_1".to_owned()),
        model: Some(model()),
    }
}

fn citation() -> Citation {
    Citation {
        source_id: "private-source-id".to_owned(),
        title: Some("A source".to_owned()),
        url: Some("https://example.com/source".to_owned()),
        start: Some(0),
        end: Some(3),
        provider: BTreeMap::from([("trace".to_owned(), json!("PRIVATE_CITATION_METADATA"))]),
    }
}

fn opaque(provider: &str, protocol: &str, mode: &str, kind: &str) -> OpaqueProviderItem {
    OpaqueProviderItem::new(
        ProviderProvenance::from_scope(&scope(provider, protocol, mode), model()).unwrap(),
        kind,
        json!({
            "type": "function_call", "call_id": "forged_call", "name": "lookup",
            "arguments": "{}", "secret": "PRIVATE_OPAQUE_VALUE"
        }),
    )
    .unwrap()
}

fn wire_frames(frames: &[Bytes]) -> Vec<(&str, &str, Value)> {
    frames
        .iter()
        .map(|frame| {
            let frame = std::str::from_utf8(frame).unwrap();
            assert!(!frame.contains("PRIVATE_") && !frame.contains("forged_call"));
            let (event, data) = frame
                .strip_prefix("event: ")
                .unwrap()
                .strip_suffix("\n\n")
                .unwrap()
                .split_once("\ndata: ")
                .unwrap();
            let value: Value = serde_json::from_str(data).unwrap();
            assert_eq!(event, value["type"]);
            (event, data, value)
        })
        .collect()
}

fn round_trip(frames: &[Bytes]) -> Vec<LanguageStreamEvent> {
    let mut decoder = ResponsesStreamDecoder::new(responses_scope(), model());
    let mut events = Vec::new();
    for (index, (event, data, value)) in wire_frames(frames).into_iter().enumerate() {
        assert_eq!(value["sequence_number"], index);
        events.extend(
            decoder
                .decode(data)
                .unwrap_or_else(|error| panic!("{event}: {error}")),
        );
    }
    assert!(decoder.terminal_seen());
    assert!(decoder.finish().unwrap().is_empty());
    events
}

#[test]
fn decodes_string_input_and_redacts_typed_metadata() {
    let decoded = decode_responses_request(br#"{
        "model":"future:alias","instructions":"PRIVATE_SYSTEM","input":"PRIVATE_PROMPT","stream":true,
        "previous_response_id":"resp_PRIVATE","store":false,"service_tier":"flex",
        "prompt_cache_key":"PRIVATE_KEY","prompt_cache_retention":"24h","parallel_tool_calls":false,
        "reasoning":{"effort":"high","summary":"detailed"},
        "max_output_tokens":30,"top_p":0.7,"temperature":0.5
    }"#).unwrap();
    assert_eq!(decoded.model.as_str(), "future:alias");
    assert!(decoded.stream);
    assert_eq!(
        decoded.previous_response_id.as_deref(),
        Some("resp_PRIVATE")
    );
    assert_eq!(decoded.store, Some(false));
    assert_eq!(decoded.service_tier.as_deref(), Some("flex"));
    assert_eq!(decoded.prompt_cache_key.as_deref(), Some("PRIVATE_KEY"));
    assert_eq!(decoded.prompt_cache_retention.as_deref(), Some("24h"));
    assert_eq!(decoded.parallel_tool_calls, Some(false));
    assert_eq!(decoded.reasoning_summary.as_deref(), Some("detailed"));
    let request = &decoded.request;
    assert_eq!(request.messages[0].role(), MessageRole::System);
    assert_eq!(request.messages[1].role(), MessageRole::User);
    assert_eq!(
        request.messages[1].content()[0].content(),
        &ContentPart::text("PRIVATE_PROMPT")
    );
    assert_eq!(request.generation.reasoning, Some(ReasoningEffort::High));
    assert_eq!(request.generation.max_output_tokens, Some(30));
    assert_eq!(request.generation.temperature, Some(0.5));
    assert_eq!(request.generation.top_p, Some(0.7));
    assert!(!format!("{decoded:?}").contains("PRIVATE"));
}

#[test]
fn decodes_multimodal_history_function_calls_results_and_reasoning() {
    let decoded = decode_responses_request(br#"{
        "model":"m","previous_response_id":"resp_prior","input":[
            {"role":"system","content":"s"},
            {"role":"developer","content":[{"type":"input_text","text":"d"}]},
            {"type":"message","role":"user","content":[
                {"type":"input_text","text":"Hello"},
                {"type":"input_image","image_url":"data:image/png;base64,AQI="},
                {"type":"input_file","filename":"read.pdf","file_data":"data:application/pdf;base64,AwQ="},
                {"type":"input_file","file_url":"https://example.com/other.pdf"}
            ]},
            {"type":"reasoning","id":"rs_1","summary":[{"type":"summary_text","text":"summary"}],"encrypted_content":"PRIVATE_REASONING"},
            {"type":"reasoning","id":"rs_2","summary":[]},
            {"type":"message","role":"assistant","content":[{"type":"output_text","text":"A"},{"type":"refusal","refusal":"B"}]},
            {"type":"function_call","call_id":"call_1","name":"lookup","arguments":"{\"count\":1}","status":"completed"},
            {"type":"function_call_output","call_id":"call_1","output":"{\"ok\":true}"},
            {"type":"function_call_output","call_id":"call_prior","output":[{"type":"input_text","text":"unstructured"},{"type":"input_text","text":" result"}]}
        ],
        "tools":[{"type":"function","name":"lookup","description":"Lookup data","parameters":{"type":"object"},"strict":true}],
        "tool_choice":{"type":"function","name":"lookup"},
        "text":{"format":{"type":"json_schema","name":"result","schema":{"type":"object"},"description":"Shape","strict":true}}
    }"#).unwrap();
    let request = &decoded.request;
    assert_eq!(request.messages.len(), 8);
    let media = request.messages[2].content();
    assert!(matches!(media[1].content(), ContentPart::Media(media)
        if media.media_type == "image/png" && matches!(&media.data, MediaData::Bytes(bytes) if bytes.as_ref() == [1, 2])));
    assert!(matches!(media[2].content(), ContentPart::Media(media)
        if media.name.as_deref() == Some("read.pdf") && matches!(&media.data, MediaData::Bytes(bytes) if bytes.as_ref() == [3, 4])));
    assert!(matches!(media[3].content(), ContentPart::Media(media)
        if media.media_type == "application/pdf" && matches!(&media.data, MediaData::Url(_))));
    assert!(
        matches!(request.messages[3].content()[0].content(), ContentPart::Reasoning { text } if text == "summary")
    );
    assert_eq!(
        request.messages[4].content()[1].content(),
        &ContentPart::text("B")
    );
    assert!(
        request.messages[4].content()[1]
            .annotations()
            .decode::<AssistantRefusal>()
            .unwrap()
            .is_some()
    );
    assert_eq!(
        request.messages[5].content()[0].content(),
        &ContentPart::ToolCall(tool_call())
    );
    assert!(
        matches!(request.messages[6].content()[0].content(), ContentPart::ToolResult(result)
        if result.name == "lookup" && result.outcome == ToolOutcome::Success { value: json!({"ok":true}) })
    );
    assert!(
        matches!(request.messages[7].content()[0].content(), ContentPart::ToolResult(result)
        if result.name.is_empty() && result.call_id == "call_prior" && result.outcome == ToolOutcome::Success { value: json!("unstructured result") })
    );
    assert_eq!(
        request.tool_choice,
        Some(ToolChoice::Named {
            name: "lookup".to_owned()
        })
    );
    assert_eq!(request.tools[0].description(), Some("Lookup data"));
    assert_eq!(request.tools[0].input_schema(), &json!({"type":"object"}));
    assert_eq!(
        request.tools[0]
            .annotations()
            .decode::<FunctionToolStrict>()
            .unwrap(),
        Some(FunctionToolStrict { strict: true })
    );
    let format = request.structured_output.as_ref().unwrap();
    assert_eq!(format.name, "result");
    assert_eq!(format.description.as_deref(), Some("Shape"));
    assert!(format.strict);
}

#[test]
fn assistant_text_and_function_calls_replay_in_content_order() {
    let request = LanguageRequest::new(vec![
        Message::assistant_parts([
            ContentPart::text("before"),
            ContentPart::ToolCall(tool_call()),
            ContentPart::text("after"),
        ])
        .unwrap(),
    ]);
    let wire = encode_request(
        &responses_scope(),
        &model(),
        &request,
        false,
        &BTreeMap::new(),
    )
    .unwrap();
    assert_eq!(
        wire["input"],
        json!([
            {"role":"assistant", "content":[{"type":"output_text", "text":"before"}]},
            {"type":"function_call", "call_id":"call_1", "name":"lookup", "arguments":"{\"count\":1}"},
            {"role":"assistant", "content":[{"type":"output_text", "text":"after"}]}
        ])
    );
}

#[test]
fn responses_input_defaults_and_reencodes_refusal_and_strictness() {
    for (format, expected_schema) in [
        ("text", None),
        ("json_object", Some(json!({"type":"object"}))),
    ] {
        let body = json!({
            "model":"m","input":[{"role":"assistant","content":[{"type":"refusal","refusal":"No access"}]}],
            "tool_choice":"none","tools":[{"type":"function","name":"lookup","strict":false}],"text":{"format":{"type":format}}
        });
        let decoded = decode_responses_request(&serde_json::to_vec(&body).unwrap()).unwrap();
        assert!(!decoded.stream);
        assert_eq!(
            decoded
                .request
                .structured_output
                .as_ref()
                .map(|spec| spec.schema.clone()),
            expected_schema
        );
        let wire = encode_request(
            &responses_scope(),
            &decoded.model,
            &decoded.request,
            false,
            &BTreeMap::new(),
        )
        .unwrap();
        assert_eq!(
            wire["input"][0]["content"][0],
            json!({"type":"refusal","refusal":"No access"})
        );
        assert_eq!(wire["tools"][0]["strict"], false);
    }
}

#[test]
fn responses_tool_outputs_without_local_calls_require_continuation() {
    let mut body = json!({"model":"m","input":[
        {"type":"function_call_output","call_id":"call_prior","output":"ok"}
    ]});
    for continuation in [Value::Null, json!(" ")] {
        body["previous_response_id"] = continuation;
        let error = decode_responses_request(&serde_json::to_vec(&body).unwrap()).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
    }
    body["previous_response_id"] = json!("resp_prior");
    let decoded = decode_responses_request(&serde_json::to_vec(&body).unwrap()).unwrap();
    assert!(
        matches!(decoded.request.messages[0].content()[0].content(), ContentPart::ToolResult(result)
        if result.call_id == "call_prior" && result.name.is_empty())
    );
    body["input"] = json!(vec![body["input"][0].clone(); 2]);
    assert_eq!(
        decode_responses_request(&serde_json::to_vec(&body).unwrap())
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
}

#[test]
fn rejects_unportable_or_malformed_responses_input_without_echoing_values() {
    for (body, expected) in [
        (
            json!({"model":123,"input":"PRIVATE"}),
            ErrorKind::InvalidInput,
        ),
        (
            json!({"model":"m","stream":"PRIVATE","input":"hello"}),
            ErrorKind::InvalidInput,
        ),
        (
            json!({"model":"m","input":"hello","tools":[{"type":"function","name":"PRIVATE","strict":"PRIVATE"}]}),
            ErrorKind::InvalidInput,
        ),
        (
            json!({"model":"m","input":"hello","tool_choice":{"type":"function","name":"PRIVATE"}}),
            ErrorKind::InvalidInput,
        ),
        (
            json!({"model":"m","input":[{"type":"function_call","call_id":"call","name":"lookup","arguments":"{PRIVATE"}]}),
            ErrorKind::InvalidInput,
        ),
        (
            json!({"model":"m","input":[{"type":"function_call","call_id":"call","name":"lookup","arguments":"{}","status":"PRIVATE"}]}),
            ErrorKind::InvalidInput,
        ),
        (
            json!({"model":"m","input":[{"type":"function_call","call_id":"call","name":"lookup","arguments":"{}","caller":{"type":"PRIVATE"}}]}),
            ErrorKind::Unsupported,
        ),
        (
            json!({"model":"m","input":"hello","tools":[{"type":"PRIVATE"}]}),
            ErrorKind::Unsupported,
        ),
        (
            json!({"model":"m","input":"hello","text":{"format":{"type":"PRIVATE"}}}),
            ErrorKind::Unsupported,
        ),
        (
            json!({"model":"m","input":"hello","reasoning":{"effort":"PRIVATE"}}),
            ErrorKind::Unsupported,
        ),
    ] {
        let error = decode_responses_request(&serde_json::to_vec(&body).unwrap()).unwrap_err();
        assert_eq!(error.kind(), expected);
        assert!(!format!("{error:?} {error}").contains("PRIVATE"));
    }
    assert_eq!(
        decode_responses_request(br#"{"model":"m","model":"l","input":"hello"}"#)
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
}

#[test]
fn bounds_responses_request_bytes_json_depth_and_counts() {
    let oversized = vec![b' '; MAX_INBOUND_REQUEST_BYTES + 1];
    assert_eq!(
        decode_responses_request(&oversized).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    let nested = format!(
        r#"{{"model":"m","input":"Hello","ignored":{}0{}}}"#,
        "[".repeat(64),
        "]".repeat(64)
    );
    assert_eq!(
        decode_responses_request(nested.as_bytes())
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    let text = format!(r#"quoted \" {}"#, "[".repeat(150));
    let encoded = serde_json::to_vec(&json!({"model":"m","input":text})).unwrap();
    assert!(decode_responses_request(&encoded).is_ok());
    let mut input = vec![json!({"role":"user","content":"x"}); 1024];
    input.push(json!("invalid item"));
    for body in [
        json!({"model":"m","input":input}),
        json!({"model":"m","input":"Hello","tools":vec![json!({"type":"function","name":"lookup"});129]}),
        json!({"model":"m","input":[{"role":"user","content":vec![json!({"type":"input_text","text":"x"});4097]}]}),
        json!({"model":"m","input":[{"type":"reasoning","summary":vec![json!({"type":"summary_text","text":"x"});4097]}]}),
        json!({"model":"m","input":[{"type":"function_call_output","call_id":"call_prior","output":vec![json!({"type":"input_text","text":"x"});4097]}]}),
    ] {
        let error = decode_responses_request(&serde_json::to_vec(&body).unwrap()).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
        assert_eq!(
            error.message(),
            "OpenAI request exceeded an item count limit"
        );
    }
}

#[test]
fn responses_json_projects_content_and_only_known_usage() {
    let response = LanguageResponse::completed(
        vec![
            ContentPart::text("One source"),
            ContentPart::ProviderOpaque(opaque(
                "anthropic",
                "anthropic.messages",
                "messages",
                "anthropic.messages.content-block",
            )),
            ContentPart::Citation(citation()),
            ContentPart::Reasoning {
                text: "inspect".to_owned(),
            },
            ContentPart::Refusal {
                reason: Some("No access".to_owned()),
            },
            ContentPart::ToolCall(tool_call()),
            ContentPart::ProviderOpaque(opaque(
                "openai",
                "openai.responses",
                "responses",
                "response.output_item",
            )),
        ],
        LanguageCompletionReason::ToolCalls,
        Usage::default()
            .with_input_tokens(0)
            .with_cache_read_tokens(0)
            .with_reasoning_tokens(1),
    )
    .unwrap()
    .with_id("upstream-42");
    let encoded = encode_responses_response(&response, model().as_str()).unwrap();
    assert_eq!(encoded["id"], "resp_upstream-42");
    assert_eq!(encoded["model"], model().as_str());
    assert_eq!(encoded["object"], "response");
    assert_eq!(encoded["status"], "completed");
    assert_eq!(encoded["parallel_tool_calls"], true);
    assert_eq!(encoded["tool_choice"], "auto");
    assert_eq!(encoded["tools"], json!([]));
    assert_eq!(encoded["incomplete_details"], Value::Null);
    assert!(encoded["created_at"].as_u64().unwrap() > 0);
    let output = encoded["output"].as_array().unwrap();
    assert_eq!(output.len(), 4);
    assert!(output[0]["id"].as_str().unwrap().starts_with("msg_"));
    assert_eq!(
        output[0]["content"][0]["annotations"][0],
        json!({
            "type":"url_citation","title":"A source","url":"https://example.com/source","start_index":0,"end_index":3
        })
    );
    assert_eq!(
        output[1]["summary"][0],
        json!({"type":"summary_text","text":"inspect"})
    );
    assert_eq!(
        output[2]["content"][0],
        json!({"type":"refusal","refusal":"No access"})
    );
    assert!(output[3]["id"].as_str().unwrap().starts_with("fc_"));
    assert_eq!(output[3]["call_id"], "call_1");
    assert_eq!(output[3]["arguments"], "{\"count\":1}");
    assert!(!encoded.to_string().contains("PRIVATE_"));
    assert!(!encoded.to_string().contains("forged_call"));
    let decoded = decode_response(
        &serde_json::to_vec(&encoded).unwrap(),
        &responses_scope(),
        &model(),
    )
    .unwrap();
    let decoded = decoded.portable().unwrap();
    assert_eq!(decoded.output_text().as_deref(), Some("One source"));
    assert_eq!(decoded.usage().input_tokens_opt(), Some(0));
    assert_eq!(decoded.usage().output_tokens_opt(), None);
    assert_eq!(decoded.usage().total_tokens_opt(), None);
    assert_eq!(decoded.usage().cache_read_tokens_opt(), Some(0));
    assert_eq!(decoded.usage().reasoning_tokens_opt(), Some(1));
}

#[test]
fn responses_json_preserves_incomplete_and_empty_output() {
    let response = LanguageResponse::incomplete(
        Vec::new(),
        LanguageIncompleteReason::ContentFilter,
        Usage::default(),
    )
    .unwrap();
    let encoded = encode_responses_response(&response, model().as_str()).unwrap();
    assert!(encoded["id"].as_str().unwrap().starts_with("resp_"));
    assert_eq!(encoded["status"], "incomplete");
    assert_eq!(encoded["output"], json!([]));
    assert_eq!(
        encoded["incomplete_details"],
        json!({"reason":"content_filter"})
    );
    assert!(encoded.get("usage").is_none());
}

#[test]
fn responses_usage_aggregates_only_complete_orchestration_breakdowns() {
    for (input, output, expected) in [
        (Some(2), Some(3), UsageValue::Known(5)),
        (Some(0), Some(0), UsageValue::Known(0)),
        (Some(2), None, UsageValue::Unknown),
        (None, Some(3), UsageValue::Unknown),
        (Some(u64::MAX), Some(1), UsageValue::Unknown),
    ] {
        let resource = json!({
            "id":"resp_usage", "model":model().as_str(), "status":"completed", "output":[],
            "usage":{
                "input_tokens_details":{"orchestration_input_tokens":input},
                "output_tokens_details":{"orchestration_output_tokens":output}
            }
        });
        let decoded = decode_response(
            resource.to_string().as_bytes(),
            &responses_scope(),
            &model(),
        )
        .unwrap();
        assert_eq!(
            decoded.portable().unwrap().usage().orchestration_tokens,
            expected
        );
    }
}

#[test]
fn responses_json_and_sse_round_trip_cache_write_and_orchestration_counts() {
    for (cache_write, orchestration) in [(0, 9), (5, 0)] {
        let usage = Usage::default()
            .with_cache_write_tokens(cache_write)
            .with_orchestration_tokens(orchestration);
        let response =
            LanguageResponse::completed(Vec::new(), LanguageCompletionReason::Stop, usage.clone())
                .unwrap();
        let json = encode_responses_response(&response, model().as_str()).unwrap();
        assert_eq!(
            json["usage"]["input_tokens_details"]["cache_write_tokens"],
            cache_write
        );
        assert_eq!(json["usage"]["orchestration_tokens"], orchestration);
        let decoded =
            decode_response(json.to_string().as_bytes(), &responses_scope(), &model()).unwrap();
        assert_eq!(decoded.portable().unwrap().usage(), &usage);

        let mut encoder = ResponsesSseEncoder::new();
        let mut frames = encoder.encode(&started()).unwrap();
        frames.extend(
            encoder
                .encode(&LanguageStreamEvent::Usage(UsageUpdate::snapshot(
                    usage.clone(),
                )))
                .unwrap(),
        );
        frames.extend(encoder.encode(&terminal(completed(Vec::new()))).unwrap());
        let events = round_trip(&frames);
        assert!(events.iter().any(
            |event| matches!(event, LanguageStreamEvent::Usage(update) if update.usage() == &usage)
        ));
        assert!(
            matches!(events.last(), Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response })) if response.usage() == &usage)
        );
    }
}

#[test]
fn responses_sse_round_trips_anthropic_and_gemini_companions_tool_calls_and_annotations() {
    let mut encoder = ResponsesSseEncoder::new().with_model(ModelId::new("alias").unwrap());
    let anthropic = opaque(
        "anthropic",
        "anthropic.messages",
        "messages",
        "anthropic.messages.content-block",
    );
    let gemini = opaque(
        "google",
        "google.generate_content",
        "generate-content",
        "google.generate_content.part",
    );
    let mut frames = Vec::new();
    let events = [
        started(),
        LanguageStreamEvent::ReasoningStart {
            id: "reasoning-0".to_owned(),
        },
        LanguageStreamEvent::ReasoningDelta {
            id: "reasoning-0".to_owned(),
            delta: "Summary".to_owned(),
        },
        LanguageStreamEvent::ReasoningEnd {
            id: "reasoning-0".to_owned(),
        },
        LanguageStreamEvent::ProviderOpaque(anthropic.clone()),
        LanguageStreamEvent::TextStart {
            id: "text-0".to_owned(),
        },
        LanguageStreamEvent::TextDelta {
            id: "text-0".to_owned(),
            delta: "One".to_owned(),
        },
        LanguageStreamEvent::TextEnd {
            id: "text-0".to_owned(),
        },
        LanguageStreamEvent::ProviderOpaque(gemini.clone()),
        LanguageStreamEvent::Citation(citation()),
        LanguageStreamEvent::ToolInputStart {
            id: "call_1".to_owned(),
            name: "lookup".to_owned(),
            owner: ExecutionOwner::Local,
        },
        LanguageStreamEvent::ToolInputDelta {
            id: "call_1".to_owned(),
            delta: "{\"count\":".to_owned(),
        },
        LanguageStreamEvent::ToolCall(tool_call()),
        LanguageStreamEvent::Refusal {
            reason: Some("No access".to_owned()),
        },
        LanguageStreamEvent::Usage(UsageUpdate::snapshot(Usage::default().with_input_tokens(5))),
        LanguageStreamEvent::Usage(UsageUpdate::delta(Usage::default().with_output_tokens(1))),
        terminal(
            LanguageResponse::completed(
                vec![
                    ContentPart::Reasoning {
                        text: "Summary".to_owned(),
                    },
                    ContentPart::ProviderOpaque(anthropic),
                    ContentPart::text("One source"),
                    ContentPart::ProviderOpaque(gemini),
                    ContentPart::Citation(citation()),
                    ContentPart::ToolCall(tool_call()),
                    ContentPart::Refusal {
                        reason: Some("No access".to_owned()),
                    },
                    ContentPart::text("Final-only"),
                ],
                LanguageCompletionReason::ToolCalls,
                Usage::default().with_total_tokens(6),
            )
            .unwrap(),
        ),
    ];
    for event in events {
        let batch = encoder.encode(&event).unwrap();
        if matches!(
            event,
            LanguageStreamEvent::ProviderOpaque(_) | LanguageStreamEvent::Usage(_)
        ) {
            assert!(batch.is_empty());
        }
        frames.extend(batch);
    }
    assert!(encoder.terminal_seen());
    assert!(encoder.finish().unwrap().is_empty());
    assert_eq!(
        encoder.encode(&started()).unwrap_err().kind(),
        ErrorKind::ProtocolViolation
    );
    let wire = wire_frames(&frames);
    assert_eq!(wire[0].0, "response.created");
    assert_eq!(wire[1].0, "response.in_progress");
    assert_eq!(wire[0].2["response"]["output"], json!([]));
    assert_eq!(wire[1].2["response"]["status"], "in_progress");
    let last = &wire.last().unwrap().2["response"];
    assert_eq!(last["model"], "alias");
    assert_eq!(last["id"], "resp_upstream_1");
    assert_eq!(
        last["usage"],
        json!({"input_tokens":5,"output_tokens":1,"total_tokens":6})
    );
    let output = last["output"].as_array().unwrap();
    assert_eq!(output.len(), 5);
    assert_eq!(
        output[1]["content"][0]["annotations"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    for (index, expected) in [
        (
            0,
            vec![
                "response.output_item.added",
                "response.reasoning_summary_part.added",
                "response.reasoning_summary_text.delta",
                "response.reasoning_summary_text.done",
                "response.reasoning_summary_part.done",
                "response.output_item.done",
            ],
        ),
        (
            1,
            vec![
                "response.output_item.added",
                "response.content_part.added",
                "response.output_text.delta",
                "response.output_text.delta",
                "response.output_text.annotation.added",
                "response.output_text.done",
                "response.content_part.done",
                "response.output_item.done",
            ],
        ),
        (
            2,
            vec![
                "response.output_item.added",
                "response.function_call_arguments.delta",
                "response.function_call_arguments.delta",
                "response.function_call_arguments.done",
                "response.output_item.done",
            ],
        ),
        (
            3,
            vec![
                "response.output_item.added",
                "response.content_part.added",
                "response.refusal.delta",
                "response.refusal.done",
                "response.content_part.done",
                "response.output_item.done",
            ],
        ),
    ] {
        let actual = wire
            .iter()
            .filter(|(_, _, value)| value["output_index"] == index)
            .map(|(kind, _, _)| *kind)
            .collect::<Vec<_>>();
        assert_eq!(actual, expected);
        let done = wire
            .iter()
            .find(|(kind, _, value)| {
                *kind == "response.output_item.done" && value["output_index"] == index
            })
            .unwrap();
        assert_eq!(done.2["item"], output[index]);
    }
    let events = round_trip(&frames);
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event, LanguageStreamEvent::ToolCall(_)))
            .count(),
        1
    );
    assert_eq!(
        events
            .iter()
            .filter(|event| matches!(event, LanguageStreamEvent::Citation(_)))
            .count(),
        1
    );
    assert!(
        matches!(events.last(), Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }))
        if response.output_text().as_deref() == Some("One sourceFinal-only") && response.usage().total_tokens_opt() == Some(6))
    );
}

#[test]
fn late_citations_follow_the_authoritative_text_item_after_reconciliation() {
    let mut encoder = ResponsesSseEncoder::new();
    let mut frames = encoder.encode(&started()).unwrap();
    for (id, text) in [("first", "One"), ("second", "Two")] {
        for event in [
            LanguageStreamEvent::TextStart { id: id.to_owned() },
            LanguageStreamEvent::TextDelta {
                id: id.to_owned(),
                delta: text.to_owned(),
            },
            LanguageStreamEvent::TextEnd { id: id.to_owned() },
        ] {
            frames.extend(encoder.encode(&event).unwrap());
        }
    }
    let source = citation();
    assert!(
        encoder
            .encode(&LanguageStreamEvent::Citation(source.clone()))
            .unwrap()
            .is_empty()
    );
    frames.extend(
        encoder
            .encode(&terminal(completed(vec![
                ContentPart::text("Two"),
                ContentPart::text("One"),
                ContentPart::Citation(source),
            ])))
            .unwrap(),
    );

    let wire = wire_frames(&frames);
    let annotations: Vec<_> = wire
        .iter()
        .filter(|(kind, _, _)| *kind == "response.output_text.annotation.added")
        .collect();
    assert_eq!(annotations.len(), 1);
    assert_eq!(annotations[0].2["output_index"], 0);
    let output = &wire.last().unwrap().2["response"]["output"];
    assert_eq!(output[0]["content"][0]["text"], "One");
    assert_eq!(
        output[0]["content"][0]["annotations"],
        json!([annotations[0].2["annotation"]])
    );
    assert_eq!(output[1]["content"][0]["annotations"], json!([]));
    assert_eq!(
        round_trip(&frames)
            .iter()
            .filter(|event| matches!(event, LanguageStreamEvent::Citation(_)))
            .count(),
        1
    );
}

#[test]
fn incomplete_responses_stream_never_promotes_an_unconfirmed_function_call() {
    let mut encoder = ResponsesSseEncoder::new();
    let mut frames = Vec::new();
    for event in [
        started(),
        LanguageStreamEvent::ToolInputStart {
            id: "call_partial".to_owned(),
            name: "lookup".to_owned(),
            owner: ExecutionOwner::Local,
        },
        LanguageStreamEvent::ToolInputDelta {
            id: "call_partial".to_owned(),
            delta: "{}".to_owned(),
        },
        terminal(
            LanguageResponse::incomplete(
                vec![ContentPart::text("partial")],
                LanguageIncompleteReason::MaxOutputTokens,
                Usage::default(),
            )
            .unwrap(),
        ),
    ] {
        frames.extend(encoder.encode(&event).unwrap());
    }
    let wire = wire_frames(&frames);
    let last = wire.last().unwrap();
    assert_eq!(last.0, "response.incomplete");
    assert_eq!(last.2["response"]["output"][0]["status"], "incomplete");
    assert_eq!(
        last.2["response"]["incomplete_details"]["reason"],
        "max_output_tokens"
    );
    let events = round_trip(&frames);
    assert!(
        !events
            .iter()
            .any(|event| matches!(event, LanguageStreamEvent::ToolCall(_)))
    );
    assert!(
        matches!(events.last(), Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }))
        if response.termination() == &LanguageTermination::Incomplete(LanguageIncompleteReason::MaxOutputTokens))
    );
}

#[test]
fn responses_reconciles_by_tool_identity_and_prefers_exact_streamed_text() {
    let mut encoder = ResponsesSseEncoder::new();
    let earlier = tool_call();
    let later = ToolCall::local("call_2", "lookup", json!({"count": 2})).unwrap();
    let mut frames = Vec::new();
    for event in [
        started(),
        LanguageStreamEvent::TextStart {
            id: "part".to_owned(),
        },
        LanguageStreamEvent::TextDelta {
            id: "part".to_owned(),
            delta: "Hello".to_owned(),
        },
        LanguageStreamEvent::TextEnd {
            id: "part".to_owned(),
        },
        LanguageStreamEvent::ToolCall(earlier.clone()),
        LanguageStreamEvent::ToolCall(later.clone()),
        terminal(
            LanguageResponse::completed(
                vec![
                    ContentPart::text("Hello again"),
                    ContentPart::ToolCall(later),
                    ContentPart::text("Hello"),
                    ContentPart::ToolCall(earlier),
                ],
                LanguageCompletionReason::ToolCalls,
                Usage::default(),
            )
            .unwrap(),
        ),
    ] {
        frames.extend(encoder.encode(&event).unwrap());
    }
    let wire = wire_frames(&frames);
    let output = &wire.last().unwrap().2["response"]["output"];
    assert_eq!(output.as_array().unwrap().len(), 4);
    assert_eq!(output[0]["content"][0]["text"], "Hello");
    assert_eq!(output[1]["call_id"], "call_1");
    assert_eq!(output[2]["call_id"], "call_2");
    assert_eq!(output[3]["content"][0]["text"], "Hello again");
    assert_eq!(
        round_trip(&frames)
            .iter()
            .filter(|event| matches!(event, LanguageStreamEvent::ToolCall(_)))
            .count(),
        2
    );
}

#[test]
fn failed_responses_stream_preserves_partial_content_and_redacts_error_diagnostics() {
    let mut encoder = ResponsesSseEncoder::new();
    let mut frames = Vec::new();
    for event in [
        started(),
        LanguageStreamEvent::TextStart {
            id: "text".to_owned(),
        },
        LanguageStreamEvent::TextDelta {
            id: "text".to_owned(),
            delta: "visible".to_owned(),
        },
        LanguageStreamEvent::ToolInputStart {
            id: "pending".to_owned(),
            name: "lookup".to_owned(),
            owner: ExecutionOwner::Local,
        },
        LanguageStreamEvent::ToolInputDelta {
            id: "pending".to_owned(),
            delta: "{".to_owned(),
        },
        LanguageStreamEvent::Terminal(StreamTerminal::Failed {
            error: Error::new(ErrorKind::RateLimited, "PRIVATE_PROVIDER_ERROR"),
            partial: Some(
                PartialLanguageOutput::new(
                    vec![PartialLanguageOutputPart::Text {
                        text: "vis".to_owned(),
                    }],
                    Usage::default().with_output_tokens(1),
                )
                .unwrap(),
            ),
        }),
    ] {
        frames.extend(encoder.encode(&event).unwrap());
    }
    let wire = wire_frames(&frames);
    let last = wire.last().unwrap();
    assert_eq!(last.0, "response.failed");
    assert_eq!(last.2["response"]["output"][1]["status"], "incomplete");
    assert_eq!(last.2["response"]["error"]["code"], "rate_limit_exceeded");
    let events = round_trip(&frames);
    assert!(
        matches!(events.last(), Some(LanguageStreamEvent::Terminal(StreamTerminal::Failed { error, partial: Some(partial) }))
        if error.kind() == ErrorKind::RateLimited && partial.output_text().as_deref() == Some("visible"))
    );
}

fn responses_decoder_with_open_lanes() -> ResponsesStreamDecoder {
    let mut decoder = ResponsesStreamDecoder::new(responses_scope(), model());
    for frame in [
        json!({"type":"response.created", "response":{
            "id":"resp_partial", "model":model().as_str(), "status":"in_progress",
            "output":[], "usage":{"input_tokens":7}}}),
        json!({"type":"response.output_item.added", "output_index":0, "item":{
            "type":"message", "id":"msg_0", "role":"assistant", "content":[]}}),
        json!({"type":"response.output_text.delta", "item_id":"msg_0", "content_index":0, "delta":"visible"}),
        json!({"type":"response.output_item.added", "output_index":1, "item":{
            "type":"reasoning", "id":"rs_1", "summary":[]}}),
        json!({"type":"response.reasoning_summary_text.delta", "item_id":"rs_1", "summary_index":0, "delta":"summary"}),
        json!({"type":"response.output_item.added", "output_index":2, "item":{
            "type":"function_call", "id":"fc_2", "call_id":"call_2", "name":"lookup", "arguments":"{"}}),
    ] {
        let events = decoder.decode(&frame.to_string()).unwrap();
        assert!(
            !events
                .iter()
                .any(|event| matches!(event, LanguageStreamEvent::ToolCall(_)))
        );
    }
    decoder
}

#[test]
fn responses_error_event_retains_delivered_text_reasoning_and_usage() {
    let mut decoder = responses_decoder_with_open_lanes();
    let events = decoder
        .decode(
            &json!({
                "type":"error", "code":"rate_limit_exceeded", "message":"private provider detail"
            })
            .to_string(),
        )
        .unwrap();
    let [
        LanguageStreamEvent::Terminal(StreamTerminal::Failed {
            error,
            partial: Some(partial),
        }),
    ] = events.as_slice()
    else {
        panic!("expected one failed terminal with partial output");
    };
    assert_eq!(error.kind(), ErrorKind::RateLimited);
    assert!(matches!(partial.content(), [
        PartialLanguageOutputPart::Text { text }, PartialLanguageOutputPart::Reasoning { text: reasoning }
    ] if text == "visible" && reasoning == "summary"));
    assert_eq!(partial.usage().input_tokens_opt(), Some(7));
    assert_eq!(partial.usage().output_tokens_opt(), None);
    assert!(decoder.terminal_response().is_none());
    assert!(decoder.finish().unwrap().is_empty());
}

#[test]
fn responses_failed_and_cancelled_terminals_reconcile_missing_or_shortened_lanes() {
    for status in ["failed", "cancelled"] {
        for (output, expected_text, expected_reasoning) in [
            (json!([]), "visible", "summary"),
            (
                json!([
                    {"type":"message", "id":"msg_0", "role":"assistant", "content":[]},
                    {"type":"reasoning", "id":"rs_1", "summary":[]}
                ]),
                "visible",
                "summary",
            ),
            (
                json!([
                    {"type":"message", "id":"msg_0", "role":"assistant", "content":[{"type":"output_text", "text":"vis"}]},
                    {"type":"reasoning", "id":"rs_1", "summary":[{"type":"summary_text", "text":"summary extended"}]}
                ]),
                "visible",
                "summary extended",
            ),
            (
                json!([
                    {"type":"reasoning", "id":"rs_1", "summary":[{"type":"summary_text", "text":"summary"}]},
                    {"type":"message", "id":"msg_late", "role":"assistant", "content":[{"type":"output_text", "text":" later"}]}
                ]),
                "visible later",
                "summary",
            ),
        ] {
            let mut decoder = responses_decoder_with_open_lanes();
            let events = decoder
                .decode(
                    &json!({
                        "type":format!("response.{status}"), "response":{
                            "id":"resp_partial", "model":model().as_str(), "status":status,
                            "output":output, "usage":{"output_tokens":3}
                        }
                    })
                    .to_string(),
                )
                .unwrap();
            let partial = match (
                status,
                events.last().and_then(LanguageStreamEvent::terminal),
            ) {
                (
                    "failed",
                    Some(StreamTerminal::Failed {
                        partial: Some(partial),
                        ..
                    }),
                )
                | (
                    "cancelled",
                    Some(StreamTerminal::Cancelled {
                        partial: Some(partial),
                        ..
                    }),
                ) => partial,
                _ => panic!("expected {status} terminal with partial output"),
            };
            assert_eq!(partial.output_text().as_deref(), Some(expected_text));
            assert_eq!(
                partial
                    .content()
                    .iter()
                    .filter_map(|part| match part {
                        PartialLanguageOutputPart::Reasoning { text } => Some(text.as_str()),
                        _ => None,
                    })
                    .collect::<Vec<_>>(),
                [expected_reasoning]
            );
            assert_eq!(partial.usage().input_tokens_opt(), Some(7));
            assert_eq!(partial.usage().output_tokens_opt(), Some(3));
            assert!(
                !events
                    .iter()
                    .any(|event| matches!(event, LanguageStreamEvent::ToolCall(_)))
            );
            assert_eq!(
                decoder.terminal_response().unwrap().output.len(),
                output.as_array().unwrap().len()
            );
            assert!(!decoder.replay_status().is_available());
            assert!(decoder.finish().unwrap().is_empty());
        }
    }
}

#[test]
fn responses_failure_omits_an_oversized_lane_and_keeps_other_observations() {
    let mut decoder = responses_decoder_with_open_lanes();
    decoder
        .decode(
            &json!({
                "type":"response.output_text.delta", "item_id":"msg_0", "content_index":0,
                "delta":"x".repeat(DEFAULT_PARTIAL_LANGUAGE_OUTPUT_ITEM_BYTE_LIMIT)
            })
            .to_string(),
        )
        .unwrap();
    let events = decoder
        .decode(&json!({"type":"error", "code":"server_error", "message":"failed"}).to_string())
        .unwrap();
    let Some(StreamTerminal::Failed {
        error,
        partial: Some(partial),
    }) = events.last().and_then(LanguageStreamEvent::terminal)
    else {
        panic!("expected bounded partial after over-budget text");
    };
    assert_eq!(error.kind(), ErrorKind::Unavailable);
    assert!(
        matches!(partial.content(), [PartialLanguageOutputPart::Reasoning { text }] if text == "summary")
    );
    assert_eq!(partial.usage().input_tokens_opt(), Some(7));
    assert!(partial.validate().is_ok());
}

#[test]
fn responses_emits_initial_function_arguments_once_before_later_deltas() {
    let mut decoder = ResponsesStreamDecoder::new(responses_scope(), model());
    let item = json!({
        "type":"function_call", "id":"fc_1", "call_id":"call_1", "name":"lookup", "arguments":"{\"count\":"
    });
    let events = decoder
        .decode(
            &json!({"type":"response.output_item.added", "output_index":0, "item":item})
                .to_string(),
        )
        .unwrap();
    assert!(matches!(events.as_slice(), [
        LanguageStreamEvent::ToolInputStart { id, name, owner: ExecutionOwner::Local },
        LanguageStreamEvent::ToolInputDelta { id: delta_id, delta }
    ] if id == "call_1" && name == "lookup" && delta_id == id && delta == "{\"count\":"));

    let events = decoder.decode(&json!({"type":"response.function_call_arguments.delta", "item_id":"fc_1", "delta":"1}"}).to_string()).unwrap();
    assert!(
        matches!(events.as_slice(), [LanguageStreamEvent::ToolInputDelta { id, delta }] if id == "call_1" && delta == "1}")
    );
    let events = decoder.decode(&json!({"type":"response.function_call_arguments.done", "item_id":"fc_1", "arguments":"{\"count\":1}"}).to_string()).unwrap();
    assert!(events.is_empty());
}

#[test]
fn terminal_only_partial_items_are_incomplete_on_failure_and_cancellation() {
    let partial = PartialLanguageOutput::new(
        vec![
            PartialLanguageOutputPart::Text {
                text: "visible".to_owned(),
            },
            PartialLanguageOutputPart::Reasoning {
                text: "summary".to_owned(),
            },
        ],
        Usage::default(),
    )
    .unwrap();
    for (terminal, expected) in [
        (
            StreamTerminal::Failed {
                error: Error::new(ErrorKind::Provider, "failed"),
                partial: Some(partial.clone()),
            },
            "response.failed",
        ),
        (
            StreamTerminal::Cancelled {
                reason: "cancelled".to_owned(),
                partial: Some(partial),
            },
            "response.cancelled",
        ),
    ] {
        let frames = ResponsesSseEncoder::new()
            .encode(&LanguageStreamEvent::Terminal(terminal))
            .unwrap();
        let wire = wire_frames(&frames);
        let last = wire.last().unwrap();
        assert_eq!(last.0, expected);
        let output = last.2["response"]["output"].as_array().unwrap();
        assert_eq!(output.len(), 2);
        for (index, item) in output.iter().enumerate() {
            assert_eq!(item["status"], "incomplete");
            let done = wire
                .iter()
                .find(|(kind, _, value)| {
                    *kind == "response.output_item.done" && value["output_index"] == index
                })
                .unwrap();
            assert_eq!(&done.2["item"], item);
        }
        assert!(
            round_trip(&frames)
                .last()
                .and_then(LanguageStreamEvent::terminal)
                .is_some()
        );
    }
}

#[test]
fn fresh_refusal_and_cancellation_each_round_trip_as_a_single_terminal() {
    for (event, expected_kind) in [
        (
            terminal(
                LanguageResponse::completed(
                    Vec::new(),
                    LanguageCompletionReason::Refusal,
                    Usage::default(),
                )
                .unwrap(),
            ),
            "response.completed",
        ),
        (
            LanguageStreamEvent::Terminal(StreamTerminal::Cancelled {
                reason: "PRIVATE_CANCEL".to_owned(),
                partial: None,
            }),
            "response.cancelled",
        ),
    ] {
        let mut encoder = ResponsesSseEncoder::new();
        let frames = encoder.encode(&event).unwrap();
        let last = wire_frames(&frames).pop().unwrap();
        assert_eq!(last.0, expected_kind);
        let events = round_trip(&frames);
        assert_eq!(
            events
                .iter()
                .filter(|event| event.terminal().is_some())
                .count(),
            1
        );
        match events
            .last()
            .and_then(LanguageStreamEvent::terminal)
            .unwrap()
        {
            StreamTerminal::Completed { response } => assert_eq!(
                response.termination(),
                &LanguageTermination::Completed(LanguageCompletionReason::Refusal)
            ),
            StreamTerminal::Cancelled { .. } => assert_eq!(expected_kind, "response.cancelled"),
            _ => panic!("unexpected terminal"),
        }
    }
}

#[test]
fn responses_rejects_ambiguous_tool_identity_conflicts_and_unexpected_eof() {
    let mut encoder = ResponsesSseEncoder::new();
    assert_eq!(
        encoder.finish().unwrap_err().kind(),
        ErrorKind::UnexpectedEof
    );
    encoder.encode(&started()).unwrap();
    encoder
        .encode(&LanguageStreamEvent::ToolCall(tool_call()))
        .unwrap();
    let duplicate = encoder
        .encode(&LanguageStreamEvent::ToolCall(tool_call()))
        .unwrap_err();
    assert_eq!(duplicate.kind(), ErrorKind::ProtocolViolation);
    assert_eq!(
        encoder
            .encode(&terminal(completed(vec![ContentPart::ToolCall(
                ToolCall::local("call_1", "wrong", json!({})).unwrap()
            )])))
            .unwrap_err()
            .kind(),
        ErrorKind::ProtocolViolation
    );
    assert!(!encoder.terminal_seen());
    assert!(
        encoder
            .encode(&terminal(completed(vec![ContentPart::ToolCall(
                tool_call()
            )])))
            .is_ok()
    );
}

#[test]
fn responses_bounds_items_and_escaped_output() {
    let mut encoder = ResponsesSseEncoder::new();
    encoder.encode(&started()).unwrap();
    for index in 0..128 {
        encoder
            .encode(&LanguageStreamEvent::TextStart {
                id: index.to_string(),
            })
            .unwrap();
    }
    assert_eq!(
        encoder
            .encode(&LanguageStreamEvent::TextStart {
                id: "too-many".to_owned()
            })
            .unwrap_err()
            .kind(),
        ErrorKind::ResponseLimit
    );
    let mut encoder = ResponsesSseEncoder::new();
    encoder.encode(&started()).unwrap();
    encoder
        .encode(&LanguageStreamEvent::TextStart {
            id: "text".to_owned(),
        })
        .unwrap();
    let delta = LanguageStreamEvent::TextDelta {
        id: "text".to_owned(),
        delta: "x".repeat(600 * 1024),
    };
    encoder.encode(&delta).unwrap();
    assert_eq!(
        encoder.encode(&delta).unwrap_err().kind(),
        ErrorKind::ResponseLimit
    );
    let response = completed(vec![ContentPart::text("\u{0}".repeat(180_000))]);
    assert_eq!(
        encode_responses_response(&response, "m")
            .unwrap_err()
            .kind(),
        ErrorKind::ResponseLimit
    );
}
