use std::collections::BTreeMap;

use siumai_core::{
    ApiModeId, LanguageRequest, LanguageStreamDecoder, Message, PlatformId, ProtocolId, ProviderId,
    ProviderProvenance, ProviderScope, ReplayDomain, ReplayDomainId,
};

use super::*;
use crate::generate_content::{
    GenerateContentLanguageConfig, GenerateContentStreamDecoder, decode_language_response,
    encode_language_request,
};

const MODEL: &str = "gemini-gateway";

fn scope() -> ProviderScope {
    ProviderScope::new(ProviderId::new("google").unwrap())
        .with_platform(PlatformId::new("gemini-api").unwrap())
        .with_protocol(ProtocolId::new("gemini-generate-content").unwrap())
        .with_api_mode(ApiModeId::new("generate-content").unwrap())
        .with_replay_domain(ReplayDomain::official(
            ReplayDomainId::new("google-gemini-api").unwrap(),
        ))
}

fn decode_json(wire: &Value) -> LanguageResponse {
    decode_language_response(
        wire.to_string().as_bytes(),
        &scope(),
        &ModelId::new(MODEL).unwrap(),
    )
    .unwrap()
    .into_result()
    .unwrap()
}

fn frame_data(frame: &Bytes) -> &str {
    let frame = std::str::from_utf8(frame).unwrap();
    assert_eq!(frame.lines().count(), 2);
    frame
        .strip_prefix("data: ")
        .unwrap()
        .strip_suffix("\n\n")
        .unwrap()
}

fn decode_sse(frames: &[Bytes]) -> (Vec<LanguageStreamEvent>, LanguageResponse) {
    let mut decoder = GenerateContentStreamDecoder::new(scope(), ModelId::new(MODEL).unwrap());
    let events: Vec<_> = frames
        .iter()
        .flat_map(|frame| decoder.decode(frame_data(frame)).unwrap())
        .collect();
    assert!(!decoder.terminal_seen());
    let terminal = decoder.finish().unwrap();
    assert!(decoder.terminal_seen());
    let StreamTerminal::Completed { response } = terminal
        .into_iter()
        .find_map(|event| match event {
            LanguageStreamEvent::Terminal(terminal) => Some(terminal),
            _ => None,
        })
        .unwrap()
    else {
        panic!("expected a successfully projected terminal response")
    };
    (events, *response)
}

fn encode_all(events: &[LanguageStreamEvent]) -> Vec<Bytes> {
    let mut encoder = GenerateContentSseEncoder::new(MODEL).unwrap();
    let frames = events
        .iter()
        .flat_map(|event| encoder.encode(event).unwrap())
        .collect();
    assert!(encoder.terminal_seen());
    encoder.finish().unwrap();
    frames
}

fn terminal(response: LanguageResponse) -> LanguageStreamEvent {
    LanguageStreamEvent::Terminal(StreamTerminal::Completed {
        response: Box::new(response),
    })
}

fn candidate_parts(response_id: &str, parts: Value) -> Value {
    json!({"modelVersion": MODEL, "responseId": response_id, "candidates": [{
        "index": 0, "content": {"role": "model", "parts": parts}, "finishReason": "STOP"
    }]})
}

fn replayed_parts(response: &LanguageResponse) -> Value {
    let history = response.project_assistant_history().into_message().unwrap();
    let request = LanguageRequest::new(vec![history, Message::user("continue")]);
    encode_language_request(
        &request,
        &ModelId::new(MODEL).unwrap(),
        &scope(),
        &GenerateContentLanguageConfig::default(),
    )
    .unwrap()["contents"][0]["parts"]
        .clone()
}

fn response(
    reason: LanguageCompletionReason,
    content: Vec<ContentPart>,
    usage: Usage,
) -> LanguageResponse {
    LanguageResponse::new(LanguageTermination::Completed(reason), content, usage).unwrap()
}

fn text_delta(delta: &str) -> LanguageStreamEvent {
    LanguageStreamEvent::TextDelta {
        id: "text".into(),
        delta: delta.into(),
    }
}

fn reasoning_delta(delta: &str) -> LanguageStreamEvent {
    LanguageStreamEvent::ReasoningDelta {
        id: "reasoning".into(),
        delta: delta.into(),
    }
}

fn tool_start(id: &str) -> LanguageStreamEvent {
    LanguageStreamEvent::ToolInputStart {
        id: id.into(),
        name: "lookup".into(),
        owner: ExecutionOwner::Local,
    }
}

fn tool_delta(id: &str, delta: &str) -> LanguageStreamEvent {
    LanguageStreamEvent::ToolInputDelta {
        id: id.into(),
        delta: delta.into(),
    }
}

fn citation() -> Citation {
    Citation {
        source_id: "source".into(),
        title: Some("Source title".into()),
        url: Some("https://example.test/source".into()),
        start: Some(0),
        end: Some(5),
        provider: BTreeMap::new(),
    }
}

fn without_replay(response: &LanguageResponse) -> Vec<&ContentPart> {
    response
        .content()
        .iter()
        .filter(|part| !matches!(part, ContentPart::ProviderOpaque(_)))
        .collect()
}

#[test]
fn json_and_sse_project_openai_responses_without_leaking_opaque_companions() {
    let upstream: LanguageResponse = serde_json::from_str(include_str!(
        "../../tests/fixtures/generate_content/openai-responses-canonical.json"
    ))
    .unwrap();
    let opaque: Vec<_> = upstream
        .content()
        .iter()
        .filter_map(|part| match part {
            ContentPart::ProviderOpaque(item) => Some(item),
            _ => None,
        })
        .collect();
    assert_eq!(opaque.len(), 3);
    assert!(
        opaque
            .iter()
            .all(|item| item.kind() == "response.output_item")
    );
    let call = upstream
        .content()
        .iter()
        .find_map(|part| match part {
            ContentPart::ToolCall(call) => Some(call),
            _ => None,
        })
        .unwrap();
    let citation = upstream
        .content()
        .iter()
        .find_map(|part| match part {
            ContentPart::Citation(citation) => Some(citation),
            _ => None,
        })
        .unwrap();

    let wire = encode_generate_content_response(&upstream, MODEL).unwrap();
    assert_eq!(
        wire,
        json!({
            "modelVersion": MODEL, "responseId":"resp-gateway",
            "candidates":[{"index":0, "content":{"role":"model", "parts":[
                {"text":"Check.", "thought":true}, {"text":"Hello, world"},
                {"functionCall":{"id":"call-tool", "name":"lookup", "args":{"query_key":"abc"}}}
            ]}, "groundingMetadata":{"groundingChunks":[{"web":{"uri":"https://example.test/source", "title":"Source"}}]}, "finishReason":"STOP"}],
            "usageMetadata":{"promptTokenCount":12, "candidatesTokenCount":3, "totalTokenCount":21, "cachedContentTokenCount":0, "thoughtsTokenCount":2, "toolUsePromptTokenCount":4}
        })
    );
    let direct = decode_json(&wire);

    let frames = encode_all(&[
        LanguageStreamEvent::Started {
            id: upstream.id().map(str::to_owned),
            model: upstream.model().cloned(),
        },
        reasoning_delta("Check."),
        LanguageStreamEvent::ProviderOpaque(opaque[0].clone()),
        text_delta("Hello, "),
        text_delta("world"),
        LanguageStreamEvent::Citation(citation.clone()),
        LanguageStreamEvent::ProviderOpaque(opaque[1].clone()),
        tool_start(call.id()),
        tool_delta(call.id(), r#"{"query_key":"#),
        tool_delta(call.id(), r#""abc"}"#),
        LanguageStreamEvent::ToolCall(call.clone()),
        LanguageStreamEvent::ProviderOpaque(opaque[2].clone()),
        terminal(upstream),
    ]);
    assert_eq!(frames.len(), 6);
    assert!(
        frames
            .iter()
            .all(|frame| !frame_data(frame).contains("opaque-upstream-marker"))
    );
    let (events, streamed) = decode_sse(&frames);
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
            .filter(|event| matches!(event, LanguageStreamEvent::ReasoningDelta { .. }))
            .count(),
        1
    );
    assert_eq!(streamed, direct);
}

#[test]
fn native_parts_keep_signatures_without_duplicating_portable_siblings() {
    let parts = json!([
        {"text":"","thought":true,"thoughtSignature":"signature-only"},
        {"text":"analysis","thought":true,"thoughtSignature":"thought-sig"},
        {"executableCode":{"language":"PYTHON","code":"1 + 2"}},
        {"text":"done","thoughtSignature":"text-sig"},
        {"functionCall":{"id":"call-native","name":"lookup","args":{}},"thoughtSignature":"tool-sig"}
    ]);
    let wire = json!({
        "modelVersion":MODEL, "responseId":"native-1", "candidates":[{
            "index":0, "content":{"role":"model","parts":parts}, "finishReason":"STOP"
        }]
    });
    let canonical = decode_json(&wire);
    assert_eq!(
        encode_generate_content_response(&canonical, MODEL).unwrap(),
        wire
    );
    let terminal_only = encode_all(&[terminal(canonical.clone())]);
    assert_eq!(decode_sse(&terminal_only).1, canonical);
}

#[test]
fn live_signed_text_and_thought_keep_metadata_at_the_original_position() {
    let parts = json!([
        {"text":"repeat"},
        {"text":"repeat","thoughtSignature":"text-sig","partMetadata":{"source":"text"},"extra":"keep"},
        {"text":"analysis","thought":true},
        {"text":"analysis","thought":true,"thoughtSignature":"thought-sig"}
    ]);
    let wire = candidate_parts("signed-text", parts.clone());
    let mut decoder = GenerateContentStreamDecoder::new(scope(), ModelId::new(MODEL).unwrap());
    let mut events = decoder.decode(&wire.to_string()).unwrap();
    events.extend(decoder.finish().unwrap());
    let frames = encode_all(&events);
    let forwarded: Vec<Value> = frames
        .iter()
        .take(4)
        .map(|frame| {
            let value: Value = serde_json::from_str(frame_data(frame)).unwrap();
            value["candidates"][0]["content"]["parts"][0].clone()
        })
        .collect();
    assert_eq!(Value::Array(forwarded), parts);
    let (_, streamed) = decode_sse(&frames);
    assert_eq!(streamed, decode_json(&wire));
    assert_eq!(replayed_parts(&streamed), parts);
}

#[test]
fn terminal_only_signatures_follow_already_emitted_text_without_duplication() {
    for delta in ["answer", "ans"] {
        let signed = json!({"text":"answer","thoughtSignature":"late-sig","partMetadata":{"source":"terminal"}});
        let canonical = decode_json(&candidate_parts("late-signed-text", json!([signed])));
        let frames = encode_all(&[text_delta(delta), terminal(canonical)]);
        assert_eq!(frames.len(), 3);
        let mut trailing = signed;
        trailing["text"] = json!(&"answer"[delta.len()..]);
        let expected = json!([{"text":delta}, trailing]);
        let (_, streamed) = decode_sse(&frames);
        assert_eq!(streamed.output_text().as_deref(), Some("answer"));
        assert_eq!(replayed_parts(&streamed), expected);
        assert_eq!(
            encode_generate_content_response(&streamed, MODEL).unwrap()["candidates"][0]["content"]
                ["parts"],
            expected
        );
    }
}

#[test]
fn replay_pairs_signed_parts_with_the_adjacent_repeated_sibling() {
    for thought in [false, true] {
        let mut unsigned = json!({"text":"repeat"});
        let mut separator = json!({"text":"separator"});
        let mut signed = json!({"text":"repeat","thoughtSignature":"repeat-sig"});
        if thought {
            unsigned["thought"] = json!(true);
            signed["thought"] = json!(true);
        } else {
            separator["thought"] = json!(true);
        }
        let expected = json!([unsigned, separator, signed]);
        let response = decode_json(&candidate_parts("repeated-text", expected.clone()));
        assert_eq!(replayed_parts(&response), expected);
    }
}

#[test]
fn large_adjacent_wire_text_remains_one_canonical_part_and_round_trips() {
    for thought in [false, true] {
        let first = "x".repeat(600 * 1024);
        let second = "é".repeat(300 * 1024);
        let parts = [text_part(&first, thought), text_part(&second, thought)];
        let canonical = decode_json(&candidate_parts("large-text", json!(parts)));
        let mut decoder = GenerateContentStreamDecoder::new(scope(), ModelId::new(MODEL).unwrap());
        let mut events = decoder
            .decode(
                &json!({
                    "responseId": "large-text", "modelVersion": MODEL,
                    "candidates": [{"content": {"parts": [parts[0]]}}]
                })
                .to_string(),
            )
            .unwrap();
        events.extend(
            decoder
                .decode(&candidate_parts("large-text", json!([parts[1]])).to_string())
                .unwrap(),
        );
        events.extend(decoder.finish().unwrap());
        let Some(StreamTerminal::Completed { response }) =
            events.last().and_then(LanguageStreamEvent::terminal)
        else {
            panic!("expected a completed response");
        };
        assert_eq!(response.as_ref(), &canonical);
        assert_eq!(canonical.content().len(), 1);
        let wire = encode_generate_content_response(&canonical, MODEL).unwrap();
        assert_eq!(
            wire["candidates"][0]["content"]["parts"]
                .as_array()
                .unwrap()
                .len(),
            2
        );
        assert_eq!(decode_json(&wire), canonical);
        assert_eq!(decode_sse(&encode_all(&events)).1, canonical);
    }
}

#[test]
fn live_gemini_tool_call_keeps_its_terminal_thought_signature() {
    let mut decoder = GenerateContentStreamDecoder::new(scope(), ModelId::new(MODEL).unwrap());
    let mut encoder = GenerateContentSseEncoder::new(MODEL).unwrap();
    let upstream = json!({
        "responseId":"live-signed-call", "candidates":[{"content":{"role":"model", "parts":[
            {"functionCall":{"name":"lookup", "args":{"q":"example"}},"thoughtSignature":"c2ln"}
        ]}}]
    });
    let events = decoder.decode(&upstream.to_string()).unwrap();
    assert!(
        events
            .iter()
            .any(|event| matches!(event, LanguageStreamEvent::ToolCall(_)))
    );
    for event in events {
        assert!(encoder.encode(&event).unwrap().is_empty());
    }
    let finish = json!({"candidates":[{"finishReason":"STOP"}]});
    let mut events = decoder.decode(&finish.to_string()).unwrap();
    events.extend(decoder.finish().unwrap());
    let Some(StreamTerminal::Completed { response }) =
        events.last().and_then(LanguageStreamEvent::terminal)
    else {
        panic!("expected a completed response");
    };
    let [
        ContentPart::ToolCall(_),
        ContentPart::ProviderOpaque(companion),
    ] = response.content()
    else {
        panic!("expected a call and its signed Gemini companion");
    };
    assert!(
        encoder
            .encode(&LanguageStreamEvent::ProviderOpaque(companion.clone()))
            .unwrap()
            .is_empty()
    );
    let expected = encode_generate_content_response(response, MODEL).unwrap();
    let frames: Vec<_> = events
        .iter()
        .flat_map(|event| encoder.encode(event).unwrap())
        .collect();
    assert_eq!(frames.len(), 2);
    let call_frame: Value = serde_json::from_str(frame_data(&frames[0])).unwrap();
    let parts = &call_frame["candidates"][0]["content"]["parts"];
    assert_eq!(parts, &expected["candidates"][0]["content"]["parts"]);
    assert_eq!(parts[0]["thoughtSignature"], "c2ln");
    encoder.finish().unwrap();
    assert_eq!(
        decode_sse(&frames)
            .0
            .iter()
            .filter(|event| matches!(event, LanguageStreamEvent::ToolCall(_)))
            .count(),
        1
    );
}

#[test]
fn live_text_after_a_tool_call_waits_for_its_native_companion() {
    let parts = json!([
        {"text":"before"},
        {"functionCall":{"id":"call-between","name":"lookup","args":{}},"thoughtSignature":"tool-sig"},
        {"text":"after"}
    ]);
    let wire = candidate_parts("ordered-tool", parts.clone());
    let mut decoder = GenerateContentStreamDecoder::new(scope(), ModelId::new(MODEL).unwrap());
    let mut encoder = GenerateContentSseEncoder::new(MODEL).unwrap();
    let mut frames: Vec<_> = decoder
        .decode(&wire.to_string())
        .unwrap()
        .iter()
        .flat_map(|event| encoder.encode(event).unwrap())
        .collect();
    assert_eq!(frames.len(), 1);
    assert!(frame_data(&frames[0]).contains("before"));
    frames.extend(
        decoder
            .finish()
            .unwrap()
            .iter()
            .flat_map(|event| encoder.encode(event).unwrap()),
    );
    assert_eq!(decode_sse(&frames).1, decode_json(&wire));
}

#[test]
fn terminal_call_can_complete_a_truncated_tool_input() {
    let call = ToolCall::local("call-terminal", "lookup", json!({"query":"example"})).unwrap();
    let frames = encode_all(&[
        tool_start(call.id()),
        tool_delta(call.id(), r#"{"query":"ex"#),
        terminal(response(
            LanguageCompletionReason::ToolCalls,
            vec![ContentPart::ToolCall(call.clone())],
            Usage::default(),
        )),
    ]);
    assert_eq!(frames.len(), 2);
    let (_, response) = decode_sse(&frames);
    assert_eq!(
        without_replay(&response),
        vec![&ContentPart::ToolCall(call)]
    );
}

#[test]
fn terminal_fills_missing_text_and_discards_unconfirmed_function_input() {
    let citation = citation();
    let finish = response(
        LanguageCompletionReason::ToolCalls,
        vec![
            ContentPart::text("hello"),
            ContentPart::text(" world"),
            ContentPart::Citation(citation.clone()),
        ],
        Usage::default().with_total_tokens(8),
    );
    let frames = encode_all(&[
        text_delta("hello w"),
        tool_start("call-flush"),
        tool_delta("call-flush", r#"{"query":"world"}"#),
        LanguageStreamEvent::Citation(citation),
        LanguageStreamEvent::Usage(UsageUpdate::delta(Usage::default().with_input_tokens(4))),
        LanguageStreamEvent::Usage(UsageUpdate::delta(Usage::default().with_input_tokens(2))),
        terminal(finish),
    ]);
    assert_eq!(frames.len(), 4);
    let (_, decoded) = decode_sse(&frames);
    assert_eq!(decoded.output_text().as_deref(), Some("hello world"));
    assert_eq!(decoded.usage().input_tokens_opt(), Some(6));
    assert_eq!(decoded.usage().total_tokens_opt(), Some(8));
    assert_eq!(decoded.usage().output_tokens_opt(), None);
    assert_eq!(
        decoded
            .content()
            .iter()
            .filter(|part| matches!(part, ContentPart::Citation(_)))
            .count(),
        1
    );
    assert!(
        decoded
            .content()
            .iter()
            .all(|part| !matches!(part, ContentPart::ToolCall(_)))
    );
    let id = decoded.id().unwrap();
    assert!(id.starts_with("gemini-"));
    for frame in frames {
        assert_eq!(
            serde_json::from_str::<Value>(frame_data(&frame)).unwrap()["responseId"],
            id
        );
    }
}

#[test]
fn parseable_tool_input_without_a_call_never_produces_a_function_call() {
    for (termination, finish) in [
        (
            LanguageTermination::Incomplete(LanguageIncompleteReason::MaxOutputTokens),
            "MAX_TOKENS",
        ),
        (
            LanguageTermination::Incomplete(LanguageIncompleteReason::ContentFilter),
            "SAFETY",
        ),
        (
            LanguageTermination::Completed(LanguageCompletionReason::Stop),
            "STOP",
        ),
    ] {
        let frames = encode_all(&[
            tool_start("call-partial"),
            tool_delta("call-partial", r#"{"q":"example"}"#),
            terminal(LanguageResponse::new(termination, vec![], Usage::default()).unwrap()),
        ]);
        assert_eq!(frames.len(), 1);
        let wire: Value = serde_json::from_str(frame_data(&frames[0])).unwrap();
        assert_eq!(wire["candidates"][0]["content"]["parts"], json!([]));
        assert_eq!(wire["candidates"][0]["finishReason"], finish);
    }
}

#[test]
fn rejects_a_terminal_that_omits_or_changes_a_committed_call() {
    let call = ToolCall::local("call-committed", "lookup", json!({"q":"example"})).unwrap();
    let changed = ToolCall::local(call.id(), call.name(), json!({"q":"other"})).unwrap();
    for parts in [vec![], vec![ContentPart::ToolCall(changed)]] {
        let mut encoder = GenerateContentSseEncoder::new(MODEL).unwrap();
        encoder
            .encode(&LanguageStreamEvent::ToolCall(call.clone()))
            .unwrap();
        let error = encoder
            .encode(&terminal(response(
                LanguageCompletionReason::Stop,
                parts,
                Usage::default(),
            )))
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::ProtocolViolation);
    }
}

#[test]
fn opaque_function_data_cannot_confirm_a_pending_call() {
    let upstream = decode_json(&json!({"responseId":"native", "candidates":[{
        "content":{"parts":[{"functionCall":{"id":"call", "name":"lookup", "args":{}}}]},
        "finishReason":"STOP"
    }]}));
    let [ContentPart::ToolCall(_), ContentPart::ProviderOpaque(item)] = upstream.content() else {
        panic!("expected a tool call and its replay item");
    };
    let frames = encode_all(&[
        tool_start("call"),
        tool_delta("call", "{}"),
        LanguageStreamEvent::ProviderOpaque(item.clone()),
        terminal(response(
            LanguageCompletionReason::Stop,
            vec![ContentPart::ProviderOpaque(item.clone())],
            Usage::default(),
        )),
    ]);
    assert_eq!(frames.len(), 1);
    assert!(decode_sse(&frames).1.content().is_empty());
}

#[test]
fn omits_candidate_tokens_when_only_total_output_and_reasoning_are_known() {
    let response = response(
        LanguageCompletionReason::Stop,
        vec![],
        Usage::default()
            .with_output_tokens(5)
            .with_reasoning_tokens(2),
    );
    let wire = encode_generate_content_response(&response, MODEL).unwrap();
    assert_eq!(wire["usageMetadata"], json!({"thoughtsTokenCount": 2}));
}

#[test]
fn multimodal_usage_round_trips_through_json_and_sse() {
    let mut wire = candidate_parts("multimodal-usage", json!([]));
    wire["usageMetadata"] = json!({
        "promptTokenCount": 8,
        "promptTokensDetails": [{"modality":"AUDIO","tokenCount":3}],
        "candidatesTokenCount": 11,
        "candidatesTokensDetails": [
            {"modality":"AUDIO","tokenCount":5},
            {"modality":"IMAGE","tokenCount":2},
            {"modality":"TEXT","tokenCount":4}
        ],
        "thoughtsTokenCount": 2
    });
    let canonical = decode_json(&wire);
    let usage = canonical.usage();
    assert_eq!(usage.output_tokens_opt(), Some(11));
    assert_eq!(usage.text_output_tokens().value(), Some(4));
    assert_eq!(usage.audio_output_tokens.value(), Some(5));
    assert_eq!(usage.audio_input_tokens.value(), Some(3));
    assert_eq!(
        decode_json(&encode_generate_content_response(&canonical, MODEL).unwrap()).usage(),
        usage
    );

    let mut decoder = GenerateContentStreamDecoder::new(scope(), ModelId::new(MODEL).unwrap());
    let events = decoder.decode(&wire.to_string()).unwrap();
    assert!(events.iter().any(
        |event| matches!(event, LanguageStreamEvent::Usage(update) if update.usage() == usage)
    ));
    let frames = encode_all(&[
        LanguageStreamEvent::Usage(UsageUpdate::snapshot(usage.clone())),
        terminal(response(
            LanguageCompletionReason::Stop,
            vec![],
            Usage::default(),
        )),
    ]);
    assert_eq!(decode_sse(&frames).1.usage(), usage);

    let audio = Usage::default()
        .with_output_tokens(5)
        .with_audio_output_tokens(5);
    let frames = encode_all(&[terminal(response(
        LanguageCompletionReason::Stop,
        vec![],
        audio,
    ))]);
    let streamed = decode_sse(&frames).1;
    assert_eq!(streamed.usage().text_output_tokens().value(), None);
    assert_eq!(streamed.usage().audio_output_tokens.value(), Some(5));
}

#[test]
fn projects_incomplete_and_refused_terminals_without_inventing_usage() {
    for (termination, reason) in [
        (
            LanguageTermination::Incomplete(LanguageIncompleteReason::MaxOutputTokens),
            "MAX_TOKENS",
        ),
        (
            LanguageTermination::Incomplete(LanguageIncompleteReason::ContentFilter),
            "SAFETY",
        ),
        (
            LanguageTermination::Completed(LanguageCompletionReason::Refusal),
            "SAFETY",
        ),
        (
            LanguageTermination::Incomplete(LanguageIncompleteReason::Other(
                "private-finish-marker".into(),
            )),
            "OTHER",
        ),
    ] {
        let response = LanguageResponse::new(
            termination,
            vec![ContentPart::Refusal {
                reason: Some("Cannot help".into()),
            }],
            Usage::default(),
        )
        .unwrap();
        let wire = encode_generate_content_response(&response, MODEL).unwrap();
        assert_eq!(wire["candidates"][0]["finishReason"], reason);
        assert_eq!(
            wire["candidates"][0]["content"]["parts"][0]["text"],
            "Cannot help"
        );
        assert!(wire.get("usageMetadata").is_none());
        let direct = decode_json(&wire);
        let frames = encode_all(&[
            LanguageStreamEvent::Refusal {
                reason: Some("Cannot help".into()),
            },
            terminal(response),
        ]);
        let (_, streamed) = decode_sse(&frames);
        assert_eq!(without_replay(&streamed), without_replay(&direct));
        assert_eq!(streamed.termination(), direct.termination());
        assert_eq!(streamed.usage(), &Usage::default());
        assert!(!wire.to_string().contains("private-finish-marker"));
    }
}

#[test]
fn failed_and_cancelled_terminals_do_not_forward_upstream_error_text() {
    for (terminal, status) in [
        (
            StreamTerminal::Failed {
                error: Error::new(ErrorKind::RateLimited, "private-error-message"),
                partial: None,
            },
            "RESOURCE_EXHAUSTED",
        ),
        (
            StreamTerminal::Cancelled {
                reason: "private-cancellation".into(),
                partial: None,
            },
            "CANCELLED",
        ),
    ] {
        let frames = encode_all(&[LanguageStreamEvent::Terminal(terminal)]);
        let data = frame_data(&frames[0]);
        assert!(!data.contains("private"));
        assert_eq!(
            serde_json::from_str::<Value>(data).unwrap()["error"]["status"],
            status
        );
        let mut decoder = GenerateContentStreamDecoder::new(scope(), ModelId::new(MODEL).unwrap());
        let events = decoder.decode(data).unwrap();
        assert!(events.last().unwrap().terminal().is_some());
        assert!(decoder.finish().unwrap().is_empty());
    }
}

#[test]
fn rejects_eof_conflicts_bounds_and_non_object_tool_input() {
    let mut encoder = GenerateContentSseEncoder::new(MODEL).unwrap();
    assert_eq!(
        encoder.finish().unwrap_err().kind(),
        ErrorKind::UnexpectedEof
    );
    encoder
        .encode(&LanguageStreamEvent::Started {
            id: Some("private-response-id".into()),
            model: Some(ModelId::new("private-model").unwrap()),
        })
        .unwrap();
    encoder.encode(&text_delta("private-text")).unwrap();
    assert!(!format!("{encoder:?}").contains("private"));
    let conflict = response(
        LanguageCompletionReason::Stop,
        vec![ContentPart::text("other")],
        Usage::default(),
    );
    assert_eq!(
        encoder.encode(&terminal(conflict)).unwrap_err().kind(),
        ErrorKind::ProtocolViolation
    );
    assert!(!encoder.terminal_seen());
    assert_eq!(
        encoder
            .encode(&text_delta(&"x".repeat(MAX_PROVIDER_METADATA_BYTES)))
            .unwrap_err()
            .kind(),
        ErrorKind::ResponseLimit
    );
    let matching = response(
        LanguageCompletionReason::Stop,
        vec![ContentPart::text("private-text")],
        Usage::default(),
    );
    encoder.encode(&terminal(matching)).unwrap();
    assert_eq!(
        encoder.encode(&text_delta("late")).unwrap_err().kind(),
        ErrorKind::ProtocolViolation
    );

    let mut encoder = GenerateContentSseEncoder::new(MODEL).unwrap();
    encoder.encode(&tool_start("call")).unwrap();
    encoder
        .encode(&tool_delta("call", r#"{"secret":"payload"}"#))
        .unwrap();
    let wrong = ToolCall::local("call", "lookup", json!({"different":42})).unwrap();
    let error = encoder
        .encode(&LanguageStreamEvent::ToolCall(wrong))
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::ProtocolViolation);
    assert!(!format!("{error:?} {error}").contains("payload"));

    let args = ToolCall::local("call", "lookup", json!(["x"])).unwrap();
    let response = response(
        LanguageCompletionReason::ToolCalls,
        vec![ContentPart::ToolCall(args)],
        Usage::default(),
    );
    assert_eq!(
        encode_generate_content_response(&response, MODEL)
            .unwrap_err()
            .kind(),
        ErrorKind::Unsupported
    );
}

#[test]
fn only_gemini_provenance_can_emit_native_parts() {
    let other_scope = ProviderScope::new(ProviderId::new("openai").unwrap())
        .with_protocol(ProtocolId::new("openai-responses").unwrap())
        .with_replay_domain(ReplayDomain::official(
            ReplayDomainId::new("openai-api").unwrap(),
        ));
    let bogus = OpaqueProviderItem::new(
        ProviderProvenance::from_scope(&other_scope, ModelId::new(MODEL).unwrap()).unwrap(),
        GENERATE_CONTENT_PART_KIND,
        json!({"text":"do not forward"}),
    )
    .unwrap();
    let response = response(
        LanguageCompletionReason::Stop,
        vec![ContentPart::ProviderOpaque(bogus.clone())],
        Usage::default(),
    );
    let wire = encode_generate_content_response(&response, MODEL).unwrap();
    assert_eq!(wire["candidates"][0]["content"]["parts"], json!([]));
    let frames = encode_all(&[
        LanguageStreamEvent::ProviderOpaque(bogus),
        terminal(response),
    ]);
    assert_eq!(frames.len(), 1);
    assert!(decode_sse(&frames).1.content().is_empty());
}

#[test]
fn emits_candidates_token_count_when_reasoning_tokens_are_unknown() {
    let usage = Usage::default()
        .with_input_tokens(10)
        .with_output_tokens(7)
        .with_total_tokens(17);
    let resp = response(
        LanguageCompletionReason::Stop,
        vec![ContentPart::text("hello")],
        usage,
    );
    let wire = encode_generate_content_response(&resp, MODEL).unwrap();
    assert_eq!(wire["usageMetadata"]["promptTokenCount"], 10);
    assert_eq!(wire["usageMetadata"]["candidatesTokenCount"], 7);
    assert_eq!(wire["usageMetadata"]["totalTokenCount"], 17);

    let frames = encode_all(&[text_delta("hello"), terminal(resp)]);
    let (_, decoded) = decode_sse(&frames);
    assert_eq!(decoded.usage().input_tokens_opt(), Some(10));
    assert_eq!(decoded.usage().output_tokens_opt(), Some(7));
}
