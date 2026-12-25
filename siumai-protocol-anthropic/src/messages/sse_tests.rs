use bytes::Bytes;
use serde::Deserialize;
use serde_json::{Value, json};
use siumai_core::{
    ContentPart, Error, ErrorKind, ExecutionOwner, LanguageCompletionReason,
    LanguageIncompleteReason, LanguageResponse, LanguageStreamDecoder, LanguageStreamEvent,
    LanguageTermination, ModelId, OpaqueProviderItem, ProtocolId, ProviderId, ProviderProvenance,
    ProviderScope, ReplayDomain, ReplayDomainId, SensitiveResponse, StreamTerminal, ToolCall,
    Usage, UsageUpdate, UsageValue,
};

use super::{
    MessagesProjectionMode, MessagesSseEncoder, MessagesStreamDecoder, decode_response,
    encode_messages_response, encode_messages_response_with_mode,
};

fn model() -> ModelId {
    ModelId::new("public-model").unwrap()
}

fn scope() -> ProviderScope {
    ProviderScope::new(ProviderId::new("fixture").unwrap())
        .with_protocol(ProtocolId::new(super::PROTOCOL_ID).unwrap())
        .with_replay_domain(ReplayDomain::custom(
            ReplayDomainId::new("fixture").unwrap(),
        ))
}

fn usage() -> Usage {
    Usage::default()
        .with_input_tokens(9)
        .with_no_cache_input_tokens(7)
        .with_output_tokens(3)
        .with_text_output_tokens(2)
        .with_total_tokens(12)
        .with_reasoning_tokens(1)
        .with_cache_read_tokens(0)
        .with_cache_write_tokens(2)
        .with_provider_value("private", json!("PRIVATE_USAGE"))
}

fn observed_usage() -> LanguageStreamEvent {
    LanguageStreamEvent::Usage(UsageUpdate::snapshot(usage()))
}

fn call() -> ToolCall {
    ToolCall::local("toolu_1", "lookup", json!({"city":"Oslo"})).unwrap()
}

fn response(parts: Vec<ContentPart>, reason: LanguageTermination) -> LanguageResponse {
    LanguageResponse::new(reason, parts, usage())
        .unwrap()
        .with_id("msg_fixture")
        .with_model(model())
}

fn complete(response: LanguageResponse) -> LanguageStreamEvent {
    LanguageStreamEvent::Terminal(StreamTerminal::Completed {
        response: Box::new(response),
    })
}

fn start() -> LanguageStreamEvent {
    LanguageStreamEvent::Started {
        id: Some("msg_fixture".into()),
        model: Some(model()),
    }
}

fn stop() -> LanguageTermination {
    LanguageTermination::Completed(LanguageCompletionReason::Stop)
}

fn tools() -> LanguageTermination {
    LanguageTermination::Completed(LanguageCompletionReason::ToolCalls)
}

fn frame_data(frame: &Bytes) -> Value {
    let frame = std::str::from_utf8(frame).unwrap();
    let (event, data) = frame
        .strip_suffix("\n\n")
        .unwrap()
        .split_once("\ndata: ")
        .unwrap();
    let value: Value = serde_json::from_str(data).unwrap();
    assert_eq!(event.strip_prefix("event: ").unwrap(), value["type"]);
    value
}

#[derive(Deserialize)]
struct RequiredMessageUsage {
    input_tokens: u64,
    output_tokens: u64,
}

#[derive(Deserialize)]
struct RequiredDeltaUsage {
    output_tokens: u64,
}

fn assert_wire_usage(value: &Value, input: u64, output: u64) {
    let usage: RequiredMessageUsage = serde_json::from_value(value.clone()).unwrap();
    assert_eq!((usage.input_tokens, usage.output_tokens), (input, output));
}

fn decode_frames(frames: &[Bytes]) -> StreamTerminal {
    let mut decoder = MessagesStreamDecoder::new(scope(), model());
    let mut terminal = None;
    let mut next_index = 0;
    let mut open_index = None;
    for frame in frames {
        let value = frame_data(frame);
        match value["type"].as_str().unwrap() {
            "message_start" => {
                serde_json::from_value::<RequiredMessageUsage>(value["message"]["usage"].clone())
                    .expect("Anthropic MessageStartEvent.message.usage");
            }
            "message_delta" => {
                let usage = serde_json::from_value::<RequiredDeltaUsage>(value["usage"].clone())
                    .expect("Anthropic MessageDeltaEvent.usage");
                assert_eq!(
                    Value::from(usage.output_tokens),
                    value["usage"]["output_tokens"]
                );
            }
            "content_block_start" => {
                assert!(open_index.is_none());
                assert_eq!(value["index"], next_index);
                open_index = Some(next_index);
                next_index += 1;
            }
            "content_block_delta" => assert_eq!(value["index"].as_u64(), open_index),
            "content_block_stop" => assert_eq!(value["index"].as_u64(), open_index.take()),
            "message_stop" => assert!(open_index.is_none()),
            _ => {}
        }
        for event in decoder.decode(&value.to_string()).unwrap() {
            if let LanguageStreamEvent::Terminal(outcome) = event {
                assert!(terminal.replace(outcome).is_none());
            }
        }
    }
    assert!(decoder.terminal_seen());
    assert!(decoder.finish().unwrap().is_empty());
    terminal.unwrap()
}

fn assert_round_trip(decoded: &LanguageResponse, expected: &LanguageResponse) {
    assert_eq!(decoded.content(), expected.content());
    assert_eq!(decoded.termination(), expected.termination());
    assert_eq!(decoded.model(), expected.model());
    assert_eq!(decoded.id(), expected.id());
    assert_eq!(decoded.usage().input_tokens, expected.usage().input_tokens);
    assert_eq!(
        decoded.usage().output_tokens,
        expected.usage().output_tokens
    );
    assert_eq!(
        decoded.usage().cache_read_tokens,
        expected.usage().cache_read_tokens
    );
    assert_eq!(
        decoded.usage().cache_write_tokens,
        expected.usage().cache_write_tokens
    );
    assert_eq!(
        decoded.usage().reasoning_tokens,
        expected.usage().reasoning_tokens
    );
    assert_eq!(
        decoded.usage().text_output_tokens(),
        expected.usage().text_output_tokens()
    );
}

#[test]
fn response_and_terminal_only_sse_round_trip_ordered_content_and_stop_reasons() {
    let text = ContentPart::text("Hello\nworld");
    let call = ContentPart::ToolCall(call());
    let refusal = LanguageTermination::Completed(LanguageCompletionReason::Refusal);
    for (parts, reason, wire_reason) in [
        (vec![text.clone()], stop(), "end_turn"),
        (vec![call.clone()], tools(), "tool_use"),
        (vec![text.clone(), call, text.clone()], tools(), "tool_use"),
        (
            vec![ContentPart::Refusal {
                reason: Some("Cannot help".into()),
            }],
            refusal.clone(),
            "refusal",
        ),
        (
            vec![ContentPart::Refusal {
                reason: Some(String::new()),
            }],
            refusal.clone(),
            "refusal",
        ),
        (
            vec![ContentPart::Refusal { reason: None }],
            refusal,
            "refusal",
        ),
        (
            vec![text],
            LanguageTermination::Incomplete(LanguageIncompleteReason::MaxOutputTokens),
            "max_tokens",
        ),
    ] {
        let expected = response(parts, reason);
        let encoded = encode_messages_response(&expected, &model()).unwrap();
        assert_eq!(encoded["stop_reason"], wire_reason);
        assert_wire_usage(&encoded["usage"], 7, 3);
        assert!(encoded["stop_sequence"].is_null());
        assert_eq!(encoded["usage"]["cache_read_input_tokens"], 0);
        let json = encoded.to_string();
        assert!(!json.contains("PRIVATE_") && !json.contains("signature"));
        assert_round_trip(
            &decode_response(json.as_bytes(), &scope(), &model()).unwrap(),
            &expected,
        );

        let mut encoder = MessagesSseEncoder::new();
        let frames = encoder.encode(&complete(expected.clone())).unwrap();
        assert_eq!(frame_data(&frames[0])["message"]["content"], json!([]));
        assert_wire_usage(&frame_data(&frames[0])["message"]["usage"], 7, 3);
        assert_eq!(
            frame_data(&frames[frames.len() - 2])["delta"]["stop_reason"],
            wire_reason
        );
        assert!(encoder.terminal_seen());
        encoder.finish().unwrap();
        let StreamTerminal::Completed { response: decoded } = decode_frames(&frames) else {
            panic!("expected completion")
        };
        assert_round_trip(&decoded, &expected);
    }
}

#[test]
fn streamed_and_terminal_only_blocks_are_combined_without_duplicate_content() {
    let call = call();
    let expected = response(
        vec![
            ContentPart::text("Hello"),
            ContentPart::text("second block"),
            ContentPart::ToolCall(call.clone()),
            ContentPart::text("tail"),
            ContentPart::ToolCall(ToolCall::local("toolu_2", "lookup", json!({})).unwrap()),
        ],
        tools(),
    );
    let events = [
        start(),
        LanguageStreamEvent::TextStart { id: "t".into() },
        LanguageStreamEvent::TextDelta {
            id: "t".into(),
            delta: "Hel".into(),
        },
        LanguageStreamEvent::TextDelta {
            id: "t".into(),
            delta: "lo".into(),
        },
        // The next blocks can arrive before TextEnd. The terminal drains them
        // in canonical start order even if the source omits that end event.
        LanguageStreamEvent::TextStart { id: "t2".into() },
        LanguageStreamEvent::TextDelta {
            id: "t2".into(),
            delta: "second block".into(),
        },
        LanguageStreamEvent::TextEnd { id: "t2".into() },
        LanguageStreamEvent::ToolInputStart {
            id: call.id().into(),
            name: call.name().into(),
            owner: ExecutionOwner::Local,
        },
        LanguageStreamEvent::ToolInputDelta {
            id: call.id().into(),
            delta: "{\"city\":".into(),
        },
        LanguageStreamEvent::ToolInputDelta {
            id: call.id().into(),
            delta: "\"Oslo\"}".into(),
        },
        LanguageStreamEvent::ToolCall(call),
        complete(expected.clone()),
    ];
    let mut encoder = MessagesSseEncoder::new();
    let frames: Vec<_> = events
        .iter()
        .flat_map(|event| encoder.encode(event).unwrap())
        .collect();
    let StreamTerminal::Completed { response: decoded } = decode_frames(&frames) else {
        panic!("expected completion")
    };
    assert_round_trip(&decoded, &expected);
}

#[test]
fn overlapping_text_and_parallel_tool_inputs_round_trip_in_start_order() {
    let first = call();
    let second = ToolCall::local("toolu_2", "lookup", json!({"city":"Rome"})).unwrap();
    let expected = response(
        vec![
            ContentPart::text("Think more"),
            ContentPart::text("Hello world"),
            ContentPart::ToolCall(first.clone()),
            ContentPart::ToolCall(second.clone()),
        ],
        tools(),
    );
    let events = [
        start(),
        observed_usage(),
        LanguageStreamEvent::TextStart { id: "t1".into() },
        LanguageStreamEvent::TextDelta {
            id: "t1".into(),
            delta: "Think".into(),
        },
        LanguageStreamEvent::TextStart { id: "t".into() },
        LanguageStreamEvent::TextDelta {
            id: "t".into(),
            delta: "Hello".into(),
        },
        LanguageStreamEvent::ToolInputStart {
            id: first.id().into(),
            name: first.name().into(),
            owner: ExecutionOwner::Local,
        },
        LanguageStreamEvent::ToolInputDelta {
            id: first.id().into(),
            delta: "{\"city\":".into(),
        },
        LanguageStreamEvent::ToolInputStart {
            id: second.id().into(),
            name: second.name().into(),
            owner: ExecutionOwner::Local,
        },
        LanguageStreamEvent::ToolInputDelta {
            id: second.id().into(),
            delta: second.arguments().to_string(),
        },
        LanguageStreamEvent::TextDelta {
            id: "t".into(),
            delta: " world".into(),
        },
        LanguageStreamEvent::TextDelta {
            id: "t1".into(),
            delta: " more".into(),
        },
        LanguageStreamEvent::ToolInputDelta {
            id: first.id().into(),
            delta: "\"Oslo\"}".into(),
        },
        LanguageStreamEvent::ToolCall(second),
        // Text blocks may remain open after tool input starts.
        LanguageStreamEvent::TextEnd { id: "t".into() },
        LanguageStreamEvent::TextEnd { id: "t1".into() },
        LanguageStreamEvent::ToolCall(first),
        complete(expected.clone()),
    ];
    let mut encoder = MessagesSseEncoder::new();
    let mut frames = Vec::new();
    for event in &events[..4] {
        frames.extend(encoder.encode(event).unwrap());
    }
    assert_eq!(frames.len(), 3);
    for event in &events[4..11] {
        assert!(encoder.encode(event).unwrap().is_empty());
    }
    for event in &events[11..] {
        frames.extend(encoder.encode(event).unwrap());
    }
    let StreamTerminal::Completed { response: decoded } = decode_frames(&frames) else {
        panic!("expected completion")
    };
    assert_round_trip(&decoded, &expected);
}

#[test]
fn terminal_completes_pending_parallel_tool_inputs() {
    let first = call();
    let second = ToolCall::local("toolu_2", "lookup", json!({})).unwrap();
    let expected = response(
        vec![
            ContentPart::ToolCall(first.clone()),
            ContentPart::ToolCall(second.clone()),
        ],
        tools(),
    );
    let mut encoder = MessagesSseEncoder::new();
    let frames: Vec<_> = [
        start(),
        LanguageStreamEvent::ToolInputStart {
            id: first.id().into(),
            name: first.name().into(),
            owner: ExecutionOwner::Local,
        },
        LanguageStreamEvent::ToolInputStart {
            id: second.id().into(),
            name: second.name().into(),
            owner: ExecutionOwner::Local,
        },
        LanguageStreamEvent::ToolInputDelta {
            id: first.id().into(),
            delta: first.arguments().to_string(),
        },
        complete(expected.clone()),
    ]
    .iter()
    .flat_map(|event| encoder.encode(event).unwrap())
    .collect();
    let StreamTerminal::Completed { response: decoded } = decode_frames(&frames) else {
        panic!("expected completion")
    };
    assert_round_trip(&decoded, &expected);
}

#[test]
fn assembled_content_is_split_into_bounded_utf8_frames() {
    let expected = response(vec![ContentPart::text("é😊a".repeat(200_000))], stop());
    let frames = MessagesSseEncoder::new()
        .encode(&complete(expected.clone()))
        .unwrap();
    assert!(frames.iter().all(|frame| frame.len() <= 1024 * 1024));
    let StreamTerminal::Completed { response: decoded } = decode_frames(&frames) else {
        panic!("expected completion")
    };
    assert_round_trip(&decoded, &expected);
}

#[test]
fn refusal_event_round_trips_with_stop_details_and_content_filter_mapping() {
    let expected = response(
        vec![ContentPart::Refusal {
            reason: Some("Declined".into()),
        }],
        LanguageTermination::Incomplete(LanguageIncompleteReason::ContentFilter),
    );
    let mut encoder = MessagesSseEncoder::new();
    let frames: Vec<_> = [
        start(),
        LanguageStreamEvent::Refusal {
            reason: Some("Decl".into()),
        },
        LanguageStreamEvent::Refusal {
            reason: Some("ined".into()),
        },
        complete(expected.clone()),
    ]
    .iter()
    .flat_map(|event| encoder.encode(event).unwrap())
    .collect();
    let StreamTerminal::Completed { response: decoded } = decode_frames(&frames) else {
        panic!("expected refusal")
    };
    assert_eq!(
        decoded.termination(),
        &LanguageTermination::Completed(LanguageCompletionReason::Refusal)
    );
    assert_eq!(decoded.content(), expected.content());
}

#[test]
fn failed_or_cancelled_streams_have_one_sanitized_error_terminal() {
    for terminal in [
        StreamTerminal::Failed {
            error: Error::new(ErrorKind::Provider, "PRIVATE_MESSAGE").with_sensitive_response(
                SensitiveResponse::new(Default::default(), b"PRIVATE_BODY".to_vec()),
            ),
            partial: None,
        },
        StreamTerminal::Cancelled {
            reason: "PRIVATE_CANCEL".into(),
            partial: None,
        },
    ] {
        let mut encoder = MessagesSseEncoder::new();
        let frames: Vec<_> = [
            start(),
            observed_usage(),
            LanguageStreamEvent::TextStart { id: "t".into() },
            LanguageStreamEvent::TextDelta {
                id: "t".into(),
                delta: "visible".into(),
            },
            LanguageStreamEvent::Terminal(terminal),
        ]
        .iter()
        .flat_map(|event| encoder.encode(event).unwrap())
        .collect();
        assert_eq!(
            frame_data(frames.last().unwrap())["error"]["type"],
            "api_error"
        );
        assert!(
            frames
                .iter()
                .all(|f| !std::str::from_utf8(f).unwrap().contains("PRIVATE_"))
        );
        assert!(matches!(
            decode_frames(&frames),
            StreamTerminal::Failed { .. }
        ));
        encoder.finish().unwrap();
        assert!(encoder.encode(&start()).is_err());
    }
}

#[test]
fn usage_stays_unknown_until_observed_and_cumulative_updates_survive_completion() {
    let empty =
        LanguageResponse::completed(Vec::new(), LanguageCompletionReason::Stop, Usage::default())
            .unwrap()
            .with_model(model());
    let mut encoder = MessagesSseEncoder::new();
    let frames: Vec<_> = [
        start(),
        LanguageStreamEvent::Usage(UsageUpdate::snapshot(
            Usage::default().with_input_tokens(7).with_output_tokens(0),
        )),
        LanguageStreamEvent::Usage(UsageUpdate::delta(Usage::default().with_output_tokens(3))),
        LanguageStreamEvent::Usage(UsageUpdate::snapshot(
            Usage::default().with_output_tokens(2),
        )),
        complete(empty),
    ]
    .iter()
    .flat_map(|event| encoder.encode(event).unwrap())
    .collect();
    let StreamTerminal::Completed { response: decoded } = decode_frames(&frames) else {
        panic!("expected completion")
    };
    assert_eq!(decoded.usage().input_tokens, UsageValue::Known(7));
    assert_eq!(decoded.usage().output_tokens, UsageValue::Known(3));
    assert_eq!(decoded.usage().cache_read_tokens, UsageValue::Unknown);
}

#[test]
fn unsupported_content_and_duplicate_or_non_object_tools_are_rejected() {
    let foreign_scope = ProviderScope::new(ProviderId::new("foreign").unwrap())
        .with_protocol(ProtocolId::new("foreign").unwrap())
        .with_replay_domain(ReplayDomain::custom(
            ReplayDomainId::new("foreign").unwrap(),
        ));
    let opaque = OpaqueProviderItem::new(
        ProviderProvenance::from_scope(&foreign_scope, model()).unwrap(),
        "private-state",
        json!({"data": "PRIVATE_OPAQUE"}),
    )
    .unwrap();
    for invalid in [
        vec![ContentPart::ToolCall(
            ToolCall::local("id", "lookup", json!([1])).unwrap(),
        )],
        vec![ContentPart::ProviderOpaque(opaque)],
        vec![ContentPart::image_url(
            "image/png",
            "https://example.test/image",
        )],
        vec![ContentPart::ToolCall(call()), ContentPart::ToolCall(call())],
    ] {
        let response = response(invalid, stop());
        let error = encode_messages_response(&response, &model()).unwrap_err();
        assert!(!format!("{error:?}").contains("PRIVATE_"));
        assert!(
            MessagesSseEncoder::new()
                .encode(&complete(response))
                .is_err()
        );
    }
    let mut encoder = MessagesSseEncoder::new();
    encoder.encode(&start()).unwrap();
    encoder
        .encode(&LanguageStreamEvent::ToolCall(call()))
        .unwrap();
    let conflicting = ToolCall::local(call().id(), "lookup", json!({"city":"Rome"})).unwrap();
    assert_eq!(
        encoder
            .encode(&complete(response(
                vec![ContentPart::ToolCall(conflicting)],
                tools()
            )))
            .unwrap_err()
            .kind(),
        ErrorKind::ProtocolViolation
    );
    assert!(!encoder.terminal_seen());
    assert!(
        encoder
            .encode(&LanguageStreamEvent::ToolCall(call()))
            .is_err()
    );
}

#[test]
fn lifecycle_and_encoded_frame_bounds_are_enforced() {
    let mut encoder = MessagesSseEncoder::new();
    assert_eq!(
        encoder.finish().unwrap_err().kind(),
        ErrorKind::UnexpectedEof
    );
    let text_start = LanguageStreamEvent::TextStart { id: "t".into() };
    assert!(encoder.encode(&text_start).is_err());
    encoder.encode(&start()).unwrap();
    assert!(encoder.encode(&start()).is_err());
    encoder.encode(&text_start).unwrap();
    let oversized = LanguageStreamEvent::TextDelta {
        id: "t".into(),
        delta: "\n".repeat(512 * 1024),
    };
    assert_eq!(
        encoder.encode(&oversized).unwrap_err().kind(),
        ErrorKind::ResponseLimit
    );
    encoder
        .encode(&LanguageStreamEvent::TextDelta {
            id: "t".into(),
            delta: "ok".into(),
        })
        .unwrap();
    let text_end = LanguageStreamEvent::TextEnd { id: "t".into() };
    encoder.encode(&text_end).unwrap();
    assert!(encoder.encode(&text_end).is_err());
    assert!(
        encoder
            .encode(&LanguageStreamEvent::TextDelta {
                id: "t".into(),
                delta: "late".into(),
            })
            .is_err()
    );
    assert_eq!(
        encoder
            .encode(&complete(response(
                vec![ContentPart::text("changed")],
                stop()
            )))
            .unwrap_err()
            .kind(),
        ErrorKind::ProtocolViolation
    );
    assert!(!encoder.terminal_seen());
    encoder
        .encode(&complete(response(vec![ContentPart::text("ok")], stop())))
        .unwrap();
    assert!(encoder.terminal_seen());
}

#[test]
fn start_with_unknown_model_buffers_content_until_the_final_identity() {
    let mut encoder = MessagesSseEncoder::new();
    assert!(
        encoder
            .encode(&LanguageStreamEvent::Started {
                id: None,
                model: None
            })
            .unwrap()
            .is_empty()
    );
    for event in [
        LanguageStreamEvent::TextStart { id: "t".into() },
        LanguageStreamEvent::TextDelta {
            id: "t".into(),
            delta: "Done".into(),
        },
        LanguageStreamEvent::TextEnd { id: "t".into() },
    ] {
        assert!(encoder.encode(&event).unwrap().is_empty());
    }
    let expected = response(vec![ContentPart::text("Done")], stop());
    let frames = encoder.encode(&complete(expected.clone())).unwrap();
    let StreamTerminal::Completed { response: decoded } = decode_frames(&frames) else {
        panic!("expected completion")
    };
    assert_round_trip(&decoded, &expected);
}

#[test]
fn terminal_reordering_and_inconsistent_tool_arguments_are_rejected() {
    let mut encoder = MessagesSseEncoder::new();
    encoder.encode(&start()).unwrap();
    encoder
        .encode(&LanguageStreamEvent::TextStart { id: "t".into() })
        .unwrap();
    encoder
        .encode(&LanguageStreamEvent::TextDelta {
            id: "t".into(),
            delta: "before".into(),
        })
        .unwrap();
    encoder
        .encode(&LanguageStreamEvent::ToolCall(call()))
        .unwrap();
    let reordered = response(
        vec![ContentPart::ToolCall(call()), ContentPart::text("before")],
        tools(),
    );
    assert_eq!(
        encoder.encode(&complete(reordered)).unwrap_err().kind(),
        ErrorKind::ProtocolViolation
    );

    let mut encoder = MessagesSseEncoder::new();
    encoder.encode(&start()).unwrap();
    encoder
        .encode(&LanguageStreamEvent::ToolInputStart {
            id: call().id().into(),
            name: call().name().into(),
            owner: ExecutionOwner::Local,
        })
        .unwrap();
    encoder
        .encode(&LanguageStreamEvent::ToolInputDelta {
            id: call().id().into(),
            delta: "{}".into(),
        })
        .unwrap();
    let error = encoder
        .encode(&LanguageStreamEvent::ToolCall(call()))
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::ProtocolViolation);
    assert!(!encoder.terminal_seen());
}

#[test]
fn bounded_block_count_and_unknown_termination_are_explicit_errors() {
    let mut encoder = MessagesSseEncoder::new();
    encoder.encode(&start()).unwrap();
    for index in 0..256 {
        let id = format!("part-{index}");
        encoder
            .encode(&LanguageStreamEvent::TextStart { id: id.clone() })
            .unwrap();
        encoder
            .encode(&LanguageStreamEvent::TextEnd { id })
            .unwrap();
    }
    assert_eq!(
        encoder
            .encode(&LanguageStreamEvent::TextStart { id: "extra".into() })
            .unwrap_err()
            .kind(),
        ErrorKind::ResponseLimit
    );
    let unknown = response(
        Vec::new(),
        LanguageTermination::Completed(LanguageCompletionReason::Other("unknown".into())),
    );
    assert_eq!(
        encode_messages_response(&unknown, &model())
            .unwrap_err()
            .kind(),
        ErrorKind::Unsupported
    );
    assert_eq!(
        encoder.encode(&complete(unknown)).unwrap_err().kind(),
        ErrorKind::Unsupported
    );
}

#[test]
fn strict_usage_delays_start_and_rejects_missing_counts() {
    for usage in [
        Usage::default().with_input_tokens(0),
        Usage::default().with_output_tokens(0),
    ] {
        let response = LanguageResponse::new(stop(), vec![ContentPart::text("hello")], usage)
            .unwrap()
            .with_model(model());
        assert_eq!(
            encode_messages_response(&response, &model())
                .unwrap_err()
                .kind(),
            ErrorKind::ProtocolViolation
        );
        assert_eq!(
            MessagesSseEncoder::new()
                .encode(&complete(response.clone()))
                .unwrap_err()
                .kind(),
            ErrorKind::ProtocolViolation
        );
        let mut encoder = MessagesSseEncoder::new();
        assert!(encoder.encode(&start()).unwrap().is_empty());
        assert!(
            encoder
                .encode(&LanguageStreamEvent::TextStart { id: "t".into() })
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            encoder.encode(&complete(response)).unwrap_err().kind(),
            ErrorKind::ProtocolViolation
        );
        assert!(!encoder.terminal_seen());
    }

    let mut encoder = MessagesSseEncoder::new();
    for event in [
        start(),
        LanguageStreamEvent::TextStart { id: "t".into() },
        LanguageStreamEvent::TextDelta {
            id: "t".into(),
            delta: "early".into(),
        },
        LanguageStreamEvent::Usage(UsageUpdate::snapshot(Usage::default().with_input_tokens(7))),
    ] {
        assert!(encoder.encode(&event).unwrap().is_empty());
    }
    let mut frames = encoder
        .encode(&LanguageStreamEvent::Usage(UsageUpdate::snapshot(
            Usage::default().with_output_tokens(0),
        )))
        .unwrap();
    assert_eq!(frames.len(), 3);
    assert_wire_usage(&frame_data(&frames[0])["message"]["usage"], 7, 0);
    assert_eq!(frame_data(&frames[2])["delta"]["text"], "early");
    frames.extend(
        encoder
            .encode(&LanguageStreamEvent::TextDelta {
                id: "t".into(),
                delta: " and late".into(),
            })
            .unwrap(),
    );
    let response = response(vec![ContentPart::text("early and late")], stop());
    frames.extend(encoder.encode(&complete(response.clone())).unwrap());
    assert_eq!(
        frames
            .iter()
            .filter(|frame| frame_data(frame)["type"] == "message_start")
            .count(),
        1
    );
    let StreamTerminal::Completed { response: decoded } = decode_frames(&frames) else {
        panic!("expected completion");
    };
    assert_round_trip(&decoded, &response);
}

#[test]
fn start_waiting_for_usage_has_a_finite_event_budget() {
    let mut encoder = MessagesSseEncoder::new();
    encoder.encode(&start()).unwrap();
    let unknown = LanguageStreamEvent::Usage(UsageUpdate::snapshot(Usage::default()));
    for _ in 0..8192 {
        assert!(encoder.encode(&unknown).unwrap().is_empty());
    }
    assert_eq!(
        encoder.encode(&unknown).unwrap_err().kind(),
        ErrorKind::ResponseLimit
    );
    assert_eq!(encoder.encode(&observed_usage()).unwrap().len(), 1);
}

#[test]
fn strict_projection_rejects_unsigned_reasoning() {
    let response = response(
        vec![ContentPart::Reasoning {
            text: "PRIVATE_REASONING".into(),
        }],
        stop(),
    );
    for error in [
        encode_messages_response(&response, &model()).unwrap_err(),
        MessagesSseEncoder::new()
            .encode(&complete(response))
            .unwrap_err(),
    ] {
        assert_eq!(error.kind(), ErrorKind::Unsupported);
        assert!(!format!("{error:?} {error}").contains("PRIVATE_REASONING"));
    }
    let mut encoder = MessagesSseEncoder::new();
    encoder.encode(&start()).unwrap();
    encoder.encode(&observed_usage()).unwrap();
    for event in [
        LanguageStreamEvent::ReasoningStart { id: "r".into() },
        LanguageStreamEvent::ReasoningDelta {
            id: "r".into(),
            delta: "thinking".into(),
        },
        LanguageStreamEvent::ReasoningEnd { id: "r".into() },
    ] {
        assert_eq!(
            encoder.encode(&event).unwrap_err().kind(),
            ErrorKind::Unsupported
        );
    }
}

fn foreign_item(provider: &str, protocol: &str, kind: &str, data: Value) -> OpaqueProviderItem {
    let scope = ProviderScope::new(ProviderId::new(provider).unwrap())
        .with_protocol(ProtocolId::new(protocol).unwrap())
        .with_replay_domain(ReplayDomain::custom(
            ReplayDomainId::new("fixture").unwrap(),
        ));
    OpaqueProviderItem::new(
        ProviderProvenance::from_scope(&scope, model()).unwrap(),
        kind,
        data,
    )
    .unwrap()
}

#[test]
fn responses_message_replay_companion_preserves_json_and_stream_text_and_usage() {
    let text = "Hello from Responses!";
    let opaque = foreign_item(
        "openai",
        "openai.responses",
        "response.output_item",
        json!({
            "type":"message", "id":"msg_PRIVATE_REPLAY", "role":"assistant", "status":"completed",
            "content":[{"type":"output_text","text":text,"annotations":[]}]
        }),
    );
    let usage = Usage::default()
        .with_input_tokens(131)
        .with_no_cache_input_tokens(31)
        .with_cache_read_tokens(100)
        .with_output_tokens(6)
        .with_text_output_tokens(6)
        .with_reasoning_tokens(0)
        .with_total_tokens(137);
    let response = LanguageResponse::new(
        stop(),
        vec![ContentPart::text(text), ContentPart::ProviderOpaque(opaque)],
        usage.clone(),
    )
    .unwrap()
    .with_id("resp_fixture")
    .with_model(model());
    let encoded = encode_messages_response(&response, &model()).unwrap();
    assert_eq!(encoded["content"], json!([{"type":"text","text":text}]));
    assert_eq!(encoded["stop_reason"], "end_turn");
    let wire_usage = json!({
        "input_tokens":31,"output_tokens":6,"cache_read_input_tokens":100,
        "output_tokens_details":{"thinking_tokens":0}
    });
    assert_eq!(encoded["usage"], wire_usage);
    assert!(!encoded.to_string().contains("PRIVATE_REPLAY"));

    let mut encoder = MessagesSseEncoder::new();
    let frames: Vec<_> = [
        LanguageStreamEvent::Started {
            id: Some("resp_fixture".into()),
            model: Some(model()),
        },
        LanguageStreamEvent::TextStart {
            id: "text-0".into(),
        },
        LanguageStreamEvent::TextDelta {
            id: "text-0".into(),
            delta: "Hello ".into(),
        },
        LanguageStreamEvent::TextDelta {
            id: "text-0".into(),
            delta: "from Responses!".into(),
        },
        LanguageStreamEvent::TextEnd {
            id: "text-0".into(),
        },
        LanguageStreamEvent::Usage(UsageUpdate::snapshot(usage)),
        complete(response),
    ]
    .iter()
    .flat_map(|event| encoder.encode(event).unwrap())
    .collect();
    let values: Vec<_> = frames.iter().map(frame_data).collect();
    assert_eq!(
        values
            .iter()
            .map(|value| value["type"].as_str().unwrap())
            .collect::<Vec<_>>(),
        [
            "message_start",
            "content_block_start",
            "content_block_delta",
            "content_block_stop",
            "message_delta",
            "message_stop"
        ]
    );
    assert_eq!(values[0]["message"]["usage"], wire_usage);
    assert_eq!(
        values[2]["delta"],
        json!({"type":"text_delta", "text":text})
    );
    assert_eq!(values[4]["usage"]["output_tokens"], 6);
    assert!(
        values
            .iter()
            .all(|value| !value.to_string().contains("PRIVATE_REPLAY"))
    );
    encoder.finish().unwrap();
    let StreamTerminal::Completed { response } = decode_frames(&frames) else {
        panic!("expected completion");
    };
    assert_eq!(response.content(), &[ContentPart::text(text)]);
    assert_eq!(response.usage().input_tokens_opt(), Some(131));
    assert_eq!(
        response.usage().no_cache_input_tokens(),
        UsageValue::Known(31)
    );
    assert_eq!(response.usage().total_tokens_opt(), Some(137));
    assert_eq!(response.usage().output_tokens_opt(), Some(6));
    assert_eq!(response.usage().cache_read_tokens_opt(), Some(100));
    assert_eq!(response.usage().cache_write_tokens, UsageValue::Unknown);
}

#[test]
fn gemini_and_bedrock_opaque_events_and_terminal_items_are_omitted() {
    for opaque in [
        foreign_item(
            "google",
            "gemini-generate-content",
            "google.generate_content.part",
            json!({"text":"Hello", "thoughtSignature":"PRIVATE_STATE"}),
        ),
        foreign_item(
            "bedrock",
            "bedrock-converse",
            "bedrock-converse-trace",
            json!({"guardrail":{"PRIVATE_STATE":"evaluation"}}),
        ),
    ] {
        let response = response(
            vec![
                ContentPart::text("Hello"),
                ContentPart::ProviderOpaque(opaque.clone()),
            ],
            stop(),
        );
        let encoded = encode_messages_response(&response, &model()).unwrap();
        assert_eq!(encoded["content"], json!([{"type":"text","text":"Hello"}]));
        assert_wire_usage(&encoded["usage"], 7, 3);
        assert!(!encoded.to_string().contains("PRIVATE_"));

        let mut encoder = MessagesSseEncoder::new();
        encoder.encode(&start()).unwrap();
        assert!(
            encoder
                .encode(&LanguageStreamEvent::ProviderOpaque(opaque))
                .unwrap()
                .is_empty()
        );
        let frames = encoder.encode(&complete(response)).unwrap();
        assert!(
            frames
                .iter()
                .all(|frame| !std::str::from_utf8(frame).unwrap().contains("PRIVATE_"))
        );
        let StreamTerminal::Completed { response } = decode_frames(&frames) else {
            panic!("expected completion");
        };
        assert_eq!(response.content(), &[ContentPart::text("Hello")]);
    }
}

#[test]
fn strict_mode_accepts_unrecognized_foreign_items_with_a_canonical_refusal() {
    let opaque = foreign_item(
        "foreign",
        "foreign",
        "private-state",
        json!({"type":"PRIVATE_STATE"}),
    );
    let refused = ContentPart::Refusal {
        reason: Some("Declined".into()),
    };
    let terminal = response(
        vec![refused.clone(), ContentPart::ProviderOpaque(opaque.clone())],
        stop(),
    );
    let json = encode_messages_response(&terminal, &model()).unwrap();
    assert_eq!(json["stop_reason"], "refusal");
    assert_eq!(json["content"], json!([{"type":"text","text":"Declined"}]));

    let mut encoder = MessagesSseEncoder::new();
    encoder.encode(&start()).unwrap();
    assert!(
        encoder
            .encode(&LanguageStreamEvent::ProviderOpaque(opaque))
            .unwrap()
            .is_empty()
    );
    let error = encoder
        .encode(&complete(response(vec![], stop())))
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Unsupported);
    let frames = encoder.encode(&complete(terminal)).unwrap();
    let StreamTerminal::Completed { response } = decode_frames(&frames) else {
        panic!("expected refusal");
    };
    assert_eq!(response.content(), &[refused]);
}

#[test]
fn cross_protocol_omits_unsigned_reasoning_and_standalone_foreign_opaque_items() {
    let mode = MessagesProjectionMode::CrossProtocol;
    let opaque = foreign_item(
        "foreign",
        "foreign",
        "reasoning-state",
        json!({"data":"PRIVATE_STATE"}),
    );
    let reasoning = ContentPart::Reasoning {
        text: "PRIVATE_REASONING".into(),
    };
    let opaque_part = ContentPart::ProviderOpaque(opaque.clone());
    let terminal = response(vec![reasoning.clone(), opaque_part.clone()], stop());
    let json = encode_messages_response_with_mode(&terminal, &model(), mode).unwrap();
    assert_eq!(json["content"], json!([]));
    assert_wire_usage(&json["usage"], 7, 3);
    assert!(!json.to_string().contains("PRIVATE_"));

    let mut encoder = MessagesSseEncoder::with_mode(mode);
    encoder.encode(&start()).unwrap();
    for event in [
        LanguageStreamEvent::ReasoningStart { id: "r".into() },
        LanguageStreamEvent::ReasoningDelta {
            id: "r".into(),
            delta: "PRIVATE_REASONING".into(),
        },
        LanguageStreamEvent::ReasoningEnd { id: "r".into() },
        LanguageStreamEvent::ProviderOpaque(opaque),
    ] {
        assert!(encoder.encode(&event).unwrap().is_empty());
    }
    let terminal = response(
        vec![reasoning, ContentPart::text("Visible"), opaque_part],
        stop(),
    );
    let frames = encoder.encode(&complete(terminal)).unwrap();
    assert_eq!(frames.len(), 6);
    assert_eq!(frame_data(&frames[2])["delta"]["text"], "Visible");
    assert_eq!(frame_data(&frames[5])["type"], "message_stop");
    assert!(frames.iter().all(|frame| {
        let frame = std::str::from_utf8(frame).unwrap();
        !frame.contains("PRIVATE_") && !frame.contains("signature")
    }));
}

#[test]
fn cross_protocol_requires_known_usage_after_omitting_reasoning() {
    let mode = MessagesProjectionMode::CrossProtocol;
    let response = LanguageResponse::new(
        stop(),
        vec![ContentPart::Reasoning {
            text: "PRIVATE_REASONING".into(),
        }],
        Usage::default().with_input_tokens(7),
    )
    .unwrap()
    .with_model(model());
    assert_eq!(
        encode_messages_response_with_mode(&response, &model(), mode)
            .unwrap_err()
            .kind(),
        ErrorKind::ProtocolViolation,
    );
    assert_eq!(
        MessagesSseEncoder::with_mode(mode)
            .encode(&complete(response))
            .unwrap_err()
            .kind(),
        ErrorKind::ProtocolViolation,
    );
}

#[test]
fn both_modes_reject_native_anthropic_blocks_and_unsupported_media() {
    let native = |data| {
        ContentPart::ProviderOpaque(
            OpaqueProviderItem::new(
                ProviderProvenance::from_scope(&scope(), model()).unwrap(),
                super::OPAQUE_CONTENT_BLOCK_KIND,
                data,
            )
            .unwrap(),
        )
    };
    for part in [
        native(json!({"type":"thinking","thinking":"PRIVATE_REASONING"})),
        native(json!({"type":"thinking","thinking":"PRIVATE_REASONING","signature":8})),
        native(json!({"type":"thinking","thinking":"","signature":"PRIVATE_SIGNATURE"})),
        native(json!({"type":"redacted_thinking","data":"PRIVATE_SEALED"})),
        native(json!({"type":"server_tool_use","input":{"value":"PRIVATE_INPUT"}})),
    ] {
        for mode in [
            MessagesProjectionMode::Strict,
            MessagesProjectionMode::CrossProtocol,
        ] {
            let response = response(vec![ContentPart::text("Visible"), part.clone()], stop());
            let mut encoder = MessagesSseEncoder::with_mode(mode);
            encoder.encode(&start()).unwrap();
            if let ContentPart::ProviderOpaque(item) = &part {
                assert_eq!(
                    encoder
                        .encode(&LanguageStreamEvent::ProviderOpaque(item.clone()))
                        .unwrap_err()
                        .kind(),
                    ErrorKind::Unsupported
                );
            }
            for error in [
                encode_messages_response_with_mode(&response, &model(), mode).unwrap_err(),
                encoder.encode(&complete(response)).unwrap_err(),
            ] {
                assert_eq!(error.kind(), ErrorKind::Unsupported);
                assert!(!format!("{error:?} {error}").contains("PRIVATE_"));
            }
            assert!(!encoder.terminal_seen());
        }
    }
    let media_part = ContentPart::image_url("image/png", "https://example.test/PRIVATE_IMAGE");
    let media_response = response(vec![ContentPart::text("Visible"), media_part], stop());
    let strict_err = encode_messages_response_with_mode(
        &media_response,
        &model(),
        MessagesProjectionMode::Strict,
    )
    .unwrap_err();
    assert_eq!(strict_err.kind(), ErrorKind::Unsupported);
    assert!(!format!("{strict_err:?} {strict_err}").contains("PRIVATE_"));
    let cross_json = encode_messages_response_with_mode(
        &media_response,
        &model(),
        MessagesProjectionMode::CrossProtocol,
    )
    .unwrap();
    assert_eq!(
        cross_json["content"],
        json!([{"type": "text", "text": "Visible"}])
    );
}

#[test]
fn openai_refusal_with_stop_projects_to_anthropic_refusal() {
    let reason = Some("Cannot help".to_owned());
    let refusal = ContentPart::Refusal {
        reason: reason.clone(),
    };
    let response = response(vec![ContentPart::text(""), refusal.clone()], stop());
    let json = encode_messages_response(&response, &model()).unwrap();
    assert_eq!(json["stop_reason"], "refusal");
    assert_eq!(
        json["content"],
        json!([{"type":"text", "text":"Cannot help"}])
    );
    assert_eq!(json["stop_details"]["explanation"], "Cannot help");
    let mut encoder = MessagesSseEncoder::new();
    let frames: Vec<_> = [
        start(),
        observed_usage(),
        LanguageStreamEvent::Refusal { reason },
        complete(response),
    ]
    .iter()
    .flat_map(|event| encoder.encode(event).unwrap())
    .collect();
    let StreamTerminal::Completed { response } = decode_frames(&frames) else {
        panic!("expected refusal");
    };
    assert_eq!(
        response.termination(),
        &LanguageTermination::Completed(LanguageCompletionReason::Refusal)
    );
    assert_eq!(response.content(), &[refusal]);
}

#[test]
fn tool_use_termination_requires_a_projected_tool_block_in_json_and_sse() {
    for parts in [
        vec![ContentPart::Reasoning {
            text: "summary".into(),
        }],
        vec![ContentPart::text("text only")],
    ] {
        let response = response(parts, tools());
        let mode = MessagesProjectionMode::CrossProtocol;
        assert_eq!(
            encode_messages_response_with_mode(&response, &model(), mode)
                .unwrap_err()
                .kind(),
            ErrorKind::Unsupported
        );
        let mut encoder = MessagesSseEncoder::with_mode(mode);
        assert_eq!(
            encoder.encode(&complete(response)).unwrap_err().kind(),
            ErrorKind::Unsupported
        );
        assert!(!encoder.terminal_seen());
    }
}

#[test]
fn terminal_requires_every_published_tool_call_in_order() {
    let first = call();
    let second = ToolCall::local("toolu_2", first.name(), json!({})).unwrap();
    for terminal in [
        vec![second.clone()],
        vec![first.clone()],
        vec![second.clone(), first.clone()],
        vec![
            first.clone(),
            ToolCall::local(second.id(), second.name(), json!({"s":"PRIVATE_ARGUMENT"})).unwrap(),
        ],
    ] {
        let mut encoder = MessagesSseEncoder::new();
        encoder.encode(&start()).unwrap();
        encoder.encode(&observed_usage()).unwrap();
        for call in [first.clone(), second.clone()] {
            assert_eq!(
                encoder
                    .encode(&LanguageStreamEvent::ToolCall(call))
                    .unwrap()
                    .len(),
                3
            );
        }
        let response = response(
            terminal.into_iter().map(ContentPart::ToolCall).collect(),
            tools(),
        );
        let error = encoder.encode(&complete(response)).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::ProtocolViolation);
        assert!(!format!("{error:?} {error}").contains("PRIVATE_ARGUMENT"));
        assert!(!encoder.terminal_seen());
    }
}

#[test]
fn invalidated_or_truncated_terminals_discard_unsettled_tool_inputs() {
    let published = call();
    for (termination, wire_reason) in [
        (
            LanguageTermination::Incomplete(LanguageIncompleteReason::Other(
                "schema_enforcement_failed".into(),
            )),
            "schema_enforcement_failed",
        ),
        (
            LanguageTermination::Completed(LanguageCompletionReason::Refusal),
            "refusal",
        ),
        (
            LanguageTermination::Incomplete(LanguageIncompleteReason::MaxOutputTokens),
            "max_tokens",
        ),
    ] {
        let mut encoder = MessagesSseEncoder::new();
        encoder.encode(&start()).unwrap();
        let mut frames = encoder.encode(&observed_usage()).unwrap();
        let mut parts = vec![];
        if wire_reason == "refusal" {
            frames.extend(
                encoder
                    .encode(&LanguageStreamEvent::ToolCall(published.clone()))
                    .unwrap(),
            );
            parts.push(ContentPart::Refusal {
                reason: Some("Declined".into()),
            });
        }
        for event in [
            LanguageStreamEvent::ToolInputStart {
                id: "pending".into(),
                name: "lookup".into(),
                owner: ExecutionOwner::Local,
            },
            LanguageStreamEvent::ToolInputDelta {
                id: "pending".into(),
                delta: "{\"unfinished\":".into(),
            },
        ] {
            assert!(encoder.encode(&event).unwrap().is_empty());
        }
        let response = response(parts, termination.clone());
        frames.extend(encoder.encode(&complete(response.clone())).unwrap());
        assert!(
            !frames
                .iter()
                .any(|frame| std::str::from_utf8(frame).unwrap().contains("pending"))
        );
        assert_eq!(
            frame_data(&frames[frames.len() - 2])["delta"]["stop_reason"],
            wire_reason
        );
        let StreamTerminal::Completed { response: decoded } = decode_frames(&frames) else {
            panic!("expected completion");
        };
        assert_round_trip(&decoded, &response);
        let json = encode_messages_response(&decoded, &model()).unwrap();
        assert_eq!(json["stop_reason"], wire_reason);
        let buffered = decode_response(json.to_string().as_bytes(), &scope(), &model()).unwrap();
        assert_round_trip(&buffered, &response);
        let mut encoder = MessagesSseEncoder::new();
        encoder.encode(&start()).unwrap();
        let frames = encoder.encode(&complete(buffered)).unwrap();
        assert_eq!(
            frame_data(&frames[frames.len() - 2])["delta"]["stop_reason"],
            wire_reason
        );
    }
}

#[test]
fn usage_projection_rejects_ambiguous_cache_splits_and_subtracts_known_components() {
    let total = Usage::default().with_input_tokens(10).with_output_tokens(0);
    for usage in [
        total.clone().with_cache_read_tokens(3),
        total.clone().with_cache_write_tokens(2),
        total
            .clone()
            .with_cache_read_tokens(10)
            .with_cache_write_tokens(1),
    ] {
        let response = LanguageResponse::new(stop(), vec![], usage)
            .unwrap()
            .with_model(model());
        assert_eq!(
            encode_messages_response(&response, &model())
                .unwrap_err()
                .kind(),
            ErrorKind::ProtocolViolation
        );
        assert_eq!(
            MessagesSseEncoder::new()
                .encode(&complete(response))
                .unwrap_err()
                .kind(),
            ErrorKind::ProtocolViolation
        );
    }
    let response = LanguageResponse::new(
        stop(),
        vec![],
        total
            .clone()
            .with_cache_read_tokens(3)
            .with_cache_write_tokens(2),
    )
    .unwrap()
    .with_model(model());
    assert_wire_usage(
        &encode_messages_response(&response, &model()).unwrap()["usage"],
        5,
        0,
    );
    let mut encoder = MessagesSseEncoder::new();
    encoder.encode(&start()).unwrap();
    assert!(
        encoder
            .encode(&LanguageStreamEvent::Usage(UsageUpdate::snapshot(
                total.with_cache_read_tokens(3)
            )))
            .unwrap()
            .is_empty()
    );
    let frames = encoder.encode(&complete(response)).unwrap();
    assert_wire_usage(&frame_data(&frames[0])["message"]["usage"], 5, 0);
}

#[test]
fn stale_usage_and_terminal_counts_cannot_regress_cumulative_dimensions() {
    let observed = usage()
        .with_input_tokens(21)
        .with_no_cache_input_tokens(12)
        .with_output_tokens(6)
        .with_text_output_tokens(4)
        .with_cache_read_tokens(5)
        .with_cache_write_tokens(4)
        .with_reasoning_tokens(2);
    let increment = Usage::default()
        .with_input_tokens(3)
        .with_no_cache_input_tokens(1)
        .with_output_tokens(2)
        .with_text_output_tokens(1)
        .with_cache_read_tokens(1)
        .with_cache_write_tokens(1)
        .with_reasoning_tokens(1);
    let mut encoder = MessagesSseEncoder::new();
    let frames: Vec<_> = [
        start(),
        LanguageStreamEvent::Usage(UsageUpdate::snapshot(observed)),
        LanguageStreamEvent::Usage(UsageUpdate::delta(increment)),
        observed_usage(),
        complete(response(vec![], stop())),
    ]
    .iter()
    .flat_map(|event| encoder.encode(event).unwrap())
    .collect();
    let StreamTerminal::Completed { response } = decode_frames(&frames) else {
        panic!("expected completion");
    };
    assert_eq!(response.usage().input_tokens_opt(), Some(24));
    assert_eq!(
        response.usage().no_cache_input_tokens(),
        UsageValue::Known(13)
    );
    assert_eq!(response.usage().output_tokens_opt(), Some(8));
    assert_eq!(response.usage().total_tokens_opt(), Some(32));
    assert_eq!(response.usage().cache_read_tokens_opt(), Some(6));
    assert_eq!(response.usage().cache_write_tokens_opt(), Some(5));
    assert_eq!(response.usage().reasoning_tokens_opt(), Some(3));
    assert_eq!(response.usage().text_output_tokens(), UsageValue::Known(5));
    let mut encoder = MessagesSseEncoder::new();
    encoder.encode(&start()).unwrap();
    encoder
        .encode(&LanguageStreamEvent::Usage(UsageUpdate::snapshot(
            Usage::default().with_output_tokens(u64::MAX),
        )))
        .unwrap();
    let error = encoder
        .encode(&LanguageStreamEvent::Usage(UsageUpdate::delta(
            Usage::default().with_output_tokens(1),
        )))
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::ProtocolViolation);
}

#[test]
fn json_and_sse_reject_usage_that_would_invent_token_scope_and_tolerate_iterations() {
    for usage in [
        usage().with_input_tokens(UsageValue::Unknown),
        usage().with_text_output_tokens(UsageValue::Unknown),
    ] {
        let terminal = LanguageResponse::new(stop(), vec![], usage)
            .unwrap()
            .with_id("msg_fixture")
            .with_model(model());
        assert_eq!(
            encode_messages_response(&terminal, &model())
                .unwrap_err()
                .kind(),
            ErrorKind::ProtocolViolation,
        );
        assert_eq!(
            MessagesSseEncoder::new()
                .encode(&complete(terminal.clone()))
                .unwrap_err()
                .kind(),
            ErrorKind::ProtocolViolation,
        );
        let mut encoder = MessagesSseEncoder::new();
        encoder.encode(&start()).unwrap();
        encoder.encode(&observed_usage()).unwrap();
        assert_eq!(
            encoder.encode(&complete(terminal)).unwrap_err().kind(),
            ErrorKind::ProtocolViolation,
        );
    }

    let iteration_evidence = json!({
        "iterations": [{"type":"compaction", "input_tokens":2, "output_tokens":1}]
    });
    for namespace in [super::PROTOCOL_ID, "anthropic"] {
        let terminal = LanguageResponse::new(
            stop(),
            vec![ContentPart::text("ok")],
            usage().with_provider_value(namespace, iteration_evidence.clone()),
        )
        .unwrap()
        .with_id("msg_fixture")
        .with_model(model());
        assert!(encode_messages_response(&terminal, &model()).is_ok());
        let mut encoder = MessagesSseEncoder::with_mode(MessagesProjectionMode::CrossProtocol);
        encoder.encode(&start()).unwrap();
        let frames = encoder.encode(&complete(terminal)).unwrap();
        assert!(!frames.is_empty());
    }
}

#[test]
fn stop_reconciles_omitted_streamed_text_even_with_a_later_text_block() {
    let mut encoder = MessagesSseEncoder::new();
    let mut frames = Vec::new();
    for event in [start(), observed_usage()] {
        frames.extend(encoder.encode(&event).unwrap());
    }
    for (id, text) in [
        ("first", "First streamed block"),
        ("second", "Second streamed block"),
    ] {
        for event in [
            LanguageStreamEvent::TextStart { id: id.into() },
            LanguageStreamEvent::TextDelta {
                id: id.into(),
                delta: text.into(),
            },
            LanguageStreamEvent::TextEnd { id: id.into() },
        ] {
            frames.extend(encoder.encode(&event).unwrap());
        }
    }
    let terminal = response(
        vec![
            ContentPart::text("Second streamed block"),
            ContentPart::text("Terminal only"),
        ],
        stop(),
    );
    frames.extend(encoder.encode(&complete(terminal)).unwrap());
    let StreamTerminal::Completed { response: decoded } = decode_frames(&frames) else {
        panic!("expected completed response");
    };
    assert_eq!(
        decoded.content(),
        &[
            ContentPart::text("First streamed block"),
            ContentPart::text("Second streamed block"),
            ContentPart::text("Terminal only"),
        ]
    );
}

#[test]
fn stop_uses_streamed_text_when_terminal_only_has_foreign_replay_metadata() {
    let opaque = foreign_item(
        "foreign",
        "foreign",
        "private-state",
        json!({"type":"PRIVATE_STATE"}),
    );
    let mut encoder = MessagesSseEncoder::new();
    let frames: Vec<_> = [
        start(),
        observed_usage(),
        LanguageStreamEvent::TextStart { id: "text".into() },
        LanguageStreamEvent::TextDelta {
            id: "text".into(),
            delta: "Streamed text".into(),
        },
        LanguageStreamEvent::ProviderOpaque(opaque.clone()),
        complete(response(vec![ContentPart::ProviderOpaque(opaque)], stop())),
    ]
    .iter()
    .flat_map(|event| encoder.encode(event).unwrap())
    .collect();
    let StreamTerminal::Completed { response: decoded } = decode_frames(&frames) else {
        panic!("expected completed response");
    };
    assert_eq!(decoded.content(), &[ContentPart::text("Streamed text")]);
}

#[test]
fn named_stop_reasons_round_trip_in_json_and_sse() {
    for (wire_reason, sequence) in [
        ("stop_sequence", json!("\nEND")),
        ("model_context_window_exceeded", Value::Null),
        ("pause_turn", Value::Null),
    ] {
        let input = json!({"id":"msg_fixture", "type":"message", "role":"assistant", "model":"public-model",
            "content":[{"type":"text", "text":"done"}], "usage":{"input_tokens":7,"output_tokens":3},
            "stop_reason":wire_reason, "stop_sequence":sequence});
        let canonical = decode_response(input.to_string().as_bytes(), &scope(), &model()).unwrap();
        let output = encode_messages_response(&canonical, &model()).unwrap();
        assert_eq!(output["stop_reason"], wire_reason);
        assert_eq!(output["stop_sequence"], sequence);
        let frames = MessagesSseEncoder::new()
            .encode(&complete(canonical.clone()))
            .unwrap();
        let delta = frame_data(&frames[frames.len() - 2]);
        assert_eq!(delta["delta"]["stop_reason"], wire_reason);
        assert_eq!(delta["delta"]["stop_sequence"], sequence);
        let StreamTerminal::Completed { response } = decode_frames(&frames) else {
            panic!("expected completion");
        };
        assert_round_trip(&response, &canonical);
        assert_eq!(
            encode_messages_response(&response, &model()).unwrap(),
            output
        );
    }
}

#[test]
fn stop_sequence_uses_only_validated_anthropic_metadata() {
    let response = response(vec![ContentPart::text("done")], stop());
    let foreign = response
        .clone()
        .with_provider_metadata(std::collections::BTreeMap::from([(
            "foreign".into(),
            json!({"stop_sequence":"PRIVATE_SEQUENCE"}),
        )]));
    assert_eq!(
        encode_messages_response(&foreign, &model()).unwrap()["stop_reason"],
        "end_turn"
    );
    for (invalid, kind) in [
        (
            json!({"private":"PRIVATE_SEQUENCE"}),
            ErrorKind::ProtocolViolation,
        ),
        (json!(""), ErrorKind::ProtocolViolation),
        (
            json!("PRIVATE_SEQUENCE".repeat(4096)),
            ErrorKind::ResponseLimit,
        ),
    ] {
        let response = response
            .clone()
            .with_provider_metadata(std::collections::BTreeMap::from([(
                super::PROTOCOL_ID.into(),
                json!({"stop_sequence":invalid}),
            )]));
        let error = encode_messages_response(&response, &model()).unwrap_err();
        assert_eq!(error.kind(), kind);
        assert!(!format!("{error:?} {error}").contains("PRIVATE_SEQUENCE"));
        assert_eq!(
            MessagesSseEncoder::new()
                .encode(&complete(response))
                .unwrap_err()
                .kind(),
            kind
        );
    }
}

#[test]
fn cross_protocol_streams_immediately_past_8192_deltas_and_skips_citations() {
    use siumai_core::Citation;

    let mut encoder = MessagesSseEncoder::with_mode(MessagesProjectionMode::CrossProtocol);
    assert!(encoder.encode(&start()).unwrap().is_empty());

    // First content block emits message_start immediately with placeholder usage.
    let first = encoder
        .encode(&LanguageStreamEvent::TextStart { id: "t0".into() })
        .unwrap();
    assert_eq!(first.len(), 2);
    let start_payload = frame_data(&first[0]);
    assert_eq!(start_payload["type"], "message_start");
    assert_eq!(start_payload["message"]["usage"]["input_tokens"], 0);
    assert_eq!(start_payload["message"]["usage"]["output_tokens"], 0);

    let mut all_frames = first;
    // Stream >8,192 deltas without any interim Usage event (like OpenAI/Gemini).
    for _ in 0..8_300 {
        let frames = encoder
            .encode(&LanguageStreamEvent::TextDelta {
                id: "t0".into(),
                delta: "a".into(),
            })
            .unwrap();
        assert_eq!(frames.len(), 1);
        all_frames.extend(frames);
    }
    let citation = Citation {
        source_id: "src-1".into(),
        title: Some("Example".into()),
        url: Some("https://example.test".into()),
        start: None,
        end: None,
        provider: std::collections::BTreeMap::new(),
    };
    assert!(
        encoder
            .encode(&LanguageStreamEvent::Citation(citation.clone()))
            .unwrap()
            .is_empty()
    );
    all_frames.extend(
        encoder
            .encode(&LanguageStreamEvent::TextEnd { id: "t0".into() })
            .unwrap(),
    );
    let terminal_response = LanguageResponse::new(
        stop(),
        vec![
            ContentPart::text("a".repeat(8_300)),
            ContentPart::Citation(citation),
        ],
        Usage::default()
            .with_input_tokens(42)
            .with_no_cache_input_tokens(42)
            .with_output_tokens(120),
    )
    .unwrap()
    .with_id("msg_fixture")
    .with_model(model());
    let tail = encoder.encode(&complete(terminal_response)).unwrap();
    let delta_frame = frame_data(&tail[tail.len() - 2]);
    assert_eq!(delta_frame["type"], "message_delta");
    assert_eq!(delta_frame["usage"]["input_tokens"], 42);
    assert_eq!(delta_frame["usage"]["output_tokens"], 120);
    all_frames.extend(tail);

    let StreamTerminal::Completed { response } = decode_frames(&all_frames) else {
        panic!("expected completed cross-protocol stream");
    };
    assert_eq!(
        response.output_text().as_deref(),
        Some("a".repeat(8_300).as_str())
    );
    assert_eq!(response.usage().input_tokens_opt(), Some(42));
    assert_eq!(response.usage().output_tokens_opt(), Some(120));
}
