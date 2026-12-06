use bytes::Bytes;
use serde_json::{Value, json};
use siumai_core::{
    ContentPart, Error, ErrorKind, ExecutionOwner, LanguageCompletionReason,
    LanguageIncompleteReason, LanguageResponse, LanguageStreamDecoder, LanguageStreamEvent,
    LanguageTermination, ModelId, OpaqueProviderItem, ProtocolId, ProviderId, ProviderProvenance,
    ProviderScope, ReplayDomain, ReplayDomainId, SensitiveResponse, StreamTerminal, ToolCall,
    Usage, UsageUpdate, UsageValue,
};

use super::{MessagesSseEncoder, MessagesStreamDecoder, decode_response, encode_messages_response};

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
        .with_input_tokens(7)
        .with_output_tokens(3)
        .with_reasoning_tokens(1)
        .with_cache_read_tokens(0)
        .with_cache_write_tokens(2)
        .with_provider_value("private", json!("PRIVATE_USAGE"))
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

fn decode_frames(frames: &[Bytes]) -> StreamTerminal {
    let mut decoder = MessagesStreamDecoder::new(scope(), model());
    let mut terminal = None;
    let mut next_index = 0;
    let mut open_index = None;
    for frame in frames {
        let value = frame_data(frame);
        match value["type"].as_str().unwrap() {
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
}

#[test]
fn response_and_terminal_only_sse_round_trip_ordered_content_and_stop_reasons() {
    let reasoning = ContentPart::Reasoning {
        text: "Considering\noptions".into(),
    };
    let text = ContentPart::text("Hello\nworld");
    let call = ContentPart::ToolCall(call());
    let refusal = LanguageTermination::Completed(LanguageCompletionReason::Refusal);
    for (parts, reason, wire_reason) in [
        (vec![text.clone()], stop(), "end_turn"),
        (vec![reasoning.clone()], stop(), "end_turn"),
        (vec![call.clone()], tools(), "tool_use"),
        (
            vec![reasoning, text.clone(), call, text.clone()],
            tools(),
            "tool_use",
        ),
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
            ContentPart::Reasoning {
                text: "think".into(),
            },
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
        LanguageStreamEvent::ReasoningStart { id: "r".into() },
        LanguageStreamEvent::ReasoningDelta {
            id: "r".into(),
            delta: "think".into(),
        },
        LanguageStreamEvent::ReasoningEnd { id: "r".into() },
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
fn overlapping_text_reasoning_and_parallel_tool_inputs_round_trip_in_start_order() {
    let first = call();
    let second = ToolCall::local("toolu_2", "lookup", json!({"city":"Rome"})).unwrap();
    let expected = response(
        vec![
            ContentPart::Reasoning {
                text: "Think more".into(),
            },
            ContentPart::text("Hello world"),
            ContentPart::ToolCall(first.clone()),
            ContentPart::ToolCall(second.clone()),
        ],
        tools(),
    );
    let events = [
        start(),
        LanguageStreamEvent::ReasoningStart { id: "r".into() },
        LanguageStreamEvent::ReasoningDelta {
            id: "r".into(),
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
        LanguageStreamEvent::ReasoningDelta {
            id: "r".into(),
            delta: " more".into(),
        },
        LanguageStreamEvent::ToolInputDelta {
            id: first.id().into(),
            delta: "\"Oslo\"}".into(),
        },
        LanguageStreamEvent::ToolCall(second),
        // Chat Completions can end text and reasoning only after tool input starts.
        LanguageStreamEvent::TextEnd { id: "t".into() },
        LanguageStreamEvent::ReasoningEnd { id: "r".into() },
        LanguageStreamEvent::ToolCall(first),
        complete(expected.clone()),
    ];
    let mut encoder = MessagesSseEncoder::new();
    let mut frames = Vec::new();
    for event in &events[..3] {
        frames.extend(encoder.encode(event).unwrap());
    }
    assert_eq!(frames.len(), 3);
    for event in &events[3..10] {
        assert!(encoder.encode(event).unwrap().is_empty());
    }
    for event in &events[10..] {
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
    let value = encode_messages_response(&empty, &model()).unwrap();
    assert!(value["id"].as_str().unwrap().starts_with("msg_"));
    let decoded = decode_response(value.to_string().as_bytes(), &scope(), &model()).unwrap();
    assert_eq!(decoded.usage().input_tokens, UsageValue::Unknown);
    let mut encoder = MessagesSseEncoder::new();
    let frames: Vec<_> = [
        start(),
        LanguageStreamEvent::Usage(UsageUpdate::snapshot(
            Usage::default().with_input_tokens(7).with_output_tokens(0),
        )),
        LanguageStreamEvent::Usage(UsageUpdate::delta(Usage::default().with_output_tokens(3))),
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
        vec![ContentPart::Refusal { reason: None }],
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
