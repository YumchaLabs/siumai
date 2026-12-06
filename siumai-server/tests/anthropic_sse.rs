#![cfg(feature = "anthropic-sse")]
#![deny(unsafe_code)]

use futures::{TryStreamExt, stream};
use serde_json::{Value, json};
use siumai_core::stream::established_stream;
use siumai_core::{
    Cancellation, ContentPart, Error, ErrorKind, ExecutionOwner, LanguageCompletionReason,
    LanguageResponse, LanguageStream, LanguageStreamEvent, ModelId, PartialLanguageOutput,
    PartialLanguageOutputPart, SensitiveResponse, StreamTerminal, ToolCall, Usage, UsageUpdate,
};
use siumai_server::{
    DEFAULT_JSON_RESPONSE_LIMIT_BYTES, DEFAULT_SSE_EVENT_LIMIT_BYTES,
    encode_language_response_as_anthropic_json, encode_language_stream_as_anthropic_sse,
};

fn response(parts: Vec<ContentPart>, reason: LanguageCompletionReason) -> LanguageResponse {
    LanguageResponse::completed(
        parts,
        reason,
        Usage::default().with_input_tokens(7).with_output_tokens(3),
    )
    .unwrap()
    .with_model(ModelId::new("upstream-model").unwrap())
}

fn observed_usage() -> LanguageStreamEvent {
    LanguageStreamEvent::Usage(UsageUpdate::snapshot(
        Usage::default().with_input_tokens(7).with_output_tokens(0),
    ))
}

fn complete(response: LanguageResponse) -> LanguageStreamEvent {
    LanguageStreamEvent::Terminal(StreamTerminal::Completed {
        response: Box::new(response),
    })
}

fn source(events: Vec<LanguageStreamEvent>) -> LanguageStream {
    established_stream(Cancellation::new(), |_| {
        stream::iter(events.into_iter().map(Ok))
    })
}

fn decode_frame(frame: &[u8]) -> Value {
    let frame = std::str::from_utf8(frame).unwrap();
    let (name, data) = frame
        .strip_suffix("\n\n")
        .unwrap()
        .split_once("\ndata: ")
        .unwrap();
    let value: Value = serde_json::from_str(data).unwrap();
    assert_eq!(name, format!("event: {}", value["type"].as_str().unwrap()));
    value
}

#[tokio::test]
async fn incremental_messages_stream_preserves_text_tool_input_and_public_model() {
    let call = ToolCall::local("call-0", "lookup", json!({"city":"Oslo"})).unwrap();
    let terminal = response(
        vec![
            ContentPart::text("Hello"),
            ContentPart::ToolCall(call.clone()),
        ],
        LanguageCompletionReason::ToolCalls,
    )
    .with_id("msg_fixture");
    let events = vec![
        LanguageStreamEvent::Started {
            id: Some("msg_fixture".into()),
            model: terminal.model().cloned(),
        },
        observed_usage(),
        LanguageStreamEvent::TextStart {
            id: "text-0".into(),
        },
        LanguageStreamEvent::TextDelta {
            id: "text-0".into(),
            delta: "Hello".into(),
        },
        LanguageStreamEvent::TextEnd {
            id: "text-0".into(),
        },
        LanguageStreamEvent::ToolInputStart {
            id: call.id().into(),
            name: call.name().into(),
            owner: ExecutionOwner::Local,
        },
        LanguageStreamEvent::ToolInputDelta {
            id: call.id().into(),
            delta: call.arguments().to_string(),
        },
        LanguageStreamEvent::ToolCall(call),
        complete(terminal),
    ];
    let frames: Vec<_> = encode_language_stream_as_anthropic_sse(source(events), "public-model")
        .try_collect()
        .await
        .unwrap();
    let chunks: Vec<_> = frames.iter().map(|frame| decode_frame(frame)).collect();
    assert_eq!(chunks[0]["message"]["id"], "msg_fixture");
    assert_eq!(chunks[0]["message"]["model"], "public-model");
    assert_eq!(
        chunks[0]["message"]["usage"],
        json!({"input_tokens":7,"output_tokens":0})
    );
    assert_eq!(
        chunks[1]["content_block"],
        json!({"type":"text", "text":""})
    );
    assert_eq!(
        chunks[2]["delta"],
        json!({"type":"text_delta", "text":"Hello"})
    );
    assert_eq!(
        chunks[4]["content_block"],
        json!({"type":"tool_use", "id":"call-0", "name":"lookup", "input":{}})
    );
    assert_eq!(
        chunks[5]["delta"],
        json!({"type":"input_json_delta", "partial_json":"{\"city\":\"Oslo\"}"})
    );
    assert_eq!(chunks[7]["delta"]["stop_reason"], "tool_use");
    assert_eq!(chunks[7]["usage"]["output_tokens"], 3);
    assert_eq!(chunks[8], json!({"type":"message_stop"}));
    assert_eq!(chunks.len(), 9);
}

#[tokio::test]
async fn terminal_only_stream_synthesizes_identity_and_content() {
    let terminal = response(
        vec![ContentPart::text("Terminal-only")],
        LanguageCompletionReason::Stop,
    );
    let frames: Vec<_> =
        encode_language_stream_as_anthropic_sse(source(vec![complete(terminal)]), "public-model")
            .try_collect()
            .await
            .unwrap();
    let chunks: Vec<_> = frames.iter().map(|frame| decode_frame(frame)).collect();
    assert!(
        chunks[0]["message"]["id"]
            .as_str()
            .unwrap()
            .starts_with("msg_")
    );
    assert_eq!(chunks[0]["message"]["model"], "public-model");
    assert_eq!(chunks[0]["message"]["usage"]["input_tokens"], 7);
    assert_eq!(chunks[2]["delta"]["text"], "Terminal-only");
    assert_eq!(chunks.last().unwrap(), &json!({"type":"message_stop"}));
}

#[tokio::test]
async fn errors_and_cancellations_after_text_use_sanitized_named_error_frames() {
    let partial = PartialLanguageOutput::new(
        vec![PartialLanguageOutputPart::Text {
            text: "PRIVATE_PARTIAL".into(),
        }],
        Usage::default(),
    )
    .unwrap();
    for terminal in [
        StreamTerminal::Failed {
            error: Error::new(ErrorKind::Provider, "PRIVATE_PROVIDER_MESSAGE")
                .with_source(std::io::Error::other("PRIVATE_SOURCE"))
                .with_sensitive_response(SensitiveResponse::new(
                    Default::default(),
                    b"PRIVATE_BODY".to_vec(),
                )),
            partial: Some(partial.clone()),
        },
        StreamTerminal::Cancelled {
            reason: "PRIVATE_CANCEL".into(),
            partial: Some(partial),
        },
    ] {
        let frames: Vec<_> = encode_language_stream_as_anthropic_sse(
            source(vec![
                observed_usage(),
                LanguageStreamEvent::TextStart {
                    id: "text-0".into(),
                },
                LanguageStreamEvent::TextDelta {
                    id: "text-0".into(),
                    delta: "Visible".into(),
                },
                LanguageStreamEvent::Terminal(terminal),
            ]),
            "public-model",
        )
        .try_collect()
        .await
        .unwrap();
        assert_eq!(decode_frame(&frames[2])["delta"]["text"], "Visible");
        assert_eq!(decode_frame(&frames[3])["error"]["type"], "api_error");
        assert_eq!(frames.len(), 4);
        for frame in &frames {
            assert!(!std::str::from_utf8(frame).unwrap().contains("PRIVATE_"));
        }
    }
}

#[test]
fn non_streaming_json_uses_public_model_ordered_blocks_and_usage() {
    let terminal = response(
        vec![
            ContentPart::text("Hello"),
            ContentPart::ToolCall(ToolCall::local("call-0", "lookup", json!({})).unwrap()),
        ],
        LanguageCompletionReason::ToolCalls,
    )
    .with_id("msg_fixture");
    let value = encode_language_response_as_anthropic_json(&terminal, "public-model").unwrap();
    assert_eq!(
        value,
        json!({
            "id":"msg_fixture", "type":"message", "role":"assistant", "model":"public-model",
            "content":[{"type":"text","text":"Hello"},
                {"type":"tool_use","id":"call-0","name":"lookup","input":{}}],
            "stop_reason":"tool_use", "stop_sequence":null, "usage":{"input_tokens":7,"output_tokens":3}
        })
    );
}

#[test]
fn standalone_json_rejects_escaping_expansion_beyond_the_response_limit() {
    let terminal = response(
        vec![ContentPart::text(format!(
            "PRIVATE_TEXT{}",
            "\0".repeat(DEFAULT_JSON_RESPONSE_LIMIT_BYTES / 6 + 1)
        ))],
        LanguageCompletionReason::Stop,
    );
    let error = encode_language_response_as_anthropic_json(&terminal, "public-model").unwrap_err();
    assert_eq!(error.kind(), ErrorKind::ResponseLimit);
    assert!(!format!("{error:?} {error}").contains("PRIVATE_TEXT"));
}

#[tokio::test]
async fn oversized_escaped_sse_frame_is_rejected() {
    let large = "\n".repeat(DEFAULT_SSE_EVENT_LIMIT_BYTES / 2);
    let error = encode_language_stream_as_anthropic_sse(
        source(vec![
            LanguageStreamEvent::TextStart {
                id: "text-0".into(),
            },
            LanguageStreamEvent::TextDelta {
                id: "text-0".into(),
                delta: large,
            },
        ]),
        "public-model",
    )
    .try_collect::<Vec<_>>()
    .await
    .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::ResponseLimit);
}

#[cfg(feature = "axum")]
#[tokio::test]
async fn axum_messages_helpers_emit_safe_headers_bounded_json_and_named_sse() {
    use axum::http::{StatusCode, header};
    use http_body_util::BodyExt;
    use siumai_server::{
        DEFAULT_JSON_RESPONSE_LIMIT_BYTES, into_anthropic_messages_json_response,
        into_anthropic_messages_sse_response,
    };

    let terminal = response(
        vec![ContentPart::text("Hello")],
        LanguageCompletionReason::Stop,
    )
    .with_id("msg_fixture");
    let expected = encode_language_response_as_anthropic_json(&terminal, "public-model").unwrap();
    let http = into_anthropic_messages_json_response(&terminal, "public-model");
    assert_eq!(http.status(), StatusCode::OK);
    assert_eq!(
        http.headers()[header::CONTENT_TYPE],
        "application/json; charset=utf-8"
    );
    assert_eq!(
        http.headers()[header::CACHE_CONTROL],
        "no-store, no-cache, must-revalidate"
    );
    assert_eq!(http.headers()[header::X_CONTENT_TYPE_OPTIONS], "nosniff");
    let body = http.into_body().collect().await.unwrap().to_bytes();
    assert_eq!(serde_json::from_slice::<Value>(&body).unwrap(), expected);

    let http =
        into_anthropic_messages_sse_response(source(vec![complete(terminal)]), "public-model");
    assert_eq!(http.status(), StatusCode::OK);
    assert_eq!(
        http.headers()[header::CONTENT_TYPE],
        "text/event-stream; charset=utf-8"
    );
    assert_eq!(http.headers()[header::X_CONTENT_TYPE_OPTIONS], "nosniff");
    let body = http.into_body().collect().await.unwrap().to_bytes();
    assert!(
        std::str::from_utf8(&body)
            .unwrap()
            .starts_with("event: message_start\n")
    );
    assert!(
        std::str::from_utf8(&body)
            .unwrap()
            .ends_with("event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n")
    );

    let large = response(
        vec![ContentPart::text(
            "\n".repeat(DEFAULT_JSON_RESPONSE_LIMIT_BYTES / 2),
        )],
        LanguageCompletionReason::Stop,
    );
    let http = into_anthropic_messages_json_response(&large, "public-model");
    assert_eq!(http.status(), StatusCode::BAD_GATEWAY);
    let body = http.into_body().collect().await.unwrap().to_bytes();
    assert!(body.len() < 1024);
    assert_eq!(
        serde_json::from_slice::<Value>(&body).unwrap()["error"]["type"],
        "api_error"
    );
}
