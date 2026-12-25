use futures::{StreamExt, TryStreamExt};
use serde_json::json;
use siumai_core::{
    ContentPart, Error, ErrorKind, ExecutionOwner, LanguageCompletionReason,
    LanguageIncompleteReason, LanguageResponse, LanguageStreamEvent, Message, ModelId,
    PartialLanguageOutput, PartialLanguageOutputPart, StreamTerminal, ToolCall, Usage,
};
use siumai_server::{
    DEFAULT_JSON_RESPONSE_LIMIT_BYTES, DEFAULT_REQUEST_BODY_LIMIT_BYTES,
    DEFAULT_SSE_EVENT_LIMIT_BYTES, DecodedResponsesRequest, decode_openai_responses_request,
    encode_language_response_as_openai_responses_json,
    encode_language_stream_as_openai_responses_sse,
};

use crate::support::{complete, decode_frame, opaque, source};

const MODEL: &str = "public-responses";

#[test]
fn decodes_responses_controls_at_the_ingress_limit() {
    let mut body = br#"{
        "model":"public-responses", "instructions":"Be concise", "input":"Hello",
        "stream":true, "store":false, "max_output_tokens":64
    }"#
    .to_vec();
    body.resize(DEFAULT_REQUEST_BODY_LIMIT_BYTES, b' ');
    let decoded: DecodedResponsesRequest = decode_openai_responses_request(&body).unwrap();
    assert_eq!(decoded.model.as_str(), MODEL);
    assert!(decoded.stream);
    assert_eq!(decoded.store, Some(false));
    assert_eq!(decoded.request.generation.max_output_tokens, Some(64));
    assert_eq!(
        decoded.request.messages,
        [Message::system("Be concise"), Message::user("Hello")]
    );

    body.push(b' ');
    assert_eq!(
        decode_openai_responses_request(&body).unwrap_err().kind(),
        ErrorKind::LimitExceeded
    );
}

#[tokio::test]
async fn json_and_sse_project_text_reasoning_tools_and_refusal_without_foreign_replay() {
    let foreign = opaque(
        "anthropic",
        "anthropic-messages",
        "anthropic.messages.content-block",
    );
    let call = ToolCall::local("call_1", "lookup", json!({"city":"Oslo"})).unwrap();
    let terminal = LanguageResponse::completed(
        vec![
            ContentPart::text("Hello"),
            ContentPart::ProviderOpaque(foreign.clone()),
            ContentPart::Reasoning {
                text: "Summary".into(),
            },
            ContentPart::ToolCall(call.clone()),
            ContentPart::Refusal {
                reason: Some("No access".into()),
            },
        ],
        LanguageCompletionReason::ToolCalls,
        Usage::default().with_input_tokens(8).with_output_tokens(3),
    )
    .unwrap()
    .with_id("resp_fixture")
    .with_model(ModelId::new("upstream-model").unwrap());
    let json = encode_language_response_as_openai_responses_json(&terminal, MODEL).unwrap();
    assert_eq!(json["model"], MODEL);
    assert_eq!(json["output"].as_array().unwrap().len(), 4);
    assert_eq!(json["output"][0]["content"][0]["text"], "Hello");
    assert_eq!(json["output"][1]["summary"][0]["text"], "Summary");
    assert_eq!(json["output"][2]["call_id"], "call_1");
    assert_eq!(json["output"][2]["arguments"], r#"{"city":"Oslo"}"#);
    assert_eq!(json["output"][3]["content"][0]["refusal"], "No access");
    assert!(!json.to_string().contains("PRIVATE_REPLAY"));

    let frames: Vec<_> = encode_language_stream_as_openai_responses_sse(
        source([
            LanguageStreamEvent::ProviderOpaque(foreign),
            LanguageStreamEvent::Started {
                id: Some("resp_fixture".into()),
                model: terminal.model().cloned(),
            },
            LanguageStreamEvent::TextStart { id: "text".into() },
            LanguageStreamEvent::TextDelta {
                id: "text".into(),
                delta: "Hello".into(),
            },
            LanguageStreamEvent::TextEnd { id: "text".into() },
            LanguageStreamEvent::ReasoningStart {
                id: "reasoning".into(),
            },
            LanguageStreamEvent::ReasoningDelta {
                id: "reasoning".into(),
                delta: "Summary".into(),
            },
            LanguageStreamEvent::ReasoningEnd {
                id: "reasoning".into(),
            },
            LanguageStreamEvent::ToolInputStart {
                id: call.id().into(),
                name: call.name().into(),
                owner: ExecutionOwner::Local,
            },
            LanguageStreamEvent::ToolInputDelta {
                id: call.id().into(),
                delta: r#"{"city":"#.into(),
            },
            LanguageStreamEvent::ToolCall(call),
            LanguageStreamEvent::Refusal {
                reason: Some("No access".into()),
            },
            complete(terminal),
        ]),
        MODEL,
    )
    .try_collect()
    .await
    .unwrap();
    let mut chunks = Vec::new();
    for (index, frame) in frames.iter().enumerate() {
        assert!(frame.starts_with(b"event: "));
        assert!(
            !std::str::from_utf8(frame)
                .unwrap()
                .contains("PRIVATE_REPLAY")
        );
        let chunk = decode_frame(frame);
        assert_eq!(chunk["sequence_number"], index);
        chunks.push(chunk);
    }
    assert_eq!(chunks[0]["type"], "response.created");
    for (kind, delta) in [
        ("response.output_text.delta", "Hello"),
        ("response.reasoning_summary_text.delta", "Summary"),
        ("response.function_call_arguments.delta", r#"{"city":"#),
        ("response.refusal.delta", "No access"),
    ] {
        assert!(
            chunks
                .iter()
                .any(|chunk| chunk["type"] == kind && chunk["delta"] == delta)
        );
    }
    let last = chunks.last().unwrap();
    assert_eq!(last["type"], "response.completed");
    for field in ["id", "model", "output", "usage", "status"] {
        assert_eq!(last["response"][field], json[field]);
    }
}

#[tokio::test]
async fn token_limit_is_incomplete_in_json_and_sse_even_without_started() {
    let terminal = LanguageResponse::incomplete(
        vec![ContentPart::text("Cut short")],
        LanguageIncompleteReason::MaxOutputTokens,
        Usage::default(),
    )
    .unwrap();
    let json = encode_language_response_as_openai_responses_json(&terminal, MODEL).unwrap();
    assert_eq!(json["status"], "incomplete");
    assert_eq!(json["incomplete_details"]["reason"], "max_output_tokens");

    let frames: Vec<_> = encode_language_stream_as_openai_responses_sse(
        source([
            LanguageStreamEvent::TextStart { id: "text".into() },
            LanguageStreamEvent::TextDelta {
                id: "text".into(),
                delta: "Cut short".into(),
            },
            complete(terminal),
        ]),
        MODEL,
    )
    .try_collect()
    .await
    .unwrap();
    assert_eq!(decode_frame(&frames[0])["response"]["model"], MODEL);
    let last = decode_frame(frames.last().unwrap());
    assert_eq!(last["type"], "response.incomplete");
    assert_eq!(
        last["response"]["incomplete_details"],
        json["incomplete_details"]
    );
    assert_eq!(
        last["response"]["output"][0]["content"][0]["text"],
        "Cut short"
    );
}

fn oversized_json() -> LanguageResponse {
    LanguageResponse::completed(
        vec![ContentPart::text(format!(
            "PRIVATE_JSON{}",
            "\0".repeat(DEFAULT_JSON_RESPONSE_LIMIT_BYTES / 6)
        ))],
        LanguageCompletionReason::Stop,
        Usage::default(),
    )
    .unwrap()
}

#[tokio::test]
async fn responses_accounts_for_aggregate_terminal_frame_after_small_deltas() {
    let text = "\n".repeat(DEFAULT_SSE_EVENT_LIMIT_BYTES / 5);
    let mut events = Vec::new();
    for index in 0..3 {
        let id = format!("part-{index}");
        events.extend([
            LanguageStreamEvent::TextStart { id: id.clone() },
            LanguageStreamEvent::TextDelta {
                id: id.clone(),
                delta: text.clone(),
            },
            LanguageStreamEvent::TextEnd { id },
        ]);
    }
    let response = LanguageResponse::completed(
        (0..3).map(|_| ContentPart::text(&text)).collect(),
        LanguageCompletionReason::Stop,
        Usage::default(),
    )
    .unwrap();
    events.push(complete(response));

    let mut stream = encode_language_stream_as_openai_responses_sse(source(events), MODEL);
    let mut deltas = 0;
    loop {
        match stream.next().await.unwrap() {
            Ok(frame) => {
                assert!(frame.len() <= DEFAULT_SSE_EVENT_LIMIT_BYTES);
                let event = decode_frame(&frame);
                assert_ne!(event["type"], "response.completed");
                deltas += usize::from(event["type"] == "response.output_text.delta");
            }
            Err(error) => {
                assert_eq!(error.kind(), ErrorKind::ResponseLimit);
                break;
            }
        }
    }
    assert_eq!(deltas, 3);
    assert!(stream.next().await.is_none());
}

#[tokio::test]
async fn failure_and_cancellation_do_not_emit_terminal_only_partial_content() {
    let partial = PartialLanguageOutput::new(
        vec![PartialLanguageOutputPart::Text {
            text: "Visible PRIVATE_TERMINAL_PARTIAL".into(),
        }],
        Usage::default(),
    )
    .unwrap();
    let error_partial = PartialLanguageOutput::new(
        vec![PartialLanguageOutputPart::Text {
            text: "PRIVATE_ERROR_PARTIAL".into(),
        }],
        Usage::default(),
    )
    .unwrap();
    for (terminal, kind) in [
        (
            StreamTerminal::Failed {
                error: Error::new(ErrorKind::Provider, "PRIVATE_FAILURE"),
                partial: Some(partial.clone()),
            },
            "response.failed",
        ),
        (
            StreamTerminal::Cancelled {
                reason: "PRIVATE_CANCEL".into(),
                partial: Some(partial),
            },
            "response.cancelled",
        ),
    ] {
        let events = [
            LanguageStreamEvent::TextStart { id: "text".into() },
            LanguageStreamEvent::TextDelta {
                id: "text".into(),
                delta: "Visible".into(),
            },
            LanguageStreamEvent::Terminal(terminal),
        ];
        let frames: Vec<_> = encode_language_stream_as_openai_responses_sse(source(events), MODEL)
            .try_collect()
            .await
            .unwrap();
        assert!(
            frames
                .iter()
                .all(|frame| { !std::str::from_utf8(frame).unwrap().contains("PRIVATE_") })
        );
        let last = decode_frame(frames.last().unwrap());
        assert_eq!(last["type"], kind);
        assert_eq!(
            last["response"]["output"][0]["content"][0]["text"],
            "Visible"
        );
    }

    let terminal = StreamTerminal::Failed {
        error: Error::new(ErrorKind::Provider, "PRIVATE_FAILURE").with_partial(error_partial),
        partial: None,
    };
    let frames: Vec<_> = encode_language_stream_as_openai_responses_sse(
        source([LanguageStreamEvent::Terminal(terminal)]),
        MODEL,
    )
    .try_collect()
    .await
    .unwrap();
    let last = decode_frame(frames.last().unwrap());
    assert_eq!(last["type"], "response.failed");
    assert_eq!(last["response"]["output"], json!([]));
}

fn oversized_delta() -> [LanguageStreamEvent; 2] {
    [
        LanguageStreamEvent::TextStart { id: "text".into() },
        LanguageStreamEvent::TextDelta {
            id: "text".into(),
            delta: format!(
                "PRIVATE_DELTA{}",
                "\n".repeat(DEFAULT_SSE_EVENT_LIMIT_BYTES / 2)
            ),
        },
    ]
}

#[tokio::test]
async fn escaped_wire_output_obeys_both_default_limits() {
    let error =
        encode_language_response_as_openai_responses_json(&oversized_json(), MODEL).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::ResponseLimit);
    assert!(!format!("{error:?} {error}").contains("PRIVATE_JSON"));

    let error = encode_language_stream_as_openai_responses_sse(source(oversized_delta()), MODEL)
        .try_collect::<Vec<_>>()
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::ResponseLimit);
    assert_eq!(
        error.message(),
        "OpenAI Responses SSE frame exceeded the server byte limit"
    );
}

#[cfg(feature = "axum")]
#[tokio::test]
async fn axum_responses_emits_json_and_named_sse_with_safe_headers() {
    use axum::{
        body::to_bytes,
        http::{StatusCode, header},
    };
    use siumai_server::{into_openai_responses_json_response, into_openai_responses_sse_response};

    let terminal = LanguageResponse::completed(
        vec![ContentPart::text("Hello")],
        LanguageCompletionReason::Stop,
        Usage::default(),
    )
    .unwrap()
    .with_id("resp_fixture");
    let response = into_openai_responses_json_response(&terminal, MODEL);
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        response.headers()[header::CONTENT_TYPE],
        "application/json; charset=utf-8"
    );
    assert_eq!(
        response.headers()[header::CACHE_CONTROL],
        "no-store, no-cache, must-revalidate"
    );
    assert_eq!(
        response.headers()[header::X_CONTENT_TYPE_OPTIONS],
        "nosniff"
    );
    let body = to_bytes(response.into_body(), 4096).await.unwrap();
    let json: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(json["model"], MODEL);
    assert_eq!(json["output"][0]["content"][0]["text"], "Hello");

    let response = into_openai_responses_sse_response(source([complete(terminal)]), MODEL);
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        response.headers()[header::CONTENT_TYPE],
        "text/event-stream; charset=utf-8"
    );
    assert_eq!(
        response.headers()[header::CACHE_CONTROL],
        "no-store, no-cache, must-revalidate"
    );
    assert_eq!(
        response.headers()[header::X_CONTENT_TYPE_OPTIONS],
        "nosniff"
    );
    assert_eq!(response.headers()["x-accel-buffering"], "no");
    let body = to_bytes(response.into_body(), 8192).await.unwrap();
    let frames: Vec<_> = std::str::from_utf8(&body)
        .unwrap()
        .split_inclusive("\n\n")
        .collect();
    let last = decode_frame(frames.last().unwrap().as_bytes());
    assert_eq!(last["type"], "response.completed");
    assert_eq!(last["response"]["output"], json["output"]);
}

#[cfg(feature = "axum")]
#[tokio::test]
async fn axum_responses_uses_sanitized_bounded_error_bodies() {
    use axum::{body::to_bytes, http::StatusCode};
    use siumai_server::{into_openai_responses_json_response, into_openai_responses_sse_response};

    let response = into_openai_responses_json_response(&oversized_json(), MODEL);
    assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
    let body = to_bytes(response.into_body(), 1024).await.unwrap();
    let value: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(
        value,
        json!({"error":{"type":"server_error","message":"response exceeded the JSON byte limit"}})
    );

    let response = into_openai_responses_sse_response(source(oversized_delta()), MODEL);
    let bytes = to_bytes(response.into_body(), 8192).await.unwrap();
    let body = std::str::from_utf8(&bytes).unwrap();
    assert!(!body.contains("PRIVATE_DELTA"));
    let frames: Vec<_> = body.split_inclusive("\n\n").collect();
    let fallback = decode_frame(frames.last().unwrap().as_bytes());
    assert_eq!(fallback["type"], "error");
    assert_eq!(fallback["code"], "response_limit");
    assert_eq!(fallback["sequence_number"], frames.len() - 1);
    assert_eq!(body.matches("event: error\n").count(), 1);

    let response = into_openai_responses_sse_response(
        source([LanguageStreamEvent::Terminal(StreamTerminal::Failed {
            error: Error::new(ErrorKind::Provider, "PRIVATE_UPSTREAM"),
            partial: None,
        })]),
        MODEL,
    );
    let bytes = to_bytes(response.into_body(), 8192).await.unwrap();
    let body = std::str::from_utf8(&bytes).unwrap();
    assert!(!body.contains("PRIVATE_UPSTREAM"));
    let failed = decode_frame(body.split_inclusive("\n\n").last().unwrap().as_bytes());
    assert_eq!(failed["type"], "response.failed");
    assert_eq!(
        failed["response"]["error"]["message"],
        "Upstream generation failed"
    );

    let policy = siumai_server::GatewayPolicy::default().with_header_policy(
        siumai_server::GatewayHeaderPolicy::default().with_projection_policy_header(true),
    );
    let terminal = LanguageResponse::completed(
        vec![ContentPart::text("Policy")],
        LanguageCompletionReason::Stop,
        Usage::default(),
    )
    .unwrap();
    let with_policy = siumai_server::into_openai_responses_sse_response_with_policy(
        source([complete(terminal)]),
        MODEL,
        policy,
    );
    assert_eq!(with_policy.headers()["x-accel-buffering"], "no");
    assert_eq!(
        with_policy.headers()["x-siumai-projection-policy"],
        "report"
    );
}
