use futures::{TryStreamExt, stream};
use serde_json::{Value, json};
use siumai_core::stream::established_stream;
use siumai_core::{
    Cancellation, Error, ErrorKind, LanguageCompletionReason, LanguageResponse,
    LanguageStreamEvent, ModelId, StreamTerminal, Usage,
};
use siumai_server::encode_language_stream_as_openai_sse;

fn completed() -> LanguageStreamEvent {
    let response =
        LanguageResponse::completed(Vec::new(), LanguageCompletionReason::Stop, Usage::default())
            .unwrap()
            .with_id("chatcmpl-0")
            .with_model(ModelId::new("upstream-model").unwrap());
    LanguageStreamEvent::Terminal(StreamTerminal::Completed {
        response: Box::new(response),
    })
}

fn decode_frame(frame: &[u8]) -> Value {
    serde_json::from_slice(
        frame
            .strip_prefix(b"data: ")
            .unwrap()
            .strip_suffix(b"\n\n")
            .unwrap(),
    )
    .unwrap()
}

#[tokio::test]
async fn canonical_stream_without_a_start_event_uses_the_public_model() {
    let source = established_stream(Cancellation::new(), |_| stream::iter([Ok(completed())]));
    let frames: Vec<_> = encode_language_stream_as_openai_sse(source, "public-model")
        .try_collect()
        .await
        .unwrap();
    assert_eq!(frames.len(), 3);
    let first = decode_frame(&frames[0]);
    let second = decode_frame(&frames[1]);
    let created = first["created"].as_u64().expect("created timestamp");
    assert!(created > 0);
    assert_eq!(
        first,
        json!({
            "id": "chatcmpl-0", "object": "chat.completion.chunk", "created": created,
            "model": "public-model",
            "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": null}],
        })
    );
    assert_eq!(second["created"].as_u64(), Some(created));
    assert_eq!(second["choices"][0]["finish_reason"], "stop");
    assert_eq!(frames[2], &b"data: [DONE]\n\n"[..]);
}

#[tokio::test]
async fn openai_sse_synthesizes_stable_id_and_emits_terminal_only_content() {
    let response = LanguageResponse::completed(
        vec![siumai_core::ContentPart::Text {
            text: "Terminal-only reply".to_owned(),
        }],
        LanguageCompletionReason::Stop,
        Usage::default(),
    )
    .unwrap();
    let source = established_stream(Cancellation::new(), |_| {
        stream::iter([Ok(LanguageStreamEvent::Terminal(
            StreamTerminal::Completed {
                response: Box::new(response),
            },
        ))])
    });
    let frames: Vec<_> = encode_language_stream_as_openai_sse(source, "public-model")
        .try_collect()
        .await
        .unwrap();
    assert_eq!(
        frames.last().map(AsRef::as_ref),
        Some(&b"data: [DONE]\n\n"[..])
    );
    let chunks: Vec<Value> = frames[..frames.len() - 1]
        .iter()
        .map(|f| decode_frame(f))
        .collect();
    assert!(chunks.len() >= 3);
    let id = chunks[0]["id"].as_str().expect("synthesized id");
    assert!(!id.is_empty());
    let created = chunks[0]["created"].as_u64().expect("created timestamp");
    assert!(chunks.iter().all(|c| c["id"].as_str() == Some(id)));
    assert!(
        chunks
            .iter()
            .all(|c| c["created"].as_u64() == Some(created))
    );
    assert!(
        chunks
            .iter()
            .any(|c| c["choices"][0]["delta"]["content"] == "Terminal-only reply"),
        "terminal-only text must be projected before finish: {chunks:?}"
    );
}

#[tokio::test]
async fn openai_error_frames_redact_provider_diagnostics() {
    let source = established_stream(Cancellation::new(), |_| {
        stream::iter([
            Ok(LanguageStreamEvent::Started {
                id: Some("chatcmpl-0".to_owned()),
                model: None,
            }),
            Err(Error::new(ErrorKind::Provider, "PRIVATE_PROVIDER_MESSAGE")
                .with_source(std::io::Error::other("PRIVATE_SOURCE"))),
        ])
    });
    let frames: Vec<_> = encode_language_stream_as_openai_sse(source, "public-model")
        .try_collect()
        .await
        .unwrap();
    assert_eq!(frames.len(), 3);
    assert_eq!(
        decode_frame(&frames[1]),
        json!({"error": {
            "message": "upstream generation failed", "type": "stream_error", "code": "provider_error",
        }})
    );
    assert_eq!(frames[2], &b"data: [DONE]\n\n"[..]);
}

#[tokio::test]
async fn openai_sse_emits_error_and_done_when_failing_or_cancelling_after_text_deltas() {
    let source = established_stream(Cancellation::new(), |_| {
        stream::iter([
            Ok(LanguageStreamEvent::Started {
                id: Some("chatcmpl-after-text".to_owned()),
                model: None,
            }),
            Ok(LanguageStreamEvent::TextStart {
                id: "text-0".to_owned(),
            }),
            Ok(LanguageStreamEvent::TextDelta {
                id: "text-0".to_owned(),
                delta: "Partial answer".to_owned(),
            }),
            Err(Error::new(
                ErrorKind::Unavailable,
                "PRIVATE_UPSTREAM_FAILURE",
            )),
        ])
    });
    let frames: Vec<_> = encode_language_stream_as_openai_sse(source, "public-model")
        .try_collect()
        .await
        .unwrap();
    assert_eq!(frames.len(), 4);
    assert_eq!(
        decode_frame(&frames[1])["choices"][0]["delta"]["content"],
        "Partial answer"
    );
    assert_eq!(
        decode_frame(&frames[2]),
        json!({"error": {
            "message": "upstream generation failed", "type": "stream_error", "code": "server_error",
        }})
    );
    assert_eq!(frames[3], &b"data: [DONE]\n\n"[..]);

    let cancelled_source = established_stream(Cancellation::new(), |_| {
        stream::iter([
            Ok(LanguageStreamEvent::Started {
                id: Some("chatcmpl-cancelled".to_owned()),
                model: None,
            }),
            Ok(LanguageStreamEvent::TextStart {
                id: "text-0".to_owned(),
            }),
            Ok(LanguageStreamEvent::TextDelta {
                id: "text-0".to_owned(),
                delta: "Cut short".to_owned(),
            }),
            Ok(LanguageStreamEvent::Terminal(StreamTerminal::Cancelled {
                reason: "PRIVATE_CANCEL_REASON".to_string(),
                partial: None,
            })),
        ])
    });
    let cancelled_frames: Vec<_> =
        encode_language_stream_as_openai_sse(cancelled_source, "public-model")
            .try_collect()
            .await
            .unwrap();
    assert_eq!(cancelled_frames.len(), 4);
    assert_eq!(
        decode_frame(&cancelled_frames[2])["error"]["code"],
        "cancelled"
    );
    assert_eq!(cancelled_frames[3], &b"data: [DONE]\n\n"[..]);
}

#[cfg(feature = "axum")]
#[tokio::test]
async fn axum_response_emits_codec_frames_and_done() {
    use axum::http::{StatusCode, header};
    use http_body_util::BodyExt;
    use siumai_protocol_openai::chat_completions::ChatCompletionsSseEncoder;
    use siumai_server::into_openai_chat_sse_response;

    let events = || {
        [
            LanguageStreamEvent::Started {
                id: Some("chatcmpl-0".to_owned()),
                model: Some(ModelId::new("upstream-model").unwrap()),
            },
            LanguageStreamEvent::TextStart {
                id: "text-0".to_owned(),
            },
            LanguageStreamEvent::TextDelta {
                id: "text-0".to_owned(),
                delta: "Hello".to_owned(),
            },
            LanguageStreamEvent::TextEnd {
                id: "text-0".to_owned(),
            },
            completed(),
        ]
    };
    let mut encoder = ChatCompletionsSseEncoder::new();
    let expected_chunks: Vec<Value> = events()
        .iter()
        .flat_map(|event| encoder.encode(event).unwrap())
        .filter(|frame| frame.as_ref() != b"data: [DONE]\n\n")
        .map(|frame| decode_frame(&frame))
        .collect();
    let source = established_stream(Cancellation::new(), |_| stream::iter(events().map(Ok)));

    let response = into_openai_chat_sse_response(source, "upstream-model");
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
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    let body = std::str::from_utf8(&bytes).unwrap();
    let chunks: Vec<_> = body
        .strip_suffix("data: [DONE]\n\n")
        .unwrap()
        .split_terminator("\n\n")
        .map(|frame| serde_json::from_str::<Value>(frame.strip_prefix("data: ").unwrap()).unwrap())
        .collect();
    assert_eq!(chunks.len(), expected_chunks.len());
    let created = chunks[0]["created"].as_u64().expect("created timestamp");
    assert!(
        chunks
            .iter()
            .all(|c| c["created"].as_u64() == Some(created))
    );
    for (mut actual, mut expected) in chunks.clone().into_iter().zip(expected_chunks) {
        actual.as_object_mut().unwrap().remove("created");
        expected.as_object_mut().unwrap().remove("created");
        assert_eq!(actual, expected);
    }
    assert_eq!(chunks.len(), 3);
    assert!(
        chunks
            .iter()
            .all(|chunk| chunk["object"] == "chat.completion.chunk")
    );
    assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
    assert_eq!(chunks[1]["choices"][0]["delta"]["content"], "Hello");
    assert_eq!(chunks[2]["choices"][0]["finish_reason"], "stop");
}

#[test]
fn chat_request_decodes_at_the_server_body_limit() {
    use siumai_core::Message;
    use siumai_server::{
        DEFAULT_REQUEST_BODY_LIMIT_BYTES, DecodedChatCompletionsRequest, decode_openai_chat_request,
    };

    let mut body = br#"{
        "model":"public-model", "messages":[{"role":"user","content":"Hello"}],
        "stream":true, "stream_options":{"include_usage":true}
    }"#
    .to_vec();
    body.resize(DEFAULT_REQUEST_BODY_LIMIT_BYTES, b' ');
    let decoded: DecodedChatCompletionsRequest = decode_openai_chat_request(&body).unwrap();
    assert_eq!(decoded.model.as_str(), "public-model");
    assert!(decoded.stream);
    assert!(decoded.include_usage);
    assert_eq!(decoded.request.messages, [Message::user("Hello")]);

    body.push(b' ');
    assert_eq!(
        decode_openai_chat_request(&body).unwrap_err().kind(),
        ErrorKind::LimitExceeded
    );
}

fn text_response(text: String) -> LanguageResponse {
    LanguageResponse::completed(
        vec![siumai_core::ContentPart::text(text)],
        LanguageCompletionReason::Stop,
        Usage::default(),
    )
    .unwrap()
    .with_id("chatcmpl-fixture")
}

#[test]
fn chat_json_projects_text_and_rejects_oversized_encoded_output() {
    use siumai_server::{
        DEFAULT_JSON_RESPONSE_LIMIT_BYTES, encode_language_response_as_openai_chat_json,
    };

    let value = encode_language_response_as_openai_chat_json(
        &text_response("Hello".into()),
        "public-model",
    )
    .unwrap();
    assert_eq!(value["model"], "public-model");
    assert_eq!(value["choices"][0]["message"]["content"], "Hello");
    assert_eq!(value["choices"][0]["finish_reason"], "stop");

    let response = text_response("\0".repeat(DEFAULT_JSON_RESPONSE_LIMIT_BYTES / 6));
    let error =
        encode_language_response_as_openai_chat_json(&response, "public-model").unwrap_err();
    assert_eq!(error.kind(), ErrorKind::ResponseLimit);
}

#[tokio::test]
async fn chat_sse_caps_serialized_frames() {
    let source = established_stream(Cancellation::new(), |_| {
        stream::iter([
            Ok(LanguageStreamEvent::TextStart { id: "text".into() }),
            Ok(LanguageStreamEvent::TextDelta {
                id: "text".into(),
                delta: "\n".repeat(siumai_server::DEFAULT_SSE_EVENT_LIMIT_BYTES / 2),
            }),
        ])
    });
    let error = encode_language_stream_as_openai_sse(source, "public-model")
        .try_collect::<Vec<_>>()
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::ResponseLimit);
    assert_eq!(
        error.message(),
        "Chat Completions SSE frame exceeded the server byte limit"
    );
}

#[cfg(feature = "axum")]
#[tokio::test]
async fn axum_chat_json_sets_safe_headers_and_sanitizes_model_errors() {
    use axum::{
        body::to_bytes,
        http::{StatusCode, header},
    };
    use siumai_server::into_openai_chat_json_response;

    let terminal = text_response("Hello".into());
    let response = into_openai_chat_json_response(&terminal, "public-model");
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
    let value: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(value["choices"][0]["message"]["content"], "Hello");

    let response = into_openai_chat_json_response(&terminal, " PRIVATE_MODEL");
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let body = to_bytes(response.into_body(), 1024).await.unwrap();
    let value: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(
        value,
        json!({"error":{"type":"invalid_request_error","message":"invalid public model ID"}})
    );
}

#[cfg(feature = "axum")]
#[tokio::test]
async fn axum_chat_sse_emits_protocol_error_frame_on_midstream_failure_and_honors_include_usage_and_policy()
 {
    use axum::{
        body::to_bytes,
        http::{StatusCode, header},
    };
    use siumai_server::{
        GatewayHeaderPolicy, GatewayPolicy, OpenAiChatSseOptions, decode_openai_chat_request,
        into_openai_chat_sse_response, into_openai_chat_sse_response_with_options,
        into_openai_chat_sse_response_with_policy,
    };

    // 1. Mid-stream frame limit failure must emit sanitized SSE error + [DONE], NOT abort the body stream.
    let oversized_source = established_stream(Cancellation::new(), |_| {
        stream::iter([
            Ok(LanguageStreamEvent::Started {
                id: Some("chatcmpl-err".into()),
                model: None,
            }),
            Ok(LanguageStreamEvent::TextStart { id: "t".into() }),
            Ok(LanguageStreamEvent::TextDelta {
                id: "t".into(),
                delta: "\n".repeat(siumai_server::DEFAULT_SSE_EVENT_LIMIT_BYTES / 2),
            }),
        ])
    });
    let response = into_openai_chat_sse_response(oversized_source, "public-model");
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(response.headers()["x-accel-buffering"], "no");
    assert_eq!(
        response.headers()[header::X_CONTENT_TYPE_OPTIONS],
        "nosniff"
    );
    let bytes = to_bytes(response.into_body(), 16 * 1024)
        .await
        .expect("mid-stream SSE failure must not reset the HTTP body");
    let body = std::str::from_utf8(&bytes).unwrap();
    assert!(body.ends_with("data: [DONE]\n\n"));
    let frames: Vec<Value> = body
        .strip_suffix("data: [DONE]\n\n")
        .unwrap()
        .split_terminator("\n\n")
        .map(|f| serde_json::from_str(f.strip_prefix("data: ").unwrap()).unwrap())
        .collect();
    assert_eq!(
        frames.last().unwrap(),
        &json!({
            "error": {
                "message": "response exceeded the SSE frame byte limit",
                "type": "stream_error",
                "code": "response_limit"
            }
        })
    );

    // 2. Wire decoded `stream_options.include_usage` through OpenAiChatSseOptions::from_request.
    for (include_usage_flag, expect_usage_chunk) in [(false, false), (true, true)] {
        let req_body = serde_json::to_vec(&json!({
            "model": "public-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "stream": true,
            "stream_options": {"include_usage": include_usage_flag}
        }))
        .unwrap();
        let decoded = decode_openai_chat_request(&req_body).unwrap();
        assert_eq!(decoded.include_usage, include_usage_flag);
        let options = OpenAiChatSseOptions::from_request(&decoded);
        let with_usage = LanguageResponse::completed(
            vec![siumai_core::ContentPart::text("Hi")],
            LanguageCompletionReason::Stop,
            Usage::default().with_input_tokens(5).with_output_tokens(2),
        )
        .unwrap();
        let src = established_stream(Cancellation::new(), |_| {
            stream::iter([Ok(LanguageStreamEvent::Terminal(
                StreamTerminal::Completed {
                    response: Box::new(with_usage),
                },
            ))])
        });
        let http = into_openai_chat_sse_response_with_options(src, decoded.model.as_str(), options);
        let bytes = to_bytes(http.into_body(), 8192).await.unwrap();
        let body = std::str::from_utf8(&bytes).unwrap();
        let chunks: Vec<Value> = body
            .strip_suffix("data: [DONE]\n\n")
            .unwrap()
            .split_terminator("\n\n")
            .map(|f| serde_json::from_str(f.strip_prefix("data: ").unwrap()).unwrap())
            .collect();
        let has_usage = chunks.iter().any(|c| c.get("usage").is_some());
        assert_eq!(has_usage, expect_usage_chunk);
    }

    // 3. Explicit GatewayPolicy headers and invalid model 400 handling.
    let policy = GatewayPolicy::default()
        .with_header_policy(GatewayHeaderPolicy::default().with_projection_policy_header(true));
    let ok_src = established_stream(Cancellation::new(), |_| stream::iter([Ok(completed())]));
    let http = into_openai_chat_sse_response_with_policy(
        ok_src,
        "public-model",
        OpenAiChatSseOptions::default(),
        policy.clone(),
    );
    assert_eq!(http.headers()["x-siumai-projection-policy"], "report");
    assert_eq!(http.headers()["x-accel-buffering"], "no");

    let bad_model_src =
        established_stream(Cancellation::new(), |_| stream::iter([Ok(completed())]));
    let bad = into_openai_chat_sse_response_with_policy(
        bad_model_src,
        " bad-model",
        OpenAiChatSseOptions::default(),
        policy,
    );
    assert_eq!(bad.status(), StatusCode::BAD_REQUEST);
    assert_eq!(bad.headers()["x-siumai-projection-policy"], "report");
}
