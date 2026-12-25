use crate::support::{complete, decode_frame, opaque, source};
use futures::TryStreamExt;
use serde_json::json;
use siumai_core::{
    Citation, ContentPart, ErrorKind, ExecutionOwner, LanguageCompletionReason, LanguageResponse,
    LanguageStreamEvent, MediaPart, Message, ReasoningEffort, ToolCall, Usage,
};
use siumai_server::{
    DEFAULT_JSON_RESPONSE_LIMIT_BYTES, DEFAULT_REQUEST_BODY_LIMIT_BYTES,
    DEFAULT_SSE_EVENT_LIMIT_BYTES, DecodedGenerateContentRequest,
    decode_gemini_generate_content_request, encode_language_response_as_gemini_json,
    encode_language_stream_as_gemini_sse,
};

const MODEL: &str = "public-gemini";

#[test]
fn decodes_snake_case_and_takes_model_and_stream_from_the_route() {
    let mut body = br#"{
        "system_instruction":{"parts":[{"text":"Be concise"}]},
        "contents":[{"role":"user","parts":[{"text":"Hello"}]}],
        "generation_config":{"max_output_tokens":64,"top_k":12,
            "thinking_config":{"thinking_level":"LOW","include_thoughts":true}},
        "tools":[{"function_declarations":[{"name":"lookup",
            "parameters_json_schema":{"type":"object","properties":{"item_id":{"type":"string"}}}}]}]
    }"#.to_vec();
    body.resize(DEFAULT_REQUEST_BODY_LIMIT_BYTES, b' ');
    let decoded: DecodedGenerateContentRequest =
        decode_gemini_generate_content_request(&body, MODEL, true).unwrap();
    assert_eq!(decoded.model.as_str(), MODEL);
    assert!(decoded.stream);
    assert_eq!(decoded.top_k, Some(12));
    assert_eq!(decoded.thinking.unwrap().include_thoughts(), Some(true));
    assert_eq!(decoded.request.generation.max_output_tokens, Some(64));
    assert_eq!(
        decoded.request.generation.reasoning,
        Some(ReasoningEffort::Low)
    );
    assert_eq!(
        decoded.request.messages,
        [Message::system("Be concise"), Message::user("Hello")]
    );
    assert_eq!(
        decoded.request.tools[0].input_schema()["properties"]["item_id"]["type"],
        "string"
    );

    body.push(b' ');
    let error = decode_gemini_generate_content_request(&body, MODEL, true).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::LimitExceeded);
}

#[tokio::test]
async fn json_and_data_only_sse_preserve_thoughts_grounding_and_complete_tool_calls() {
    let call = ToolCall::local("call_1", "lookup", json!({"city":"Oslo"})).unwrap();
    let citation = Citation {
        source_id: "source_1".into(),
        title: Some("Source".into()),
        url: Some("https://example.test/source".into()),
        start: None,
        end: None,
        provider: Default::default(),
    };
    let foreign = opaque("openai", "openai.responses", "response.output_item");
    let terminal = LanguageResponse::completed(
        vec![
            ContentPart::Reasoning {
                text: "Thought".into(),
            },
            ContentPart::text("Hello"),
            ContentPart::ProviderOpaque(foreign.clone()),
            ContentPart::ToolCall(call.clone()),
            ContentPart::Citation(citation.clone()),
        ],
        LanguageCompletionReason::ToolCalls,
        Usage::default().with_input_tokens(5).with_output_tokens(3),
    )
    .unwrap()
    .with_id("gemini_fixture");
    let json = encode_language_response_as_gemini_json(&terminal, MODEL).unwrap();
    assert_eq!(json["modelVersion"], MODEL);
    let candidate = &json["candidates"][0];
    let parts = &candidate["content"]["parts"];
    assert_eq!(parts.as_array().unwrap().len(), 3);
    assert_eq!(parts[0], json!({"text":"Thought","thought":true}));
    assert_eq!(parts[1]["text"], "Hello");
    assert_eq!(
        parts[2]["functionCall"],
        json!({"id":"call_1","name":"lookup","args":{"city":"Oslo"}})
    );
    let grounding = &candidate["groundingMetadata"]["groundingChunks"];
    assert_eq!(
        grounding,
        &json!([{"web":{"uri":"https://example.test/source","title":"Source"}}])
    );
    assert!(!json.to_string().contains("PRIVATE_REPLAY"));

    let frames: Vec<_> = encode_language_stream_as_gemini_sse(
        source([
            LanguageStreamEvent::Started {
                id: Some("gemini_fixture".into()),
                model: None,
            },
            LanguageStreamEvent::ReasoningDelta {
                id: "thought".into(),
                delta: "Thought".into(),
            },
            LanguageStreamEvent::TextDelta {
                id: "text".into(),
                delta: "Hello".into(),
            },
            LanguageStreamEvent::ProviderOpaque(foreign),
            LanguageStreamEvent::ToolInputStart {
                id: call.id().into(),
                name: call.name().into(),
                owner: ExecutionOwner::Local,
            },
            LanguageStreamEvent::ToolInputDelta {
                id: call.id().into(),
                delta: r#"{"city":"#.into(),
            },
            LanguageStreamEvent::Citation(citation),
            LanguageStreamEvent::ToolInputDelta {
                id: call.id().into(),
                delta: r#""Oslo"}"#.into(),
            },
            LanguageStreamEvent::ToolCall(call),
            complete(terminal),
        ]),
        MODEL,
    )
    .try_collect()
    .await
    .unwrap();
    let chunks: Vec<_> = frames
        .iter()
        .map(|frame| {
            assert!(frame.starts_with(b"data: "));
            let wire = std::str::from_utf8(frame).unwrap();
            assert!(!wire.lines().any(|line| line.starts_with(':')));
            assert!(!wire.contains("PRIVATE_REPLAY"));
            let value = decode_frame(frame);
            assert_eq!(value["modelVersion"], MODEL);
            assert_eq!(value["responseId"], "gemini_fixture");
            value
        })
        .collect();
    assert_eq!(chunks.len(), 5);
    let body: Vec<_> = chunks.iter().map(|value| &value["candidates"][0]).collect();
    assert_eq!(body[0]["content"]["parts"][0], parts[0]);
    assert_eq!(body[1]["content"]["parts"][0], parts[1]);
    assert_eq!(body[2]["groundingMetadata"]["groundingChunks"], *grounding);
    assert_eq!(body[3]["content"]["parts"][0], parts[2]);
    assert_eq!(body[4]["finishReason"], "STOP");
    assert_eq!(chunks[4]["usageMetadata"], json["usageMetadata"]);
}

fn oversized_json() -> LanguageResponse {
    let escaped = format!(
        "PRIVATE_JSON{}",
        "\n".repeat(DEFAULT_JSON_RESPONSE_LIMIT_BYTES / 18 + 128)
    );
    let parts = (0..9)
        .map(|index| {
            if index % 2 == 0 {
                ContentPart::text(&escaped)
            } else {
                ContentPart::Reasoning {
                    text: escaped.clone(),
                }
            }
        })
        .collect();
    LanguageResponse::completed(parts, LanguageCompletionReason::Stop, Usage::default()).unwrap()
}

fn oversized_delta() -> LanguageStreamEvent {
    LanguageStreamEvent::TextDelta {
        id: "text".into(),
        delta: format!(
            "PRIVATE_DELTA{}",
            "\n".repeat((DEFAULT_SSE_EVENT_LIMIT_BYTES - 64) / 2)
        ),
    }
}

#[tokio::test]
async fn server_bounds_gemini_json_and_complete_frames_below_codec_limits() {
    let error = encode_language_response_as_gemini_json(&oversized_json(), MODEL).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::ResponseLimit);
    assert_eq!(
        error.message(),
        "Gemini GenerateContent response exceeded the JSON byte limit"
    );
    assert!(!format!("{error:?} {error}").contains("PRIVATE_JSON"));

    let error = encode_language_stream_as_gemini_sse(source([oversized_delta()]), MODEL)
        .try_collect::<Vec<_>>()
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::ResponseLimit);
    assert_eq!(
        error.message(),
        "Gemini GenerateContent SSE frame exceeded the server byte limit"
    );
}

#[tokio::test]
async fn gemini_budgets_base64_expansion_before_projecting_inline_media() {
    let response = |limit: usize| {
        LanguageResponse::completed(
            vec![ContentPart::Media(MediaPart::bytes(
                "image/png",
                vec![0; limit * 3 / 4],
            ))],
            LanguageCompletionReason::Stop,
            Usage::default(),
        )
        .unwrap()
    };
    let error = encode_language_response_as_gemini_json(
        &response(DEFAULT_JSON_RESPONSE_LIMIT_BYTES),
        MODEL,
    )
    .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::ResponseLimit);

    let error = encode_language_stream_as_gemini_sse(
        source([complete(response(DEFAULT_SSE_EVENT_LIMIT_BYTES))]),
        MODEL,
    )
    .try_collect::<Vec<_>>()
    .await
    .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::ResponseLimit);
}

#[cfg(feature = "axum")]
#[tokio::test]
async fn axum_gemini_json_and_sse_use_safe_headers_and_native_shapes() {
    use axum::{
        body::to_bytes,
        http::{StatusCode, header},
    };
    use siumai_server::{into_gemini_json_response, into_gemini_sse_response};

    let terminal = LanguageResponse::completed(
        vec![ContentPart::text("Hello")],
        LanguageCompletionReason::Stop,
        Usage::default(),
    )
    .unwrap()
    .with_id("gemini_fixture");
    let expected = encode_language_response_as_gemini_json(&terminal, MODEL).unwrap();
    let response = into_gemini_json_response(&terminal, MODEL);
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
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&body).unwrap(),
        expected
    );

    let response = into_gemini_sse_response(source([complete(terminal)]), MODEL);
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
    let body = to_bytes(response.into_body(), 4096).await.unwrap();
    let frames: Vec<_> = std::str::from_utf8(&body)
        .unwrap()
        .split_inclusive("\n\n")
        .map(|frame| {
            assert!(frame.starts_with("data: "));
            decode_frame(frame.as_bytes())
        })
        .collect();
    assert_eq!(frames.len(), 2);
    assert_eq!(
        frames[0]["candidates"][0]["content"],
        expected["candidates"][0]["content"]
    );
    assert_eq!(frames[1]["candidates"][0]["finishReason"], "STOP");
}

#[cfg(feature = "axum")]
#[tokio::test]
async fn axum_gemini_distinguishes_invalid_public_models_from_projection_errors() {
    use axum::{body::to_bytes, http::StatusCode};
    use siumai_core::MediaPart;
    use siumai_server::{into_gemini_json_response, into_gemini_sse_response};

    let terminal = LanguageResponse::completed(
        vec![ContentPart::Media(MediaPart::bytes(
            "PRIVATE_INVALID_MIME",
            b"data".as_slice(),
        ))],
        LanguageCompletionReason::Stop,
        Usage::default(),
    )
    .unwrap();
    let response = into_gemini_json_response(&terminal, MODEL);
    assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
    let body = to_bytes(response.into_body(), 1024).await.unwrap();
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&body).unwrap(),
        json!({"error":{"code":502,"status":"INTERNAL","message":"response could not be encoded"}})
    );

    let response = into_gemini_sse_response(source([complete(terminal.clone())]), MODEL);
    assert_eq!(response.status(), StatusCode::OK);
    let body = to_bytes(response.into_body(), 1024).await.unwrap();
    assert_eq!(
        decode_frame(&body),
        json!({"error":{"code":502,"status":"INTERNAL","message":"response stream could not be encoded"}})
    );

    let invalid_model = " invalid-public-model";
    for response in [
        into_gemini_json_response(&terminal, invalid_model),
        into_gemini_sse_response(source([complete(terminal.clone())]), invalid_model),
    ] {
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let body = to_bytes(response.into_body(), 1024).await.unwrap();
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&body).unwrap(),
            json!({"error":{"code":400,"status":"INVALID_ARGUMENT","message":"invalid public model ID"}})
        );
    }
}

#[cfg(feature = "axum")]
#[tokio::test]
async fn axum_gemini_projection_limits_emit_small_sanitized_errors() {
    use axum::{body::to_bytes, http::StatusCode};
    use siumai_server::{into_gemini_json_response, into_gemini_sse_response};

    let response = into_gemini_json_response(&oversized_json(), MODEL);
    assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
    let body = to_bytes(response.into_body(), 1024).await.unwrap();
    let error: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(
        error,
        json!({"error":{"code":502,"status":"INTERNAL","message":"response exceeded the JSON byte limit"}})
    );

    let response = into_gemini_sse_response(source([oversized_delta()]), MODEL);
    let body = to_bytes(response.into_body(), 1024).await.unwrap();
    assert!(body.starts_with(b"data: "));
    assert_eq!(
        decode_frame(&body),
        json!({"error":{"code":502,"status":"INTERNAL","message":"response exceeded the SSE frame byte limit"}})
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
    let with_policy = siumai_server::into_gemini_sse_response_with_policy(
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
