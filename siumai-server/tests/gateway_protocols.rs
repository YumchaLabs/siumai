#![cfg(all(
    feature = "anthropic-sse",
    feature = "gemini-sse",
    feature = "openai-responses-sse",
    feature = "openai-sse"
))]
#![deny(unsafe_code)]

mod support;

use bytes::Bytes;
use futures::TryStreamExt;
use serde_json::{Value, json};
use siumai_core::{
    ContentPart, LanguageCompletionReason, LanguageRequest, LanguageResponse, LanguageStreamEvent,
    Message, ModelId, ToolCall, Usage, UsageUpdate,
};
use siumai_server::{
    MessagesProjectionMode, decode_anthropic_messages_request,
    decode_gemini_generate_content_request, encode_language_response_as_anthropic_json,
    encode_language_response_as_openai_chat_json,
    encode_language_response_as_openai_responses_json,
    encode_language_stream_as_anthropic_sse_with_mode, encode_language_stream_as_gemini_sse,
    encode_language_stream_as_openai_responses_sse, encode_language_stream_as_openai_sse,
};
use support::{complete, decode_frame, opaque, source};

fn mock_responses(request: LanguageRequest) -> LanguageResponse {
    let ContentPart::Text { text } = request.messages[1].content()[0].content() else {
        panic!("expected portable user text");
    };
    let call =
        ToolCall::local("call_lookup", request.tools[0].name(), json!({"city":text})).unwrap();
    LanguageResponse::completed(
        vec![
            ContentPart::text(format!("Looking up {text}")),
            ContentPart::ProviderOpaque(opaque(
                "openai",
                "openai.responses",
                "response.output_item",
            )),
            ContentPart::ToolCall(call),
        ],
        LanguageCompletionReason::ToolCalls,
        Usage::default().with_input_tokens(8).with_output_tokens(3),
    )
    .unwrap()
    .with_id("resp_fixture")
    .with_model(ModelId::new("upstream-model").unwrap())
}

fn visible_chunks(frames: &[Bytes]) -> Vec<Value> {
    frames
        .iter()
        .map(|frame| {
            let wire = std::str::from_utf8(frame).unwrap();
            assert!(!wire.contains("PRIVATE_REPLAY"));
            assert!(!wire.contains("upstream-model"));
            decode_frame(frame)
        })
        .collect()
}

#[tokio::test]
async fn anthropic_ingress_projects_one_responses_result_to_every_model_protocol() {
    let decoded = decode_anthropic_messages_request(
        br#"{
        "model":"anthropic-route","system":"Look up weather","max_tokens":64,"stream":true,
        "messages":[{"role":"user","content":"Oslo"}],
        "tools":[{"name":"lookup","input_schema":{"type":"object"}}]
    }"#,
    )
    .unwrap();
    assert!(decoded.stream);
    assert_eq!(decoded.model.as_str(), "anthropic-route");
    assert_eq!(
        decoded.request.messages,
        [Message::system("Look up weather"), Message::user("Oslo")]
    );
    let response = mock_responses(decoded.request);
    let [
        ContentPart::Text { text },
        ContentPart::ProviderOpaque(replay),
        ContentPart::ToolCall(call),
    ] = response.content()
    else {
        panic!("expected portable output plus OpenAI replay state");
    };
    let upstream = || {
        source([
            LanguageStreamEvent::Started {
                id: response.id().map(str::to_owned),
                model: response.model().cloned(),
            },
            LanguageStreamEvent::Usage(UsageUpdate::snapshot(
                Usage::default().with_input_tokens(8).with_output_tokens(0),
            )),
            LanguageStreamEvent::TextStart { id: "text".into() },
            LanguageStreamEvent::TextDelta {
                id: "text".into(),
                delta: text.clone(),
            },
            LanguageStreamEvent::TextEnd { id: "text".into() },
            LanguageStreamEvent::ProviderOpaque(replay.clone()),
            LanguageStreamEvent::ToolCall(call.clone()),
            complete(response.clone()),
        ])
    };

    let frames: Vec<_> =
        encode_language_stream_as_openai_responses_sse(upstream(), "responses-route")
            .try_collect()
            .await
            .unwrap();
    let chunks = visible_chunks(&frames);
    let terminal = chunks.last().unwrap();
    assert_eq!(terminal["type"], "response.completed");
    assert_eq!(terminal["response"]["model"], "responses-route");
    assert_eq!(terminal["response"]["output"].as_array().unwrap().len(), 2);
    assert_eq!(
        terminal["response"]["output"][0]["content"][0]["text"],
        "Looking up Oslo"
    );
    assert_eq!(terminal["response"]["output"][1]["call_id"], "call_lookup");

    for mode in [
        MessagesProjectionMode::Strict,
        MessagesProjectionMode::CrossProtocol,
    ] {
        let frames: Vec<_> = encode_language_stream_as_anthropic_sse_with_mode(
            upstream(),
            decoded.model.as_str(),
            mode,
        )
        .try_collect()
        .await
        .unwrap();
        let chunks = visible_chunks(&frames);
        assert_eq!(chunks[0]["message"]["model"], "anthropic-route");
        assert!(
            chunks
                .iter()
                .any(|chunk| chunk["delta"]["text"] == "Looking up Oslo")
        );
        assert!(
            chunks
                .iter()
                .any(|chunk| chunk["content_block"]["name"] == "lookup")
        );
        assert!(
            chunks
                .iter()
                .any(|chunk| chunk["delta"]["stop_reason"] == "tool_use")
        );
        assert_eq!(chunks.last().unwrap()["type"], "message_stop");
    }

    let chat = encode_language_response_as_openai_chat_json(&response, "chat-route").unwrap();
    assert_eq!(chat["model"], "chat-route");
    assert_eq!(chat["choices"][0]["message"]["content"], "Looking up Oslo");
    assert_eq!(
        chat["choices"][0]["message"]["tool_calls"][0]["id"],
        "call_lookup"
    );
    assert!(!chat.to_string().contains("PRIVATE_REPLAY"));
    let frames: Vec<_> = encode_language_stream_as_openai_sse(upstream(), "chat-route")
        .try_collect()
        .await
        .unwrap();
    let (done, frames) = frames.split_last().unwrap();
    assert_eq!(done.as_ref(), b"data: [DONE]\n\n");
    let chunks = visible_chunks(frames);
    assert_eq!(chunks[0]["model"], "chat-route");
    assert!(
        chunks
            .iter()
            .any(|chunk| chunk["choices"][0]["delta"]["content"] == "Looking up Oslo")
    );
    assert!(
        chunks
            .iter()
            .any(|chunk| chunk["choices"][0]["delta"]["tool_calls"][0]["id"] == "call_lookup")
    );
    assert!(
        chunks
            .iter()
            .any(|chunk| chunk["choices"][0]["finish_reason"] == "tool_calls")
    );

    let frames: Vec<_> = encode_language_stream_as_gemini_sse(upstream(), "gemini-route")
        .try_collect()
        .await
        .unwrap();
    assert!(frames.iter().all(|frame| frame.starts_with(b"data: ")));
    let chunks = visible_chunks(&frames);
    assert_eq!(chunks.len(), 3);
    assert_eq!(chunks[0]["modelVersion"], "gemini-route");
    assert_eq!(
        chunks[0]["candidates"][0]["content"]["parts"][0]["text"],
        "Looking up Oslo"
    );
    assert_eq!(
        chunks[1]["candidates"][0]["content"]["parts"][0]["functionCall"]["args"],
        json!({"city":"Oslo"})
    );
    assert_eq!(chunks[2]["candidates"][0]["finishReason"], "STOP");
}

#[test]
fn gemini_proto_json_ingress_projects_to_messages_and_responses_json() {
    let decoded = decode_gemini_generate_content_request(br#"{
        "system_instruction":{"parts":[{"text":"Look up weather"}]},
        "contents":[{"role":"user","parts":[{"text":"Kyoto"}]}],
        "generation_config":{"max_output_tokens":80},
        "tools":[{"function_declarations":[{"name":"lookup","parameters_json_schema":{"type":"object"}}]}]
    }"#, "gemini-route", false).unwrap();
    assert!(!decoded.stream);
    assert_eq!(decoded.model.as_str(), "gemini-route");
    assert_eq!(decoded.request.generation.max_output_tokens, Some(80));
    assert_eq!(
        decoded.request.messages,
        [Message::system("Look up weather"), Message::user("Kyoto")]
    );
    let response = mock_responses(decoded.request);

    let messages =
        encode_language_response_as_anthropic_json(&response, "anthropic-route").unwrap();
    assert_eq!(messages["model"], "anthropic-route");
    assert_eq!(messages["stop_reason"], "tool_use");
    assert_eq!(messages["content"][0]["text"], "Looking up Kyoto");
    assert_eq!(messages["content"][1]["input"], json!({"city":"Kyoto"}));
    let responses =
        encode_language_response_as_openai_responses_json(&response, "responses-route").unwrap();
    assert_eq!(responses["model"], "responses-route");
    assert_eq!(responses["status"], "completed");
    assert_eq!(
        responses["output"][0]["content"][0]["text"],
        "Looking up Kyoto"
    );
    assert_eq!(responses["output"][1]["arguments"], r#"{"city":"Kyoto"}"#);
    for value in [messages, responses] {
        assert!(!value.to_string().contains("PRIVATE_REPLAY"));
    }
}
