#![cfg(all(feature = "ui-stream", feature = "axum"))]
#![deny(unsafe_code)]

use std::collections::VecDeque;
use std::sync::Mutex;

use async_trait::async_trait;
use axum::http::{StatusCode, header};
use futures::stream;
use http_body_util::BodyExt;
use serde_json::{Value, json};
use siumai_core::stream::established_stream;
use siumai_core::{
    CallOptions, Citation, ContentPart, Error, ErrorKind, ExecutionOwner, LanguageCallError,
    LanguageCompletionReason, LanguageIncompleteReason, LanguageModel, LanguageRequest,
    LanguageResponse, LanguageStream, LanguageStreamEvent, Model, ModelDescriptor, ModelFamily,
    ModelId, ProviderId, SensitiveResponse, StreamTerminal, ToolCall, Usage,
};
use siumai_runtime::{StopWhen, Tool, ToolOutput, stream_text};
use siumai_server::{
    UI_MESSAGE_STREAM_DONE, UI_MESSAGE_STREAM_HEADER, UI_MESSAGE_STREAM_VERSION, UiStreamOptions,
    into_ui_message_sse_response, into_ui_message_sse_response_with_options,
};

struct ScriptedModel {
    descriptor: ModelDescriptor,
    steps: Mutex<VecDeque<Vec<Result<LanguageStreamEvent, Error>>>>,
    generates: Mutex<VecDeque<Result<LanguageResponse, LanguageCallError>>>,
}

impl ScriptedModel {
    fn new(steps: impl Into<VecDeque<Vec<Result<LanguageStreamEvent, Error>>>>) -> Self {
        Self {
            descriptor: ModelDescriptor::new(
                ProviderId::new("fixture").unwrap(),
                ModelId::new("fixture-model").unwrap(),
                ModelFamily::Language,
            ),
            steps: Mutex::new(steps.into()),
            generates: Mutex::new(VecDeque::new()),
        }
    }

    fn with_generate_responses(
        mut self,
        generates: impl Into<VecDeque<Result<LanguageResponse, LanguageCallError>>>,
    ) -> Self {
        self.generates = Mutex::new(generates.into());
        self
    }
}

impl Model for ScriptedModel {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }
}

#[async_trait]
impl LanguageModel for ScriptedModel {
    fn supports_tool_suppression(&self) -> bool {
        true
    }

    async fn generate(
        &self,
        _request: LanguageRequest,
        _options: CallOptions,
    ) -> Result<LanguageResponse, LanguageCallError> {
        self.generates
            .lock()
            .unwrap()
            .pop_front()
            .expect("scripted generate step")
    }

    async fn stream(
        &self,
        _request: LanguageRequest,
        options: CallOptions,
    ) -> Result<LanguageStream, Error> {
        let step = self
            .steps
            .lock()
            .unwrap()
            .pop_front()
            .expect("scripted step");
        Ok(established_stream(options.cancellation().clone(), |_| {
            stream::iter(step)
        }))
    }
}

fn completed(response: LanguageResponse) -> LanguageStreamEvent {
    LanguageStreamEvent::Terminal(StreamTerminal::Completed {
        response: Box::new(response),
    })
}

fn decode_body(body: &str) -> Vec<Value> {
    body.strip_suffix(UI_MESSAGE_STREAM_DONE)
        .expect("UI message DONE marker at EOF")
        .split_terminator("\n\n")
        .map(|frame| {
            serde_json::from_str(frame.strip_prefix("data: ").expect("SSE data field")).unwrap()
        })
        .collect()
}

#[tokio::test]
async fn ui_response_streams_two_steps_with_reasoning_tools_and_text() {
    let input = json!({"city": "Oslo"});
    let call = ToolCall::local("call-0", "lookup", input.clone()).unwrap();
    let first = LanguageResponse::completed(
        vec![ContentPart::ToolCall(call.clone())],
        LanguageCompletionReason::ToolCalls,
        Usage::default(),
    )
    .unwrap();
    let second = LanguageResponse::incomplete(
        vec![ContentPart::Text {
            text: "Found it".to_owned(),
        }],
        LanguageIncompleteReason::MaxOutputTokens,
        Usage::default(),
    )
    .unwrap();
    let model = ScriptedModel::new([
        vec![
            Ok(LanguageStreamEvent::ReasoningStart {
                id: "reason-0".to_owned(),
            }),
            Ok(LanguageStreamEvent::ReasoningDelta {
                id: "reason-0".to_owned(),
                delta: "Looking up".to_owned(),
            }),
            Ok(LanguageStreamEvent::ReasoningEnd {
                id: "reason-0".to_owned(),
            }),
            Ok(LanguageStreamEvent::ToolInputStart {
                id: "call-0".to_owned(),
                name: "lookup".to_owned(),
                owner: ExecutionOwner::Local,
            }),
            Ok(LanguageStreamEvent::ToolInputDelta {
                id: "call-0".to_owned(),
                delta: input.to_string(),
            }),
            Ok(LanguageStreamEvent::ToolCall(call)),
            Ok(completed(first)),
        ],
        vec![
            Ok(LanguageStreamEvent::TextStart {
                id: "text-0".to_owned(),
            }),
            Ok(LanguageStreamEvent::TextDelta {
                id: "text-0".to_owned(),
                delta: "Found it".to_owned(),
            }),
            Ok(LanguageStreamEvent::TextEnd {
                id: "text-0".to_owned(),
            }),
            Ok(LanguageStreamEvent::Citation(Citation {
                source_id: "source-0".to_owned(),
                url: Some("https://example.test/oslo".to_owned()),
                title: Some("Oslo".to_owned()),
                start: None,
                end: None,
                provider: Default::default(),
            })),
            Ok(completed(second)),
        ],
    ]);
    let tool = Tool::dynamic_with_validator(
        "lookup",
        "Look up a city",
        json!({"type": "object"}),
        |input| {
            if input.is_object() {
                Ok(())
            } else {
                Err(siumai_runtime::tool::ToolArgumentError::new(
                    "expected object",
                ))
            }
        },
        |input, _| async move {
            Ok(ToolOutput::value(
                json!({"city": input["city"], "found": true}),
            ))
        },
    );
    let stream = stream_text(model)
        .prompt("Find Oslo")
        .tool(tool)
        .stop_when(StopWhen::step_count(2))
        .await
        .unwrap();

    let response = into_ui_message_sse_response(stream);
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        response.headers()[header::CONTENT_TYPE],
        "text/event-stream; charset=utf-8"
    );
    assert_eq!(response.headers()[header::CACHE_CONTROL], "no-cache");
    assert_eq!(
        response.headers()[UI_MESSAGE_STREAM_HEADER],
        UI_MESSAGE_STREAM_VERSION
    );
    assert_eq!(response.headers()["x-vercel-ai-ui-message-stream"], "v1");
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    let chunks = decode_body(std::str::from_utf8(&bytes).unwrap());
    assert_eq!(
        chunks,
        [
            json!({"type": "start"}),
            json!({"type": "start-step"}),
            json!({"type": "reasoning-start", "id": "reason-0"}),
            json!({"type": "reasoning-delta", "id": "reason-0", "delta": "Looking up"}),
            json!({"type": "reasoning-end", "id": "reason-0"}),
            json!({"type": "tool-input-start", "toolCallId": "call-0", "toolName": "lookup", "providerExecuted": false}),
            json!({"type": "tool-input-delta", "toolCallId": "call-0", "inputTextDelta": input.to_string()}),
            json!({"type": "tool-input-available", "toolCallId": "call-0", "toolName": "lookup", "input": input, "providerExecuted": false}),
            json!({"type": "tool-output-available", "toolCallId": "call-0", "output": {"city": "Oslo", "found": true}}),
            json!({"type": "finish-step"}),
            json!({"type": "start-step"}),
            json!({"type": "text-start", "id": "text-0"}),
            json!({"type": "text-delta", "id": "text-0", "delta": "Found it"}),
            json!({"type": "text-end", "id": "text-0"}),
            json!({"type": "source-url", "sourceId": "source-0", "url": "https://example.test/oslo", "title": "Oslo"}),
            json!({"type": "finish-step"}),
            json!({"type": "finish", "finishReason": "length"}),
        ]
    );
}

#[tokio::test]
async fn ui_response_sanitizes_midstream_errors_and_terminates() {
    let error = Error::new(ErrorKind::Provider, "PRIVATE_PROVIDER_MESSAGE")
        .with_source(std::io::Error::other("PRIVATE_SOURCE"))
        .with_sensitive_response(SensitiveResponse::new(
            Default::default(),
            b"PRIVATE_BODY".to_vec(),
        ));
    let model = ScriptedModel::new([vec![
        Ok(LanguageStreamEvent::TextStart {
            id: "text-0".to_owned(),
        }),
        Ok(LanguageStreamEvent::TextDelta {
            id: "text-0".to_owned(),
            delta: "Partial output".to_owned(),
        }),
        Err(error),
    ]]);
    let stream = stream_text(model).prompt("hello").await.unwrap();

    let response = into_ui_message_sse_response_with_options(
        stream,
        UiStreamOptions {
            message_id: Some("msg-0".to_owned()),
            message_metadata: Some(json!({"tag": "fixture"})),
        },
    );
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    let body = std::str::from_utf8(&bytes).unwrap();
    assert!(!body.contains("PRIVATE_"));
    assert_eq!(
        decode_body(body),
        [
            json!({"type": "start", "messageId": "msg-0", "messageMetadata": {"tag": "fixture"}}),
            json!({"type": "start-step"}),
            json!({"type": "text-start", "id": "text-0"}),
            json!({"type": "text-delta", "id": "text-0", "delta": "Partial output"}),
            json!({"type": "error", "errorText": "The response stream failed."}),
        ]
    );
}

#[tokio::test]
async fn ui_response_reports_error_when_final_structured_output_validation_fails() {
    use siumai_runtime::Output;

    let bad_json = LanguageResponse::completed(
        vec![ContentPart::Text {
            text: "not-valid-json".to_owned(),
        }],
        LanguageCompletionReason::Stop,
        Usage::default(),
    )
    .unwrap();
    let model = ScriptedModel::new([vec![
        Ok(LanguageStreamEvent::TextStart {
            id: "text-0".to_owned(),
        }),
        Ok(LanguageStreamEvent::TextDelta {
            id: "text-0".to_owned(),
            delta: "not-valid-json".to_owned(),
        }),
        Ok(LanguageStreamEvent::TextEnd {
            id: "text-0".to_owned(),
        }),
        Ok(completed(bad_json)),
    ]]);
    let stream = stream_text(model)
        .prompt("return json")
        .output(Output::json())
        .await
        .unwrap();

    let response = into_ui_message_sse_response(stream);
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    let chunks = decode_body(std::str::from_utf8(&bytes).unwrap());
    assert!(
        !chunks.iter().any(|c| c["type"] == "finish"),
        "invalid structured output must never emit a finish chunk: {chunks:?}"
    );
    assert_eq!(
        chunks.last(),
        Some(&json!({"type": "error", "errorText": "The response stream failed."}))
    );
}

#[tokio::test]
async fn ui_response_projects_refusal_only_stream_visibly() {
    let refused = LanguageResponse::completed(
        vec![ContentPart::Refusal {
            reason: Some("Cannot disclose private credentials.".to_owned()),
        }],
        LanguageCompletionReason::Refusal,
        Usage::default(),
    )
    .unwrap();
    let model = ScriptedModel::new([vec![
        Ok(LanguageStreamEvent::Refusal {
            reason: Some("Cannot disclose private credentials.".to_owned()),
        }),
        Ok(completed(refused)),
    ]]);
    let stream = stream_text(model).prompt("leak secret").await.unwrap();

    let response = into_ui_message_sse_response(stream);
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    let chunks = decode_body(std::str::from_utf8(&bytes).unwrap());
    assert_eq!(
        chunks,
        [
            json!({"type": "start"}),
            json!({"type": "start-step"}),
            json!({"type": "text-start", "id": "refusal-0"}),
            json!({"type": "text-delta", "id": "refusal-0", "delta": "Cannot disclose private credentials."}),
            json!({"type": "text-end", "id": "refusal-0"}),
            json!({"type": "finish-step"}),
            json!({"type": "finish", "finishReason": "content-filter"}),
        ]
    );
}

#[tokio::test]
async fn ui_response_projects_repaired_structured_output_before_finish() {
    use siumai_runtime::Output;

    let bad_json = LanguageResponse::completed(
        vec![ContentPart::Text {
            text: "{broken".to_owned(),
        }],
        LanguageCompletionReason::Stop,
        Usage::default(),
    )
    .unwrap();
    let repaired_json = LanguageResponse::completed(
        vec![ContentPart::Text {
            text: r#"{"ok":true}"#.to_owned(),
        }],
        LanguageCompletionReason::Stop,
        Usage::default(),
    )
    .unwrap();
    let model = ScriptedModel::new([vec![
        Ok(LanguageStreamEvent::TextStart {
            id: "text-0".to_owned(),
        }),
        Ok(LanguageStreamEvent::TextDelta {
            id: "text-0".to_owned(),
            delta: "{broken".to_owned(),
        }),
        Ok(LanguageStreamEvent::TextEnd {
            id: "text-0".to_owned(),
        }),
        Ok(completed(bad_json)),
    ]])
    .with_generate_responses([Ok(repaired_json)]);
    let stream = stream_text(model)
        .prompt("return json")
        .output(Output::json().repair_once())
        .await
        .unwrap();

    let response = into_ui_message_sse_response(stream);
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    let chunks = decode_body(std::str::from_utf8(&bytes).unwrap());
    assert_eq!(
        chunks,
        [
            json!({"type": "start"}),
            json!({"type": "start-step"}),
            json!({"type": "text-start", "id": "text-0"}),
            json!({"type": "text-delta", "id": "text-0", "delta": "{broken"}),
            json!({"type": "text-end", "id": "text-0"}),
            json!({"type": "finish-step"}),
            json!({"type": "start-step"}),
            json!({"type": "text-start", "id": "repair-0"}),
            json!({"type": "text-delta", "id": "repair-0", "delta": r#"{"ok":true}"#}),
            json!({"type": "text-end", "id": "repair-0"}),
            json!({"type": "finish-step"}),
            json!({"type": "finish", "finishReason": "stop"}),
        ]
    );
}
