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

#[tokio::test]
async fn agent_run_suspends_into_ui_tool_approval_request_and_finishes_step() {
    use siumai_runtime::Agent;
    use siumai_server::{
        UiMessage, extract_ui_approval_decisions, into_run_ui_message_sse_response,
    };
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    let call = ToolCall::local("call-approval", "lookup", json!({"city":"Oslo"})).unwrap();
    let terminal = LanguageResponse::completed(
        vec![ContentPart::ToolCall(call.clone())],
        LanguageCompletionReason::ToolCalls,
        Usage::default(),
    )
    .unwrap();
    // The runtime receives a terminal-only tool call, and the projector must
    // publish the input before its approval request.
    let model = ScriptedModel::new([vec![Ok(completed(terminal))]]);
    let invocations = Arc::new(AtomicUsize::new(0));
    let tool_invocations = invocations.clone();
    let tool = Tool::dynamic_with_validator(
        "lookup",
        "Look up a city",
        json!({"type":"object"}),
        |_| Ok(()),
        move |_, _| {
            let invocations = tool_invocations.clone();
            async move {
                invocations.fetch_add(1, Ordering::SeqCst);
                Ok(ToolOutput::value(json!({"found":true})))
            }
        },
    )
    .needs_approval();
    let agent = Agent::builder(model).tool(tool).build().unwrap();
    let stream = agent.stream("Find Oslo").await.unwrap();
    let http = into_run_ui_message_sse_response(stream, UiStreamOptions::default());
    assert_eq!(http.status(), StatusCode::OK);
    assert_eq!(http.headers()[UI_MESSAGE_STREAM_HEADER], "v1");
    let body = http.into_body().collect().await.unwrap().to_bytes();
    let chunks = decode_body(std::str::from_utf8(&body).unwrap());
    assert_eq!(
        chunks,
        [
            json!({"type":"start"}),
            json!({"type":"start-step"}),
            json!({"type":"tool-input-available", "toolCallId":"call-approval", "toolName":"lookup", "input":{"city":"Oslo"}, "providerExecuted":false}),
            json!({"type":"tool-approval-request", "approvalId":"call-approval", "toolCallId":"call-approval"}),
            json!({"type":"finish-step"}),
            json!({"type":"finish", "finishReason":"tool-calls"}),
        ]
    );
    assert_eq!(invocations.load(Ordering::SeqCst), 0);
    let submitted: Vec<UiMessage> = serde_json::from_value(json!([{
        "id":"assistant-approval", "role":"assistant", "parts":[{
            "type":"tool-lookup", "toolCallId":chunks[3]["toolCallId"], "state":"approval-responded",
            "input":chunks[2]["input"], "approval":{"id":chunks[3]["approvalId"], "approved":true},
        }]
    }])).unwrap();
    let decisions = extract_ui_approval_decisions(&submitted).unwrap();
    assert_eq!(decisions.len(), 1);
    assert_eq!(decisions[0].approval_id, call.id());
    assert!(decisions[0].approved);
    assert_eq!(invocations.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn trusted_gateway_projects_approved_and_denied_tool_outcomes() {
    use siumai_core::{Message, RouteId};
    use siumai_runtime::tool::{
        ApprovalDecision, ApprovalDecisionFuture, ApprovalPolicyFingerprint, ApprovalRequest,
        ToolSetBuilder,
    };
    use siumai_runtime::{IntoTool, approval::TrustIdentity};
    use siumai_server::{
        ServerGateway, ServerTrustContext, TrustedApprovalDecider, into_run_ui_message_sse_response,
    };
    use std::sync::Arc;

    struct HostApproval {
        approved: bool,
        fingerprint: ApprovalPolicyFingerprint,
    }
    impl TrustedApprovalDecider for HostApproval {
        fn decide<'a>(
            &'a self,
            trust: &'a ServerTrustContext,
            request: &'a ApprovalRequest,
        ) -> ApprovalDecisionFuture<'a> {
            Box::pin(async move {
                assert_eq!(trust.identity().subject(), "fixture-user");
                assert_eq!(request.call().arguments(), &json!({"city":"Oslo"}));
                if self.approved {
                    Ok(ApprovalDecision::Approve)
                } else {
                    ApprovalDecision::deny("PRIVATE_HOST_REASON")
                }
            })
        }
        fn fingerprint(&self) -> &ApprovalPolicyFingerprint {
            &self.fingerprint
        }
    }

    for approved in [true, false] {
        let call = ToolCall::local("call-0", "lookup", json!({"city":"Oslo"})).unwrap();
        let first = LanguageResponse::completed(
            vec![ContentPart::ToolCall(call.clone())],
            LanguageCompletionReason::ToolCalls,
            Usage::default(),
        )
        .unwrap();
        let second = LanguageResponse::completed(
            vec![ContentPart::text("Found it")],
            LanguageCompletionReason::Stop,
            Usage::default(),
        )
        .unwrap();
        let model = ScriptedModel::new([
            vec![
                Ok(LanguageStreamEvent::ToolInputStart {
                    id: call.id().into(),
                    name: call.name().into(),
                    owner: ExecutionOwner::Local,
                }),
                Ok(LanguageStreamEvent::ToolCall(call)),
                Ok(completed(first)),
            ],
            vec![Ok(completed(second))],
        ]);
        let tool = Tool::dynamic_with_validator(
            "lookup",
            "Look up a city",
            json!({"type":"object"}),
            |_| Ok(()),
            |_, _| async { Ok(ToolOutput::value(json!({"found":true}))) },
        )
        .needs_approval();
        let tools = ToolSetBuilder::default()
            .with_binding(tool.into_tool().unwrap())
            .unwrap()
            .build();
        let route = RouteId::new("fixture-route").unwrap();
        let trust = ServerTrustContext::new(
            TrustIdentity::new("issuer", "audience", "fixture-user", "tenant").unwrap(),
            route.clone(),
        );
        let gateway = ServerGateway::new(Arc::new(model)).enable_local_tools(
            route,
            tools,
            Arc::new(HostApproval {
                approved,
                fingerprint: ApprovalPolicyFingerprint::new("fixture-approval").unwrap(),
            }),
        );
        let stream = gateway
            .run_stream(
                &trust,
                LanguageRequest::new(vec![Message::user("Find Oslo")]),
                CallOptions::default(),
            )
            .await
            .unwrap();
        let http = into_run_ui_message_sse_response(stream, UiStreamOptions::default());
        let body = http.into_body().collect().await.unwrap().to_bytes();
        let body = std::str::from_utf8(&body).unwrap();
        assert!(!body.contains("PRIVATE_HOST_REASON"));
        let chunks = decode_body(body);
        assert_eq!(
            chunks
                .iter()
                .filter(|c| c["type"] == "tool-input-available")
                .count(),
            1
        );
        assert!(!chunks.iter().any(|c| c["type"] == "tool-approval-request"));
        if approved {
            assert!(chunks.contains(&json!({"type":"tool-output-available", "toolCallId":"call-0", "output":{"found":true}})));
            assert!(
                chunks
                    .iter()
                    .any(|c| c["type"] == "text-delta" && c["delta"] == "Found it")
            );
        } else {
            assert!(chunks.contains(&json!({"type":"tool-output-denied", "toolCallId":"call-0"})));
        }
        assert_eq!(chunks.last().unwrap()["type"], "finish");
    }
}
