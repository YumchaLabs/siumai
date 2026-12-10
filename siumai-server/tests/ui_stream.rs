#![cfg(all(feature = "ui-stream", feature = "axum"))]
#![deny(unsafe_code)]

use std::collections::VecDeque;
use std::sync::Mutex;

use async_trait::async_trait;
use axum::http::{StatusCode, header};
use futures::{StreamExt, stream};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use siumai_core::stream::established_stream;
use siumai_core::{
    CallOptions, Citation, ContentPart, Error, ErrorKind, ExecutionOwner, LanguageCallError,
    LanguageCompletionReason, LanguageIncompleteReason, LanguageModel, LanguageRequest,
    LanguageResponse, LanguageStream, LanguageStreamEvent, Model, ModelDescriptor, ModelFamily,
    ModelId, ProviderId, SensitiveResponse, StreamTerminal, ToolCall, ToolOutcome, ToolResult,
    Usage,
};
use siumai_runtime::{Agent, RunStream, StopWhen, Tool, ToolOutput, stream_text};
use siumai_server::{
    UI_MESSAGE_STREAM_DONE, UI_MESSAGE_STREAM_HEADER, UI_MESSAGE_STREAM_VERSION, UiMessageChunk,
    UiStreamOptions, into_run_ui_message_sse_response, into_ui_message_sse_response,
    into_ui_message_sse_response_with_options, project_run_stream_to_ui_chunks,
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

async fn run_chunks(run: RunStream) -> Vec<Value> {
    project_run_stream_to_ui_chunks(run, UiStreamOptions::default())
        .map(|chunk| serde_json::to_value(chunk).unwrap())
        .collect()
        .await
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
    use siumai_server::{UiMessage, extract_ui_approval_decisions};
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
    let model = ScriptedModel::new([
        vec![Ok(completed(terminal.clone()))],
        vec![Ok(completed(terminal))],
    ]);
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
    let approval_id = chunks[3]["approvalId"].as_str().unwrap();
    assert_ne!(approval_id, call.id());
    assert_eq!(
        chunks,
        [
            json!({"type":"start"}),
            json!({"type":"start-step"}),
            json!({"type":"tool-input-available", "toolCallId":"call-approval", "toolName":"lookup", "input":{"city":"Oslo"}, "providerExecuted":false}),
            json!({"type":"tool-approval-request", "approvalId":approval_id, "toolCallId":"call-approval"}),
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
    assert_eq!(decisions[0].approval_id, approval_id);
    assert_eq!(decisions[0].tool_call_id, call.id());
    assert!(decisions[0].approved);
    let second_run = run_chunks(agent.stream("Find Oslo again").await.unwrap()).await;
    assert_eq!(second_run[3]["toolCallId"], call.id());
    assert_ne!(second_run[3]["approvalId"].as_str().unwrap(), approval_id);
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
        ServerGateway, ServerTrustContext, TrustedApprovalDecider, UiMessage,
        convert_ui_messages_to_model_messages,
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
        if approved {
            assert!(!chunks.iter().any(|c| c["type"] == "tool-approval-request"));
            assert!(chunks.contains(&json!({"type":"tool-output-available", "toolCallId":"call-0", "output":{"found":true}})));
            assert!(
                chunks
                    .iter()
                    .any(|c| c["type"] == "text-delta" && c["delta"] == "Found it")
            );
        } else {
            let start = chunks
                .iter()
                .position(|chunk| chunk["type"] == "tool-input-available")
                .unwrap();
            let id = chunks[start + 1]["approvalId"].as_str().unwrap();
            assert_ne!(id, "call-0");
            assert_eq!(
                chunks[start + 1..start + 4],
                [
                    json!({"type":"tool-approval-request", "toolCallId":"call-0", "approvalId":id}),
                    json!({"type":"tool-approval-response", "approvalId":id, "approved":false}),
                    json!({"type":"tool-output-denied", "toolCallId":"call-0"}),
                ]
            );

            // Replay the Vercel reducer's state and approval transitions.
            let input = &chunks[start];
            let mut part = json!({"type":"tool-lookup", "toolCallId":input["toolCallId"], "input":input["input"], "state":"input-available"});
            for event in &chunks[start + 1..start + 4] {
                match event["type"].as_str().unwrap() {
                    "tool-approval-request" => {
                        assert_eq!(part["toolCallId"], event["toolCallId"]);
                        part["state"] = json!("approval-requested");
                        part["approval"] = json!({"id":event["approvalId"]});
                    }
                    "tool-approval-response" => {
                        assert_eq!(part["approval"]["id"], event["approvalId"]);
                        part["state"] = json!("approval-responded");
                        part["approval"]["approved"] = event["approved"].clone();
                    }
                    "tool-output-denied" => {
                        assert_eq!(part["toolCallId"], event["toolCallId"]);
                        part["state"] = json!("output-denied");
                    }
                    _ => unreachable!(),
                }
            }
            assert_eq!(part["approval"], json!({"id":id,"approved":false}));
            let message: UiMessage =
                serde_json::from_value(json!({"id":"a", "role":"assistant", "parts":[part]}))
                    .unwrap();
            let model = convert_ui_messages_to_model_messages(&[message]).unwrap();
            assert!(
                matches!(model[1].content()[0].content(), ContentPart::ToolResult(result)
                if result.outcome == ToolOutcome::Denied { reason: "Tool execution was denied.".into() })
            );
        }
        assert_eq!(chunks.last().unwrap()["type"], "finish");
    }
}

#[tokio::test]
async fn run_tool_input_limits_apply_before_chunks_are_published() {
    const PER_CALL: usize = siumai_core::DEFAULT_TOOL_INPUT_BYTE_LIMIT;
    let start = |id: String| {
        Ok(LanguageStreamEvent::ToolInputStart {
            id,
            name: "lookup".into(),
            owner: ExecutionOwner::Local,
        })
    };
    let delta = |id: &str, text: String| {
        Ok(LanguageStreamEvent::ToolInputDelta {
            id: id.into(),
            delta: text,
        })
    };
    let count_events: Vec<_> = (0..257)
        .map(|index| start(format!("call-{index}")))
        .collect();
    let mut byte_events = vec![delta("orphan", "PRIVATE_ORPHAN".into())];
    for id in ["a", "b"] {
        byte_events.extend([
            start(id.into()),
            delta(id, "a".repeat(PER_CALL / 2)),
            delta(id, "b".repeat(PER_CALL / 2)),
        ]);
    }
    byte_events.extend([
        start("overflow".into()),
        delta("overflow", "PRIVATE_OVERFLOW".into()),
    ]);
    let escape_events = vec![
        start("escaped".into()),
        delta("escaped", "\0".repeat(PER_CALL / 4)),
    ];
    for (events, starts, deltas) in [
        (count_events, 256, 0),
        (byte_events, 3, 4),
        (escape_events, 1, 0),
    ] {
        let agent = Agent::builder(ScriptedModel::new([events]))
            .build()
            .unwrap();
        let mut chunks = project_run_stream_to_ui_chunks(
            agent.stream("Check inputs").await.unwrap(),
            UiStreamOptions::default(),
        );
        let mut start_count = 0;
        let mut delta_count = 0;
        let mut errors = 0;
        while let Some(chunk) = chunks.next().await {
            match chunk {
                UiMessageChunk::ToolInputStart { .. } => start_count += 1,
                UiMessageChunk::ToolInputDelta {
                    input_text_delta, ..
                } => {
                    assert!(!input_text_delta.contains("PRIVATE_"));
                    delta_count += 1;
                }
                UiMessageChunk::Error { error_text } => {
                    assert_eq!(error_text, "The response stream failed.");
                    errors += 1;
                    assert!(chunks.next().await.is_none());
                }
                UiMessageChunk::Start { .. } | UiMessageChunk::StartStep => {}
                other => panic!("unexpected UI chunk {other:?}"),
            }
        }
        assert_eq!((start_count, delta_count, errors), (starts, deltas, 1));
    }
}

#[tokio::test]
async fn run_reconciles_terminal_display_parts_individually_and_in_response_order() {
    let citation = |id: &str| Citation {
        source_id: id.to_owned(),
        title: None,
        url: Some(format!("https://example.test/{id}")),
        start: None,
        end: None,
        provider: Default::default(),
    };
    let response = LanguageResponse::completed(
        vec![
            ContentPart::text("streamed"),
            ContentPart::Citation(citation("already-streamed")),
            ContentPart::Reasoning {
                text: "terminal reasoning".into(),
            },
            ContentPart::text("terminal text"),
            ContentPart::Refusal {
                reason: Some("streamed refusal".into()),
            },
            ContentPart::Refusal {
                reason: Some("terminal refusal".into()),
            },
            ContentPart::Citation(citation("from-terminal")),
            ContentPart::text("terminal text"),
        ],
        LanguageCompletionReason::Stop,
        Usage::default(),
    )
    .unwrap();
    let events = vec![
        Ok(LanguageStreamEvent::TextStart { id: "t".into() }),
        Ok(LanguageStreamEvent::TextDelta {
            id: "t".into(),
            delta: "stream".into(),
        }),
        Ok(LanguageStreamEvent::TextDelta {
            id: "t".into(),
            delta: "ed".into(),
        }),
        Ok(LanguageStreamEvent::TextEnd { id: "t".into() }),
        Ok(LanguageStreamEvent::Citation(citation("already-streamed"))),
        Ok(LanguageStreamEvent::Refusal {
            reason: Some("streamed ".into()),
        }),
        Ok(LanguageStreamEvent::Refusal {
            reason: Some("refusal".into()),
        }),
        Ok(completed(response)),
    ];
    let agent = Agent::builder(ScriptedModel::new([events]))
        .build()
        .unwrap();
    let chunks = run_chunks(agent.stream("Check ordering").await.unwrap()).await;
    let fragments: Vec<_> = chunks
        .iter()
        .filter_map(|chunk| match chunk["type"].as_str()? {
            "text-delta" | "reasoning-delta" => chunk["delta"].as_str(),
            "source-url" => chunk["sourceId"].as_str(),
            _ => None,
        })
        .collect();
    assert_eq!(
        fragments,
        [
            "stream",
            "ed",
            "already-streamed",
            "streamed ",
            "refusal",
            "terminal reasoning",
            "terminal text",
            "terminal refusal",
            "from-terminal",
            "terminal text"
        ]
    );
    assert_eq!(chunks.last().unwrap()["type"], "finish");
}

#[tokio::test]
async fn run_orders_terminal_text_before_prepared_tool_and_scopes_reused_calls_per_step() {
    let call = ToolCall::local("reused", "lookup", json!({})).unwrap();
    let first = LanguageResponse::completed(
        vec![
            ContentPart::text("first terminal text"),
            ContentPart::ToolCall(call.clone()),
        ],
        LanguageCompletionReason::ToolCalls,
        Usage::default(),
    )
    .unwrap();
    let second = LanguageResponse::completed(
        vec![
            ContentPart::text("second terminal text"),
            ContentPart::ToolCall(call),
        ],
        LanguageCompletionReason::ToolCalls,
        Usage::default(),
    )
    .unwrap();
    let last = LanguageResponse::completed(
        vec![ContentPart::text("done")],
        LanguageCompletionReason::Stop,
        Usage::default(),
    )
    .unwrap();
    let model = ScriptedModel::new([
        vec![
            Ok(LanguageStreamEvent::ToolResult(ToolResult {
                call_id: "reused".into(),
                name: "lookup".into(),
                outcome: ToolOutcome::Success {
                    value: json!("provisional result"),
                },
            })),
            Ok(completed(first)),
        ],
        vec![Ok(completed(second))],
        vec![Ok(completed(last))],
    ]);
    let tool = Tool::dynamic_with_validator(
        "lookup",
        "Find data",
        json!({"type":"object"}),
        |_| Ok(()),
        |_, _| async { Ok(ToolOutput::value(json!("result"))) },
    );
    let agent = Agent::builder(model).tool(tool).build().unwrap();
    let chunks = run_chunks(agent.stream("Check ordering").await.unwrap()).await;
    let visible: Vec<_> = chunks
        .iter()
        .filter_map(|chunk| match chunk["type"].as_str()? {
            "text-delta" => chunk["delta"].as_str(),
            "tool-input-available" => chunk["toolCallId"].as_str(),
            "tool-output-available" => chunk["output"].as_str(),
            _ => None,
        })
        .collect();
    assert_eq!(
        visible,
        [
            "first terminal text",
            "reused",
            "result",
            "second terminal text",
            "reused",
            "result",
            "done"
        ]
    );
    assert_eq!(chunks.last().unwrap()["type"], "finish");
}

#[tokio::test]
async fn run_pairs_early_and_terminal_only_results_after_input_publication() {
    let call = |id: &str| ToolCall::local(id, "lookup", json!({})).unwrap();
    let result = |id: &str, value: &str| ToolResult {
        call_id: id.into(),
        name: "lookup".into(),
        outcome: ToolOutcome::Success {
            value: json!(value),
        },
    };
    let response = LanguageResponse::incomplete(
        vec![
            ContentPart::ToolResult(result("terminal", "terminal-result")),
            ContentPart::ToolCall(call("early")),
            ContentPart::ToolCall(call("terminal")),
        ],
        LanguageIncompleteReason::MaxOutputTokens,
        Usage::default(),
    )
    .unwrap();
    let events = vec![
        Ok(LanguageStreamEvent::ToolResult(result("early", "stale"))),
        Ok(LanguageStreamEvent::ToolResult(result(
            "early",
            "early-result",
        ))),
        Ok(LanguageStreamEvent::ToolResult(result(
            "terminal",
            "replaced-by-terminal",
        ))),
        Ok(completed(response)),
    ];
    let agent = Agent::builder(ScriptedModel::new([events]))
        .build()
        .unwrap();
    let chunks = run_chunks(agent.stream("Check results").await.unwrap()).await;
    assert_eq!(
        chunks[2..6],
        [
            json!({"type":"tool-input-available", "toolCallId":"early", "toolName":"lookup", "input":{}, "providerExecuted":false}),
            json!({"type":"tool-output-available", "toolCallId":"early", "output":"early-result"}),
            json!({"type":"tool-input-available", "toolCallId":"terminal", "toolName":"lookup", "input":{}, "providerExecuted":false}),
            json!({"type":"tool-output-available", "toolCallId":"terminal", "output":"terminal-result"}),
        ]
    );
    assert_eq!(chunks.len(), 8);
}

#[tokio::test]
async fn cancelled_run_projects_one_abort_without_private_reason() {
    let events = vec![
        Ok(LanguageStreamEvent::TextStart { id: "t".into() }),
        Ok(LanguageStreamEvent::TextDelta {
            id: "t".into(),
            delta: "Visible".into(),
        }),
        Ok(LanguageStreamEvent::Terminal(StreamTerminal::Cancelled {
            reason: "PRIVATE_CANCEL_REASON".into(),
            partial: None,
        })),
    ];
    let agent = Agent::builder(ScriptedModel::new([events]))
        .build()
        .unwrap();
    let http = into_run_ui_message_sse_response(
        agent.stream("Check cancellation").await.unwrap(),
        UiStreamOptions::default(),
    );
    let bytes = http.into_body().collect().await.unwrap().to_bytes();
    let body = std::str::from_utf8(&bytes).unwrap();
    assert!(!body.contains("PRIVATE_CANCEL_REASON"));
    assert_eq!(
        decode_body(body),
        [
            json!({"type":"start"}),
            json!({"type":"start-step"}),
            json!({"type":"text-start", "id":"t"}),
            json!({"type":"text-delta", "id":"t", "delta":"Visible"}),
            json!({"type":"abort"})
        ]
    );
}

#[tokio::test]
async fn stream_text_ui_projection_flushes_final_response_only_text_and_tool_calls() {
    let call = ToolCall::local("call-final-only", "lookup", json!({"city":"Oslo"})).unwrap();
    let step_one = LanguageResponse::completed(
        vec![ContentPart::ToolCall(call.clone())],
        LanguageCompletionReason::ToolCalls,
        Usage::default(),
    )
    .unwrap();
    let step_two = LanguageResponse::completed(
        vec![ContentPart::text("Final response only answer")],
        LanguageCompletionReason::Stop,
        Usage::default(),
    )
    .unwrap();

    // Neither step emits incremental text or tool-call deltas before Terminal::Completed.
    let model = ScriptedModel::new([vec![Ok(completed(step_one))], vec![Ok(completed(step_two))]]);
    let tool = Tool::dynamic_with_validator(
        "lookup",
        "Look up a city",
        json!({"type":"object"}),
        |_| Ok(()),
        |_, _| async { Ok(ToolOutput::value(json!({"found":true}))) },
    );

    let stream = stream_text(model)
        .prompt("Find Oslo")
        .tool(tool)
        .await
        .unwrap();
    let http = into_ui_message_sse_response(stream);
    let bytes = http.into_body().collect().await.unwrap().to_bytes();
    let chunks = decode_body(std::str::from_utf8(&bytes).unwrap());

    assert_eq!(
        chunks,
        [
            json!({"type":"start"}),
            json!({"type":"start-step"}),
            json!({
                "type":"tool-input-available",
                "toolCallId":"call-final-only",
                "toolName":"lookup",
                "input":{"city":"Oslo"},
                "providerExecuted":false
            }),
            json!({
                "type":"tool-output-available",
                "toolCallId":"call-final-only",
                "output":{"found":true}
            }),
            json!({"type":"finish-step"}),
            json!({"type":"start-step"}),
            json!({"type":"text-start", "id":"step-1-part-0"}),
            json!({"type":"text-delta", "id":"step-1-part-0", "delta":"Final response only answer"}),
            json!({"type":"text-end", "id":"step-1-part-0"}),
            json!({"type":"finish-step"}),
            json!({"type":"finish", "finishReason":"stop"}),
        ]
    );
}
