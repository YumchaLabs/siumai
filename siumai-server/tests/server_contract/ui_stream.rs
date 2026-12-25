use std::sync::Arc;
use std::time::Duration;

use axum::http::{StatusCode, header};
use futures::StreamExt;
use http_body_util::BodyExt;
use serde_json::{Value, json};
use siumai_core::testing::MockLanguageModel;
use siumai_core::{
    CallOptions, Citation, ContentPart, Error, ErrorKind, ExecutionOwner, LanguageCompletionReason,
    LanguageIncompleteReason, LanguageRequest, LanguageResponse, LanguageStreamEvent,
    SensitiveResponse, StreamTerminal, ToolCall, ToolOutcome, ToolResult, Usage,
};
use siumai_runtime::{Agent, RunOutcome, RunStream, Tool, ToolOutput, stream_text};
use siumai_server::{
    UI_MESSAGE_STREAM_DONE, UI_MESSAGE_STREAM_HEADER, UI_MESSAGE_STREAM_VERSION, UiMessageChunk,
    UiStreamOptions, into_ui_message_sse_response, into_ui_message_sse_response_with_options,
    project_run_stream_to_ui_chunks,
};

fn scripted_model(
    steps: impl IntoIterator<Item = Vec<Result<LanguageStreamEvent, Error>>>,
) -> MockLanguageModel {
    steps.into_iter().fold(
        MockLanguageModel::new()
            .with_provider_id("fixture")
            .with_model_id("fixture-model")
            .stream_only()
            .with_handler(|_, _| panic!("missing scripted UI stream step")),
        MockLanguageModel::with_stream_events,
    )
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
        .map(decode_chunk)
        .collect()
}

fn decode_chunk(frame: &str) -> Value {
    serde_json::from_str(frame.strip_prefix("data: ").expect("SSE data field")).unwrap()
}

async fn run_chunks<T: Send>(run: impl std::borrow::BorrowMut<RunStream<T>> + Send) -> Vec<Value> {
    project_run_stream_to_ui_chunks(run, UiStreamOptions::default())
        .map(|chunk| serde_json::to_value(chunk).unwrap())
        .collect()
        .await
}

#[tokio::test]
async fn ui_response_streams_two_steps_with_live_tool_progress_and_text() {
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
    let model = scripted_model([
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
    let release_tool = Arc::new(tokio::sync::Notify::new());
    let tool_release = release_tool.clone();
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
        move |input, context| {
            let release = tool_release.clone();
            async move {
                context.report_progress(json!({"state":"looking up"}));
                release.notified().await;
                Ok(ToolOutput::value(
                    json!({"city": input["city"], "found": true}),
                ))
            }
        },
    );
    let stream = stream_text(model.clone())
        .prompt("Find Oslo")
        .tool(tool)
        .max_steps(2)
        .await
        .unwrap();

    let response = into_ui_message_sse_response(stream);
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
    assert_eq!(
        response.headers()[UI_MESSAGE_STREAM_HEADER],
        UI_MESSAGE_STREAM_VERSION
    );
    assert_eq!(response.headers()["x-vercel-ai-ui-message-stream"], "v1");
    let mut body = response.into_body();
    let mut bytes = Vec::new();
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let frame = body.frame().await.unwrap().unwrap().into_data().unwrap();
            let chunk = decode_chunk(std::str::from_utf8(&frame).unwrap());
            bytes.extend_from_slice(&frame);
            if chunk["type"] == "tool-output-available" {
                assert_eq!(chunk["preliminary"], true);
                break;
            }
        }
    })
    .await
    .expect("progress is visible before the blocked tool returns");
    release_tool.notify_one();
    bytes.extend_from_slice(&body.collect().await.unwrap().to_bytes());
    assert_eq!(model.call_count(), 2);
    assert!(model.recorded_calls().iter().all(|call| call.is_stream));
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
            json!({"type": "tool-output-available", "toolCallId": "call-0", "output": {"state": "looking up"}, "preliminary": true}),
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
    let model = scripted_model([vec![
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
            ..UiStreamOptions::default()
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
    let model = scripted_model([vec![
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
        !chunks
            .iter()
            .any(|c| matches!(c["type"].as_str(), Some("finish" | "text-delta"))),
        "invalid structured output must never emit canonical text or a finish chunk: {chunks:?}"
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
    let model = scripted_model([vec![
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
            json!({"type": "text-start", "id": "step-0-refusal-0"}),
            json!({"type": "text-delta", "id": "step-0-refusal-0", "delta": "Cannot disclose private credentials."}),
            json!({"type": "text-end", "id": "step-0-refusal-0"}),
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
            text: r#"{"ok":false,broken"#.to_owned(),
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
    let streamed_step = |id: &str, text: &str, response| {
        vec![
            Ok(LanguageStreamEvent::TextStart { id: id.to_owned() }),
            Ok(LanguageStreamEvent::TextDelta {
                id: id.to_owned(),
                delta: text.to_owned(),
            }),
            Ok(LanguageStreamEvent::TextEnd { id: id.to_owned() }),
            Ok(completed(response)),
        ]
    };
    let model = scripted_model([
        streamed_step("candidate", r#"{"ok":false,broken"#, bad_json),
        streamed_step("repair", r#"{"ok":true}"#, repaired_json),
    ]);
    let stream = stream_text(model)
        .prompt("return json")
        .output(Output::json().repair_once().with_provisional_preview(true))
        .await
        .unwrap();

    let response = into_ui_message_sse_response(stream);
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    let chunks = decode_body(std::str::from_utf8(&bytes).unwrap());
    let text: Vec<_> = chunks
        .iter()
        .filter(|chunk| chunk["type"] == "text-delta")
        .collect();
    assert_eq!(
        text,
        [&json!({"type":"text-delta","id":"step-1-output","delta":r#"{"ok":true}"#})]
    );
    assert!(
        !chunks
            .iter()
            .any(|chunk| chunk["id"] == "candidate" || chunk["id"] == "repair")
    );
    assert!(
        chunks
            .iter()
            .any(|chunk| chunk["type"] == "data-provisional-output"
                && chunk["data"] == json!({"attempt":0,"value":{"ok":false}})
                && chunk["transient"] == true)
    );
    assert!(
        chunks
            .iter()
            .any(|chunk| chunk["type"] == "data-repair-started"
                && chunk["data"]["attempt"] == 1
                && chunk["transient"] == true)
    );
    let kinds: Vec<_> = chunks
        .iter()
        .filter_map(|chunk| {
            let kind = chunk["type"].as_str().unwrap();
            (kind != "data-provisional-output").then_some(kind)
        })
        .collect();
    assert_eq!(
        kinds,
        [
            "start",
            "start-step",
            "finish-step",
            "data-repair-started",
            "start-step",
            "text-start",
            "text-delta",
            "text-end",
            "finish-step",
            "finish"
        ]
    );
    assert_eq!(chunks.last().unwrap()["finishReason"], "stop");
}

#[tokio::test]
async fn agent_run_suspends_and_resumes_through_the_same_ui_projection() {
    use siumai_runtime::tool::ApprovalDecision;
    use siumai_server::{UiMessage, extract_ui_approval_decisions};
    use std::sync::atomic::{AtomicUsize, Ordering};

    let call = ToolCall::local("call-approval", "lookup", json!({"city":"Oslo"})).unwrap();
    let terminal = LanguageResponse::completed(
        vec![ContentPart::ToolCall(call.clone())],
        LanguageCompletionReason::ToolCalls,
        Usage::default(),
    )
    .unwrap();
    let resumed = LanguageResponse::completed(
        vec![ContentPart::text("Found Oslo")],
        LanguageCompletionReason::Stop,
        Usage::default(),
    )
    .unwrap();
    // The runtime receives a terminal-only tool call, and the projector must
    // publish the input before its approval request.
    let model = scripted_model([
        vec![Ok(completed(terminal.clone()))],
        vec![Ok(completed(resumed))],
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
    let mut stream = agent.stream("Find Oslo").await.unwrap();
    let chunks = run_chunks(&mut stream).await;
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

    let RunOutcome::Suspended(suspension) = stream.finish().await.unwrap() else {
        panic!("expected a pending approval");
    };
    let pending = &suspension.pending_requests()[0];
    assert_eq!(pending.call_id(), decisions[0].tool_call_id);
    assert_eq!(pending.call().arguments(), call.arguments());
    let continuation = suspension
        .resume_stream([(
            decisions[0].tool_call_id.as_str(),
            ApprovalDecision::Approve,
        )])
        .unwrap();
    let response = into_ui_message_sse_response_with_options(
        continuation,
        UiStreamOptions {
            message_id: Some(submitted[0].id.clone()),
            ..UiStreamOptions::default()
        },
    );
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    let resumed_chunks = decode_body(std::str::from_utf8(&bytes).unwrap());
    assert_eq!(
        resumed_chunks[0],
        json!({"type":"start","messageId":"assistant-approval"})
    );
    assert_eq!(
        resumed_chunks[1],
        json!({"type":"tool-output-available","toolCallId":"call-approval","output":{"found":true}})
    );
    assert!(
        resumed_chunks
            .iter()
            .any(|chunk| chunk["type"] == "text-delta" && chunk["delta"] == "Found Oslo")
    );
    assert!(!resumed_chunks.iter().any(|chunk| matches!(
        chunk["type"].as_str(),
        Some("tool-input-available" | "tool-approval-request")
    )));
    assert_eq!(
        resumed_chunks.last().unwrap(),
        &json!({"type":"finish","finishReason":"stop"})
    );
    assert_eq!(invocations.load(Ordering::SeqCst), 1);

    let second_run = run_chunks(agent.stream("Find Oslo again").await.unwrap()).await;
    assert_eq!(second_run[3]["toolCallId"], call.id());
    assert_ne!(second_run[3]["approvalId"].as_str().unwrap(), approval_id);
    assert_eq!(invocations.load(Ordering::SeqCst), 1);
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
        let model = scripted_model([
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
        let http = into_ui_message_sse_response(stream);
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
            assert!(
                chunks
                    .iter()
                    .any(|c| c["type"] == "tool-approval-response" && c["approved"] == true)
            );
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
        let agent = Agent::builder(scripted_model([events])).build().unwrap();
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
    let agent = Agent::builder(scripted_model([events])).build().unwrap();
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
async fn run_orders_terminal_text_before_prepared_tools_in_each_step() {
    let call = ToolCall::local("call-first", "lookup", json!({})).unwrap();
    let first = LanguageResponse::completed(
        vec![
            ContentPart::text("first terminal text"),
            ContentPart::ToolCall(call),
        ],
        LanguageCompletionReason::ToolCalls,
        Usage::default(),
    )
    .unwrap();
    let second = LanguageResponse::completed(
        vec![
            ContentPart::text("second terminal text"),
            ContentPart::ToolCall(ToolCall::local("call-second", "lookup", json!({})).unwrap()),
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
    let model = scripted_model([
        vec![
            Ok(LanguageStreamEvent::ToolResult(ToolResult {
                call_id: "call-first".into(),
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
            "call-first",
            "result",
            "second terminal text",
            "call-second",
            "result",
            "done"
        ]
    );
    assert_eq!(chunks.last().unwrap()["type"], "finish");
}

#[tokio::test]
async fn incomplete_run_does_not_publish_model_results_for_unexecuted_local_calls() {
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
    let agent = Agent::builder(scripted_model([events])).build().unwrap();
    let chunks = run_chunks(agent.stream("Check results").await.unwrap()).await;
    assert_eq!(
        chunks,
        [
            json!({"type":"start"}),
            json!({"type":"start-step"}),
            json!({"type":"tool-input-available", "toolCallId":"early", "toolName":"lookup", "input":{}, "providerExecuted":false}),
            json!({"type":"tool-input-available", "toolCallId":"terminal", "toolName":"lookup", "input":{}, "providerExecuted":false}),
            json!({"type":"finish-step"}),
            json!({"type":"finish", "finishReason":"length"}),
        ]
    );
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
    let agent = Agent::builder(scripted_model([events])).build().unwrap();
    let http = into_ui_message_sse_response(agent.stream("Check cancellation").await.unwrap());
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
    let model = scripted_model([vec![Ok(completed(step_one))], vec![Ok(completed(step_two))]]);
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
            json!({"type":"text-start", "id":"step-1-text"}),
            json!({"type":"text-delta", "id":"step-1-text", "delta":"Final response only answer"}),
            json!({"type":"text-end", "id":"step-1-text"}),
            json!({"type":"finish-step"}),
            json!({"type":"finish", "finishReason":"stop"}),
        ]
    );
}

#[tokio::test]
async fn prefix_streamed_text_reconciles_identically_across_text_stream_ui_and_finish() {
    let make_model = || {
        let terminal = LanguageResponse::completed(
            vec![ContentPart::text("Hello world")],
            LanguageCompletionReason::Stop,
            Usage::default(),
        )
        .unwrap();
        scripted_model([vec![
            Ok(LanguageStreamEvent::TextStart { id: "t1".into() }),
            Ok(LanguageStreamEvent::TextDelta {
                id: "t1".into(),
                delta: "Hello".into(),
            }),
            Ok(LanguageStreamEvent::TextEnd { id: "t1".into() }),
            Ok(completed(terminal)),
        ]])
    };

    // Verify text_stream() and finish() agree
    let mut run_stream = stream_text(make_model()).prompt("hi").await.unwrap();
    let mut streamed = String::new();
    {
        let texts = run_stream.text_stream();
        futures::pin_mut!(texts);
        while let Some(chunk) = texts.next().await {
            streamed.push_str(&chunk.unwrap());
        }
    }
    let finished = run_stream.finish().await.unwrap().into_completed().unwrap();
    assert_eq!(streamed, "Hello world");
    assert_eq!(finished.text, "Hello world");

    // Verify UI SSE stream yields exact "Hello world" without duplicating "Hello"
    let ui_stream = stream_text(make_model()).prompt("hi").await.unwrap();
    let http = into_ui_message_sse_response(ui_stream);
    let bytes = http.into_body().collect().await.unwrap().to_bytes();
    let chunks = decode_body(std::str::from_utf8(&bytes).unwrap());
    let ui_text: String = chunks
        .iter()
        .filter(|chunk| chunk["type"] == "text-delta")
        .map(|chunk| chunk["delta"].as_str().unwrap())
        .collect();
    assert_eq!(ui_text, "Hello world");
}

#[tokio::test]
async fn terminal_citation_without_url_emits_source_document_and_omits_provider_metadata() {
    use siumai_core::Citation;

    let mut provider = std::collections::BTreeMap::new();
    provider.insert("blob".to_owned(), json!("p".repeat(8192)));
    let no_url = Citation {
        source_id: "src-1".to_owned(),
        url: None,
        title: Some("Untitled".to_owned()),
        start: Some(0),
        end: Some(2),
        provider,
    };
    let terminal = LanguageResponse::completed(
        vec![ContentPart::text("ok"), ContentPart::Citation(no_url)],
        LanguageCompletionReason::Stop,
        Usage::default(),
    )
    .unwrap();
    let model = scripted_model([vec![Ok(completed(terminal))]]);
    let stream = stream_text(model).prompt("cite").await.unwrap();
    let limits = siumai_server::GatewayLimits::new(
        siumai_server::MIN_SERVER_RESPONSE_LIMIT_BYTES,
        siumai_server::MIN_SERVER_RESPONSE_LIMIT_BYTES,
        siumai_server::MIN_SERVER_RESPONSE_LIMIT_BYTES,
        siumai_server::MIN_SERVER_RESPONSE_LIMIT_BYTES,
    )
    .unwrap();
    let http = siumai_server::into_ui_message_sse_response_with_options(
        stream,
        siumai_server::UiStreamOptions {
            limits,
            ..siumai_server::UiStreamOptions::default()
        },
    );
    let bytes = http.into_body().collect().await.unwrap().to_bytes();
    let body = std::str::from_utf8(&bytes).unwrap();
    assert!(!body.contains("blob"));
    let chunks = decode_body(body);
    assert!(!chunks.iter().any(|chunk| chunk["type"] == "source-url"));
    assert!(chunks.contains(&json!({
        "type": "source-document",
        "sourceId": "src-1",
        "mediaType": "text/plain",
        "title": "Untitled",
    })));
    let text_end = chunks
        .iter()
        .find(|chunk| chunk["type"] == "text-end")
        .expect("text-end chunk");
    assert_eq!(
        text_end["citations"],
        json!([{
            "source": {
                "type": "source",
                "sourceType": "document",
                "id": "src-1",
                "mediaType": "text/plain",
                "title": "Untitled"
            },
            "startIndex": 0,
            "endIndex": 2
        }])
    );
    assert!(chunks.iter().any(|chunk| chunk["type"] == "finish"));
}

#[tokio::test]
async fn terminal_only_interleaved_text_and_reasoning_preserve_response_order() {
    for (parts, expected_fragments, expected_text) in [
        (
            vec![
                ContentPart::text("A"),
                ContentPart::Reasoning { text: "R".into() },
                ContentPart::text("B"),
            ],
            vec!["A", "R", "B"],
            "AB",
        ),
        (
            vec![
                ContentPart::Reasoning { text: "R".into() },
                ContentPart::text("A"),
            ],
            vec!["R", "A"],
            "A",
        ),
    ] {
        let make_model = || {
            let terminal = LanguageResponse::completed(
                parts.clone(),
                LanguageCompletionReason::Stop,
                Usage::default(),
            )
            .unwrap();
            scripted_model([vec![Ok(completed(terminal))]])
        };
        let chunks = run_chunks(stream_text(make_model()).prompt("order").await.unwrap()).await;
        let fragments: Vec<_> = chunks
            .iter()
            .filter_map(|chunk| match chunk["type"].as_str()? {
                "text-delta" | "reasoning-delta" => chunk["delta"].as_str(),
                _ => None,
            })
            .collect();
        assert_eq!(fragments, expected_fragments);

        let mut text_run = stream_text(make_model()).prompt("order").await.unwrap();
        let text: String = text_run
            .text_stream()
            .map(|item| item.unwrap())
            .collect::<Vec<_>>()
            .await
            .concat();
        assert_eq!(text, expected_text);
    }
}

#[tokio::test]
async fn resumed_approval_does_not_repeat_previous_step_text_and_allows_same_text_in_next_step() {
    use siumai_runtime::tool::ApprovalDecision;
    use siumai_server::{UiStreamOptions, project_run_stream_to_ui_chunks};

    let make_agent = |step1_text: &str| {
        let step0 = LanguageResponse::completed(
            vec![
                ContentPart::text("Checking. "),
                ContentPart::ToolCall(ToolCall::local("a", "lookup", json!({})).unwrap()),
            ],
            LanguageCompletionReason::ToolCalls,
            Usage::default(),
        )
        .unwrap();
        let model = MockLanguageModel::new()
            .with_response(step0)
            .with_text(step1_text);
        let tool = Tool::dynamic_with_validator(
            "lookup",
            "Lookup",
            json!({"type": "object"}),
            |_| Ok(()),
            |_, _| async { Ok(ToolOutput::text("ok")) },
        )
        .needs_approval();
        Agent::builder(model).tool(tool).build().unwrap()
    };

    // 1. Review scenario: step 0 "Checking. " + approval -> step 1 "Done." -> single copy.
    let agent = make_agent("Done.");
    let opts = || UiStreamOptions {
        message_id: Some("assistant-1".into()),
        ..UiStreamOptions::default()
    };
    let mut run = agent.stream("Status?").await.unwrap();
    let before: Vec<Value> = project_run_stream_to_ui_chunks(&mut run, opts())
        .map(|c| serde_json::to_value(c).unwrap())
        .collect()
        .await;
    let RunOutcome::Suspended(suspended) = run.finish().await.unwrap() else {
        panic!("expected suspended");
    };
    let mut resumed = suspended
        .resume_stream([("a", ApprovalDecision::Approve)])
        .unwrap();
    let after: Vec<Value> = project_run_stream_to_ui_chunks(&mut resumed, opts())
        .map(|c| serde_json::to_value(c).unwrap())
        .collect()
        .await;
    let completed = resumed.finish().await.unwrap().into_completed().unwrap();
    let visible: String = before
        .iter()
        .chain(&after)
        .filter(|c| c["type"] == "text-delta")
        .map(|c| c["delta"].as_str().unwrap())
        .collect();
    let canonical: String = completed
        .report()
        .steps()
        .iter()
        .filter_map(|s| s.response().output_text())
        .collect();
    assert_eq!(canonical, "Checking. Done.");
    assert_eq!(visible, canonical);

    // 2. Two distinct steps saying the exact same phrase MUST keep both copies (no global dedup).
    let same_agent = make_agent("Checking. ");
    let mut run = same_agent.stream("Repeat?").await.unwrap();
    let before: Vec<Value> = project_run_stream_to_ui_chunks(&mut run, opts())
        .map(|c| serde_json::to_value(c).unwrap())
        .collect()
        .await;
    let RunOutcome::Suspended(suspended) = run.finish().await.unwrap() else {
        panic!("expected suspended");
    };
    let mut resumed = suspended
        .resume_stream([("a", ApprovalDecision::Approve)])
        .unwrap();
    let after: Vec<Value> = project_run_stream_to_ui_chunks(&mut resumed, opts())
        .map(|c| serde_json::to_value(c).unwrap())
        .collect()
        .await;
    let visible: String = before
        .iter()
        .chain(&after)
        .filter(|c| c["type"] == "text-delta")
        .map(|c| c["delta"].as_str().unwrap())
        .collect();
    assert_eq!(visible, "Checking. Checking. ");
}

#[tokio::test]
async fn resumed_approval_preserves_utf8_suffix_citations_and_serializable_resume_state() {
    use siumai_core::Citation;
    use siumai_runtime::tool::ApprovalDecision;
    use siumai_server::{
        UiStreamOptions, UiStreamResumeState, project_run_stream_to_ui_chunks_with_state,
    };

    let prefix = "正在查询……";
    let full = "正在查询……完成。";
    let citation = Citation {
        source_id: "src-1".into(),
        title: Some("Doc".into()),
        url: Some("https://example.com/doc".into()),
        start: None,
        end: None,
        provider: Default::default(),
    };
    let step0_terminal = LanguageResponse::completed(
        vec![
            ContentPart::text(full),
            ContentPart::Citation(citation.clone()),
            ContentPart::ToolCall(ToolCall::local("c1", "lookup", json!({})).unwrap()),
        ],
        LanguageCompletionReason::ToolCalls,
        Usage::default(),
    )
    .unwrap();
    let model = scripted_model([vec![
        Ok(LanguageStreamEvent::TextStart { id: "t0".into() }),
        Ok(LanguageStreamEvent::TextDelta {
            id: "t0".into(),
            delta: prefix.into(),
        }),
        Ok(LanguageStreamEvent::TextEnd { id: "t0".into() }),
        Ok(LanguageStreamEvent::Citation(citation)),
        Ok(completed(step0_terminal)),
    ]]);
    let tool = Tool::dynamic_with_validator(
        "lookup",
        "Lookup",
        json!({"type": "object"}),
        |_| Ok(()),
        |_, _| async { Ok(ToolOutput::text("never")) },
    )
    .needs_approval();
    let agent = Agent::builder(model).tool(tool).build().unwrap();

    let mut run = agent.stream("查一下").await.unwrap();
    let (ui1, handle1) = project_run_stream_to_ui_chunks_with_state(
        &mut run,
        UiStreamOptions {
            message_id: Some("msg-utf8".into()),
            ..UiStreamOptions::default()
        },
        None,
    );
    let before: Vec<Value> = ui1
        .map(|c| serde_json::to_value(c).unwrap())
        .collect()
        .await;
    let saved_json = serde_json::to_string(&handle1.snapshot()).unwrap();
    let restored: UiStreamResumeState = serde_json::from_str(&saved_json).unwrap();
    assert_eq!(restored.message_id(), Some("msg-utf8"));
    // RunEngine flushes the terminal suffix ("完成。") before approval suspension.
    assert_eq!(restored.emitted_text_bytes(), full.len());
    assert_eq!(restored.published_tool_calls(), ["c1"]);

    let RunOutcome::Suspended(suspended) = run.finish().await.unwrap() else {
        panic!("expected suspended");
    };
    let mut resumed = suspended
        .resume_stream([("c1", ApprovalDecision::deny("no").unwrap())])
        .unwrap();
    let (ui2, _handle2) = project_run_stream_to_ui_chunks_with_state(
        &mut resumed,
        UiStreamOptions::default(),
        Some(restored),
    );
    let after: Vec<Value> = ui2
        .map(|c| serde_json::to_value(c).unwrap())
        .collect()
        .await;
    assert_eq!(after[0], json!({"type": "start", "messageId": "msg-utf8"}));
    assert!(
        after
            .iter()
            .any(|c| c["type"] == "tool-output-denied" && c["toolCallId"] == "c1")
    );
    assert!(!after.iter().any(|c| c["type"] == "text-delta"));
    let all_text: String = before
        .iter()
        .chain(&after)
        .filter(|c| c["type"] == "text-delta")
        .map(|c| c["delta"].as_str().unwrap())
        .collect();
    assert_eq!(all_text, full);
    let citations: Vec<_> = before
        .iter()
        .chain(&after)
        .filter(|c| c["type"] == "source-url")
        .collect();
    assert_eq!(citations.len(), 1);

    // Explicit partial UTF-8 prefix resume state emits only the remaining Chinese suffix ("完成。"),
    // and a corrupted mid-codepoint offset fails safely with an error chunk instead of panicking.
    for (resume_bytes, expect_suffix) in [(prefix.len(), Some("完成。")), (1usize, None)] {
        let terminal = LanguageResponse::completed(
            vec![
                ContentPart::text(full),
                ContentPart::ToolCall(ToolCall::local("c2", "lookup", json!({})).unwrap()),
            ],
            LanguageCompletionReason::ToolCalls,
            Usage::default(),
        )
        .unwrap();
        let tool = Tool::dynamic_with_validator(
            "lookup",
            "Lookup",
            json!({"type": "object"}),
            |_| Ok(()),
            |_, _| async { Ok(ToolOutput::text("never")) },
        )
        .needs_approval();
        let agent = Agent::builder(MockLanguageModel::new().with_response(terminal))
            .tool(tool)
            .build()
            .unwrap();
        let RunOutcome::Suspended(suspended) = agent.generate("查一下").await.unwrap() else {
            panic!("expected suspended");
        };
        let mut resumed = suspended
            .resume_stream([("c2", ApprovalDecision::deny("no").unwrap())])
            .unwrap();
        let partial_state: UiStreamResumeState = serde_json::from_value(json!({
            "message_id": "msg-utf8-partial",
            "step_index": 0,
            "step_open": false,
            "emitted_text_bytes": resume_bytes,
            "published_tool_calls": ["c2"],
            "published_tool_results": [],
            "emitted_parts": [],
            "truncated": false,
        }))
        .unwrap();
        let (ui, _) = project_run_stream_to_ui_chunks_with_state(
            &mut resumed,
            UiStreamOptions::default(),
            Some(partial_state),
        );
        let chunks: Vec<Value> = ui.map(|c| serde_json::to_value(c).unwrap()).collect().await;
        match expect_suffix {
            Some(suffix) => {
                let emitted: String = chunks
                    .iter()
                    .filter(|c| c["type"] == "text-delta")
                    .map(|c| c["delta"].as_str().unwrap())
                    .collect();
                assert_eq!(emitted, suffix);
                assert!(!chunks.iter().any(|c| c["type"] == "error"));
            }
            None => {
                assert!(chunks.iter().any(|c| c["type"] == "error"));
            }
        }
    }
}

#[tokio::test]
async fn streaming_refusal_after_draft_emits_reset_step_and_single_refusal_text() {
    use siumai_core::LanguageTermination;
    use siumai_server::{UiStreamOptions, project_run_stream_to_ui_chunks};

    let refusal = LanguageResponse::completed(
        vec![ContentPart::Refusal {
            reason: Some("declined".into()),
        }],
        LanguageCompletionReason::Refusal,
        Usage::default(),
    )
    .unwrap();
    let model = scripted_model([vec![
        Ok(LanguageStreamEvent::TextStart { id: "t0".into() }),
        Ok(LanguageStreamEvent::TextDelta {
            id: "t0".into(),
            delta: "draft".into(),
        }),
        Ok(LanguageStreamEvent::TextEnd { id: "t0".into() }),
        Ok(LanguageStreamEvent::Refusal {
            reason: Some("declined".into()),
        }),
        Ok(completed(refusal)),
    ]]);
    let mut stream = stream_text(model).prompt("test").await.unwrap();
    let chunks: Vec<Value> = project_run_stream_to_ui_chunks(
        &mut stream,
        UiStreamOptions {
            message_id: Some("assistant-refusal".into()),
            ..UiStreamOptions::default()
        },
    )
    .map(|c| serde_json::to_value(c).unwrap())
    .collect()
    .await;
    let outcome = stream.finish().await.unwrap().into_completed().unwrap();
    assert_eq!(
        outcome.finish_reason,
        LanguageTermination::Completed(LanguageCompletionReason::Refusal)
    );
    assert!(outcome.text.is_empty());
    assert!(!chunks.iter().any(|c| c["type"] == "error"));
    let reset_idx = chunks
        .iter()
        .position(|c| c["type"] == "reset-step")
        .expect("expected reset-step chunk");
    let after_reset_text: String = chunks[reset_idx + 1..]
        .iter()
        .filter(|c| c["type"] == "text-delta")
        .map(|c| c["delta"].as_str().unwrap())
        .collect();
    assert_eq!(after_reset_text, "declined");
    assert_eq!(
        chunks.last().unwrap(),
        &json!({"type": "finish", "finishReason": "content-filter"})
    );
}

#[cfg(feature = "anthropic-sse")]
#[tokio::test]
async fn anthropic_decoder_draft_then_refusal_projects_cleanly_through_ui_stream() {
    use siumai_core::{
        LanguageStreamDecoder, LanguageTermination, ModelId, ProviderId, ProviderScope,
    };
    use siumai_protocol_anthropic::messages::MessagesStreamDecoder;
    use siumai_server::{UiStreamOptions, project_run_stream_to_ui_chunks};

    let scope = ProviderScope::new(ProviderId::new("anthropic").unwrap());
    let mut codec = MessagesStreamDecoder::new(scope, ModelId::new("fixture").unwrap());
    let mut decoded = Vec::new();
    for frame in [
        json!({"type":"message_start","message":{"id":"msg_a","type":"message","role":"assistant","model":"fixture","usage":{"input_tokens":3}}}),
        json!({"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}),
        json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"draft"}}),
        json!({"type":"content_block_stop","index":0}),
        json!({"type":"message_delta","delta":{"stop_reason":"refusal","stop_sequence":null,"stop_details":{"type":"refusal","explanation":"declined"}},"usage":{"output_tokens":1}}),
        json!({"type":"message_stop"}),
    ] {
        decoded.extend(codec.decode(&frame.to_string()).unwrap());
    }
    let model = MockLanguageModel::new().with_stream_events(decoded.into_iter().map(Ok).collect());
    let mut stream = stream_text(model).prompt("test").await.unwrap();
    let chunks: Vec<Value> = project_run_stream_to_ui_chunks(
        &mut stream,
        UiStreamOptions {
            message_id: Some("assistant-anthropic".into()),
            ..UiStreamOptions::default()
        },
    )
    .map(|c| serde_json::to_value(c).unwrap())
    .collect()
    .await;
    let result = stream.finish().await.unwrap().into_completed().unwrap();
    assert_eq!(
        result.finish_reason,
        LanguageTermination::Completed(LanguageCompletionReason::Refusal)
    );
    assert!(result.text.is_empty());
    assert!(!chunks.iter().any(|c| c["type"] == "error"));
    let reset_idx = chunks
        .iter()
        .position(|c| c["type"] == "reset-step")
        .expect("expected reset-step chunk");
    let visible_after_reset: String = chunks[reset_idx + 1..]
        .iter()
        .filter(|c| c["type"] == "text-delta")
        .map(|c| c["delta"].as_str().unwrap())
        .collect();
    assert_eq!(visible_after_reset, "declined");
}

#[cfg(feature = "anthropic-sse")]
#[tokio::test]
async fn schema_failure_resets_ui_text_and_tool_previews() {
    use siumai_core::{
        LanguageStreamDecoder, LanguageTermination, ModelId, ProviderId, ProviderScope,
    };
    use siumai_protocol_anthropic::messages::MessagesStreamDecoder;
    for (text, tool) in [(true, false), (false, true), (true, true)] {
        let mut frames = vec![
            json!({"type":"message_start","message":{"id":"msg_a","type":"message","role":"assistant","model":"fixture","usage":{"input_tokens":3}}}),
        ];
        if text {
            frames.extend([
                json!({"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}),
                json!({"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"draft"}}),
                json!({"type":"content_block_stop","index":0}),
            ]);
        }
        if tool {
            let index = usize::from(text);
            frames.extend([
                json!({"type":"content_block_start","index":index,"content_block":{"type":"tool_use","id":"t1","name":"lookup","input":{}}}),
                json!({"type":"content_block_delta","index":index,"delta":{"type":"input_json_delta","partial_json":"{"}}),
                json!({"type":"content_block_stop","index":index}),
            ]);
        }
        frames.extend([json!({"type":"message_delta","delta":{"stop_reason":"schema_enforcement_failed"},"usage":{"output_tokens":2}}), json!({"type":"message_stop"})]);
        let mut codec = MessagesStreamDecoder::new(
            ProviderScope::new(ProviderId::new("anthropic").unwrap()),
            ModelId::new("fixture").unwrap(),
        );
        let mut events = Vec::new();
        for frame in &frames {
            events.extend(codec.decode(&frame.to_string()).unwrap());
        }
        // Converse emits metadata usage after messageStop and never publishes a failed call.
        let mut bedrock = vec![LanguageStreamEvent::Started {
            id: None,
            model: Some(ModelId::new("fixture").unwrap()),
        }];
        if text {
            bedrock.extend([
                LanguageStreamEvent::TextStart {
                    id: "text-0".into(),
                },
                LanguageStreamEvent::TextDelta {
                    id: "text-0".into(),
                    delta: "draft".into(),
                },
                LanguageStreamEvent::TextEnd {
                    id: "text-0".into(),
                },
            ]);
        }
        if tool {
            bedrock.extend([
                LanguageStreamEvent::ToolInputStart {
                    id: "tool-1".into(),
                    name: "lookup".into(),
                    owner: ExecutionOwner::Local,
                },
                LanguageStreamEvent::ToolInputDelta {
                    id: "tool-1".into(),
                    delta: "{}".into(),
                },
            ]);
        }
        let usage = Usage::default().with_input_tokens(3).with_output_tokens(2);
        bedrock.push(LanguageStreamEvent::Usage(
            siumai_core::UsageUpdate::snapshot(usage.clone()),
        ));
        bedrock.push(completed(
            LanguageResponse::incomplete(
                vec![],
                LanguageIncompleteReason::Other("schema_enforcement_failed".into()),
                usage,
            )
            .unwrap(),
        ));
        for (provider, events) in [("anthropic", events), ("bedrock", bedrock)] {
            let model = MockLanguageModel::new()
                .with_provider_id(provider)
                .with_stream_events(events.into_iter().map(Ok).collect());
            let mut stream = stream_text(model).prompt("test").await.unwrap();
            let chunks: Vec<_> =
                project_run_stream_to_ui_chunks(&mut stream, UiStreamOptions::default())
                    .collect()
                    .await;
            let reset = chunks
                .iter()
                .position(|chunk| matches!(chunk, UiMessageChunk::ResetStep))
                .unwrap();
            assert_eq!(
                chunks[..reset]
                    .iter()
                    .any(|chunk| matches!(chunk, UiMessageChunk::TextDelta { .. })),
                text
            );
            assert_eq!(
                chunks[..reset]
                    .iter()
                    .any(|chunk| matches!(chunk, UiMessageChunk::ToolInputDelta { .. })),
                tool
            );
            assert!(matches!(
                &chunks[reset + 1..],
                [
                    UiMessageChunk::FinishStep { .. },
                    UiMessageChunk::Finish { .. }
                ]
            ));
            let result = stream.finish().await.unwrap().into_completed().unwrap();
            assert_eq!(
                result.finish_reason,
                LanguageTermination::Incomplete(LanguageIncompleteReason::Other(
                    "schema_enforcement_failed".into()
                ))
            );
            assert!(result.text.is_empty());
        }
    }
}

#[tokio::test]
async fn ui_projection_options_control_reasoning_sources_metadata_errors_and_resume_mode() {
    use siumai_core::{ProviderId, ToolResultPart};
    use siumai_runtime::tool::ApprovalDecision;
    use siumai_server::{
        UiMessageMetadataEvent, UiResumeReplayMode, UiStreamProjectionOptions,
        project_run_stream_to_ui_chunks_with_state,
    };

    let citation_url = Citation {
        source_id: "src-url".into(),
        title: Some("Docs".into()),
        url: Some("https://example.test/docs".into()),
        start: Some(0),
        end: Some(5),
        provider: Default::default(),
    };
    let citation_doc = Citation {
        source_id: "src-doc".into(),
        title: Some("Handbook".into()),
        url: None,
        start: None,
        end: None,
        provider: Default::default(),
    };
    let terminal = LanguageResponse::completed(
        vec![
            ContentPart::Reasoning {
                text: "Private reasoning".into(),
            },
            ContentPart::text("Hello world"),
            ContentPart::Citation(citation_url.clone()),
            ContentPart::Citation(citation_doc.clone()),
        ],
        LanguageCompletionReason::Stop,
        Usage::default().with_input_tokens(11).with_output_tokens(4),
    )
    .unwrap();

    // 1. Suppress reasoning & sources, attach dynamic start/step/finish metadata.
    let model = scripted_model([vec![
        Ok(LanguageStreamEvent::ReasoningStart { id: "r0".into() }),
        Ok(LanguageStreamEvent::ReasoningDelta {
            id: "r0".into(),
            delta: "Private reasoning".into(),
        }),
        Ok(LanguageStreamEvent::ReasoningEnd { id: "r0".into() }),
        Ok(LanguageStreamEvent::TextStart { id: "t0".into() }),
        Ok(LanguageStreamEvent::TextDelta {
            id: "t0".into(),
            delta: "Hello world".into(),
        }),
        Ok(LanguageStreamEvent::Citation(citation_url.clone())),
        Ok(LanguageStreamEvent::Citation(citation_doc.clone())),
        Ok(LanguageStreamEvent::TextEnd { id: "t0".into() }),
        Ok(completed(terminal.clone())),
    ]]);
    let options = UiStreamOptions::new()
        .with_message_id("msg-opts")
        .with_projection(
            UiStreamProjectionOptions::new()
                .with_send_reasoning(false)
                .with_send_sources(false)
                .with_message_metadata(|event| match event {
                    UiMessageMetadataEvent::Start => Some(json!({"phase": "start"})),
                    UiMessageMetadataEvent::StepFinished { record } => {
                        Some(json!({"step": record.index()}))
                    }
                    UiMessageMetadataEvent::Finish {
                        finish_reason,
                        last_step,
                    } => Some(json!({
                        "reason": finish_reason,
                        "outputTokens": last_step.and_then(|s| s.usage().output_tokens.value()),
                    })),
                    _ => None,
                }),
        );
    let chunks: Vec<Value> =
        project_run_stream_to_ui_chunks(stream_text(model).prompt("hi").await.unwrap(), options)
            .map(|c| serde_json::to_value(c).unwrap())
            .collect()
            .await;
    assert!(!chunks.iter().any(|c| matches!(
        c["type"].as_str(),
        Some(
            "reasoning-start"
                | "reasoning-delta"
                | "reasoning-end"
                | "source-url"
                | "source-document"
        )
    )));
    assert_eq!(chunks[0]["messageMetadata"], json!({"phase": "start"}));
    assert!(
        chunks
            .iter()
            .find(|c| c["type"] == "text-end")
            .unwrap()
            .get("citations")
            .is_none()
    );
    assert!(chunks.contains(&json!({"type": "message-metadata", "messageMetadata": {"step": 0}})));
    assert_eq!(
        chunks.last().unwrap(),
        &json!({
            "type": "finish",
            "finishReason": "stop",
            "messageMetadata": {"reason": "stop", "outputTokens": 4}
        })
    );

    // 2. Streaming citations while text is open attach to TextEnd.citations AND emit SourceUrl/SourceDocument once.
    let model_with_sources = scripted_model([vec![
        Ok(LanguageStreamEvent::TextStart { id: "t0".into() }),
        Ok(LanguageStreamEvent::TextDelta {
            id: "t0".into(),
            delta: "Hello world".into(),
        }),
        Ok(LanguageStreamEvent::Citation(citation_url)),
        Ok(LanguageStreamEvent::Citation(citation_doc)),
        Ok(LanguageStreamEvent::TextEnd { id: "t0".into() }),
        Ok(completed(terminal)),
    ]]);
    let chunks: Vec<Value> = project_run_stream_to_ui_chunks(
        stream_text(model_with_sources).prompt("hi").await.unwrap(),
        UiStreamOptions::default(),
    )
    .map(|c| serde_json::to_value(c).unwrap())
    .collect()
    .await;
    assert_eq!(
        chunks.iter().filter(|c| c["type"] == "source-url").count(),
        1
    );
    assert_eq!(
        chunks
            .iter()
            .filter(|c| c["type"] == "source-document")
            .count(),
        1
    );
    let text_end = chunks.iter().find(|c| c["type"] == "text-end").unwrap();
    assert_eq!(text_end["citations"].as_array().unwrap().len(), 2);

    // 3. Custom sanitized on_error hook formats mid-stream failures.
    let err_model = scripted_model([vec![Err(Error::new(
        ErrorKind::RateLimited,
        "PRIVATE_UPSTREAM_QUOTA",
    ))]]);
    let err_chunks: Vec<Value> = project_run_stream_to_ui_chunks(
        stream_text(err_model).prompt("hi").await.unwrap(),
        UiStreamOptions::new().with_projection(
            UiStreamProjectionOptions::new()
                .with_on_error(|err| format!("Sanitized error: {:?}", err.kind())),
        ),
    )
    .map(|c| serde_json::to_value(c).unwrap())
    .collect()
    .await;
    assert!(!json!(err_chunks).to_string().contains("PRIVATE_"));
    assert_eq!(
        err_chunks.last().unwrap(),
        &json!({"type": "error", "errorText": "Sanitized error: RateLimited"})
    );

    // 4. Multimodal ToolOutcome::Parts + sanitized recoverable ToolOutcome::ExecutionFailed + providerExecuted propagation.
    let provider_owner = ExecutionOwner::Provider {
        provider: ProviderId::new("openai").unwrap(),
    };
    let hosted_result = ToolResult {
        call_id: "srv-1".into(),
        name: "web_search".into(),
        outcome: ToolOutcome::Success {
            value: json!({"hits": 1}),
        },
    };
    let local_mm_call = ToolCall::local("local-mm", "chart", json!({})).unwrap();
    let local_err_call = ToolCall::local("local-err", "validate", json!({})).unwrap();
    let step0 = LanguageResponse::completed(
        vec![
            ContentPart::ToolResult(hosted_result.clone()),
            ContentPart::ToolCall(local_mm_call.clone()),
            ContentPart::ToolCall(local_err_call.clone()),
        ],
        LanguageCompletionReason::ToolCalls,
        Usage::default(),
    )
    .unwrap();
    let step1 = LanguageResponse::completed(
        vec![ContentPart::text("Done")],
        LanguageCompletionReason::Stop,
        Usage::default(),
    )
    .unwrap();
    let tool_model = scripted_model([
        vec![
            Ok(LanguageStreamEvent::ToolInputStart {
                id: "srv-1".into(),
                name: "web_search".into(),
                owner: provider_owner,
            }),
            Ok(LanguageStreamEvent::ToolInputDelta {
                id: "srv-1".into(),
                delta: r#"{"q":"rust"}"#.into(),
            }),
            Ok(LanguageStreamEvent::ToolResult(hosted_result)),
            Ok(LanguageStreamEvent::ToolCall(local_mm_call)),
            Ok(LanguageStreamEvent::ToolCall(local_err_call)),
            Ok(completed(step0)),
        ],
        vec![Ok(completed(step1))],
    ]);
    let chart_tool = Tool::dynamic_with_validator(
        "chart",
        "Render a chart",
        json!({"type": "object"}),
        |_| Ok(()),
        |_, _| async {
            Ok(ToolOutput::parts(vec![
                ToolResultPart::text("Generated"),
                ToolResultPart::media(siumai_core::MediaPart::bytes(
                    "image/png",
                    bytes::Bytes::from_static(b"img"),
                )),
            ]))
        },
    );
    let validate_tool = Tool::dynamic_with_validator(
        "validate",
        "Validate input",
        json!({"type": "object"}),
        |_| Ok(()),
        |_, _| async { Ok(ToolOutput::recoverable_error("choose a supported city")) },
    );
    let tool_chunks: Vec<Value> = project_run_stream_to_ui_chunks(
        stream_text(tool_model)
            .prompt("run tools")
            .tool(chart_tool)
            .tool(validate_tool)
            .max_steps(2)
            .await
            .unwrap(),
        UiStreamOptions::new()
            .with_projection(UiStreamProjectionOptions::new().with_send_tool_errors(true)),
    )
    .map(|c| serde_json::to_value(c).unwrap())
    .collect()
    .await;
    assert!(tool_chunks.contains(&json!({
        "type": "tool-input-available",
        "toolCallId": "srv-1",
        "toolName": "web_search",
        "input": {"q": "rust"},
        "providerExecuted": true
    })));
    assert!(tool_chunks.contains(&json!({
        "type": "tool-output-available",
        "toolCallId": "srv-1",
        "output": {"hits": 1},
        "providerExecuted": true
    })));
    assert!(tool_chunks.contains(&json!({
        "type": "tool-output-available",
        "toolCallId": "local-mm",
        "output": [
            {"type": "text", "text": "Generated"},
            {"type": "file", "mediaType": "image/png", "url": "data:image/png;base64,aW1n"}
        ]
    })));
    assert!(tool_chunks.contains(&json!({
        "type": "tool-output-error",
        "toolCallId": "local-err",
        "errorText": "choose a supported city"
    })));

    // 5. UiResumeReplayMode::Full replays prior step text when resuming after approval.
    let approval_step0 = LanguageResponse::completed(
        vec![
            ContentPart::text("Checking first."),
            ContentPart::ToolCall(ToolCall::local("c-full", "lookup", json!({})).unwrap()),
        ],
        LanguageCompletionReason::ToolCalls,
        Usage::default(),
    )
    .unwrap();
    let agent = Agent::builder(
        MockLanguageModel::new()
            .with_response(approval_step0)
            .with_text("All done."),
    )
    .tool(
        Tool::dynamic_with_validator(
            "lookup",
            "Lookup",
            json!({"type": "object"}),
            |_| Ok(()),
            |_, _| async { Ok(ToolOutput::text("ok")) },
        )
        .needs_approval(),
    )
    .build()
    .unwrap();
    let mut run = agent.stream("Status?").await.unwrap();
    let (ui1, handle1) = project_run_stream_to_ui_chunks_with_state(
        &mut run,
        UiStreamOptions::new().with_message_id("msg-full"),
        None,
    );
    let _before: Vec<_> = ui1.collect().await;
    let RunOutcome::Suspended(suspended) = run.finish().await.unwrap() else {
        panic!("expected suspended");
    };
    let mut resumed = suspended
        .resume_stream([("c-full", ApprovalDecision::Approve)])
        .unwrap();
    let (ui_full, _) = project_run_stream_to_ui_chunks_with_state(
        &mut resumed,
        UiStreamOptions::new().with_projection(
            UiStreamProjectionOptions::new().with_resume_replay_mode(UiResumeReplayMode::Full),
        ),
        Some(handle1.snapshot()),
    );
    let replayed: Vec<Value> = ui_full
        .map(|c| serde_json::to_value(c).unwrap())
        .collect()
        .await;
    assert_eq!(
        replayed[0],
        json!({"type": "start", "messageId": "msg-full"})
    );
    let replayed_text: String = replayed
        .iter()
        .filter(|c| c["type"] == "text-delta")
        .map(|c| c["delta"].as_str().unwrap())
        .collect();
    assert_eq!(replayed_text, "Checking first.All done.");
}

#[tokio::test]
async fn ui_sse_emits_keep_alive_comment_frames_when_configured() {
    let release = Arc::new(tokio::sync::Notify::new());
    let release_tool = release.clone();
    let call = ToolCall::local("call-ka", "slow", json!({})).unwrap();
    let step0 = LanguageResponse::completed(
        vec![ContentPart::ToolCall(call.clone())],
        LanguageCompletionReason::ToolCalls,
        Usage::default(),
    )
    .unwrap();
    let step1 = LanguageResponse::completed(
        vec![ContentPart::text("Done")],
        LanguageCompletionReason::Stop,
        Usage::default(),
    )
    .unwrap();
    let model = scripted_model([vec![Ok(completed(step0))], vec![Ok(completed(step1))]]);
    let slow_tool = Tool::dynamic_with_validator(
        "slow",
        "Slow tool",
        json!({"type": "object"}),
        |_| Ok(()),
        move |_, _| {
            let release = release_tool.clone();
            async move {
                release.notified().await;
                Ok(ToolOutput::text("ok"))
            }
        },
    );
    let stream = stream_text(model)
        .prompt("wait")
        .tool(slow_tool)
        .max_steps(2)
        .await
        .unwrap();
    let response = into_ui_message_sse_response_with_options(
        stream,
        UiStreamOptions::new().with_keep_alive_interval(Some(Duration::from_millis(20))),
    );
    assert_eq!(response.headers()["x-accel-buffering"], "no");
    assert_eq!(
        response.headers()[header::X_CONTENT_TYPE_OPTIONS],
        "nosniff"
    );

    let mut body = response.into_body();
    let mut saw_keep_alive = false;
    tokio::time::timeout(Duration::from_secs(5), async {
        while let Some(frame) = body.frame().await {
            let data = frame.unwrap().into_data().unwrap();
            if data.as_ref() == b": keep-alive\n\n" {
                saw_keep_alive = true;
                release.notify_one();
                break;
            }
        }
    })
    .await
    .expect("expected keep-alive comment frame while tool is pending");
    assert!(saw_keep_alive);
    let rest = body.collect().await.unwrap().to_bytes();
    assert!(
        std::str::from_utf8(&rest)
            .unwrap()
            .ends_with(UI_MESSAGE_STREAM_DONE)
    );
}
