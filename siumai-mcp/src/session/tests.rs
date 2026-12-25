use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant as StdInstant};

use async_trait::async_trait;
use serde_json::{Value, json};
use siumai_core::stream::established_stream;
use siumai_core::{
    CallOptions, Cancellation, ContentPart, Error, ErrorKind, LanguageCompletionReason,
    LanguageModel, LanguageRequest, LanguageResponse, LanguageStream, LanguageStreamEvent, Model,
    ModelDescriptor, ModelFamily, ModelId, ProviderId, StreamTerminal, ToolCall, ToolOutcome,
    Usage,
};
use siumai_runtime::tool::{
    ApprovalDecider, ApprovalDecision, ApprovalDecisionFuture, ApprovalPolicy,
    ApprovalPolicyFingerprint, ApprovalRequest, EffectCertainty, ToolEffect, ToolExecutionError,
    ToolSet,
};
use siumai_runtime::{
    Agent, ApprovalContinuation, IndeterminateEffect, InvalidArgumentsPolicy, RunEvent, RunOutcome,
    RunStopReason, ToolOutcomeAction, ToolOutcomePolicy, generate_text, stream_text,
};
use tokio::io::{
    AsyncBufReadExt, AsyncWriteExt, BufReader, DuplexStream, Lines, ReadHalf, WriteHalf,
};
use tokio::time::timeout;

use super::OperationControl;
use super::tool::RequestFailure;
use crate::transport::BoundedIoTransport;
use crate::{McpError, McpLimits, McpSession, McpSessionConfig, McpToolPolicy};

const TEST_TIMEOUT: Duration = Duration::from_secs(5);
const STALL_TIMEOUT: Duration = Duration::from_millis(150);
const LOOKUP_RESULT: &str = "Value from the MCP peer";

struct MockPeer {
    requests: Lines<BufReader<ReadHalf<DuplexStream>>>,
    responses: WriteHalf<DuplexStream>,
}

impl MockPeer {
    fn setup() -> (DuplexStream, Self) {
        Self::with_capacity(8192)
    }

    fn with_capacity(capacity: usize) -> (DuplexStream, Self) {
        let (client, server) = tokio::io::duplex(capacity);
        let (reader, writer) = tokio::io::split(server);
        (
            client,
            Self {
                requests: BufReader::new(reader).lines(),
                responses: writer,
            },
        )
    }

    async fn connect(config: McpSessionConfig) -> (McpSession, Self) {
        let (client, mut peer) = Self::setup();
        let (session, _) = tokio::join!(Self::connect_io(client, config), peer.initialize());
        (session.unwrap(), peer)
    }

    async fn connect_io(
        io: DuplexStream,
        config: McpSessionConfig,
    ) -> Result<McpSession, McpError> {
        let maximum = config.limits.max_message_bytes();
        McpSession::connect(config, |_| {
            let (reader, writer) = tokio::io::split(io);
            Ok(BoundedIoTransport::new(reader, writer, maximum))
        })
        .await
    }

    async fn initialize(&mut self) -> Value {
        let request = self.request("initialize").await;
        self.reply(
            &request,
            json!({
                "protocolVersion": "2025-11-25",
                "capabilities": {"tools": {"listChanged": true}, "resources": {}, "prompts": {}},
                "serverInfo": {"name": "mock-peer", "version": "1"}
            }),
        )
        .await;
        self.request("notifications/initialized").await;
        request
    }

    async fn list_tools(&mut self) {
        let request = self.request("tools/list").await;
        self.reply(&request, json!({"tools": [lookup_tool()]}))
            .await;
    }

    async fn invalidate_catalog(&mut self, session: &McpSession) {
        assert!(!session.catalog_is_stale());
        self.send(json!({"jsonrpc": "2.0", "method": "notifications/tools/list_changed"}))
            .await;
        timeout(TEST_TIMEOUT, async {
            while !session.catalog_is_stale() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("session observed tools/list_changed");
    }

    async fn expect_call(&mut self) -> Value {
        let request = self.request("tools/call").await;
        assert_eq!(request["params"]["name"], "lookup");
        assert_eq!(request["params"]["arguments"], json!({"key": "rust"}));
        request
    }

    async fn receive(&mut self) -> Option<Value> {
        timeout(TEST_TIMEOUT, self.requests.next_line())
            .await
            .expect("MCP message or disconnect before deadline")
            .unwrap()
            .map(|line| serde_json::from_str(&line).unwrap())
    }

    async fn request(&mut self, method: &str) -> Value {
        let request = self.receive().await.expect("MCP message");
        assert_eq!(request["method"], method);
        request
    }

    async fn reply(&mut self, request: &Value, result: Value) {
        self.send(json!({"jsonrpc": "2.0", "id": request["id"], "result": result}))
            .await;
    }

    async fn send(&mut self, message: Value) {
        self.responses
            .write_all(format!("{message}\n").as_bytes())
            .await
            .unwrap();
    }
}

fn lookup_tool() -> Value {
    json!({
        "name": "lookup", "description": "Look up a value by key",
        "annotations": {"readOnlyHint": true, "destructiveHint": false},
        "inputSchema": {
            "type": "object", "properties": {"key": {"type": "string"}},
            "required": ["key"], "additionalProperties": false
        }
    })
}

fn trusted_config() -> McpSessionConfig {
    McpSessionConfig::default().with_default_tool_policy(McpToolPolicy::trusted_auto_approved())
}

async fn bindings(session: &McpSession, peer: &mut MockPeer) -> ToolSet {
    let (catalog, ()) = tokio::join!(session.discover_tools(), peer.list_tools());
    catalog.unwrap().into_tool_set()
}

struct LookupModel {
    descriptor: ModelDescriptor,
    arguments: Value,
}

impl LookupModel {
    fn new() -> Self {
        Self {
            descriptor: ModelDescriptor::new(
                ProviderId::new("mock-peer").unwrap(),
                ModelId::new("lookup-model").unwrap(),
                ModelFamily::Language,
            ),
            arguments: json!({"key": "rust"}),
        }
    }
}

impl Model for LookupModel {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }
}

#[async_trait]
impl LanguageModel for LookupModel {
    async fn generate(
        &self,
        request: LanguageRequest,
        _options: CallOptions,
    ) -> Result<LanguageResponse, Error> {
        assert_eq!(request.tools[0].name(), "lookup");
        let (part, reason) = if request.messages.len() == 1 {
            (
                ContentPart::ToolCall(
                    ToolCall::local("call-1", "lookup", self.arguments.clone()).unwrap(),
                ),
                LanguageCompletionReason::ToolCalls,
            )
        } else {
            let ContentPart::ToolResult(result) =
                request.messages.last().unwrap().content()[0].content()
            else {
                panic!("expected tool result");
            };
            let ToolOutcome::Success { value } = &result.outcome else {
                panic!("expected successful tool result");
            };
            let text = value["content"][0]["text"].as_str().unwrap().to_owned();
            (ContentPart::Text { text }, LanguageCompletionReason::Stop)
        };
        Ok(LanguageResponse::completed(vec![part], reason, Usage::default()).unwrap())
    }

    async fn stream(
        &self,
        request: LanguageRequest,
        options: CallOptions,
    ) -> Result<LanguageStream, Error> {
        let response = self.generate(request, options.clone()).await?;
        Ok(established_stream(options.cancellation().clone(), |_| {
            futures_util::stream::iter([Ok(LanguageStreamEvent::Terminal(
                StreamTerminal::Completed {
                    response: Box::new(response),
                },
            ))])
        }))
    }
}

fn stop_on_failure() -> ToolOutcomePolicy {
    ToolOutcomePolicy::default().with_execution_failed(ToolOutcomeAction::Stop)
}

fn stopped_tool_outcome(outcome: RunOutcome<String>) -> ToolOutcome {
    let RunOutcome::Stopped(stopped) = outcome else {
        panic!("expected stopped run");
    };
    let RunStopReason::ToolOutcome { outcome, .. } = stopped.reason else {
        panic!("expected known tool outcome");
    };
    outcome
}

#[tokio::test]
async fn catalog_projects_one_runtime_tool_set_and_keeps_host_policy() {
    let config = McpSessionConfig::default().with_namespace("demo").unwrap();
    let (session, mut peer) = MockPeer::connect(config).await;
    assert_eq!(
        session.server_info().server_info.as_ref().unwrap().name,
        "mock-peer"
    );
    assert!(session.capabilities().tools.is_some());
    let (first, ()) = tokio::join!(session.discover_tools(), peer.list_tools());
    let (second, ()) = tokio::join!(session.discover_tools(), peer.list_tools());
    let first = first.unwrap();
    let second = second.unwrap();
    assert_eq!(first.fingerprint(), second.fingerprint());
    assert_eq!(
        first.definitions()[0].native_definition()["annotations"]["readOnlyHint"],
        true
    );
    let set = first.into_tool_set();
    let binding = set.get("demo__lookup").unwrap();
    assert_eq!(binding.approval_policy(), ApprovalPolicy::Required);
    assert_eq!(binding.effect(), ToolEffect::SideEffecting);
    assert_eq!(set.fingerprint(), second.into_tool_set().fingerprint());
}

#[tokio::test]
async fn tool_set_retains_session_and_runs_in_wave_two_runtime() {
    let (session, mut peer) = MockPeer::connect(trusted_config()).await;
    let set = bindings(&session, &mut peer).await;
    drop(session);
    let (result, ()) = tokio::join!(
        async {
            generate_text(LookupModel::new())
                .prompt("Look up Rust")
                .tool_set(set)
                .await
        },
        async {
            let call = peer.expect_call().await;
            peer.reply(
                &call,
                json!({"content": [{"type": "text", "text": LOOKUP_RESULT}]}),
            )
            .await;
        },
    );
    let completed = result.unwrap().into_completed().unwrap();
    assert_eq!(completed.text(), LOOKUP_RESULT);
    assert_eq!(completed.steps().len(), 2);
    assert_eq!(completed.steps()[0].tool_results().len(), 1);
    assert!(peer.receive().await.is_none());
}

#[tokio::test]
async fn list_changed_invalidates_bindings_without_waiting_for_admitted_call() {
    let (session, mut peer) = MockPeer::connect(trusted_config()).await;
    let set = bindings(&session, &mut peer).await;
    let (result, ()) = tokio::join!(
        async {
            generate_text(LookupModel::new())
                .prompt("Look up Rust")
                .tool_set(set.clone())
                .await
        },
        async {
            let call = peer.expect_call().await;
            peer.invalidate_catalog(&session).await;
            peer.reply(
                &call,
                json!({"content": [{"type": "text", "text": LOOKUP_RESULT}]}),
            )
            .await;
        }
    );
    assert_eq!(
        result.unwrap().into_completed().unwrap().text(),
        LOOKUP_RESULT
    );
    let outcome = generate_text(LookupModel::new())
        .prompt("Look up Rust")
        .tool_set(set)
        .tool_outcome_policy(stop_on_failure())
        .await
        .unwrap();
    assert!(
        matches!(stopped_tool_outcome(outcome), ToolOutcome::ExecutionFailed { message, retryable: false, .. } if message.contains("fingerprint"))
    );
    session.close().await.unwrap();
    assert!(peer.receive().await.is_none());
}

#[tokio::test]
async fn discovery_cannot_publish_a_catalog_invalidated_before_its_reply() {
    let (session, mut peer) = MockPeer::connect(trusted_config()).await;
    let (result, ()) = tokio::join!(session.discover_tools(), async {
        let list = peer.request("tools/list").await;
        let changed = json!({"jsonrpc": "2.0", "method": "notifications/tools/list_changed"});
        let reply =
            json!({"jsonrpc": "2.0", "id": list["id"], "result": {"tools": [lookup_tool()]}});
        peer.responses
            .write_all(format!("{changed}\n{reply}\n").as_bytes())
            .await
            .unwrap();
    });
    assert!(matches!(result, Err(McpError::CatalogStale)));
    assert!(session.catalog_is_stale());
    assert_eq!(bindings(&session, &mut peer).await.len(), 1);
    assert!(!session.catalog_is_stale());
}

async fn pending_lookup(
    session: &McpSession,
    peer: &mut MockPeer,
    cancellation: Cancellation,
) -> ApprovalContinuation {
    let agent = Agent::builder(LookupModel::new())
        .tool_set(bindings(session, peer).await)
        .tool_outcome_policy(stop_on_failure())
        .cancellation(cancellation)
        .build()
        .unwrap();
    let RunOutcome::Suspended(suspension) = agent.generate("Look up Rust").await.unwrap() else {
        panic!("expected external approval for lookup");
    };
    let [request] = suspension.pending_requests() else {
        panic!("expected one pending approval");
    };
    assert_eq!(request.call_id(), "call-1");
    assert_eq!(request.call().name(), "lookup");
    assert_eq!(request.call().arguments(), &json!({"key": "rust"}));
    assert_eq!(request.effect(), ToolEffect::SideEffecting);

    // A call sent before approval would arrive ahead of the ping response.
    peer.send(json!({"jsonrpc": "2.0", "id": "pending", "method": "ping"}))
        .await;
    assert_eq!(peer.receive().await.unwrap()["id"], "pending");
    suspension.into_continuation()
}

async fn assert_stale_approval_rejected(
    continuation: ApprovalContinuation,
    session: &McpSession,
    peer: &mut MockPeer,
) {
    let outcome = timeout(
        TEST_TIMEOUT,
        continuation.resume([("call-1", ApprovalDecision::Approve)]),
    )
    .await
    .expect("stale binding must fail locally")
    .unwrap();
    assert_eq!(
        stopped_tool_outcome(outcome),
        ToolOutcome::ExecutionFailed {
            message: McpError::CatalogFingerprintMismatch.to_string(),
            retryable: false,
            details: None,
        }
    );
    session.close().await.unwrap();
    assert!(
        peer.receive().await.is_none(),
        "stale approval sent a request"
    );
}

#[tokio::test]
async fn list_changed_during_pending_approval_prevents_dispatch() {
    let (session, mut peer) = MockPeer::connect(McpSessionConfig::default()).await;
    let continuation = pending_lookup(&session, &mut peer, Cancellation::new()).await;
    peer.invalidate_catalog(&session).await;
    assert_stale_approval_rejected(continuation, &session, &mut peer).await;
}

#[tokio::test]
async fn rediscovering_a_changed_schema_does_not_reauthorize_pending_arguments() {
    let (session, mut peer) = MockPeer::connect(McpSessionConfig::default()).await;
    let continuation = pending_lookup(&session, &mut peer, Cancellation::new()).await;
    peer.invalidate_catalog(&session).await;

    let (catalog, ()) = tokio::join!(session.discover_tools(), async {
        let list = peer.request("tools/list").await;
        let mut replacement = lookup_tool();
        replacement["inputSchema"]["properties"]["key"]["type"] = json!("integer");
        peer.reply(&list, json!({"tools": [replacement]})).await;
    });
    let updated = catalog.unwrap().into_tool_set();
    assert!(!session.catalog_is_stale());
    assert_ne!(
        updated.get("lookup").unwrap().identity(),
        continuation.pending_requests()[0].binding()
    );
    assert_stale_approval_rejected(continuation, &session, &mut peer).await;
}

struct CountingApproval {
    calls: AtomicUsize,
    fingerprint: ApprovalPolicyFingerprint,
}

impl ApprovalDecider for CountingApproval {
    fn decide<'a>(&'a self, _request: &'a ApprovalRequest) -> ApprovalDecisionFuture<'a> {
        self.calls.fetch_add(1, Ordering::SeqCst);
        Box::pin(async { ApprovalDecision::deny("host rejected the tool") })
    }

    fn fingerprint(&self) -> &ApprovalPolicyFingerprint {
        &self.fingerprint
    }
}

#[tokio::test]
async fn schema_validation_precedes_approval_and_tool_dispatch() {
    let (session, mut peer) = MockPeer::connect(McpSessionConfig::default()).await;
    let set = bindings(&session, &mut peer).await;
    let decider = Arc::new(CountingApproval {
        calls: AtomicUsize::new(0),
        fingerprint: ApprovalPolicyFingerprint::new("counting-v1").unwrap(),
    });
    for arguments in [
        json!({}),
        json!({"key": 9}),
        json!({"key": "rust", "extra": 1}),
    ] {
        // Default v0.13.0 policy returns a recoverable ExecutionFailed outcome without invoking
        // approval or dispatching to the peer.
        let mut model = LookupModel::new();
        model.arguments = arguments.clone();
        let outcome = generate_text(model)
            .prompt("Look up Rust")
            .tool_set(set.clone())
            .approval_decider(decider.clone())
            .tool_outcome_policy(stop_on_failure())
            .await
            .unwrap();
        assert!(matches!(
            stopped_tool_outcome(outcome),
            ToolOutcome::ExecutionFailed { .. }
        ));

        // Explicit InvalidArgumentsPolicy::Fatal preserves the fatal NotDispatched error path.
        let mut fatal_model = LookupModel::new();
        fatal_model.arguments = arguments;
        let error = generate_text(fatal_model)
            .prompt("Look up Rust")
            .tool_set(set.clone())
            .approval_decider(decider.clone())
            .tool_outcome_policy(
                ToolOutcomePolicy::default().with_invalid_arguments(InvalidArgumentsPolicy::Fatal),
            )
            .await
            .unwrap_err();
        let error = error
            .sensitive_source()
            .unwrap()
            .expose()
            .downcast_ref::<ToolExecutionError>()
            .unwrap();
        assert!(matches!(error, ToolExecutionError::InvalidArguments { .. }));
        assert_eq!(error.effect_certainty(), EffectCertainty::NotDispatched);
    }
    assert_eq!(decider.calls.load(Ordering::SeqCst), 0);
    let outcome = generate_text(LookupModel::new())
        .prompt("Look up Rust")
        .tool_set(set)
        .approval_decider(decider.clone())
        .await
        .unwrap();
    assert!(matches!(
        stopped_tool_outcome(outcome),
        ToolOutcome::Denied { .. }
    ));
    assert_eq!(decider.calls.load(Ordering::SeqCst), 1);
    session.close().await.unwrap();
    assert!(peer.receive().await.is_none());
}

#[tokio::test]
async fn json_rpc_and_tool_errors_are_sanitized_known_remote_outcomes() {
    let (session, mut peer) = MockPeer::connect(trusted_config()).await;
    let set = bindings(&session, &mut peer).await;
    for case in ["rpc", "tool_error_detail", "tool_error_empty"] {
        let (outcome, ()) = tokio::join!(
            async {
                generate_text(LookupModel::new())
                    .prompt("Look up Rust")
                    .tool_set(set.clone())
                    .tool_outcome_policy(stop_on_failure())
                    .await
            },
            async {
                let call = peer.expect_call().await;
                match case {
                    "rpc" => {
                        peer.send(json!({"jsonrpc": "2.0", "id": call["id"], "error": {"code": -32602, "message": "private-canary", "data": {"secret": "private-canary"}}})).await;
                    }
                    "tool_error_detail" => {
                        peer.reply(&call, json!({"isError": true, "content": [{"type": "text", "text": "invalid key:\x07try a lowercase slug"}]})).await;
                    }
                    "tool_error_empty" => {
                        peer.reply(&call, json!({"isError": true, "content": []}))
                            .await;
                    }
                    _ => unreachable!(),
                }
            },
        );
        let expected = match case {
            "rpc" => "MCP peer returned a JSON-RPC error (code -32602)",
            "tool_error_detail" => "invalid key: try a lowercase slug",
            "tool_error_empty" => "MCP peer reported a tool error",
            _ => unreachable!(),
        };
        assert_eq!(
            stopped_tool_outcome(outcome.unwrap()),
            ToolOutcome::ExecutionFailed {
                message: expected.to_owned(),
                retryable: false,
                details: None
            }
        );
    }
    session.close().await.unwrap();
    assert!(peer.receive().await.is_none());
}

#[tokio::test]
async fn approved_call_timeout_after_submission_is_indeterminate_without_replay() {
    let config = McpSessionConfig::default()
        .with_call_timeout(STALL_TIMEOUT)
        .unwrap();
    assert_approved_call_interrupted(config, |_| {}).await;
}

#[tokio::test]
async fn approved_call_cancellation_after_submission_is_indeterminate_without_replay() {
    assert_approved_call_interrupted(McpSessionConfig::default(), |token| token.cancel()).await;
}

async fn assert_approved_call_interrupted(
    config: McpSessionConfig,
    after_submission: impl FnOnce(Cancellation),
) {
    let (session, mut peer) = MockPeer::connect(config).await;
    let cancellation = Cancellation::new();
    let continuation = pending_lookup(&session, &mut peer, cancellation.clone()).await;
    let pending = continuation.pending_requests()[0].clone();
    let (result, ()) = tokio::join!(
        continuation.resume([(pending.call_id(), ApprovalDecision::Approve)]),
        async {
            let call = peer.expect_call().await;
            after_submission(cancellation);
            let cancelled = peer.request("notifications/cancelled").await;
            assert_eq!(cancelled["params"]["requestId"], call["id"]);
        },
    );
    let error = result.unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Tool);
    let effect = IndeterminateEffect::from_error(&error).expect("unconfirmed remote effect");
    assert_eq!(effect.call_id, pending.call_id());
    assert_eq!(effect.binding_fingerprint, pending.binding().fingerprint);
    // Shared session stays healthy after single-call interruption.
    let (catalog, ()) = tokio::join!(session.discover_tools(), peer.list_tools());
    assert_eq!(catalog.unwrap().len(), 1);
    session.close().await.unwrap();
    assert!(peer.receive().await.is_none());
}

#[tokio::test]
async fn post_send_timeout_is_indeterminate_without_replay() {
    let config = trusted_config().with_call_timeout(STALL_TIMEOUT).unwrap();
    let (session, mut peer) = MockPeer::connect(config).await;
    let set = bindings(&session, &mut peer).await;
    let (error, ()) = tokio::join!(
        async {
            generate_text(LookupModel::new())
                .prompt("Look up Rust")
                .tool_set(set)
                .await
                .unwrap_err()
        },
        async {
            let call = peer.expect_call().await;
            let cancelled = peer.request("notifications/cancelled").await;
            assert_eq!(cancelled["params"]["requestId"], call["id"]);
            assert_eq!(cancelled["params"]["reason"], "request timed out");
        },
    );
    assert_eq!(
        IndeterminateEffect::from_error(&error).unwrap().call_id,
        "call-1"
    );
    session.close().await.unwrap();
    assert!(peer.receive().await.is_none());
}

#[tokio::test]
async fn runtime_cancellation_after_tool_submission_notifies_peer_and_keeps_session_alive() {
    let (session, mut peer) = MockPeer::connect(trusted_config()).await;
    let set = bindings(&session, &mut peer).await;
    let cancellation = Cancellation::new();
    let (error, ()) = tokio::join!(
        async {
            generate_text(LookupModel::new())
                .prompt("Look up Rust")
                .tool_set(set.clone())
                .cancellation(cancellation.clone())
                .await
                .unwrap_err()
        },
        async {
            let call = peer.expect_call().await;
            cancellation.cancel();
            let cancelled = peer.request("notifications/cancelled").await;
            assert_eq!(cancelled["params"]["requestId"], call["id"]);
            assert_eq!(cancelled["params"]["reason"], "request cancelled by caller");
        },
    );
    assert_eq!(
        IndeterminateEffect::from_error(&error).unwrap().call_id,
        "call-1"
    );
    // Subsequent calls on the same shared McpSession still succeed.
    let (result, ()) = tokio::join!(
        async {
            generate_text(LookupModel::new())
                .prompt("Look up Rust again")
                .tool_set(set)
                .await
                .unwrap()
                .into_completed()
                .unwrap()
        },
        async {
            let call = peer.expect_call().await;
            peer.reply(
                &call,
                json!({"content": [{"type": "text", "text": LOOKUP_RESULT}]}),
            )
            .await;
        },
    );
    assert_eq!(result.text, LOOKUP_RESULT);
    session.close().await.unwrap();
    assert!(peer.receive().await.is_none());
}

#[tokio::test]
async fn post_send_disconnect_and_malformed_result_are_indeterminate() {
    for disconnect in [true, false] {
        let (session, mut peer) = MockPeer::connect(trusted_config()).await;
        let set = bindings(&session, &mut peer).await;
        let (error, ()) = tokio::join!(
            async {
                generate_text(LookupModel::new())
                    .prompt("Look up Rust")
                    .tool_set(set)
                    .await
                    .unwrap_err()
            },
            async move {
                let call = peer.expect_call().await;
                if !disconnect {
                    peer.reply(&call, json!({"content": 123})).await;
                }
            },
        );
        assert_eq!(
            IndeterminateEffect::from_error(&error).unwrap().call_id,
            "call-1"
        );
    }
}

#[tokio::test]
async fn matching_peer_progress_reaches_run_stream_before_tool_completion() {
    let (session, mut peer) = MockPeer::connect(trusted_config()).await;
    let set = bindings(&session, &mut peer).await;
    let mut stream = stream_text(LookupModel::new())
        .prompt("Look up Rust")
        .tool_set(set)
        .await
        .unwrap();
    let read_progress = async {
        loop {
            match stream.next_event().await.unwrap().unwrap() {
                RunEvent::ToolProgress {
                    call_id,
                    tool_name,
                    payload,
                } => {
                    assert_eq!(call_id, "call-1");
                    assert_eq!(tool_name, "lookup");
                    assert_eq!(
                        payload,
                        json!({"progress": 1.0, "total": 2.0, "message": "Halfway"})
                    );
                    break;
                }
                RunEvent::ToolCompleted { .. } => {
                    panic!("peer has not returned the tool result yet")
                }
                _ => {}
            }
        }
    };
    let (_, call) = timeout(TEST_TIMEOUT, async {
        tokio::join!(read_progress, async {
            let call = peer.expect_call().await;
            for (token, progress, message) in [
                (json!("wrong"), 2, "Unrelated"),
                (
                    call["params"]["_meta"]["progressToken"].clone(),
                    1,
                    "Halfway",
                ),
            ] {
                peer.send(
                    json!({"jsonrpc": "2.0", "method": "notifications/progress", "params": {
                        "progressToken": token, "progress": progress, "total": 2, "message": message
                    }}),
                )
                .await;
            }
            call
        })
    })
    .await
    .unwrap();
    peer.reply(
        &call,
        json!({"content": [{"type": "text", "text": LOOKUP_RESULT}]}),
    )
    .await;
    assert_eq!(
        stream
            .finish()
            .await
            .unwrap()
            .into_completed()
            .unwrap()
            .text(),
        LOOKUP_RESULT
    );
}

#[tokio::test]
async fn progress_buffered_before_the_final_result_reaches_the_run_stream() {
    let (session, mut peer) = MockPeer::connect(trusted_config()).await;
    let set = bindings(&session, &mut peer).await;
    let mut stream = stream_text(LookupModel::new())
        .prompt("Look up Rust")
        .tool_set(set)
        .await
        .unwrap();
    let drive_peer = async {
        let call = peer.expect_call().await;
        let token = &call["params"]["_meta"]["progressToken"];
        let progress = json!({"jsonrpc": "2.0", "method": "notifications/progress", "params": {
            "progressToken": token, "progress": 1, "total": 1
        }});
        let reply = json!({"jsonrpc": "2.0", "id": call["id"], "result": {
            "content": [{"type": "text", "text": LOOKUP_RESULT}]
        }});
        peer.responses
            .write_all(format!("{progress}\n{reply}\n").as_bytes())
            .await
            .unwrap();
    };
    let read_events = async {
        let mut observed_progress = false;
        while let Some(event) = stream.next_event().await {
            match event.unwrap() {
                RunEvent::ToolProgress { payload, .. } => {
                    assert_eq!(payload["progress"], 1.0);
                    observed_progress = true;
                }
                RunEvent::ToolCompleted { .. } => {
                    assert!(observed_progress);
                    return;
                }
                _ => {}
            }
        }
        panic!("expected tool completion");
    };
    timeout(TEST_TIMEOUT, async {
        tokio::join!(read_events, drive_peer);
    })
    .await
    .unwrap();
    assert_eq!(
        stream
            .finish()
            .await
            .unwrap()
            .into_completed()
            .unwrap()
            .text(),
        LOOKUP_RESULT
    );
}

#[tokio::test]
async fn session_progress_queue_reports_lag_and_recovers() {
    let limits = McpLimits::default()
        .with_progress_queue_capacity(1)
        .unwrap();
    let (session, mut peer) =
        MockPeer::connect(McpSessionConfig::default().with_limits(limits)).await;
    let mut progress = session.subscribe_progress().unwrap();
    for index in 0..2 {
        peer.send(
            json!({"jsonrpc": "2.0", "method": "notifications/progress", "params": {
                "progressToken": "token-canary", "progress": index, "message": "message-canary"
            }}),
        )
        .await;
    }
    peer.send(json!({"jsonrpc": "2.0", "id": "barrier", "method": "ping"}))
        .await;
    assert_eq!(peer.receive().await.unwrap()["id"], "barrier");
    assert!(matches!(
        progress.try_recv(),
        Err(tokio::sync::broadcast::error::TryRecvError::Lagged(1))
    ));
    let event = progress.try_recv().unwrap();
    assert_eq!(event.progress, 1.0);
    assert!(!format!("{event:?}").contains("canary"));

    timeout(TEST_TIMEOUT, async {
        for index in 2..5_002 {
            peer.send(
                json!({"jsonrpc": "2.0", "method": "notifications/progress", "params": {
                    "progressToken": 1, "progress": index
                }}),
            )
            .await;
            assert_eq!(progress.recv().await.unwrap().progress, f64::from(index));
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn connection_timeout_and_cancellation_release_stalled_stdio() {
    for cancel in [false, true] {
        let (io, mut peer) = MockPeer::setup();
        let cancellation = Cancellation::new();
        let config = McpSessionConfig::default()
            .with_connect_timeout(if cancel { TEST_TIMEOUT } else { STALL_TIMEOUT })
            .unwrap()
            .with_connect_options(CallOptions::default().with_cancellation(cancellation.clone()));
        let (result, ()) = tokio::join!(MockPeer::connect_io(io, config), async {
            peer.request("initialize").await;
            if cancel {
                cancellation.cancel();
            }
            assert!(peer.receive().await.is_none());
        });
        assert_eq!(
            result.unwrap_err().kind(),
            if cancel {
                ErrorKind::Cancelled
            } else {
                ErrorKind::Timeout
            }
        );
    }
}

#[tokio::test]
async fn discovery_timeout_and_cancellation_notify_peer_and_keep_session_alive() {
    for cancel in [false, true] {
        let config = McpSessionConfig::default()
            .with_discovery_timeout(if cancel { TEST_TIMEOUT } else { STALL_TIMEOUT })
            .unwrap();
        let (session, mut peer) = MockPeer::connect(config).await;
        let cancellation = Cancellation::new();
        let options = CallOptions::default().with_cancellation(cancellation.clone());
        let (result, ()) = tokio::join!(session.discover_tools_with_options(options), async {
            let list = peer.request("tools/list").await;
            if cancel {
                cancellation.cancel();
            }
            let cancelled = peer.request("notifications/cancelled").await;
            assert_eq!(cancelled["params"]["requestId"], list["id"]);
        });
        assert_eq!(
            result.unwrap_err().kind(),
            if cancel {
                ErrorKind::Cancelled
            } else {
                ErrorKind::Timeout
            }
        );
        let (prompts, ()) = tokio::join!(session.list_prompts(), async {
            let list = peer.request("prompts/list").await;
            peer.reply(&list, json!({"prompts": []})).await;
        });
        assert!(prompts.unwrap().is_empty());
        session.close().await.unwrap();
        assert!(peer.receive().await.is_none());
    }
}

#[tokio::test]
async fn already_expired_call_options_do_not_write_or_close_session() {
    let (session, mut peer) = MockPeer::connect(McpSessionConfig::default()).await;
    let expired = CallOptions::default().with_deadline(StdInstant::now());
    assert_eq!(
        session
            .read_resource_with_options("file:///report", expired)
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::Timeout
    );
    let cancellation = Cancellation::new();
    cancellation.cancel();
    assert_eq!(
        session
            .list_prompts_with_options(CallOptions::default().with_cancellation(cancellation))
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::Cancelled
    );
    let (result, ()) = tokio::join!(session.list_prompts(), async {
        let request = peer.request("prompts/list").await;
        peer.reply(&request, json!({"prompts": []})).await;
    });
    assert!(result.unwrap().is_empty());
    session.close().await.unwrap();
    session.close().await.unwrap();
    assert!(peer.receive().await.is_none());
}

#[tokio::test]
async fn cancelled_and_expired_tool_requests_never_write_from_the_stdio_queue() {
    use crate::protocol::{CallToolRequest, CallToolRequestParams, ClientRequest};

    let (io, mut peer) = MockPeer::with_capacity(1024);
    let (session, _) = tokio::join!(
        MockPeer::connect_io(io, trusted_config()),
        peer.initialize()
    );
    let session = session.unwrap();
    let tool_request = |name: &'static str, payload: String| {
        let arguments = json!({"key": payload}).as_object().unwrap().clone();
        ClientRequest::CallToolRequest(CallToolRequest::new(
            CallToolRequestParams::new(name).with_arguments(arguments),
        ))
    };
    let control = OperationControl::new(TEST_TIMEOUT, CallOptions::default()).unwrap();
    let in_flight = session
        .start_request(tool_request("first", "x".repeat(4096)), &control)
        .await
        .unwrap();
    // Peek without reading, leaving the first request blocked in the small stdio pipe.
    assert!(
        !timeout(TEST_TIMEOUT, peer.requests.get_mut().fill_buf())
            .await
            .unwrap()
            .unwrap()
            .is_empty()
    );

    for cancel in [true, false] {
        let cancellation = Cancellation::new();
        let options = CallOptions::default().with_cancellation(cancellation.clone());
        let control =
            OperationControl::new(if cancel { TEST_TIMEOUT } else { STALL_TIMEOUT }, options)
                .unwrap();
        let queued = session
            .start_request(tool_request("never-written", "value".to_owned()), &control)
            .await
            .unwrap();
        if cancel {
            cancellation.cancel();
        }
        let Err(RequestFailure::NotDispatched(source)) = queued.response(&control, None).await
        else {
            panic!("expected a local request interruption");
        };
        assert_eq!(
            source.kind(),
            if cancel {
                ErrorKind::Cancelled
            } else {
                ErrorKind::Timeout
            }
        );
    }

    let first = peer.request("tools/call").await;
    assert_eq!(first["params"]["name"], "first");
    peer.reply(&first, json!({"content": []})).await;
    assert!(in_flight.response(&control, None).await.is_ok());
    let (result, ()) = tokio::join!(session.list_resources(), async {
        let list = peer.request("resources/list").await;
        peer.reply(&list, json!({"resources": []})).await;
    });
    assert!(result.unwrap().is_empty());
    session.close().await.unwrap();
    assert!(peer.receive().await.is_none());
}

#[tokio::test]
async fn resources_and_prompts_follow_pagination_and_result_limits() {
    let limits = McpLimits::default()
        .with_max_resources(2)
        .unwrap()
        .with_max_prompts(1)
        .unwrap()
        .with_max_resource_bytes(192)
        .unwrap()
        .with_max_result_bytes(192)
        .unwrap();
    let (session, mut peer) =
        MockPeer::connect(McpSessionConfig::default().with_limits(limits)).await;
    let test_client = async {
        let resources = session.list_resources().await.unwrap();
        assert_eq!(resources.len(), 2);
        assert_eq!(resources[1].uri, "file:///two");
        assert_eq!(
            session.list_resource_templates().await.unwrap()[0].uri_template,
            "file:///{id}"
        );
        assert_eq!(
            session
                .read_resource("file:///one")
                .await
                .unwrap()
                .contents
                .len(),
            1
        );
        assert!(matches!(
            session.read_resource("file:///two").await,
            Err(McpError::ResultLimitExceeded { maximum: 192, .. })
        ));
        assert_eq!(session.list_prompts().await.unwrap()[0].name, "summarize");
        assert_eq!(
            session
                .get_prompt("summarize", json!({"field": "rust"}).as_object().cloned())
                .await
                .unwrap()
                .messages
                .len(),
            1
        );
        assert!(matches!(
            session.get_prompt("large", None).await,
            Err(McpError::ResultLimitExceeded { maximum: 192, .. })
        ));
    };
    let test_peer = async {
        let request = peer.request("resources/list").await;
        peer.reply(
            &request,
            json!({"resources": [{"uri": "file:///one", "name": "one"}], "nextCursor": "next"}),
        )
        .await;
        let request = peer.request("resources/list").await;
        assert_eq!(request["params"]["cursor"], "next");
        peer.reply(
            &request,
            json!({"resources": [{"uri": "file:///two", "name": "two"}]}),
        )
        .await;
        let request = peer.request("resources/templates/list").await;
        peer.reply(
            &request,
            json!({"resourceTemplates": [{"uriTemplate": "file:///{id}", "name": "by-id"}]}),
        )
        .await;
        for (uri, text) in [
            ("file:///one", "report".to_owned()),
            ("file:///two", "x".repeat(200)),
        ] {
            let request = peer.request("resources/read").await;
            assert_eq!(request["params"]["uri"], uri);
            peer.reply(&request, json!({"contents": [{"uri": uri, "text": text}]}))
                .await;
        }
        let request = peer.request("prompts/list").await;
        peer.reply(&request, json!({"prompts": [{"name": "summarize"}]}))
            .await;
        let request = peer.request("prompts/get").await;
        assert_eq!(request["params"]["arguments"], json!({"field": "rust"}));
        peer.reply(&request, json!({"messages": [{"role": "user", "content": {"type": "text", "text": "Summarize Rust."}}]})).await;
        let request = peer.request("prompts/get").await;
        peer.reply(&request, json!({"messages": [{"role": "user", "content": {"type": "text", "text": "x".repeat(200)}}]})).await;
    };
    tokio::join!(test_client, test_peer);
}

#[tokio::test]
async fn discovery_rejects_repeated_cursors_and_excess_entries() {
    let limits = McpLimits::default().with_max_prompts(1).unwrap();
    let (session, mut peer) =
        MockPeer::connect(McpSessionConfig::default().with_limits(limits)).await;
    let (result, ()) = tokio::join!(session.discover_tools(), async {
        for _ in 0..2 {
            let request = peer.request("tools/list").await;
            peer.reply(&request, json!({"tools": [], "nextCursor": "same"}))
                .await;
        }
    });
    assert!(matches!(result, Err(McpError::RepeatedCursor { .. })));
    let (result, ()) = tokio::join!(session.list_prompts(), async {
        let request = peer.request("prompts/list").await;
        peer.reply(
            &request,
            json!({"prompts": [{"name": "one"}, {"name": "two"}]}),
        )
        .await;
    });
    assert!(matches!(
        result,
        Err(McpError::EntryLimitExceeded { maximum: 1, .. })
    ));
}

#[tokio::test]
#[allow(deprecated)]
async fn configured_roots_and_bounded_elicitation_use_the_client_handler() {
    use crate::protocol::{ElicitRequestParams, ElicitResult, ElicitationAction, Root};

    let (sent, mut received) = tokio::sync::mpsc::channel(1);
    let config = McpSessionConfig::default()
        .with_roots([Root::new("file:///project").with_name("Project")])
        .with_call_timeout(STALL_TIMEOUT)
        .unwrap()
        .with_elicitation_handler(move |request, cancellation| {
            let sent = sent.clone();
            async move {
                assert!(matches!(
                    request,
                    ElicitRequestParams::FormElicitationParams { .. }
                ));
                sent.send(cancellation).await.unwrap();
                std::future::pending::<ElicitResult>().await
            }
        });
    let (io, mut peer) = MockPeer::setup();
    let (session, initialize) = tokio::join!(MockPeer::connect_io(io, config), peer.initialize());
    let session = session.unwrap();
    assert!(initialize["params"]["capabilities"]["roots"].is_object());
    assert!(initialize["params"]["capabilities"]["elicitation"]["form"].is_object());
    peer.send(json!({"jsonrpc": "2.0", "id": "roots", "method": "roots/list"}))
        .await;
    assert_eq!(
        peer.receive().await.unwrap()["result"]["roots"][0]["uri"],
        "file:///project"
    );
    peer.send(json!({"jsonrpc": "2.0", "id": "elicit", "method": "elicitation/create", "params": {
        "mode": "form", "message": "Choose a value", "requestedSchema": {"type": "object", "properties": {}}
    }})).await;
    let cancellation = timeout(TEST_TIMEOUT, received.recv())
        .await
        .unwrap()
        .unwrap();
    let result = peer.receive().await.unwrap();
    assert_eq!(result["id"], "elicit");
    assert_eq!(
        result["result"]["action"],
        serde_json::to_value(ElicitationAction::Cancel).unwrap()
    );
    assert!(cancellation.is_cancelled());
    session.close().await.unwrap();
}

#[tokio::test]
async fn side_effectful_internal_rpc_error_and_task_ack_are_indeterminate() {
    let (session, mut peer) = MockPeer::connect(trusted_config()).await;
    let set = bindings(&session, &mut peer).await;

    // Post-submission JSON-RPC internal error (-32603) on a side-effectful tool is indeterminate.
    let (error, ()) = tokio::join!(
        async {
            generate_text(LookupModel::new())
                .prompt("Look up Rust")
                .tool_set(set.clone())
                .await
                .unwrap_err()
        },
        async {
            let call = peer.expect_call().await;
            peer.send(json!({
                "jsonrpc": "2.0",
                "id": call["id"],
                "error": {"code": -32603, "message": "private-internal-crash"}
            }))
            .await;
        },
    );
    assert_eq!(
        IndeterminateEffect::from_error(&error)
            .expect(
                "internal RPC error after submission on side-effectful tool must be indeterminate"
            )
            .call_id,
        "call-1"
    );
    assert!(!format!("{error:?} {error}").contains("private-internal-crash"));

    // Asynchronous TaskAckResult is not a completed tool outcome.
    let (error, ()) = tokio::join!(
        async {
            generate_text(LookupModel::new())
                .prompt("Look up Rust")
                .tool_set(set)
                .await
                .unwrap_err()
        },
        async {
            let call = peer.expect_call().await;
            peer.reply(
                &call,
                json!({
                    "task": {
                        "taskId": "task-1",
                        "status": "working",
                        "createdAt": "2026-01-01T00:00:00Z",
                        "lastUpdatedAt": "2026-01-01T00:00:00Z"
                    }
                }),
            )
            .await;
        },
    );
    assert_eq!(
        IndeterminateEffect::from_error(&error)
            .expect("TaskAckResult must not be treated as tool success")
            .call_id,
        "call-1"
    );

    session.close().await.unwrap();
}

#[tokio::test]
#[allow(deprecated)]
async fn roots_handler_accounts_for_json_rpc_envelope_limit() {
    use crate::protocol::Root;

    // Bare `{"roots":[{"uri":"file:///a"}]}` is 31 bytes, while the full JSON-RPC envelope
    // `{"jsonrpc":"2.0","id":"roots-envelope","result":{"roots":[{"uri":"file:///a"}]}}` is 80 bytes.
    // Wait: McpLimits minimum max_message_bytes may be higher, so pad URI to cross the envelope boundary.
    let limits = McpLimits::default()
        .with_max_message_bytes(1024)
        .unwrap()
        .with_max_result_bytes(1024)
        .unwrap();
    let uri = format!("file:///{}", "a".repeat(990));
    let config = McpSessionConfig::default()
        .with_limits(limits)
        .with_roots([Root::new(uri)]);
    let (io, mut peer) = MockPeer::setup();
    let (session, _) = tokio::join!(MockPeer::connect_io(io, config), peer.initialize());
    let session = session.unwrap();
    peer.send(json!({"jsonrpc": "2.0", "id": "roots-envelope-limit", "method": "roots/list"}))
        .await;
    let reply = peer.receive().await.unwrap();
    assert_eq!(reply["id"], "roots-envelope-limit");
    assert!(
        reply["error"].is_object(),
        "roots reply exceeding max_message_bytes with JSON-RPC envelope must return bounded JSON-RPC error"
    );
    session.close().await.unwrap();
}

#[tokio::test]
async fn is_error_details_are_bounded_to_4kib_and_control_chars_sanitized() {
    let (session, mut peer) = MockPeer::connect(trusted_config()).await;
    let set = bindings(&session, &mut peer).await;
    let huge = format!("line1\x00\x1b[31m{}", "a".repeat(6000));
    let (outcome, ()) = tokio::join!(
        async {
            generate_text(LookupModel::new())
                .prompt("Look up Rust")
                .tool_set(set)
                .tool_outcome_policy(stop_on_failure())
                .await
                .unwrap()
        },
        async {
            let call = peer.expect_call().await;
            peer.reply(
                &call,
                json!({"isError": true, "content": [{"type": "text", "text": huge}]}),
            )
            .await;
        },
    );
    match stopped_tool_outcome(outcome) {
        ToolOutcome::ExecutionFailed {
            message,
            retryable,
            details,
        } => {
            assert!(!retryable);
            assert!(details.is_none());
            assert!(message.len() <= 4 * 1024);
            assert!(message.ends_with("..."));
            assert!(!message.contains('\x00'));
            assert!(!message.contains('\x1b'));
            assert!(message.starts_with("line1"));
        }
        other => panic!("expected ExecutionFailed, got {other:?}"),
    }
    session.close().await.unwrap();
    assert!(peer.receive().await.is_none());
}

#[tokio::test]
async fn discovered_tool_exposes_output_schema_and_multimodal_results_map_to_parts() {
    use base64::Engine as _;
    use siumai_core::{MediaData, ToolResultPart};

    let (session, mut peer) = MockPeer::connect(trusted_config()).await;
    let (catalog, ()) = tokio::join!(session.discover_tools(), async {
        let req = peer.request("tools/list").await;
        peer.reply(
            &req,
            json!({
                "tools": [{
                    "name": "lookup",
                    "description": "Lookup multimodal artifact",
                    "inputSchema": {
                        "type": "object",
                        "properties": {"key": {"type": "string"}},
                        "required": ["key"],
                        "additionalProperties": false
                    },
                    "outputSchema": {
                        "type": "object",
                        "properties": {"summary": {"type": "string"}},
                        "required": ["summary"]
                    }
                }]
            }),
        )
        .await;
    });
    let catalog = catalog.unwrap();
    assert_eq!(
        catalog.definitions()[0].output_schema(),
        Some(&json!({
            "type": "object",
            "properties": {"summary": {"type": "string"}},
            "required": ["summary"]
        }))
    );

    let set = catalog.into_tool_set();
    let png_bytes = vec![0x89, b'P', b'N', b'G'];
    let audio_bytes = vec![0x49, 0x44, 0x33, 0x04];
    let blob_bytes = vec![1_u8, 2, 3, 4];
    let png_b64 = base64::engine::general_purpose::STANDARD.encode(&png_bytes);
    let audio_b64 = base64::engine::general_purpose::STANDARD.encode(&audio_bytes);
    let blob_b64 = base64::engine::general_purpose::STANDARD.encode(&blob_bytes);

    let (result, ()) = tokio::join!(
        async {
            let model = siumai_core::testing::MockLanguageModel::new()
                .with_tool_call_id("call-1", "lookup", json!({"key": "rust"}))
                .with_text("received multimodal parts");
            generate_text(model)
                .prompt("Look up Rust")
                .tool_set(set.clone())
                .await
                .unwrap()
                .into_completed()
                .unwrap()
        },
        async {
            let call = peer.expect_call().await;
            peer.reply(
                &call,
                json!({
                    "content": [
                        {"type": "text", "text": "Here is the artifact"},
                        {"type": "image", "data": png_b64, "mimeType": "image/png"},
                        {"type": "audio", "data": audio_b64, "mimeType": "audio/mpeg"},
                        {"type": "resource", "resource": {"uri": "file:///note.txt", "text": "embedded text"}},
                        {"type": "resource", "resource": {"uri": "file:///data.bin", "mimeType": "application/octet-stream", "blob": blob_b64}}
                    ],
                    "structuredContent": {"summary": "done"}
                }),
            )
            .await;
        },
    );

    match &result.steps()[0].tool_results()[0].outcome {
        ToolOutcome::Parts { parts } => {
            assert_eq!(parts.len(), 6);
            assert!(
                matches!(&parts[0], ToolResultPart::Text { text } if text == "Here is the artifact")
            );
            assert!(matches!(
                &parts[1],
                ToolResultPart::Media(media)
                    if media.media_type == "image/png"
                        && matches!(&media.data, MediaData::Bytes(b) if b.as_ref() == png_bytes.as_slice())
            ));
            assert!(matches!(
                &parts[2],
                ToolResultPart::Media(media)
                    if media.media_type == "audio/mpeg"
                        && matches!(&media.data, MediaData::Bytes(b) if b.as_ref() == audio_bytes.as_slice())
            ));
            assert!(matches!(&parts[3], ToolResultPart::Text { text } if text == "embedded text"));
            assert!(matches!(
                &parts[4],
                ToolResultPart::Media(media)
                    if media.media_type == "application/octet-stream"
                        && matches!(&media.data, MediaData::Bytes(b) if b.as_ref() == blob_bytes.as_slice())
                        && media.name.as_deref() == Some("file:///data.bin")
            ));
            assert!(
                matches!(&parts[5], ToolResultPart::Json { value } if *value == json!({"summary": "done"}))
            );
        }
        other => panic!("expected ToolOutcome::Parts, got {other:?}"),
    }

    // Oversized multimodal result fails cleanly against max_result_bytes.
    let small_limits = McpLimits::default().with_max_result_bytes(16).unwrap();
    let (small_session, mut small_peer) =
        MockPeer::connect(trusted_config().with_limits(small_limits)).await;
    let small_set = bindings(&small_session, &mut small_peer).await;
    let big_b64 = base64::engine::general_purpose::STANDARD.encode(vec![7_u8; 64]);
    let (outcome, ()) = tokio::join!(
        async {
            generate_text(LookupModel::new())
                .prompt("Look up Rust")
                .tool_set(small_set)
                .tool_outcome_policy(stop_on_failure())
                .await
                .unwrap()
        },
        async {
            let call = small_peer.expect_call().await;
            small_peer
                .reply(
                    &call,
                    json!({"content": [{"type": "image", "data": big_b64, "mimeType": "image/png"}]}),
                )
                .await;
        },
    );
    assert!(matches!(
        stopped_tool_outcome(outcome),
        ToolOutcome::ExecutionFailed { .. }
    ));

    small_session.close().await.unwrap();
    session.close().await.unwrap();
    assert!(peer.receive().await.is_none());
}
