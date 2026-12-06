use std::{sync::Arc, time::Duration};

use async_trait::async_trait;
use rmcp::transport::async_rw::AsyncRwTransport;
use serde_json::{Value, json};
use siumai_core::{
    CallOptions, ContentPart, Error, LanguageCallError, LanguageCompletionReason, LanguageModel,
    LanguageRequest, LanguageResponse, LanguageStream, Message, MessageRole, Model,
    ModelDescriptor, ModelFamily, ModelId, ProviderId, ToolCall, ToolOutcome, Usage,
};
use siumai_runtime::tool::{ApprovalPolicy, EffectCertainty, ToolExecutionError};
use siumai_runtime::{Tool, generate_text};
use tokio::io::{
    AsyncBufReadExt, AsyncWriteExt, BufReader, DuplexStream, Lines, ReadHalf, WriteHalf,
};
use tokio::time::timeout;

use crate::{McpClient, McpClientConfig, McpError};

const TEST_TIMEOUT: Duration = Duration::from_secs(5);
const LOOKUP_PROMPT: &str = "Look up the value for rust.";
const LOOKUP_RESULT: &str = "Value from the MCP peer";

struct MockPeer {
    requests: Lines<BufReader<ReadHalf<DuplexStream>>>,
    responses: WriteHalf<DuplexStream>,
}

impl MockPeer {
    async fn connect(config: McpClientConfig) -> (McpClient, Self) {
        let (client_io, server_io) = tokio::io::duplex(4096);
        let (reader, writer) = tokio::io::split(server_io);
        let mut peer = Self {
            requests: BufReader::new(reader).lines(),
            responses: writer,
        };
        let (reader, writer) = tokio::io::split(client_io);
        let transport = AsyncRwTransport::new(reader, writer);
        let (client, ()) = tokio::join!(McpClient::connect(transport, config), peer.initialize());
        (client.expect("established in-memory MCP connection"), peer)
    }

    async fn initialize(&mut self) {
        let request = self.request("initialize").await;
        self.reply(
            &request,
            json!({
                "protocolVersion": request["params"]["protocolVersion"],
                "capabilities": {"tools": {"listChanged": true}},
                "serverInfo": {"name": "mock-peer", "version": "1"}
            }),
        )
        .await;
        self.request("notifications/initialized").await;
    }

    async fn list_tools(&mut self) {
        let request = self.request("tools/list").await;
        self.reply(
            &request,
            json!({"tools": [{
                "name": "lookup",
                "description": "Look up a value by key",
                "inputSchema": {
                    "type": "object",
                    "properties": {"key": {"type": "string"}},
                    "required": ["key"]
                }
            }]}),
        )
        .await;
    }

    async fn call_tool(&mut self) {
        let request = self.request("tools/call").await;
        assert_eq!(request["params"]["name"], "lookup");
        assert_eq!(request["params"]["arguments"], json!({"key": "rust"}));
        self.reply(
            &request,
            json!({"content": [{"type": "text", "text": LOOKUP_RESULT}]}),
        )
        .await;
    }

    async fn receive(&mut self) -> Option<Value> {
        timeout(TEST_TIMEOUT, self.requests.next_line())
            .await
            .expect("MCP request or disconnect before deadline")
            .expect("read MCP peer stream")
            .map(|line| serde_json::from_str(&line).expect("valid MCP message"))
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
            .expect("write MCP peer stream");
    }
}

struct LookupModel(ModelDescriptor);

impl LookupModel {
    fn new() -> Self {
        Self(ModelDescriptor::new(
            ProviderId::new("mock-peer").expect("valid provider id"),
            ModelId::new("lookup-model").expect("valid model id"),
            ModelFamily::Language,
        ))
    }
}

impl Model for LookupModel {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.0
    }
}

#[async_trait]
impl LanguageModel for LookupModel {
    async fn generate(
        &self,
        request: LanguageRequest,
        _options: CallOptions,
    ) -> Result<LanguageResponse, LanguageCallError> {
        let [tool] = request.tools.as_slice() else {
            panic!("expected one model-visible tool");
        };
        assert_eq!(tool.name(), "lookup");

        let (part, reason) = if let [prompt] = request.messages.as_slice() {
            assert_eq!(prompt, &Message::user(LOOKUP_PROMPT));
            let call = ToolCall::local("call-1", "lookup", json!({"key": "rust"}))
                .expect("valid lookup call");
            (
                ContentPart::ToolCall(call),
                LanguageCompletionReason::ToolCalls,
            )
        } else {
            let message = request.messages.last().expect("tool result message");
            assert_eq!(message.role(), MessageRole::Tool);
            let [part] = message.content() else {
                panic!("expected one tool result part");
            };
            let ContentPart::ToolResult(result) = part.content() else {
                panic!("expected a tool result");
            };
            assert_eq!(result.call_id, "call-1");
            let ToolOutcome::Success { value } = &result.outcome else {
                panic!("expected a successful MCP result");
            };
            let text = value["content"][0]["text"]
                .as_str()
                .expect("MCP text result")
                .to_owned();
            (ContentPart::Text { text }, LanguageCompletionReason::Stop)
        };
        Ok(
            LanguageResponse::completed(vec![part], reason, Usage::default())
                .expect("valid mock model response"),
        )
    }

    async fn stream(
        &self,
        _request: LanguageRequest,
        _options: CallOptions,
    ) -> Result<LanguageStream, Error> {
        Err(Error::unsupported("mock model only supports generation"))
    }
}

#[tokio::test]
async fn catalog_and_client_project_discovered_tools() {
    let config = McpClientConfig::default().with_namespace("demo").unwrap();
    let (client, mut peer) = MockPeer::connect(config).await;
    let (catalog, ()) = tokio::join!(client.discover_tools(), peer.list_tools());
    let catalog = catalog.unwrap();
    let bindings = catalog.tool_set();
    let expected = bindings.get("demo__lookup").unwrap();
    assert_eq!(expected.approval_policy(), ApprovalPolicy::Required);

    let [projected]: [Tool; 1] = catalog.to_v2_tools().try_into().unwrap();
    assert!(
        projected
            .try_into_binding()
            .unwrap()
            .same_instance(expected)
    );

    let (tools, ()) = tokio::join!(client.tools(), peer.list_tools());
    let [tool]: [Tool; 1] = tools.unwrap().try_into().unwrap();
    assert_eq!(
        tool.try_into_binding().unwrap().identity(),
        expected.identity()
    );

    let (tool_set, ()) = tokio::join!(client.tool_set(), peer.list_tools());
    assert_eq!(tool_set.unwrap().fingerprint(), bindings.fingerprint());
}

#[tokio::test]
async fn into_tools_runs_in_generate_text_and_rejects_a_changed_catalog() {
    let (client, mut peer) = MockPeer::connect(McpClientConfig::trusted_local()).await;
    let state = Arc::clone(&client.inner.state);
    let (tools, ()) = tokio::join!(client.into_tools(), peer.list_tools());
    let tools = tools.unwrap();

    let (result, ()) = tokio::join!(
        async {
            generate_text(LookupModel::new())
                .prompt(LOOKUP_PROMPT)
                .tools(tools.clone())
                .await
        },
        peer.call_tool(),
    );
    let result = result.expect("generate_text executes the MCP tool and reads its result");
    assert_eq!(result.text(), LOOKUP_RESULT);
    assert_eq!(result.steps().len(), 2);
    assert_eq!(result.tool_results().len(), 1);

    peer.send(json!({"jsonrpc": "2.0", "method": "notifications/tools/list_changed"}))
        .await;
    timeout(TEST_TIMEOUT, async {
        while !state.catalog_is_stale() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("client handles the list-changed notification");

    let error = timeout(TEST_TIMEOUT, async {
        generate_text(LookupModel::new())
            .prompt(LOOKUP_PROMPT)
            .tools(tools)
            .await
    })
    .await
    .expect("stale call is rejected without a round trip")
    .unwrap_err();
    let failure = error
        .sensitive_source()
        .and_then(|source| source.expose().downcast_ref());
    assert!(matches!(
        failure,
        Some(ToolExecutionError::ExecutorFailed {
            message,
            retryable: false,
            certainty: EffectCertainty::KnownNotApplied,
            ..
        }) if message == &McpError::CatalogFingerprintMismatch.to_string()
    ));
    assert!(
        peer.receive().await.is_none(),
        "peer disconnects without a stale tool call"
    );
}

#[tokio::test]
async fn into_tool_set_retains_the_session_until_release() {
    let (client, mut peer) = MockPeer::connect(McpClientConfig::trusted_local()).await;
    let (tool_set, ()) = tokio::join!(client.into_tool_set(), peer.list_tools());
    let tool_set = tool_set.unwrap();
    assert_eq!(tool_set.len(), 1);

    let (result, ()) = tokio::join!(
        async {
            generate_text(LookupModel::new())
                .prompt(LOOKUP_PROMPT)
                .tool_set(tool_set)
                .await
        },
        peer.call_tool(),
    );
    assert_eq!(result.unwrap().text(), LOOKUP_RESULT);
    assert!(peer.receive().await.is_none());
}

#[tokio::test]
async fn http_quickstarts_require_https_even_for_loopback() {
    let url = "http://127.0.0.1:3000/mcp";
    assert!(matches!(
        McpClient::http(url).await,
        Err(McpError::EndpointNotAllowed)
    ));
    assert!(matches!(
        McpClient::http_with_bearer(url, "test-token").await,
        Err(McpError::EndpointNotAllowed)
    ));
}
