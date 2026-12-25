# `siumai-mcp`

`siumai-mcp` connects to Model Context Protocol servers over stdio or Streamable HTTP. An
`McpSession` manages the connection, negotiates protocol compatibility using
`ProtocolVersion::LATEST_WITH_INITIALIZE` (`2025-11-25`), and exposes server information, tools,
resources, and prompts. Hosts control tool approval, effect, concurrency, and recovery policy.

## Quickstart

`McpSession::connect_stdio` requires host approval for tools by default. To run a specific trusted
tool without prompting, set a policy for its remote name before connecting.

```rust,no_run
use siumai_mcp::{McpSession, McpSessionConfig, McpToolPolicy};
use siumai_runtime::{ModelSource, generate_text};

async fn lookup(model: impl ModelSource) -> Result<String, Box<dyn std::error::Error>> {
    let config = McpSessionConfig::default()
        .with_tool_policy("lookup", McpToolPolicy::trusted_auto_approved())?;
    let session = McpSession::connect_stdio_with_config("my-mcp-server", ["--stdio"], config)
        .await?;
    let tools = session.discover_tools().await?.into_tool_set();
    let outcome = generate_text(model)
        .prompt("Look up the Rust entry.")
        .tool_set(tools)
        .await?;
    Ok(outcome.into_completed()?.text().to_owned())
}
```

A catalog exposes `McpToolDefinition` entries (including optional `output_schema()`) and a
fingerprint. `into_tool_set()` is the runtime projection. Bindings keep the session alive and can
be reused across runs. Rediscover tools after a `notifications/tools/list_changed` notification
invalidates the catalog. `close()` closes all handles and waits for cleanup. Dropping the last
handle starts asynchronous cleanup.

Use `server_info()` and `capabilities()` to inspect the handshake. Use `list_resources()`,
`list_resource_templates()`, `read_resource()`, `list_prompts()`, and `get_prompt()` to access
bounded native MCP results. The `protocol` module exposes the corresponding `rmcp` model types.
`McpSessionConfig::with_roots` configures Roots on peers that support the legacy capability.
`with_elicitation_handler` lets a host handle form and URL elicitations, with one active callback
per session and a deadline for each callback.

## Configuring stdio child processes

Use `McpStdioConfig` with `McpSession::connect_stdio_config` when a local MCP server needs
explicit environment variables (stored in `SecretString` and redacted from `Debug`), an isolated
environment (`with_clear_env(true)`), a custom working directory (`with_cwd`), or bounded stderr
capture (`McpStdioStderr::{Inherit, Null, PipedBounded}`):

```rust,no_run
use siumai_mcp::{McpSession, McpStdioConfig, McpStdioStderr, McpToolPolicy};

async fn connect_local() -> Result<McpSession, siumai_mcp::McpError> {
    let config = McpStdioConfig::new("my-mcp-server", ["--stdio"])
        .with_cwd("/srv/mcp-workspace")
        .with_env("API_TOKEN", "secret-token")?
        .with_stderr(McpStdioStderr::piped_default())?
        .with_tool_policy("lookup", McpToolPolicy::read_only_auto_approved())?;
    let session = McpSession::connect_stdio_config(config).await?;
    let _stderr_tail: Option<String> = session.sensitive_stderr_excerpt();
    Ok(session)
}
```

`McpStdioStderr::piped_default()` drains child stderr continuously into a bounded 64 KiB tail
buffer (`DEFAULT_STDIO_STDERR_BYTES`) so the child process can never deadlock on a full pipe.
Inspect the captured tail explicitly via `McpSession::sensitive_stderr_excerpt()`.

## Streamable HTTP routing and dynamic auth

`McpHttpConfig` combines origin credentials, endpoint policy, transport route, session limits, tool
policy, and deadlines. HTTPS is the default. A host can explicitly allow plain HTTP for a literal
loopback address with `McpHttpEndpointPolicy::AllowHttpLoopback`.

```rust,no_run
use std::sync::Arc;
use std::time::Duration;
use async_trait::async_trait;
use secrecy::SecretString;
use siumai_core::Error;
use siumai_mcp::{
    HttpTransportRoute, McpHttpAuthProvider, McpHttpConfig, McpLimits, McpSession,
};

struct OAuthProvider;

#[async_trait]
impl McpHttpAuthProvider for OAuthProvider {
    async fn bearer_token(&self) -> Result<SecretString, Error> {
        Ok(SecretString::from("access-token"))
    }

    async fn refresh_after_unauthorized(&self) -> Result<SecretString, Error> {
        Ok(SecretString::from("refreshed-access-token"))
    }
}

async fn connect() -> Result<McpSession, siumai_mcp::McpError> {
    let config = McpHttpConfig::new("https://mcp.example.com/mcp")
        .with_auth_provider(Arc::new(OAuthProvider))?
        .with_route(HttpTransportRoute::Direct)
        .with_limits(McpLimits::default().with_max_resources(64)?)
        .with_connect_timeout(Duration::from_secs(5))?
        .with_discovery_timeout(Duration::from_secs(10))?
        .with_call_timeout(Duration::from_secs(30))?;
    McpSession::connect_http(config).await
}
```

Use `with_bearer_token` for a static bearer token, `with_auth_provider` for dynamic OAuth 2.0
tokens with automatic single-retry refresh on HTTP `401 Unauthorized` (across POST, GET/SSE, and
DELETE without marking a pre-execution `401` as dispatched), or `with_header` for custom origin
API keys and headers. The builder validates header names and values, reserves transport and `mcp-*`
headers, and keeps credential values out of default diagnostics. Static bearer tokens, dynamic auth
providers, and an explicit `Authorization` header are mutually exclusive.

The selected route applies to POST, GET/SSE, and DELETE. `SystemProxy` delegates ambient proxy
selection to `reqwest`, and `Direct` bypasses ambient proxies. `TrustedConnect` validates the proxy
and trusts it for destination resolution. Proxy Basic credentials are sent during CONNECT with a
TLS proxy, and origin credentials are sent inside the tunnel.

## Deadlines, cancellation, and tool outcomes

Connection, discovery, and call deadlines default to 15, 15, and 60 seconds. One discovery deadline
covers all pages. Supply `CallOptions` through `with_connect_options` or a session operation's
`*_with_options` method to apply cancellation or an earlier deadline. Tool bindings inherit the
runtime invocation's cancellation token.

Cancelling or timing out a single in-flight request is **non-destructive**: `siumai-mcp` sends a
per-request MCP `notifications/cancelled` notification to the server (with a bounded 500 ms send
timeout) while keeping the shared `McpSession`, stdio child process, and concurrent sibling
requests alive. Call `session.close().await` (or drop all session and tool handles) to tear down
the connection and reap an attached stdio process.

Discovered schemas are compiled locally under size, depth, and node limits. The schema compiler
accepts bounded, acyclic local JSON Pointer references. The runtime validates tool arguments before
host approval and dispatch. Remote annotations remain descriptive.

- **Pre-dispatch errors**: a local argument error, policy denial, or interruption before transport
  submission leaves the tool undispatched (`EffectCertainty::NotDispatched`).
- **Preserved `isError` messages**: a `CallToolResult` with `is_error == Some(true)` extracts text
  and embedded text resource messages, strips control characters, bounds the message to 4 KiB, and
  returns `ToolOutput::recoverable_error(message)` so the model can inspect the error and recover.
- **Multimodal tool outputs**: when a successful `CallToolResult` contains image, audio, embedded
  resource, or resource link content, `siumai-mcp` validates MIME types, decodes base64 payloads
  within `McpLimits::max_result_bytes()`, and returns `ToolOutput::parts(Vec<ToolResultPart>)`
  (appending `structured_content` as a JSON part when present). Text-only results return
  `ToolOutput::value(...)`.
- **JSON-RPC and post-dispatch failures**: pre-execution JSON-RPC errors (`-32700`, `-32600`,
  `-32601`, `-32602`) and read-only JSON-RPC errors return `ToolOutput::recoverable_error`. Losing
  a result after submission or receiving a side-effecting server error produces
  `EffectCertainty::Indeterminate`; the transport never replays the call.

Progress notifications with a matching request token become `RunEvent::ToolProgress` on the
runtime stream. Use `subscribe_progress()` for a bounded session-level feed.
