# `siumai-mcp`

`siumai-mcp` connects to Model Context Protocol servers over stdio or Streamable HTTP. A
`McpSession` manages the connection and exposes server information, tools, resources, and prompts.
Hosts control tool approval, effect, concurrency, and recovery policy.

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

A catalog exposes tool definitions and a fingerprint. `into_tool_set()` is the runtime projection.
Bindings keep the session alive and can be reused across runs. Rediscover tools after a
`notifications/tools/list_changed` notification invalidates the catalog. `close()` closes all
handles and waits for cleanup. Dropping the last handle starts asynchronous cleanup.

Use `server_info()` and `capabilities()` to inspect the handshake. Use `list_resources()`,
`list_resource_templates()`, `read_resource()`, `list_prompts()`, and `get_prompt()` to access
bounded native MCP results. The `protocol` module exposes the corresponding rmcp types.
`McpSessionConfig::with_roots` configures Roots on peers that support the legacy capability.
`with_elicitation_handler` lets a host handle form and URL elicitations, with one active callback
per session and a deadline for each callback.

## Streamable HTTP routing

`McpHttpConfig` combines origin credentials, endpoint policy, transport route, session limits, tool
policy, and deadlines. HTTPS is the default. A host can explicitly allow plain HTTP for a literal
loopback address with `McpHttpEndpointPolicy::AllowHttpLoopback`.

```rust,no_run
use std::time::Duration;
use siumai_mcp::{HttpTransportRoute, McpHttpConfig, McpLimits, McpSession};

async fn connect(token: String) -> Result<McpSession, siumai_mcp::McpError> {
    let config = McpHttpConfig::new("https://mcp.example.com/mcp")
        .with_bearer_token(token)?
        .with_route(HttpTransportRoute::Direct)
        .with_limits(McpLimits::default().with_max_resources(64)?)
        .with_connect_timeout(Duration::from_secs(5))?
        .with_discovery_timeout(Duration::from_secs(10))?
        .with_call_timeout(Duration::from_secs(30))?;
    McpSession::connect_http(config).await
}
```

Use `with_header` for origin API keys or an explicit `Authorization` scheme. The builder validates
header names and values, reserves transport headers, and keeps credential values out of default
diagnostics. Configure one `Authorization` value, either through a bearer token or a header.

The selected route applies to POST, GET/SSE, and DELETE. `SystemProxy` delegates ambient proxy
selection to `reqwest`, and `Direct` bypasses ambient proxies. `TrustedConnect` validates the proxy
and trusts it for destination resolution. Proxy Basic credentials are sent during CONNECT with a
TLS proxy, and origin credentials are sent inside the tunnel. Rotate credentials by connecting a
new session.

## Deadlines and tool outcomes

Connection, discovery, and call deadlines default to 15, 15, and 60 seconds. One discovery deadline
covers all pages. Supply `CallOptions` through `with_connect_options` or a session operation's
`*_with_options` method to apply cancellation or an earlier deadline. Tool bindings inherit the
runtime invocation's cancellation token. Interrupting a submitted request shuts down the shared
session, which also terminates and reaps an attached stdio process.

Discovered schemas are compiled locally under size, depth, and node limits. The schema compiler
accepts bounded, acyclic local JSON Pointer references. The runtime validates tool arguments before
host approval and dispatch. Remote annotations remain descriptive.

- A local argument error, policy denial, or interruption before transport submission leaves the
  tool undispatched.
- A JSON-RPC error or `isError` result produces a sanitized, non-retryable tool outcome.
- Losing the result after submission produces `EffectCertainty::Indeterminate` when the effect
  cannot be established. The transport never replays the call.

Progress notifications with a matching request token become `RunEvent::ToolProgress` on the
runtime stream. Use `subscribe_progress()` for a bounded session-level feed.

## Migrating from 0.11

Replace `McpClient` with `McpSession` and configure stdio through `McpSessionConfig`. For HTTP,
build `McpHttpConfig` and call `McpSession::connect_http`. Replace the old tool export methods with
`session.discover_tools().await?.into_tool_set()` and pass the result to `.tool_set(...)`.
