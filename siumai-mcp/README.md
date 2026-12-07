# `siumai-mcp`

`siumai-mcp` provides lifecycle-safe Model Context Protocol client and tool bindings for Siumai.
It bounds discovery and messages, keeps remote annotations non-authoritative, and preserves
explicit host approval, concurrency, and recovery policy.

## Quickstart

Use `stdio_trusted` when you trust the local command and want its tools to run without per-call
approval. Pass the discovered tools directly to `generate_text` or `Agent::builder`.

```rust,no_run
use siumai_mcp::McpClient;
use siumai_runtime::{ModelSource, generate_text};

async fn lookup(model: impl ModelSource) -> Result<String, Box<dyn std::error::Error>> {
    let tools = McpClient::stdio_trusted("my-mcp-server", ["--stdio"])
        .await?
        .into_tools()
        .await?;
    let result = generate_text(model).prompt("Look up the Rust entry.").tools(tools).await?;
    Ok(result.text)
}
```

`stdio`, `http`, and `http_with_bearer` require host approval for tools by default. Both HTTP
shortcuts require HTTPS. For a trusted server on a literal loopback address, use `from_http`
with `McpClientConfig::trusted_local()` to allow plain HTTP and opt into tool auto-approval.

Use `client.tools().await?` to keep a client handle for rediscovery or explicit shutdown.
Use `tool_set` or `into_tool_set` with the runtime's `.tool_set(...)` builder. Nonempty tool
collections keep the shared session alive through their bindings. A `tools/list_changed`
notification invalidates the active catalog, so rediscover live tools before running them again.

## Streamable HTTP routing

Streamable HTTP MCP uses `HttpTransportRoute::SystemProxy` by default and delegates ambient proxy
selection to `reqwest`. A host may instead select `HttpTransportRoute::Direct` to ignore ambient
proxies, or configure one explicit trusted CONNECT route. Route construction validates
configuration only and performs no network I/O:

```rust
use siumai_mcp::{HttpTransportRoute, McpClientConfig, ProxyEndpoint};

let route = HttpTransportRoute::trusted_connect(
    ProxyEndpoint::https("https://proxy.example.com")?,
);
let config = McpClientConfig::default().with_http_transport_route(route);

let _ = config;
# Ok::<(), Box<dyn std::error::Error>>(())
```

Pass the configuration to `McpClient::from_http` only when the host is ready to connect. The same
route is applied to POST, GET/SSE, and DELETE/session-close requests. Stdio MCP ignores the route.

The route changes network reachability only. MCP retains its own endpoint policy, origin bearer
authentication, message limits, session lifecycle, and never-replay behavior. It does not accept
provider HTTP settings, provider credentials, provider authentication, or provider retry policy.

## Trust and credentials

`SystemProxy` delegates ambient proxy selection to `reqwest`. Direct mode validates the MCP origin
DNS answers and connected peer locally. Trusted CONNECT mode instead validates the proxy endpoint
and peer, then trusts that proxy for destination DNS/peer selection. The logical MCP URL, inner TLS
hostname and certificate, origin authentication, bounds, and session lifecycle remain authoritative.

An optional `ProxyBasicCredential` is bounded, header-safe, and sent only during CONNECT to the
proxy audience. MCP-origin bearer authentication is sent only inside the tunnel. The proxy
credential is an immutable configuration snapshot; rotate it by rebuilding `McpClientConfig` and
connecting a new `McpClient`.

## Deliberate limits

The implemented claim is bounded CONNECT routing for public HTTPS MCP origins alongside default
`SystemProxy` and strict `Direct` routing. It is not certification for a named enterprise proxy
product. Environment proxy selection belongs to `SystemProxy`; the explicit CONNECT route does not
provide SOCKS, PAC, opaque or bearer/Negotiate/NTLM/Kerberos proxy authentication, URL-userinfo
credentials, raw client/custom-fetch injection, custom proxy CA or mTLS configuration, WebSocket
proxying, stdio proxying, or arbitrary-URL routing. A public proxy must use HTTPS. An explicitly
granted local cleartext proxy must be unauthenticated.
