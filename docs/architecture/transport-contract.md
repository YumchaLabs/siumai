# Transport Contract

- Status: Current repository contract
- Date: 2026-12-10
- Owner: `siumai-transport`

## Purpose

Provider transports are a security and lifecycle boundary, not a collection of
HTTP helpers. Authenticated provider HTTP calls use one closed route choice:
`SystemProxy` (environment proxy with guarded direct fallback, the developer-friendly
default), `Direct` (`strict_direct()`, strict no-proxy networking with local DNS and
peer validation), or an explicit trusted CONNECT tunnel. Provider-returned resources
use a separate structurally unauthenticated, Direct-only path.

Protocol crates still own request/response codecs, provider error envelopes, and
stateful stream decoders. Provider crates own credentials, signing, operation
replay declarations, stable request validation, and typed options. Mutable model
lifecycle or capability advice is not transport or request-execution authority.

## Provider HTTP Settings And Routes

`siumai-transport` owns the cloneable `ProviderHttpTransportSettings` value. Facade users reach the
same type as `siumai::transport::ProviderHttpTransportSettings`; the facade's `transport` feature
owns that curated namespace, and every facade provider feature activates it.

The value configures provider-owned stateless HTTP limits, provider retry policy, connect/call/read
timeouts, one synchronous payload-free attempt observer, and one `HttpTransportRoute`. Every
configured provider and both compatibility engines accept it through
`with_http_transport_settings(...)`.

The following authorities deliberately remain separate inputs and cannot be overridden through
provider options or request bodies:

- endpoint policy and the exact credential audience;
- credential and signing application;
- DNS resolution and provider retry classification;
- per-operation replay proof;
- the relative request target, headers, and rebuildable body.

A composite provider may clone one `ProviderTransport` only across branches with the same exact
endpoint, credential audience and auth/signing owner, settings including route, and network
mechanism. Different technical identities use different transports even when they share one
provider name.

`HttpTransportRoute::SystemProxy` is the developer-friendly default: when standard
environment proxy variables (`HTTP_PROXY`, `HTTPS_PROXY`, `ALL_PROXY`, `NO_PROXY`)
match the provider origin, requests route through that environment proxy (delegating
destination DNS and peer selection to the configured proxy); whenever no proxy applies
or `NO_PROXY` matches, requests connect directly with full local `EndpointConfig` DNS
and peer validation. Provider transport captures these variables when building its HTTP client. With
`REQUEST_METHOD` set, HTTP proxy selection reads `CGI_HTTP_PROXY` in place of `HTTP_PROXY`.
`NO_PROXY` supports IPv6 address matching. Hardened multi-tenant deployments use
`ProviderHttpTransportSettings::strict_direct()` (`HttpTransportRoute::Direct`), which
ignores environment proxies completely. A custom endpoint remains a caller-selected
reverse-gateway destination with its own endpoint and replay audience; it is not a forward proxy.
`HttpTransportRoute::trusted_connect(ProxyEndpoint)` instead selects one separately validated
forward proxy for a public HTTPS provider origin. A public proxy must use HTTPS. An explicitly
granted local proxy may use HTTP or HTTPS, but a cleartext proxy cannot carry Basic credentials.

Callers needing custom TLS roots, mTLS identity, or pool tuning while keeping Siumai's
security invariants intact should use `ProviderHttpTransportSettings::with_tls_config(HttpClientTlsConfig)`,
which exposes only safe TLS and connection-pool options so DNS resolution, `.redirect(Policy::none())`,
`.referer(false)`, `.retry(never())`, and proxy routing remain structurally unbypassable.
An unmanaged prebuilt `reqwest::Client` via `with_trusted_client(TrustedHttpClient::new(...))` cannot be combined with
`Direct` (`strict_direct()`), `TrustedConnect`, or `with_tls_config(...)`.

## Provider-Author Transport Assembly

Compatibility engines share the configured-versus-prebuilt transport lifecycle through the
experimental `siumai_transport::experimental::provider_author::ProviderTransportSource`. A
configured source consumes one complete `ProviderTransportBuilder`, applies the final complete
`ProviderHttpTransportSettings` snapshot, and builds the transport synchronously. A prebuilt source
reuses its existing `ProviderTransport`; any settings override is rejected at consuming resolution
before endpoint comparison. The source is single-use and performs no DNS or network I/O.

Resolution compares the typed `EndpointConfig` base URL and `EndpointPolicy` using transport-owned
normalization, path, query, trailing-slash, and default-port semantics. It proves only that the
transport can serve the expected address and policy. Provider crates still decide whether a
transport is a complete compatible runtime identity, including credential audience, authentication
or signing owner, settings, retry and replay declarations, provider identity, and network
mechanism. The source accepts none of those provider authorities and maps only its closed settings,
endpoint, or underlying transport configuration errors.

This seam is for the OpenAI-compatible and Anthropic-compatible provider authors today. It is not
re-exported from the transport root, facade, or preludes; promotion requires a third independent
consumer with the same invariant.

## Authenticated API Calls

`ProviderTransport` is built once per exact configured HTTP runtime identity and cloned into
lightweight model handles. Construction is synchronous and creates one shared client, connection
pool, settings snapshot, queue, and in-flight limit.

Every call supplies an immutable `RequestPlan`:

- a relative `RequestTarget` that cannot change origin or escape the base path;
- non-credential headers that cannot override transport-owned fields;
- a closed rebuildable body (`Empty`, bounded bytes/JSON, or deterministic multipart);
- one closed `ReplaySafety` proof.

Authentication is applied inside the transport after the final target and body are
known. An `AuthApplier` may produce sensitive headers or bounded secret query
parameters for signing/API-key protocols. It cannot change host, length, transfer
encoding, proxy authentication, or the credential audience.

The Siumai-built client explicitly disables:

- automatic redirects;
- automatic referer forwarding;
- reqwest's protocol-level retry policy;
- environment proxy discovery when `Direct` or `TrustedConnect` is selected (while `SystemProxy`
  honors `HTTP_PROXY`/`HTTPS_PROXY`/`ALL_PROXY`/`NO_PROXY` and falls back to guarded direct
  connections whenever no proxy applies).

This keeps the library's attempt budget authoritative. Direct mode does not discover or honor
environment proxy variables. Trusted CONNECT mode configures exactly one explicit proxy;
it does not consult the environment or turn the proxy into a second retry, redirect, or request
interception layer.

## Replay

The default proof is `Never`. A request that may have reached the service is not
replayed merely because no response or stream event was observed.

`SemanticallyIdempotent` is used only when repeating the remote operation has the
same effect. `IdempotencyKey` is used only for a provider-documented header and a
rebuildable body. The transport creates a fresh key when `execute` starts, reuses
it byte-for-byte across that call's attempts, and never stores it in `RequestPlan`.

Network failures, one supported 401 credential refresh, 429 responses, and selected transient 5xx
responses consume the same total-attempt budget. `CallOptions::with_max_attempts` supplies a caller
ceiling for each logical provider HTTP call; `without_retry()` is the one-attempt convenience. The
effective budget is the minimum of provider policy and caller cap. `ReplaySafety::Never` forbids
replaying ambiguous post-submission failures (transport failures, 408, 500, 502, 504), declining
them with `RetryLimit::ReplaySafety`, while permitting bounded retries of explicit pre-execution
rejections (`401` with credential refresh, `425`, `429`, `503`, `529`) within the attempt budget.
A caller cap never creates an idempotency key or expands replay safety on ambiguous failures. Once
a byte stream is returned, the transport never replays or reconnects it. Protocol-specific resume
is a separate experimental operation.

`RetryPolicy::max_server_delay` is independent of local exponential `max_backoff`. Standard
`Retry-After` advice above that ceiling, or advice that would reach or exceed the remaining call
deadline, declines the retry and returns the current typed failure. Transport never retries earlier
than the server requested.

## Call Timing

`CallOptions::with_timeout` records a relative timeout. It starts when the outer public family call
or runtime run accepts the options, not when the options value is constructed. That boundary calls
`CallOptions::resolve_deadline()` once, clears the relative form, and propagates the resulting
absolute deadline unchanged through validation, queueing, authentication refresh, retry backoff,
stream establishment, runtime steps, and structured-output repair. When an absolute deadline is
also present, the earlier deadline wins. Zero or platform-unrepresentable durations fail with a
typed input error before network submission.

The fluent language, embedding, image, image-edit, speech, transcription, rerank, and video
builders start their timeout on execution. Lazy selector resolution and typed provider option
binding are deferred until execution so building a call with `.with_provider_option(...)` does not
eagerly read process environment variables.

Every Siumai-owned family implementation and wrapper performs this idempotent resolution. Because
the family traits are open, a third-party implementation must invoke the public helper at its own
outer call boundary; Siumai does not claim to enforce that behavior in external implementations.

## Endpoints And DNS

Credentials are bound to an exact scheme, normalized host, and effective port.
Trailing-dot hosts, user information, fragments, absolute request targets,
backslashes, and path traversal segments are rejected.

`EndpointConfig::custom(url)` selects `TrustedCustom` for one developer-authorized HTTP(S)
origin. It permits any resolved address without requiring the application to classify public,
loopback, private, link-local, or shared networks. This is a host trust decision, not an SSRF
defense: it includes metadata addresses. Unvalidated tenant/request configuration and tool/model
output must not enter this constructor. HTTP exposes content and credentials in cleartext;
prefer HTTPS. TLS certificate verification is not disabled.

`EndpointConfig::public_or_loopback(url)` selects the loopback grant for `localhost` or any
IPv4/IPv6 loopback address. Other targets use the public HTTPS policy. The facade's concise
OpenAI-compatible constructor uses this policy.

`Official` requires an `OfficialOrigin` created from provider-owned static metadata and an exact
scheme/host/port match.
Both `Official` and `PublicCustom` require HTTPS and globally routable DNS answers. `LocalExplicit`
permits HTTP/HTTPS only for one exact caller-selected grant: loopback, RFC 1918 or IPv6 ULA,
link-local, or RFC 6598 shared address space (`100.64.0.0/10`). Grants do not imply adjacent scopes.

Every policy is applied in reqwest's actual connector resolver, not through a disconnected
preflight. `TrustedCustom` intentionally imposes no IP-class restriction; the other policies retain
their connect-time filtering and DNS-rebinding protection. Exact connector hostname, nonempty DNS
answers, URL-selected ports, literal-IP peer identity, and connected-peer validation remain
enforced for all policies. The authorization does not transfer to a provider-returned URL.

See [ADR-0022](../adr/0022-trusted-custom-provider-origins.md) for the trust distinction and
[the self-hosted guide](../providers/openai-compatible.md) for the ordinary application path.

Direct mode resolves and validates the provider endpoint and connected peer locally. Trusted
CONNECT mode transfers destination DNS resolution and destination peer selection to the trusted
proxy: Siumai instead resolves and validates the proxy endpoint and its connected peer. The
logical provider URL, exact credential audience, CONNECT authority, inner TLS hostname and
certificate verification, redirect policy, replay proof, deadlines, and resource bounds remain
authoritative inside Siumai.

`TrustedCustom` is not a proxy policy and cannot be used as a CONNECT destination policy, even for
an HTTPS URL that looks public. Proxy construction accepts only `PublicCustom` or `LocalExplicit`;
CONNECT destinations require HTTPS and a policy that enforces public addresses. Applications using
CONNECT must explicitly retain the appropriate restrictive provider endpoint policy.

Proxy and provider authentication are separate phases. Siumai applies an optional bounded
`ProxyBasicCredential` only while negotiating CONNECT with the proxy audience. Provider
authentication is applied only to the tunneled request after inner TLS succeeds, and a provider
authorization value is never copied into the CONNECT request. The Basic credential is an immutable
configuration snapshot; rotate it by rebuilding the configured provider rather than by installing
a callback or global credential store.

WebSocket endpoints use the same address policy while preserving `ws`/`wss` as a
distinct credential audience. `WebSocketTransport` owns resolution, direct TCP
connection to a validated address, peer verification, TLS/SNI, authentication,
handshake, message limits, admission permits, I/O deadlines, and drop cancellation.
It does not expose separate resolve/connect validation steps that callers could
forget or reorder.

An explicit `WebSocketEndpoint::new(..., EndpointPolicy::TrustedCustom)` applies the same origin
trust decision only to `ws`/`wss` URLs. HTTP, HTTPS, FTP, and other schemes are rejected before any
connection. Existing WebSocket constructors and MCP endpoint policies are unchanged, and selecting
a custom HTTP origin never infers a WebSocket/session endpoint.

## Attempt Observation

The observer is read-only, synchronous, bounded, and payload-free. One opaque `TransportCallId`
correlates the complete attempt loop without carrying provider, model, route, account, tenant, URL,
query, header, credential, prompt, tool, request-body, response-body, or provider-error data. A host
that needs attribution wraps the observer per configured provider and attaches its own context
outside `TransportEvent`; transport does not invent that identity.

The lifecycle is exact:

1. `AttemptBudgetResolved` reports configured and effective attempt budgets and the limiting
   authority.
2. Each submission emits `AttemptStarted`, followed by `ResponseHeadReceived` when applicable.
3. A retry emits either `RetryScheduled` or `RetryDeclined` with structural reason and delay.
4. Exactly one `AttemptLoopFinished` reports response return, stream establishment, failure,
   cancellation, or timeout.

For buffered calls, observation ends when the bounded response is ready to return. For streaming
calls, it ends when the byte stream is established. Later body consumption, protocol decoding, and
semantic stream termination are outside the HTTP attempt observer.

## Resources

`ResourceDownloader` cannot receive an `AuthApplier` or an external `reqwest::Client`.
It follows redirects manually within a fixed budget, validates each new URL and DNS
answer, disables proxy/referer/retry behavior, and never copies provider credentials.
Its URL constructors reject `TrustedCustom`, including for inline data; provider endpoint trust
cannot become download authority. Public resource URLs still require HTTPS and public addresses.
Resources authorized through any `LocalExplicit` grant keep redirects on the exact
original scheme, normalized host, and effective port. Same-origin redirects remain
available, while a loopback, private, link-local, or RFC 6598 response cannot pivot
to another local service or downgrade its scheme. Public resource redirects remain
subject to validation on every hop.
Network and data URLs share the decompressed response-byte limit and the same
admission controls. Data URLs are decoded in bounded blocking work that observes
cancellation and deadlines while retaining its permits. Declared media type and
independently sniffed media type are returned as evidence rather than silently
trusted.

Provider response URLs must enter this downloader by default. A provider resource
that genuinely requires authentication must instead be modeled as an exact-origin
typed API operation; suffix matching and query-key forwarding are forbidden.

`ProviderHttpTransportSettings` never propagates implicitly into this downloader, provider
WebSocket/Realtime sessions, media sessions, jobs, or MCP. OpenAI Realtime and Responses WebSocket
retain their dedicated limits and connect/session/I/O/turn timeouts. Alibaba video materialization
retains dedicated Direct-only download limits and connect/download/read timeouts. These controls
remain independent because their lifecycle and trust boundary differ from stateless provider HTTP.

## WebSocket Dependency Logging

The experimental WebSocket features use tungstenite 0.30, whose debug/trace records can contain
handshake headers, credential query parameters, message payloads, and close reasons. Siumai's
own redacted types cannot sanitize records emitted internally by that dependency. Applications
using these features must configure their logger to keep the `tungstenite` and
`tokio_tungstenite` targets at `info` or lower verbosity, including when installing a bridge
between `log` and `tracing`.

Siumai does not enable `log/max_level_*` or change the global logger: those features affect
the entire host application and can conflict with the host's selected static logging level.
This is a known dependency limitation for experimental WebSocket sessions, independent of
ordinary HTTP/SSE execution and Siumai's payload-free attempt observer.

## Limits And Cancellation

`TransportLimits` bounds request bodies, decompressed responses, headers, frames,
events, multipart parts, redirects, queued calls, connections, and in-flight work.
Queues use bounded admission and cancellation-aware semaphore waits. Buffered calls
hold their permits until the response body is fully consumed. Established streams
own their response, cancellation child, and permits; drop cancels the child and
releases all resources without creating a detached reader task.

Provider HTTP calls have a finite default total deadline and a per-read idle
timeout; explicit earlier call deadlines still win. WebSocket sessions likewise
have finite session and per-I/O defaults. Builders may tune these values but reject
zero durations. Limit validation also rejects capacities above hard safety ceilings
before semaphore or buffer construction.

Default diagnostics include only fixed public messages and allowlisted bounded headers. Credential
headers use `HeaderValue::set_sensitive(true)`. Provider credentials, endpoint queries, response
bodies, prompts, and tool input/output never appear in ordinary `Debug`, `Display`, serialized
errors, or observer events. Raw bodies, headers, signed URLs, and underlying errors require explicit
sensitive access and are captured only within fixed limits.

## MCP transport

MCP applies the same ownership rules at its integration boundary. Streamable HTTP defaults to
`SystemProxy` and delegates ambient proxy selection to reqwest. The host can select `Direct` to
ignore ambient proxies, or configure one explicit trusted CONNECT proxy with
`McpHttpConfig::with_route(...)`. MCP owns its HTTPS endpoint policy, origin
bearer authentication, message limits, session lifecycle, and never-replay behavior. POST,
GET/SSE, and DELETE/session-close requests all use the selected route. Proxy Basic authentication
is sent during CONNECT and MCP-origin authentication is sent inside the tunnel. Rotating proxy
credentials requires opening a new `McpSession` with updated `McpHttpConfig`. Configure HTTP
routes and limits through `McpHttpConfig`. Provider transport settings and credentials apply
only to provider requests.

Streamable HTTP disables automatic redirects, client retries, and rmcp session reinitialization.
JSON responses and error bodies are byte-bounded before decoding.
SSE and stdio messages are incrementally bounded before protocol materialization.
Backend errors cross the public API through static operation phases, with their
original source available only through the explicit sensitive accessor. Progress
notifications use a bounded broadcast queue; queue lag is observable, but a
drained long-lived session is never poisoned by a lifetime notification counter.
The current runtime executor boundary does not pass a cancellation token into an
MCP call, and rmcp's high-level tool helper does not expose its request handle;
therefore cancellation after dispatch is recorded as indeterminate rather than
being treated as proof that replay is safe.

The explicit CONNECT route accepts a validated proxy for public HTTPS origins, with optional
Basic proxy authentication over TLS. Its support scope covers this wire contract. Environment
proxy selection belongs to `SystemProxy`. WebSocket sessions and external resource downloads use
separate direct connections.

## Framing Boundary

SSE, JSONL, and WebSocket utilities enforce UTF-8/message boundaries, frame size,
aggregate event size, and event count. They do not recognize provider terminal
markers, translate tool events, repair JSON, or select a decoder by provider ID.
OpenAI, Anthropic, Gemini, and other protocols each retain one state machine and one
finish path above this layer.

## Migration State

This crate is the target transport contract for provider implementations. Provider packages use the
shared HTTP settings and transports or a narrowly documented provider-owned transport when a
protocol cannot fit the shared contract. Keep HTTP route selection, credential audiences, proxy
and origin authentication, cancellation, retry budgets, observation, and resource limits at their
owning transport boundaries. Deterministic fixtures cover the bounded CONNECT wire contract for
public HTTPS destinations.
