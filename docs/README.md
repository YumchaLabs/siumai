# Siumai Documentation

This directory separates durable repository documentation from task-scoped plans and historical
research. A file's location alone does not make it current authority; use the status and ownership
rules below before relying on it.

## Current authority

| Area | Document | Status |
|---|---|---|
| Getting started | [Workspace README](../README.md), [facade guide](../siumai/README.md) | `0.14.0` quickstart, eight-family dual-namespace selectors, streaming audio, remote catalog, and Cargo features |
| Repository working rules | [AGENTS.md](../AGENTS.md) | Current |
| Contributor guide | [CONTRIBUTING.md](../CONTRIBUTING.md) | Current provider and validation checklist |
| Architecture | [Architecture overview](architecture/overview.md) | Current crate ownership and dependency flow |
| Public API | [Public API and ergonomics](architecture/public-api.md) | Family calls, typed hubs, agents, middleware, testing, and integrations |
| Registry | [Registry contract](architecture/registry.md) | Current local-routing contract |
| Transport and security | [Transport contract](architecture/transport-contract.md) | Accepted contract with implementation status by boundary |
| Provider/host ownership | [ADR 0010](adr/0010-provider-plane-and-host-control-plane.md) | Accepted |
| Provider identity and registration | [ADR 0013](adr/0013-provider-identity-and-family-registration.md) | Accepted |
| Typed Siumai provider hub | [ADR 0020](adr/0020-typed-siumai-provider-hub.md) | Accepted, supersedes ADR 0019 on the `Siumai` entry point |
| Provider support claims | [Support policy](providers/support-policy.md) | Current claim policy, provider inventory, and exact API modes |
| Model advisories | [Model advisories](providers/model-advisories.md) | Dated model hints and lifecycle evidence |
| OpenAI GPT-6.3 Astra | [GPT-6.3 Astra guide](providers/openai-astra.md) | Dated Responses direct audio, `video_read`, native continuation, and experimental Persistent Reasoning |
| Compatible endpoints | [OpenAI-compatible guide](providers/openai-compatible.md) | 13 presets, custom HTTP(S) origins, and troubleshooting |
| Gemini API | [Gemini API guide](providers/google.md) | Dated Interactions, Generate Content, and resource evidence |
| Gemini on Vertex AI | [Vertex Gemini guide](providers/google-vertex-gemini.md) | Standard and Express setup, token rotation, and family support |
| Claude on Vertex AI | [Vertex Anthropic guide](providers/google-vertex-anthropic.md) | Project-scoped Anthropic Messages evidence |
| Amazon Bedrock | [Amazon Bedrock guide](providers/amazon-bedrock.md) | Converse, InvokeModel embeddings, credential rotation, and Agent Runtime Rerank |
| Other provider guides | [Cohere](providers/cohere.md), [DeepSeek](providers/deepseek.md), [MiniMax](providers/minimax.md) | Dated provider/API-mode and resource evidence |
| Breaking API migration | [0.13.0 to 0.14.0](migration/v0.14.md), [0.12.x to 0.13.0](migration/v0.13.md), [0.11.0 to 0.12.0](migration/v0.12.md) | `0.14.0` retired compatibility removals and relay stream resilience, plus earlier guides |
| Migrating from other SDKs | [From Vercel AI SDK, rig, and async-openai](migration/from-other-sdks.md) | Side-by-side API mapping, failover, deferred tools, and gateway patterns |
| Release process | [Releasing](releasing.md) | Current manual workflow and known release-plz restart limitation |

## Examples

From the workspace root, use `cargo check -p siumai --example NAME --no-default-features --features FEATURES`.
Replace `check` with `run` to execute an example. Use the credentials or local service listed in
the example when it makes a live model call. Run `python -B scripts/test-workspace.py examples`
to compile every facade example with its declared feature set.

| Example | Required features | Shows |
|---|---|---|
| [`quickstart`](../siumai/examples/quickstart.rs) | `openai,runtime` | OpenAI text and streaming with lazy selection |
| [`structured_and_tools`](../siumai/examples/structured_and_tools.rs) | `openai,runtime,json-schema,macros` | Typed tools and object output |
| [`ollama_local`](../siumai/examples/ollama_local.rs) | `ollama,runtime` | A language call to a local Ollama server |
| [`provider_switching`](../siumai/examples/provider_switching.rs) | `openai,anthropic,google,runtime` | Shared call shape for three providers |
| [`registry_and_builder`](../siumai/examples/registry_and_builder.rs) | `openai,ollama,registry` | Typed provider hubs, local route lookup, and Registry default middleware layering |
| [`axum_ui_stream`](../siumai/examples/axum_ui_stream.rs) | `openai,server-ui` | Axum chat endpoint for Vercel AI SDK `useChat` (zero downstream protocol codecs) |
| [`multimodal_and_embeddings`](../siumai/examples/multimodal_and_embeddings.rs) | `openai,runtime` | Media input, concurrent chunked embeddings, and cosine similarity |
| [`all_modalities`](../siumai/examples/all_modalities.rs) | `openai,cohere` | Live OpenAI `gpt-image-2.6-sunburst` generation, buffered speech, `gpt-transcribe`, and Cohere `rerank-v5.0-fast` |
| [`agent_delegation_and_state`](../siumai/examples/agent_delegation_and_state.rs) | `runtime,macros` | Offline state injection, specialist delegation, and conversation history |
| [`middleware_and_testing`](../siumai/examples/middleware_and_testing.rs) | `runtime` | Offline guardrail, cache, telemetry, tracing, and stream rechunking |
| [`anthropic_and_ui_approval_gateway`](../siumai/examples/anthropic_and_ui_approval_gateway.rs) | `server,runtime` | Local Anthropic JSON/SSE and Vercel UI approval routes with fixture models |
| [`vertex_gemini`](../siumai/examples/vertex_gemini.rs) | `google-vertex-gemini,runtime` | Offline Standard and Express handle construction with `global` for Standard `gemini-3.6-flash`, token rotation, and lazy selectors |
| [`tool_repair_and_multimodal_output`](../siumai/examples/tool_repair_and_multimodal_output.rs) | `runtime,json-schema,macros` | Offline multimodal `ToolOutput::parts`, `AddToolInputExamplesMiddleware`, `repair_tool_call` + `InvalidArgumentsPolicy::Recoverable`, and incremental `RunStream::element_stream()` |
| [`streaming_audio_and_catalog`](../siumai/examples/streaming_audio_and_catalog.rs) | `deepgram-streaming,elevenlabs-streaming` | Offline Deepgram/ElevenLabs streaming audio binding (`StreamingSpeechModel` / `StreamingTranscriptionModel`) and `RemoteModelCatalog` `probe_connection` / `list_models` |

For live Vertex Gemini calls, check the model's availability in your project and location.
[Vertex Gemini guide](providers/google-vertex-gemini.md#standard-mode)

Task plans may describe temporary migration work and acceptance criteria. While a plan is active,
checkpoint notes may be recorded there for traceability. Once a task completes, the plan is a
task-scoped record, not standing repository authority; durable outcomes belong in architecture,
ADRs, provider evidence, migration guidance, or the changelog.

## Document ownership

- `architecture/` explains current or accepted system boundaries and public API shape. Each retained
  document must state whether it is current, accepted-but-not-fully-implemented, or historical.
- `adr/` records accepted durable decisions and their trade-offs. Superseded decisions should be
  removed when their remaining rationale has been incorporated into current architecture docs.
- `providers/` owns support-claim policy, dated official evidence, fidelity/stability declarations,
  and the provider/family/API-mode support matrix.
- `migration/` is user-facing guidance for released breaking changes, not an internal task journal.
- `plans/` contains active task authority only. Completed plans may be removed once their durable
  decisions and migration guidance have been captured elsewhere.

## Historical material

Obsolete alignment reports, workstream journals, and source-layout snapshots are intentionally kept
in Git history instead of the active documentation tree. Do not recreate task journals as standing
repository documentation. Move durable decisions into ADRs, current boundaries into architecture
documents, and dated provider evidence into provider support documentation.

When code, tests, and documentation disagree, identify the owning contract before editing. Prefer
accepted ADRs and current architecture/provider documents over historical parity notes, and keep
the implementation, executable contracts, and user-facing documentation consistent.
