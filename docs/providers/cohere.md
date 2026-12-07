# Cohere Provider Support

- Provider identity: `cohere`
- Technical platform: `public-api`
- Portable families: Language, Embedding, and Rerank
- Provider-native surface: model-less v2 audio transcription
- Protocol: `cohere-native`
- API modes: `v2-chat` for Language and `v2` for Embedding and Rerank
- Chat, embedding, and rerank evidence verified: 2026-12-07
- Owning crate: `siumai-providers-compat` (feature `cohere`, facade feature `cohere`)

Known model constants and the provider profile catalog are dated ergonomic hints, not execution
allowlists. Private, proxied, and future model identifiers remain valid when their requests can be
encoded by the v2 wire contract.

## v2 Chat

Use `CohereProvider::language(model)` for buffered generation and SSE streaming through
`POST /v2/chat`. The configured provider's registration includes Language, Embedding, and Rerank.
Current Chat model hints include `command-a-plus-05-2026` and `command-a-03-2025`.
[Model advisories](model-advisories.md)

Bind `CohereChatOptions` from `siumai_providers_compat::cohere::provider_options` with
`CallOptions::with_provider_options_for`. The codec supports function tools and tool results,
thinking with an optional token budget, document grounding, and JSON object output with an
optional object schema. Calls that supply tools or documents must omit `response_format` and
`safety_mode`. Schema-constrained tool calls use the experimental `strict_tools` option.
Use the `CohereToolPlan` message annotation to replay a returned native `tool_plan`.
[Cohere Chat v2 reference](https://docs.cohere.com/v2/reference/chat)

## Embedding output dimensions

Cohere's v2 Embed reference documents `output_dimension` as an optional integer with the exact
values `256`, `512`, `1024`, and `1536`. It also describes the current product availability as
Embed v4 and newer. Siumai treats the four-value domain as a stable wire invariant while leaving
model availability to Cohere and the host application.

The provider therefore:

- encodes an explicit valid dimension for known, private, or future model identifiers;
- rejects values outside the documented four-value domain before transport;
- rejects a conflict between portable `EmbeddingRequest::dimensions` and typed Cohere options;
- verifies that every returned float vector matches the requested dimension.

This boundary deliberately does not infer eligibility from a model-name prefix or copy Cohere's
current catalog into runtime validation. Cohere remains authoritative and may reject a valid wire
value for a model or account that does not offer the product capability.

## Rerank

Use `CohereProvider::reranker(model)` for `POST /v2/rerank`. `CohereRerankOptions` exposes
`max_tokens_per_doc` and `priority`. The refreshed catalog includes `rerank-v5.0-pro` and
`rerank-v5.0-fast`. [Cohere Rerank v2 reference](https://docs.cohere.com/v2/reference/rerank)

## Audio transcription

`provider.transcriptions()` exposes Cohere's synchronous `POST /v2/audio/transcriptions`
operation as a provider-owned resource rather than inventing a model identifier that the upstream
request does not have. `CohereTranscriptionRequest` requires an explicit open language value,
accepts the documented MP3, WAV, FLAC, AAC, M4A, and OGG media families, supports the documented
`0..=1` temperature range, and limits the complete audio input to 25 MB before multipart
encoding. Submission is never automatically replayed because a successful request may be
billable even when its response is lost.

The response is returned through Siumai's standard `TranscriptionResponse`; Cohere currently
provides only the final text, so language, duration, confidence, segments, and usage remain absent
or unknown instead of being synthesized from the request.

## Evidence

| Exact slice | Verified | Official source |
|---|---|---|
| v2 Chat generation and streaming | 2026-12-07 | [Cohere Chat v2 reference](https://docs.cohere.com/v2/reference/chat) |
| v2 Embed request and `output_dimension` values | 2026-12-07 | [Cohere Embed v2 reference](https://docs.cohere.com/v2/reference/embed) |
| v2 Rerank request and ranked results | 2026-12-07 | [Cohere Rerank v2 reference](https://docs.cohere.com/v2/reference/rerank) |
| Model IDs and lifecycle advisories | 2026-12-07 | [Cohere models](https://docs.cohere.com/docs/models), [Deprecations](https://docs.cohere.com/docs/deprecations) |
| Model-less v2 audio transcription multipart request and text response | 2026-08-15 | [Cohere Create Transcription](https://docs.cohere.com/reference/create-audio-transcription) |
