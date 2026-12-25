# Provider Support Policy

This document defines what Siumai means when it claims support for a provider. Provider-owned
profiles preserve the exact verification dates of individual protocol, resource, and model claims.
Provider-owned catalogs carry dated [model lifecycle advice](model-advisories.md), and unknown IDs
remain valid input.

## Claim scope

Every model-family claim is scoped by:

```text
provider + technical_platform + family + protocol + api_mode + fidelity + stability + evidence
```

Provider-native resources, sessions, and jobs use the same identity and evidence fields but name a
native surface. Each `native` or `verified-compatible` claim carries an official source and
verification date through a provider-owned profile or support manifest.

Profiles and manifests are evidence surfaces, not executable capability authorities. Registry uses
only the selected registration's exact scope and family factory. Concrete providers own stable
request-shape validation, while mutable capability and lifecycle facts remain remote or host-owned.
A custom endpoint may expose generic claims or an explicitly identified empty manifest when Siumai
makes no named support assertion.

A broad provider name alone is not a support claim. For example, a native language
implementation does not imply native image or realtime support, and a cloud-hosted
deployment may differ from the provider's first-party platform.

Custom endpoints and generic compatibility configurations never inherit official fidelity or
named-model support merely because they use a branded provider builder. A custom service is generic
until the caller supplies a separately verified profile.

Account entitlement, commercial region availability, quotas, pricing, compliance, health, default
models, and fallback policy are host control-plane facts and are not part of a Siumai support claim.
When a remote API requires a caller-selected region, project, workspace, or deployment to address
or sign a request, Siumai models that value only as technical addressing context. It does not infer
that a model is commercially available there or publish an exhaustive region/deployment inventory.

### Upstream lifecycle evidence

`ApiStability` describes the stability of Siumai's public surface. It is independent from the
optional upstream evidence fields carried by `VerificationEvidence` and
`NativeVerificationEvidence`:

| Field | Meaning |
|---|---|
| `upstream.maturity` | Normalized provider maturity such as `stable`, `preview`, `beta`, or `experimental`. |
| `upstream.support_status` | Normalized provider status such as `active`, `legacy`, `deprecated`, or `retired`. |
| `upstream.official_label` | The provider's wording when normalization would lose useful meaning. |

Each field is independently optional. A missing value means that the cited official source does
not make that assertion; it is not a claim that the surface is active or stable. Siumai never
infers upstream state from model names, recommendation prose, or the absence of a deprecation
notice, and these fields never act as runtime capability or routing authority.

### Completion labels

Current support and migration material uses three exact completion labels:

- `claimed slice complete` means the named family, API mode, resource, session, or job slice has the
  documented implementation and deterministic fixtures for this release;
- `provider platform complete` means every material product surface of a provider is covered;
- `intentionally deferred` names a known surface that remains outside the current claim.

Siumai currently makes `claimed slice complete` claims only. It does not make a `provider platform
complete` claim for any provider. The non-claims in the facade inventory are `intentionally
deferred`, not implied defects in the implemented slice.

## Current facade surface

Siumai `0.13.0` (updated `2026-12-25`) exposes the provider slices below through typed `Siumai`
construction and curated provider namespaces. Every row describes a `claimed slice complete`. The
last column lists `intentionally deferred` surfaces. Account and model availability remain host
inputs.

| Facade feature | Public scope | `intentionally deferred` |
|---|---|---|
| `openai` | Native Responses and Chat Completions with `ToolSpec::strict`, multimodal `ToolOutcome::Parts`, typed web search (including automatic `web_search_call.results` inclusion for image search and typed result inspection), client `tool_search_call` / `custom_tool_call` `ToolCalls` termination, Responses message `phase` / `ResponsesMessagePhase`, reasoning, and caching controls (`OpenAiResponsesOptions` and `OpenAiChatCompletionsOptions` builders). [GPT-6.3 Astra direct audio, video understanding (`video_read`), and native HTTP continuation](openai-astra.md) on Responses; [Persistent Reasoning](openai-astra.md#persistent-reasoning-beta) is experimental. Text embeddings, image generation (with model-specific GIF, SVG, and `svg_usage` metadata) and image editing (`openai::image_edit`, including GPT Image 2.6 `complexity` and SVG author options), buffered speech with `SpeechRequest::instructions` and custom voice IDs, and final-result transcription with typed keyword, language, chunking, and speaker-reference controls. Provider-owned Responses, Conversations, Files, Batches, Vector Stores, Models (`OpenAiModels` + `RemoteModelCatalog`), and inherent `OpenAiProvider::skills()` slices. | Image streaming, realtime transcription inside the buffered final-result adapter (use `openai-realtime`), vector store search or file batches, and ZIP skill upload. |
| `openai-realtime` | Experimental native Realtime Conversation, Realtime Translation, and Realtime Transcription (`wss://api.openai.com/v1/realtime?intent=transcription`, `OpenAiProvider::realtime_transcription`, `OpenAiRealtimeRoute::Transcription`, `gpt-live-transcribe`) bootstrap and WebSocket session transports. | A stable provider-neutral realtime conversation family. |
| `openai-responses-websocket` | Experimental provider-owned persistent Responses WebSocket sessions over the official OpenAI endpoint. | A provider-neutral session family, concurrent turns on one connection, or an official claim for caller-controlled endpoints. |
| `anthropic` | Native Messages with Claude 5.6 advisories and policy, typed thinking (`ThinkingDisplay::{Summarized, Omitted, Updates, Titles}`, `ThinkingBlockBinding`, `BetweenTools`) and effort, compaction and replay, `ToolSpec::{strict, input_examples, allowed_callers}`, `GenerationConfig::top_k`, multimodal `ToolOutcome::Parts`, truncated streaming tool-call preservation (`decode_truncated_tool_call`), versioned hosted tools including `AnthropicTool::CodeExecution20260521` / `ToolCaller::CodeExecution20260521`, `mcp_tool_listing` replay, and explicit `mcp-client-*` beta resolution. Anthropic-owned Files, Message Batches (with `AnthropicBatchResultBody::decode_message`), token counting, Models (`AnthropicModels` + `RemoteModelCatalog`), and Skills metadata/version CRUD with bounded multipart uploads. | Agents/Sessions, OpenAI-shaped language modes, hidden batch polling or result-count reconciliation, client-side ZIP inspection, and Skill version-content download. |
| `google` | Stable-v1 Interactions language (including `gemini-helium`, typed service tier, thinking, hosted tools including `GeminiInteractionsMcpServerTool` / `McpServer`, and video `processing`), plus Interactions image generation. Explicit Legacy Generate Content (including request-level `cacheControl`, video `mediaProcessing`, recursive `$ref` tool-response wrapping, `skip_thought_signature_validator` replay, `GenerationConfig` penalties/`top_k`, and multimodal `ToolOutcome::Parts`), text embedding, single-content v1beta multimodal embedding, buffered v1beta speech (`SpeechRequest::instructions`, WAV and PCM for Gemini 3.8 TTS), Files metadata + resumable `GeminiFiles::upload` and `wait_until_active`, v1beta CachedContents lifecycle, v1beta Models (`GeminiModels` + `RemoteModelCatalog`), portable Veo `VideoModel` (`google::video` / `GeminiProvider::video`), and provider-owned Veo `GeminiVeo` submit/status. | Multimodal batch embedding, stored/background Interactions lifecycle resources, Live sessions, GCS File registration, and Veo extension or broad reference-image workflows. |
| `google-vertex-gemini` | Standard Generate Content and SSE with OAuth 2.0 and dynamic `401` token refresh (`VertexGeminiTokenSource`), including `gemini-helium`, request-level `cacheControl`, and video `mediaProcessing`; text embedding (`:predict`); image generation via `:generateContent` for `gemini-*` models (`VertexGeminiImageOptions`) alongside Imagen `:predict`; portable Veo `VideoModel` (`vertex_gemini::video`, `:predictLongRunning` + `:fetchPredictOperation`, `VertexVeoOptions`); plus key-authenticated Express Generate Content and SSE. | Vertex `embedContent`, Express embedding/image/video, or a Vertex media catalog. |
| `google-vertex-anthropic` | Verified Anthropic Messages on the caller-selected Vertex project and location, including Claude 5.6 advisories, typed reasoning and `ThinkingBlockBinding`, caching, strict structured output, on-demand compaction, and Vertex billing/attribution `labels`. | Vertex Gemini/media APIs and an SDK-maintained region/model catalog. |
| `aws-bedrock` | Native Converse and ConverseStream with Claude 5.6 advisories, adaptive/manual/`BetweenTools` thinking, `BedrockThinkingDisplay`, effort, beta controls, `BedrockProvider::language_with_family` (`BedrockModelFamily`) ARN hints, Nova v1 `nova_top_k`, service tier, performance latency, `video/*` media parts, `s3://` image/video/document sources (`BedrockS3SourceAnnotation`), auto-deduplicated document names, `ToolSpec::strict`, multimodal `ToolOutcome::Parts`, and AWS endpoint env fallbacks. InvokeModel text embeddings, image generation (`TEXT_IMAGE`), and image editing (`bedrock::image_edit`). Native Agent Runtime `POST /rerank` with SigV4 and explicit pagination. [Amazon Bedrock guide](amazon-bedrock.md) | AWS credential discovery, control-plane resources, and other model-specific InvokeModel codecs. |
| `alibaba` | Verified Qwen Chat Completions (including video, `input_audio`, and `preserve_thinking`), Responses, and Anthropic-compatible Messages, native text embeddings, `ALIBABA_API_KEY` / Singapore fallback, safe raw body overlays, and experimental Wan / HappyWan video jobs (with reference audio, edit/extend task types, `return_last_frame`, and `mov` output). | Complete Anthropic parity, a separate DashScope provider identity, and business-region routing. |
| `moonshotai` | Verified Moonshot AI Kimi Chat Completions with typed thinking controls, reasoning effort mapping, MFJS schema normalization, safe raw body overlays, Partial Mode, and Files lifecycle. | Kimi Batch, token estimation, and Formula. |
| `volcengine` | Verified ARK Chat Completions and Responses (including `VolcengineRegion::BytePlusSoutheast`) with typed reasoning controls, safe raw body overlays, portable and provider-native image generation, Remote MCP, and typed video tasks (including Seedance 2.6/2.5 hints, `4k` resolution, `omni_reference_task_type`, and `mov` output). | Account-specific ARK deployments and media features outside the implemented Image and Video slices. |
| `openai-compatible` | Explicit generic-compatible configuration for caller-owned endpoints (`OpenAiCompatibleProvider::{custom, custom_endpoint, language, embedding, image}` and `Siumai::builder().openai_compatible_endpoint`) with default `reasoning_content`/`reasoning` decoding, multi-turn `reasoning_content` replay, public `ChatCompletionsDialect` customization (`ContentThinkingMode`, `ReasoningTokenAccounting`, `with_multipart_tool_results`), and `RemoteModelCatalog` (`GET /models`). | Named-provider fidelity, model advice, or native-provider resources. |
| `anthropic-compatible` | Explicit generic-compatible Messages configuration for caller-owned endpoints with lenient default `MessagesDecodeMode`, explicit `mcp-client-*` beta handling, and `RemoteModelCatalog` (`GET /models`). | Named-provider fidelity, model advice, or native-provider resources. |
| `groq` | Verified Chat Completions and Responses with typed browser search, code execution, Remote MCP controls, and safe raw body overlays. Final-result transcription, buffered Orpheus speech, and provider-owned URL-audio transcription and translation. | Files, Batch, and live audio sessions. |
| `xai` | Responses-primary language with explicit Chat Completions, mode-specific hosted tools, and safe raw body overlays. Portable image generation, buffered speech, and final transcription, plus Files lifecycle and typed video jobs. | Realtime, Batch, and image/video editing. |
| `minimax` | Verified Messages, Chat Completions (with incremental `reasoning_details` streaming), and bounded Responses with typed thinking, service tiers, and safe raw body overlays. Portable image generation including H3 and buffered speech, plus native files, H3 video tasks, music, input-token counting, and voice lifecycle. | WebSocket speech streaming and hidden polling workflows. |
| `deepseek` | Verified Chat Completions, Responses, and Anthropic-compatible Messages with bounded Flash image input and safe raw body overlays. Explicit experimental beta Chat supports strict tools and assistant prefix. | Non-language products and image input through beta Chat. |
| `cohere` | Native v2 Chat (`POST /v2/chat`) with streaming, tools, `CohereChatOptions` (typed thinking, `citation_options`, `documents`, `strict_tools`, `priority`), multimodal `ToolOutcome::Parts`, inline image data-URI encoding, and structured output. Native v2 Embedding, Rerank, portable modeled `TranscriptionModel` (`cohere::transcription`) and model-less `CohereTranscriptions`, plus v1 Models (`CohereModels` + `RemoteModelCatalog`). | Streaming transcription. |
| `deepgram` | Native final-result prerecorded transcription (with audio intelligence, entities, paragraphs, and speaker-label metadata) and buffered Aura speech. | Real-time WebSocket streaming (enable `deepgram-streaming`), Voice Agent sessions, and management REST APIs. |
| `deepgram-streaming` | Native `StreamingTranscriptionModel` over Deepgram Live (`/v1/listen`) and Flux (`/v2/listen`) WebSockets, and `StreamingSpeechModel` over Deepgram Aura WebSocket TTS (`/v1/speak`). | Voice Agent sessions and management REST APIs. |
| `elevenlabs` | Native buffered single-voice speech synthesis and final-result batch transcription (including `character_cost`, `transcription_id`, and word `logprob` provider metadata). | Streaming speech and realtime transcription (enable `elevenlabs-streaming`), Conversational Agents, Music, Sound Effects, and broad resource clients. |
| `elevenlabs-streaming` | Native `StreamingSpeechModel` over ElevenLabs WebSocket `stream-input` and HTTP chunked `/stream`, plus `StreamingTranscriptionModel` over Scribe Realtime WebSockets (`/v1/speech-to-text/realtime`). | Conversational Agents, Music, Sound Effects, and broad resource clients. |
| `openrouter` | Chat Completions with default replayable `reasoning_details`, typed provider routing, up to 16 fallback models, reasoning, transforms, usage controls, `:online`/`@preset/` tool-suppression guards, and `.with_endpoint` / `.with_chat_dialect`. | Other model families and other OpenRouter API modes. |
| `azure-openai` | Deployment-bound Language, Embedding, Image, Speech, and Transcription with API key or Microsoft Entra ID auth (`AzureCredential`, `AzureTokenProvider` with automatic `401` refresh), `.with_endpoint(AzureEndpoint)` and `.with_chat_dialect`, and `SpeechRequest::instructions`. Resource `/openai/v1` supports explicit Responses alongside default Chat Completions and `RemoteModelCatalog` (`GET /openai/v1/models`). Legacy deployment URLs support Speech when `api-version >= 2025-04-01`. | Responses and model listing on legacy deployment routes, and Speech on legacy `api-version < 2025-04-01` (such as `2024-10-21`). |
| `mistral` | Chat Completions with default `ContentThinkingMode::MistralContentBlocks`, typed chat options, text embeddings, final-result audio transcription, and `.with_endpoint` / `.with_chat_dialect`. | Streaming transcription and non-text embedding input. |
| `perplexity` | Default Agent API (`POST /v1/agent`, `PerplexityApiMode::Agent`) with tool suppression (`CallOptions::with_tools_disabled(true)`), `PerplexityAgentOptions`, and buffered/streaming citations; optional legacy Sonar (`POST /v1/sonar`, `PerplexityApiMode::Sonar` / `provider.sonar(model)`) with `PerplexityOptions`; quantized text embeddings (`POST /v1/embeddings`, `perplexity::embedding`, `PerplexityEmbeddingOptions`); plus `.with_endpoint` / `.with_chat_dialect`. | General tool suppression on legacy Sonar `/v1/sonar` and non-quantized float embedding wire encodings. |
| `together`, `fireworks`, `cerebras`, `deepinfra`, `siliconflow`, `nvidia`, `ollama`, `lmstudio`, `vllm` | Chat Completions with preset endpoint, authentication, `.with_endpoint(EndpointConfig)`, and `.with_chat_dialect(ChatCompletionsDialect)`. Cerebras defaults to `max_completion_tokens` + `reasoning` input field; DeepInfra defaults to `ReasoningTokenAccounting::ExcludedFromCompletion`. | Other model families and provider-native resources. |

`ollama`, `lmstudio`, and `vllm` default to loopback. The other ten presets use hosted endpoints.
[Compatible endpoint configuration](openai-compatible.md)

`all-providers` activates the native and focused provider features, all 13 presets, and both
compatible engines. Enable `openai-realtime`, `openai-responses-websocket`, `deepgram-streaming`,
and `elevenlabs-streaming` separately for WebSocket/streaming audio and session surfaces. See the
[facade feature table](../../siumai/README.md#cargo-features).

## Exact portable claim matrix

The rows below mirror the verified family claims in the provider-owned profiles.
`Protocol / API mode` identifies the exact execution surface.

| Facade feature / provider | Provider / platform | Family | Protocol / API mode | Fidelity | Stability | Official source | Verified |
|---|---|---|---|---|---|---|---|
| `openai` / OpenAI | `openai` / `openai-api` | Language | `openai.responses` / `responses` | `native` | `stable` | https://developers.openai.com/api/reference/resources/responses/methods/create | 2026-12-07 |
| `openai` / OpenAI | `openai` / `openai-api` | Language | `openai` / `chat-completions` | `native` | `stable` | https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create | 2026-12-07 |
| `openai` / OpenAI | `openai` / `openai-api` | Embedding | `openai.embeddings` / `embeddings` | `native` | `stable` | https://developers.openai.com/api/reference/resources/embeddings/methods/create | 2026-12-07 |
| `openai` / OpenAI | `openai` / `openai-api` | Image | `openai.images` / `image-generations` | `native` | `stable` | https://developers.openai.com/api/reference/resources/images/methods/generate | 2026-12-07 |
| `openai` / OpenAI | `openai` / `openai-api` | ImageEdit | `openai.images` / `image-edits` | `native` | `stable` | https://developers.openai.com/api/reference/resources/images/methods/edit | 2026-12-07 |
| `openai` / OpenAI | `openai` / `openai-api` | Speech | `openai.audio` / `audio-speech` | `native` | `stable` | https://developers.openai.com/api/reference/resources/audio/subresources/speech/methods/create | 2026-12-07 |
| `openai` / OpenAI | `openai` / `openai-api` | Transcription | `openai.audio` / `audio-transcriptions` | `native` | `stable` | https://developers.openai.com/api/reference/resources/audio/subresources/transcriptions/methods/create | 2026-12-07 |
| `anthropic` / Anthropic | `anthropic` / `anthropic-api` | Language | `anthropic-messages` / `messages` | `native` | `stable` | https://platform.claude.com/docs/en/api/messages | 2026-12-10 |
| `google` / Google Gemini | `google` / `gemini-api` | Language | `gemini-interactions` / `interactions` | `native` | `stable` | https://aistudio.google.com/api-reference/interactions-api?api-version=v1 | 2026-12-21 |
| `google` / Google Gemini | `google` / `gemini-api` | Image | `gemini-interactions` / `interactions` | `native` | `stable` | https://ai.google.dev/gemini-api/docs/image-generation | 2026-12-21 |
| `google` / Google Gemini | `google` / `gemini-api` | Language | `gemini-generate-content` / `generate-content` | `native` | `stable` | https://ai.google.dev/gemini-api/docs/generate-content/text-generation | 2026-08-08 |
| `google` / Google Gemini | `google` / `gemini-api` | Embedding | `gemini-embed-content` / `embed-content-v1` | `native` | `stable` | https://ai.google.dev/gemini-api/docs/embeddings | 2026-12-21 |
| `google` / Google Gemini | `google` / `gemini-api` | Speech | `gemini-interactions` / `interactions-speech` | `native` | `experimental` | https://ai.google.dev/gemini-api/docs/speech-generation | 2026-12-21 |
| `google` / Google Gemini | `google` / `gemini-api` | Video | `gemini-veo` / `predict-long-running-v1beta` | `native` | `stable` | https://ai.google.dev/gemini-api/docs/veo | 2026-12-21 |
| `google-vertex-gemini` / Gemini on Vertex AI (Standard) | `google-vertex-gemini` / `vertex-ai` | Language | `gemini-generate-content` / `generate-content` | `native` | `stable` | https://docs.cloud.google.com/vertex-ai/docs/reference/rest/v1/projects.locations.publishers.models/generateContent | 2026-12-21 |
| `google-vertex-gemini` / Gemini on Vertex AI (Standard) | `google-vertex-gemini` / `vertex-ai` | Embedding | `vertex-predict` / `text-embedding-predict` | `native` | `stable` | https://docs.cloud.google.com/gemini-enterprise-agent-platform/reference/models/text-embeddings-api | 2026-12-21 |
| `google-vertex-gemini` / Gemini & Imagen on Vertex AI (Standard) | `google-vertex-gemini` / `vertex-ai` | Image | `vertex-predict` / `imagen-predict` (and `:generateContent` for `gemini-*`) | `native` | `stable` | https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/model-versions | 2026-12-21 |
| `google-vertex-gemini` / Veo on Vertex AI (Standard) | `google-vertex-gemini` / `vertex-ai` | Video | `gemini-veo` / `veo-predict-long-running-v1` | `native` | `stable` | https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/veo/3-1-generate | 2026-12-21 |
| `google-vertex-gemini` / Gemini on Vertex AI (Express) | `google-vertex-gemini` / `vertex-ai` | Language | `gemini-generate-content` / `generate-content` | `native` | `stable` | https://docs.cloud.google.com/gemini-enterprise-agent-platform/reference/express-mode/api-reference | 2026-12-21 |
| `google-vertex-anthropic` / Claude on Vertex AI | `google` / `vertex-ai` | Language | `anthropic-messages` / `messages` | `verified-compatible` | `stable` | https://docs.cloud.google.com/vertex-ai/generative-ai/docs/partner-models/claude/use-claude | 2026-08-14 |
| `aws-bedrock` / Amazon Bedrock | `amazon-bedrock` / `aws` | Language | `bedrock-converse` / `converse` | `native` | `stable` | https://docs.aws.amazon.com/bedrock/latest/userguide/conversation-inference.html | 2026-12-06 |
| `aws-bedrock` / Amazon Bedrock | `amazon-bedrock` / `aws` | Embedding | `bedrock-invoke` / `invoke` | `native` | `stable` | https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters.html | 2026-12-06 |
| `aws-bedrock` / Amazon Bedrock | `amazon-bedrock` / `aws` | Image (historical `TEXT_IMAGE` codec) | `bedrock-invoke` / `invoke` | `native` | `stable` | https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_InvokeModel.html | 2026-12-06 |
| `aws-bedrock` / Amazon Bedrock | `amazon-bedrock` / `aws` | ImageEdit | `bedrock-invoke` / `invoke` | `native` | `stable` | https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters-titan-image.html | 2026-12-10 |
| `aws-bedrock` / Amazon Bedrock | `amazon-bedrock` / `aws` | Rerank | `bedrock-agent-runtime-rerank` / `rerank` | `native` | `stable` | https://docs.aws.amazon.com/bedrock/latest/APIReference/API_agent-runtime_Rerank.html | 2026-12-07 |
| `alibaba` / Alibaba | `alibaba` / `alibaba-model-studio` | Language | `openai` / `chat-completions` | `verified-compatible` | `stable` | https://www.alibabacloud.com/help/en/model-studio/qwen-api-via-openai-chat-completions | 2026-12-07 |
| `alibaba` / Alibaba | `alibaba` / `alibaba-model-studio` | Language | `openai.responses` / `responses` | `verified-compatible` | `stable` | https://www.alibabacloud.com/help/en/model-studio/qwen-api-via-openai-responses | 2026-12-07 |
| `alibaba` / Alibaba | `alibaba` / `alibaba-model-studio` | Language | `anthropic-messages` / `messages` | `verified-compatible` | `stable` | https://www.alibabacloud.com/help/en/model-studio/anthropic-api-messages | 2026-12-07 |
| `alibaba` / Alibaba | `alibaba` / `alibaba-model-studio` | Embedding | `alibaba-native` / `text-embedding` | `native` | `stable` | https://www.alibabacloud.com/help/en/model-studio/text-embedding-synchronous-api | 2026-08-06 |
| `moonshotai` / Kimi | `moonshotai` / `kimi-public-api` | Language | `openai` / `chat-completions` | `verified-compatible` | `stable` | https://platform.kimi.ai/docs/api/chat | 2026-12-07 |
| `volcengine` / ARK | `volcengine` / `ark-cn-beijing` | Language | `openai` / `chat-completions` | `verified-compatible` | `stable` | https://www.volcengine.com/docs/82379/1330626 | 2026-12-07 |
| `volcengine` / ARK | `volcengine` / `ark-cn-beijing` | Language | `openai.responses` / `responses` | `verified-compatible` | `stable` | https://www.volcengine.com/docs/82379/1585128 | 2026-12-07 |
| `volcengine` / ARK | `volcengine` / `ark-cn-beijing` | Image | `ark-images` / `images-generations` | `native` | `stable` | https://api.volcengine.com/api-docs/view?action=ImageGenerations&serviceCode=ark&version=2024-01-01 | 2026-08-08 |
| `groq` / Groq | `groq` / `groq-cloud` | Language | `openai` / `chat-completions` | `verified-compatible` | `stable` | https://console.groq.com/docs/openai | 2026-12-07 |
| `groq` / Groq | `groq` / `groq-cloud` | Language | `openai.responses` / `responses` | `verified-compatible` | `stable` | https://console.groq.com/docs/responses-api | 2026-12-07 |
| `groq` / Groq | `groq` / `groq-cloud` | Transcription | `groq-audio-transcriptions` / `audio-transcriptions` | `native` | `stable` | https://console.groq.com/docs/speech-to-text | 2026-08-06 |
| `groq` / Groq | `groq` / `groq-cloud` | Speech | `groq-orpheus` / `audio-speech` | `native` | `stable` | https://console.groq.com/docs/text-to-speech | 2026-08-09 |
| `xai` / xAI | `xai` / `xai-public-api` | Language | `openai` / `chat-completions` | `verified-compatible` | `stable` | https://docs.grok.com/developers/rest-api-reference/inference/chat-completions | 2026-12-07 |
| `xai` / xAI | `xai` / `xai-public-api` | Language | `openai.responses` / `responses` | `verified-compatible` | `stable` | https://docs.grok.com/developers/rest-api-reference/inference/responses | 2026-12-07 |
| `xai` / xAI | `xai` / `xai-public-api` | Image | `xai-images` / `image-generations` | `native` | `stable` | https://docs.grok.com/developers/model-capabilities/images/generation | 2026-12-07 |
| `xai` / xAI | `xai` / `xai-public-api` | Speech | `xai-tts` / `tts` | `native` | `stable` | https://docs.grok.com/developers/model-capabilities/audio/text-to-speech | 2026-12-07 |
| `xai` / xAI | `xai` / `xai-public-api` | Transcription | `xai-stt` / `stt` | `native` | `stable` | https://docs.grok.com/developers/model-capabilities/audio/speech-to-text | 2026-12-07 |
| `minimax` / MiniMax | `minimax` / `minimax-api` | Language | `anthropic-messages` / `messages` | `verified-compatible` | `stable` | https://platform.minimax.io/docs/api-reference/text-chat-anthropic | 2026-12-07 |
| `minimax` / MiniMax | `minimax` / `minimax-api` | Language | `openai` / `chat-completions` | `verified-compatible` | `experimental` | https://platform.minimax.io/docs/api-reference/text-chat-openai | 2026-12-07 |
| `minimax` / MiniMax | `minimax` / `minimax-api` | Language | `openai.responses` / `responses` | `verified-compatible` | `experimental` | https://platform.minimax.io/docs/api-reference/responses-create | 2026-12-07 |
| `minimax` / MiniMax | `minimax` / `minimax-api` | Image | `minimax-image` / `image-generation` | `native` | `stable` | https://platform.minimax.io/docs/api-reference/image-generation-t2i | 2026-08-15 |
| `minimax` / MiniMax | `minimax` / `minimax-api` | Speech | `minimax-speech` / `speech-http` | `native` | `stable` | https://platform.minimax.io/docs/api-reference/speech-t2a-http | 2026-08-15 |
| `deepseek` / DeepSeek | `deepseek` / `deepseek-api` | Language | `openai` / `chat-completions` | `verified-compatible` | `stable` | https://api-docs.deepseek.com/api/create-chat-completion | 2026-08-05 |
| `deepseek` / DeepSeek | `deepseek` / `deepseek-api` | Language | `openai.responses` / `responses` | `verified-compatible` | `stable` | https://api-docs.deepseek.com/guides/responses_api | 2026-08-14 |
| `deepseek` / DeepSeek | `deepseek` / `deepseek-api` | Language | `anthropic-messages` / `messages` | `verified-compatible` | `stable` | https://api-docs.deepseek.com/guides/anthropic_api | 2026-08-08 |
| `deepseek` / DeepSeek | `deepseek` / `deepseek-beta-api` | Language | `openai` / `chat-completions` | `verified-compatible` | `experimental` | https://api-docs.deepseek.com/guides/tool_calls | 2026-08-08 |
| `cohere` / Cohere | `cohere` / `public-api` | Language | `cohere-native` / `v2-chat` | `native` | `stable` | https://docs.cohere.com/v2/reference/chat | 2026-12-10 |
| `cohere` / Cohere | `cohere` / `public-api` | Embedding | `cohere-native` / `v2` | `native` | `stable` | https://docs.cohere.com/v2/reference/embed | 2026-12-10 |
| `cohere` / Cohere | `cohere` / `public-api` | Rerank | `cohere-native` / `v2` | `native` | `stable` | https://docs.cohere.com/v2/reference/rerank | 2026-12-10 |
| `cohere` / Cohere | `cohere` / `public-api` | Transcription | `cohere-native` / `v2-transcription` | `native` | `stable` | https://docs.cohere.com/v2/reference/create-audio-transcription | 2026-12-10 |
| `deepgram` / Deepgram | `deepgram` / `public-api` | Transcription | `deepgram-prerecorded` / `prerecorded` | `native` | `stable` | https://developers.deepgram.com/reference/speech-to-text/listen-pre-recorded | 2026-12-10 |
| `deepgram` / Deepgram | `deepgram` / `public-api` | Speech | `deepgram-aura-tts` / `tts` | `native` | `stable` | https://developers.deepgram.com/reference/text-to-speech/speak-request | 2026-12-10 |
| `elevenlabs` / ElevenLabs | `elevenlabs` / `public-api` | Speech | `elevenlabs-native` / `text-to-speech` | `native` | `stable` | https://elevenlabs.io/docs/api-reference/text-to-speech/convert | 2026-12-10 |
| `elevenlabs` / ElevenLabs | `elevenlabs` / `public-api` | Transcription | `elevenlabs-speech-to-text` / `batch-transcription` | `native` | `stable` | https://elevenlabs.io/docs/api-reference/speech-to-text/convert | 2026-12-10 |

When `deepgram-streaming` or `elevenlabs-streaming` is enabled, `DeepgramProvider` and
`ElevenLabsProvider` also bind streaming audio handles (`deepgram-streaming` / `streaming`,
`deepgram-aura-ws-tts` / `ws-tts`, `elevenlabs-stream-input` / `stream-speech`, and
`elevenlabs-scribe-realtime` / `realtime-transcription`).

The Vertex Gemini Standard image claim preserves the historical Imagen `predict` scope (recording
upstream `retired` status for retired Imagen models) while `VertexGeminiImageModel` also routes
`gemini-*` publisher IDs through `:generateContent`. The Express language row records upstream
`preview` maturity. Siumai marks both surfaces `stable`. The first-party Anthropic, Vertex Claude,
and Bedrock Claude catalogs carry 2026-12-24 Claude 5.6 model evidence independently of their
protocol dates. [Vertex Gemini family support](google-vertex-gemini.md#families-and-support-evidence) ·
[Model advisories](model-advisories.md)

The Bedrock Rerank claim applies to AWS Agent Runtime with SigV4. Claude on Bedrock and the
Converse extensions (including `video/*` parts, `s3://` URIs, and thinking controls) use the
existing `bedrock-converse` / `converse` claim.
[Amazon Bedrock model families](amazon-bedrock.md#model-families)

### Compatible preset profiles

Each preset uses its own provider ID. The compatible language profiles use `generic-compatible`
fidelity and `experimental` stability with platform `custom-endpoint` or `local` for loopback.
The dates below come from the module documentation for the named behavior. Those profiles carry
no `VerificationDate`. Azure OpenAI, Mistral, and Perplexity register their additional family
handles with the exact execution scopes shown below.

| Preset | Family and protocol / API mode | Documented behavior and source |
|---|---|---|
| `openrouter` | Language `openai` / `chat-completions` | Default replayable `reasoning_details`, provider preferences, transforms, up to 16 fallback models, reasoning, and usage controls. [Chat API](https://openrouter.ai/docs/api/api-reference/chat/create-a-chat-completion) · [Routing](https://openrouter.ai/docs/features/provider-routing) · [Transforms](https://openrouter.ai/docs/guides/features/message-transforms) · [Usage accounting](https://openrouter.ai/blog/announcements/smarter-charts-inline-svgs-and-live-usage-accounting/) |
| `azure-openai` | Language `openai` / `chat-completions` and v1-only `openai.responses` / `responses`. Embedding `openai.embeddings` / `embeddings`. Image `openai.images` / `image-generations`. Speech `openai.audio` / `audio-speech`. Transcription `openai.audio` / `audio-transcriptions`. | Resource v1 and deployment-scoped endpoints, API key and Microsoft Entra ID (`AzureTokenProvider`) auth. Legacy routes support Speech when `api-version >= 2025-04-01`. [v1 lifecycle](https://learn.microsoft.com/en-us/azure/ai-foundry/openai/api-version-lifecycle) · [Responses](https://learn.microsoft.com/en-us/azure/ai-foundry/openai/how-to/responses) · [v1 media](https://learn.microsoft.com/en-us/azure/ai-foundry/openai/reference-preview-latest) · [Legacy media](https://learn.microsoft.com/en-us/azure/ai-foundry/openai/reference) · [Legacy speech](https://learn.microsoft.com/azure/ai-services/openai/text-to-speech-quickstart?tabs=command-line%2Capi-key) |
| `mistral` | Language `openai` / `chat-completions`. Embedding `mistral.embeddings` / `embeddings`. Transcription `mistral.audio` / `audio-transcriptions`. | Default `ContentThinkingMode::MistralContentBlocks`, typed chat controls, embedding dimensions and output dtype, and final-result multipart transcription with optional segment timestamps. [Chat](https://docs.mistral.ai/api/endpoint/chat) · [Embeddings](https://docs.mistral.ai/api/endpoint/embeddings) · [Transcription](https://docs.mistral.ai/api/endpoint/audio/transcriptions) |
| `perplexity` | Language `perplexity.agent` / `agent` (default) and legacy `openai` / `chat-completions` (`/v1/sonar`). Embedding `perplexity.embeddings` / `embeddings`. | Agent API (`POST /v1/agent`) with tool suppression, typed agent options, and citations; legacy `/v1/sonar` compatibility with search filters; quantized `/v1/embeddings` (`base64_int8` / `base64_binary`). [Agent API](https://docs.perplexity.ai/docs/agent-api/overview) · [Sonar migration](https://docs.perplexity.ai/docs/agent-api/migrate-from-sonar/overview) · [Search filters](https://docs.perplexity.ai/docs/legacy/sonar/filters) |
| `together` | Language `openai` / `chat-completions` | `https://api.together.ai/v1`. [Together compatibility](https://docs.together.ai/docs/inference/openai-compatibility) |
| `cerebras`, `deepinfra` | Language `openai` / `chat-completions` | Endpoint, authentication, and provider-tuned Chat Completions dialect (`max_completion_tokens` + `reasoning` input on Cerebras; `ExcludedFromCompletion` reasoning token accounting on DeepInfra). |
| `ollama`, `lmstudio`, `vllm`, `fireworks`, `siliconflow`, `nvidia` | Language `openai` / `chat-completions` | Endpoint and authentication presets with universal `.with_endpoint(EndpointConfig)` and `.with_chat_dialect(ChatCompletionsDialect)`. |

The caller-supplied `openai-compatible` builder exposes Language (`openai` / `chat-completions` or
`openai.responses` / `responses`), Embedding (`OpenAiCompatibleProvider::embedding`), and Image
(`OpenAiCompatibleProvider::image`) with a caller-selected identity. `anthropic-compatible`
exposes Language through `anthropic-messages` / `messages`. Both generic builders carry
`experimental` claims without provider verification dates.

## Exact provider-native claim matrix

Native resources, sessions, and jobs expose provider-owned lifecycles. Each row gives the exact
surface ID or protocol and API mode from the provider's support manifest.

| Facade feature / provider | Provider / platform | Kind / surface | Fidelity | Stability | Official source | Verified |
|---|---|---|---|---|---|---|
| `openai` / OpenAI | `openai` / `openai-api` | Resource / `models-list-retrieve` | `native` | `stable` | https://developers.openai.com/api/reference/resources/models/ | 2026-12-16 |
| `openai` / OpenAI | `openai` / `openai-api` | Resource / `responses-resource-lifecycle` | `native` | `stable` | https://developers.openai.com/api/reference/resources/responses/methods/create | 2026-08-11 |
| `openai` / OpenAI | `openai` / `openai-api` | Resource / `conversations-basic-items` | `native` | `stable` | https://developers.openai.com/api/reference/resources/conversations/methods/create | 2026-08-11 |
| `openai` / OpenAI | `openai` / `openai-api` | Resource / `files-basic-lifecycle` | `native` | `stable` | https://developers.openai.com/api/reference/resources/files/methods/create | 2026-08-11 |
| `openai` / OpenAI | `openai` / `openai-api` | Resource / `batches-lifecycle` (`OpenAiProvider::batches()`) | `native` | `stable` | https://developers.openai.com/api/reference/resources/batches/ | 2026-12-06 |
| `openai` / OpenAI | `openai` / `openai-api` | Resource / `vector-stores-basic-files` | `native` | `stable` | https://developers.openai.com/api/reference/resources/vector-stores/methods/create | 2026-08-11 |
| `openai` / OpenAI | `openai` / `openai-api` | Resource / `skills-directory-lifecycle` (`OpenAiProvider::skills()`) | `native` | `experimental` | https://developers.openai.com/api/reference/resources/skills/methods/create | 2026-08-11 |
| `openai-realtime` / OpenAI | `openai` / `openai-api` | Session / `realtime` | `native` | `experimental` | https://developers.openai.com/api/docs/guides/realtime-websocket | 2026-08-06 |
| `openai-realtime` / OpenAI | `openai` / `openai-api` | Session / `realtime-translation` | `native` | `experimental` | https://developers.openai.com/api/docs/guides/realtime-translation | 2026-08-06 |
| `openai-realtime` / OpenAI | `openai` / `openai-api` | Session / `realtime-transcription` | `native` | `experimental` | https://developers.openai.com/api/docs/guides/realtime-transcription | 2026-08-06 |
| `openai-responses-websocket` / OpenAI | `openai` / `openai-api` | Session / `responses-websocket` | `native` | `experimental` | https://developers.openai.com/api/docs/guides/websocket-mode | 2026-08-11 |
| `anthropic` / Anthropic | `anthropic` / `anthropic-api` | Resource / `files` | `native` | `experimental` | https://platform.claude.com/docs/en/build-with-claude/files | 2026-08-11 |
| `anthropic` / Anthropic | `anthropic` / `anthropic-api` | Job / `message-batches` | `native` | `stable` | https://platform.claude.com/docs/en/build-with-claude/batch-processing | 2026-08-11 |
| `anthropic` / Anthropic | `anthropic` / `anthropic-api` | Resource / `token-counting` | `native` | `stable` | https://platform.claude.com/docs/en/api/messages-count-tokens | 2026-08-11 |
| `anthropic` / Anthropic | `anthropic` / `anthropic-api` | Resource / `skills` | `native` | `experimental` | https://platform.claude.com/docs/en/build-with-claude/skills-guide | 2026-08-11 |
| `google` / Google Gemini | `google` / `gemini-api` | Resource / `files-metadata` (plus resumable `upload` / `wait_until_active`) | `native` | `stable` | https://ai.google.dev/gemini-api/docs/files | 2026-08-08 |
| `google` / Google Gemini | `google` / `gemini-api` | Resource / `cached-contents-lifecycle` (`GeminiProvider::cached_contents()`) | `native` | `stable` | https://ai.google.dev/api/caching | 2026-12-06 |
| `google` / Google Gemini | `google` / `gemini-api` | Resource / `models` (`GeminiProvider::models()`) | `native` | `stable` | https://ai.google.dev/api/models | 2026-12-16 |
| `google` / Google Gemini | `google` / `gemini-api` | Job / `veo-predict-long-running` | `native` | `experimental` | https://ai.google.dev/gemini-api/docs/veo | 2026-12-10 |
| `google` / Google Gemini | `google` / `gemini-api` | Resource / `gemini-embed-content` / `embed-content-v1beta-multimodal` | `native` | `experimental` | https://ai.google.dev/gemini-api/docs/embeddings | 2026-08-15 |
| `alibaba` / Alibaba | `alibaba` / `alibaba-model-studio` | Job / `video-tasks` | `native` | `experimental` | https://www.alibabacloud.com/help/en/model-studio/text-to-video-api-reference | 2026-08-06 |
| `moonshotai` / Kimi | `moonshotai` / `kimi-public-api` | Resource / `files-basic-lifecycle` | `native` | `stable` | https://platform.kimi.ai/docs/api/files | 2026-08-08 |
| `volcengine` / ARK | `volcengine` / `ark-cn-beijing` | Resource / `image-generation` | `native` | `stable` | https://api.volcengine.com/api-docs/view?action=ImageGenerations&serviceCode=ark&version=2024-01-01 | 2026-08-08 |
| `volcengine` / ARK | `volcengine` / `ark-cn-beijing` | Job / `video-generation-tasks` | `native` | `stable` | https://api.volcengine.com/api-docs/view?action=CreateContentsGenerationsTasks&serviceCode=ark&version=2024-01-01 | 2026-08-08 |
| `cohere` / Cohere | `cohere` / `public-api` | Resource / `audio-transcriptions` | `native` | `stable` | https://docs.cohere.com/v2/reference/create-audio-transcription | 2026-12-10 |
| `cohere` / Cohere | `cohere` / `public-api` | Resource / `models` (`CohereProvider::models()`) | `native` | `stable` | https://docs.cohere.com/v2/reference/list-models | 2026-12-16 |
| `groq` / Groq | `groq` / `groq-cloud` | Resource / `url-audio-transcription` | `native` | `stable` | https://console.groq.com/docs/speech-to-text | 2026-08-09 |
| `groq` / Groq | `groq` / `groq-cloud` | Resource / `audio-translation` | `native` | `stable` | https://console.groq.com/docs/speech-to-text | 2026-08-09 |
| `xai` / xAI | `xai` / `xai-public-api` | Resource / `files-lifecycle` | `native` | `stable` | https://docs.x.ai/developers/files/managing-files | 2026-08-09 |
| `xai` / xAI | `xai` / `xai-public-api` | Job / `video-generation-jobs` | `native` | `stable` | https://docs.grok.com/developers/model-capabilities/video/generation | 2026-12-07 |
| `minimax` / MiniMax | `minimax` / `minimax-api` | Resource / `files` | `native` | `stable` | https://platform.minimax.io/docs/api-reference/file-management-upload | 2026-08-08 |
| `minimax` / MiniMax | `minimax` / `minimax-api` | Resource / `images` | `native` | `stable` | https://platform.minimax.io/docs/api-reference/image-generation-t2i | 2026-08-15 |
| `minimax` / MiniMax | `minimax` / `minimax-api` | Resource / `h3-images` | `native` | `stable` | https://platform.minimax.io/docs/api-reference/image-generation-h3-generations | 2026-12-07 |
| `minimax` / MiniMax | `minimax` / `minimax-api` | Job / `video-tasks` | `native` | `experimental` | https://platform.minimax.io/docs/api-reference/video-generation-v2-create | 2026-12-07 |
| `minimax` / MiniMax | `minimax` / `minimax-api` | Resource / `music` | `native` | `stable` | https://platform.minimax.io/docs/api-reference/music-generation | 2026-08-08 |
| `minimax` / MiniMax | `minimax` / `minimax-api` | Resource / `speech-http` | `native` | `stable` | https://platform.minimax.io/docs/api-reference/speech-t2a-http | 2026-08-15 |
| `minimax` / MiniMax | `minimax` / `minimax-api` | Job / `speech-async-tasks` | `native` | `experimental` | https://platform.minimax.io/docs/api-reference/speech-t2a-async-create | 2026-08-08 |
| `minimax` / MiniMax | `minimax` / `minimax-api` | Resource / `responses-input-tokens` | `native` | `stable` | https://platform.minimax.io/docs/api-reference/responses-input-tokens | 2026-08-09 |
| `minimax` / MiniMax | `minimax` / `minimax-api` | Resource / `voice-cloning` | `native` | `stable` | https://platform.minimax.io/docs/api-reference/voice-cloning-clone | 2026-08-09 |
| `minimax` / MiniMax | `minimax` / `minimax-api` | Resource / `voice-design` | `native` | `stable` | https://platform.minimax.io/docs/api-reference/voice-design-design | 2026-08-09 |
| `minimax` / MiniMax | `minimax` / `minimax-api` | Resource / `voice-management` | `native` | `stable` | https://platform.minimax.io/docs/api-reference/voice-management-get | 2026-08-09 |
| `minimax` / MiniMax | `minimax` / `minimax-api` | Resource / `voice-delete` | `native` | `stable` | https://platform.minimax.io/docs/api-reference/voice-management-delete | 2026-08-09 |

The Anthropic `skills` manifest identifier denotes the `claimed slice complete` metadata/version
CRUD and bounded-upload surface documented above. Skill version-content download is `intentionally
deferred`; the identifier is not a `provider platform complete` claim.

## Fidelity

| Value | Meaning |
|---|---|
| `native` | Siumai implements the provider's material native protocol/resource semantics for the claimed scope. |
| `verified-compatible` | Siumai uses a compatibility protocol with a named, tested dialect profile for this provider and scope. |
| `generic-compatible` | Users may supply an endpoint and credentials through a generic compatibility builder; Siumai makes no named provider claim. |

## Public stability

| Value | Meaning |
|---|---|
| `stable` | The Siumai family contract is supported by the normal semver policy. |
| `experimental` | The protocol may be native, but the provider-owned session, job, or stream API may change in a breaking release. |

Fidelity and stability are independent. Realtime can be both `native` and
`experimental`.

## Evidence for named profiles

A built-in `native` or `verified-compatible` claim must include:

1. An official provider documentation URL.
2. A `verified_at` date and platform/API-mode scope.
3. A provider-owned policy for meaningful dialect differences.
4. Offline success, error, and applicable stream fixtures.
5. Model lifecycle entries only where an official source exists.

Lifecycle entries use `active`, `deprecated`, `retired`, or `rolling-alias`, and may
name a replacement. They are advisory. CI validates their structure and staleness;
it does not scrape websites or generate Rust from another SDK's model union.

## Generic compatibility

The generic OpenAI-compatible builder serves private gateways and unlisted services without
inheriting a named provider's fidelity claim. `OpenAiCompatibleProfile::custom` is the ordinary
path for an explicitly trusted developer-configured HTTP(S) origin; it selects `custom-endpoint`
without inferring a platform or fidelity from the URL. Transport trust is not a support claim or
authority to download URLs returned by that service. It exposes only protocol-baseline behavior.
`OpenAiCompatibleProfile::custom_endpoint` and `OpenAiCompatibleProvider::custom_endpoint` preserve
an already validated private or shared-address `EndpointConfig`, while keeping the profile generic
with a custom replay audience. Responses defaults to the strict OpenAI baseline; a compatible
dialect is an explicit caller decision backed by relay fixtures, not a general permissive mode.

## Maintenance workflow

Provider changes are audited against official documentation first. The local
Vercel AI SDK checkout is secondary evidence for fixtures and edge cases. A
maintainer updates the provider support profile, lifecycle data, and behavior fixtures in
one change; a static mega-list of remote gateway models is not accepted.
