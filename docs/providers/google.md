# Google Gemini Provider Support

- Provider identity: `google`
- Technical platform: `gemini-api`
- Primary language mode: stable-v1 Interactions
- Secondary language mode: stable-v1 Generate Content, upstream `Legacy`
- Portable families: Language, Embedding, Image, buffered Speech, and asynchronous Video (Veo)
- Provider-native surfaces: v1beta multimodal embedding, Files (resumable upload, polling, and metadata), CachedContents, Models, and Veo long-running jobs
- Updated for Siumai `0.13.0` (`2026-12-25`); exact protocol and resource dates: [Evidence](#evidence)
- Facade feature: `google`
- Provider crate: `siumai-provider-gemini`
- Protocol crate: `siumai-protocol-gemini`

This guide covers the Gemini Developer API. Enable `google-vertex-gemini` in the facade or `vertex`
in `siumai-provider-gemini` for the separate Vertex publisher API, including Standard OAuth 2.0 and
Express Mode. [Gemini on Google Vertex AI](google-vertex-gemini.md)

`GeminiProvider` is the long-lived product owner. Public types use Gemini product terminology;
`google` remains the provider identity, facade feature, and typed provider-options namespace. The
configured provider is model-independent, synchronously constructed, network-free, cheap to clone,
and backed by one shared transport runtime.

```rust,no_run
use siumai::providers::google::models::{
    GEMINI_3_6_FLASH, GEMINI_EMBEDDING_001, GEMINI_NANO_BANANA_2_1, VEO_3_1_GENERATE_001,
};
use siumai::providers::google::{GeminiCredential, GeminiProvider};

let provider = GeminiProvider::builder(GeminiCredential::api_key(
    std::env::var("GEMINI_API_KEY")?,
))
.build()?;

let language = provider.language("gemini-4-carbon")?;
let legacy_generate_content = provider.generate_content(GEMINI_3_6_FLASH)?;
let embedding = provider.embedding(GEMINI_EMBEDDING_001)?;
let multimodal_embedding = provider.multimodal_embedding("gemini-embedding-2")?;
let image = provider.image(GEMINI_NANO_BANANA_2_1)?;
let video = provider.video(VEO_3_1_GENERATE_001)?;
let files = provider.files();
let caches = provider.cached_contents();
let veo = provider.veo();
# let _ = (language, legacy_generate_content, embedding, multimodal_embedding, image, video, files, caches, veo);
# Ok::<(), Box<dyn std::error::Error>>(())
```

Known model constants are dated hints, not an allowlist. Unknown future model IDs remain
constructible with protocol-baseline behavior; Siumai does not infer capabilities or defaults from
model-name patterns.

`current_interactions_models()` returns `&'static [&'static str]` containing `gemini-4-neon`,
`gemini-4-hydrogen`, `gemini-4-carbon`, and `gemini-helium`. `current_image_models()` includes
`gemini-nano-banana-3` alongside `gemini-nano-banana-2.1`, `gemini-3.1-flash-lite-image`, and
`gemini-3-pro-image`. For Gemini API Interactions, `gemini-4-argon` is deprecated in favor of
`gemini-4-carbon` (with automatic routing since 2026-12-15), and `gemini-3.7-flash` is deprecated
in favor of `gemini-3.8-flash`. `gemini-helium` supports all five thinking levels (`minimal`,
`low`, `medium`, `high`, `xhigh`) and automatic video processing. The Gemini 3.8 TTS hints apply to
the buffered v1beta speech path.
[Model advisories](model-advisories.md)

## Language API modes

`provider.language(model)` and `provider.interactions(model)` select stable-v1 Interactions. This is
the default `LanguageModelProvider` and Registry registration. Direct and streaming calls use
`POST /v1/interactions`, normalize caller-executed function arguments to one checked JSON value,
preserve provider-native replay as bounded opaque items, and require exactly one terminal outcome.

`provider.generate_content(model)` selects the distinct `gemini-generate-content` /
`generate-content` API mode. It uses the still-published stable-v1 `generateContent` and
`streamGenerateContent` operations, which Google labels "Generate Content API (Legacy)." Siumai
records stable protocol maturity and Legacy upstream support independently. It is never selected
implicitly; callers may register it through `provider.generate_content_registration()` when a route
intentionally targets that mode.

Generate Content supports role-safe text and media input, assistant replay (including
`skip_thought_signature_validator` injection for portable `ToolCall` replay), local function tools,
recursive `$ref` wrapping for tool response objects, multimodal `ToolOutcome::Parts`, structured
output through `generationConfig.responseFormat.text`, sampling controls (including `top_k`,
`presence_penalty`, and `frequency_penalty`), thinking, usage, and direct/stream parity. A finish
reason remains provisional until trailing usage frames and clean EOF have been processed. `[DONE]`
is not treated as a valid Google settlement event.

`GeminiInteractionsOptions` controls storage, previous interaction continuation, background flags,
thinking level, and thinking summaries. `siumai_provider_gemini::GeminiInteractionsControls` adds
`with_service_tier` and `with_hosted_tools`. Supported declarations include Google Search with web
or image grounding, Google Maps, Code Execution, URL Context, File Search, and remote MCP servers
(`GeminiInteractionsHostedTool::McpServer` / `GeminiInteractionsMcpServerTool`, with HTTPS
validation and redacted `SecretString` headers). Video user parts accept the
`GeminiInteractionsVideoProcessing` content-part annotation (`auto`, `agentic`, or `static`).
Attach the typed options with `CallOptions::with_provider_options_for`. Calls with tools disabled
omit hosted tool declarations. Known model IDs on the official endpoint have exact thinking-level
checks (`gemini-helium` accepts all five levels).
[Interactions v1 API](https://aistudio.google.com/api-reference/interactions-api?api-version=v1)

`GeminiLanguageModel::generate_native` and `GeminiGenerateContentModel::generate_native` retain
the complete direct provider resource beside the canonical response.

Attach `GeminiGenerateContentOptions` to a `provider.generate_content(model)` handle with
`CallOptions::with_provider_options_for`. It covers service tier, storage, top-k, thinking, and
the following Generate Content controls.

| Field | Typed option |
|---|---|
| `hosted_tools` | `with_google_search`, `with_google_search_types` for web or image results, `with_code_execution`, `with_url_context`, and `with_hosted_tool` for Google Maps. |
| `safety_settings` | `with_safety_setting` adds a `GeminiGenerateContentSafetySetting` with a harm category and block threshold. |
| `media_resolution` | `with_media_resolution` sets the request-wide `generationConfig.mediaResolution` for media tokenization. |
| `cached_content` | `with_cached_content` attaches a `cachedContents/{id}` name and routes that call to the v1beta Generate Content endpoint. |
| `cache_control` | Attach `GeminiGenerateContentControls::new().with_cache_control(GeminiGenerateContentCacheControl::off())` to opt out of implicit cache writes (routes to v1beta on the Developer API). |
| `media_processing` | Annotate a video `MessagePart` with `GeminiGenerateContentMediaProcessing` (`AUTO`, `AGENTIC`, or `STATIC`; routes to v1beta on the Developer API). |

Hosted tool availability and combinations depend on the model. Calls with tools disabled omit
hosted tools and cached-content references because a cache can contain tool declarations.
[Generate Content API reference](https://ai.google.dev/api/generate-content) ·
[Gemini API v1 discovery](https://generativelanguage.googleapis.com/$discovery/rest?version=v1) ·
[Gemini API v1beta discovery](https://generativelanguage.googleapis.com/$discovery/rest?version=v1beta)

## Portable embedding, image, speech, and video

Text embedding uses stable-v1 `embedContent` and `batchEmbedContents`. Requests use the nested
`embedContentConfig` shape, default `autoTruncate` to `false`, preserve input ordering, and reject
known unsupported combinations before transport.

`provider.multimodal_embedding(model)` is a separate provider-native v1beta handle for Gemini
Embedding 2. It preserves the caller's ordered mixture of text, inline image/audio/video/PDF data,
and Files API URIs, supports the documented 128–3072 output dimensionality range, explicitly
disables silent truncation by default, and uses a separate exact-target API mode. Inline data is
checked against a 20 MB encoded-input budget before JSON/base64 materialization. The native
request and response Debug implementations expose only structural sizes, never caller text, bytes,
or file URIs. The response retains the provider's embedding shape and per-modality token counts. It
intentionally remains outside the portable text-only `EmbeddingModel` and Registry registration.

Image generation uses stable-v1 Interactions. Requests encode the current polymorphic
`response_format` object and never send deprecated `outputs` or `response_mime_type` fields.
`GeminiImageOptions` exposes documented aspect ratio and image-size controls while the portable
adapter retains bounded inline or URI image outputs. Use typed size tiers for resolution. The
adapter rejects portable pixel dimensions and checks selected model-specific combinations on the
official endpoint. For example, `gemini-nano-banana-2.1` rejects the `Pixels512` tier. Future IDs
can still use the protocol-baseline typed settings.

Buffered speech uses the v1beta Interactions audio response path and requires an explicit voice.
`gemini-3.8-flash-tts` and `gemini-3.8-flash-lite-tts` accept WAV or PCM output and optional
per-turn style through `siumai_provider_gemini::GeminiSpeechStyle` or portable
`SpeechRequest::instructions`. Preview TTS IDs use the original text-input codec with its default
raw 24 kHz PCM output. The buffered adapter rejects numeric speed and language overrides. Upstream
maturity is `preview` and Siumai stability is `experimental`.

Portable asynchronous video generation uses `provider.video(model)` (`GeminiVideoModel`, facade
selector `google::video(model)`), which implements `VideoModel` and is registered in
`provider.registration()`. Use `start_video`, `video_status`, `wait_for_video`, or `generate_video`
from the facade. `GeminiVideoModel` submits via `POST /v1beta/models/{model}:predictLongRunning`
(`ReplaySafety::Never`), polls via `GET /v1beta/{operation_name}` (`ReplaySafety::SemanticallyIdempotent`),
maps portable `VideoRequest::{aspect_ratio, duration_seconds, resolution, seed}` (explicitly
rejecting unsupported `fps`), and accepts typed `GeminiVeoConfig` via
`CallOptions::with_provider_options_for`.

## Provider-native Files, CachedContents, and Veo

`provider.files()` implements Gemini Files lifecycle operations:

- **Resumable upload**: `upload` and `upload_with_options` accept a bounded
  `GeminiFileUploadRequest` (up to 256 MiB, further bounded by transport `max_request_bytes`),
  initiate resumable uploads at `/upload/v1beta/files`, validate that the returned
  `x-goog-upload-url` stays on the configured endpoint's origin and policy (redacting the upload
  URL from diagnostics), and finalize with `ReplaySafety::Never`.
- **Bounded processing poll**: `wait_until_active` and `wait_until_active_with_options` poll
  `get` using `GeminiFilePollOptions` (bounded `poll_interval`, `max_wait`, and `max_polls`,
  honoring caller deadlines and cancellation) until `GeminiFileState::Active` or failure.
- **Metadata lifecycle**: stable-v1 `get`, `list` (`GeminiFileListQuery`), and `delete`.

GCS registration (`register`) remains deferred because it requires a separate OAuth credential flow.
Download URIs and provider error details are redacted from default diagnostics.

`GeminiProvider::cached_contents()` exposes v1beta `cachedContents` operations. Use `create`
with a `GeminiCreateCachedContentRequest`, read with `get` or paginated `list`, change expiration
with `update_ttl` using a relative TTL or an absolute timestamp, and remove a cache with `delete`.
Pass the returned `cache.name.as_str()` to `with_cached_content` on a Generate Content call using
the same model ID. [CachedContent API](https://ai.google.dev/api/caching)

`provider.veo()` (`GeminiVeo`) complements the portable `VideoModel` handle with provider-native
Veo job primitives:

- text or inline first/last-frame image submission through `predictLongRunning`;
- replay-bound typed `GeminiVeoOperationRef` references that cannot be reused across different
  replay audiences;
- explicit status retrieval (`get` / `get_with_options`) returning `Pending`, `Succeeded`,
  `Cancelled`, or `Failed` states without automatic download.

Veo keeps the documented duration value set (`4`, `6`, or `8` seconds) and the structural
requirement that 1080p, 4K, and first/last-frame interpolation use an eight-second duration.
Model-specific availability such as the current Veo 3.1 Lite 4K limitation remains dated product
guidance rather than an SDK execution allowlist; explicit typed resolution intent is encoded for
known, private, and future model IDs. Google remains authoritative for whether a selected model
currently offers that resolution.

## Endpoint ownership and replay

Only the provider-owned default endpoint receives verified Google Gemini evidence, dated model
advice, official native claims, and the official replay audience. Any endpoint supplied through
`with_endpoint` or `with_base_url` is caller-controlled even if its transport policy is labeled
official. It requires an explicit custom `ReplayDomain` and exposes only generic compatibility
claims.

This boundary does not model regions, projects, commercial availability, routing, pricing, quota,
or account entitlement. Those remain host-application concerns.

## Deliberately deferred

The current provider does not claim:

- stored/background Interactions lifecycle resources (`get` / `cancel` / `delete` endpoints);
- Live sessions or ephemeral tokens;
- multimodal batch embedding;
- GCS File registration;
- Veo video extension or broad multi-reference-image workflows.

Gemini Developer API image generation uses Interactions. On Vertex AI, `VertexGeminiImageModel`
supports both Gemini `:generateContent` image models and the historical `:predict` Imagen codec.
See [Vertex AI family support](google-vertex-gemini.md#families-and-support-evidence).

## Evidence

| Exact slice | Verified | Official source |
|---|---|---|
| Stable-v1 Interactions language | 2026-12-21 | [Interactions v1 API reference](https://aistudio.google.com/api-reference/interactions-api?api-version=v1) |
| Stable-v1 Interactions image generation | 2026-12-21 | [Gemini image generation](https://ai.google.dev/gemini-api/docs/image-generation) |
| v1beta Interactions buffered speech | 2026-12-21 | [Gemini speech generation](https://ai.google.dev/gemini-api/docs/speech-generation) |
| Stable-v1 Generate Content language, labeled Legacy upstream | 2026-08-08 | [Generate Content API (Legacy)](https://ai.google.dev/gemini-api/docs/generate-content/text-generation) |
| Stable-v1 text embedding | 2026-12-21 | [Gemini embeddings](https://ai.google.dev/gemini-api/docs/embeddings) |
| v1beta single-content multimodal embedding | 2026-08-15 | [Gemini embeddings](https://ai.google.dev/gemini-api/docs/embeddings) |
| Files metadata lifecycle & resumable upload (`upload` / `wait_until_active`) | 2026-08-08 (upload verified 2026-12-25) | [Gemini Files](https://ai.google.dev/gemini-api/docs/files) |
| v1beta CachedContents lifecycle | 2026-12-06 | [CachedContent API](https://ai.google.dev/api/caching) |
| v1beta Models catalog | 2026-12-16 | [Gemini Models API](https://ai.google.dev/api/models) |
| Veo portable `VideoModel` & long-running operation status | 2026-12-21 | [Veo video generation](https://ai.google.dev/gemini-api/docs/veo) |

Deterministic offline fixtures cover direct and streaming language settlement, trailing usage,
canonical tool arguments, replay parity, text and ordered multimodal embedding, image generation,
buffered speech, Files resumable upload/polling/get/list/delete, CachedContents operations,
Generate Content controls, Veo portable and native submit/status, endpoint provenance, replay
isolation, resource bounds, and sanitized diagnostics.
