# Google Gemini Provider Support

- Provider identity: `google`
- Technical platform: `gemini-api`
- Primary language mode: stable-v1 Interactions
- Secondary language mode: stable-v1 Generate Content, upstream `Legacy`
- Portable families: Language, Embedding, Image, and buffered Speech
- Provider-native surfaces: v1beta multimodal embedding, Files metadata, CachedContents, and Veo long-running jobs
- Interactions language, image, buffered speech, and model advisory refresh: 2026-12-21
- Exact protocol and resource dates: [Evidence](#evidence)
- Facade feature: `google`
- Provider crate: `siumai-provider-gemini`
- Protocol crate: `siumai-protocol-gemini`

This guide covers the Gemini API. Enable `google-vertex-gemini` in the facade or `vertex` in
`siumai-provider-gemini` for the separate Vertex publisher API, including Standard OAuth 2.0 and
Express Mode. [Gemini on Google Vertex AI](google-vertex-gemini.md)

`GeminiProvider` is the long-lived product owner. Public types use Gemini product terminology;
`google` remains the provider identity, facade feature, and typed provider-options namespace. The
configured provider is model-independent, synchronously constructed, network-free, cheap to clone,
and backed by one shared transport runtime.

```rust,no_run
use siumai::providers::google::models::{
    GEMINI_3_6_FLASH, GEMINI_EMBEDDING_001, GEMINI_NANO_BANANA_2_1,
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
let files = provider.files();
let caches = provider.cached_contents();
let veo = provider.veo();
# let _ = (language, legacy_generate_content, embedding, multimodal_embedding, image, files, caches, veo);
# Ok::<(), Box<dyn std::error::Error>>(())
```

Known model constants are dated hints, not an allowlist. Unknown future model IDs remain
constructible with protocol-baseline behavior; Siumai does not infer capabilities or defaults from
model-name patterns.

The stable-v1 Interactions catalog includes `gemini-helium`, Gemini 4 Neon, Hydrogen, and Carbon
for language and `gemini-nano-banana-3` alongside `gemini-nano-banana-2.1` for image generation.
For Gemini API Interactions, `gemini-4-argon` is deprecated in favor of `gemini-4-carbon` (with
automatic routing since 2026-12-15), and `gemini-3.7-flash` is deprecated in favor of
`gemini-3.8-flash`. `gemini-helium` supports all five thinking levels (`minimal`, `low`, `medium`,
`high`, `xhigh`) and automatic video processing. The Gemini 3.8 TTS hints apply to the buffered
v1beta speech path.
[Model advisories](model-advisories.md)

## Language API modes

`provider.language(model)` and `provider.interactions(model)` select stable-v1 Interactions. This is
the default `LanguageModelProvider` and Registry registration. Direct and streaming calls use
`POST /v1/interactions`, normalize caller-executed function arguments to one checked JSON value,
preserve provider-native replay as bounded opaque items, and require exactly one terminal outcome.

`provider.generate_content(model)` selects the distinct `gemini-generate-content` /
`generate-content` API mode. It uses the still-published stable-v1 `generateContent` and
`streamGenerateContent` operations, but Google currently labels the product path "Generate Content
API (Legacy)." Siumai records stable protocol maturity and Legacy upstream support independently.
It is never selected implicitly; callers may register it through
`provider.generate_content_registration()` when a route intentionally targets that mode.

Generate Content supports role-safe text and media input, assistant replay, local function tools,
structured output through `generationConfig.responseFormat.text`, sampling controls, thinking,
usage, and direct/stream parity. A finish reason remains provisional until trailing usage frames and
clean EOF have been processed. `[DONE]` is not treated as a valid Google settlement event.

`GeminiInteractionsOptions` controls storage, thinking level, and thinking summaries.
`siumai_provider_gemini::GeminiInteractionsControls` adds `with_service_tier` and
`with_hosted_tools`. Supported declarations include Google Search with web or image grounding,
Google Maps, Code Execution, URL Context, and File Search. Video user parts accept the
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

## Portable embedding, image, and speech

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
per-turn style through `siumai_provider_gemini::GeminiSpeechStyle`. Preview TTS IDs use the
original text-input codec with its default raw 24 kHz PCM output. The buffered adapter rejects
numeric speed and language overrides. Upstream maturity is `preview` and Siumai stability is
`experimental`.

## Provider-native Files, CachedContents, and Veo

`provider.files()` implements stable-v1 File metadata `get`, `list`, and `delete`. Upload and GCS
registration remain deferred because they have distinct upload/OAuth lifecycle and credential
requirements. Download URIs and provider error details are redacted from default diagnostics.

`GeminiProvider::cached_contents()` exposes v1beta `cachedContents` operations. Use `create`
with a `GeminiCreateCachedContentRequest`, read with `get` or paginated `list`, change expiration
with `update_ttl` using a relative TTL or an absolute timestamp, and remove a cache with `delete`.
Pass the returned `cache.name.as_str()` to `with_cached_content` on a Generate Content call using
the same model ID. [CachedContent API](https://ai.google.dev/api/caching)

`provider.veo()` implements the current provider-owned Veo 3.1 preview slice:

- text or inline-image submission through `predictLongRunning`;
- replay-bound typed operation references;
- explicit status retrieval;
- pending, succeeded, RAI-filtered, and failed states;
- no hidden polling, automatic download, or generic cross-provider video trait.

Submit requests are never automatically replayed because duplicate submission may create another
billable job. Status reads are semantically idempotent. Operation references cannot be reused across
different replay audiences.

Veo keeps the documented duration value set and the structural requirement that 1080p, 4K, and
first/last-frame interpolation use an eight-second duration. Model-specific availability such as
the current Veo 3.1 Lite 4K limitation remains dated product guidance rather than an SDK execution
allowlist; explicit typed resolution intent is encoded for known, private, and future model IDs.
Google remains authoritative for whether a selected model currently offers that resolution.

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

- stored/background Interactions lifecycle resources;
- Live sessions or ephemeral tokens;
- multimodal batch embedding;
- File upload or GCS registration;
- Veo automatic polling, download, extension, seed, or broad reference-image workflows.

Gemini API image generation uses Interactions. The `:predict` Imagen codec belongs to the
separate Vertex AI Standard provider. See [Vertex AI family support](google-vertex-gemini.md#families-and-support-evidence).

## Evidence

| Exact slice | Verified | Official source |
|---|---|---|
| Stable-v1 Interactions language | 2026-12-07 | [Interactions v1 API reference](https://aistudio.google.com/api-reference/interactions-api?api-version=v1) |
| Stable-v1 Interactions image generation | 2026-12-07 | [Gemini image generation](https://ai.google.dev/gemini-api/docs/image-generation) |
| v1beta Interactions buffered speech | 2026-12-07 | [Gemini speech generation](https://ai.google.dev/gemini-api/docs/speech-generation) |
| Stable-v1 Generate Content language, labeled Legacy upstream | 2026-08-08 | [Generate Content API (Legacy)](https://ai.google.dev/gemini-api/docs/generate-content/text-generation) |
| Stable-v1 text embedding | 2026-08-08 | [Gemini embeddings](https://ai.google.dev/gemini-api/docs/embeddings) |
| v1beta single-content multimodal embedding | 2026-08-15 | [Gemini embeddings](https://ai.google.dev/gemini-api/docs/embeddings) |
| File metadata lifecycle | 2026-08-08 | [Gemini Files](https://ai.google.dev/gemini-api/docs/files) |
| v1beta CachedContents lifecycle | 2026-12-06 | [CachedContent API](https://ai.google.dev/api/caching) |
| Veo submit and long-running operation status | 2026-08-08 | [Veo video generation](https://ai.google.dev/gemini-api/docs/veo) |

Deterministic offline fixtures cover direct and streaming language settlement, trailing usage,
canonical tool arguments, replay parity, text and ordered multimodal embedding, image generation,
buffered speech, Files get/list/delete, CachedContents operations, Generate Content controls,
Veo submit/status, endpoint provenance, replay isolation, resource bounds, and sanitized diagnostics.
