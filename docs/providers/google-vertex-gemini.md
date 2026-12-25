# Gemini on Google Vertex AI

Enable `google-vertex-gemini` in the facade and import types from
`siumai::providers::google_vertex_gemini`. Direct users enable `vertex` in `siumai-provider-gemini`
and use `siumai_provider_gemini::vertex`. The provider ID and typed options namespace are
`google-vertex-gemini`, on platform `vertex-ai`. For Gemini Developer API Interactions and its
resource APIs, see the [Gemini API guide](google.md).

## Standard mode

Supply the Google Cloud project and location. Siumai addresses the publisher base path
`/v1/projects/{project}/locations/{location}/publishers/google`. Pass a publisher model ID such
as `gemini-4-hydrogen` as a single path segment.

| Location | HTTPS host |
|---|---|
| `global` | `aiplatform.googleapis.com` |
| Regional, for example `us-central1` | `{location}-aiplatform.googleapis.com` |
| `eu` or `us` | `aiplatform.{location}.rep.googleapis.com` |

The following example constructs handles offline with a placeholder project and token. For live
calls, supply your project's credentials and check availability for each model at the selected
location.
[Google Cloud endpoint documentation](https://docs.cloud.google.com/gemini-enterprise-agent-platform/resources/locations)

```rust,no_run
use siumai::Siumai;

let hub = Siumai::builder()
    .google_vertex_gemini()
    .configure(|builder| {
        builder
            .with_project_location("example-project", "global")
            .with_bearer_token("offline-token")
    })
    .build()?;
let language = hub.language("gemini-4-hydrogen")?;
let embeddings = hub.embedding("gemini-embedding-001")?;
let image = hub.image("gemini-nano-banana-3")?;
let video = hub.video("veo-3.1-generate-001")?;
# let _ = (language, embeddings, image, video);
# Ok::<(), Box<dyn std::error::Error>>(())
```

`with_bearer_token` keeps a static OAuth 2.0 access token and applies `Authorization: Bearer`.
For short-lived credentials, pass an `Arc<dyn VertexGeminiTokenSource>` to `with_token_source`.
The async `token()` method returns a validated `VertexGeminiAccessToken` when a request is
authenticated, and dynamic token sources support automatic refresh on HTTP `401 Unauthorized`
rejections with monotonic credential revisions. The host supplies, caches, and refreshes tokens
from its chosen credential source, including Application Default Credentials. Provider creation
and model lookup are network-free.
See [Google Cloud authentication](https://docs.cloud.google.com/gemini-enterprise-agent-platform/machine-learning/authentication)
and the [offline token rotation example](../../siumai/examples/vertex_gemini.rs).

## Express Mode

`VertexGeminiProvider::builder().with_express_api_key(key).build()?` selects
`https://aiplatform.googleapis.com/v1/publishers/google` and uses the `x-goog-api-key` header.
In Siumai, this mode binds the language family for Generate Content and SSE. Embedding, image, and
video model lookup returns `ModelLookupError::UnsupportedFamily` for an Express provider.
[Google Cloud Express Mode reference](https://docs.cloud.google.com/gemini-enterprise-agent-platform/reference/express-mode/api-reference)

## Environment and lazy selectors

`VertexGeminiProvider::from_env()` and `Siumai::builder().google_vertex_gemini_from_env()` use
these settings in order.

1. `GOOGLE_VERTEX_API_KEY` selects Express Mode when set.
2. For Standard mode, supply `GOOGLE_VERTEX_ACCESS_TOKEN` and `GOOGLE_VERTEX_PROJECT` or its
   fallback `GOOGLE_CLOUD_PROJECT`.
3. `GOOGLE_VERTEX_LOCATION` falls back to `GOOGLE_CLOUD_LOCATION`, then to `global`.

`vertex_gemini`, `vertex_gemini::embedding`, `vertex_gemini::image`, and `vertex_gemini::video`
share a retryable, process-wide provider slot. The slot retains the endpoint, mode, and client
after successful initialization. Standard environment configuration validates the initial token and
reads the current `GOOGLE_VERTEX_ACCESS_TOKEN` at each request's authentication step, including
calls through the shared selectors. A long-lived host can rotate short-lived credentials through an
explicit token source with the same behavior. An Express key is read during initialization.

For the live Standard-mode call below, configure the project, OAuth token, and the location that
serves your chosen model. The call requires `runtime`.

```rust,no_run
use siumai::{generate_text, vertex_gemini};

# async fn ask() -> Result<(), siumai::Error> {
let reply = generate_text(vertex_gemini("gemini-4-hydrogen"))
    .prompt("Explain how a redwood grows.")
    .await?
    .into_completed()?;
println!("{}", reply.text);
# Ok(())
# }
```

Use `embed_text(vertex_gemini::embedding(model), text)` for a single text embedding,
`generate_image(vertex_gemini::image(model)).prompt(text)` for either Gemini `:generateContent`
image generation (`gemini-*` models) or a compatible Imagen `:predict` deployment, and
`start_video(vertex_gemini::video(model))` / `generate_video(vertex_gemini::video(model))` for
Veo video generation. `VertexGeminiGenerateContentOptions` supplies typed `top_k`, thinking, hosted
tools, safety settings, media resolution, and cached-content references for Generate Content;
`VertexGeminiGenerateContentControls` adds request-level `cache_control`, and
`GeminiGenerateContentMediaProcessing` annotates video parts with `mediaProcessing`. Standard
mode registers Language, Embedding, Image, and Video through `provider.registration()`. Express
registers Language.

## Model advisories

The Standard Generate Content and Veo catalog was refreshed on 2026-12-21. It includes
`gemini-helium`, `gemini-4-neon`, `gemini-4-hydrogen`, `gemini-4-carbon`, and `gemini-3.8-flash`
as active language IDs, and `veo-3.1-generate-001` as an active video ID. On Vertex AI,
`gemini-4-argon` is deprecated in favor of `gemini-4-carbon`, and `gemini-3.7-flash` and
`gemini-3.6-flash` are deprecated in favor of `gemini-4-hydrogen`. Express Mode has an empty
advisory catalog. Both modes accept open model IDs.
[Vertex model versions](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/model-versions) ·
[Model advisories](model-advisories.md)

## Families and support evidence

| Mode and family | Protocol / API mode | Wire operations | Siumai fidelity and stability | Upstream scope | Official evidence verified 2026-12-21 |
|---|---|---|---|---|---|
| Standard language | `gemini-generate-content` / `generate-content` | `:generateContent`, `:streamGenerateContent?alt=sse` | Native, stable | v1, active | [Generate Content](https://docs.cloud.google.com/vertex-ai/docs/reference/rest/v1/projects.locations.publishers.models/generateContent), [streaming](https://docs.cloud.google.com/gemini-enterprise-agent-platform/reference/rest/v1/projects.locations.publishers.models/streamGenerateContent) |
| Standard text embedding | `vertex-predict` / `text-embedding-predict` | `:predict` | Native, stable | v1, active | [Text embeddings API](https://docs.cloud.google.com/gemini-enterprise-agent-platform/reference/models/text-embeddings-api), [limits](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/embeddings/get-text-embeddings) |
| Standard image (Gemini & Imagen) | `vertex-predict` / `imagen-predict` (routes `gemini-*` to `:generateContent`) | `:generateContent` (`gemini-*`), `:predict` (Imagen) | Native, stable | v1 (`gemini-*` active; historical Imagen models retired) | [Model lifecycle](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/model-versions), [Imagen request shape](https://docs.cloud.google.com/vertex-ai/generative-ai/docs/image/generate-images) |
| Standard Veo video | `gemini-veo` / `veo-predict-long-running-v1` | `:predictLongRunning`, `:fetchPredictOperation` | Native, stable | v1, active (`veo-3.1-generate-001`) | [Veo 3.1 on Vertex AI](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/veo/3-1-generate) |
| Express language | `gemini-generate-content` / `generate-content` | `:generateContent`, `:streamGenerateContent?alt=sse` | Native, stable | v1, preview upstream | [Express Mode REST](https://docs.cloud.google.com/gemini-enterprise-agent-platform/reference/express-mode/api-reference) |

- **Text embeddings**: the `predict` codec sets `autoTruncate: false`. `gemini-embedding-001` takes
  one input with up to 3,072 output dimensions. The local batch limit for other `predict` IDs is
  250. Known legacy text models `text-embedding-004`, `text-embedding-005`, and
  `text-multilingual-embedding-002` have a 768-dimension cap. Gemini Embedding 2 and its preview ID
  require the separate Vertex `embedContent` API and return `Unsupported` from this `predict`
  handle. [Vertex embedContent reference](https://docs.cloud.google.com/gemini-enterprise-agent-platform/reference/rest/v1/projects.locations.publishers.models/embedContent)
- **Gemini `:generateContent` image generation**: `VertexGeminiImageModel` automatically routes
  model IDs starting with `gemini-` (such as `gemini-nano-banana-3` or `gemini-2.5-flash-image`)
  to `:generateContent` with `generationConfig.responseModalities = ["IMAGE"]`, full
  `usageMetadata` decoding, PNG/JPEG/WebP output, optional signed 32-bit `seed`,
  `max_outputs_per_call: 1`, and typed `VertexGeminiImageOptions` (`with_aspect_ratio`,
  `with_image_size`, and `with_person_generation(VertexGeminiPersonGeneration)`). Exact pixel
  dimensions (`ImageRequest::with_size`) return `ErrorKind::Unsupported`.
- **Imagen `:predict` image generation**: non-`gemini-*` model IDs use `:predict` with one to four
  outputs, optional PNG or JPEG format, `aspect_ratio`, and unsigned 32-bit `seed`. The portable
  handle rejects exact pixel dimensions. `imagen-4.0-generate-001` was retired upstream on June 30,
  2026; the codec remains available for compatible deployments and open model IDs.
  [Google Cloud model lifecycle](https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/model-versions)
- **Veo video generation**: `VertexGeminiProvider::video(model)` (`vertex_gemini::video(model)`)
  returns a `GeminiVideoModel` implementing `VideoModel`. It submits with `:predictLongRunning`
  (`ReplaySafety::Never`), checks status with `POST :fetchPredictOperation`
  (`ReplaySafety::SemanticallyIdempotent`), accepts portable `VideoRequest::{aspect_ratio,
  duration_seconds, resolution, seed}`, and binds typed `VertexVeoOptions(GeminiVeoConfig)` via
  `CallOptions::with_provider_options_for`.
- Text embedding and image calls use `ReplaySafety::Never`. Missing usage stays unknown. The
  offline provider fixtures cover request paths, authentication and 401 refresh, SSE settlement,
  text embeddings, Gemini `:generateContent` and Imagen `:predict` image decoding, Veo submit and
  status polling, and request validation.

## Custom publishers and replay

For a caller-controlled publisher base URL, configure `with_endpoint(EndpointConfig)`,
`with_auth(Arc<dyn AuthApplier>)`, and `with_replay_domain(ReplayDomain::custom(...))`.
`VertexGeminiCredential::into_auth` prepares a credential applier for a trusted endpoint. Set a
non-secret replay audience for the endpoint and a caller scope for the account boundary. The
profile exposes generic compatibility for that endpoint. Standard native history is scoped to its
project and location. Express history is bound to the configured provider instance. See the
[transport contract](../architecture/transport-contract.md).
