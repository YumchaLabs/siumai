# Cohere for Siumai

`siumai-provider-cohere` implements Cohere's native v2 Chat, Embedding, Rerank, and Audio
Transcription APIs plus the v1 Models catalog over Siumai's HTTP transport. The provider ID is
`cohere` on platform `public-api`.

For zero-ceremony selectors (`cohere`, `cohere::embedding`, `cohere::rerank`,
`cohere::transcription`) and the agent runtime, enable the `cohere` feature on the
[`siumai`](https://crates.io/crates/siumai) facade.

## Quickstart

```toml
[dependencies]
siumai-provider-cohere = "0.13.0"
siumai-core = "0.13.0"
```

```rust,no_run
use siumai_core::{CallOptions, LanguageModel, LanguageRequest, Message};
use siumai_provider_cohere::{CohereProvider, models};

async fn example() -> Result<Option<String>, Box<dyn std::error::Error>> {
    let provider = CohereProvider::from_env()?;
    let model = provider.language(models::language::COMMAND_A_PLUS)?;
    let request = LanguageRequest::new(vec![Message::user("Explain semantic reranking.")]);
    let response = model.generate(request, CallOptions::default()).await?;
    Ok(response.output_text())
}
```

`CohereProvider::from_env()` reads `COHERE_API_KEY`. Use `CohereProvider::builder(api_key)` to
configure a custom `EndpointConfig` via `with_endpoint(...)` or shared transport settings via
`with_http_transport_settings(...)`. Construction, model lookup, and `provider.registration()` are
synchronous and network-free; clones share one HTTP transport runtime.

## Model families and native surfaces

| Surface | Handle / method | Wire endpoint |
| --- | --- | --- |
| Language (Chat & SSE) | `provider.language(model)` (`CohereLanguageModel`) | `POST /v2/chat` |
| Embedding | `provider.embedding(model)` (`CohereEmbeddingModel`) | `POST /v2/embed` |
| Rerank | `provider.reranker(model)` / `rerank_model` (`CohereRerankModel`) | `POST /v2/rerank` |
| Transcription (modeled) | `provider.transcription(model)` (`CohereTranscriptionModel`) | `POST /v2/audio/transcriptions` |
| Transcription (model-less) | `provider.transcriptions()` (`CohereTranscriptions`) | `POST /v2/audio/transcriptions` |
| Models catalog | `provider.models()` (`CohereModels` + `RemoteModelCatalog`) | `GET /v1/models` |

### Chat controls (`CohereChatOptions`)

Bind `provider_options::CohereChatOptions` with `CallOptions::with_provider_options_for` to
configure native v2 Chat controls:

- **Thinking & reasoning**: `with_thinking(CohereThinking::Enabled { token_budget })` or
  `CohereThinking::Disabled` (portable `GenerationConfig::reasoning` enables/disables thinking).
- **Grounded citations & documents**: `with_documents(Vec<CohereDocument>)` and
  `with_citation_mode(CohereCitationMode::{Enabled, Disabled, Fast, Accurate, Off})` /
  `with_citation_options(CohereCitationOptions)`.
- **Tools & structured output**: `with_strict_tools(true)`, `with_response_format(CohereResponseFormat)`,
  `CohereToolPlan` message annotations for explicit assistant `tool_plan` replay, and multimodal
  `ToolOutcome::Parts` tool results.
- **Sampling, media, & priority**: `with_k`, `with_frequency_penalty`, `with_presence_penalty`,
  `with_safety_mode(CohereSafetyMode)`, `with_logprobs`, `with_priority(0..=999)`, and automatic
  data-URI encoding for inline `MediaData::Bytes` images.

### Embeddings, Rerank, and Transcription

- **Embeddings**: supports portable text embeddings (`EmbeddingModel`) and provider-native
  multimodal `CohereEmbeddingInput` / `CohereEmbeddingPart` inputs, configurable via
  `CohereEmbeddingOptions` (`input_type`, `truncate`, `embedding_types`).
- **Rerank**: ranks documents with `RerankModel` and `CohereRerankOptions`.
- **Transcription**: supports MP3, WAV, FLAC, AAC, M4A, and OGG up to 25 MB with a required
  language code (`CohereTranscriptionOptions` for modeled calls, `CohereTranscriptionRequest` for
  model-less calls).

## Model hints

Model identifiers remain open input. Dated catalog constants live under `models`:

- `models::language`: `COMMAND_A_PLUS`, `COMMAND_A`, `COMMAND_A_REASONING`, `COMMAND_A_TRANSLATE`,
  `COMMAND_A_VISION`, `COMMAND_R7B`, `COMMAND_R`, `COMMAND_R_PLUS`, `NORTH_MINI_CODE`,
  `NORTH_SMALL_TRANSLATE`, and the `TINY_AYA_*` hints.
- `models::embedding`: `EMBED_V5_PRO`, `EMBED_V5_FAST`, `EMBED_V4`, and v3 hints.
- `models::rerank`: `RERANK_V5_PRO`, `RERANK_V5_FAST`, `RERANK_V4_PRO`, `RERANK_V4_FAST`, and
  `RERANK_V3_5`.
- `models::transcription`: `TRANSCRIBE_2`, `TRANSCRIBE_2_NANO`, `TRANSCRIBE_MARCH_2026`, and
  `TRANSCRIBE_ARABIC_JULY_2026`.
