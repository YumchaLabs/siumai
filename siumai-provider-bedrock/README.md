# Amazon Bedrock for Siumai

`siumai-provider-bedrock` implements Amazon Bedrock Runtime and Agent Runtime over Siumai's HTTP
transport. The provider ID is `amazon-bedrock` and the platform ID is `aws`. Model handles expose
Converse, InvokeModel, and [Rerank].

```rust,no_run
use siumai_core::{CallOptions, LanguageModel, LanguageRequest, Message};
use siumai_provider_bedrock::{BedrockProvider, models};

async fn example() -> Result<Option<String>, Box<dyn std::error::Error>> {
    let provider = BedrockProvider::from_env()?;
    let model = provider.language(models::AMAZON_NOVA_LITE)?;
    let request = LanguageRequest::new(vec![Message::user("Explain how prompt caching works.")]);
    let response = model.generate(request, CallOptions::default()).await?;
    Ok(response.output_text())
}
```

`BedrockProvider` clones and model handles share the provider configuration. With official SigV4
configuration, Converse and InvokeModel share the `bedrock-runtime` transport, and Rerank uses a
separate `bedrock-agent-runtime` transport. Construction, registration, and model lookup are
synchronous and network-free.
`language`, `language_with_family`, `embedding`, `embedding_with_dialect`, `image`, and `image_edit`
accept model IDs, inference profiles, and ARNs. The `models` constants are dated examples. The
caller selects the region, model, and profile.

## Credentials and endpoints

`from_env()` reads `AWS_REGION` or falls back to `AWS_DEFAULT_REGION` when it is absent.
A nonempty `AWS_BEARER_TOKEN_BEDROCK` selects Bearer authentication. Otherwise the builder
requires both `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY`. An empty `AWS_SESSION_TOKEN`
is treated as absent. `from_env()` also honors `AWS_ENDPOINT_URL_BEDROCK_RUNTIME`,
`AWS_ENDPOINT_URL_BEDROCK_AGENT_RUNTIME`, and the generic `AWS_ENDPOINT_URL` fallback.

`BedrockProvider::builder()` supports explicit `BedrockCredential::api_key` or
`BedrockCredential::sigv4`. Add a temporary session token with `with_session_token`.
`BedrockCredential::sigv4_provider` accepts a host-owned async `BedrockCredentialSource`
that supplies `BedrockSigV4Credentials` and a `CredentialRevision`. Implementations can
import `AuthRefresh` and `CredentialRevision` from this crate. The source manages STS
acquisition, caching, and expiry. Explicit pre-execution rejections — including HTTP 403
`ExpiredTokenException` credential refresh, `429`, and `503`/`529` overload rejections — can retry
within the configured `RetryPolicy` attempt budget; ambiguous post-submission failures remain
strictly non-replayed under `ReplaySafety::Never`. Embeddings permit broader retries under the
configured attempt policy.

Official regional endpoints use `bedrock-runtime.{region}.amazonaws.com` in standard
AWS regions and GovCloud, `.amazonaws.com.cn` in China, and `.amazonaws.eu` in the
European Sovereign Cloud.
`with_endpoint` accepts a transport `EndpointConfig`, an explicit custom `ReplayDomain`,
and an explicit credential. Custom SigV4 configurations also need a signing region.
`BedrockCredential::unauthenticated` is available for an explicitly configured custom
endpoint. Official provider instances isolate reasoning replay by default. Share an explicit,
non-secret `with_replay_scope` across instances serving the same AWS account and region when
their histories need to interoperate. For a custom endpoint use a replay audience specific to
the endpoint and an appropriate caller scope.

## Language models

Converse projects leading system and developer instructions to `system`. User media accepts inline
bytes or validated `s3://bucket/key` URLs for images, `video/*` (`mkv`, `mov`, `mp4`, `webm`,
`flv`, `mpeg`, `mpg`, `wmv`, `3gpp`; inline up to 25 MiB), and supported documents. Attach
`BedrockS3SourceAnnotation::new().with_bucket_owner("123456789012")` to a media part for
cross-account `s3Location.bucketOwner` access. Bedrock allows up to five documents per wire message
and requires a text block in each message that contains a document. Consecutive messages with the
same wire role are merged before applying these limits. Document names use a bounded, sanitized
basename and are automatically deduplicated across a request (`document`, `document-2`, ...).
Image dimensions are limited to 8,000 pixels on each axis. `BedrockCachePoint` adds a checkpoint
after a message, content block, or tool where the selected model supports it. For Claude, place
`1h` checkpoints before `5m` or default checkpoints in tools, system, and message order.

When binding an Application Inference Profile ARN whose identifier does not reveal its backing
model, use `BedrockProvider::language_with_family(arn, BedrockModelFamily::Anthropic)` (or
`BedrockModelFamily::AmazonNova`) so local cache-point, reasoning, and strict-tool rules select the
intended model family.

`BedrockConverseOptions` controls guardrails, latency, service tier, reasoning, thinking display,
Claude beta opt-ins (`anthropic_beta`), Nova v1 `nova_top_k`, bounded model-specific fields,
response field paths, and invocation metadata. Call options use the canonical `amazon-bedrock`
namespace required by Siumai's configured model binding. Cache annotations use `bedrock` and the
`converse` API mode. Use `with_provider_options_for` for guardrails, request metadata, additional
model request fields, or an image negative prompt. The response returns requested model fields,
metrics, service tier, and performance configuration under `provider_metadata()["bedrock"]`. When
AWS returns a trace, the `trace` entry identifies an opaque response content part with kind
`bedrock-converse-trace`. Read its bounded payload with `OpaqueProviderItem::data()`. The item's
default `Debug` redacts the payload.

The portable reasoning control maps to verified Claude adaptive-thinking and Nova 2 Lite
controls for those models. Explicit `BedrockReasoningConfig` variants choose a native
reasoning format, including Claude manual budgets (`BudgetTokens`), `Adaptive`,
`Effort(BedrockReasoningEffort::{Low, Medium, High, XHigh, Max})`, `BetweenTools` (via
`with_between_tools_thinking()`), and `NovaEffort`. `with_thinking_display` selects
`BedrockThinkingDisplay::{Summarized, Omitted}`. When both portable and explicit controls are
supplied they must agree. Claude Opus 5.6, Sonnet 5.6, Sonnet 5.5, Opus 5.5, Fable 5.2, and
Mythos 5.2 use adaptive thinking in this typed control. `BedrockConverseOptions::nova_top_k` sets
top-k sampling for supported Nova v1 models. Visible and `redactedReasoning` blocks decode cleanly;
replay uses the signed or redacted opaque block and requires matching provider scopes and model
IDs. For conversation history, use `LanguageResponse::project_assistant_history()` so the opaque
block stays alongside the text. Preserve the preceding turns because Claude binds reasoning to its
conversation prefix. See [adaptive thinking] and [preserved thinking].

`CallOptions::with_tools_disabled(true)` removes tools and tool choice from ordinary model
requests. Managed prompt versions own their saved tools, so requests that require tool
suppression fail locally. A Prompt Management ARN can invoke a saved template without
additional messages. AWS requires any system instructions, inference parameters, additional
model request fields, and tool configuration to come from that template.

Tool input schemas must declare a top-level object. `ToolSpec::strict` is wired for supported
Claude models. Tool results must match distinct call IDs from the preceding assistant turn.
Ordinary successful results encode as text or JSON and omit `status`, and portable multimodal
`ToolOutcome::Parts` is supported end-to-end. `BedrockToolResultContent::success` also builds an
annotated `MessagePart` for explicit native text, JSON, and inline image blocks. Use
`Message::new(MessageRole::Tool, [part])` to put it in history. Bedrock reports server-side tool
calls as unsupported.

A `StructuredOutputSpec` requests native `outputConfig.textFormat` schema-constrained output.
Bedrock applies its JSON Schema rules for either value of the portable `strict` flag.

ConverseStream verifies both EventStream CRCs and uses the configured transport frame, event,
and header limits. A complete stream requires `messageStop`, then `metadata`, then clean EOF.
Citations become text and citation parts. Other documented native content can be retained as
bounded, scope-bound opaque parts. Malformed output, context window exhaustion, and output token
exhaustion have distinct termination reasons. A framing, protocol, or service failure after
stream setup yields one failed terminal event preserving bounded partial output and provider error
codes when available.

AWS reports `inputTokens` as the non-cached input bucket. Siumai sets `no_cache_input_tokens`
to `inputTokens` and computes `input_tokens` as `inputTokens + cacheReadInputTokens +
cacheWriteInputTokens`, adding the reported cache counts. Omitted cache counts stay individually
unknown. `total_tokens` is normalized input plus `outputTokens` when both base buckets are
reported. Otherwise Siumai preserves a reported `totalTokens` if available. The API combines
reasoning and visible output tokens, so their individual counts remain unknown.

## Rerank

With SigV4 credentials, `provider.rerank(models::AMAZON_RERANK_1_0)` binds a model for `POST /rerank`
on the regional Agent Runtime endpoint. `RerankModel::rerank` follows continuation tokens within
one call deadline, up to 32 pages. Use `BedrockRerankModel::rerank_page` and bind
`BedrockRerankOptions::next_token` for explicit single-page calls. [Rerank]

## InvokeModel

- **Titan Text Embeddings v1 and v2** accept one text per call. V2 supports normalization,
  dimensions of 256, 512, or 1024, and float plus optional binary output.
- **Cohere Embed v3 and v4** accept up to 96 texts per call. The default input type is
  `search_document`. Embed v4 supports selectable output dimensions. If `embedding_types`
  is supplied, include `Float` for the portable embedding response. Supplementary encodings
  are available under `response.provider["bedrock"]["embeddings"]`.
- **Historical image and image-edit codecs** retain `TEXT_IMAGE` generation and inpainting /
  outpainting (`BedrockImageEditModel`) compatibility for Nova Canvas and Titan Image Generator.
  Treat both codecs as historical as of September 30, 2026, when Nova Canvas reached end of life.
  AWS lists Titan Image Generator v2 separately in its legacy lifecycle information.
  `BedrockImageOptions` and `BedrockImageEditOptions` describe their historical wire settings. The
  codecs remain available for compatible endpoints and offline fixtures. See the [Nova Canvas model card]
  and [Titan Image Generator model card].

Unrecognized embedding model IDs use the single-text Titan baseline, with `cohere.embed-*`
selecting Cohere's text contract. For an application inference profile ARN that hides its backing
model, call `BedrockProvider::embedding_with_dialect` with the corresponding
`BedrockEmbeddingDialect`. This selects the wire codec locally. Unrecognized image model IDs
use the `TEXT_IMAGE` baseline. Language model IDs use Converse with protocol defaults.

## Support evidence

Protocol scopes verified against AWS documentation through 2026-12-10, Claude 5.6 model hints
verified 2026-12-24, and v0.13.0 Converse media/reasoning extensions verified 2026-12-25. The
official AWS scopes are native and use Siumai's stable model-family traits. Offline fixtures cover
request shape, response decoding, the credential lifecycle, and stream framing. Model support
varies by model and region.

| Family | API mode | Official reference |
| --- | --- | --- |
| Language | Converse and ConverseStream | [Converse], [ConverseStream], [prompt caching], [structured outputs] |
| Embedding | InvokeModel | [Titan Text Embeddings], [Cohere Embed v3], [Cohere Embed v4] |
| Historical image & image-edit codecs | InvokeModel | [Nova Canvas], [Titan Image Generator] |
| Rerank | Agent Runtime `POST /rerank` | [Rerank] |

[Authentication], [SigV4], [regional endpoints], [EventStream], and [model cards] document
cross-cutting wire and model behavior.

The offline structured-output repair fixture exercises Bedrock with `siumai-runtime` in an
independent test package. Run it from the workspace root with the configured Cargo target directory.

```sh
cargo test --manifest-path siumai-provider-bedrock/tests/structured-repair/Cargo.toml --test structured_repair
```

[Rerank]: https://docs.aws.amazon.com/bedrock/latest/APIReference/API_agent-runtime_Rerank.html
[Converse]: https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_Converse.html
[ConverseStream]: https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_ConverseStream.html
[prompt caching]: https://docs.aws.amazon.com/bedrock/latest/userguide/prompt-caching.html
[structured outputs]: https://docs.aws.amazon.com/bedrock/latest/userguide/structured-output.html
[adaptive thinking]: https://docs.aws.amazon.com/bedrock/latest/userguide/claude-messages-adaptive-thinking.html
[preserved thinking]: https://docs.aws.amazon.com/bedrock/latest/userguide/claude-messages-thinking-block-binding.html
[Titan Text Embeddings]: https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters-titan-embed-text.html
[Cohere Embed v3]: https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters-embed-v3.html
[Cohere Embed v4]: https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters-embed-v4.html
[Nova Canvas]: https://docs.aws.amazon.com/nova/latest/userguide/image-gen-req-resp-structure.html
[Titan Image Generator]: https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters-titan-image.html
[Nova Canvas model card]: https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-amazon-nova-canvas.html
[Titan Image Generator model card]: https://docs.aws.amazon.com/es_es/bedrock/latest/userguide/model-card-amazon-titan-image-generator-g1-v2.html
[Authentication]: https://docs.aws.amazon.com/bedrock/latest/userguide/api-keys.html
[SigV4]: https://docs.aws.amazon.com/IAM/latest/UserGuide/reference_sigv-create-signed-request.html
[regional endpoints]: https://docs.aws.amazon.com/general/latest/gr/bedrock.html
[EventStream]: https://smithy.io/2.0/aws/amazon-eventstream.html
[model cards]: https://docs.aws.amazon.com/bedrock/latest/userguide/model-cards.html
