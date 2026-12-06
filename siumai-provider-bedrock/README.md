# Amazon Bedrock Runtime for Siumai

`siumai-provider-bedrock` implements Amazon Bedrock Runtime over Siumai's HTTP transport.
The provider ID is `amazon-bedrock` and the platform ID is `aws`. Model handles use the
`bedrock-converse` protocol with the `converse` mode or the `bedrock-invoke` protocol
with the `invoke` mode.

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

`BedrockProvider` shares one configured transport across inexpensive clones and model
handles. Construction, registration, and model lookup are synchronous and network-free.
`language`, `embedding`, and `image` accept model IDs, inference profiles, and ARNs. The
`models` constants are dated examples. The caller selects the region, model, and profile.

## Credentials and endpoints

`from_env()` reads `AWS_REGION` or falls back to `AWS_DEFAULT_REGION` when it is absent.
A nonempty `AWS_BEARER_TOKEN_BEDROCK` selects Bearer authentication. Otherwise the builder
requires both `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` and accepts `AWS_SESSION_TOKEN`.

`BedrockProvider::builder()` supports explicit `BedrockCredential::api_key` or
`BedrockCredential::sigv4`. Add a temporary session token with `with_session_token`.
`BedrockCredential::sigv4_provider` accepts a host-owned async `BedrockCredentialSource`
that supplies `BedrockSigV4Credentials` and a `CredentialRevision`. The source manages
STS acquisition, caching, and expiry. An unauthorized replay-safe request can ask the
source for refreshed credentials while identifying the rejected revision. Requests for
Converse, ConverseStream, and images each use one transport attempt. Embeddings permit
transport retries and credential refresh under the configured attempt policy.

Official regional endpoints use `bedrock-runtime.{region}.amazonaws.com` in standard
AWS regions and GovCloud and `bedrock-runtime.{region}.amazonaws.com.cn` in China.
`with_endpoint` accepts a transport `EndpointConfig`, an explicit custom `ReplayDomain`,
and an explicit credential. Custom SigV4 configurations also need a signing region.
`BedrockCredential::unauthenticated` is available for an explicitly configured custom
endpoint. For official configurations serving distinct accounts, use a distinct
non-secret `with_replay_scope` for each account. For a custom endpoint use a replay audience
specific to the endpoint and an appropriate caller scope.

## Language models

Converse projects leading system and developer instructions to `system`. User media uses
inline image or document bytes. A document requires a text block in its message. Document
names use a bounded, sanitized basename. `BedrockCachePoint` adds a prompt-cache checkpoint
after a message, content block, or tool. The `BedrockCacheTtl` values encode `5m` and `1h`.

`BedrockConverseOptions` controls guardrails, latency, service tier, reasoning, bounded
model-specific fields, response field paths, and invocation metadata. Call options use the
canonical `amazon-bedrock` namespace required by Siumai's configured model binding. Cache
annotations use `bedrock` and the `converse` API mode. Use `with_provider_options_for` for
guardrails, request metadata, additional model request fields, or an image negative prompt.
The provider returns requested model response fields under `provider_metadata()["bedrock"]`.

The portable reasoning control maps to verified Claude adaptive-thinking and Nova 2 Lite
controls for those models. Explicit `BedrockReasoningConfig` variants choose a native
reasoning format, including Claude manual budgets. When both are supplied they must agree.
For Claude Sonnet 5.5 and Opus 5.5, the typed reasoning control supports adaptive thinking.
Visible reasoning is available in the response. Replay uses the signed or redacted opaque
block and requires matching provider scopes and model IDs. For conversation history, use
`LanguageResponse::project_assistant_history()` so the opaque block stays alongside the text.
Preserve the preceding turns because Claude binds reasoning to its conversation prefix.
See [adaptive thinking] and [preserved thinking].

`CallOptions::with_tools_disabled(true)` omits `toolConfig`. An absent tool choice, `Auto`,
and `None` are accepted when tools are absent or suppressed. `Required` and `Named` require
enabled tools. With tools enabled, use `Auto`, `Required`, or `Named`. `None` is unsupported
in that configuration. Ordinary successful tool results use text for a string and `json` for
other values. `BedrockToolResultContent::success` constructs explicit text, JSON, and inline
image blocks in one result. Tool input must be a JSON object.

A `StructuredOutputSpec` requests native `outputConfig.textFormat` schema-constrained output.
Bedrock applies its JSON Schema rules for either value of the portable `strict` flag.

ConverseStream verifies both EventStream CRCs, respects frame and event limits, and completes
only after `messageStop` and clean framing EOF. This lets usage metadata following `messageStop`
reach the final response. Truncation and guardrail intervention are incomplete response reasons.
A framing, protocol, or service failure after stream setup yields one failed terminal event and
retains bounded partial output when available.

AWS reports `inputTokens` as the non-cached input bucket. Siumai sets `no_cache_input_tokens`
to `inputTokens` and computes `input_tokens` as `inputTokens + cacheReadInputTokens +
cacheWriteInputTokens`, adding the reported cache counts. Omitted cache counts stay individually
unknown. `total_tokens` is normalized input plus `outputTokens` when both base buckets are
reported. Otherwise Siumai preserves a reported `totalTokens` if available. The API combines
reasoning and visible output tokens, so their individual counts remain unknown.

## InvokeModel

- **Titan Text Embeddings v1 and v2** accept one text per call. V2 supports normalization,
  dimensions of 256, 512, or 1024, and float plus optional binary output.
- **Cohere Embed v3 and v4** accept up to 96 texts per call. The default input type is
  `search_document`. Embed v4 supports selectable output dimensions. If `embedding_types`
  is supplied, include `Float` for the portable embedding response. Supplementary encodings
  are available under `response.provider["bedrock"]["embeddings"]`.
- **Nova Canvas and Titan Image Generator** support `TEXT_IMAGE` with PNG output.
  `BedrockImageOptions` supplies quality, CFG scale, negative text, a seed, and Nova Canvas
  styles. Each generated artifact is bounded to 20 MiB after decoding. Use transport settings
  or call options to set suitable timeouts for image generation.

Unrecognized embedding model IDs use the single-text Titan baseline, with `cohere.embed-*`
selecting Cohere's text contract. Unrecognized image model IDs use the `TEXT_IMAGE` baseline.
Language model IDs use Converse without guessing any model-specific defaults.

## Support evidence

Verified against AWS documentation on 2026-12-06. The official AWS scopes are native and use
Siumai's stable model-family traits. Offline fixtures cover request shape, response decoding,
the credential lifecycle, and stream framing. Model support varies by model and region.

| Family | API mode | Official reference |
| --- | --- | --- |
| Language | Converse and ConverseStream | [Converse], [ConverseStream], [prompt caching], [structured outputs] |
| Embedding | InvokeModel | [Titan Text Embeddings], [Cohere Embed v3], [Cohere Embed v4] |
| Image | InvokeModel | [Nova Canvas], [Titan Image Generator] |

[Authentication], [SigV4], [regional endpoints], [EventStream], and [model cards] document
cross-cutting wire and model behavior.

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
[Authentication]: https://docs.aws.amazon.com/bedrock/latest/userguide/api-keys.html
[SigV4]: https://docs.aws.amazon.com/IAM/latest/UserGuide/reference_sigv-create-signed-request.html
[regional endpoints]: https://docs.aws.amazon.com/general/latest/gr/bedrock.html
[EventStream]: https://smithy.io/2.0/aws/amazon-eventstream.html
[model cards]: https://docs.aws.amazon.com/bedrock/latest/userguide/model-cards.html
