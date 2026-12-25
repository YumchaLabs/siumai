# Amazon Bedrock Runtime

Enable `aws-bedrock` in the facade for `bedrock`, `bedrock::embedding`, `bedrock::image`,
`bedrock::image_edit`, and `bedrock::rerank`.
Use `Siumai::builder().aws_bedrock()` or `siumai::providers::aws_bedrock::BedrockProvider`
for explicit configuration. The provider ID is `amazon-bedrock` on platform `aws`. Building
a provider and binding model handles are network-free. Choose the region and model ID or
inference profile for your AWS deployment.

## Authentication and endpoint overrides

Set `AWS_REGION` or its fallback `AWS_DEFAULT_REGION`. A nonempty `AWS_BEARER_TOKEN_BEDROCK`
selects Bearer API key authentication. Otherwise set `AWS_ACCESS_KEY_ID` and
`AWS_SECRET_ACCESS_KEY` for SigV4, with `AWS_SESSION_TOKEN` for a temporary session.
Explicit configuration uses `BedrockCredential::api_key` or `BedrockCredential::sigv4`.
`BedrockProvider::from_env()` also honors `AWS_ENDPOINT_URL_BEDROCK_RUNTIME`,
`AWS_ENDPOINT_URL_BEDROCK_AGENT_RUNTIME`, and the generic `AWS_ENDPOINT_URL` fallback (for
example, FIPS endpoints or local/VPC gateways).
[Bedrock API keys](https://docs.aws.amazon.com/bedrock/latest/userguide/api-keys.html) ·
[AWS SigV4](https://docs.aws.amazon.com/IAM/latest/UserGuide/reference_sigv-create-signed-request.html)

The selectors share a static snapshot of `AWS_*` credentials taken when the shared
provider first initializes. For a service that rotates temporary STS credentials, pass
`BedrockCredential::sigv4_provider(source)` to `with_credential` through
`Siumai::builder().aws_bedrock().configure(...)`. The host-owned `BedrockCredentialSource`
supplies current signing material on request, with a new `CredentialRevision` whenever that
material changes. Both `AuthRefresh` and `CredentialRevision` are available from
`siumai::providers::aws_bedrock` and `siumai::transport`.

## Model families

Siumai's official Bedrock scopes are native and stable. Offline fixtures cover signing, request
and response mapping, EventStream framing, and Rerank page boundaries.

| Family | Protocol / API mode | Siumai scope | Verified | AWS evidence |
|---|---|---|---|---|
| Language | `bedrock-converse` / `converse` | `Converse` for buffered output and `ConverseStream` for streaming, with inline and `s3://` image/video/document inputs (`BedrockS3SourceAnnotation`), auto-deduplicated document names, `ToolSpec::strict`, multimodal `ToolOutcome::Parts`, `BedrockCachePoint` checkpoints (`BedrockCacheTtl` 5m / 1h), and `BedrockConverseOptions`. | 2026-12-06 | [Converse API](https://docs.aws.amazon.com/bedrock/latest/userguide/conversation-inference.html), [prompt caching](https://docs.aws.amazon.com/bedrock/latest/userguide/prompt-caching.html) |
| Embedding | `bedrock-invoke` / `invoke` | Text embeddings via `InvokeModel`. Titan Text Embeddings v1/v2 take one text per call. Cohere Embed v3/v4 accept batches of text. | 2026-12-06 | [Model parameters](https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters.html), [Titan Text Embeddings](https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters-titan-embed-text.html), [Cohere Embed v3](https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters-embed-v3.html), [Cohere Embed v4](https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters-embed-v4.html) |
| Image | `bedrock-invoke` / `invoke` | Historical `TEXT_IMAGE` codec with PNG output and `BedrockImageOptions`. Live use requires a deployment that accepts this request shape. | 2026-12-06 | [InvokeModel](https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_InvokeModel.html), [Titan Image request format](https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters-titan-image.html) |
| Image Edit | `bedrock-invoke` / `invoke` | Inpainting and outpainting via `InvokeModel` (`bedrock::image_edit`). | 2026-12-10 | [InvokeModel](https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_InvokeModel.html) |
| Rerank | `bedrock-agent-runtime-rerank` / `rerank` | `POST /rerank` on the regional `bedrock-agent-runtime` endpoint. Ranks inline text candidates against a text query. | 2026-12-07 | [Rerank API](https://docs.aws.amazon.com/bedrock/latest/APIReference/API_agent-runtime_Rerank.html), [Rerank models](https://docs.aws.amazon.com/bedrock/latest/userguide/rerank-supported.html) |

## Claude and Nova on Converse

- **Reasoning and display controls**: `BedrockConverseOptions::with_adaptive_thinking` encodes
  Claude adaptive thinking and optional `output_config.effort` (`BedrockReasoningEffort::{Low,
  Medium, High, XHigh, Max}`). `with_between_tools_thinking()` selects
  `BedrockReasoningConfig::BetweenTools` (disabling up-front thinking while preserving thinking
  between tool calls), and `with_thinking_display` selects `BedrockThinkingDisplay::{Summarized,
  Omitted}`. `anthropic_beta` sets `additionalModelRequestFields.anthropic_beta` for explicit
  Claude beta opt-ins. `nova_top_k` sends values from 0 through 128 for supported Nova v1
  understanding models. `with_service_tier` and `with_performance_latency` set the corresponding
  Converse request fields.
- **Application Inference Profile ARN hints**: when invoking an Application Inference Profile ARN
  whose identifier does not embed its foundation model ID, call
  `BedrockProvider::language_with_family(arn, BedrockModelFamily::Anthropic)` (or `AmazonNova`) so
  cache-point validation, reasoning controls, and strict-tool checks apply the right model-family
  rules locally.
- **Media, `video/*`, and `s3://` locations**: Converse encodes user `image/*`, `video/*` (`mkv`,
  `mov`, `mp4`, `webm`, `flv`, `mpeg`, `mpg`, `wmv`, `3gpp`; inline up to 25 MiB), and supported
  document blocks from either inline bytes or validated `s3://bucket/key` URLs. Attach
  `BedrockS3SourceAnnotation::new().with_bucket_owner("123456789012")` to a media part to include
  `s3Location.bucketOwner` for cross-account S3 access. Repeated or unnamed document attachments are
  deterministically deduplicated (`document`, `document-2`, ...) across a request.
  `BedrockDocumentCitations::enabled()` opts a document part into Bedrock citations (encoding
  `text/plain` documents via `source.text`).
- **Tools, replay, and Claude 5.6 hints**: `ToolSpec::strict` is forwarded for supported Claude
  models, and multimodal `ToolOutcome::Parts` is supported on tool results. Non-replayable
  assistant `ProviderOpaque` parts produce a sanitized warning instead of failing silently,
  `redactedReasoning` blocks decode cleanly for replay, and `schema_enforcement_failed` stop
  reasons map to `Incomplete` without releasing unvalidated tool calls. The Claude-on-Bedrock hints
  checked on 2026-12-24 include `anthropic.claude-opus-5-6`, `anthropic.claude-sonnet-5-6`,
  `anthropic.claude-fable-5-2`, and `anthropic.claude-mythos-5-2`.
[Bedrock model cards](https://docs.aws.amazon.com/bedrock/latest/userguide/model-cards.html) ·
[Converse API](https://docs.aws.amazon.com/bedrock/latest/userguide/conversation-inference.html)

## Rerank text candidates

Use SigV4 credentials to bind `provider.rerank(model)` on AWS. Rerank uses the regional Agent
Runtime endpoint even when Converse and InvokeModel use the regional Runtime endpoint. An AWS
Bearer API key configuration omits Rerank. Pass a foundation-model ID such as
`amazon.rerank-v1:0` or `cohere.rerank-v3-5:0`, or supply a model ARN explicitly.

The portable `RerankModel` returns one response. For pagination, use
`BedrockRerankModel::rerank_page` and read `BedrockRerankPage::next_token()`. Bind
`BedrockRerankOptions::next_token` with `CallOptions::with_provider_options_for` for the next
page using the same model and request. The request accepts up to 1,000 candidates, with up to
32,000 characters in the query and each candidate. [Rerank API](https://docs.aws.amazon.com/bedrock/latest/APIReference/API_agent-runtime_Rerank.html)

## Historical image codec

AWS retired Nova Canvas on 2026-09-30. Titan Image Generator G1 v2 reached end of life on
2026-06-30. The image codec and offline fixtures retain these historical contracts. For live
inference, verify the model, API mode, and region with AWS.
[Nova Canvas model card](https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-amazon-nova-canvas.html) ·
[AWS Bedrock model lifecycle notes](https://github.com/aws/agent-toolkit-for-aws/blob/main/plugins/aws-startup-advisor/skills/bedrock-migration-assessment/references/vendored/ai/ai-model-lifecycle.md#L123-L127)
