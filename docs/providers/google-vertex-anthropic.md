# Claude on Google Vertex AI Provider Support

- Provider identity: `google`
- Technical platform: `vertex-ai`
- Protocol / API mode: `anthropic-messages` / `messages` through Vertex `rawPredict` and `streamRawPredict`
- Protocol evidence: 2026-08-14
- Model and lifecycle evidence: 2026-12-07
- Owning crate: `siumai-provider-anthropic` (feature `vertex`, module `vertex`, facade feature `google-vertex-anthropic`)

The provider accepts open Claude model identifiers. Its dated model catalog describes verified
models and exact known quirks, but it does not decide account, organization, project, region, or
private-model eligibility.

## Model IDs and typed reasoning

Current model hints include `claude-fable-5-2`, `claude-mythos-5-2`, `claude-mythos-5-1`,
`claude-opus-5-5`, `claude-sonnet-5-5`, and `claude-haiku-5-5`. The Vertex catalog marks
`claude-sonnet-4-5@20250929` retired and `claude-opus-4-5@20251101` deprecated.
[Model advisories](model-advisories.md)

`GoogleVertexAnthropicMessagesOptions` exposes typed thinking and effort. Explicit provider
values take precedence field by field over the portable reasoning setting. The provider applies
exact-model checks to the resulting request, including limits for sampling, thinking modes, and
output tokens. `with_compaction(OnDemandCompaction::summarize())` requests a compaction result and
adds the `compact-2026-09-04` beta. The provider preserves signed compaction blocks for replay
within the same provider scope. [On-demand compaction](https://platform.claude.com/docs/en/build-with-claude/compaction-on-demand)

## Prompt caching

The Google Cloud prompt-caching guide verified on 2026-08-14 documents explicit
`cache_control` breakpoints, a default five-minute TTL, and an opt-in one-hour TTL encoded as
`"ttl": "1h"`. Siumai projects typed one-hour cache intent at message, content, and tool targets for
known, future, and private model IDs. Provider or project eligibility failures remain Vertex API
responses.

The Anthropic Messages codec continues to enforce cache breakpoint count, duplicate annotations,
TTL encoding, and TTL ordering independently of model eligibility.

## Structured outputs and strict tools

The Google Cloud structured-outputs guide verified on 2026-08-14 documents JSON outputs through
`output_config.format`, strict tool use through `tools[].strict`, and organization-policy controls
for the feature. Siumai therefore projects explicit structured-output and strict-tool intent for
known, future, and private model IDs instead of maintaining a positive model allowlist.

Protocol invariants remain local. Constrained output must be strict and use an object JSON schema;
malformed tool annotations and unencodable request shapes still fail before submission.

## Evidence

| Exact slice | Official source | Verified |
|---|---|---|
| Messages on Vertex AI | https://docs.cloud.google.com/vertex-ai/generative-ai/docs/partner-models/claude/use-claude | 2026-08-14 |
| Prompt-cache breakpoints and one-hour TTL | https://docs.cloud.google.com/vertex-ai/generative-ai/docs/partner-models/claude/prompt-caching | 2026-08-14 |
| Structured JSON output, strict tools, and organization-policy controls | https://docs.cloud.google.com/vertex-ai/generative-ai/docs/partner-models/claude/structured-outputs | 2026-08-14 |
| Current Vertex Claude model advisories | https://platform.claude.com/docs/en/build-with-claude/claude-models-on-google-cloud/google-managed | 2026-12-07 |
| Vertex Opus 4.5 and Sonnet 4.5 lifecycle advisories | https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/deprecations/partner-models | 2026-12-07 |

Deterministic offline fixtures cover one-hour cache projection at message, content, and tool
targets for a private future model; structured output and strict tools for one known and one private
future model; and non-strict constrained-output rejection before transport submission.
