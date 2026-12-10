# Architecture Decision Records

Architecture Decision Records capture durable repository decisions, their context, alternatives,
and consequences. An ADR is authoritative only when its status is `Accepted` and it has not been
superseded by a later accepted decision or current architecture contract.

## Current decisions

- `0010-provider-plane-and-host-control-plane.md` — Provider crates own technical execution and
  addressing; host applications own account, commercial region availability, routing, defaults,
  compliance, pricing, quota, and fallback. Alibaba is the public provider identity; DashScope is
  an internal service/endpoint detail.
- `0011-protocol-projection-ownership.md` — Protocol codecs and concrete integrations own wire
  projection. Siumai does not maintain a generic cross-protocol bridge without demonstrated shared
  consumers and a bounded canonical loss model.
- `0012-provider-annotations-follow-semantic-nodes.md` — Call configuration remains separate from
  durable typed provider annotations. Message, content, and tool annotations live beside the
  semantic nodes they modify instead of using fragile request-level indexes or untyped maps.
- `0013-provider-identity-and-family-registration.md` — The base provider exposes only canonical
  identity. Exact execution scope and factory belong to non-empty per-family registration bindings;
  support profiles and manifests remain separate evidence surfaces rather than execution policy.
- `0014-canonical-language-history-and-replay.md` — Portable tool calls use one checked local JSON
  input, response-to-history projection is explicit, and provider-native continuation requires an
  exact non-secret replay domain.
- `0015-validation-ownership-and-forward-compatibility.md` — Stable semantic and wire invariants
  remain strict in their owning layers, while model lifecycle, product eligibility, and host option
  origins no longer control provider execution.
- `0016-openai-prompt-cache-selection-remains-provider-owned.md` — OpenAI content annotations express
  one explicit wire-level cache breakpoint; cache read/write selection and mutable history windows
  remain provider-owned.
- `0017-runtime-journal-ledger-and-snapshot-ownership.md` — Partially superseded: runtime still
  commits completed steps through one planner and gives tool/provider-deferred transitions single
  owners, while in-crate durable checkpoint persistence (`RunStore` / snapshot serialization) was
  removed in `0.11.0` in favor of host-owned persistence.
- `0018-openai-configured-execution-kernel.md` — OpenAI-family providers may share one stateless,
  lossless HTTP/SSE execution kernel while branded providers retain preparation, native decoding,
  resources, identity, evidence, and session ownership.
- `0020-typed-siumai-provider-hub.md` — The facade restores `Siumai::builder()` as a typed
  configured-provider hub, retains root family modules for generic/Registry code, and preserves
  native capability through concrete provider/model access without a universal client.
- `0021-provider-transport-source-ownership.md` — Compatibility engines share an experimental,
  single-use provider-author transport source while credentials, profiles, complete runtime
  identity, and provider error mapping remain provider-owned; the seam is not a root or facade
  re-export.

- `0022-trusted-custom-provider-origins.md` — Trusted developer-configured provider origins accept
  HTTP(S) without mandatory network classification; restrictive policies retain their guarantees,
  and resource downloads, proxies, and MCP do not inherit provider endpoint authorization.

## Superseded decisions

- `0019-facade-family-call-ownership.md` — Superseded by ADR-0020 only in its rejection of a
  `Siumai` entry. Its root family execution ownership remains part of the accepted replacement.

## Conventions

- ADRs are written in English.
- New records start as `Proposed` and become `Accepted` only after an explicit project decision.
- Each ADR records the problem, considered options and trade-offs, decision, consequences, and any
  required migration or verification work.
- Task progress, branch state, and temporary implementation checklists belong in plans or issue
  tracking, not in ADRs.
