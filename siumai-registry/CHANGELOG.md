# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.14.0](https://github.com/YumchaLabs/siumai/compare/siumai-registry-v0.13.0...siumai-registry-v0.14.0) - 2026-12-26

### Added

- *(protocols)* [**breaking**] relay-resilient stream decoding and v0.14.0 legacy cleanup ([#55](https://github.com/YumchaLabs/siumai/pull/55))

## [0.13.0](https://github.com/YumchaLabs/siumai/compare/siumai-registry-v0.12.6...siumai-registry-v0.13.0) - 2026-12-25

### Added

- *(workspace)* [**breaking**] Siumai v0.13.0 streaming audio, provider parity, security hardening, and docs overhaul ([#53](https://github.com/YumchaLabs/siumai/pull/53))

## [0.12.0](https://github.com/YumchaLabs/siumai/compare/siumai-registry-v0.11.0...siumai-registry-v0.12.0) - 2026-12-10

### Fixed

- resolve round-3 four-lane audit findings across workspace
- resolve round-2 v0.12 audit findings across mcp, registry, protocols, and providers
- resolve final v0.12 audit findings across core, runtime, server, and transport

### Other

- *(packaging)* include LICENSE-MIT and LICENSE-APACHE in all workspace crates
- *(ci,docs)* tighten release gates, package checks, and v0.12 docs
- *(v0.12)* [**breaking**] update examples, architecture docs, scripts, Cargo.lock, and add v0.12 migration guide
- *(transport,registry)* [**breaking**] add aggregate buffer cap, TrustedHttpClient, Retry-After parser, and ImageEdit/Video routes
- *(core)* unify Error by removing LanguageCallError, track fallback execution identity, and add schema rules & media traits

## [0.11.0](https://github.com/YumchaLabs/siumai/compare/v0.11.0-beta.12...v0.11.0) - 2026-12-07

### Changed

- Align deterministic local `route:model` lookup and immutable `RegistryBuilder` registration with the `0.11.0` six-family provider contracts.

## [0.11.0-beta.12](https://github.com/YumchaLabs/siumai/compare/v0.11.0-beta.11...v0.11.0-beta.12) - 2026-10-25

### Changed

- Update workspace dependency versions for beta.12; deterministic local lookup and registration contracts are unchanged.

## [0.11.0-beta.11](https://github.com/YumchaLabs/siumai/compare/siumai-registry-v0.11.0-beta.10...siumai-registry-v0.11.0-beta.11) - 2026-10-13

### Added

- *(facade)* expose direct transport configuration
- add one-shot call deadlines and retry caps
- *(providers)* add Gemini multimodal embedding and Cohere transcription

### Fixed

- *(review)* harden facade convergence contracts

### Other

- *(facade)* teach the typed Siumai hierarchy
- *(facade)* document unified family calls (U6)
- close trusted CONNECT milestone
- close direct transport infrastructure milestone
- *(registry)* remove execution middleware surface

## [0.11.0-beta.10](https://github.com/YumchaLabs/siumai/compare/siumai-registry-v0.11.0-beta.9...siumai-registry-v0.11.0-beta.10) - 2026-08-13

### Added

- *(siumai)* expose OpenAI Responses WebSocket surface
- *(provider)* [**breaking**] deepen xAI and Groq media surfaces
- *(provider)* [**breaking**] expand Deepgram and ElevenLabs audio families
- *(provider)* [**breaking**] deepen MiniMax portable and voice surfaces
- *(provider)* [**breaking**] deepen Kimi and ARK surfaces
- *(provider)* [**breaking**] expand flagship and Chinese surfaces
- *(openai)* [**breaking**] add portable families and native resources
- *(gemini)* [**breaking**] add provider-owned product surfaces
- *(gemini)* [**breaking**] add faithful Interactions language
- *(minimax)* [**breaking**] canonicalize provider identity and protocols
- *(runtime)* [**breaking**] add core-only single-call execution layer
- *(registry)* [**breaking**] rebuild routing and provider facade
- *(openai)* add provider-faithful Responses and Realtime runtime

### Fixed

- *(registry)* preserve exact option route context

### Other

- narrow Anthropic Skills support claims
- publish flagship provider journeys
- close validation ownership migration
- *(language)* [**breaking**] unify terminal outcomes and settlement
- *(core)* [**breaking**] remove runtime model policy
- *(core)* [**breaking**] bind provider options to configured instances
- *(gemini)* [**breaking**] establish product-level provider
- *(providers)* [**breaking**] extract Moonshot and Volcengine owners
- [**breaking**] rebuild Siumai around provider-faithful family contracts
- *(registry)* replace factories with immutable routing
- establish Siumai Next architecture baseline

## [0.11.0-beta.9](https://github.com/YumchaLabs/siumai/compare/siumai-registry-v0.11.0-beta.8...siumai-registry-v0.11.0-beta.9) - 2026-05-27

### Added

- *(elevenlabs)* wire registry audio provider
- *(deepgram)* wire registry audio provider
- *(cerebras)* add openai compatible provider surface
- *(gateway)* add vercel ai gateway provider

### Fixed

- gate registry compatibility facet
- *(bedrock)* align enterprise provider package surface

### Other

- polish release changelog
- deepen provider harness contracts
- centralize registry provider descriptors
- refresh provider model catalogs
- retire minimaxi ollama model constants
- isolate registry typed builders
- remove noop builder capability flags
- route native extensions through provider factories
- guard generic client retirement gates
- route hybrid image extras through native factories
- route registry extras through extension facets
- narrow builder compatibility factory path
- narrow registry and provider utility boundaries
- update changelogs for architecture boundary refactor
- harden clean architecture boundaries
- Merge branch 'main' of https://github.com/YumchaLabs/siumai
- deepen provider and bridge module boundaries

### Changed

- Registry family handles now use family-first provider construction instead of primary compatibility `LlmClient` routes.
- Built-in provider defaults, factory resolution, enabled-provider registration, and catalog projection now share one registry-owned provider descriptor path.
- Video is documented as a stable registry family for this release line; Music remains extension-only.
- MiniMaxi and Ollama catalog/default-model data now come from provider-owned curated model surfaces instead of legacy `model_constants` modules.

## [0.11.0-beta.8](https://github.com/YumchaLabs/siumai/compare/siumai-registry-v0.11.0-beta.7...siumai-registry-v0.11.0-beta.8) - 2026-05-18

### Added

- add google vertex xai provider boundary

### Fixed

- align anthropic files capability surface
- require explicit compat completion capabilities
- repair release test regressions

### Other

- *(clippy)* align provider feature gates
- lock xai package files boundary
- clarify togetherai audio extension boundary
- lock groq provider-owned speech boundary
- lock registry compat handle boundaries
- *(clippy)* clean release lint failures
- *(release)* prepare v0.11.0-beta.8
- mark registry family adapters removed
- align ProviderFactory compatibility audit
- isolate provider composite clients
- isolate language extension handle adapters
- remove vision builder capability hint
- remove provider-type builder alias
- remove registry speech handle tts alias
- remove static-header json executor helper
- remove dedicated vision compatibility surface
- migrate openai compatible override shortcuts
- migrate core provider override shortcuts
- migrate openai compatible registry overrides
- migrate vertex registry overrides
- migrate minimaxi registry overrides
- migrate groq registry overrides
- migrate anthropic registry overrides
- migrate bedrock registry overrides
- migrate xai registry overrides
- migrate ollama registry overrides
- migrate vertex maas registry overrides
- migrate public path registry overrides
- centralize registry option defaults
- add provider build override shortcuts
- move builder default models into registry metadata
- route facade parity registries through helpers
- guard public path registry helper boundary
- route openai compatible registries through helper
- route azure registry factory options through helper
- converge provider boundary architecture
- centralize builtin registry factory resolution
- move provider model aliases out of core
- harden crate boundaries
- converge fearless architecture boundaries
- *(examples)* move extras example index
- *(examples)* tighten example guidance
- clean stale refactor docs

### Added

- Add completion-family registry plumbing: `ProviderFactory::completion_model_family*`,
  `ProviderRegistryHandle::completion_model(...)`, `CompletionModelHandle`, and dedicated
  completion-model cache entries now let registry-first code resolve completion models without
  falling back to ad hoc chat/client paths.
- Add skill-upload registry/unified plumbing: `Siumai` and `LanguageModelHandle` now bridge the
  shared `SkillsCapability`, so AI SDK-style skill uploads can flow through unified/registry
  callers on the audited OpenAI and Anthropic paths instead of only through provider-specific
  clients.
- Built-in OpenAI-compatible factory wiring now advertises completion capability and can construct
  completion-family models through the same registry/provider-id path as chat and embeddings.
- Built-in native OpenAI and Azure factories now also advertise completion capability and can
  construct completion-family models through the direct provider path instead of falling back to
  generic chat/client routes.
- Built-in TogetherAI registry wiring now mirrors the AI SDK single-provider surface on canonical
  `togetherai`: chat/completion/embedding/speech/transcription resolve through the shared
  OpenAI-compatible runtime, image and rerank stay provider-owned, and the unified language-model
  client now exposes text-family, image, and rerank capabilities from one provider id.
- Built-in DeepInfra registry wiring now mirrors the AI SDK single-provider surface on canonical
  `deepinfra`: chat/completion/embedding resolve through the shared OpenAI-compatible runtime,
  image generation/edit stay provider-owned, the unified language-model client now exposes both
  text-family and image capabilities from one provider id, and provider-catalog output now reuses
  the audited curated DeepInfra text/completion/embedding/image model subset instead of listing
  only defaults.
- Built-in Vertex MaaS registry wiring now mirrors the AI SDK single-provider surface on canonical
  `vertex-maas`: chat/completion/embedding resolve through the shared OpenAI-compatible runtime,
  `project + location` can derive the Vertex `/endpoints/openapi` base URL, the unified
  language-model client now exposes the audited MaaS text-family capabilities from one provider id,
  and provider-catalog output now reuses the audited curated MaaS model subset instead of
  hardcoding a second string list.
- Built-in Cohere registry wiring now mirrors the AI SDK single-provider surface on canonical
  `cohere`: chat/embedding/rerank all resolve through the native `/v2` Cohere runtime, and the
  unified language-model client now exposes the audited Cohere capability set from one provider id.
- Built-in Fireworks registry wiring now mirrors the AI SDK single-provider surface on canonical
  `fireworks`: chat/completion/embedding/transcription resolve through the shared OpenAI-compatible
  runtime, image generation/edit stay provider-owned, and the unified language-model client now
  exposes both the audited Fireworks text-family and image capabilities from one provider id.

### Fixed

- Completion handles now enforce provider capability checks for both non-stream and streaming
  execution, while still bridging legacy `LlmClient` completion-capable providers into the stable
  completion family surface.
- Focused-provider catalog output is now closer to the provider-owned public surface: DeepSeek,
  Ollama, and MiniMaxi reuse provider-owned curated model sources/defaults instead of maintaining
  separate handwritten arrays, and MiniMaxi catalog output now also includes the image-family
  defaults exposed by the public provider wrapper.
- TogetherAI registry metadata/defaults now use the chat-facing unified provider story instead of a
  rerank-only interpretation: provider metadata advertises the full AI SDK-style capability set,
  the default model now points at the chat default, and public/registry contract tests pin the
  unified-builder override path plus native rerank fallback behavior.
- TogetherAI unified image routing now also matches the audited AI SDK package more closely:
  canonical `togetherai` image generation and edit both use provider-owned
  `POST /images/generations`, edit inputs map to `image_url`, mask edits are rejected before
  transport, and image default-model fallback stays separate from the chat default.
- TogetherAI's explicit compat escape hatch no longer collides with the native provider id on the
  public builder surface: `.openai().togetherai_openai_compatible()` is now the canonical shortcut
  on both `Provider` and `Siumai::builder()`, while the unified-builder path keeps the hidden
  `together` alias only internally so `openai`-only builds do not accidentally trip native
  TogetherAI feature gates.
- TogetherAI catalog/default-model data now reflects the full unified provider story instead of a
  chat+rerank fragment: the registry catalog lists embedding/image/speech/transcription/rerank
  family defaults for canonical `togetherai`, and the shared compat default-model helpers now
  expose public speech/transcription getters for unified-provider consumers.
- Hybrid OpenAI-compatible/native provider registration now merges adapter state into existing
  native registry records instead of overwriting native metadata, which keeps provider-owned
  names/capabilities/base URLs authoritative for TogetherAI and DeepInfra.
- Cohere registry metadata/defaults now use the native unified provider story instead of the old
  rerank-only interpretation: provider metadata advertises chat/streaming/tools/embedding/rerank,
  provider catalog output lists curated chat/embed/rerank models from the provider-owned Cohere
  model set instead of a duplicated hardcoded string list, and the canonical native path no longer
  injects an ambiguous provider-wide default model.
- Azure registry catalog output now also treats canonical `azure` as a first-class native provider
  instead of reporting it as `Custom(...)`, while intentionally keeping deployment ids
  model-list-light on the public provider catalog surface.
- Provider-catalog family lookups now also collapse OpenAI/Azure routing variants back to their
  canonical provider identity, so `openai-chat`, `openai-responses`, and `azure-chat` no longer
  appear as fake custom providers on registry-side provider-info queries.
- Default built-in registry helper wiring now also registers DeepInfra directly, so feature-minimal
  builtins builds no longer omit the canonical `deepinfra` provider id.
- Provider catalog output now also treats `vertex`, `anthropic-vertex`, and `vertex-maas` as
  first-class native providers with curated Google Vertex model lists instead of generic custom
  provider entries. The `vertex` / `anthropic-vertex` lists now also reuse provider-owned curated
  constant sets instead of keeping a second handwritten copy inside the catalog layer.
- Provider catalog output now also treats `azure`, `cohere`, `togetherai`, and `bedrock` as
  first-class provider types instead of reporting those built-in native providers as `Custom(...)`.
- Provider catalog output now also treats `mistral`, `fireworks`, and `perplexity` as first-class
  provider types instead of reporting those AI SDK-packaged compat providers as `Custom(...)`,
  while still reusing the shared OpenAI-compatible runtime and listing curated default models on
  the catalog surface.
- OpenAI-compatible registry factories now also preserve the audited provider-package completion
  split: `mistral` and `perplexity` reject completion-family handles, while `fireworks` continues
  to advertise and build completion-family models.
- Fireworks registry metadata/defaults now also use the unified provider story instead of the old
  identity-only promotion: native metadata advertises provider-owned image capability, provider
  catalog output lists curated Fireworks image models, and the unified factory now keeps text and
  image default-model fallbacks separated so the chat default does not leak into image execution.
- The compatibility unified builder no longer injects provider-wide default models for `vertex`
  or `anthropic-vertex`; both Google Vertex wrappers now require explicit model ids, matching the
  AI SDK provider/model split instead of guessing a chat or image default.

## [0.11.0-beta.5] - 2026-01-15

### Added

- Registry extracted as a standalone crate (factories + handles), aligning with the workspace split.
- Wiring for provider crates to be constructed via factories instead of hard-coded built-ins.

### Changed

- Modularized provider/factory modules to reduce cross-layer coupling.
