# Registry Contract

- Status: Current repository contract
- Updated: 2026-12-06
- Owner: `siumai-registry`
- Related decisions: `docs/adr/0013-provider-identity-and-family-registration.md`,
  `docs/adr/0020-typed-siumai-provider-hub.md`

## Purpose

Registry is an immutable, network-free map from a host-owned route ID to one host-selected provider
registration. It provides deterministic local model resolution while keeping provider construction,
remote discovery, and business routing outside the lookup path.

A provider registration contains one or more default family bindings for one canonical provider.
Every binding carries its own exact technical scope and narrow constructor. This lets one route
expose, for example, compatible language and native transcription without falsely assigning one
protocol to the whole provider or making mutable model advice part of execution.

A registration contains at most one binding per family. Providers with multiple API modes for the
same family expose mode-specific registrations; the facade's `ProviderRegistrationSource` selects
only the provider's documented ergonomic default, and the host may register alternate modes under
separate route IDs. A Vertex Gemini Standard registration supplies language, embedding,
image, and video bindings. An Express registration supplies language. Both can be registered with
`RegistryBuilderExt::register_provider`. See the
[Vertex Gemini guide](../providers/google-vertex-gemini.md#families-and-support-evidence).

The facade adapter is fallible because a provider may be validly configured only for native
resources or jobs. In that case it returns `NoPortableFamilyRegistration`; Registry never stores an
empty registration. A combined registration may be narrowed with `for_family` before registration.
Merging disjoint bindings with the same canonical provider ID is explicit host composition and does
not prove shared credentials, endpoint, account, or runtime origin.

Registry resolves the requested family directly from the selected registration. It has no model
policy callback, support-state evaluation, lifecycle warning injection, or advisory query.

Resolution attaches the canonical route through private family wrappers so route-bound provider
options and route-aware errors survive delegation to the configured provider model. The public
`RegistryModelContext` remains the typed requested-versus-canonical route context carried by
resolution failures; the wrappers themselves are not an extension surface.

## Relationship with the typed facade

`Siumai::builder()` is the primary direct-provider journey and never invokes Registry. It builds a
typed `Siumai<P>` hub, binds a concrete family client, and retains `provider()`/`model()` access for
native APIs. Registry is the separate route-selection path for hosts that need runtime switching;
it does not become a hidden provider store behind the facade.

## Facade handoff

Callers resolve a route once and pass the returned family trait object to the same root facade module
used by a concrete model:

```rust,no_run
use siumai::{language, registry::Registry};

async fn summarize(registry: &Registry) -> Result<Option<String>, Box<dyn std::error::Error>> {
    let model = registry.language_model("primary:gpt-5")?;
    let response = language::generate(model.as_ref(), "Summarize the request").await?;
    Ok(response.output_text())
}
```

With `runtime`, the same shared model can be passed directly to `generate_text(model)` or
`stream_text(model)`. Typed clients and routed trait objects also work with the other families'
fluent facades, including the `embed_text` and `embed_many` async helpers.

The facade call borrows that exact live handle. Typed provider options therefore validate against
the canonical route and configured-instance identity before dispatch, and route-aware facade errors
retain the Registry route context. The facade never accepts a Registry plus a route string and does
not resolve the target again after options are bound.

Resolution erases concrete provider methods intentionally. Registry does not expose `Any`, a
provider enum, a capability downcast, or a native-resource recovery API. Applications that need
portable routing and provider-native files, batches, sessions, or jobs keep the configured concrete
provider beside the Registry snapshot and call those native APIs directly.

## Route semantics

`RouteId` is an opaque local key such as `primary`, `fast`, or `tenant-a-eu`. Registry does not infer
commercial provider identity, geography, pricing, availability, or fallback from that text. The host
may attach any business meaning it wants before building the immutable Registry snapshot.

Model references combine a route and an open model ID. Resolving a model is synchronous and does not
contact a provider. Unknown, rolling, deprecated, and retired model IDs remain constructible. A
concrete provider may still reject a stable technical constraint when planning the request, and the
remote service remains authoritative for mutable product capability.

## Host-owned policy

Applications that require model allowlists, lifecycle warnings, commercial availability checks, or
compliance policy evaluate those concerns before Registry resolution. Keep the configured provider
or its support manifest beside the route definition, inspect the dated evidence explicitly, then
decide whether to expose or call the route. Registry intentionally does not provide a generic
replacement for the removed `Registry::evaluate` API.

This separation keeps support evidence useful without allowing stale catalogs to block a valid
future model or mutate explicit provider options. Rebuilding an immutable Registry snapshot remains
the host's mechanism for changing routes after its own policy changes.

Applications can wrap a resolved language model with `wrap_shared_language_model(model)` and attach
layers such as `CacheMiddleware`, `TelemetryMiddleware`, or `TracingMiddleware`. This wrapper
retains the descriptor and canonical route. A host-owned wrapper for any family must delegate
both the complete `ModelDescriptor` and `route_id()` to preserve exact-target provider options,
runtime route defaults, and error attribution. The application chooses and orders the layers once
it has resolved the model. See the
[Registry and middleware example](../../siumai/examples/registry_and_builder.rs).

## Non-goals

Registry does not:

- own credentials, endpoints, retry configuration, or provider builders;
- discover remote model/deployment inventories;
- cache model objects, TTLs, LRUs, or singleflight construction state;
- implement provider fallback, load balancing, quota, health, or cost policy;
- depend on built-in provider packages;
- infer support from provider profiles or support manifests;
- evaluate model lifecycle, allowlist, or product-capability policy;
- choose between API modes within one family binding;
- provide execution decorators, hooks, or wrapper stacks;
- own retry, fallback, cache, telemetry-installation, or raw network customization policy;
- expose a universal provider factory or generic client.

Those concerns belong to configured providers or the host control plane. Applications that need
dynamic routing may rebuild and atomically replace a Registry snapshot, or place their own routing
layer above Registry.

## Dependency boundary

`siumai-registry` depends only on provider-neutral contracts. Provider packages construct their own
registrations; the `siumai` facade supplies feature-gated ergonomic adapter implementations. This
keeps custom/internal providers first-class and prevents Registry from becoming a central provider
switch.
