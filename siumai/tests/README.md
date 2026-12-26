# Facade Tests

The maintained `siumai` facade test targets are declared explicitly in `siumai/Cargo.toml` because
the crate sets `autotests = false`:

- `facade_contract.rs` covers the typed `Siumai::builder()` journey, family calls, Registry
  behavior, and feature-gated provider exports using offline mocks and local wire fixtures.
- `bedrock_structured_repair.rs` exercises offline Amazon Bedrock ConverseStream structured-output
  repair through `siumai::runtime` (`required-features = ["aws-bedrock", "runtime", "json-schema"]`).
- `live_smoke.rs` contains explicitly ignored tests for configured live providers. It is not
  part of ordinary offline runs.

`provider_switching.rs` demonstrates typed direct construction, while `registry_and_builder.rs`
shows how to resolve configured models through Registry.

Run the maintained local suites through the cross-platform Python entry points:

```text
python3 scripts/test-workspace.py fast
python3 scripts/test-workspace.py full
```

Provider protocol, transport, policy, and wire-contract tests belong in their owning provider or
protocol crate. Run that package's focused `cargo nextest` target while iterating; the full
workspace suite covers every retained package before release.

Run the facade contract with no default features, one provider feature, or all features:

```text
cargo nextest run -p siumai --no-default-features --test facade_contract
cargo nextest run -p siumai --no-default-features --features openai --test facade_contract
cargo nextest run -p siumai --all-features --test facade_contract
cargo nextest run -p siumai --no-default-features --features aws-bedrock,runtime,json-schema --test bedrock_structured_repair
```

The multimodal example's argument tests are offline and do not invoke its `main` or read media
files. Run them separately from the default nextest lane:

```text
cargo test -p siumai --no-default-features --features openai,runtime --example multimodal_and_embeddings
```

Do not add an unregistered Rust test file here. Add facade assembly and usage contracts to
`facade_contract.rs` and provider protocol, transport, policy, or wire behavior to the
crate that owns it.

External wire fixtures live beside the protocol or provider test that executes them. Do not add a
central snapshot archive or a separate fixture inventory: an unreferenced fixture is stale data,
not test coverage.

Credentialed smoke tests are intentionally not launched from a generic facade script. New
provider-specific live tests belong in an explicit, opt-in target in the provider package that
owns the endpoint, credentials, and model policy they exercise.
