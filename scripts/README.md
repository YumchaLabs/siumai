# Repository Scripts

All maintained local-development entry points are Python 3 scripts so the same command works on
Windows, macOS, and Linux. Rust builds use Cargo's default multi-core job count; when available,
`cargo-nextest` is preferred automatically.

The examples below use `python3`; on Windows, use `py -3` if Python is installed through the
standard Python launcher.

## Local test suites

`test-workspace.py` is the main local entry point:

```text
# Fast core, transport, registry, and facade loop
python3 scripts/test-workspace.py fast

# Flagship OpenAI and Anthropic protocol/provider loop
python3 scripts/test-workspace.py flagship

# One release-level workspace/all-features suite
python3 scripts/test-workspace.py full

# Compile all 14 facade examples with their declared minimal Cargo features
python3 scripts/test-workspace.py examples
```

Useful options:

- `--runner auto|nextest|cargo-test` selects the Rust test runner (`cargo-test` runs `--lib --tests` in parallel in-process, which is significantly faster on Windows local loops; `nextest` runs each test in its own process).
- `--with-doctests` appends `cargo test --doc` after the selected unit and integration test suite.
- `--dry-run` prints the exact commands without executing them.

Provider work should use the owning package directly, for example:

```text
cargo nextest run -p siumai-providers-compat --features minimax
```

Credentialed or live-provider tests remain explicit provider-owned targets and are never part of
the default local suite.

The `flagship` suite is the deterministic PR gate for these exact packages:

- `siumai-compat-core`
- `siumai-protocol-openai`
- `siumai-provider-openai`
- `siumai-protocol-anthropic`
- `siumai-provider-anthropic`
- `siumai-provider-bedrock`
- `siumai-protocol-gemini`
- `siumai-provider-gemini`
- `siumai-provider-cohere`
- `siumai-provider-audio`
- `siumai-providers-compat`

It does not run live tests or read provider credentials.

## Facade and package preflight

Feature ownership and package contents stay Cargo-native rather than being reimplemented in a
repository script:

```text
cargo check -p siumai --no-default-features --lib
cargo check -p siumai --no-default-features --features registry --lib
cargo check -p siumai --no-default-features --features runtime --lib
cargo nextest run -p siumai --all-features --test facade_v2_contract
cargo nextest run -p siumai-runtime --all-features
cargo check -p siumai --no-default-features --features <provider> --lib
cargo check -p siumai --no-default-features --features all-providers --lib
cargo check -p siumai --no-default-features --features openai-responses-websocket,openai-realtime --lib
cargo check -p siumai --no-default-features --features openai,runtime --example quickstart
cargo check -p siumai --no-default-features --features openai,runtime,json-schema,macros --example structured_and_tools
cargo check -p siumai --no-default-features --features ollama,runtime --example ollama_local
cargo check -p siumai --no-default-features --features openai,anthropic,google,runtime --example provider_switching
cargo check -p siumai --no-default-features --features openai,ollama,registry --example registry_and_builder
cargo check -p siumai --no-default-features --features openai,server-ui --example axum_ui_stream
cargo check -p siumai --no-default-features --features openai,runtime --example multimodal_and_embeddings
cargo check -p siumai --no-default-features --features runtime,json-schema,macros --example tool_repair_and_multimodal_output
cargo check -p siumai --no-default-features --features deepgram-streaming,elevenlabs-streaming --example streaming_audio_and_catalog
python3 -B scripts/test-workspace.py examples
cargo test -p siumai --doc --all-features
cargo metadata --format-version 1 --locked --no-deps
cargo doc -p siumai-provider-openai --all-features --no-deps
python3 -B scripts/check_package_file_list.py
```

The facade contract and compile-checked examples are part of the fast PR lane. CI validates
minimal feature combinations declared by `siumai/Cargo.toml`; `<provider>` above denotes one
entry in that Cargo-owned matrix rather than a second feature inventory. Cargo manifests and
metadata remain authoritative for feature dependency ownership; CI does not maintain a second
dependency-closure checker. `provider_switching` teaches zero-ceremony selector switching across
flagships, while `registry_and_builder` teaches explicit `Siumai::builder()` construction and
immutable `Registry` routing. Keep these as fixed Cargo targets; do not mirror their public
symbols or feature graph in a repository policy script.

The package checker invokes `cargo package --workspace --list --locked` and rejects a small set of
credential, private configuration, repository-local, editor-state, and live-canary artifact paths.
It does not parse source, inspect file contents, or reproduce Cargo membership and publish
semantics. Pass `--allow-dirty` only for a local dirty-worktree inspection. Cargo and release-plz
remain authoritative for the package graph and publication order.

## Repository script tests

```text
python3 -B -m unittest discover -s scripts/tests -p "test_*.py"
```

The script suite covers only maintained bounded tooling. Dependency direction is reviewed in the
affected manifests and Cargo metadata instead of being mirrored in a partial policy graph. Cargo
remains the sole authority for workspace membership, package versions, MSRV, features, and
dependency resolution. Protocol fixtures live beside their owning crate and are exercised directly
by Rust tests; there is no separate inventory of unused snapshots.

## Release retry

`release_plz_release_with_retry.py` is the release-only retry wrapper used by GitHub Actions. It
streams `release-plz` output, recognizes crates.io rate limiting, parses the retry timestamp with
the Python standard library, retains only a bounded output suffix for retry classification, and
applies bounded retries without depending on Bash or GNU `date`. The workflow also uses `--dry-run`
on this same Python entry point. Credentials remain in the environment consumed by release-plz and
are never copied into process arguments. Main/SHA/tag preflights remain in the workflow; this script
does not implement repository release repair or publication ordering.
