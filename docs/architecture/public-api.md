# Public API & Ergonomics

Siumai provides three complementary public surfaces that interoperate seamlessly because every
model handle implements `LanguageModel` and every call flows through `ModelSource`.

## 1. Zero-Ceremony Selectors & High-Level Runtime

- `generate_text(model)` / `stream_text(model)` / `generate_object::<_, T>(model)` /
  `stream_object::<_, T>(model)` return owned builders implementing both `.send()` (`Send + 'static`
  future for `tokio::spawn`) and `IntoFuture` (direct `.await?`).
- Selectors (`openai("gpt-5")`, `anthropic("claude-sonnet-4-6")`, `google("gemini-3.5-flash")`,
  `ollama("llama3.3")`, `openrouter(...)`, `deepseek(...)`, etc.) initialize their provider once
  from environment variables into a process-shared retryable slot so HTTP connection pools and
  in-flight semaphores are shared across calls.
- `StreamText<O>` is strictly single-reader: `.text_stream(&mut self)`, `.full_stream(&mut self)`,
  `.partial_output_stream(&mut self)`, `.typed_partial_stream(&mut self)`, and
  `.element_stream(&mut self)` borrow one shared cursor with zero background `tee()` tasks.
  `.finish().await` drains remaining events and runs strict final validation; dropping `StreamText`
  cancels the active child stream immediately.

## 2. Two-Stage Schema Contract (`Output<T>` & `SchemaDialect`)

- Caller types derive `schemars::JsonSchema` + `serde::Deserialize`.
- Local validation compiles and enforces the caller's original JSON Schema offline (external `$ref`
  targets are rejected).
- Wire schemas are lowered per provider via `SchemaDialect`:
  - `OpenAiStrict`: closes objects (`additionalProperties: false`), marks all properties required
    making optional fields nullable, wraps non-object roots (`elements` / `result`) while hoisting
    `$defs`, and rejects open dynamic maps.
  - `Anthropic`: rejects open dynamic maps instead of silently closing them, sets
    `additionalProperties: false` on closed structs, and wraps non-object roots.
  - `Gemini`: lowers `const` to single-element `enum`.
- Combining tools + `Output<T>` executes tool calls in steps 1..N and validates `T` on the final
  step. Optional `.repair_once()` clears executable tools before issuing a single repair call so
  side-effecting tools never re-execute.

## 3. Typed Provider Hubs (`Siumai::builder()`) & Direct Provider APIs

- `Siumai::builder()` offers both 1-line `*_from_env()` / `ollama_local()` constructors and
  customizable `SiumaiProviderBuilder` wrappers (`.configure(|b| ...).build()`) for every enabled
  provider without exposing duplicated per-provider `*Stage` types.
- Provider-native capabilities (OpenAI Responses resources, Realtime, Anthropic prompt caching and
  batches, Gemini Files/Veo, etc.) remain strongly typed under `siumai::providers::<name>` and in
  the owning provider crate.
