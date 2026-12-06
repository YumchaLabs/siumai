# OpenAI-compatible endpoints

## Trusted provider configuration (V2 / `0.11.0-beta.12+`)

Enable the `openai-compatible` facade feature (or use a dedicated preset such as `ollama`,
`openrouter`, `azure-openai`, `mistral`, `together`, `fireworks`, `perplexity`, or `cerebras`).
The underlying compatibility engine lives in `siumai-providers-compat` (`feature = "openai-compatible"`).

For local Ollama, use the zero-ceremony preset directly (`Siumai::builder().ollama().build()?` or
`ollama("llama3.3")`). For any other local loopback or public HTTPS OpenAI-compatible server
(vLLM, LM Studio, LiteLLM, llama.cpp, HTTPS gateway), use the 1-line constructor:

```rust,no_run
use siumai::Siumai;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let ai = Siumai::builder()
        .openai_compatible("self-hosted", "http://127.0.0.1:8000/v1")?
        .build()?;
    let client = ai.language("your-served-model")?;
    let response = client.generate("Hello").await?;
    println!("{:?}", response.output_text());
    Ok(())
}
```

For an explicitly trusted non-loopback LAN HTTP origin (such as `http://192.168.1.20:8000/v1`),
construct an explicit `OpenAiCompatibleProfile::custom(...)` profile so LAN trust is declared
explicitly rather than inferred from URL shape:

```rust,no_run
use siumai::providers::openai_compatible::{
    OpenAiCompatibleApiMode, OpenAiCompatibleCredential, OpenAiCompatibleProfile,
    OpenAiCompatibleProvider,
};
use siumai::{ProviderId, ReplayDomainId};

let profile = OpenAiCompatibleProfile::custom(
    ProviderId::new("lan-vllm")?,
    "http://192.168.1.20:8000/v1",
    ReplayDomainId::new("lan-vllm")?,
    OpenAiCompatibleApiMode::ChatCompletions,
)?;
let provider =
    OpenAiCompatibleProvider::builder(profile, OpenAiCompatibleCredential::unauthenticated())
        .build()?;
```

Never pass an unchecked tenant or user URL to `OpenAiCompatibleProfile::custom`. A URL supplied
by a tenant is not trusted merely because it is syntactically valid.

Replace the model ID with one actually served by the endpoint. Siumai does not download models,
discover a local inventory, or require a known model constant. The endpoint must implement the
selected wire API; a native-only service is not made OpenAI-compatible by its URL.

If the service requires bearer authentication, configure the key on the builder:

```rust,no_run
use siumai::Siumai;

let ai = Siumai::builder()
    .openai_compatible("gateway", "https://gateway.example/v1")?
    .configure(|b| b.with_api_key("sk-your-key"))
    .build()?;
```

Do not supply a dummy key to an unauthenticated service.

The same client exposes `client.stream("Hello").await?`. Select
`OpenAiCompatibleApiMode::Responses` only when the server implements that API; Siumai does not
infer the API mode from the model ID or fall back between modes.

Construction and model acquisition are synchronous and network-free. The profile stays generic
and experimental with platform `custom-endpoint`, even for a loopback URL or a URL naming an
official provider. It does not inherit provider fidelity, lifecycle advice, or a claim that a
particular server implements the full OpenAI API.

The caller supplies a non-secret `ReplayDomainId`; Siumai does not invent one from the URL or
provider name. The resulting replay audience is custom, never official. Choose replay domains
that keep unrelated account, deployment, or history boundaries separate.

## Trust and transport boundaries

- Prefer HTTPS whenever possible. HTTP exposes prompts, responses, and any credentials in
  cleartext, including on public networks. Siumai does not upgrade HTTP to TLS for you.
- Only pass developer-controlled or independently validated configuration to `custom`. It
  deliberately permits arbitrary network addresses, including link-local metadata services;
  it is not an SSRF filter for unchecked tenant or user URLs.
- `custom` delegates to transport's `EndpointConfig::custom` and `EndpointPolicy::TrustedCustom`.
  URL validation and exact-origin credential binding remain in force. Unsupported schemes and
  URL user information are rejected; relative API requests cannot change the configured origin.
- Resource downloads remain a separate, unauthenticated Direct-only boundary. Provider-returned
  or user-supplied resource URLs never inherit this trusted provider policy.
- Redirects and ambient process proxy discovery remain disabled. Trusted-custom configuration
  does not authorize CONNECT routing or proxy destinations. Existing explicit proxy grants and
  public-HTTPS provider destination restrictions remain unchanged; CONNECT is not an arbitrary
  HTTP tunneling escape hatch.

See the [transport contract](../architecture/transport-contract.md) for the transport-owned rules.

## Published beta.11 compatibility

For `siumai = "=0.11.0-beta.11"`, retain the existing strict constructors and explicit credential:

```rust
use siumai::providers::openai_compatible::{
    OpenAiCompatibleApiMode, OpenAiCompatibleCredential, OpenAiCompatibleProfile,
};
use siumai::{ProviderId, ReplayDomainId, Siumai};

let profile = OpenAiCompatibleProfile::local_explicit(
    ProviderId::new("self-hosted")?,
    "http://127.0.0.1:11434/v1",
    ReplayDomainId::new("self-hosted")?,
    OpenAiCompatibleApiMode::ChatCompletions,
)?;
let ai = Siumai::builder()
    .openai_compatible()
    .profile(profile)
    .credential(OpenAiCompatibleCredential::unauthenticated())
    .build()?;
let _client = ai.language("your-served-model")?;
# Ok::<(), Box<dyn std::error::Error>>(())
```

`local_explicit` authorizes HTTP(S) on IPv4/IPv6 loopback only. For a LAN destination use
`custom_endpoint` with `EndpointConfig::private_network_explicit` and an explicit
`ReplayDomain::custom(...)`. Other local grants remain separate and exact. `public_custom`
continues to require HTTPS and public addresses; it does not accept public HTTP. These strict
paths remain available unchanged in beta.12 as restrictive alternatives to `custom`.
For strict paths, `SchemeNotAllowed` and `AddressNotAllowed` still report violations of the
selected policy; neither is a reason to trust unchecked input through the new constructor.

## Offline verification

The [offline example](../../siumai/examples/self_hosted_http.rs) uses `custom` to
construct the complete facade without connecting to a server:

```text
cargo run -p siumai --example self_hosted_http --no-default-features --features openai-compatible -j 1
```

The facade contract suite separately exercises generation and SSE against an in-process HTTP
fixture, including the absence of an Authorization header for an unauthenticated credential.
