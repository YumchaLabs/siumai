//! Perplexity's `/v1/sonar` Chat Completions compatibility endpoint.
//!
//! As verified on 2026-12-07, Perplexity maintains synchronous and streaming requests through
//! its Sonar compatibility layer following the end of Sonar support on 2026-09-27. See the
//! [migration guide] and [legacy search filters].
//!
//! [migration guide]: https://docs.perplexity.ai/docs/agent-api/migrate-from-sonar/overview
//! [legacy search filters]: https://docs.perplexity.ai/docs/legacy/sonar/filters

mod codec;
mod options;

pub use options::{
    PerplexityOptions, PerplexitySearchContextSize, PerplexitySearchMode, PerplexitySearchRecency,
    PerplexityUserLocation, PerplexityWebSearchOptions,
};

bearer_preset!(
    /// Perplexity Sonar language provider. `PerplexityOptions::disable_search` controls web search.
    /// The compatible endpoint cannot guarantee suppression of all server-side tools.
    PerplexityProvider,
    PerplexityProviderBuilder,
    "perplexity",
    "https://api.perplexity.ai",
    "PERPLEXITY_API_KEY",
    false,
    "v1/sonar";
    codec::PerplexityChatCodec
);
