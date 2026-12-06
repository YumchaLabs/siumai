//! Perplexity Sonar Chat Completions preset.

bearer_preset!(
    /// Perplexity Sonar language provider.
    PerplexityProvider,
    PerplexityProviderBuilder,
    "perplexity",
    "https://api.perplexity.ai",
    "PERPLEXITY_API_KEY",
    "v1/sonar"
);
