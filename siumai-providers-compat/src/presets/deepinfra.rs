//! DeepInfra Chat Completions preset.

use siumai_protocol_openai::chat_completions::ReasoningTokenAccounting;

fn deepinfra_dialect() -> ChatCompletionsDialect {
    ChatCompletionsDialect::openai_compatible()
        .with_reasoning_token_accounting(ReasoningTokenAccounting::ExcludedFromCompletion)
}

bearer_preset!(
    /// DeepInfra language provider.
    DeepInfraProvider,
    DeepInfraProviderBuilder,
    "deepinfra",
    "https://api.deepinfra.com/v1/openai",
    "DEEPINFRA_API_KEY",
    true;
    dialect = deepinfra_dialect()
);
