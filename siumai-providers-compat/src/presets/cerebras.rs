//! Cerebras Inference Chat Completions preset.

use siumai_protocol_openai::chat_completions::{MaxOutputTokensField, WireFieldName};

fn cerebras_dialect() -> ChatCompletionsDialect {
    ChatCompletionsDialect::openai_compatible()
        .with_max_output_tokens_field(MaxOutputTokensField::MaxCompletionTokens)
        .with_reasoning_input_field(
            WireFieldName::new("reasoning").expect("static wire field name"),
        )
}

bearer_preset!(
    /// Cerebras Inference language provider.
    CerebrasProvider,
    CerebrasProviderBuilder,
    "cerebras",
    "https://api.cerebras.ai/v1",
    "CEREBRAS_API_KEY",
    true;
    dialect = cerebras_dialect()
);
