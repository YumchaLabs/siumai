use siumai_core::Usage;

pub(crate) fn record_token_breakdown(usage: &mut Usage) {
    // OpenAI counts cached tokens in input and reasoning tokens in output.
    usage.no_cache_input_tokens = usage
        .input_tokens_opt()
        .zip(usage.cache_read_tokens_opt())
        .and_then(|(input, cached)| input.checked_sub(cached))
        .into();
    usage.text_output_tokens = usage
        .output_tokens_opt()
        .zip(usage.reasoning_tokens_opt())
        .and_then(|(output, reasoning)| output.checked_sub(reasoning))
        .into();
}
