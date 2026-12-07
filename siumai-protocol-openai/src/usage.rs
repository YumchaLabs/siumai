use siumai_core::{Usage, UsageUpdateKind};

pub(crate) fn merge_observed_count(
    current: Option<u64>,
    incoming: Option<u64>,
    kind: UsageUpdateKind,
) -> Option<u64> {
    match (kind, current, incoming) {
        (UsageUpdateKind::Delta, Some(current), Some(incoming)) => {
            Some(current.saturating_add(incoming))
        }
        (UsageUpdateKind::Delta, current, incoming) => current.or(incoming),
        (UsageUpdateKind::Snapshot, current, incoming) => current.max(incoming),
        (_, current, _) => current,
    }
}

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overflowing_deltas_keep_the_cumulative_count_at_u64_max() {
        let total = merge_observed_count(Some(u64::MAX - 1), Some(2), UsageUpdateKind::Delta);
        assert_eq!(total, Some(u64::MAX));
        for kind in [UsageUpdateKind::Delta, UsageUpdateKind::Snapshot] {
            assert_eq!(merge_observed_count(total, Some(1), kind), total);
        }
    }
}
