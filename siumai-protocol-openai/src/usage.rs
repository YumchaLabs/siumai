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
    // OpenAI includes cache hits in input and reasoning and audio in completion tokens.
    usage.no_cache_input_tokens = usage
        .input_tokens_opt()
        .zip(usage.cache_read_tokens_opt())
        .and_then(|(input, cached)| input.checked_sub(cached))
        .into();
    usage.text_output_tokens = usage
        .output_tokens_opt()
        .zip(usage.reasoning_tokens_opt())
        .and_then(|(output, reasoning)| output.checked_sub(reasoning))
        .and_then(|output| output.checked_sub(usage.audio_output_tokens.value().unwrap_or(0)))
        .into();
}

#[cfg(test)]
mod tests {
    use super::*;
    use siumai_core::UsageValue;

    #[test]
    fn text_output_excludes_audio_and_reasoning_without_inventing_missing_counts() {
        for (reasoning, audio, expected) in [
            (Some(2), Some(3), UsageValue::Known(5)),
            (Some(0), Some(10), UsageValue::Known(0)),
            (Some(2), Some(0), UsageValue::Known(8)),
            (None, Some(3), UsageValue::Unknown),
            (Some(7), Some(4), UsageValue::Unknown),
        ] {
            let mut usage = Usage::default()
                .with_output_tokens(10)
                .with_reasoning_tokens(reasoning)
                .with_audio_output_tokens(audio);
            record_token_breakdown(&mut usage);
            assert_eq!(usage.text_output_tokens(), expected);
        }
    }

    #[test]
    fn overflowing_deltas_keep_the_cumulative_count_at_u64_max() {
        let total = merge_observed_count(Some(u64::MAX - 1), Some(2), UsageUpdateKind::Delta);
        assert_eq!(total, Some(u64::MAX));
        for kind in [UsageUpdateKind::Delta, UsageUpdateKind::Snapshot] {
            assert_eq!(merge_observed_count(total, Some(1), kind), total);
        }
    }
}
