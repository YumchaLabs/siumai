use siumai_core::{
    ContentPart, PartialLanguageOutput, PartialLanguageOutputBudget, PartialLanguageOutputPart,
    Usage,
};

const MAX_PARTIAL_EXCERPT_BYTES: usize = 128 * 1024;

/// Retain bounded, non-replayable evidence of Gemini output or known usage.
/// A present but empty partial records output that cannot be represented as an observation.
pub fn partial_output(content: &[ContentPart], usage: &Usage) -> Option<PartialLanguageOutput> {
    let has_usage = [
        usage.input_tokens,
        usage.output_tokens,
        usage.total_tokens,
        usage.reasoning_tokens,
        usage.cache_read_tokens,
        usage.cache_write_tokens,
        usage.audio_input_tokens,
        usage.audio_output_tokens,
        usage.orchestration_tokens,
        usage.no_cache_input_tokens(),
        usage.text_output_tokens(),
    ]
    .into_iter()
    .any(|value| !value.is_unknown());
    if content.is_empty() && !has_usage {
        return None;
    }

    let usage_only = PartialLanguageOutput::new(Vec::new(), usage.clone()).ok()?;
    let budget = PartialLanguageOutputBudget::default();
    let mut remaining = budget.max_total_bytes() - usage_only.encoded_json_bytes();
    let mut retained = Vec::new();
    for part in content {
        let separator = usize::from(!retained.is_empty());
        if retained.len() == budget.max_items() || remaining <= separator {
            break;
        }
        let limit = budget.max_item_bytes().min(remaining - separator);
        let Some(observation) = partial_part(part, limit) else {
            continue;
        };
        let Ok(encoded) = serde_json::to_vec(&observation) else {
            break;
        };
        if encoded.len() > limit {
            if retained.is_empty() {
                retained.extend(partial_part(part, MAX_PARTIAL_EXCERPT_BYTES));
            }
            break;
        }
        remaining -= encoded.len() + separator;
        retained.push(observation);
    }

    Some(PartialLanguageOutput::new(retained, usage_only.usage().clone()).unwrap_or(usage_only))
}

fn partial_part(part: &ContentPart, text_limit: usize) -> Option<PartialLanguageOutputPart> {
    let excerpt = |text: &str| text[..text.floor_char_boundary(text_limit)].to_owned();
    match part {
        ContentPart::Text { text } => Some(PartialLanguageOutputPart::Text {
            text: excerpt(text),
        }),
        ContentPart::Reasoning { text } => Some(PartialLanguageOutputPart::Reasoning {
            text: excerpt(text),
        }),
        ContentPart::Refusal { reason } => Some(PartialLanguageOutputPart::Refusal {
            reason: reason.as_deref().map(excerpt),
        }),
        _ => None,
    }
}
