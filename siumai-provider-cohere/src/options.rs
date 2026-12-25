use serde::de::DeserializeOwned;
use serde_json::{Map, Value};
use siumai_core::{CallOptions, Model, ProviderOptionError, ProviderOptions, TypedProviderOptions};

use crate::CohereTranscriptionOptions;
use crate::provider_options::{CohereChatOptions, CohereEmbeddingOptions, CohereRerankOptions};

pub(crate) fn chat_options<M: Model + ?Sized>(
    call: &CallOptions,
    model: &M,
) -> Result<CohereChatOptions, ProviderOptionError> {
    merge_options(call, model, canonical_chat_field, "Cohere Chat")
}

pub(crate) fn embedding_options<M: Model + ?Sized>(
    call: &CallOptions,
    model: &M,
) -> Result<CohereEmbeddingOptions, ProviderOptionError> {
    merge_options(call, model, canonical_embedding_field, "Cohere embedding")
}

pub(crate) fn rerank_options<M: Model + ?Sized>(
    call: &CallOptions,
    model: &M,
) -> Result<CohereRerankOptions, ProviderOptionError> {
    merge_options(call, model, canonical_rerank_field, "Cohere rerank")
}

pub(crate) fn transcription_options<M: Model + ?Sized>(
    call: &CallOptions,
    model: &M,
) -> Result<CohereTranscriptionOptions, ProviderOptionError> {
    merge_options(
        call,
        model,
        |field| match field {
            "language" => Some("language"),
            "temperature" => Some("temperature"),
            "wordTimestamps" | "word_timestamps" => Some("wordTimestamps"),
            _ => None,
        },
        "Cohere transcription",
    )
}

fn merge_options<T, M>(
    call: &CallOptions,
    model: &M,
    canonicalize: fn(&str) -> Option<&'static str>,
    mode: &'static str,
) -> Result<T, ProviderOptionError>
where
    T: DeserializeOwned + TypedProviderOptions,
    M: Model + ?Sized,
{
    let selection = call.provider_options_for(model)?;
    let mut merged = Map::new();
    for options in selection.typed() {
        let patch = canonicalize_patch(options, canonicalize)?;
        decode_and_validate::<T>(Value::Object(patch.clone()))?;
        merged.extend(patch);
    }
    if selection.raw_override().is_some() {
        return Err(ProviderOptionError::Rejected {
            path: "$".to_string(),
            reason: format!("{mode} only accepts typed provider options"),
        });
    }
    decode_and_validate(Value::Object(merged))
}

fn canonicalize_patch(
    options: &ProviderOptions,
    canonicalize: fn(&str) -> Option<&'static str>,
) -> Result<Map<String, Value>, ProviderOptionError> {
    let mut patch = Map::new();
    for (field, value) in options.value() {
        let canonical = canonicalize(field).ok_or_else(|| ProviderOptionError::Rejected {
            path: field.clone(),
            reason: "field is not valid for this Cohere model family".to_string(),
        })?;
        patch.insert(canonical.to_string(), value.clone());
    }
    Ok(patch)
}

fn decode_and_validate<T>(value: Value) -> Result<T, ProviderOptionError>
where
    T: DeserializeOwned + TypedProviderOptions,
{
    let options = serde_json::from_value::<T>(value)
        .map_err(|error| ProviderOptionError::Serialization(error.to_string()))?;
    options.validate()?;
    Ok(options)
}

fn canonical_embedding_field(field: &str) -> Option<&'static str> {
    match field {
        "inputType" | "input_type" => Some("inputType"),
        "truncate" => Some("truncate"),
        "outputDimension" | "output_dimension" => Some("outputDimension"),
        "embeddingTypes" | "embedding_types" => Some("embeddingTypes"),
        _ => None,
    }
}

fn canonical_rerank_field(field: &str) -> Option<&'static str> {
    match field {
        "maxTokensPerDoc" | "max_tokens_per_doc" => Some("maxTokensPerDoc"),
        "priority" => Some("priority"),
        _ => None,
    }
}

fn canonical_chat_field(field: &str) -> Option<&'static str> {
    match field {
        "thinking" => Some("thinking"),
        "k" => Some("k"),
        "frequencyPenalty" | "frequency_penalty" => Some("frequencyPenalty"),
        "presencePenalty" | "presence_penalty" => Some("presencePenalty"),
        "safetyMode" | "safety_mode" => Some("safetyMode"),
        "citationOptions" | "citation_options" => Some("citationOptions"),
        "documents" => Some("documents"),
        "responseFormat" | "response_format" => Some("responseFormat"),
        "strictTools" | "strict_tools" => Some("strictTools"),
        "logprobs" => Some("logprobs"),
        "priority" => Some("priority"),
        _ => None,
    }
}
