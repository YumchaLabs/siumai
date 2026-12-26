use std::collections::BTreeMap;

#[cfg(any(feature = "openrouter", feature = "mistral"))]
use serde_json::Map;
use serde_json::Value;
use siumai_core::{Error, ProviderOptionError, TypedProviderOptions};
#[cfg(any(feature = "openrouter", feature = "mistral"))]
use siumai_protocol_openai::chat_completions::is_protected_option_field;

pub(super) fn decode_options<T>(extra: BTreeMap<String, Value>) -> Result<T, Error>
where
    T: serde::de::DeserializeOwned + TypedProviderOptions,
{
    let options: T = serde_json::from_value(Value::Object(extra.into_iter().collect()))
        .map_err(|_| Error::invalid_input("typed preset options have an invalid shape"))?;
    options.validate().map_err(|source| {
        Error::invalid_input("typed preset options are invalid").with_source(source)
    })?;
    Ok(options)
}

#[cfg(any(feature = "openrouter", feature = "mistral"))]
pub(super) fn encode_options<T: TypedProviderOptions>(
    options: &T,
) -> Result<BTreeMap<String, Value>, Error> {
    serde_json::to_value(options)
        .and_then(serde_json::from_value)
        .map_err(|_| Error::invalid_input("typed preset options could not be encoded"))
}

pub(super) fn invalid_option(path: &'static str, reason: &'static str) -> ProviderOptionError {
    ProviderOptionError::Rejected {
        path: path.to_owned(),
        reason: reason.to_owned(),
    }
}

#[cfg(any(feature = "openrouter", feature = "perplexity"))]
pub(super) fn valid_option_text(value: &str) -> bool {
    !value.is_empty() && value.trim() == value && !value.chars().any(char::is_control)
}

#[cfg(any(feature = "openrouter", feature = "mistral"))]
pub(super) fn apply_raw_chat_options(
    body: &mut Value,
    raw: Option<&Map<String, Value>>,
) -> Result<(), ProviderOptionError> {
    let Some(raw) = raw else {
        return Ok(());
    };
    for key in raw.keys() {
        let normalized: String = key
            .chars()
            .filter(char::is_ascii_alphanumeric)
            .map(|character| character.to_ascii_lowercase())
            .collect();
        if is_protected_option_field(key)
            || matches!(
                normalized.as_str(),
                "model"
                    | "messages"
                    | "stream"
                    | "streamoptions"
                    | "apikey"
                    | "authorization"
                    | "auth"
                    | "accesstoken"
                    | "bearertoken"
                    | "credential"
                    | "credentials"
                    | "headers"
                    | "defaultheaders"
                    | "endpoint"
                    | "baseurl"
                    | "baseuri"
                    | "host"
                    | "proxy"
            )
        {
            return Err(invalid_option(
                "$",
                "raw options contain a protected request field",
            ));
        }
    }
    body.as_object_mut()
        .ok_or_else(|| invalid_option("$", "the encoded request must be a JSON object"))?
        .extend(raw.clone());
    Ok(())
}
