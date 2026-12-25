//! Shared call preparation and wire projection for the branded language codecs.

use std::collections::BTreeMap;

use serde_json::{Map, Value};
use siumai_core::{Error, ErrorKind, LanguageRequest, ProviderOptionError};
use siumai_protocol_openai::chat_completions::{
    ChatCompletionsDialect, is_protected_option_field as is_chat_protected_field,
};
#[cfg(any(
    feature = "alibaba",
    feature = "deepseek",
    feature = "groq",
    feature = "minimax",
    feature = "volcengine",
    feature = "xai",
))]
use siumai_protocol_openai::responses::is_protected_option_field as is_responses_protected_field;
use siumai_transport::RequestHeaders;

use crate::openai_compatible::extension::v1::PreparedChatCall;

pub(crate) fn chat_call(
    request: LanguageRequest,
    dialect: ChatCompletionsDialect,
    extra: BTreeMap<String, Value>,
) -> PreparedChatCall {
    PreparedChatCall {
        request,
        dialect,
        extra,
        headers: RequestHeaders::new(),
        prompt_cache_resolver: None,
        warnings: Vec::new(),
    }
}

#[cfg(any(
    feature = "alibaba",
    feature = "deepseek",
    feature = "groq",
    feature = "minimax",
    feature = "volcengine",
    feature = "xai",
))]
pub(crate) fn responses_call(
    request: LanguageRequest,
    extra: BTreeMap<String, Value>,
    native_tools: Vec<Value>,
) -> crate::openai_compatible::extension::v1::PreparedResponsesCall {
    crate::openai_compatible::extension::v1::PreparedResponsesCall {
        request,
        extra,
        headers: RequestHeaders::new(),
        native_tools,
        function_tools: BTreeMap::new(),
        warnings: Vec::new(),
    }
}

#[cfg(any(
    feature = "alibaba",
    feature = "deepseek",
    feature = "groq",
    feature = "moonshotai",
    feature = "volcengine",
    feature = "xai",
))]
pub(crate) fn parse_options<T: serde::de::DeserializeOwned + siumai_core::TypedProviderOptions>(
    extra: &BTreeMap<String, Value>,
    shape_error: &'static str,
    validation_error: &'static str,
) -> Result<T, Error> {
    let options: T = serde_json::from_value(Value::Object(extra.clone().into_iter().collect()))
        .map_err(|source| invalid(shape_error).with_source(source))?;
    options
        .validate()
        .map_err(|source| invalid(validation_error).with_source(source))?;
    Ok(options)
}

pub(crate) fn invalid(message: &'static str) -> Error {
    Error::new(ErrorKind::InvalidInput, message)
}

pub(crate) fn rejected(path: impl Into<String>, reason: impl Into<String>) -> ProviderOptionError {
    ProviderOptionError::Rejected {
        path: path.into(),
        reason: reason.into(),
    }
}

pub(crate) fn apply_raw_chat_body_overlay(
    body: &mut Value,
    raw: Option<&Map<String, Value>>,
    extra_blocked: &[&str],
) -> Result<(), ProviderOptionError> {
    apply_raw_body_overlay_inner(body, raw, is_chat_protected_field, extra_blocked, true)
}

#[cfg(any(
    feature = "alibaba",
    feature = "deepseek",
    feature = "groq",
    feature = "minimax",
    feature = "volcengine",
    feature = "xai",
))]
pub(crate) fn apply_raw_responses_body_overlay(
    body: &mut Value,
    raw: Option<&Map<String, Value>>,
    extra_blocked: &[&str],
) -> Result<(), ProviderOptionError> {
    apply_raw_body_overlay_inner(
        body,
        raw,
        is_responses_protected_field,
        extra_blocked,
        false,
    )
}

fn apply_raw_body_overlay_inner(
    body: &mut Value,
    raw: Option<&Map<String, Value>>,
    is_protocol_protected: fn(&str) -> bool,
    extra_blocked: &[&str],
    is_chat: bool,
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
        let canonical = if is_chat {
            matches!(
                normalized.as_str(),
                "model" | "messages" | "stream" | "streamoptions"
            ) || (matches!(normalized.as_str(), "topk" | "reasoningeffort")
                && body.get(key).is_some())
        } else {
            matches!(
                normalized.as_str(),
                "model" | "input" | "stream" | "streamoptions"
            )
        };
        if is_protocol_protected(key)
            || canonical
            || extra_blocked.contains(&key.as_str())
            || matches!(
                normalized.as_str(),
                "apikey"
                    | "authorization"
                    | "auth"
                    | "accesstoken"
                    | "bearer"
                    | "bearertoken"
                    | "token"
                    | "xapikey"
                    | "credential"
                    | "credentials"
                    | "secret"
                    | "secretkey"
                    | "headers"
                    | "defaultheaders"
                    | "extraheaders"
                    | "endpoint"
                    | "baseurl"
                    | "baseuri"
                    | "url"
                    | "uri"
                    | "host"
                    | "proxy"
            )
        {
            return Err(rejected(
                key.clone(),
                "raw provider options contain a protected or unsupported request field",
            ));
        }
    }
    body.as_object_mut()
        .ok_or_else(|| rejected("$", "the encoded request must be a JSON object"))?
        .extend(raw.clone());
    Ok(())
}

#[cfg(any(
    feature = "deepseek",
    feature = "groq",
    feature = "volcengine",
    feature = "xai"
))]
pub(crate) fn validate_top_logprobs(
    count: Option<u32>,
    maximum: u32,
    reason: &'static str,
) -> Result<(), ProviderOptionError> {
    if count.is_some_and(|count| count > maximum) {
        return Err(rejected("top_logprobs", reason));
    }
    Ok(())
}

#[cfg(any(feature = "deepseek", feature = "groq"))]
pub(crate) fn validate_user(user: Option<&str>) -> Result<(), ProviderOptionError> {
    if user.is_some_and(blank_or_control) {
        return Err(rejected(
            "user",
            "must not be empty or contain control characters",
        ));
    }
    Ok(())
}

#[cfg(any(feature = "deepseek", feature = "groq"))]
pub(crate) fn blank_or_control(value: &str) -> bool {
    value.trim().is_empty() || value.chars().any(char::is_control)
}

#[cfg(any(feature = "alibaba", feature = "volcengine"))]
pub(crate) fn validate_previous_response_id(id: Option<&str>) -> Result<(), ProviderOptionError> {
    if id.is_some_and(|id| id.trim().is_empty()) {
        return Err(rejected(
            "previous_response_id",
            "response id must not be empty",
        ));
    }
    Ok(())
}

#[cfg(any(feature = "alibaba", feature = "volcengine"))]
pub(crate) fn option_value(value: &impl serde::Serialize) -> Result<Value, ProviderOptionError> {
    serde_json::to_value(value)
        .map_err(|error| ProviderOptionError::Serialization(error.to_string()))
}

#[cfg(any(feature = "alibaba", feature = "volcengine", feature = "xai"))]
pub(crate) fn encode_native_tools<T, E>(
    tools: &[T],
    encode: impl FnMut(&T) -> Result<Value, E>,
    message: &'static str,
) -> Result<Vec<Value>, Error>
where
    E: std::error::Error + Send + Sync + 'static,
{
    tools
        .iter()
        .map(encode)
        .collect::<Result<_, _>>()
        .map_err(|source| invalid(message).with_source(source))
}

#[cfg(any(
    feature = "alibaba",
    feature = "groq",
    feature = "volcengine",
    feature = "xai"
))]
pub(crate) fn option_header(
    headers: RequestHeaders,
    name: http::HeaderName,
    value: http::HeaderValue,
    message: &'static str,
) -> Result<RequestHeaders, Error> {
    headers
        .try_insert(name, value)
        .map_err(|source| invalid(message).with_source(source))
}

#[cfg(any(feature = "deepseek", feature = "groq"))]
pub(crate) fn project_serialized_effort(
    extra: &mut BTreeMap<String, Value>,
    effort: Option<impl serde::Serialize>,
    message: &'static str,
) -> Result<(), Error> {
    if let Some(effort) = effort {
        let effort = serde_json::to_value(effort)
            .map_err(|source| Error::new(ErrorKind::Internal, message).with_source(source))?;
        extra.insert(
            "reasoning".to_string(),
            serde_json::json!({"effort": effort}),
        );
    }
    Ok(())
}

#[cfg(any(feature = "alibaba", feature = "xai"))]
pub(crate) fn project_typed_reasoning(
    extra: &mut BTreeMap<String, Value>,
    effort: Option<&str>,
    summary: Option<&str>,
    conflict: &'static str,
) -> Result<(), Error> {
    if effort.is_none() && summary.is_none() {
        return Ok(());
    }
    if extra.contains_key("reasoning") {
        return Err(invalid(conflict));
    }
    let reasoning = [("effort", effort), ("summary", summary)]
        .into_iter()
        .filter_map(|(key, value)| Some((key.to_string(), Value::String(value?.to_string()))))
        .collect();
    extra.insert("reasoning".to_string(), Value::Object(reasoning));
    Ok(())
}

#[cfg(any(feature = "deepseek", feature = "minimax", feature = "moonshotai"))]
pub(crate) fn media_parts(
    request: &LanguageRequest,
) -> impl Iterator<Item = &siumai_core::MediaPart> {
    request
        .messages
        .iter()
        .flat_map(|message| message.content())
        .filter_map(|part| match part.content() {
            siumai_core::ContentPart::Media(media) => Some(media),
            _ => None,
        })
}

#[cfg(any(
    feature = "alibaba",
    feature = "deepseek",
    feature = "minimax",
    feature = "moonshotai"
))]
macro_rules! annotation_marker {
    ($(#[$attribute:meta])* $name:ident, $target:ty, $namespace:literal, $mode:expr) => {
        $(#[$attribute])*
        #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        pub struct $name {}

        impl $name {
            pub const fn new() -> Self {
                Self {}
            }
        }

        impl siumai_core::TypedProviderAnnotation for $name {
            type Target = $target;

            const NAMESPACE: &'static str = $namespace;
            const API_MODE: Option<&'static str> = $mode;
        }
    };
}

#[cfg(any(
    feature = "alibaba",
    feature = "deepseek",
    feature = "minimax",
    feature = "moonshotai"
))]
pub(crate) use annotation_marker;

#[cfg(any(feature = "alibaba", feature = "minimax"))]
pub(crate) fn project_messages_cache<Marker, Target, Options>(
    annotations: &siumai_core::ProviderAnnotations<Target>,
    node: &'static str,
    with_cache: impl FnOnce(Options, siumai_protocol_anthropic::messages::CacheControl) -> Options,
) -> Result<Options, siumai_protocol_anthropic::messages::MessagesCodecError>
where
    Marker: serde::de::DeserializeOwned + siumai_core::TypedProviderAnnotation<Target = Target>,
    Target: siumai_core::ProviderAnnotationTarget,
    Options: Default,
{
    use siumai_protocol_anthropic::messages::{CacheControl, CacheTtl, MessagesCodecError};

    let marker = annotations
        .decode::<Marker>()
        .map_err(|source| MessagesCodecError::InvalidAnnotation { node, source })?;
    let options = Options::default();
    Ok(if marker.is_some() {
        with_cache(options, CacheControl::new(CacheTtl::FiveMinutes))
    } else {
        options
    })
}

#[cfg(any(feature = "alibaba", feature = "deepseek", feature = "minimax"))]
pub(crate) fn has_extended_messages_options(
    options: &crate::anthropic_compatible::MessagesCallOptions,
) -> bool {
    options.task_budget().is_some()
        || options.cache_control().is_some()
        || options.speed().is_some()
        || options.inference_geo().is_some()
        || options.container().is_some()
        || options.context_management().is_some()
        || options.mcp_servers().is_some()
}

#[cfg(any(feature = "alibaba", feature = "deepseek"))]
pub(crate) fn has_unverified_messages_options(
    options: &crate::anthropic_compatible::MessagesCallOptions,
) -> bool {
    has_extended_messages_options(options)
        || options.output_effort().is_some()
        || options.fallbacks().is_some()
        || options.top_k().is_some()
        || options.service_tier().is_some()
        || !options.extra().is_empty()
}

#[cfg(any(feature = "deepseek", feature = "moonshotai"))]
pub(crate) struct AssistantPrefill {
    pub(crate) wire_flag: &'static str,
    pub(crate) invalid_annotation: &'static str,
    pub(crate) duplicate: &'static str,
    pub(crate) wrong_role: &'static str,
    pub(crate) not_final: &'static str,
    pub(crate) missing_wire_message: &'static str,
    pub(crate) wrong_wire_role: &'static str,
}

#[cfg(any(feature = "deepseek", feature = "moonshotai"))]
impl AssistantPrefill {
    pub(crate) fn validate<Marker>(
        &self,
        request: &LanguageRequest,
        validate_content: impl Fn(&siumai_core::Message) -> Result<(), Error>,
    ) -> Result<bool, Error>
    where
        Marker: serde::de::DeserializeOwned
            + siumai_core::TypedProviderAnnotation<Target = siumai_core::MessageAnnotationTarget>,
    {
        let mut annotated_index = None;
        for (index, message) in request.messages.iter().enumerate() {
            let annotation = message
                .annotations()
                .decode::<Marker>()
                .map_err(|source| invalid(self.invalid_annotation).with_source(source))?;
            if annotation.is_none() {
                continue;
            }
            if annotated_index.replace(index).is_some() {
                return Err(invalid(self.duplicate));
            }
            if message.role() != siumai_core::MessageRole::Assistant {
                return Err(invalid(self.wrong_role));
            }
            validate_content(message)?;
        }
        if annotated_index.is_some_and(|index| index + 1 != request.messages.len()) {
            return Err(invalid(self.not_final));
        }
        Ok(annotated_index.is_some())
    }

    pub(crate) fn mark(&self, body: &mut Value) -> Result<(), Error> {
        let message = body
            .get_mut("messages")
            .and_then(Value::as_array_mut)
            .and_then(|messages| messages.last_mut())
            .and_then(Value::as_object_mut)
            .ok_or_else(|| Error::new(ErrorKind::Internal, self.missing_wire_message))?;
        if message.get("role").and_then(Value::as_str) != Some("assistant") {
            return Err(Error::new(ErrorKind::Internal, self.wrong_wire_role));
        }
        message.insert(self.wire_flag.to_string(), Value::Bool(true));
        Ok(())
    }
}

#[cfg(any(feature = "deepseek", feature = "groq"))]
mod stream {
    use siumai_core::{Error, LanguageStreamDecoder, LanguageStreamEvent, ResponseDiagnostics};

    pub(crate) trait StreamProjection<D> {
        fn decode_frame(
            &mut self,
            decoder: &mut D,
            frame: &str,
        ) -> Result<Vec<LanguageStreamEvent>, Error>;
        fn project_events(&self, events: &mut [LanguageStreamEvent]) -> Result<(), Error>;
    }

    pub(crate) struct ProjectedStreamDecoder<D, P> {
        decoder: D,
        projection: P,
    }

    impl<D, P> ProjectedStreamDecoder<D, P> {
        pub(crate) fn new(decoder: D, projection: P) -> Self {
            Self {
                decoder,
                projection,
            }
        }
    }

    impl<D, P> LanguageStreamDecoder for ProjectedStreamDecoder<D, P>
    where
        D: LanguageStreamDecoder<ProtocolFrame = str>,
        P: StreamProjection<D>,
    {
        type ProtocolFrame = str;

        fn set_response_diagnostics(&mut self, diagnostics: ResponseDiagnostics) {
            self.decoder.set_response_diagnostics(diagnostics);
        }

        fn decode(&mut self, frame: &str) -> Result<Vec<LanguageStreamEvent>, Error> {
            self.projection.decode_frame(&mut self.decoder, frame)
        }

        fn finish(&mut self) -> Result<Vec<LanguageStreamEvent>, Error> {
            let mut events = self.decoder.finish()?;
            self.projection.project_events(&mut events)?;
            Ok(events)
        }

        fn terminal_seen(&self) -> bool {
            self.decoder.terminal_seen()
        }
    }
}

#[cfg(any(feature = "deepseek", feature = "groq"))]
pub(crate) use stream::{ProjectedStreamDecoder, StreamProjection};
