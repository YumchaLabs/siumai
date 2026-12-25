use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::marker::PhantomData;

use base64::{Engine, engine::general_purpose::STANDARD};
use serde::de::{self, DeserializeOwned, DeserializeSeed, SeqAccess, Visitor};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Map, Value, json};
use siumai_core::{
    ContentAnnotationTarget, ContentPart, DEFAULT_TOOL_INPUT_BYTE_LIMIT, Error, ErrorKind,
    LanguageRequest, MediaPart, MessagePart, MessageRole, ModelId, ReasoningEffort,
    StructuredOutputSpec, ToolAnnotationTarget, ToolCall, ToolChoice, ToolOutcome, ToolResult,
    ToolSpec, TypedProviderAnnotation,
};

use crate::bounds::{is_http_url, within_json_depth};

/// Maximum number of bytes in an inbound OpenAI JSON request body.
pub const MAX_INBOUND_REQUEST_BYTES: usize = 8 * 1024 * 1024;

pub(crate) const MAX_INPUT_ITEMS: usize = 1024;
pub(crate) const MAX_CONTENT_PARTS: usize = 4096;
pub(crate) const MAX_FUNCTION_TOOLS: usize = 128;
const MAX_INLINE_MEDIA_BYTES: usize = 4 * 1024 * 1024;
const ITEM_COUNT_LIMIT: &str = "OpenAI request exceeded an item count limit";

/// Explicit OpenAI function tool strictness, retained on a decoded [`ToolSpec`].
///
/// Absence of the annotation leaves the wire default to the selected API.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FunctionToolStrict {
    pub strict: bool,
}

impl TypedProviderAnnotation for FunctionToolStrict {
    type Target = ToolAnnotationTarget;
    const NAMESPACE: &'static str = "openai-function-tool";
}

/// Marks assistant history text that came from an OpenAI refusal field.
///
/// A marked text part carries the original refusal wording in provider-neutral history. The
/// OpenAI request encoders use the marker to restore the refusal's wire type.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AssistantRefusal {}

impl TypedProviderAnnotation for AssistantRefusal {
    type Target = ContentAnnotationTarget;
    const NAMESPACE: &'static str = "openai-assistant-refusal";
}

pub(crate) fn decode_body<T: DeserializeOwned>(body: &[u8]) -> Result<T, Error> {
    if body.len() > MAX_INBOUND_REQUEST_BYTES {
        return Err(invalid("OpenAI request exceeded the body byte limit"));
    }
    if body
        .iter()
        .copied()
        .find(|byte| !byte.is_ascii_whitespace())
        != Some(b'{')
    {
        return Err(invalid("OpenAI request body must be a JSON object"));
    }
    if !within_json_depth(body) {
        return Err(invalid("OpenAI request exceeded the JSON nesting limit"));
    }
    serde_json::from_slice(body).map_err(|source| {
        let message = if source.is_data() && source.to_string().starts_with(ITEM_COUNT_LIMIT) {
            ITEM_COUNT_LIMIT
        } else {
            "OpenAI request contained malformed, ill-typed, or deeply nested JSON"
        };
        invalid(message).with_source(source)
    })
}

struct BoundedArray<T, const LIMIT: usize>(Vec<T>);

impl<'de, T: Deserialize<'de>, const LIMIT: usize> Deserialize<'de> for BoundedArray<T, LIMIT> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ArrayVisitor<T, const LIMIT: usize>(PhantomData<T>);

        impl<'de, T: Deserialize<'de>, const LIMIT: usize> Visitor<'de> for ArrayVisitor<T, LIMIT> {
            type Value = BoundedArray<T, LIMIT>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(formatter, "an array of at most {LIMIT} items")
            }

            fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<Self::Value, A::Error> {
                read_array::<T, A, LIMIT>(seq).map(BoundedArray)
            }
        }

        deserializer.deserialize_seq(ArrayVisitor(PhantomData))
    }
}

pub(crate) fn deserialize_array<'de, D, T, const LIMIT: usize>(
    deserializer: D,
) -> Result<Vec<T>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    BoundedArray::<T, LIMIT>::deserialize(deserializer).map(|array| array.0)
}

pub(crate) fn deserialize_optional_array<'de, D, T, const LIMIT: usize>(
    deserializer: D,
) -> Result<Option<Vec<T>>, D::Error>
where
    D: Deserializer<'de>,
    T: Deserialize<'de>,
{
    Option::<BoundedArray<T, LIMIT>>::deserialize(deserializer)
        .map(|array| array.map(|array| array.0))
}

pub(crate) enum TextOrArray<T, const LIMIT: usize> {
    Text(String),
    Array(Vec<T>),
}

pub(crate) type ContentWire = TextOrArray<Value, MAX_CONTENT_PARTS>;

impl<'de, T: Deserialize<'de>, const LIMIT: usize> Deserialize<'de> for TextOrArray<T, LIMIT> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct TextOrArrayVisitor<T, const LIMIT: usize>(PhantomData<T>);

        impl<'de, T: Deserialize<'de>, const LIMIT: usize> Visitor<'de> for TextOrArrayVisitor<T, LIMIT> {
            type Value = TextOrArray<T, LIMIT>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(formatter, "a string or an array of at most {LIMIT} items")
            }

            fn visit_str<E: de::Error>(self, text: &str) -> Result<Self::Value, E> {
                Ok(TextOrArray::Text(text.to_owned()))
            }

            fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<Self::Value, A::Error> {
                read_array::<T, A, LIMIT>(seq).map(TextOrArray::Array)
            }
        }

        deserializer.deserialize_any(TextOrArrayVisitor(PhantomData))
    }
}

fn read_array<'de, T: Deserialize<'de>, A: SeqAccess<'de>, const LIMIT: usize>(
    mut seq: A,
) -> Result<Vec<T>, A::Error> {
    let mut items = Vec::new();
    while items.len() < LIMIT {
        let Some(item) = seq.next_element()? else {
            return Ok(items);
        };
        items.push(item);
    }
    // Reject the next element before deserializing its payload.
    seq.next_element_seed(RejectExtraItem)?;
    Ok(items)
}

struct RejectExtraItem;

impl<'de> DeserializeSeed<'de> for RejectExtraItem {
    type Value = ();

    fn deserialize<D: Deserializer<'de>>(self, _: D) -> Result<(), D::Error> {
        Err(de::Error::custom(ITEM_COUNT_LIMIT))
    }
}

pub(crate) fn model(value: String) -> Result<ModelId, Error> {
    ModelId::new(value).map_err(|source| {
        invalid("OpenAI request contained an invalid model ID").with_source(source)
    })
}

pub(crate) fn validate_request(request: &LanguageRequest) -> Result<(), Error> {
    let part_count: usize = request
        .messages
        .iter()
        .map(|message| message.content().len())
        .sum();
    check_count(part_count, MAX_CONTENT_PARTS)?;
    if request.generation.max_output_tokens == Some(0)
        || request
            .generation
            .temperature
            .is_some_and(|value| value > 2.0)
    {
        return Err(invalid(
            "OpenAI request contained an out-of-range generation option",
        ));
    }
    request.validate().map_err(|source| {
        invalid("OpenAI request violated the canonical language request contract")
            .with_source(source)
    })
}

fn check_count(count: usize, maximum: usize) -> Result<(), Error> {
    if count > maximum {
        return Err(invalid(ITEM_COUNT_LIMIT));
    }
    Ok(())
}

pub(crate) fn message_role(role: &str) -> Result<MessageRole, Error> {
    match role {
        "system" => Ok(MessageRole::System),
        "developer" => Ok(MessageRole::Developer),
        "user" => Ok(MessageRole::User),
        "assistant" => Ok(MessageRole::Assistant),
        "tool" => Ok(MessageRole::Tool),
        _ => Err(unsupported(
            "OpenAI request used an unsupported message role",
        )),
    }
}

pub(crate) fn refusal_part(role: MessageRole, text: String) -> Result<MessagePart, Error> {
    if role != MessageRole::Assistant {
        return Err(invalid(
            "OpenAI refusal history requires an assistant message",
        ));
    }
    MessagePart::text(text)
        .with_provider_annotation(&AssistantRefusal {})
        .map_err(|source| invalid("could not retain OpenAI refusal history").with_source(source))
}

pub(crate) fn optional<'a>(object: &'a Map<String, Value>, key: &str) -> Option<&'a Value> {
    object.get(key).filter(|value| !value.is_null())
}

pub(crate) fn required<'a>(object: &'a Map<String, Value>, key: &str) -> Result<&'a Value, Error> {
    optional(object, key).ok_or_else(|| invalid("OpenAI request omitted a required field"))
}

pub(crate) fn object(value: &Value) -> Result<&Map<String, Value>, Error> {
    value
        .as_object()
        .ok_or_else(|| invalid("OpenAI request field must be an object"))
}

pub(crate) fn string(value: &Value) -> Result<&str, Error> {
    value
        .as_str()
        .ok_or_else(|| invalid("OpenAI request field must be a string"))
}

pub(crate) fn required_string<'a>(
    object: &'a Map<String, Value>,
    key: &str,
) -> Result<&'a str, Error> {
    string(required(object, key)?)
}

pub(crate) fn optional_string<'a>(
    object: &'a Map<String, Value>,
    key: &str,
) -> Result<Option<&'a str>, Error> {
    optional(object, key).map(string).transpose()
}

fn optional_bool(object: &Map<String, Value>, key: &str) -> Result<Option<bool>, Error> {
    optional(object, key)
        .map(|value| {
            value
                .as_bool()
                .ok_or_else(|| invalid("OpenAI request field must be a boolean"))
        })
        .transpose()
}

pub(crate) fn function_tool(fields: &Map<String, Value>) -> Result<ToolSpec, Error> {
    let name = required_string(fields, "name")?;
    let description = optional_string(fields, "description")?.map(str::to_owned);
    let parameters = optional(fields, "parameters")
        .cloned()
        .unwrap_or_else(|| json!({"type": "object"}));
    let tool = ToolSpec::new(name, description, parameters).map_err(|source| {
        invalid("OpenAI request contained an invalid function definition").with_source(source)
    })?;
    match optional_bool(fields, "strict")? {
        Some(strict) => tool
            .with_strict(strict)
            .with_provider_annotation(&FunctionToolStrict { strict })
            .map_err(|source| {
                invalid("could not retain OpenAI function strictness").with_source(source)
            }),
        None => Ok(tool),
    }
}

pub(crate) fn tool_choice(value: &Value, nested_function: bool) -> Result<ToolChoice, Error> {
    match value {
        Value::String(value) => match value.as_str() {
            "auto" => Ok(ToolChoice::Auto),
            "none" => Ok(ToolChoice::None),
            "required" => Ok(ToolChoice::Required),
            _ => Err(unsupported(
                "OpenAI request used an unsupported tool choice",
            )),
        },
        Value::Object(fields) => {
            if required_string(fields, "type")? != "function" {
                return Err(unsupported("only named function tool choices are portable"));
            }
            let fields = if nested_function {
                object(required(fields, "function")?)?
            } else {
                fields
            };
            Ok(ToolChoice::Named {
                name: required_string(fields, "name")?.to_owned(),
            })
        }
        _ => Err(invalid("OpenAI tool choice must be a string or object")),
    }
}

pub(crate) fn structured_output(
    value: &Value,
    nested_schema: bool,
) -> Result<Option<StructuredOutputSpec>, Error> {
    let fields = object(value)?;
    match required_string(fields, "type")? {
        "text" => Ok(None),
        "json_object" => Ok(Some(StructuredOutputSpec {
            name: "json_object".to_owned(),
            description: None,
            schema: json!({"type": "object"}),
            strict: false,
        })),
        "json_schema" => {
            let fields = if nested_schema {
                object(required(fields, "json_schema")?)?
            } else {
                fields
            };
            Ok(Some(StructuredOutputSpec {
                name: required_string(fields, "name")?.to_owned(),
                description: optional_string(fields, "description")?.map(str::to_owned),
                schema: required(fields, "schema")?.clone(),
                strict: optional_bool(fields, "strict")?.unwrap_or(false),
            }))
        }
        _ => Err(unsupported(
            "OpenAI request used an unsupported output format",
        )),
    }
}

pub(crate) fn reasoning_effort(value: &str) -> Result<ReasoningEffort, Error> {
    match value {
        "none" => Ok(ReasoningEffort::None),
        "minimal" => Ok(ReasoningEffort::Minimal),
        "low" => Ok(ReasoningEffort::Low),
        "medium" => Ok(ReasoningEffort::Medium),
        "high" => Ok(ReasoningEffort::High),
        "xhigh" => Ok(ReasoningEffort::XHigh),
        "max" => Ok(ReasoningEffort::Max),
        _ => Err(unsupported(
            "OpenAI request used an unsupported reasoning effort",
        )),
    }
}

pub(crate) struct ToolHistory {
    names: BTreeMap<String, String>,
    results: BTreeSet<String>,
    allow_external_results: bool,
}

impl ToolHistory {
    pub(crate) fn new(allow_external_results: bool) -> Self {
        Self {
            names: BTreeMap::new(),
            results: BTreeSet::new(),
            allow_external_results,
        }
    }

    pub(crate) fn call(
        &mut self,
        id: &str,
        name: &str,
        arguments: &str,
    ) -> Result<ContentPart, Error> {
        if arguments.len() > DEFAULT_TOOL_INPUT_BYTE_LIMIT {
            return Err(invalid("OpenAI function arguments exceeded the byte limit"));
        }
        if id.trim().is_empty() || self.names.contains_key(id) || self.results.contains(id) {
            return Err(invalid("OpenAI tool history reused a function call ID"));
        }
        if !within_json_depth(arguments.as_bytes()) {
            return Err(invalid(
                "OpenAI function arguments exceeded the JSON nesting limit",
            ));
        }
        let arguments = serde_json::from_str(arguments).map_err(|source| {
            invalid("OpenAI function arguments must contain complete JSON").with_source(source)
        })?;
        let call = ToolCall::local(id, name, arguments).map_err(|source| {
            invalid("OpenAI request contained an invalid function call").with_source(source)
        })?;
        self.names.insert(id.to_owned(), name.to_owned());
        Ok(ContentPart::ToolCall(call))
    }

    pub(crate) fn result(
        &mut self,
        id: &str,
        name: Option<&str>,
        text: String,
    ) -> Result<ToolResult, Error> {
        if id.trim().is_empty() || id.len() > 512 || id.chars().any(char::is_control) {
            return Err(invalid(
                "OpenAI tool result contained an invalid function call ID",
            ));
        }
        let known = self.names.get(id).map(String::as_str);
        if known.is_none() && !self.allow_external_results {
            return Err(invalid(
                "OpenAI tool result requires a preceding function call",
            ));
        }
        if known
            .zip(name)
            .is_some_and(|(known, declared)| known != declared)
            || !self.results.insert(id.to_owned())
        {
            return Err(invalid(
                "OpenAI tool result conflicted with its function call history",
            ));
        }
        let value = serde_json::from_str(&text).unwrap_or(Value::String(text));
        Ok(ToolResult {
            call_id: id.to_owned(),
            name: known.or(name).unwrap_or_default().to_owned(),
            outcome: ToolOutcome::Success { value },
        })
    }
}

pub(crate) fn text_output(content: ContentWire, text_kind: &str) -> Result<String, Error> {
    let parts = match content {
        TextOrArray::Text(text) => return Ok(text),
        TextOrArray::Array(parts) => parts,
    };
    let mut text = String::new();
    for part in &parts {
        let fields = object(part)?;
        if required_string(fields, "type")? != text_kind {
            return Err(unsupported(
                "only text parts are portable in OpenAI tool output",
            ));
        }
        text.push_str(required_string(fields, "text")?);
    }
    Ok(text)
}

pub(crate) fn image(source: &str) -> Result<MediaPart, Error> {
    let media = media_source(source, "image/*")?;
    if !media.media_type.starts_with("image/") {
        return Err(invalid("OpenAI image input requires an image media type"));
    }
    Ok(media)
}

pub(crate) fn file(fields: &Map<String, Value>) -> Result<MediaPart, Error> {
    let filename = optional_string(fields, "filename")?;
    let media_type = filename
        .and_then(mime_from_path)
        .unwrap_or("application/octet-stream");
    let data = optional_string(fields, "file_data")?;
    let url = optional_string(fields, "file_url")?;
    let id = optional_string(fields, "file_id")?;
    let mut media = match (data, url, id) {
        (Some(data), None, None) if data.starts_with("data:") => media_source(data, media_type)?,
        (Some(data), None, None) => MediaPart::bytes(media_type, decode_base64(data)?),
        (None, Some(url), None) => media_source(url, media_type)?,
        (None, None, Some(_)) => {
            return Err(unsupported(
                "OpenAI file IDs require a provider-native file resolver",
            ));
        }
        _ => {
            return Err(invalid(
                "OpenAI file input requires exactly one file source",
            ));
        }
    };
    media.name = filename.map(str::to_owned);
    Ok(media)
}

fn media_source(value: &str, fallback_type: &str) -> Result<MediaPart, Error> {
    if let Some(data_url) = value.strip_prefix("data:") {
        let (header, data) = data_url
            .split_once(',')
            .ok_or_else(|| invalid("OpenAI media data URL was malformed"))?;
        let media_type = header
            .strip_suffix(";base64")
            .ok_or_else(|| invalid("OpenAI media data URL must use base64 encoding"))?;
        if !media_type
            .split_once('/')
            .is_some_and(|(kind, subtype)| !kind.is_empty() && !subtype.is_empty())
            || media_type.len() > 128
            || media_type.bytes().any(|byte| {
                !byte.is_ascii_alphanumeric() && !matches!(byte, b'/' | b'-' | b'+' | b'.')
            })
        {
            return Err(invalid(
                "OpenAI media data URL contained an invalid media type",
            ));
        }
        return Ok(MediaPart::bytes(
            media_type.to_ascii_lowercase(),
            decode_base64(data)?,
        ));
    }
    if !is_http_url(value) {
        return Err(invalid(
            "OpenAI media URL must be an absolute HTTP or HTTPS URL",
        ));
    }
    let inferred = mime_from_path(value);
    let media_type = if fallback_type == "image/*" {
        inferred
            .filter(|media_type| media_type.starts_with("image/"))
            .unwrap_or(fallback_type)
    } else {
        inferred.unwrap_or(fallback_type)
    };
    Ok(MediaPart::url(media_type, value))
}

fn mime_from_path(path: &str) -> Option<&'static str> {
    match path
        .split(['?', '#'])
        .next()?
        .rsplit_once('.')?
        .1
        .to_ascii_lowercase()
        .as_str()
    {
        "png" => Some("image/png"),
        "jpg" | "jpeg" => Some("image/jpeg"),
        "webp" => Some("image/webp"),
        "gif" => Some("image/gif"),
        "pdf" => Some("application/pdf"),
        "txt" => Some("text/plain"),
        _ => None,
    }
}

pub(crate) fn decode_base64(data: &str) -> Result<Vec<u8>, Error> {
    if data.len() > MAX_INLINE_MEDIA_BYTES.div_ceil(3) * 4 {
        return Err(invalid(
            "OpenAI inline media exceeded the decoded byte limit",
        ));
    }
    let bytes = STANDARD.decode(data).map_err(|source| {
        invalid("OpenAI inline media contained invalid base64").with_source(source)
    })?;
    if bytes.is_empty() || bytes.len() > MAX_INLINE_MEDIA_BYTES {
        return Err(invalid(
            "OpenAI inline media was empty or exceeded the decoded byte limit",
        ));
    }
    Ok(bytes)
}

pub(crate) fn invalid(message: &'static str) -> Error {
    Error::new(ErrorKind::InvalidInput, message)
}

pub(crate) fn unsupported(message: &'static str) -> Error {
    Error::new(ErrorKind::Unsupported, message)
}
