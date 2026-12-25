//! Inbound Anthropic Messages requests.
//!
//! Wire shapes follow the [Messages API reference](https://platform.claude.com/docs/en/api/messages),
//! [programmatic tool calling](https://platform.claude.com/docs/en/agents-and-tools/tool-use/programmatic-tool-calling),
//! and [prompt caching](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)
//! documentation (checked 2026-12-07).

use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::marker::PhantomData;

use base64::Engine as _;
use serde::de::{self, IgnoredAny, MapAccess, SeqAccess, Visitor, value::MapAccessDeserializer};
use serde::{Deserialize, Deserializer};
use serde_json::{Map, Value, json};
use siumai_core::{
    ApiModeId, ContentPart, Error, ErrorKind, GenerationConfig, LanguageRequest, MediaPart,
    Message, MessagePart, MessageRole, ModelId, OpaqueProviderBudget, OpaqueProviderItem,
    ProtocolId, ProviderId, ProviderProvenance, ProviderScope, ReasoningEffort, ReplayDomain,
    ReplayDomainId, StructuredOutputSpec, ToolCall, ToolChoice, ToolOutcome, ToolResult, ToolSpec,
};
use url::{SyntaxViolation, Url};

use super::options::MAX_TOOL_LIST;
use super::{
    API_MODE_ID, CacheControl, CacheTtl, CustomToolConstraints, MessagesMetadata,
    MessagesRequestOptions, MessagesServiceTierPreference, OPAQUE_CONTENT_BLOCK_KIND, OutputEffort,
    PROTOCOL_ID, ThinkingConfig,
};

/// Maximum JSON body accepted by [`decode_messages_request`].
pub const MAX_INBOUND_REQUEST_BYTES: usize = 16 * 1024 * 1024;
const MAX_JSON_DEPTH: usize = 64;
const MAX_MESSAGES: usize = 512;
const MAX_BLOCKS_PER_CONTENT: usize = 256;
const MAX_TOTAL_BLOCKS: usize = 4096;
const MAX_INLINE_MEDIA_BYTES: usize = 8 * 1024 * 1024;

/// A Messages request split into canonical input and Anthropic wire hints.
///
/// The model ID selects the requested model. The caller owns route selection.
/// The exact native thinking mode and budget are available in `thinking`.
/// `Debug` redacts request content and identifiers.
#[derive(Clone)]
#[non_exhaustive]
pub struct DecodedMessagesRequest {
    pub model: ModelId,
    pub request: LanguageRequest,
    pub stream: bool,
    pub max_tokens: u64,
    pub top_k: Option<u64>,
    pub thinking: Option<ThinkingConfig>,
    pub service_tier: Option<MessagesServiceTierPreference>,
    pub metadata_user_id: Option<String>,
    /// Explicit `tool_choice.disable_parallel_tool_use` for the caller to honor.
    pub disable_parallel_tool_use: Option<bool>,
}

impl fmt::Debug for DecodedMessagesRequest {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("DecodedMessagesRequest")
            .field("message_count", &self.request.messages.len())
            .field("tool_count", &self.request.tools.len())
            .field("stream", &self.stream)
            .field("max_tokens", &self.max_tokens)
            .finish_non_exhaustive()
    }
}

/// Decode the portable subset of an Anthropic `POST /v1/messages` JSON body.
///
/// Zero-token requests are accepted for non-streaming calls without enabled or adaptive
/// thinking, forced tool choice, or structured output. The decoder applies limits of 64 nested
/// JSON containers, 512 turns, 256 blocks per array, 4,096 total prompt blocks,
/// 256 tools, and 8 MiB per decoded base64 source. Text-block cache hints are
/// retained as [`CacheControl`] content annotations. Image URLs without an
/// explicit MIME type use `image/*`, and document URLs default to PDF.
///
/// Tool results resolve their names from preceding calls. Each user turn's
/// results precede its ordinary user content in the canonical history. Result
/// strings become JSON strings, and arrays retain their text and image blocks
/// as structured JSON. Failed block-array results retain the array in `details`.
///
/// Custom tools retain explicit strictness and direct caller restrictions in
/// [`CustomToolConstraints`] annotations. The caller can read the parallel tool use preference
/// from [`DecodedMessagesRequest::disable_parallel_tool_use`]. Programmatic caller allowlists and historical
/// `tool_use` blocks with non-direct callers require native execution and are rejected.
///
/// Assistant thinking becomes portable reasoning text. Signed blocks with an
/// omitted display and redacted thinking yield empty reasoning text. The
/// decoder has no authenticated replay scope for signatures or sealed data.
/// Explicitly enabled or adaptive thinking with no effort maps to medium
/// portable effort, and disabled thinking takes precedence over effort.
/// Unsupported block and tool types are rejected.
/// On-demand compaction requires native execution and is rejected.
///
/// ```
/// use siumai_protocol_anthropic::messages::decode_messages_request;
///
/// let decoded = decode_messages_request(br#"{
///     "model": "public-model", "max_tokens": 128,
///     "messages": [{"role": "user", "content": "Hello"}]
/// }"#)?;
/// assert_eq!(decoded.model.as_str(), "public-model");
/// assert_eq!(decoded.request.generation.max_output_tokens, Some(128));
/// assert!(!decoded.stream);
/// # Ok::<(), siumai_core::Error>(())
/// ```
pub fn decode_messages_request(body: &[u8]) -> Result<DecodedMessagesRequest, Error> {
    if body.len() > MAX_INBOUND_REQUEST_BYTES {
        return Err(Error::invalid_input(
            "Anthropic Messages request exceeded the body byte limit",
        ));
    }
    check_json_depth(body)?;
    let ObjectWire(wire): ObjectWire<RequestWire> =
        serde_json::from_slice(body).map_err(invalid_wire)?;
    if wire.compaction.is_some() {
        return Err(Error::unsupported(
            "on-demand compaction requires native Anthropic Messages execution",
        ));
    }
    let BoundedArray(turns) = wire.messages;
    if turns.is_empty() {
        return Err(Error::invalid_input(
            "Anthropic Messages request must contain at least one turn",
        ));
    }
    if wire
        .temperature
        .is_some_and(|temperature| temperature > 1.0)
    {
        return Err(Error::invalid_input(
            "Anthropic Messages temperature must be between 0 and 1",
        ));
    }

    let thinking = wire.thinking.map(|value| value.0);
    let options = MessagesRequestOptions {
        stream: wire.stream,
        top_k: wire.top_k,
        thinking,
        service_tier: wire.service_tier,
        metadata: wire
            .metadata
            .and_then(|ObjectWire(metadata)| metadata.user_id)
            .map(MessagesMetadata::new)
            .transpose()
            .map_err(Error::from)?,
        ..MessagesRequestOptions::default()
    };
    let output = wire.output_config.map(|value| value.0).unwrap_or_default();
    let provenance = inbound_provenance(&wire.model)?;
    let mut prompt = PromptDecoder {
        messages: Vec::with_capacity(turns.len()),
        pending_calls: BTreeMap::new(),
        seen_tool_ids: BTreeSet::new(),
        remaining_blocks: MAX_TOTAL_BLOCKS,
        provenance,
    };
    if let Some(system) = wire.system {
        prompt.append(MessageRole::System, system)?;
    }
    for ObjectWire(turn) in turns {
        let role = match turn.role {
            TurnRole::User => MessageRole::User,
            TurnRole::Assistant => MessageRole::Assistant,
        };
        prompt.append(role, turn.content)?;
    }

    let mut generation = GenerationConfig::default();
    generation.max_output_tokens = Some(wire.max_tokens);
    generation.temperature = wire.temperature;
    generation.top_p = wire.top_p;
    generation.stop_sequences = wire.stop_sequences;
    generation.reasoning = reasoning_effort(thinking, output.effort);
    let mut request = LanguageRequest::new(prompt.messages).with_generation(generation);
    request.tools = wire
        .tools
        .0
        .into_iter()
        .map(decode_tool)
        .collect::<Result<_, _>>()?;
    let disable_parallel_tool_use = wire
        .tool_choice
        .as_ref()
        .and_then(|ObjectWire(choice)| choice.disable_parallel_tool_use);
    request.tool_choice = wire
        .tool_choice
        .map(|choice| decode_tool_choice(choice.0))
        .transpose()?;
    request.structured_output = output
        .format
        .map(|value| decode_output_format(value.0))
        .transpose()?;
    request.validate().map_err(|source| {
        Error::invalid_input("invalid canonical Anthropic Messages request").with_source(source)
    })?;
    options.validate(&request).map_err(Error::from)?;

    Ok(DecodedMessagesRequest {
        model: wire.model,
        request,
        stream: wire.stream,
        max_tokens: wire.max_tokens,
        top_k: wire.top_k,
        thinking,
        service_tier: wire.service_tier,
        metadata_user_id: options
            .metadata()
            .map(|metadata| metadata.user_id().to_owned()),
        disable_parallel_tool_use,
    })
}

#[derive(Deserialize)]
struct RequestWire {
    model: ModelId,
    max_tokens: u64,
    messages: BoundedArray<ObjectWire<TurnWire>, MAX_MESSAGES>,
    system: Option<PromptContent>,
    temperature: Option<f64>,
    top_p: Option<f64>,
    top_k: Option<u64>,
    thinking: Option<ObjectWire<ThinkingConfig>>,
    service_tier: Option<MessagesServiceTierPreference>,
    metadata: Option<ObjectWire<MetadataWire>>,
    output_config: Option<ObjectWire<OutputConfigWire>>,
    compaction: Option<IgnoredAny>,
    tool_choice: Option<ObjectWire<ToolChoiceWire>>,
    #[serde(default)]
    tools: BoundedArray<Map<String, Value>, MAX_TOOL_LIST>,
    #[serde(default)]
    stop_sequences: Vec<String>,
    #[serde(default)]
    stream: bool,
}

#[derive(Deserialize)]
struct TurnWire {
    role: TurnRole,
    content: PromptContent,
}

#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
enum TurnRole {
    User,
    Assistant,
}

enum ContentWire<T> {
    Text(String),
    Blocks(Vec<T>),
}

type PromptContent = ContentWire<ObjectWire<BlockWire>>;

impl<'de, T: Deserialize<'de>> Deserialize<'de> for ContentWire<T> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ContentVisitor<T>(PhantomData<T>);

        impl<'de, T: Deserialize<'de>> Visitor<'de> for ContentVisitor<T> {
            type Value = ContentWire<T>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("a string or an array of Anthropic Messages content blocks")
            }

            fn visit_str<E: de::Error>(self, text: &str) -> Result<Self::Value, E> {
                Ok(ContentWire::Text(text.to_owned()))
            }

            fn visit_string<E: de::Error>(self, text: String) -> Result<Self::Value, E> {
                Ok(ContentWire::Text(text))
            }

            fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<Self::Value, A::Error> {
                read_array::<T, _, MAX_BLOCKS_PER_CONTENT>(seq).map(ContentWire::Blocks)
            }
        }

        deserializer.deserialize_any(ContentVisitor(PhantomData))
    }
}

struct ObjectWire<T>(T);

impl<'de, T: Deserialize<'de>> Deserialize<'de> for ObjectWire<T> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ObjectVisitor<T>(PhantomData<T>);

        impl<'de, T: Deserialize<'de>> Visitor<'de> for ObjectVisitor<T> {
            type Value = ObjectWire<T>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str("an Anthropic Messages JSON object")
            }

            fn visit_map<M: MapAccess<'de>>(self, map: M) -> Result<Self::Value, M::Error> {
                T::deserialize(MapAccessDeserializer::new(map)).map(ObjectWire)
            }
        }

        deserializer.deserialize_map(ObjectVisitor(PhantomData))
    }
}

struct BoundedArray<T, const LIMIT: usize>(Vec<T>);

impl<T, const LIMIT: usize> Default for BoundedArray<T, LIMIT> {
    fn default() -> Self {
        Self(Vec::new())
    }
}

impl<'de, T: Deserialize<'de>, const LIMIT: usize> Deserialize<'de> for BoundedArray<T, LIMIT> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ArrayVisitor<T, const LIMIT: usize>(PhantomData<T>);

        impl<'de, T: Deserialize<'de>, const LIMIT: usize> Visitor<'de> for ArrayVisitor<T, LIMIT> {
            type Value = BoundedArray<T, LIMIT>;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(formatter, "an array of at most {LIMIT} items")
            }

            fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<Self::Value, A::Error> {
                read_array::<T, _, LIMIT>(seq).map(BoundedArray)
            }
        }

        deserializer.deserialize_seq(ArrayVisitor(PhantomData))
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
    if seq.next_element::<IgnoredAny>()?.is_some() {
        return Err(de::Error::custom(format_args!(
            "array exceeded the limit of {LIMIT} items"
        )));
    }
    Ok(items)
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum BlockWire {
    Text {
        text: String,
        cache_control: Option<ObjectWire<CacheControlWire>>,
    },
    Image {
        source: ObjectWire<MediaSourceWire>,
    },
    Document {
        source: ObjectWire<MediaSourceWire>,
        title: Option<String>,
    },
    ToolUse {
        id: String,
        name: String,
        input: Map<String, Value>,
        caller: Option<ObjectWire<CallerWire>>,
    },
    ToolResult {
        tool_use_id: String,
        content: Option<ContentWire<Value>>,
        #[serde(default)]
        is_error: bool,
    },
    Thinking {
        thinking: String,
        signature: String,
    },
    RedactedThinking {
        data: String,
    },
    #[serde(other)]
    Unsupported,
}

#[derive(Deserialize)]
struct CallerWire {
    #[serde(rename = "type")]
    kind: String,
    #[serde(default, rename = "tool_id", deserialize_with = "present_field")]
    has_tool_id: bool,
}

fn present_field<'de, D: Deserializer<'de>>(deserializer: D) -> Result<bool, D::Error> {
    IgnoredAny::deserialize(deserializer).map(|_| true)
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum CacheControlWire {
    Ephemeral { ttl: Option<CacheTtl> },
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum MediaSourceWire {
    Base64 {
        media_type: String,
        data: String,
    },
    Url {
        media_type: Option<String>,
        url: String,
    },
    Text {
        media_type: Option<String>,
        data: String,
    },
    #[serde(other)]
    Unsupported,
}

#[derive(Deserialize)]
struct MetadataWire {
    user_id: Option<String>,
}

#[derive(Default, Deserialize)]
struct OutputConfigWire {
    effort: Option<OutputEffort>,
    format: Option<ObjectWire<OutputFormatWire>>,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum OutputFormatWire {
    JsonSchema {
        schema: Map<String, Value>,
    },
    #[serde(other)]
    Unsupported,
}

#[derive(Deserialize)]
struct ToolChoiceWire {
    #[serde(rename = "type")]
    kind: ToolChoiceKind,
    name: Option<String>,
    disable_parallel_tool_use: Option<bool>,
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum ToolChoiceKind {
    Auto,
    Any,
    None,
    Tool,
    #[serde(other)]
    Unsupported,
}

#[derive(Deserialize)]
struct ToolWire {
    name: String,
    description: Option<String>,
    input_schema: Map<String, Value>,
    strict: Option<bool>,
    allowed_callers: Option<Vec<String>>,
}

struct PromptDecoder {
    messages: Vec<Message>,
    pending_calls: BTreeMap<String, String>,
    seen_tool_ids: BTreeSet<String>,
    remaining_blocks: usize,
    provenance: ProviderProvenance,
}

impl PromptDecoder {
    fn append(&mut self, role: MessageRole, content: PromptContent) -> Result<(), Error> {
        let blocks = match content {
            ContentWire::Text(text) => {
                charge_blocks(&mut self.remaining_blocks, 1)?;
                self.messages.push(Message::text(role, text));
                return Ok(());
            }
            ContentWire::Blocks(blocks) => blocks,
        };
        charge_blocks(&mut self.remaining_blocks, blocks.len())?;
        if blocks.is_empty() && role != MessageRole::System {
            return Err(Error::invalid_input(
                "Anthropic Messages turn must contain at least one block",
            ));
        }

        let mut parts = Vec::new();
        let mut results = Vec::new();
        for ObjectWire(block) in blocks {
            let part = match (role, block) {
                (
                    _,
                    BlockWire::Text {
                        text,
                        cache_control,
                    },
                ) => text_part(text, cache_control)?,
                (MessageRole::User, BlockWire::Image { source }) => {
                    MessagePart::new(decode_media(source.0, MediaKind::Image, None)?)
                }
                (MessageRole::User, BlockWire::Document { source, title }) => {
                    MessagePart::new(decode_media(source.0, MediaKind::Document, title)?)
                }
                (
                    MessageRole::Assistant,
                    BlockWire::ToolUse {
                        id,
                        name,
                        input,
                        caller,
                    },
                ) => {
                    if let Some(ObjectWire(caller)) = caller {
                        if caller.kind != "direct" {
                            return Err(Error::unsupported(
                                "Anthropic Messages tool_use requires a direct caller",
                            ));
                        }
                        if caller.has_tool_id {
                            return Err(Error::invalid_input(
                                "Anthropic Messages direct caller contained a tool ID",
                            ));
                        }
                    }
                    if id.trim().is_empty() || self.seen_tool_ids.contains(&id) {
                        return Err(Error::invalid_input(
                            "empty or duplicate Anthropic Messages tool_use ID",
                        ));
                    }
                    let call =
                        ToolCall::local(&id, &name, Value::Object(input)).map_err(|source| {
                            Error::invalid_input("invalid Anthropic Messages tool_use")
                                .with_source(source)
                        })?;
                    self.seen_tool_ids.insert(id.clone());
                    self.pending_calls.insert(id, name);
                    MessagePart::new(ContentPart::ToolCall(call))
                }
                (
                    MessageRole::User,
                    BlockWire::ToolResult {
                        tool_use_id,
                        content,
                        is_error,
                    },
                ) => {
                    let name = self.pending_calls.remove(&tool_use_id).ok_or_else(|| {
                        Error::invalid_input("Anthropic Messages tool_result requires a matching unanswered tool_use")
                    })?;
                    let outcome =
                        decode_tool_outcome(content, is_error, &mut self.remaining_blocks)?;
                    results.push(ContentPart::ToolResult(ToolResult {
                        call_id: tool_use_id,
                        name,
                        outcome,
                    }));
                    continue;
                }
                (
                    MessageRole::Assistant,
                    BlockWire::Thinking {
                        thinking,
                        signature,
                    },
                ) => {
                    let (reasoning, opaque) =
                        thinking_parts(thinking, signature, &self.provenance)?;
                    parts.push(reasoning);
                    parts.push(opaque);
                    continue;
                }
                (MessageRole::Assistant, BlockWire::RedactedThinking { data }) => {
                    redacted_thinking_part(data, &self.provenance)?
                }
                (_, BlockWire::Unsupported) => {
                    return Err(Error::unsupported(
                        "unsupported Anthropic Messages content block",
                    ));
                }
                _ => {
                    return Err(Error::invalid_input(
                        "Anthropic Messages content block is invalid for its role",
                    ));
                }
            };
            parts.push(part);
        }
        if !results.is_empty() {
            self.messages.push(Message::new(MessageRole::Tool, results));
        }
        if !parts.is_empty() {
            OpaqueProviderBudget::default()
                .validate(parts.iter().filter_map(|part| match part.content() {
                    ContentPart::ProviderOpaque(item) => Some(item),
                    _ => None,
                }))
                .map_err(|source| {
                    Error::invalid_input(
                        "Anthropic Messages opaque thinking blocks exceeded limits",
                    )
                    .with_source(source)
                })?;
            self.messages.push(Message::new(role, parts));
        }
        Ok(())
    }
}

fn text_part(
    text: String,
    cache_control: Option<ObjectWire<CacheControlWire>>,
) -> Result<MessagePart, Error> {
    let part = MessagePart::text(text);
    match cache_control {
        Some(ObjectWire(CacheControlWire::Ephemeral { ttl })) => part
            .with_provider_annotation(&CacheControl::new(ttl.unwrap_or(CacheTtl::FiveMinutes)))
            .map_err(|source| {
                Error::invalid_input("invalid Anthropic Messages cache control").with_source(source)
            }),
        None => Ok(part),
    }
}

fn inbound_provenance(model: &ModelId) -> Result<ProviderProvenance, Error> {
    let scope = ProviderScope::new(ProviderId::new("anthropic").map_err(|source| {
        Error::new(ErrorKind::Internal, "invalid static Anthropic provider ID").with_source(source)
    })?)
    .with_protocol(ProtocolId::new(PROTOCOL_ID).map_err(|source| {
        Error::new(ErrorKind::Internal, "invalid static Anthropic protocol ID").with_source(source)
    })?)
    .with_api_mode(ApiModeId::new(API_MODE_ID).map_err(|source| {
        Error::new(ErrorKind::Internal, "invalid static Anthropic API mode ID").with_source(source)
    })?)
    .with_replay_domain(ReplayDomain::custom(
        ReplayDomainId::new("anthropic-messages-inbound").map_err(|source| {
            Error::new(
                ErrorKind::Internal,
                "invalid static Anthropic inbound replay domain",
            )
            .with_source(source)
        })?,
    ));
    ProviderProvenance::from_scope(&scope, model.clone()).map_err(|source| {
        Error::invalid_input("invalid Anthropic Messages inbound provenance").with_source(source)
    })
}

fn thinking_parts(
    thinking: String,
    signature: String,
    provenance: &ProviderProvenance,
) -> Result<(MessagePart, MessagePart), Error> {
    if signature.trim().is_empty() {
        return Err(Error::invalid_input(
            "Anthropic Messages thinking block requires non-empty replay data",
        ));
    }
    let item = OpaqueProviderItem::new(
        provenance.clone(),
        OPAQUE_CONTENT_BLOCK_KIND,
        json!({
            "type": "thinking",
            "thinking": thinking,
            "signature": signature,
        }),
    )
    .map_err(|source| {
        Error::invalid_input("Anthropic Messages thinking block exceeded opaque bounds")
            .with_source(source)
    })?;
    Ok((
        MessagePart::new(ContentPart::Reasoning { text: thinking }),
        MessagePart::new(ContentPart::ProviderOpaque(item)),
    ))
}

fn redacted_thinking_part(
    data: String,
    provenance: &ProviderProvenance,
) -> Result<MessagePart, Error> {
    if data.trim().is_empty() {
        return Err(Error::invalid_input(
            "Anthropic Messages thinking block requires non-empty replay data",
        ));
    }
    let item = OpaqueProviderItem::new(
        provenance.clone(),
        OPAQUE_CONTENT_BLOCK_KIND,
        json!({
            "type": "redacted_thinking",
            "data": data,
        }),
    )
    .map_err(|source| {
        Error::invalid_input("Anthropic Messages redacted_thinking block exceeded opaque bounds")
            .with_source(source)
    })?;
    Ok(MessagePart::new(ContentPart::ProviderOpaque(item)))
}

fn decode_tool_outcome(
    content: Option<ContentWire<Value>>,
    is_error: bool,
    remaining_blocks: &mut usize,
) -> Result<ToolOutcome, Error> {
    let blocks = match content.unwrap_or_else(|| ContentWire::Text(String::new())) {
        ContentWire::Text(message) if is_error => {
            return Ok(ToolOutcome::ExecutionFailed {
                message,
                retryable: false,
                details: None,
            });
        }
        ContentWire::Text(text) => {
            return Ok(ToolOutcome::Success {
                value: Value::String(text),
            });
        }
        ContentWire::Blocks(blocks) => blocks,
    };

    charge_blocks(remaining_blocks, blocks.len())?;
    let mut failure_text = Vec::new();
    for block in &blocks {
        let ObjectWire(block): ObjectWire<BlockWire> =
            Deserialize::deserialize(block).map_err(invalid_wire)?;
        match block {
            BlockWire::Text { text, .. } => {
                if is_error {
                    failure_text.push(text);
                }
            }
            BlockWire::Image { source } => {
                decode_media(source.0, MediaKind::Image, None)?;
            }
            _ => {
                return Err(Error::unsupported(
                    "Anthropic Messages tool_result supports text and image blocks",
                ));
            }
        }
    }
    let value = Value::Array(blocks);
    if !is_error {
        return Ok(ToolOutcome::Success { value });
    }
    Ok(ToolOutcome::ExecutionFailed {
        message: failure_text.join("\n"),
        retryable: false,
        details: Some(value),
    })
}

#[derive(Clone, Copy)]
enum MediaKind {
    Image,
    Document,
}

impl MediaKind {
    fn supports(self, media_type: &str) -> bool {
        match self {
            Self::Image => matches!(
                media_type,
                "image/jpeg" | "image/png" | "image/gif" | "image/webp"
            ),
            Self::Document => matches!(media_type, "application/pdf" | "text/plain"),
        }
    }

    fn default_url_type(self) -> &'static str {
        match self {
            Self::Image => "image/*",
            Self::Document => "application/pdf",
        }
    }
}

fn decode_media(
    source: MediaSourceWire,
    kind: MediaKind,
    name: Option<String>,
) -> Result<ContentPart, Error> {
    let mut media = match source {
        MediaSourceWire::Base64 { media_type, data } if kind.supports(&media_type) => {
            MediaPart::bytes(media_type, decode_inline_media(&data)?)
        }
        MediaSourceWire::Url { media_type, url }
            if media_type
                .as_deref()
                .is_none_or(|media_type| kind.supports(media_type)) =>
        {
            if url.chars().any(|ch| ch.is_control() || ch.is_whitespace()) {
                return Err(Error::invalid_input("invalid Anthropic Messages media URL"));
            }
            let invalid_syntax = Cell::new(false);
            let parsed = Url::options()
                .syntax_violation_callback(Some(&|violation| {
                    if violation != SyntaxViolation::EmbeddedCredentials {
                        invalid_syntax.set(true);
                    }
                }))
                .parse(&url)
                .map_err(|source| {
                    Error::invalid_input("invalid Anthropic Messages media URL").with_source(source)
                })?;
            if invalid_syntax.get()
                || !matches!(parsed.scheme(), "http" | "https")
                || parsed.host().is_none()
            {
                return Err(Error::invalid_input(
                    "Anthropic Messages media URL must be an absolute HTTP(S) URL",
                ));
            }
            MediaPart::url(
                media_type.unwrap_or_else(|| kind.default_url_type().into()),
                url,
            )
        }
        MediaSourceWire::Text { media_type, data }
            if matches!(kind, MediaKind::Document)
                && media_type
                    .as_deref()
                    .is_none_or(|media_type| media_type == "text/plain") =>
        {
            return Ok(ContentPart::text(data));
        }
        _ => {
            return Err(Error::unsupported(
                "unsupported Anthropic Messages media source or MIME type",
            ));
        }
    };
    media.name = name;
    Ok(ContentPart::Media(media))
}

fn decode_inline_media(data: &str) -> Result<Vec<u8>, Error> {
    let invalid_size =
        || Error::invalid_input("Anthropic Messages inline media exceeded its byte limit");
    if data.len() > MAX_INLINE_MEDIA_BYTES.div_ceil(3) * 4 {
        return Err(invalid_size());
    }
    let decoded = base64::engine::general_purpose::STANDARD
        .decode(data)
        .map_err(|source| {
            Error::invalid_input("invalid Anthropic Messages base64 media").with_source(source)
        })?;
    if decoded.len() > MAX_INLINE_MEDIA_BYTES {
        return Err(invalid_size());
    }
    if decoded.is_empty() {
        return Err(Error::invalid_input(
            "Anthropic Messages inline media must not be empty",
        ));
    }
    Ok(decoded)
}

fn decode_tool(tool: Map<String, Value>) -> Result<ToolSpec, Error> {
    match tool.get("type") {
        None | Some(Value::Null) => {}
        Some(Value::String(kind)) if kind == "custom" => {}
        Some(Value::String(_)) => {
            return Err(Error::unsupported(
                "Anthropic Messages tool is not a custom function",
            ));
        }
        _ => return Err(Error::invalid_input("invalid Anthropic Messages tool type")),
    }
    let wire: ToolWire = serde_json::from_value(Value::Object(tool)).map_err(invalid_wire)?;
    let callers = wire.allowed_callers.as_deref().unwrap_or_default();
    if callers.iter().any(|caller| caller != "direct") {
        return Err(Error::unsupported(
            "Anthropic Messages custom tools require direct callers",
        ));
    }
    if callers.len() > 1 {
        return Err(Error::invalid_input(
            "Anthropic Messages tool allowed_callers contained a duplicate caller",
        ));
    }
    let tool = ToolSpec::new(
        wire.name,
        wire.description,
        Value::Object(wire.input_schema),
    )
    .map_err(|source| {
        Error::invalid_input("invalid Anthropic Messages custom tool").with_source(source)
    })?;
    if wire.strict.is_some() || !callers.is_empty() {
        return tool
            .with_provider_annotation(&CustomToolConstraints {
                strict: wire.strict,
                direct_only: !callers.is_empty(),
            })
            .map_err(|source| {
                Error::invalid_input("could not retain Anthropic Messages tool constraints")
                    .with_source(source)
            });
    }
    Ok(tool)
}

fn decode_tool_choice(choice: ToolChoiceWire) -> Result<ToolChoice, Error> {
    Ok(match choice.kind {
        ToolChoiceKind::Auto => ToolChoice::Auto,
        ToolChoiceKind::Any => ToolChoice::Required,
        ToolChoiceKind::None => ToolChoice::None,
        ToolChoiceKind::Tool => ToolChoice::Named {
            name: choice.name.ok_or_else(|| {
                Error::invalid_input("Anthropic Messages named tool choice omitted its name")
            })?,
        },
        ToolChoiceKind::Unsupported => {
            return Err(Error::unsupported(
                "unsupported Anthropic Messages tool choice",
            ));
        }
    })
}

fn decode_output_format(format: OutputFormatWire) -> Result<StructuredOutputSpec, Error> {
    match format {
        OutputFormatWire::JsonSchema { schema } => Ok(StructuredOutputSpec {
            name: "response".into(),
            description: None,
            schema: Value::Object(schema),
            strict: true,
        }),
        OutputFormatWire::Unsupported => Err(Error::unsupported(
            "unsupported Anthropic Messages output format",
        )),
    }
}

fn reasoning_effort(
    thinking: Option<ThinkingConfig>,
    effort: Option<OutputEffort>,
) -> Option<ReasoningEffort> {
    if thinking == Some(ThinkingConfig::Disabled) {
        return Some(ReasoningEffort::None);
    }
    match effort {
        Some(OutputEffort::Low) => Some(ReasoningEffort::Low),
        Some(OutputEffort::Medium) => Some(ReasoningEffort::Medium),
        Some(OutputEffort::High) => Some(ReasoningEffort::High),
        Some(OutputEffort::XHigh) => Some(ReasoningEffort::XHigh),
        Some(OutputEffort::Max) => Some(ReasoningEffort::Max),
        None => thinking.map(|_| ReasoningEffort::Medium),
    }
}

fn charge_blocks(remaining: &mut usize, count: usize) -> Result<(), Error> {
    *remaining = remaining.checked_sub(count).ok_or_else(|| {
        Error::invalid_input("Anthropic Messages request exceeded the total content block limit")
    })?;
    Ok(())
}

fn check_json_depth(body: &[u8]) -> Result<(), Error> {
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escaped = false;
    for &byte in body {
        if escaped {
            escaped = false;
        } else if byte == b'"' {
            in_string = !in_string;
        } else if in_string {
            escaped = byte == b'\\';
        } else if matches!(byte, b'{' | b'[') {
            depth += 1;
            if depth > MAX_JSON_DEPTH {
                return Err(Error::invalid_input(
                    "Anthropic Messages request exceeded the JSON nesting limit",
                ));
            }
        } else if matches!(byte, b'}' | b']') {
            depth = depth.saturating_sub(1);
        }
    }
    Ok(())
}

fn invalid_wire(source: serde_json::Error) -> Error {
    Error::invalid_input("invalid Anthropic Messages request JSON").with_source(source)
}
