//! Responses request encoding with strict native-history replay.

use std::{
    collections::{BTreeMap, BTreeSet, HashSet},
    fmt,
};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use siumai_core::{
    ContentAnnotations, ContentPart, DEFAULT_TOOL_INPUT_BYTE_LIMIT, Error, ErrorKind,
    LanguageRequest, Message, MessageRole, ModelId, OpaqueProviderItem, ProviderScope,
    StructuredOutputSpec, ToolChoice, ToolOutcome, ToolResult, ToolResultPart,
};

use crate::{NoPromptCacheAnnotations, PromptCacheAnnotationResolver};

use super::content::{
    ResponsesCacheBreakpoint, ResponsesContentAnnotationResolver, ResponsesContentNodeOptions,
    ResponsesMessagePhase,
};
use super::media::{RequestMediaEncoder, ResponsesMediaDialect};
use super::replay::{
    MAX_NATIVE_RESPONSES_INPUT_BYTES, NativeInputBudget, measure_input_item, validate_replay_item,
};
use super::response::is_client_tool_search_call;
use super::video::ResponsesClientVideoOutput;
use super::wire::{OutputContentPart, OutputItem};
use super::{API_MODE_ID, OPENAI_RESPONSES_OPAQUE_KIND, OPENAI_RESPONSES_PROTOCOL};
use crate::inbound::{AssistantRefusal, FunctionToolStrict};

/// Controls how neutral [`MessageRole::System`] messages are projected into a Responses request.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum SystemMessageMode {
    /// Keep system messages as `role: "system"` items inside `input` (default).
    #[default]
    System,
    /// Hoist system messages into the top-level `instructions` request field.
    Instructions,
    /// Project system messages as `role: "developer"` items inside `input`.
    Developer,
    /// Omit system messages from the encoded Responses request.
    Remove,
}

/// Internal merge key accepted from provider-owned typed options.
pub const TEXT_VERBOSITY_OPTION: &str = "text_verbosity";

/// OpenAI execution paths allowed to invoke one function tool.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[non_exhaustive]
pub enum FunctionToolCaller {
    Direct,
    Programmatic,
}

impl FunctionToolCaller {
    const fn as_str(self) -> &'static str {
        match self {
            Self::Direct => "direct",
            Self::Programmatic => "programmatic",
        }
    }
}

/// Responses-only wire controls for one portable function tool.
#[derive(Debug, Clone, Default)]
pub struct FunctionToolEncodingOptions {
    strict: Option<bool>,
    defer_loading: Option<bool>,
    allowed_callers: BTreeSet<FunctionToolCaller>,
    output_schema: Option<Value>,
    namespace: Option<FunctionToolNamespace>,
}

#[derive(Clone, PartialEq, Eq)]
struct FunctionToolNamespace {
    name: String,
    description: String,
}

impl fmt::Debug for FunctionToolNamespace {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("FunctionToolNamespace")
            .field("name_bytes", &self.name.len())
            .field("description_bytes", &self.description.len())
            .field("data", &"<redacted>")
            .finish()
    }
}

impl FunctionToolEncodingOptions {
    pub fn with_strict(mut self, strict: bool) -> Self {
        self.strict = Some(strict);
        self
    }

    pub fn with_defer_loading(mut self, defer_loading: bool) -> Self {
        self.defer_loading = Some(defer_loading);
        self
    }

    pub fn with_allowed_caller(mut self, caller: FunctionToolCaller) -> Self {
        self.allowed_callers.insert(caller);
        self
    }

    pub fn with_output_schema(mut self, output_schema: Value) -> Self {
        self.output_schema = Some(output_schema);
        self
    }

    pub fn with_namespace(
        mut self,
        name: impl Into<String>,
        description: impl Into<String>,
    ) -> Self {
        self.namespace = Some(FunctionToolNamespace {
            name: name.into(),
            description: description.into(),
        });
        self
    }

    fn validate(&self) -> Result<(), Error> {
        if self
            .output_schema
            .as_ref()
            .is_some_and(|schema| !schema.is_object() && !schema.is_boolean())
        {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "OpenAI function output schema must be a JSON Schema object or boolean",
            ));
        }
        if let Some(namespace) = &self.namespace
            && (namespace.name.is_empty()
                || namespace.name.chars().count() > 512
                || namespace.name.chars().any(char::is_control)
                || namespace.description.chars().count() > 16 * 1024
                || namespace.description.chars().any(char::is_control))
        {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "OpenAI tool namespace exceeded stable string bounds",
            ));
        }
        Ok(())
    }
}

/// Protocol-owned request shaping. Provider crates keep typed user options and
/// translate them into this wire-focused structure after applying precedence.
#[derive(Clone)]
pub struct RequestEncodingOptions {
    stream: Option<bool>,
    background: bool,
    tools_disabled: bool,
    extra: BTreeMap<String, Value>,
    native_tools: Vec<Value>,
    function_tools: BTreeMap<String, FunctionToolEncodingOptions>,
    media_dialect: ResponsesMediaDialect,
    system_message_mode: SystemMessageMode,
}

impl fmt::Debug for RequestEncodingOptions {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("RequestEncodingOptions")
            .field("stream", &self.stream)
            .field("background", &self.background)
            .field("tools_disabled", &self.tools_disabled)
            .field("extra_field_count", &self.extra.len())
            .field("native_tool_count", &self.native_tools.len())
            .field("function_tool_count", &self.function_tools.len())
            .field("media_dialect", &self.media_dialect)
            .field("system_message_mode", &self.system_message_mode)
            .finish()
    }
}

impl RequestEncodingOptions {
    /// Encode an HTTP Responses request with the required `stream` field.
    pub fn new(stream: bool) -> Self {
        Self {
            stream: Some(stream),
            ..Self::default()
        }
    }

    /// Encode a Responses WebSocket `response.create` body.
    ///
    /// The provider-owned WebSocket event wrapper adds `type` and optional
    /// `generate`; the shared Responses body must not contain `stream`.
    pub fn websocket() -> Self {
        Self {
            stream: None,
            ..Self::default()
        }
    }

    pub fn stream(&self) -> Option<bool> {
        self.stream
    }

    /// Encode a provider-native HTTP background request.
    pub const fn background() -> Self {
        Self {
            background: true,
            stream: Some(false),
            tools_disabled: false,
            extra: BTreeMap::new(),
            native_tools: Vec::new(),
            function_tools: BTreeMap::new(),
            media_dialect: ResponsesMediaDialect::native(),
            system_message_mode: SystemMessageMode::System,
        }
    }

    /// Omit configured tools and reject replay that can load or activate tools.
    pub const fn with_tools_disabled(mut self, disabled: bool) -> Self {
        self.tools_disabled = disabled;
        self
    }

    pub fn with_extra(mut self, extra: BTreeMap<String, Value>) -> Self {
        self.extra = extra;
        self
    }

    pub fn with_native_tool(mut self, tool: Value) -> Self {
        self.native_tools.push(tool);
        self
    }

    pub fn with_function_tool_options(
        mut self,
        name: impl Into<String>,
        options: FunctionToolEncodingOptions,
    ) -> Self {
        self.function_tools.insert(name.into(), options);
        self
    }

    pub const fn with_media_dialect(mut self, dialect: ResponsesMediaDialect) -> Self {
        self.media_dialect = dialect;
        self
    }

    /// Configure how neutral [`MessageRole::System`] messages are projected.
    pub const fn with_system_message_mode(mut self, mode: SystemMessageMode) -> Self {
        self.system_message_mode = mode;
        self
    }

    /// Return the configured system-message projection mode.
    pub const fn system_message_mode(&self) -> SystemMessageMode {
        self.system_message_mode
    }
}

impl Default for RequestEncodingOptions {
    fn default() -> Self {
        Self {
            stream: Some(false),
            background: false,
            tools_disabled: false,
            extra: BTreeMap::new(),
            native_tools: Vec::new(),
            function_tools: BTreeMap::new(),
            media_dialect: ResponsesMediaDialect::default(),
            system_message_mode: SystemMessageMode::System,
        }
    }
}

/// Encode a request with only request-wide Responses options.
pub fn encode_request(
    scope: &ProviderScope,
    model: &ModelId,
    request: &LanguageRequest,
    stream: bool,
    extra: &BTreeMap<String, Value>,
) -> Result<Value, Error> {
    encode_request_with_options(
        scope,
        model,
        request,
        &RequestEncodingOptions::new(stream).with_extra(extra.clone()),
    )
}

/// Encode a request while preserving same-protocol opaque history verbatim.
pub fn encode_request_with_options(
    scope: &ProviderScope,
    model: &ModelId,
    request: &LanguageRequest,
    options: &RequestEncodingOptions,
) -> Result<Value, Error> {
    encode_request_with_options_and_resolver(
        scope,
        model,
        request,
        options,
        &NoPromptCacheAnnotations,
    )
}

/// Encode a Responses request after resolving provider-owned content
/// annotations.
pub fn encode_request_with_options_and_resolver(
    scope: &ProviderScope,
    model: &ModelId,
    request: &LanguageRequest,
    options: &RequestEncodingOptions,
    resolver: &dyn PromptCacheAnnotationResolver,
) -> Result<Value, Error> {
    encode_request_with_content_resolver(
        scope,
        model,
        request,
        options,
        &CacheOnlyAnnotations(resolver),
    )
}

struct CacheOnlyAnnotations<'a>(&'a dyn PromptCacheAnnotationResolver);

impl ResponsesContentAnnotationResolver for CacheOnlyAnnotations<'_> {
    fn resolve_content(
        &self,
        annotations: &ContentAnnotations,
    ) -> Result<ResponsesContentNodeOptions, Error> {
        let options = ResponsesContentNodeOptions::default();
        if self.0.resolve_content(annotations)?.explicit_breakpoint() {
            Ok(options.with_cache_breakpoint(ResponsesCacheBreakpoint::Inherit))
        } else {
            Ok(options)
        }
    }
}

/// Encode a Responses request with provider-owned media and prompt-cache annotations.
pub fn encode_request_with_content_resolver(
    scope: &ProviderScope,
    model: &ModelId,
    request: &LanguageRequest,
    options: &RequestEncodingOptions,
    resolver: &dyn ResponsesContentAnnotationResolver,
) -> Result<Value, Error> {
    encode_request_body(scope, model, request, options, resolver, None)
}

/// A provider-validated continuation item inserted before a canonical message (or at the end).
#[doc(hidden)]
pub struct ResponsesInputInsertion<'a> {
    pub before_message: usize,
    pub item: ResponsesContinuationItem<'a>,
}

/// Provider-author seam for ordered, non-portable Responses input.
#[doc(hidden)]
pub enum ResponsesContinuationItem<'a> {
    Output(&'a [OutputItem]),
    ClientVideo(&'a ResponsesClientVideoOutput),
    RenewPersistentReasoning,
}

/// Input entries and the stored turn's lookup-only output for native HTTP continuation.
#[doc(hidden)]
pub struct ResponsesNativeInput<'a> {
    pub insertions: &'a [ResponsesInputInsertion<'a>],
    pub previous_output: &'a [OutputItem],
    pub maximum_bytes: usize,
}

/// Encode canonical messages and verified native continuation entries in a single input array.
/// The caller owns provider scope, model, and continuation-policy validation.
#[doc(hidden)]
pub fn encode_request_with_native_input(
    scope: &ProviderScope,
    model: &ModelId,
    request: &LanguageRequest,
    options: &RequestEncodingOptions,
    resolver: &dyn ResponsesContentAnnotationResolver,
    native: ResponsesNativeInput<'_>,
) -> Result<Value, Error> {
    encode_request_body(scope, model, request, options, resolver, Some(native))
}

fn encode_request_body(
    scope: &ProviderScope,
    model: &ModelId,
    request: &LanguageRequest,
    options: &RequestEncodingOptions,
    resolver: &dyn ResponsesContentAnnotationResolver,
    native: Option<ResponsesNativeInput<'_>>,
) -> Result<Value, Error> {
    request.validate().map_err(|source| {
        Error::new(ErrorKind::InvalidInput, "invalid language request").with_source(source)
    })?;
    if request.generation.seed.is_some() || !request.generation.stop_sequences.is_empty() {
        return Err(Error::new(
            ErrorKind::Unsupported,
            "OpenAI Responses does not encode neutral seed or stop-sequence controls",
        ));
    }
    if request.generation.top_k.is_some()
        || request.generation.presence_penalty.is_some()
        || request.generation.frequency_penalty.is_some()
    {
        return Err(Error::new(
            ErrorKind::Unsupported,
            "OpenAI Responses does not encode neutral top_k or penalty controls",
        ));
    }
    if options.tools_disabled
        && ["conversation", "previous_response_id"]
            .iter()
            .any(|field| {
                options
                    .extra
                    .get(*field)
                    .is_some_and(|value| !value.is_null())
            })
    {
        return Err(Error::unsupported(
            "OpenAI Responses cannot restore server-side history when tools are disabled",
        ));
    }
    let request_extras = options.extra.iter().filter(|(field, _)| {
        !options.tools_disabled
            || !matches!(
                field.as_str(),
                "tools" | "tool_choice" | "parallel_tool_calls" | "max_tool_calls"
            )
    });
    for (key, _) in request_extras.clone() {
        if key != TEXT_VERBOSITY_OPTION && is_protected_option_field(key) {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "OpenAI Responses options attempted to override a protected request field",
            ));
        }
        if key.trim().is_empty() || key.chars().any(char::is_control) {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "OpenAI Responses option name is empty or contains control characters",
            ));
        }
    }
    validate_target_scope(scope)?;
    let mut body = Map::new();
    body.insert("model".to_string(), Value::String(model.to_string()));
    if let Some(stream) = options.stream {
        body.insert("stream".to_string(), Value::Bool(stream));
    }
    if options.background {
        body.insert("background".into(), Value::Bool(true));
    }
    insert_optional_u64(
        &mut body,
        "max_output_tokens",
        request.generation.max_output_tokens,
    );
    insert_optional_f64(&mut body, "temperature", request.generation.temperature)?;
    insert_optional_f64(&mut body, "top_p", request.generation.top_p)?;
    if !options.tools_disabled {
        let tools = encode_tools(request, options)?;
        if !tools.is_empty() {
            body.insert("tools".to_string(), Value::Array(tools));
        }
        if let Some(choice) = &request.tool_choice {
            body.insert("tool_choice".to_string(), encode_tool_choice(choice)?);
        }
    }
    let text_verbosity = options.extra.get(TEXT_VERBOSITY_OPTION);
    if let Some(verbosity) = text_verbosity
        && verbosity.as_str().is_none()
    {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            "OpenAI Responses text verbosity must be a string",
        ));
    }
    if request.structured_output.is_some() || text_verbosity.is_some() {
        let mut text = request
            .structured_output
            .as_ref()
            .map(encode_structured_output)
            .unwrap_or_else(|| Value::Object(Map::new()));
        if let Some(verbosity) = text_verbosity {
            text.as_object_mut()
                .expect("text request encoding always creates an object")
                .insert("verbosity".to_string(), verbosity.clone());
        }
        body.insert("text".to_string(), text);
    }
    for (key, value) in request_extras {
        if key == TEXT_VERBOSITY_OPTION {
            continue;
        }
        if key == "stream_options" && options.stream != Some(true) {
            continue;
        }
        body.insert(key.clone(), value.clone());
    }
    if options.system_message_mode == SystemMessageMode::Instructions
        && let Some(instructions) = hoist_system_instructions(&request.messages, resolver)?
    {
        if body
            .get("instructions")
            .is_some_and(|existing| !existing.is_null())
        {
            return Err(Error::invalid_input(
                "OpenAI Responses instructions option conflicts with hoisted system messages",
            ));
        }
        body.insert("instructions".to_string(), Value::String(instructions));
    }
    if let Some(effort) = request.generation.reasoning {
        let reasoning = body
            .entry("reasoning")
            .or_insert_with(|| Value::Object(Map::new()));
        if reasoning.is_null() {
            *reasoning = Value::Object(Map::new());
        }
        let reasoning = reasoning.as_object_mut().ok_or_else(|| {
            Error::invalid_input("OpenAI Responses reasoning options must be a JSON object")
        })?;
        if reasoning
            .get("effort")
            .is_some_and(|native| !native.is_null() && native.as_str() != Some(effort.as_str()))
        {
            return Err(Error::invalid_input(
                "OpenAI Responses reasoning.effort conflicts with the unified reasoning effort",
            ));
        }
        reasoning.insert("effort".to_string(), Value::from(effort.as_str()));
    }
    let budget = native
        .as_ref()
        .map(|native| {
            let maximum = native.maximum_bytes.min(MAX_NATIVE_RESPONSES_INPUT_BYTES);
            body.insert("input".into(), Value::Array(Vec::new()));
            Ok::<_, Error>(NativeInputBudget::new(
                maximum - measure_input_item(&body, maximum)?,
            ))
        })
        .transpose()?;
    let input = encode_input(
        scope,
        request,
        RequestMediaEncoder::new(options.media_dialect),
        resolver,
        options.system_message_mode,
        native.as_ref(),
        budget,
    )?;
    if options.tools_disabled {
        validate_tools_disabled_input(&input)?;
    }
    body.insert("input".into(), Value::Array(input));
    Ok(Value::Object(body))
}

fn hoist_system_instructions(
    messages: &[Message],
    resolver: &dyn ResponsesContentAnnotationResolver,
) -> Result<Option<String>, Error> {
    let mut sections = Vec::new();
    for message in messages {
        if message.role() != MessageRole::System {
            continue;
        }
        if message
            .annotations()
            .decode::<ResponsesMessagePhase>()
            .map_err(|source| {
                Error::new(
                    ErrorKind::InvalidInput,
                    "OpenAI Responses message phase annotation was invalid",
                )
                .with_source(source)
            })?
            .is_some()
        {
            return Err(Error::invalid_input(
                "OpenAI Responses message phase annotation requires an assistant message",
            ));
        }
        let mut message_text = String::new();
        for part in message.content() {
            let node = resolver.resolve_content(part.annotations())?;
            reject_prompt_cache_breakpoint(node.breakpoint.is_some())?;
            if node.media.is_some() {
                return Err(Error::invalid_input(
                    "OpenAI Responses hoisted instructions cannot carry media intents",
                ));
            }
            match part.content() {
                ContentPart::Text { text } => message_text.push_str(text),
                _ => {
                    return Err(Error::unsupported(
                        "OpenAI Responses instructions mode supports only text system messages",
                    ));
                }
            }
        }
        sections.push(message_text);
    }
    if sections.is_empty() {
        Ok(None)
    } else {
        Ok(Some(sections.join("\n\n")))
    }
}

fn encode_input(
    scope: &ProviderScope,
    request: &LanguageRequest,
    mut media: RequestMediaEncoder,
    resolver: &dyn ResponsesContentAnnotationResolver,
    system_message_mode: SystemMessageMode,
    native: Option<&ResponsesNativeInput<'_>>,
    budget: Option<NativeInputBudget>,
) -> Result<Vec<Value>, Error> {
    let insertions = native.map_or(&[][..], |native| native.insertions);
    let previous_output = native.map_or(&[][..], |native| native.previous_output);
    let call_contexts =
        collect_native_call_contexts(&request.messages, scope, insertions, previous_output)?;
    let mut input = InputItems {
        values: Vec::new(),
        budget,
        identities: NativeItemIdentities::default(),
    };
    let mut insertions = insertions.iter().peekable();
    for (index, message) in request.messages.iter().map(Some).chain([None]).enumerate() {
        while let Some(insertion) = insertions.next_if(|item| item.before_message == index) {
            match insertion.item {
                ResponsesContinuationItem::Output(items) => {
                    for item in items {
                        input.push_native(item, &mut media)?;
                    }
                }
                ResponsesContinuationItem::ClientVideo(output) => {
                    input
                        .identities
                        .record_call("video_read_call_output", output.call_id())?;
                    media.charge_decoded_audio(output.decoded_audio_bytes())?;
                    let budget = input
                        .budget
                        .as_mut()
                        .expect("native input is always bounded");
                    input.values.push(budget.encode_video(output)?);
                }
                ResponsesContinuationItem::RenewPersistentReasoning => {
                    let update = json!({"type": "configuration_update", "reasoning": {"experimental": {"persistent": {"deadline": "24h"}}}});
                    input.push(update)?;
                }
            }
        }
        if let Some(message) = message {
            encode_message(
                message,
                scope,
                &mut media,
                &call_contexts,
                resolver,
                system_message_mode,
                &mut input,
            )?;
        }
    }
    if insertions.next().is_some() {
        return Err(Error::invalid_input(
            "OpenAI native Responses input entries are out of order",
        ));
    }
    Ok(input.values)
}

struct InputItems {
    values: Vec<Value>,
    budget: Option<NativeInputBudget>,
    identities: NativeItemIdentities,
}

impl InputItems {
    fn push(&mut self, value: Value) -> Result<(), Error> {
        if let Some(budget) = &mut self.budget {
            budget.charge(&value)?;
        }
        self.values.push(value);
        Ok(())
    }

    fn push_native(
        &mut self,
        item: &OutputItem,
        media: &mut RequestMediaEncoder,
    ) -> Result<(), Error> {
        self.identities.record(item)?;
        validate_replay_item(item)?;
        if let Some(budget) = &mut self.budget {
            budget.charge(item)?;
        }
        if let Some(video) = item.video_item() {
            media.charge_decoded_audio(video.replay_audio_bytes()?)?;
        }
        self.values.push(encode_output_item(item)?);
        Ok(())
    }
}

#[derive(Default)]
struct NativeItemIdentities {
    items: HashSet<String>,
    calls: HashSet<(String, String)>,
}

impl NativeItemIdentities {
    fn record(&mut self, item: &OutputItem) -> Result<(), Error> {
        if let Some(id) = item.id()
            && !self.items.insert(id.to_owned())
        {
            return Err(duplicate_native_identity());
        }
        if let Some(id) = item.call_id() {
            let kind = match item.kind() {
                "video_metadata_call" => "video_read_call",
                "video_metadata_call_output" => "video_read_call_output",
                kind => kind,
            };
            self.record_call(kind, id)?;
        }
        Ok(())
    }

    fn record_call(&mut self, kind: &str, id: &str) -> Result<(), Error> {
        if !self.calls.insert((kind.to_owned(), id.to_owned())) {
            return Err(duplicate_native_identity());
        }
        Ok(())
    }
}

fn duplicate_native_identity() -> Error {
    Error::invalid_input("OpenAI inline history contains duplicate native item or call identities")
}

fn encode_tools(
    request: &LanguageRequest,
    options: &RequestEncodingOptions,
) -> Result<Vec<Value>, Error> {
    if !options.function_tools.is_empty() {
        let declared: HashSet<&str> = request.tools.iter().map(|tool| tool.name()).collect();
        for (name, tool_options) in &options.function_tools {
            if !declared.contains(name.as_str()) {
                return Err(Error::new(
                    ErrorKind::InvalidInput,
                    "OpenAI function-tool options referenced a tool absent from the language request",
                ));
            }
            tool_options.validate()?;
        }
    }
    let mut tools = Vec::new();
    let mut namespace_indexes = BTreeMap::<String, (String, usize)>::new();
    for tool in &request.tools {
        let name = tool.name();
        let tool_options = options.function_tools.get(name);
        let mut object = Map::new();
        object.insert("type".to_string(), Value::String("function".to_string()));
        object.insert("name".to_string(), Value::String(name.to_string()));
        if let Some(description) = tool.description() {
            object.insert(
                "description".to_string(),
                Value::String(description.to_string()),
            );
        }
        object.insert("parameters".to_string(), tool.input_schema().clone());
        let annotated_strict = tool
            .annotations()
            .decode::<FunctionToolStrict>()
            .map_err(|source| {
                Error::new(
                    ErrorKind::InvalidInput,
                    "OpenAI function strictness annotation was invalid",
                )
                .with_source(source)
            })?
            .map(|annotation| annotation.strict);
        if let Some(strict) = tool_options
            .and_then(|options| options.strict)
            .or(annotated_strict)
            .or(tool.strict())
        {
            object.insert("strict".to_string(), Value::Bool(strict));
        }
        if let Some(tool_options) = tool_options {
            if let Some(defer_loading) = tool_options.defer_loading {
                object.insert("defer_loading".to_string(), Value::Bool(defer_loading));
            }
            if !tool_options.allowed_callers.is_empty() {
                object.insert(
                    "allowed_callers".to_string(),
                    Value::Array(
                        tool_options
                            .allowed_callers
                            .iter()
                            .map(|caller| Value::String(caller.as_str().to_string()))
                            .collect(),
                    ),
                );
            }
            if let Some(output_schema) = &tool_options.output_schema {
                object.insert("output_schema".to_string(), output_schema.clone());
            }
        }

        let function = Value::Object(object);
        let Some(namespace) = tool_options.and_then(|options| options.namespace.as_ref()) else {
            tools.push(function);
            continue;
        };

        if let Some((description, index)) = namespace_indexes.get(&namespace.name) {
            if description != &namespace.description {
                return Err(Error::new(
                    ErrorKind::InvalidInput,
                    "OpenAI function tools used conflicting namespace descriptions",
                ));
            }
            tools
                .get_mut(*index)
                .and_then(Value::as_object_mut)
                .and_then(|namespace| namespace.get_mut("tools"))
                .and_then(Value::as_array_mut)
                .expect("namespace request entries are created with a tools array")
                .push(function);
            continue;
        }

        let index = tools.len();
        tools.push(json!({
            "type": "namespace",
            "name": namespace.name.clone(),
            "description": namespace.description.clone(),
            "tools": [function],
        }));
        namespace_indexes.insert(
            namespace.name.clone(),
            (namespace.description.clone(), index),
        );
    }
    for tool in &options.native_tools {
        if !tool.is_object() || tool.get("type").and_then(Value::as_str).is_none() {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "OpenAI native tool must be a JSON object with a string `type`",
            ));
        }
        tools.push(tool.clone());
    }
    Ok(tools)
}

/// Fields owned by the neutral request encoder and unavailable to raw or typed
/// request-wide option maps.
pub fn is_protected_option_field(field: &str) -> bool {
    matches!(
        field,
        "model"
            | "input"
            | "stream"
            | "background"
            | "type"
            | "generate"
            | "max_output_tokens"
            | "temperature"
            | "top_p"
            | "stop"
            | "seed"
            | "tools"
            | "tool_choice"
            | "text"
    )
}

/// Check the final wire input for history that can load or activate tools.
#[doc(hidden)]
pub fn validate_tools_disabled_input(input: &[Value]) -> Result<(), Error> {
    for item in input {
        let message = match item.get("type").and_then(Value::as_str) {
            Some("additional_tools") => {
                "cannot replay additional_tools items when tools are disabled"
            }
            Some("tool_search_output") => {
                "cannot replay tool_search_output items when tools are disabled"
            }
            Some("mcp_list_tools") => "cannot replay mcp_list_tools items when tools are disabled",
            Some("item_reference") => "cannot replay item_reference items when tools are disabled",
            Some("mcp_approval_response")
                if item.get("approve").and_then(Value::as_bool) == Some(true) =>
            {
                "cannot approve an MCP tool call when tools are disabled"
            }
            _ => continue,
        };
        return Err(Error::unsupported(message));
    }
    Ok(())
}

#[derive(Debug, Clone)]
struct NativeCallContext {
    kind: NativeCallKind,
    caller: Option<Value>,
}

#[derive(Debug, Clone, Copy)]
enum NativeCallKind {
    Function,
    Custom,
    ToolSearch,
}

fn collect_native_call_contexts(
    messages: &[Message],
    scope: &ProviderScope,
    insertions: &[ResponsesInputInsertion<'_>],
    previous_output: &[OutputItem],
) -> Result<BTreeMap<String, NativeCallContext>, Error> {
    let mut contexts = BTreeMap::new();
    for item in previous_output {
        collect_call_context(&mut contexts, item)?;
    }
    for message in messages {
        for part in message.content() {
            let ContentPart::ProviderOpaque(opaque) = part.content() else {
                continue;
            };
            let item = replayable_item(opaque, scope)?;
            collect_call_context(&mut contexts, &item)?;
        }
    }
    for insertion in insertions {
        if let ResponsesContinuationItem::Output(items) = insertion.item {
            for item in items {
                collect_call_context(&mut contexts, item)?;
            }
        }
    }
    Ok(contexts)
}

fn collect_call_context(
    contexts: &mut BTreeMap<String, NativeCallContext>,
    item: &OutputItem,
) -> Result<(), Error> {
    let (call_id, kind, caller) = match item {
        OutputItem::FunctionCall(call) => (
            call.call_id.as_str(),
            NativeCallKind::Function,
            call.caller
                .as_ref()
                .map(|caller| serde_json::to_value(caller).unwrap_or(Value::Null)),
        ),
        OutputItem::CustomToolCall(call) => (
            call.call_id.as_str(),
            NativeCallKind::Custom,
            call.caller
                .as_ref()
                .map(|caller| serde_json::to_value(caller).unwrap_or(Value::Null)),
        ),
        OutputItem::ProviderTool(tool) if is_client_tool_search_call(item) => {
            let Some(call_id) = tool.call_id() else {
                return Ok(());
            };
            (call_id, NativeCallKind::ToolSearch, tool.caller().cloned())
        }
        _ => return Ok(()),
    };
    let context = NativeCallContext { kind, caller };
    if contexts.insert(call_id.to_owned(), context).is_some() {
        return Err(duplicate_native_identity());
    }
    Ok(())
}

fn encode_output_item(item: &OutputItem) -> Result<Value, Error> {
    item.to_value().map_err(|source| {
        Error::new(
            ErrorKind::Protocol,
            "failed to replay a native OpenAI Responses item",
        )
        .with_source(source)
    })
}

fn encode_message(
    message: &Message,
    scope: &ProviderScope,
    media: &mut RequestMediaEncoder,
    call_contexts: &BTreeMap<String, NativeCallContext>,
    resolver: &dyn ResponsesContentAnnotationResolver,
    system_message_mode: SystemMessageMode,
    input: &mut InputItems,
) -> Result<(), Error> {
    if message.role() == MessageRole::System
        && matches!(
            system_message_mode,
            SystemMessageMode::Instructions | SystemMessageMode::Remove
        )
    {
        return Ok(());
    }
    let effective_role = if message.role() == MessageRole::System
        && system_message_mode == SystemMessageMode::Developer
    {
        MessageRole::Developer
    } else {
        message.role()
    };
    let message_phase = message
        .annotations()
        .decode::<ResponsesMessagePhase>()
        .map_err(|source| {
            Error::new(
                ErrorKind::InvalidInput,
                "OpenAI Responses message phase annotation was invalid",
            )
            .with_source(source)
        })?;
    if let Some(ref phase) = message_phase {
        if effective_role != MessageRole::Assistant {
            return Err(Error::invalid_input(
                "OpenAI Responses message phase annotation requires an assistant message",
            ));
        }
        phase.validate()?;
    }
    let phase_str = message_phase.as_ref().map(ResponsesMessagePhase::as_str);

    let native_items = message
        .content()
        .iter()
        .filter_map(|part| match part.content() {
            ContentPart::ProviderOpaque(opaque) => Some(replayable_item(opaque, scope)),
            _ => None,
        })
        .collect::<Result<Vec<_>, _>>()?;
    let suppression = NativeProjectionSuppression::from_message(message, &native_items)?;

    for item in native_items {
        input.push_native(&item, media)?;
    }

    let message_role = effective_role;
    let mut message_content = MessageContent::default();
    for (content_index, part) in message.content().iter().enumerate() {
        let node = resolver.resolve_content(part.annotations())?;
        let explicit_cache = node.breakpoint.is_some();
        let refusal = part
            .annotations()
            .decode::<AssistantRefusal>()
            .map_err(|source| {
                Error::new(
                    ErrorKind::InvalidInput,
                    "OpenAI assistant refusal annotation was invalid",
                )
                .with_source(source)
            })?
            .is_some();
        if refusal
            && (message_role != MessageRole::Assistant
                || !matches!(part.content(), ContentPart::Text { .. }))
        {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "OpenAI refusal annotation requires assistant text",
            ));
        }
        if suppression.message && node.media.is_some() {
            return Err(Error::invalid_input(
                "OpenAI Responses media intent cannot replace a native replay item",
            ));
        }
        if !suppression.message
            && let Some(mut block) = media.encode(
                part.content(),
                node.media.as_ref(),
                message_role,
                scope,
                message_content.remaining(input)?,
            )?
        {
            apply_cache_breakpoint(&mut block, node.breakpoint)?;
            message_content.push(block, input)?;
            continue;
        }
        match part.content() {
            ContentPart::Text { text } if refusal && !suppression.message => {
                reject_prompt_cache_breakpoint(explicit_cache)?;
                message_content.push(json!({"type": "refusal", "refusal": text}), input)?;
            }
            ContentPart::Text { text } if !suppression.message => {
                let mut block = match message_role {
                    MessageRole::Assistant => json!({"type": "output_text", "text": text}),
                    MessageRole::System
                    | MessageRole::Developer
                    | MessageRole::User
                    | MessageRole::Tool => json!({"type": "input_text", "text": text}),
                    _ => {
                        return Err(Error::new(
                            ErrorKind::Unsupported,
                            "OpenAI Responses cannot encode this message role",
                        ));
                    }
                };
                apply_cache_breakpoint(&mut block, node.breakpoint)?;
                message_content.push(block, input)?;
            }
            ContentPart::Text { .. } if suppression.message => {
                reject_prompt_cache_breakpoint(explicit_cache)?;
            }
            ContentPart::Reasoning { .. } if suppression.reasoning => {
                reject_prompt_cache_breakpoint(explicit_cache)?;
            }
            ContentPart::Reasoning { .. } => {
                reject_prompt_cache_breakpoint(explicit_cache)?;
                return Err(Error::new(
                    ErrorKind::InvalidInput,
                    "reasoning history requires its native OpenAI Responses item",
                ));
            }
            ContentPart::Media(_) if suppression.message => {
                reject_prompt_cache_breakpoint(explicit_cache)?;
            }
            ContentPart::Citation(_) | ContentPart::Refusal { .. } if suppression.message => {
                reject_prompt_cache_breakpoint(explicit_cache)?;
            }
            ContentPart::Citation(_) | ContentPart::Refusal { .. } => {
                reject_prompt_cache_breakpoint(explicit_cache)?;
                return Err(Error::new(
                    ErrorKind::InvalidInput,
                    "response-only content requires its native OpenAI Responses message item",
                ));
            }
            ContentPart::ToolCall(_) if suppression.tool_calls.contains(&content_index) => {
                reject_prompt_cache_breakpoint(explicit_cache)?;
            }
            ContentPart::ToolCall(call) => {
                reject_prompt_cache_breakpoint(explicit_cache)?;
                message_content.flush(input, message_role, phase_str)?;
                input.push(json!({
                    "type": "function_call",
                    "call_id": call.id(),
                    "name": call.name(),
                    "arguments": serde_json::to_string(call.arguments()).map_err(|source| {
                        Error::new(ErrorKind::InvalidInput, "failed to encode tool arguments")
                            .with_source(source)
                    })?,
                }))?;
            }
            ContentPart::ToolResult(result) => {
                reject_prompt_cache_breakpoint(explicit_cache)?;
                let remaining = message_content.remaining(input)?;
                input.push(encode_tool_result(result, call_contexts, media, remaining)?)?;
            }
            ContentPart::ProviderOpaque(_) => {
                reject_prompt_cache_breakpoint(explicit_cache)?;
            }
            _ => {
                reject_prompt_cache_breakpoint(explicit_cache)?;
                return Err(Error::new(
                    ErrorKind::Unsupported,
                    "OpenAI Responses cannot encode this neutral content part",
                ));
            }
        }
    }

    message_content.flush(input, message_role, phase_str)
}

#[derive(Default)]
struct MessageContent {
    blocks: Vec<Value>,
    bytes: usize,
}

impl MessageContent {
    fn remaining(&self, input: &InputItems) -> Result<Option<usize>, Error> {
        input
            .budget
            .as_ref()
            .map(|budget| {
                Ok(budget
                    .next_limit()?
                    .saturating_sub(self.bytes + usize::from(!self.blocks.is_empty())))
            })
            .transpose()
    }

    fn push(&mut self, block: Value, input: &InputItems) -> Result<(), Error> {
        if let Some(remaining) = self.remaining(input)? {
            self.bytes +=
                measure_input_item(&block, remaining)? + usize::from(!self.blocks.is_empty());
        }
        self.blocks.push(block);
        Ok(())
    }

    fn flush(
        &mut self,
        input: &mut InputItems,
        role: MessageRole,
        phase: Option<&str>,
    ) -> Result<(), Error> {
        if !self.blocks.is_empty() {
            let mut object = Map::from_iter([
                ("role".to_string(), Value::from(encode_role(role)?)),
                (
                    "content".to_string(),
                    Value::Array(std::mem::take(&mut self.blocks)),
                ),
            ]);
            if let Some(phase) = phase {
                object.insert("phase".to_string(), Value::String(phase.to_string()));
            }
            input.push(Value::Object(object))?;
            self.bytes = 0;
        }
        Ok(())
    }
}

fn replayable_item(
    opaque: &OpaqueProviderItem,
    scope: &ProviderScope,
) -> Result<OutputItem, Error> {
    let provenance = opaque.provenance();
    if !provenance.matches_replay_target(scope) {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            "foreign replay-domain history requires explicit projection before OpenAI Responses encoding",
        ));
    }
    if opaque.kind() != OPENAI_RESPONSES_OPAQUE_KIND {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            "OpenAI Responses history contained a native item that cannot be replayed",
        ));
    }
    serde_json::from_value::<OutputItem>(opaque.data().clone()).map_err(|source| {
        Error::new(
            ErrorKind::Protocol,
            "stored OpenAI Responses history item is malformed",
        )
        .with_source(source)
    })
}

fn validate_target_scope(scope: &ProviderScope) -> Result<(), Error> {
    if scope
        .protocol()
        .is_some_and(|protocol| protocol.as_str() != OPENAI_RESPONSES_PROTOCOL)
        || scope
            .api_mode()
            .is_some_and(|api_mode| api_mode.as_str() != API_MODE_ID)
    {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            "OpenAI Responses encoder received a scope for another protocol or API mode",
        ));
    }
    Ok(())
}

#[derive(Default)]
struct NativeProjectionSuppression {
    message: bool,
    reasoning: bool,
    tool_calls: BTreeSet<usize>,
}

impl NativeProjectionSuppression {
    fn from_message(message: &Message, items: &[OutputItem]) -> Result<Self, Error> {
        Ok(Self {
            message: validate_native_message_projection(message, items)?,
            reasoning: validate_native_reasoning_projection(message, items)?,
            tool_calls: matched_native_tool_call_indices(message, items)?,
        })
    }
}

fn validate_native_message_projection(
    message: &Message,
    items: &[OutputItem],
) -> Result<bool, Error> {
    let native_messages = items
        .iter()
        .filter_map(|item| match item {
            OutputItem::Message(message) => Some(message),
            _ => None,
        })
        .collect::<Vec<_>>();
    if native_messages.is_empty() {
        return Ok(false);
    }

    let expected_role = encode_role(message.role())?;
    if native_messages
        .iter()
        .any(|message| message.role != expected_role)
    {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            "portable OpenAI Responses message role disagreed with its native replay item",
        ));
    }

    let native_projection = native_messages
        .iter()
        .flat_map(|message| message.content.iter())
        .filter_map(|part| match part {
            OutputContentPart::Text(text) => Some(ContentPart::Text {
                text: text.text.clone(),
            }),
            OutputContentPart::Refusal(_) | OutputContentPart::Unknown(_) => None,
        })
        .collect::<Vec<_>>();
    let portable_projection = message
        .content()
        .iter()
        .filter_map(|part| match part.content() {
            ContentPart::Text { .. } | ContentPart::Media(_) => Some(part.content().clone()),
            _ => None,
        })
        .collect::<Vec<_>>();
    if !portable_projection.is_empty() && portable_projection != native_projection {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            "portable OpenAI Responses message content disagreed with its native replay item",
        ));
    }
    Ok(true)
}

fn validate_native_reasoning_projection(
    message: &Message,
    items: &[OutputItem],
) -> Result<bool, Error> {
    let native_reasoning = items
        .iter()
        .filter_map(|item| match item {
            OutputItem::Reasoning(reasoning) => Some(reasoning),
            _ => None,
        })
        .collect::<Vec<_>>();
    if native_reasoning.is_empty() {
        return Ok(false);
    }

    let native_projection = native_reasoning
        .iter()
        .flat_map(|reasoning| reasoning.summary.iter().chain(reasoning.content.iter()))
        .map(|part| part.text.as_str())
        .collect::<Vec<_>>();
    let portable_projection = message
        .content()
        .iter()
        .filter_map(|part| match part.content() {
            ContentPart::Reasoning { text } => Some(text.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>();
    if !portable_projection.is_empty() && portable_projection != native_projection {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            "portable OpenAI Responses reasoning disagreed with its native replay item",
        ));
    }
    Ok(true)
}

fn matched_native_tool_call_indices(
    message: &Message,
    items: &[OutputItem],
) -> Result<BTreeSet<usize>, Error> {
    let mut matched = BTreeSet::new();
    let mut portable_call_counts = BTreeMap::new();
    for part in message.content() {
        if let ContentPart::ToolCall(call) = part.content() {
            *portable_call_counts.entry(call.id()).or_insert(0usize) += 1;
        }
    }
    for (content_index, part) in message.content().iter().enumerate() {
        let ContentPart::ToolCall(portable) = part.content() else {
            continue;
        };
        let native = items
            .iter()
            .filter(|item| match item {
                OutputItem::FunctionCall(call) => call.call_id == portable.id(),
                OutputItem::CustomToolCall(call) => call.call_id == portable.id(),
                OutputItem::Program(program) => program.call_id == portable.id(),
                OutputItem::ProviderTool(tool) if is_client_tool_search_call(item) => {
                    tool.call_id() == Some(portable.id())
                }
                _ => false,
            })
            .collect::<Vec<_>>();
        if native.is_empty() {
            continue;
        }
        if native.len() != 1
            || portable_call_counts
                .get(portable.id())
                .copied()
                .unwrap_or_default()
                != 1
        {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "native and portable OpenAI tool calls could not be paired one-to-one",
            ));
        }

        match native[0] {
            OutputItem::FunctionCall(native) => {
                if native.arguments.len() > DEFAULT_TOOL_INPUT_BYTE_LIMIT {
                    return Err(Error::new(
                        ErrorKind::InvalidInput,
                        "native OpenAI function call arguments exceeded the semantic tool-input limit",
                    ));
                }
                let native_arguments =
                    serde_json::from_str::<Value>(&native.arguments).map_err(|source| {
                        Error::new(
                            ErrorKind::InvalidInput,
                            "native OpenAI function call arguments were not valid JSON",
                        )
                        .with_source(source)
                    })?;
                if native.name.as_str() != portable.name()
                    || &native_arguments != portable.arguments()
                {
                    return Err(Error::new(
                        ErrorKind::InvalidInput,
                        "portable OpenAI function call disagreed with its native replay item",
                    ));
                }
            }
            OutputItem::CustomToolCall(native) => {
                if native.input.len() > DEFAULT_TOOL_INPUT_BYTE_LIMIT {
                    return Err(Error::new(
                        ErrorKind::InvalidInput,
                        "native OpenAI custom tool call input exceeded the semantic tool-input limit",
                    ));
                }
                if native.name.as_str() != portable.name()
                    || portable.arguments().as_str() != Some(native.input.as_str())
                {
                    return Err(Error::new(
                        ErrorKind::InvalidInput,
                        "a local OpenAI tool call collided with provider-owned native tool activity",
                    ));
                }
            }
            OutputItem::ProviderTool(tool) if is_client_tool_search_call(native[0]) => {
                let expected_args = super::response::client_tool_search_arguments(tool)?;
                if portable.name() != "tool_search" || &expected_args != portable.arguments() {
                    return Err(Error::new(
                        ErrorKind::InvalidInput,
                        "portable OpenAI tool_search call disagreed with its native replay item",
                    ));
                }
            }
            _ => {
                return Err(Error::new(
                    ErrorKind::InvalidInput,
                    "a local OpenAI tool call collided with provider-owned native tool activity",
                ));
            }
        }
        matched.insert(content_index);
    }
    Ok(matched)
}

fn encode_tool_result(
    result: &ToolResult,
    contexts: &BTreeMap<String, NativeCallContext>,
    media: &RequestMediaEncoder,
    remaining_bytes: Option<usize>,
) -> Result<Value, Error> {
    let context = contexts.get(&result.call_id);
    if matches!(
        context.map(|context| context.kind),
        Some(NativeCallKind::ToolSearch)
    ) {
        let mut item = Map::new();
        item.insert(
            "type".to_string(),
            Value::String("tool_search_output".to_string()),
        );
        item.insert("call_id".to_string(), Value::String(result.call_id.clone()));
        item.insert("execution".to_string(), Value::String("client".to_string()));
        match &result.outcome {
            ToolOutcome::Success {
                value: Value::Array(tools),
            } => {
                item.insert("tools".to_string(), Value::Array(tools.clone()));
            }
            ToolOutcome::Success {
                value: Value::Object(map),
            } if map.contains_key("tools") => {
                if !map.get("tools").is_some_and(Value::is_array) {
                    return Err(Error::invalid_input(
                        "OpenAI tool_search_output tools field must be a JSON array",
                    ));
                }
                for (k, v) in map {
                    if !matches!(k.as_str(), "type" | "call_id" | "execution") {
                        item.insert(k.clone(), v.clone());
                    }
                }
            }
            outcome => {
                item.insert(
                    "output".to_string(),
                    Value::String(serde_json::to_string(outcome).map_err(|source| {
                        Error::new(ErrorKind::InvalidInput, "failed to encode tool outcome")
                            .with_source(source)
                    })?),
                );
            }
        }
        return Ok(Value::Object(item));
    }

    let output = match &result.outcome {
        ToolOutcome::Success { value } => Value::String(match value {
            Value::String(value) => value.clone(),
            value => serde_json::to_string(value).map_err(|source| {
                Error::new(ErrorKind::InvalidInput, "failed to encode tool result")
                    .with_source(source)
            })?,
        }),
        ToolOutcome::Parts { parts } => {
            let mut items = Vec::with_capacity(parts.len());
            for part in parts {
                match part {
                    ToolResultPart::Text { text } => {
                        items.push(json!({ "type": "input_text", "text": text }));
                    }
                    ToolResultPart::Json { value } => {
                        items.push(json!({
                            "type": "input_text",
                            "text": serde_json::to_string(value).map_err(|source| {
                                Error::new(
                                    ErrorKind::InvalidInput,
                                    "failed to encode JSON tool result part",
                                )
                                .with_source(source)
                            })?,
                        }));
                    }
                    ToolResultPart::Media(media_part) => {
                        items.push(media.encode_tool_output_media(media_part, remaining_bytes)?);
                    }
                    _ => {
                        return Err(Error::new(
                            ErrorKind::Unsupported,
                            "OpenAI Responses does not support this tool result part",
                        ));
                    }
                }
            }
            Value::Array(items)
        }
        outcome => Value::String(serde_json::to_string(outcome).map_err(|source| {
            Error::new(ErrorKind::InvalidInput, "failed to encode tool outcome").with_source(source)
        })?),
    };
    let kind = match context.map(|context| context.kind) {
        Some(NativeCallKind::Custom) => "custom_tool_call_output",
        Some(NativeCallKind::Function) | Some(NativeCallKind::ToolSearch) | None => {
            "function_call_output"
        }
    };
    let mut item = Map::new();
    item.insert("type".to_string(), Value::String(kind.to_string()));
    item.insert("call_id".to_string(), Value::String(result.call_id.clone()));
    item.insert("output".to_string(), output);
    if let Some(context) = context
        && matches!(context.kind, NativeCallKind::Function)
        && let Some(caller) = &context.caller
    {
        item.insert("caller".to_string(), caller.clone());
    }
    Ok(Value::Object(item))
}

fn apply_cache_breakpoint(
    block: &mut Value,
    breakpoint: Option<ResponsesCacheBreakpoint>,
) -> Result<(), Error> {
    let Some(breakpoint) = breakpoint else {
        return Ok(());
    };
    let object = block.as_object_mut().ok_or_else(|| {
        Error::new(
            ErrorKind::Internal,
            "OpenAI input block encoder produced a non-object",
        )
    })?;
    object.insert("prompt_cache_breakpoint".to_string(), breakpoint.wire());
    Ok(())
}

fn reject_prompt_cache_breakpoint(enabled: bool) -> Result<(), Error> {
    if enabled {
        return Err(Error::new(
            ErrorKind::InvalidInput,
            "OpenAI prompt-cache breakpoint targeted a non-encodable content node",
        ));
    }
    Ok(())
}

fn encode_role(role: MessageRole) -> Result<&'static str, Error> {
    match role {
        MessageRole::System => Ok("system"),
        MessageRole::Developer => Ok("developer"),
        MessageRole::User => Ok("user"),
        MessageRole::Assistant => Ok("assistant"),
        MessageRole::Tool => Ok("tool"),
        _ => Err(Error::new(
            ErrorKind::Unsupported,
            "OpenAI Responses cannot encode this message role",
        )),
    }
}

fn encode_tool_choice(choice: &ToolChoice) -> Result<Value, Error> {
    match choice {
        ToolChoice::Auto => Ok(Value::String("auto".to_string())),
        ToolChoice::None => Ok(Value::String("none".to_string())),
        ToolChoice::Required => Ok(Value::String("required".to_string())),
        ToolChoice::Named { name } => Ok(json!({"type": "function", "name": name})),
        _ => Err(Error::new(
            ErrorKind::Unsupported,
            "OpenAI Responses cannot encode this tool choice",
        )),
    }
}

fn encode_structured_output(output: &StructuredOutputSpec) -> Value {
    json!({
        "format": {
            "type": "json_schema",
            "name": output.name,
            "description": output.description,
            "schema": output.schema,
            "strict": output.strict,
        }
    })
}

fn insert_optional_u64(object: &mut Map<String, Value>, key: &str, value: Option<u64>) {
    if let Some(value) = value {
        object.insert(key.to_string(), Value::from(value));
    }
}

fn insert_optional_f64(
    object: &mut Map<String, Value>,
    key: &str,
    value: Option<f64>,
) -> Result<(), Error> {
    if let Some(value) = value {
        let number = serde_json::Number::from_f64(value).ok_or_else(|| {
            Error::new(
                ErrorKind::InvalidInput,
                "OpenAI numeric request option must be finite",
            )
        })?;
        object.insert(key.to_string(), Value::Number(number));
    }
    Ok(())
}

#[cfg(test)]
mod debug_tests {
    use super::*;

    #[test]
    fn request_options_debug_redacts_raw_provider_values() {
        let options = RequestEncodingOptions::new(false)
            .with_extra(BTreeMap::from([(
                "prompt_cache_options".to_string(),
                json!({"authorization_token": "responses-extra-canary"}),
            )]))
            .with_native_tool(json!({
                "type": "mcp",
                "headers": {"Authorization": "responses-tool-canary"}
            }));

        let debug = format!("{options:?}");
        assert!(debug.contains("extra_field_count: 1"));
        assert!(debug.contains("native_tool_count: 1"));
        assert!(!debug.contains("responses-extra-canary"));
        assert!(!debug.contains("responses-tool-canary"));
        assert!(!debug.contains("Authorization"));
    }
}

#[cfg(test)]
mod audio_budget_tests {
    use base64::{Engine as _, engine::general_purpose::STANDARD};
    use siumai_core::MediaPart;

    use super::super::media::MAX_DECODED_AUDIO_BYTES;
    use super::super::tests::{extensible_wave, scope};
    use super::super::video::{
        ResponsesVideoAudio, ResponsesVideoItem, ResponsesVideoMedia, ResponsesVideoResult,
    };
    use super::*;

    #[test]
    fn direct_audio_shares_its_decoded_budget_with_new_and_replayed_video_outputs() {
        let call: OutputItem = serde_json::from_value(
            json!({"type": "video_read_call", "id": "vr_1", "call_id": "read_1",
            "status": "completed", "execution": "client", "video_id": "test-video",
            "start_seconds": 0.0, "end_seconds": 1.0, "modalities": ["audio"]}),
        )
        .unwrap();
        let Some(ResponsesVideoItem::ReadCall(read)) = call.video_item() else {
            panic!("client read call expected");
        };
        let audio_url = STANDARD.encode(extensible_wave(100, 8_000, false));
        let video = ResponsesClientVideoOutput::read(
            read,
            ResponsesVideoResult::Data(ResponsesVideoMedia::default().with_audio(
                ResponsesVideoAudio::new(0.0, format!("data:audio/wav;base64,{audio_url}")),
            )),
        )
        .unwrap();
        let (mut output, _) = video.encode(4096).unwrap();
        output["id"] = json!("vro_1");
        let history = [call, serde_json::from_value(output).unwrap()];

        let direct = ContentPart::Media(MediaPart::bytes(
            "audio/wav",
            extensible_wave(1, 8_000, false),
        ));
        let request = LanguageRequest::new(vec![Message::new(MessageRole::User, [direct])]);
        for (before_message, item) in [
            (1, ResponsesContinuationItem::ClientVideo(&video)),
            (0, ResponsesContinuationItem::Output(&history)),
        ] {
            let insertions = [ResponsesInputInsertion {
                before_message,
                item,
            }];
            let native = ResponsesNativeInput {
                insertions: &insertions,
                previous_output: &[],
                maximum_bytes: 8192,
            };
            let encode = |decoded| {
                let mut media = RequestMediaEncoder::new(
                    ResponsesMediaDialect::native().with_audio_input(true),
                );
                media.charge_decoded_audio(decoded).unwrap();
                encode_input(
                    &scope(),
                    &request,
                    media,
                    &CacheOnlyAnnotations(&NoPromptCacheAnnotations),
                    SystemMessageMode::System,
                    Some(&native),
                    Some(NativeInputBudget::new(8192)),
                )
            };
            let remaining = MAX_DECODED_AUDIO_BYTES - 202;
            assert!(encode(remaining).is_ok());
            assert!(
                encode(remaining + 1)
                    .unwrap_err()
                    .message()
                    .contains("64 MiB")
            );
        }
    }
}
