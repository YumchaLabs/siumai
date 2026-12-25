use std::sync::Arc;

use async_trait::async_trait;
use serde_json::Value;
use siumai_compat_core::openai_compatible::extension::v2::{execute_direct, execute_sse};
use siumai_core::stream::established_stream;
use siumai_core::{
    CallOptions, Error, ErrorKind, LanguageModel, LanguageRequest, LanguageResponse,
    LanguageStream, Model, ModelDescriptor, ModelFamily, ModelId, ModelOperation,
    ProviderOptionError, ProviderScope,
};
use siumai_protocol_openai::chat_completions::{
    CHAT_COMPLETIONS_TARGET, ChatCompletionsDialect, ChatCompletionsStreamDecoder,
    ChatRequestEncodingOptions, MaxOutputTokensField,
    encode_request_with_options_and_resolver as encode_chat_request_with_options,
};
use siumai_protocol_openai::responses::{
    RequestEncodingOptions, ResponsesMediaDialect, ResponsesNativeInput,
    encode_request_with_content_resolver, encode_request_with_native_input,
};

use super::annotations::{OpenAiAnnotationResolver, OpenAiContentOptions};
use super::catalog::{GPT_6_2_ASTRA, GPT_6_2_SOL};
use super::language_execution::{
    BackgroundDirectDecoder, ChatDirectDecoder, ChatSseDecoder, ResponsesDirectDecoder,
    ResponsesSseDecoder, model_error_context, prepare_call,
};
use super::mode::OpenAiApiMode;
use super::options::OpenAiResponseInclude;
use super::persistent_reasoning::validate_persistent_reasoning;
use super::profile::{OpenAiLanguageCapabilities, PLATFORM_ID};
use super::provider::{OpenAiMergedOptions, OpenAiRuntime};
use super::responses_content::OpenAiResponsesAnnotationResolver;
use super::responses_input::{OpenAiResponsesInput, ResponsesInputHistory};
use super::responses_native::{OpenAiResponsesResponse, OpenAiResponsesStream};
use super::responses_resource::OpenAiBackgroundResponse;
#[cfg(feature = "openai-responses-websocket")]
use super::responses_websocket::{
    OpenAiResponsesWebSocketConfig, OpenAiResponsesWebSocketConfigError,
};
use super::tools::validate_video_request;

const RESPONSES_TARGET: &str = "responses";

#[cfg(feature = "openai-responses-websocket")]
pub(crate) struct PreparedOpenAiResponsesWebSocketCall {
    pub(crate) body: Value,
}

#[derive(Debug, Clone, Copy)]
enum OpenAiResponsesBodyMode {
    Http {
        stream: bool,
        background: bool,
        native: bool,
    },
    #[cfg(feature = "openai-responses-websocket")]
    WebSocket { generate: bool },
}

/// Lightweight model handle for the recommended OpenAI Responses API.
#[derive(Clone)]
pub struct OpenAiResponsesModel {
    pub(crate) runtime: Arc<OpenAiRuntime>,
    descriptor: ModelDescriptor,
}

impl OpenAiResponsesModel {
    pub(crate) fn new(runtime: Arc<OpenAiRuntime>, model: ModelId) -> Self {
        let descriptor = ModelDescriptor::from_scope(
            runtime.scope_arc(OpenAiApiMode::Responses),
            model,
            ModelFamily::Language,
            runtime.instance_id.clone(),
        );
        Self {
            runtime,
            descriptor,
        }
    }

    pub const fn api_mode(&self) -> OpenAiApiMode {
        OpenAiApiMode::Responses
    }

    #[cfg(test)]
    fn http_body(
        &self,
        request: &LanguageRequest,
        stream: bool,
        merged: OpenAiMergedOptions,
    ) -> Result<Value, Error> {
        self.encode_body(
            self.runtime.scope(OpenAiApiMode::Responses),
            request,
            OpenAiResponsesBodyMode::Http {
                stream,
                background: false,
                native: true,
            },
            merged,
            &ResponsesInputHistory::default(),
        )
    }

    fn prepare_http_body(
        &self,
        input: OpenAiResponsesInput,
        options: &CallOptions,
        mode: OpenAiResponsesBodyMode,
    ) -> Result<Value, Error> {
        let (request, merged) = prepare_request(
            &self.runtime,
            self,
            OpenAiApiMode::Responses,
            input.request,
            options,
        )?;
        self.encode_body(
            self.runtime.scope(OpenAiApiMode::Responses),
            &request,
            mode,
            merged,
            &input.history,
        )
    }

    fn encode_body(
        &self,
        scope: &ProviderScope,
        request: &LanguageRequest,
        mode: OpenAiResponsesBodyMode,
        mut merged: OpenAiMergedOptions,
        history: &ResponsesInputHistory,
    ) -> Result<Value, Error> {
        let insertions = history.prepare(
            scope,
            &self.runtime.instance_id,
            self.model_id(),
            &request.messages,
            &mut merged.wire,
        )?;
        let audio_input = self
            .runtime
            .profile
            .language_capabilities(OpenAiApiMode::Responses, self.model_id().as_str())
            .is_some_and(|capabilities| capabilities.input_audio);
        let mut encoding = match mode {
            OpenAiResponsesBodyMode::Http {
                background: true, ..
            } => RequestEncodingOptions::background(),
            OpenAiResponsesBodyMode::Http { stream, .. } => RequestEncodingOptions::new(stream),
            #[cfg(feature = "openai-responses-websocket")]
            OpenAiResponsesBodyMode::WebSocket { .. } => RequestEncodingOptions::websocket(),
        }
        .with_extra(merged.wire)
        .with_tools_disabled(merged.tools_disabled)
        .with_media_dialect(ResponsesMediaDialect::native().with_audio_input(audio_input));
        if let Some(system_message_mode) = merged.system_message_mode {
            encoding = encoding.with_system_message_mode(system_message_mode);
        }
        for tool in merged.native_tools {
            encoding = encoding.with_native_tool(tool);
        }
        for (name, options) in merged.function_tools {
            encoding = encoding.with_function_tool_options(name, options);
        }
        let native_http = matches!(mode, OpenAiResponsesBodyMode::Http { native: true, .. });
        let body = if native_http {
            encode_request_with_native_input(
                scope,
                self.model_id(),
                request,
                &encoding,
                &OpenAiResponsesAnnotationResolver,
                ResponsesNativeInput {
                    insertions: &insertions,
                    previous_output: history.previous_output().unwrap_or_default(),
                    maximum_bytes: self.runtime.transport.limits().max_request_bytes,
                },
            )?
        } else {
            encode_request_with_content_resolver(
                scope,
                self.model_id(),
                request,
                &encoding,
                &OpenAiResponsesAnnotationResolver,
            )?
        };
        #[cfg(feature = "openai-responses-websocket")]
        let body = match mode {
            OpenAiResponsesBodyMode::Http { .. } => body,
            OpenAiResponsesBodyMode::WebSocket { generate } => {
                let Value::Object(mut object) = body else {
                    return Err(Error::new(
                        ErrorKind::Protocol,
                        "OpenAI Responses encoder produced a non-object request",
                    ));
                };
                object.insert(
                    "type".to_string(),
                    Value::String("response.create".to_string()),
                );
                if !generate {
                    object.insert("generate".to_string(), Value::Bool(false));
                }
                Value::Object(object)
            }
        };
        validate_video_request(&body, native_http, history.previous_video_execution()?)?;
        validate_persistent_reasoning(&body, history.previous_output())?;
        Ok(body)
    }

    #[cfg(feature = "openai-responses-websocket")]
    /// Configure one persistent provider-owned Responses WebSocket session.
    pub fn websocket(
        &self,
    ) -> Result<OpenAiResponsesWebSocketConfig, OpenAiResponsesWebSocketConfigError> {
        OpenAiResponsesWebSocketConfig::from_model(self.clone())
    }

    #[cfg(feature = "openai-responses-websocket")]
    pub(crate) fn prepare_websocket_call(
        &self,
        scope: &ProviderScope,
        request: LanguageRequest,
        options: &CallOptions,
        generate: bool,
    ) -> Result<PreparedOpenAiResponsesWebSocketCall, Error> {
        let operation = ModelOperation::Stream;
        let (request, merged) = prepare_request(
            &self.runtime,
            self,
            OpenAiApiMode::Responses,
            request,
            options,
        )
        .map_err(|error| self.contextualize(operation, error))?;
        let body = self
            .encode_body(
                scope,
                &request,
                OpenAiResponsesBodyMode::WebSocket { generate },
                merged,
                &ResponsesInputHistory::default(),
            )
            .map_err(|error| self.contextualize(operation, error))?;
        Ok(PreparedOpenAiResponsesWebSocketCall { body })
    }

    pub(crate) fn contextualize(&self, operation: ModelOperation, error: Error) -> Error {
        contextualize(self, operation, error)
    }

    /// Create a provider-native background response without forcing a terminal projection.
    pub async fn create_background(
        &self,
        request: LanguageRequest,
        options: CallOptions,
    ) -> Result<OpenAiBackgroundResponse, Error> {
        self.create_background_input(request.into(), options).await
    }

    /// Create a background response from ordered native Responses input.
    pub async fn create_background_input(
        &self,
        input: OpenAiResponsesInput,
        options: CallOptions,
    ) -> Result<OpenAiBackgroundResponse, Error> {
        let operation = ModelOperation::Generate;
        let options = options
            .resolve_deadline()
            .map_err(Error::from)
            .map_err(|error| self.contextualize(operation, error))?;
        let body = self
            .prepare_http_body(
                input,
                &options,
                OpenAiResponsesBodyMode::Http {
                    stream: false,
                    background: true,
                    native: true,
                },
            )
            .map_err(|error| self.contextualize(operation, error))?;
        let call = prepare_call(
            &self.runtime.transport,
            OpenAiApiMode::Responses,
            RESPONSES_TARGET,
            body,
            self.runtime.replay_safety.clone(),
            BackgroundDirectDecoder,
            model_error_context(self, operation),
        )?;
        execute_direct(&self.runtime.transport, call, options).await
    }

    /// Generate one Responses result while retaining the provider-native resource.
    pub async fn generate_native(
        &self,
        request: LanguageRequest,
        options: CallOptions,
    ) -> Result<OpenAiResponsesResponse, Error> {
        self.generate_native_input(request.into(), options).await
    }

    /// Generate a native Responses result from ordered input, including native continuation.
    pub async fn generate_native_input(
        &self,
        input: OpenAiResponsesInput,
        options: CallOptions,
    ) -> Result<OpenAiResponsesResponse, Error> {
        self.generate_responses(input, options, true).await
    }

    async fn generate_responses(
        &self,
        input: OpenAiResponsesInput,
        options: CallOptions,
        native: bool,
    ) -> Result<OpenAiResponsesResponse, Error> {
        let operation = ModelOperation::Generate;
        let options = options
            .resolve_deadline()
            .map_err(Error::from)
            .map_err(|error| self.contextualize(operation, error))?;
        let body = self
            .prepare_http_body(
                input,
                &options,
                OpenAiResponsesBodyMode::Http {
                    stream: false,
                    background: false,
                    native,
                },
            )
            .map_err(|error| self.contextualize(operation, error))?;
        let origin = self
            .runtime
            .responses_replay_origin(self.model_id().clone(), body["store"].as_bool());
        let call = prepare_call(
            &self.runtime.transport,
            OpenAiApiMode::Responses,
            RESPONSES_TARGET,
            body,
            self.runtime.replay_safety.clone(),
            ResponsesDirectDecoder::new(origin),
            model_error_context(self, operation),
        )?;
        execute_direct(&self.runtime.transport, call, options).await
    }

    /// Establish one native Responses stream.
    ///
    /// Converting the returned carrier with [`OpenAiResponsesStream::into_portable`] projects the
    /// same HTTP response and decoder state; it never issues a second provider request.
    pub async fn stream_native(
        &self,
        request: LanguageRequest,
        options: CallOptions,
    ) -> Result<OpenAiResponsesStream, Error> {
        self.stream_native_input(request.into(), options).await
    }

    /// Establish a native Responses stream from ordered input, including native continuation.
    pub async fn stream_native_input(
        &self,
        input: OpenAiResponsesInput,
        options: CallOptions,
    ) -> Result<OpenAiResponsesStream, Error> {
        self.stream_responses(input, options, true).await
    }

    async fn stream_responses(
        &self,
        input: OpenAiResponsesInput,
        options: CallOptions,
        native: bool,
    ) -> Result<OpenAiResponsesStream, Error> {
        let operation = ModelOperation::Stream;
        let options = options
            .resolve_deadline()
            .map_err(Error::from)
            .map_err(|error| self.contextualize(operation, error))?;
        let body = self
            .prepare_http_body(
                input,
                &options,
                OpenAiResponsesBodyMode::Http {
                    stream: true,
                    background: false,
                    native,
                },
            )
            .map_err(|error| self.contextualize(operation, error))?;
        let origin = self
            .runtime
            .responses_replay_origin(self.model_id().clone(), body["store"].as_bool());
        let call = prepare_call(
            &self.runtime.transport,
            OpenAiApiMode::Responses,
            RESPONSES_TARGET,
            body,
            self.runtime.replay_safety.clone(),
            ResponsesSseDecoder::new(origin, self.runtime.responses_wire_dialect),
            model_error_context(self, operation),
        )?;
        let stream = execute_sse(&self.runtime.transport, call, options).await?;
        Ok(OpenAiResponsesStream::new(stream))
    }
}

impl std::fmt::Debug for OpenAiResponsesModel {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("OpenAiResponsesModel")
            .field("descriptor", &self.descriptor)
            .finish()
    }
}

impl Model for OpenAiResponsesModel {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }
}

#[async_trait]
impl LanguageModel for OpenAiResponsesModel {
    fn supports_tool_suppression(&self) -> bool {
        true
    }

    fn structured_output_schema_rules(&self) -> siumai_core::StructuredOutputSchemaRules {
        siumai_core::StructuredOutputSchemaRules::strict_object()
    }

    async fn generate(
        &self,
        request: LanguageRequest,
        options: CallOptions,
    ) -> Result<LanguageResponse, Error> {
        self.generate_responses(request.into(), options, false)
            .await?
            .into_portable()
    }

    async fn stream(
        &self,
        request: LanguageRequest,
        options: CallOptions,
    ) -> Result<LanguageStream, Error> {
        Ok(self
            .stream_responses(request.into(), options, false)
            .await?
            .into_portable())
    }
}

/// Lightweight model handle for explicit OpenAI Chat Completions compatibility.
#[derive(Clone)]
pub struct OpenAiChatCompletionsModel {
    pub(crate) runtime: Arc<OpenAiRuntime>,
    descriptor: ModelDescriptor,
}

impl OpenAiChatCompletionsModel {
    pub(crate) fn new(runtime: Arc<OpenAiRuntime>, model: ModelId) -> Self {
        let descriptor = ModelDescriptor::from_scope(
            runtime.scope_arc(OpenAiApiMode::ChatCompletions),
            model,
            ModelFamily::Language,
            runtime.instance_id.clone(),
        );
        Self {
            runtime,
            descriptor,
        }
    }

    pub const fn api_mode(&self) -> OpenAiApiMode {
        OpenAiApiMode::ChatCompletions
    }

    fn body(
        &self,
        request: &LanguageRequest,
        stream: bool,
        merged: OpenAiMergedOptions,
    ) -> Result<Value, Error> {
        let resolver = OpenAiAnnotationResolver;
        let encoding = ChatRequestEncodingOptions::new(stream).with_extra(merged.wire);
        encode_chat_request_with_options(
            self.runtime.scope(OpenAiApiMode::ChatCompletions),
            self.model_id(),
            request,
            &official_chat_dialect(),
            &encoding,
            &resolver,
        )
    }

    fn contextualize(&self, operation: ModelOperation, error: Error) -> Error {
        contextualize(self, operation, error)
    }
}

impl std::fmt::Debug for OpenAiChatCompletionsModel {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("OpenAiChatCompletionsModel")
            .field("descriptor", &self.descriptor)
            .finish()
    }
}

impl Model for OpenAiChatCompletionsModel {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }
}

#[async_trait]
impl LanguageModel for OpenAiChatCompletionsModel {
    fn supports_tool_suppression(&self) -> bool {
        !is_official_chat_search_model(self)
    }

    fn structured_output_schema_rules(&self) -> siumai_core::StructuredOutputSchemaRules {
        siumai_core::StructuredOutputSchemaRules::strict_object()
    }

    async fn generate(
        &self,
        request: LanguageRequest,
        options: CallOptions,
    ) -> Result<LanguageResponse, Error> {
        let operation = ModelOperation::Generate;
        let options = options
            .resolve_deadline()
            .map_err(Error::from)
            .map_err(|error| self.contextualize(operation, error))?;
        let (request, merged) = prepare_request(
            &self.runtime,
            self,
            OpenAiApiMode::ChatCompletions,
            request,
            &options,
        )
        .map_err(|error| self.contextualize(operation, error))?;
        let body = self
            .body(&request, false, merged)
            .map_err(|error| self.contextualize(operation, error))?;
        let call = prepare_call(
            &self.runtime.transport,
            OpenAiApiMode::ChatCompletions,
            CHAT_COMPLETIONS_TARGET,
            body,
            self.runtime.replay_safety.clone(),
            ChatDirectDecoder::new(
                self.runtime.scope_arc(OpenAiApiMode::ChatCompletions),
                self.model_id().clone(),
                official_chat_dialect(),
            ),
            model_error_context(self, operation),
        )?;
        execute_direct(&self.runtime.transport, call, options).await
    }

    async fn stream(
        &self,
        request: LanguageRequest,
        options: CallOptions,
    ) -> Result<LanguageStream, Error> {
        let operation = ModelOperation::Stream;
        let options = options
            .resolve_deadline()
            .map_err(Error::from)
            .map_err(|error| self.contextualize(operation, error))?;
        let (request, merged) = prepare_request(
            &self.runtime,
            self,
            OpenAiApiMode::ChatCompletions,
            request,
            &options,
        )
        .map_err(|error| self.contextualize(operation, error))?;
        let body = self
            .body(&request, true, merged)
            .map_err(|error| self.contextualize(operation, error))?;
        let cancellation = options.cancellation().clone();
        let call = prepare_call(
            &self.runtime.transport,
            OpenAiApiMode::ChatCompletions,
            CHAT_COMPLETIONS_TARGET,
            body,
            self.runtime.replay_safety.clone(),
            ChatSseDecoder::new(ChatCompletionsStreamDecoder::new(
                self.runtime.scope(OpenAiApiMode::ChatCompletions).clone(),
                self.model_id().clone(),
                official_chat_dialect(),
            )),
            model_error_context(self, operation),
        )?;
        let stream = execute_sse(&self.runtime.transport, call, options).await?;
        Ok(established_stream(cancellation, move |_| stream))
    }
}

fn official_chat_dialect() -> ChatCompletionsDialect {
    ChatCompletionsDialect::generic()
        .with_developer_role(true)
        .with_max_output_tokens_field(MaxOutputTokensField::MaxCompletionTokens)
        .with_stream_usage(true)
}

fn prepare_request(
    runtime: &OpenAiRuntime,
    model: &impl Model,
    mode: OpenAiApiMode,
    mut request: LanguageRequest,
    call: &CallOptions,
) -> Result<(LanguageRequest, OpenAiMergedOptions), Error> {
    let merged = runtime
        .merge_options_for(model, mode, call)
        .map_err(|source| option_error(mode, source))?;
    if merged.tools_disabled {
        request.tools.clear();
        request.tool_choice = None;
    }
    validate_official_request(model, mode, &request, &merged)?;
    if let Some(capabilities) = runtime
        .profile
        .language_capabilities(mode, model.model_id().as_str())
    {
        validate_model_controls(capabilities, mode, &request, &merged)?;
    }
    Ok((normalize_request(mode, request)?, merged))
}

fn validate_model_controls(
    capabilities: OpenAiLanguageCapabilities,
    mode: OpenAiApiMode,
    request: &LanguageRequest,
    options: &OpenAiMergedOptions,
) -> Result<(), Error> {
    let reasoning = options.wire.get("reasoning");
    let portable_effort = request.generation.reasoning.map(|value| value.as_str());
    let effort = match mode {
        OpenAiApiMode::Responses => reasoning
            .and_then(|value| value.get("effort"))
            .and_then(Value::as_str)
            .or(portable_effort),
        OpenAiApiMode::ChatCompletions => options
            .wire
            .get("reasoning_effort")
            .map_or(portable_effort, Value::as_str),
    };
    if effort.is_some_and(|effort| {
        !capabilities
            .reasoning_efforts
            .iter()
            .any(|value| value.as_wire() == effort)
    }) {
        return Err(Error::unsupported(
            "the selected OpenAI model supports low, medium, high, xhigh, and max reasoning effort",
        ));
    }
    if !capabilities.pro
        && reasoning
            .and_then(|value| value.get("mode"))
            .and_then(Value::as_str)
            == Some("pro")
    {
        return Err(Error::unsupported(
            "the selected OpenAI model does not support Pro reasoning",
        ));
    }
    if !capabilities.ultrafast
        && options.wire.get("service_tier").and_then(Value::as_str) == Some("ultrafast")
    {
        return Err(Error::unsupported(
            "the selected OpenAI model does not support Ultrafast mode",
        ));
    }
    Ok(())
}

fn is_official_model(model: &impl Model) -> bool {
    model.descriptor().platform() == Some(PLATFORM_ID)
}

fn is_official_chat_search_model(model: &impl Model) -> bool {
    // The OpenAI web-search guide documents always-on search for these Chat model families.
    is_official_model(model)
        && matches!(
            model.model_id().as_str(),
            "gpt-5-search-api"
                | "gpt-5-search-api-2025-10-14"
                | "gpt-4o-search-preview"
                | "gpt-4o-search-preview-2025-03-11"
                | "gpt-4o-mini-search-preview"
                | "gpt-4o-mini-search-preview-2025-03-11"
        )
}

fn validate_official_request(
    model: &impl Model,
    mode: OpenAiApiMode,
    request: &LanguageRequest,
    options: &OpenAiMergedOptions,
) -> Result<(), Error> {
    if !is_official_model(model) {
        return Ok(());
    }
    if mode == OpenAiApiMode::ChatCompletions
        && options.tools_disabled
        && is_official_chat_search_model(model)
    {
        return Err(Error::unsupported(
            "the selected OpenAI Chat Completions model always uses web search",
        ));
    }
    if matches!(model.model_id().as_str(), GPT_6_2_ASTRA | GPT_6_2_SOL) {
        if request.generation.temperature.is_some() || request.generation.top_p.is_some() {
            return Err(Error::unsupported(
                "the selected OpenAI model does not support temperature or top_p",
            ));
        }
        match mode {
            OpenAiApiMode::ChatCompletions if !request.tools.is_empty() => {
                return Err(Error::unsupported(
                    "the selected OpenAI model requires Responses for function tools",
                ));
            }
            OpenAiApiMode::Responses
                if options
                    .wire
                    .get("top_logprobs")
                    .is_some_and(|value| !value.is_null())
                    || options
                        .wire
                        .get("include")
                        .and_then(Value::as_array)
                        .is_some_and(|includes| {
                            includes.iter().any(|value| {
                                value.as_str()
                                    == Some(OpenAiResponseInclude::OutputTextLogprobs.as_str())
                            })
                        }) =>
            {
                return Err(Error::unsupported(
                    "the selected OpenAI model does not support Responses output text logprobs",
                ));
            }
            _ => {}
        }
    }
    if mode == OpenAiApiMode::Responses {
        for tool in &options.native_tools {
            super::tools::validate_hosted_image_format(tool)?;
        }
    }
    if is_known_prompt_cache_breakpoint_incompatible(model.model_id().as_str())
        && request_has_prompt_cache_breakpoint(request)?
    {
        return Err(Error::invalid_input(
            "the selected OpenAI model does not support prompt_cache_breakpoint annotations",
        ));
    }
    Ok(())
}

fn is_known_prompt_cache_breakpoint_incompatible(model: &str) -> bool {
    let lower = model.to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "gpt-5"
            | "gpt-5.1"
            | "gpt-5.2"
            | "gpt-5.3"
            | "gpt-5.4"
            | "gpt-5.5"
            | "gpt-4"
            | "gpt-4o"
            | "gpt-4.1"
            | "gpt-4.5"
            | "chatgpt-4o-latest"
            | "o1"
            | "o3"
            | "o4-mini"
    ) || [
        "gpt-5-",
        "gpt-5.1-",
        "gpt-5.2-",
        "gpt-5.3-",
        "gpt-5.4-",
        "gpt-5.5-",
        "gpt-4-",
        "gpt-4o-",
        "gpt-4.1-",
        "gpt-4.5-",
        "gpt-3.5-",
        "gpt-audio",
        "o1-",
        "o3-",
        "o4-mini-",
    ]
    .iter()
    .any(|prefix| lower.starts_with(prefix))
}

fn request_has_prompt_cache_breakpoint(request: &LanguageRequest) -> Result<bool, Error> {
    for message in &request.messages {
        for part in message.content() {
            let has_shared_breakpoint = part
                .annotations()
                .decode::<OpenAiContentOptions>()
                .map_err(|source| {
                    Error::new(ErrorKind::InvalidInput, "invalid OpenAI content annotation")
                        .with_source(source)
                })?
                .is_some();
            if has_shared_breakpoint {
                return Ok(true);
            }
            let has_responses_breakpoint = part
                .annotations()
                .decode::<super::responses_content::OpenAiResponsesContentOptions>()
                .map_err(|source| {
                    Error::new(
                        ErrorKind::InvalidInput,
                        "invalid OpenAI Responses content annotation",
                    )
                    .with_source(source)
                })?
                .is_some_and(|options| options.cache_ttl().is_some());
            if has_responses_breakpoint {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

fn normalize_request(
    mode: OpenAiApiMode,
    request: LanguageRequest,
) -> Result<LanguageRequest, Error> {
    if mode == OpenAiApiMode::Responses {
        if request.generation.seed.is_some() {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "OpenAI Responses cannot encode the neutral seed control",
            ));
        }
        if !request.generation.stop_sequences.is_empty() {
            return Err(Error::new(
                ErrorKind::InvalidInput,
                "OpenAI Responses cannot encode neutral stop sequences",
            ));
        }
    }

    Ok(request)
}

fn contextualize(model: &impl Model, operation: ModelOperation, error: Error) -> Error {
    error.with_context(model_error_context(model, operation))
}

fn option_error(mode: OpenAiApiMode, source: ProviderOptionError) -> Error {
    Error::new(
        ErrorKind::InvalidInput,
        match mode {
            OpenAiApiMode::Responses => "provider options are invalid for the OpenAI Responses API",
            OpenAiApiMode::ChatCompletions => {
                "provider options are invalid for OpenAI Chat Completions"
            }
        },
    )
    .with_source(source)
}

#[cfg(test)]
mod tests {
    mod astra;
    mod hosted_results;
    mod native_input;
    mod persistent_reasoning;
    mod video;

    use std::sync::Mutex;

    use futures_util::StreamExt;
    use serde_json::json;
    use siumai_core::{
        Cancellation, ContentPart, LanguageStreamEvent, Message, MessagePart, MessageRole,
        OpaqueProviderItem, ProviderProvenance, ReplayDomain, ReplayDomainId, StreamTerminal,
        ToolCall, ToolOutcome, ToolResult, ToolSpec,
    };
    use siumai_protocol_openai::responses::{OPENAI_RESPONSES_OPAQUE_KIND, ResponsesWireDialect};
    use siumai_transport::{EndpointConfig, TransportEvent, TransportObserver};
    use wiremock::matchers::{method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use super::*;
    use crate::configured::{
        GPT_5_5, GPT_5_6_SOL, OpenAiApproximateLocation, OpenAiChatCompletionsOptions,
        OpenAiChatWebSearchOptions, OpenAiContentOptions, OpenAiContextManagement,
        OpenAiCredential, OpenAiFunctionToolOptions, OpenAiMcpTool, OpenAiPromptCacheMode,
        OpenAiPromptCacheOptions, OpenAiPromptCacheRetention, OpenAiPromptCacheTtl, OpenAiProvider,
        OpenAiReasoning, OpenAiReasoningEffort, OpenAiReasoningMode, OpenAiReasoningSummary,
        OpenAiResponseInclude, OpenAiResponsesOptions, OpenAiResponsesTool, OpenAiServiceTier,
        OpenAiShellTool, OpenAiTextVerbosity, OpenAiToolNamespace, OpenAiToolSearchTool,
        OpenAiTruncation, OpenAiWebSearchContextSize,
    };

    #[derive(Default)]
    struct RecordingObserver {
        events: Mutex<Vec<TransportEvent>>,
    }

    impl TransportObserver for RecordingObserver {
        fn observe(&self, event: &TransportEvent) {
            self.events.lock().unwrap().push(event.clone());
        }
    }

    fn provider() -> OpenAiProvider {
        OpenAiProvider::builder(OpenAiCredential::unauthenticated())
            .with_endpoint(EndpointConfig::local_explicit("http://127.0.0.1:43191/v1").unwrap())
            .with_replay_domain(ReplayDomain::custom(
                ReplayDomainId::new("openai-model-test").unwrap(),
            ))
            .build()
            .unwrap()
    }

    fn request() -> LanguageRequest {
        LanguageRequest::new(vec![Message::text(MessageRole::User, "hello")])
    }

    fn request_with_cache_markers(count: usize) -> LanguageRequest {
        LanguageRequest::new(vec![Message::new(
            MessageRole::User,
            (0..count).map(|index| {
                MessagePart::text(format!("prefix-{index}"))
                    .with_provider_annotation(&OpenAiContentOptions::prompt_cache_breakpoint())
                    .expect("OpenAI annotation")
            }),
        )])
    }

    async fn provider_for(server: &MockServer) -> OpenAiProvider {
        OpenAiProvider::builder(OpenAiCredential::unauthenticated())
            .with_endpoint(EndpointConfig::local_explicit(format!("{}/v1", server.uri())).unwrap())
            .with_replay_domain(ReplayDomain::custom(
                ReplayDomainId::new("openai-model-test").unwrap(),
            ))
            .build()
            .unwrap()
    }

    #[test]
    fn neutral_prompt_uses_distinct_native_wire_shapes() {
        let provider = provider();
        let responses = provider.responses(GPT_5_6_SOL).unwrap();
        let chat = provider.chat_completions(GPT_5_6_SOL).unwrap();
        let responses_options = responses
            .runtime
            .merge_options_for(
                &responses,
                OpenAiApiMode::Responses,
                &CallOptions::default(),
            )
            .unwrap();
        let chat_options = chat
            .runtime
            .merge_options_for(
                &chat,
                OpenAiApiMode::ChatCompletions,
                &CallOptions::default(),
            )
            .unwrap();
        let responses_body = responses
            .http_body(&request(), false, responses_options)
            .unwrap();
        let chat_body = chat.body(&request(), false, chat_options).unwrap();

        assert!(responses_body.get("input").is_some());
        assert!(responses_body.get("messages").is_none());
        assert!(chat_body.get("messages").is_some());
        assert!(chat_body.get("input").is_none());
    }

    #[test]
    fn branded_openai_responses_always_use_the_openai_baseline() {
        let caller_selected = provider().responses(GPT_5_6_SOL).unwrap();
        assert_eq!(
            caller_selected.runtime.responses_wire_dialect,
            ResponsesWireDialect::openai()
        );

        let official = OpenAiProvider::builder(OpenAiCredential::api_key("test-api-key"))
            .build()
            .unwrap()
            .responses(GPT_5_6_SOL)
            .unwrap();
        assert_eq!(
            official.runtime.responses_wire_dialect,
            ResponsesWireDialect::openai()
        );

        let custom = OpenAiProvider::builder(OpenAiCredential::unauthenticated())
            .with_endpoint(EndpointConfig::local_explicit("http://127.0.0.1:43191/v1").unwrap())
            .with_replay_domain(ReplayDomain::custom(
                ReplayDomainId::new("dialect-fixture").unwrap(),
            ))
            .build()
            .unwrap()
            .responses(GPT_5_6_SOL)
            .unwrap();
        assert_eq!(
            custom.runtime.responses_wire_dialect,
            ResponsesWireDialect::openai()
        );
    }

    #[test]
    fn typed_responses_options_shape_cache_annotations_and_native_tools() {
        let provider = provider();
        let model = provider.responses(GPT_5_6_SOL).unwrap();
        let typed = OpenAiResponsesOptions {
            instructions: Some(String::new()),
            max_tool_calls: Some(0),
            prompt_cache_key: Some(String::new()),
            prompt_cache_options: Some(OpenAiPromptCacheOptions {
                mode: Some(OpenAiPromptCacheMode::Explicit),
                ttl: Some(OpenAiPromptCacheTtl::ThirtyMinutes),
            }),
            top_logprobs: Some(5),
            reasoning: Some(OpenAiReasoning::default().with_effort(OpenAiReasoningEffort::None)),
            text_verbosity: Some(OpenAiTextVerbosity::High),
            user: Some(String::new()),
            context_management: vec![OpenAiContextManagement::compaction(0)],
            tools: vec![
                OpenAiResponsesTool::web_search(),
                OpenAiResponsesTool::programmatic_tool_calling(),
            ],
            ..OpenAiResponsesOptions::default()
        };
        let call_options = CallOptions::default()
            .with_provider_options_for(&model, &typed)
            .unwrap();
        let merged = model
            .runtime
            .merge_options_for(&model, OpenAiApiMode::Responses, &call_options)
            .unwrap();
        let body = model
            .http_body(&request_with_cache_markers(12), false, merged)
            .unwrap();

        assert_eq!(body["text"]["verbosity"], "high");
        assert_eq!(body["prompt_cache_options"]["mode"], "explicit");
        assert_eq!(body["prompt_cache_options"]["ttl"], "30m");
        assert_eq!(body["instructions"], "");
        assert_eq!(body["max_tool_calls"], 0);
        assert_eq!(body["prompt_cache_key"], "");
        assert_eq!(body["user"], "");
        assert_eq!(body["context_management"][0]["compact_threshold"], 0);
        assert_eq!(body["top_logprobs"], 5);
        assert!(
            body["include"]
                .as_array()
                .unwrap()
                .contains(&json!("message.output_text.logprobs"))
        );
        let content = body["input"][0]["content"].as_array().unwrap();
        assert_eq!(content.len(), 12);
        assert!(
            content
                .iter()
                .all(|part| { part["prompt_cache_breakpoint"] == json!({"mode": "explicit"}) })
        );
        assert_eq!(body["tools"][0]["type"], "web_search");
        assert_eq!(body["tools"][1]["type"], "programmatic_tool_calling");
        assert!(body.get("native_tools").is_none());
        assert!(body.get("prompt_cache_breakpoints").is_none());
    }

    #[test]
    fn responses_native_controls_reach_the_request_body() {
        let model = provider().responses(GPT_5_6_SOL).unwrap();
        let typed = OpenAiResponsesOptions {
            reasoning: Some(
                OpenAiReasoning::default()
                    .with_effort(OpenAiReasoningEffort::Xhigh)
                    .with_summary(OpenAiReasoningSummary::Detailed),
            ),
            text_verbosity: Some(OpenAiTextVerbosity::Low),
            service_tier: Some(OpenAiServiceTier::Ultrafast),
            prompt_cache_key: Some("private-cache-key".into()),
            prompt_cache_options: Some(OpenAiPromptCacheOptions {
                mode: Some(OpenAiPromptCacheMode::Implicit),
                ttl: Some(OpenAiPromptCacheTtl::TwelveHours),
            }),
            prompt_cache_retention: Some(OpenAiPromptCacheRetention::TwentyFourHours),
            safety_identifier: Some("private-safety-id".into()),
            truncation: Some(OpenAiTruncation::Auto),
            max_tool_calls: Some(2),
            include: vec![
                OpenAiResponseInclude::ReasoningEncryptedContent,
                OpenAiResponseInclude::WebSearchResults,
                OpenAiResponseInclude::WebSearchActionSources,
                OpenAiResponseInclude::FileSearchResults,
                OpenAiResponseInclude::CodeInterpreterOutputs,
                OpenAiResponseInclude::ComputerOutputImageUrl,
                OpenAiResponseInclude::InputImageUrl,
                OpenAiResponseInclude::OutputTextLogprobs,
            ],
            ..OpenAiResponsesOptions::default()
        };
        let diagnostic = format!("{typed:?}");
        assert!(!diagnostic.contains("private-cache-key"));
        assert!(!diagnostic.contains("private-safety-id"));
        let call = CallOptions::default()
            .with_provider_options_for(&model, &typed)
            .unwrap();
        let (request, options) =
            prepare_request(&model.runtime, &model, model.api_mode(), request(), &call).unwrap();
        let body = model.http_body(&request, false, options).unwrap();
        for (field, expected) in [
            (
                "reasoning",
                json!({"effort": "xhigh", "summary": "detailed"}),
            ),
            ("text", json!({"verbosity": "low"})),
            ("service_tier", json!("ultrafast")),
            ("prompt_cache_key", json!("private-cache-key")),
            (
                "prompt_cache_options",
                json!({"mode": "implicit", "ttl": "12h"}),
            ),
            ("prompt_cache_retention", json!("24h")),
            ("safety_identifier", json!("private-safety-id")),
            ("truncation", json!("auto")),
            ("max_tool_calls", json!(2)),
            (
                "include",
                json!([
                    "reasoning.encrypted_content",
                    "web_search_call.results",
                    "web_search_call.action.sources",
                    "file_search_call.results",
                    "code_interpreter_call.outputs",
                    "computer_call_output.output.image_url",
                    "message.input_image.image_url",
                    "message.output_text.logprobs"
                ]),
            ),
        ] {
            assert_eq!(body[field], expected, "{field}");
        }
    }

    #[test]
    fn chat_web_search_uses_the_chat_location_shape() {
        let model = provider().chat_completions("future-chat-model").unwrap();
        let mut location = OpenAiApproximateLocation::new();
        location.city = Some("Fixture City".into());
        location.country = Some("US".into());
        let typed =
            OpenAiChatCompletionsOptions::default().with_web_search(OpenAiChatWebSearchOptions {
                search_context_size: Some(OpenAiWebSearchContextSize::Low),
                user_location: Some(location.clone()),
            });
        let diagnostic = format!("{typed:?} {location:?}");
        assert!(!diagnostic.contains("Fixture City"));
        let call = CallOptions::default()
            .with_provider_options_for(&model, &typed)
            .unwrap();
        let (request, options) =
            prepare_request(&model.runtime, &model, model.api_mode(), request(), &call).unwrap();
        let body = model.body(&request, false, options).unwrap();
        assert_eq!(
            body["web_search_options"],
            json!({
                "search_context_size": "low",
                "user_location": {"type": "approximate", "approximate": {"city": "Fixture City", "country": "US"}}
            })
        );

        location.city = Some("invalid\ncity".into());
        let invalid_location =
            OpenAiChatCompletionsOptions::default().with_web_search(OpenAiChatWebSearchOptions {
                user_location: Some(location),
                ..OpenAiChatWebSearchOptions::default()
            });
        for (options, field) in [
            (invalid_location, "web_search_options.user_location.city"),
            (
                OpenAiChatCompletionsOptions {
                    service_tier: Some(OpenAiServiceTier::Ultrafast),
                    ..OpenAiChatCompletionsOptions::default()
                },
                "service_tier",
            ),
            (
                OpenAiChatCompletionsOptions::default().with_prompt_cache(
                    OpenAiPromptCacheOptions {
                        mode: None,
                        ttl: Some(OpenAiPromptCacheTtl::TwelveHours),
                    },
                ),
                "prompt_cache_options.ttl",
            ),
        ] {
            let error = CallOptions::default()
                .with_provider_options_for(&model, &options)
                .unwrap_err();
            assert!(matches!(error, ProviderOptionError::Rejected { path, .. } if path == field));
        }
    }

    #[tokio::test]
    async fn mandatory_chat_search_rejects_tool_suppression_without_submitting_http() {
        let server = MockServer::start().await;
        let local = provider_for(&server).await;
        let mut official = OpenAiProvider::builder(OpenAiCredential::api_key("test-api-key"))
            .build()
            .unwrap();
        // Exercise the official model policy with an offline transport.
        Arc::get_mut(&mut official.runtime).unwrap().transport = local.runtime.transport.clone();
        for id in [
            "gpt-5-search-api",
            "gpt-5-search-api-2025-10-14",
            "gpt-4o-search-preview",
            "gpt-4o-search-preview-2025-03-11",
            "gpt-4o-mini-search-preview",
            "gpt-4o-mini-search-preview-2025-03-11",
        ] {
            let chat = official.chat_completions(id).unwrap();
            assert!(!chat.supports_tool_suppression());
            let call = CallOptions::default().with_tools_disabled(true);
            assert_eq!(
                chat.generate(request(), call.clone())
                    .await
                    .unwrap_err()
                    .kind(),
                ErrorKind::Unsupported
            );
            let Err(error) = chat.stream(request(), call).await else {
                panic!("search stream opened")
            };
            assert_eq!(error.kind(), ErrorKind::Unsupported);
        }
        assert!(server.received_requests().await.unwrap().is_empty());
        assert!(
            local
                .chat_completions("gpt-5-search-api")
                .unwrap()
                .supports_tool_suppression()
        );
    }

    #[tokio::test]
    async fn responses_tool_suppression_rejects_a_configured_conversation() {
        let server = MockServer::start().await;
        let provider = provider_for(&server).await;
        let model = provider.responses(GPT_5_6_SOL).unwrap();
        let call = CallOptions::default()
            .with_tools_disabled(true)
            .with_provider_options_for(
                &model,
                &OpenAiResponsesOptions {
                    conversation: Some("conv_fixture".into()),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(
            model.generate(request(), call).await.unwrap_err().kind(),
            ErrorKind::Unsupported
        );
        assert!(server.received_requests().await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn responses_tool_suppression_rejects_a_raw_previous_response_id() {
        let server = MockServer::start().await;
        let provider = provider_for(&server).await;
        let model = provider.responses(GPT_5_6_SOL).unwrap();
        let call = CallOptions::default()
            .with_tools_disabled(true)
            .with_raw_provider_options_for(&model, json!({"previous_response_id": "resp_fixture"}))
            .unwrap();
        let Err(error) = model.stream(request(), call).await else {
            panic!("history stream opened")
        };
        assert_eq!(error.kind(), ErrorKind::Unsupported);
        assert!(server.received_requests().await.unwrap().is_empty());
    }

    #[test]
    fn gpt_6_2_controls_are_checked_after_merge_and_tool_suppression() {
        let official = OpenAiProvider::builder(OpenAiCredential::api_key("test-api-key"))
            .with_responses_defaults(OpenAiResponsesOptions {
                include: vec![OpenAiResponseInclude::OutputTextLogprobs],
                ..Default::default()
            })
            .build()
            .unwrap();
        let tools =
            request()
                .with_tools([ToolSpec::new("lookup", None, json!({"type": "object"})).unwrap()]);
        let mut temperature = request();
        temperature.generation.temperature = Some(0.5);
        let mut top_p = request();
        top_p.generation.top_p = Some(0.8);
        for id in [GPT_6_2_ASTRA, GPT_6_2_SOL] {
            let chat = official.chat_completions(id).unwrap();
            let responses = official.responses(id).unwrap();
            let call = CallOptions::default();
            for input in [tools.clone(), temperature.clone(), top_p.clone()] {
                assert!(
                    matches!(prepare_request(&chat.runtime, &chat, chat.api_mode(), input, &call), Err(error) if error.kind() == ErrorKind::Unsupported)
                );
            }
            let suppressed = call.clone().with_tools_disabled(true);
            let (input, merged) = prepare_request(
                &chat.runtime,
                &chat,
                chat.api_mode(),
                tools.clone(),
                &suppressed,
            )
            .unwrap();
            assert!(
                chat.body(&input, false, merged)
                    .unwrap()
                    .get("tools")
                    .is_none()
            );
            assert!(
                matches!(prepare_request(&responses.runtime, &responses, responses.api_mode(), request(), &call), Err(error) if error.kind() == ErrorKind::Unsupported && error.message().contains("logprobs"))
            );

            let override_include = call
                .with_raw_provider_options_for(
                    &responses,
                    json!({"include": ["reasoning.encrypted_content"]}),
                )
                .unwrap();
            for input in [temperature.clone(), top_p.clone()] {
                assert!(
                    matches!(prepare_request(&responses.runtime, &responses, responses.api_mode(), input, &override_include), Err(error) if error.kind() == ErrorKind::Unsupported && error.message().contains("top_p"))
                );
            }
            let (input, merged) = prepare_request(
                &responses.runtime,
                &responses,
                responses.api_mode(),
                tools.clone(),
                &override_include,
            )
            .unwrap();
            assert_eq!(
                responses.http_body(&input, false, merged).unwrap()["tools"][0]["name"],
                "lookup"
            );
        }
        for chat in [
            official.chat_completions("gpt-6.2-sol-future").unwrap(),
            provider().chat_completions(GPT_6_2_SOL).unwrap(),
        ] {
            let mut input = tools.clone();
            input.generation.temperature = Some(0.5);
            input.generation.top_p = Some(0.8);
            let (input, merged) = prepare_request(
                &chat.runtime,
                &chat,
                chat.api_mode(),
                input,
                &CallOptions::default(),
            )
            .unwrap();
            let body = chat.body(&input, false, merged).unwrap();
            assert_eq!(body["temperature"], 0.5);
            assert_eq!(body["tools"][0]["function"]["name"], "lookup");
        }
        let future = official.responses("gpt-6.2-sol-future").unwrap();
        let (input, merged) = prepare_request(
            &future.runtime,
            &future,
            future.api_mode(),
            top_p,
            &CallOptions::default(),
        )
        .unwrap();
        assert_eq!(
            future.http_body(&input, false, merged).unwrap()["include"],
            json!(["message.output_text.logprobs"])
        );
    }

    #[test]
    fn web_search_location_country_uses_assigned_uppercase_iso_codes_in_both_modes() {
        let provider = provider();
        let chat = provider.chat_completions(GPT_5_6_SOL).unwrap();
        let responses = provider.responses(GPT_5_6_SOL).unwrap();
        for country in ["US", "GB", "United States", "ZZ", "us", "UK"] {
            let location = json!({"type": "approximate", "country": country, "city": "Fixture City", "region": "Fixture Region"});
            let chat_options: OpenAiChatCompletionsOptions =
                serde_json::from_value(json!({"web_search_options": {"user_location": location}}))
                    .unwrap();
            let search = serde_json::from_value(json!({"user_location": location})).unwrap();
            let responses_options =
                OpenAiResponsesOptions::default().with_tool(OpenAiResponsesTool::WebSearch(search));
            let chat_call = CallOptions::default().with_provider_options_for(&chat, &chat_options);
            let responses_call =
                CallOptions::default().with_provider_options_for(&responses, &responses_options);
            if matches!(country, "US" | "GB") {
                let (input, merged) = prepare_request(
                    &chat.runtime,
                    &chat,
                    chat.api_mode(),
                    request(),
                    &chat_call.unwrap(),
                )
                .unwrap();
                let chat_body = chat.body(&input, false, merged).unwrap();
                let (input, merged) = prepare_request(
                    &responses.runtime,
                    &responses,
                    responses.api_mode(),
                    request(),
                    &responses_call.unwrap(),
                )
                .unwrap();
                let responses_body = responses.http_body(&input, false, merged).unwrap();
                assert_eq!(
                    chat_body["web_search_options"]["user_location"]["approximate"]["country"],
                    country
                );
                assert_eq!(responses_body["tools"][0]["user_location"], location);
            } else {
                assert!(
                    matches!(chat_call.unwrap_err(), ProviderOptionError::Rejected { path, .. } if path == "web_search_options.user_location.country")
                );
                assert!(
                    matches!(responses_call.unwrap_err(), ProviderOptionError::Rejected { path, .. } if path == "tools.user_location.country")
                );
            }
        }
    }

    #[test]
    fn hosted_image_format_validation_uses_the_final_official_responses_tool_list() {
        let official = OpenAiProvider::builder(OpenAiCredential::api_key("test-api-key"))
            .with_responses_defaults(
                OpenAiResponsesOptions::default().with_tool(
                    crate::configured::OpenAiImageGenerationTool {
                        model: Some(crate::configured::GPT_IMAGE_2.into()),
                        output_format: Some(crate::configured::OpenAiImageOutputFormat::Gif),
                        ..Default::default()
                    }
                    .into(),
                ),
            )
            .build()
            .unwrap();
        let model = official.responses(GPT_5_6_SOL).unwrap();
        let call = CallOptions::default();
        assert!(
            matches!(prepare_request(&model.runtime, &model, model.api_mode(), request(), &call), Err(error) if error.kind() == ErrorKind::InvalidInput && error.message().contains("GIF"))
        );
        let suppressed = call.with_tools_disabled(true);
        let (input, merged) = prepare_request(
            &model.runtime,
            &model,
            model.api_mode(),
            request(),
            &suppressed,
        )
        .unwrap();
        assert!(
            model
                .http_body(&input, false, merged)
                .unwrap()
                .get("tools")
                .is_none()
        );
        let supported = CallOptions::default()
            .with_provider_options_for(
                &model,
                &OpenAiResponsesOptions::default().with_tool(
                    crate::configured::OpenAiImageGenerationTool {
                        model: Some(crate::configured::GPT_IMAGE_2_6_SUNBURST.into()),
                        output_format: Some(crate::configured::OpenAiImageOutputFormat::Gif),
                        ..Default::default()
                    }
                    .into(),
                ),
            )
            .unwrap();
        let (input, merged) = prepare_request(
            &model.runtime,
            &model,
            model.api_mode(),
            request(),
            &supported,
        )
        .unwrap();
        assert_eq!(
            model.http_body(&input, false, merged).unwrap()["tools"][0]["output_format"],
            "gif"
        );
    }

    #[test]
    fn unknown_official_language_models_use_baseline_requests() {
        let provider = OpenAiProvider::builder(OpenAiCredential::api_key("test-api-key"))
            .build()
            .unwrap();
        let id = "gpt-6.2-sol-future";
        let responses = provider.responses(id).unwrap();
        let chat = provider.chat_completions(id).unwrap();
        let call = CallOptions::default();
        let (input, options) = prepare_request(
            &responses.runtime,
            &responses,
            responses.api_mode(),
            request(),
            &call,
        )
        .unwrap();
        let body = responses.http_body(&input, false, options).unwrap();
        assert_eq!(
            body,
            json!({
                "model": id, "stream": false,
                "input": [{"role": "user", "content": [{"type": "input_text", "text": "hello"}]}]
            })
        );
        let (input, options) =
            prepare_request(&chat.runtime, &chat, chat.api_mode(), request(), &call).unwrap();
        let body = chat.body(&input, false, options).unwrap();
        assert_eq!(
            body,
            json!({"model": id, "stream": false, "messages": [{"role":"user", "content":"hello"}]})
        );
    }

    #[test]
    fn exact_target_options_reach_wire_and_do_not_cross_provider_instances() {
        let configured = provider();
        let model = configured.responses("private-reasoning-model").unwrap();
        let typed = OpenAiResponsesOptions::default()
            .with_reasoning(OpenAiReasoning::default().with_effort(OpenAiReasoningEffort::Max));
        let call_options = CallOptions::default()
            .with_provider_options_for(&model, &typed)
            .unwrap();

        let merged = model
            .runtime
            .merge_options_for(&model, OpenAiApiMode::Responses, &call_options)
            .unwrap();
        assert_eq!(merged.wire["reasoning"]["effort"], "max");

        let other = provider().responses("private-reasoning-model").unwrap();
        let error =
            match other
                .runtime
                .merge_options_for(&other, OpenAiApiMode::Responses, &call_options)
            {
                Ok(_) => panic!("options bound to another provider instance unexpectedly matched"),
                Err(error) => error,
            };
        assert!(matches!(
            error,
            ProviderOptionError::ExactTargetMismatch { .. }
        ));
    }

    #[test]
    fn typed_chat_options_shape_explicit_cache_annotation() {
        let provider = provider();
        let model = provider.chat_completions(GPT_5_6_SOL).unwrap();
        let typed = OpenAiChatCompletionsOptions {
            prompt_cache_key: Some("  ".to_string()),
            user: Some(String::new()),
            ..OpenAiChatCompletionsOptions::default()
                .with_prompt_cache(OpenAiPromptCacheOptions::explicit_30_minutes())
        };
        let call_options = CallOptions::default()
            .with_provider_options_for(&model, &typed)
            .unwrap();
        let merged = model
            .runtime
            .merge_options_for(&model, OpenAiApiMode::ChatCompletions, &call_options)
            .unwrap();
        let body = model
            .body(&request_with_cache_markers(1), false, merged)
            .unwrap();

        assert_eq!(body["prompt_cache_options"]["mode"], "explicit");
        assert_eq!(body["prompt_cache_options"]["ttl"], "30m");
        assert_eq!(body["prompt_cache_key"], "  ");
        assert_eq!(body["user"], "");
        assert_eq!(
            body["messages"][0]["content"][0]["prompt_cache_breakpoint"],
            json!({"mode": "explicit"})
        );
        assert!(body.get("prompt_cache_breakpoints").is_none());
    }

    #[test]
    fn checked_raw_options_forward_future_values_but_not_canonical_fields() {
        let provider = provider();
        let model = provider.responses(GPT_5_6_SOL).unwrap();
        let typed = OpenAiResponsesOptions {
            service_tier: Some(OpenAiServiceTier::Flex),
            ..OpenAiResponsesOptions::default()
                .with_prompt_cache(OpenAiPromptCacheOptions::explicit_30_minutes())
        };
        let call_options = CallOptions::default()
            .with_provider_options_for(&model, &typed)
            .unwrap()
            .with_raw_provider_options_for(
                &model,
                json!({
                    "future_feature": {"mode": "next"},
                    "service_tier": "future-priority",
                    "reasoning": {"effort": "future-max", "summary": "future-brief"},
                    "include": ["future.output.metadata", "future.output.metadata"],
                    "instructions": "",
                    "max_tool_calls": 0,
                    "metadata": {
                        "label": "future",
                        "priority": 2,
                        "enabled": true,
                        "future_nested": {"mode": "provider-defined"}
                    },
                    "prompt_cache_key": "x".repeat(65),
                    "prompt_cache_options": {
                        "mode": "future-adaptive",
                        "retention": {"policy": "future"}
                    },
                    "prompt_cache_retention": "future-retention",
                    "safety_identifier": "future\nuser",
                    "user": ""
                }),
            )
            .unwrap();
        let debug = format!("{call_options:?}");
        assert!(!debug.contains("future-adaptive"));
        assert!(!debug.contains("future-retention"));
        let merged = model
            .runtime
            .merge_options_for(&model, OpenAiApiMode::Responses, &call_options)
            .unwrap();
        let body = model.http_body(&request(), false, merged).unwrap();
        assert_eq!(body["future_feature"], json!({"mode": "next"}));
        assert_eq!(body["service_tier"], "future-priority");
        assert_eq!(body["reasoning"]["effort"], "future-max");
        assert_eq!(body["reasoning"]["summary"], "future-brief");
        assert_eq!(
            body["include"],
            json!(["future.output.metadata", "future.output.metadata"])
        );
        assert_eq!(body["instructions"], "");
        assert_eq!(body["max_tool_calls"], 0);
        assert_eq!(body["metadata"]["label"], "future");
        assert_eq!(body["metadata"]["priority"], 2);
        assert_eq!(body["metadata"]["enabled"], true);
        assert_eq!(
            body["metadata"]["future_nested"]["mode"],
            "provider-defined"
        );
        assert_eq!(body["prompt_cache_key"], "x".repeat(65));
        assert_eq!(body["prompt_cache_options"]["mode"], "future-adaptive");
        assert_eq!(
            body["prompt_cache_options"]["retention"]["policy"],
            "future"
        );
        assert!(body["prompt_cache_options"].get("ttl").is_none());
        assert_eq!(body["prompt_cache_retention"], "future-retention");
        assert_eq!(body["safety_identifier"], "future\nuser");
        assert_eq!(body["user"], "");

        for field in [
            "Mo-De_L",
            "In-Pu_T",
            "Te-Xt",
            "To-Ol_S",
            "Str-Ea_M",
            "Stream-Opt_Ions",
            "Back-Gro_Und",
            "Prompt-Cache_Breakpoints",
            "Me-Th_Od",
            "Tar-Get",
            "End-Point",
            "Base-Url",
            "Authorization",
            "authorization-token",
            "API-Key",
            "Head-Er_S",
            "Retry-Policy",
            "Time-Out",
            "Connect-Time_Out",
            "Read-Time_Out",
            "Call-Time_Out",
        ] {
            let mut raw = serde_json::Map::new();
            raw.insert(field.to_string(), json!(true));
            let options = CallOptions::default()
                .with_raw_provider_options_for(&model, Value::Object(raw))
                .unwrap();
            let result =
                model
                    .runtime
                    .merge_options_for(&model, OpenAiApiMode::Responses, &options);
            assert!(
                matches!(result, Err(ProviderOptionError::Rejected { path, .. }) if path == field),
                "protected raw field {field} reached the request body"
            );
        }

        let chat = provider.chat_completions("future-chat-model").unwrap();
        for field in ["Mo-De_L", "Mes-Sa_Ges", "To-Ol_S", "Me-Th_Od", "API-Key"] {
            let mut raw = serde_json::Map::new();
            raw.insert(field.to_string(), json!(true));
            let options = CallOptions::default()
                .with_raw_provider_options_for(&chat, Value::Object(raw))
                .unwrap();
            let result =
                chat.runtime
                    .merge_options_for(&chat, OpenAiApiMode::ChatCompletions, &options);
            assert!(
                matches!(result, Err(ProviderOptionError::Rejected { path, .. }) if path == field),
                "protected Chat raw field {field} reached the request body"
            );
        }

        let nested_body_data = CallOptions::default()
            .with_raw_provider_options_for(
                &model,
                json!({
                    "future_remote_tool": {
                        "url": "https://provider.example/tool",
                        "headers": {"Authorization": "provider-body-value"},
                        "authorization_token": "nested-token-value"
                    },
                    "request_endpoint": "provider-body-value",
                    "x-token-count-mode": "provider-defined"
                }),
            )
            .unwrap();
        let merged = model
            .runtime
            .merge_options_for(&model, OpenAiApiMode::Responses, &nested_body_data)
            .unwrap();
        assert_eq!(
            merged.wire["future_remote_tool"]["headers"]["Authorization"],
            "provider-body-value"
        );
        assert_eq!(
            merged.wire["future_remote_tool"]["authorization_token"],
            "nested-token-value"
        );
        assert_eq!(merged.wire["request_endpoint"], "provider-body-value");
        assert_eq!(merged.wire["x-token-count-mode"], "provider-defined");

        let options = CallOptions::default()
            .with_raw_provider_options_for(
                &model,
                json!({
                    "future_remote_tool": {
                        "headers": {"Authorization": "accepted-nested-canary"}
                    },
                    "service_tier": {"future": true}
                }),
            )
            .unwrap();
        let result = model
            .runtime
            .merge_options_for(&model, OpenAiApiMode::Responses, &options);
        let error = match result {
            Err(error) => error,
            Ok(_) => panic!("invalid raw service tier reached the request body"),
        };
        assert!(
            matches!(&error, ProviderOptionError::Rejected { path, .. } if path == "service_tier")
        );
        assert!(!format!("{error:?} {error}").contains("accepted-nested-canary"));

        let options = CallOptions::default()
            .with_raw_provider_options_for(&model, json!({"prompt_cache_options": "invalid"}))
            .unwrap();
        let result = model
            .runtime
            .merge_options_for(&model, OpenAiApiMode::Responses, &options);
        assert!(
            matches!(result, Err(ProviderOptionError::Rejected { path, .. }) if path == "prompt_cache_options")
        );

        let typed_chat = OpenAiChatCompletionsOptions {
            logprobs: Some(true),
            top_logprobs: Some(1),
            ..OpenAiChatCompletionsOptions::default()
        };
        let options = CallOptions::default()
            .with_provider_options_for(&chat, &typed_chat)
            .unwrap()
            .with_raw_provider_options_for(&chat, json!({"top_logprobs": 5}))
            .unwrap();
        let merged = chat
            .runtime
            .merge_options_for(&chat, OpenAiApiMode::ChatCompletions, &options)
            .unwrap();
        assert_eq!(merged.wire["logprobs"], true);
        assert_eq!(merged.wire["top_logprobs"], 5);

        let options = CallOptions::default()
            .with_raw_provider_options_for(&chat, json!({"top_logprobs": 5}))
            .unwrap();
        let result =
            chat.runtime
                .merge_options_for(&chat, OpenAiApiMode::ChatCompletions, &options);
        assert!(
            matches!(result, Err(ProviderOptionError::Rejected { path, .. }) if path == "top_logprobs")
        );
    }

    #[test]
    fn explicit_max_reasoning_survives_future_model_ids_without_implicit_summary() {
        let provider = provider();
        let responses = provider.responses("private-reasoning-model").unwrap();
        let responses_options = OpenAiResponsesOptions::default().with_reasoning(
            OpenAiReasoning::default()
                .with_effort(OpenAiReasoningEffort::Max)
                .with_mode(OpenAiReasoningMode::new("deliberate_v2").unwrap()),
        );
        let responses_call = CallOptions::default()
            .with_provider_options_for(&responses, &responses_options)
            .unwrap();
        let merged = responses
            .runtime
            .merge_options_for(&responses, OpenAiApiMode::Responses, &responses_call)
            .unwrap();
        let normalized = normalize_request(OpenAiApiMode::Responses, request()).unwrap();
        let responses_body = responses.http_body(&normalized, false, merged).unwrap();
        assert_eq!(responses_body["reasoning"]["effort"], "max");
        assert_eq!(responses_body["reasoning"]["mode"], "deliberate_v2");
        assert!(responses_body["reasoning"].get("summary").is_none());

        let chat = provider
            .chat_completions("private-reasoning-model")
            .unwrap();
        let chat_options = OpenAiChatCompletionsOptions {
            reasoning_effort: Some(OpenAiReasoningEffort::Max),
            ..OpenAiChatCompletionsOptions::default()
        };
        let chat_call = CallOptions::default()
            .with_provider_options_for(&chat, &chat_options)
            .unwrap();
        let merged = chat
            .runtime
            .merge_options_for(&chat, OpenAiApiMode::ChatCompletions, &chat_call)
            .unwrap();
        let normalized = normalize_request(OpenAiApiMode::ChatCompletions, request()).unwrap();
        let chat_body = chat.body(&normalized, false, merged).unwrap();
        assert_eq!(chat_body["reasoning_effort"], "max");
    }

    #[test]
    fn unified_max_uses_the_same_wire_values_as_native_reasoning() {
        let provider = provider();
        let responses = provider.responses("private-reasoning-model").unwrap();
        let chat = provider
            .chat_completions("private-reasoning-model")
            .unwrap();
        let call = CallOptions::default();
        let mut request = request();
        request.generation.reasoning = Some(siumai_core::ReasoningEffort::Max);
        let (normalized, merged) = prepare_request(
            &responses.runtime,
            &responses,
            responses.api_mode(),
            request.clone(),
            &call,
        )
        .unwrap();
        let body = responses.http_body(&normalized, false, merged).unwrap();
        assert_eq!(body["reasoning"], json!({"effort": "max"}));
        let (normalized, merged) =
            prepare_request(&chat.runtime, &chat, chat.api_mode(), request, &call).unwrap();
        let body = chat.body(&normalized, false, merged).unwrap();
        assert_eq!(body["reasoning_effort"], "max");
    }

    #[test]
    fn prompt_cache_controls_are_not_filtered_by_model_identity() {
        let provider = provider();

        let responses_5_6 = provider.responses(GPT_5_6_SOL).unwrap();
        let formerly_rejected_5_6 = OpenAiResponsesOptions {
            prompt_cache_retention: Some(OpenAiPromptCacheRetention::InMemory),
            ..OpenAiResponsesOptions::default()
        };
        let call_options = CallOptions::default()
            .with_provider_options_for(&responses_5_6, &formerly_rejected_5_6)
            .unwrap();
        let merged = responses_5_6
            .runtime
            .merge_options_for(&responses_5_6, OpenAiApiMode::Responses, &call_options)
            .unwrap();
        let normalized = normalize_request(OpenAiApiMode::Responses, request()).unwrap();
        let body = responses_5_6.http_body(&normalized, false, merged).unwrap();
        assert_eq!(body["prompt_cache_retention"], "in_memory");

        let responses_5_5 = provider.responses(GPT_5_5).unwrap();
        let formerly_rejected_5_5 = OpenAiResponsesOptions {
            prompt_cache_options: Some(OpenAiPromptCacheOptions::explicit_30_minutes()),
            ..OpenAiResponsesOptions::default()
        };
        let call_options = CallOptions::default()
            .with_provider_options_for(&responses_5_5, &formerly_rejected_5_5)
            .unwrap();
        let merged = responses_5_5
            .runtime
            .merge_options_for(&responses_5_5, OpenAiApiMode::Responses, &call_options)
            .unwrap();
        let normalized =
            normalize_request(OpenAiApiMode::Responses, request_with_cache_markers(1)).unwrap();
        let body = responses_5_5.http_body(&normalized, false, merged).unwrap();
        assert_eq!(body["prompt_cache_options"]["ttl"], "30m");
        assert_eq!(
            body["input"][0]["content"][0]["prompt_cache_breakpoint"],
            json!({"mode": "explicit"})
        );
    }

    #[test]
    fn programmatic_tool_calling_can_invoke_typed_function_tools() {
        let provider = provider();
        let model = provider.responses(GPT_5_6_SOL).unwrap();
        let mut request = request();
        request.tools.push(
            ToolSpec::new(
                "get_inventory",
                Some("Read inventory".to_string()),
                json!({"type": "object"}),
            )
            .unwrap(),
        );
        let typed = OpenAiResponsesOptions::default()
            .with_tool(OpenAiResponsesTool::programmatic_tool_calling())
            .with_function_tool_options(
                "get_inventory",
                OpenAiFunctionToolOptions::programmatic()
                    .with_strict(true)
                    .with_output_schema(json!({"type": "object"})),
            );
        let call_options = CallOptions::default()
            .with_provider_options_for(&model, &typed)
            .unwrap();
        let merged = model
            .runtime
            .merge_options_for(&model, OpenAiApiMode::Responses, &call_options)
            .unwrap();
        let body = model.http_body(&request, false, merged).unwrap();

        assert_eq!(body["tools"][0]["name"], "get_inventory");
        assert_eq!(body["tools"][0]["allowed_callers"], json!(["programmatic"]));
        assert_eq!(body["tools"][0]["strict"], true);
        assert_eq!(body["tools"][0]["output_schema"], json!({"type": "object"}));
        assert_eq!(body["tools"][1]["type"], "programmatic_tool_calling");
        assert!(body.get("function_tool_options").is_none());
    }

    #[test]
    fn function_tool_namespaces_group_existing_portable_tools() {
        let provider = provider();
        let model = provider.responses(GPT_5_6_SOL).unwrap();
        let mut request = request();
        request.tools.extend([
            ToolSpec::new(
                "lookup_customer",
                Some("Look up one customer".to_string()),
                json!({"type": "object"}),
            )
            .unwrap(),
            ToolSpec::new(
                "update_customer",
                Some("Update one customer".to_string()),
                json!({"type": "object"}),
            )
            .unwrap(),
        ]);
        let namespace = OpenAiToolNamespace::new("crm", "Customer relationship tools");
        let typed = OpenAiResponsesOptions::default()
            .with_function_tool_options(
                "lookup_customer",
                OpenAiFunctionToolOptions::default().with_namespace(namespace.clone()),
            )
            .with_function_tool_options(
                "update_customer",
                OpenAiFunctionToolOptions::default()
                    .with_strict(true)
                    .with_namespace(namespace),
            )
            .with_tool(OpenAiResponsesTool::local_shell());
        let call_options = CallOptions::default()
            .with_provider_options_for(&model, &typed)
            .unwrap();
        let merged = model
            .runtime
            .merge_options_for(&model, OpenAiApiMode::Responses, &call_options)
            .unwrap();
        let body = model.http_body(&request, false, merged).unwrap();

        assert_eq!(body["tools"][0]["type"], "namespace");
        assert_eq!(body["tools"][0]["name"], "crm");
        assert_eq!(
            body["tools"][0]["description"],
            "Customer relationship tools"
        );
        assert_eq!(body["tools"][0]["tools"][0]["name"], "lookup_customer");
        assert_eq!(body["tools"][0]["tools"][1]["name"], "update_customer");
        assert_eq!(body["tools"][0]["tools"][1]["strict"], true);
        assert_eq!(body["tools"][1], json!({"type": "local_shell"}));
    }

    #[test]
    fn conflicting_function_tool_namespace_descriptions_fail_closed() {
        let provider = provider();
        let model = provider.responses(GPT_5_6_SOL).unwrap();
        let mut request = request();
        request.tools.extend([
            ToolSpec::new("lookup_customer", None, json!({"type": "object"})).unwrap(),
            ToolSpec::new("update_customer", None, json!({"type": "object"})).unwrap(),
        ]);
        let typed = OpenAiResponsesOptions::default()
            .with_function_tool_options(
                "lookup_customer",
                OpenAiFunctionToolOptions::default()
                    .with_namespace(OpenAiToolNamespace::new("crm", "Description A")),
            )
            .with_function_tool_options(
                "update_customer",
                OpenAiFunctionToolOptions::default()
                    .with_namespace(OpenAiToolNamespace::new("crm", "Description B")),
            );
        let call_options = CallOptions::default()
            .with_provider_options_for(&model, &typed)
            .unwrap();
        let merged = model
            .runtime
            .merge_options_for(&model, OpenAiApiMode::Responses, &call_options)
            .unwrap();
        let error = model.http_body(&request, false, merged).unwrap_err();

        assert_eq!(error.kind(), ErrorKind::InvalidInput);
        assert!(!error.to_string().contains("Description A"));
        assert!(!format!("{error:?}").contains("Description B"));
    }

    #[test]
    fn raw_extensions_on_known_hosted_tools_reach_the_final_wire() {
        let provider = provider();
        let model = provider.responses(GPT_5_6_SOL).unwrap();
        let raw_tool = OpenAiResponsesTool::raw(json!({
            "type": "local_shell",
            "future_option": {"enabled": true},
        }))
        .unwrap();
        let typed = OpenAiResponsesOptions::default().with_tool(raw_tool);
        let call_options = CallOptions::default()
            .with_provider_options_for(&model, &typed)
            .unwrap();
        let merged = model
            .runtime
            .merge_options_for(&model, OpenAiApiMode::Responses, &call_options)
            .unwrap();
        let body = model.http_body(&request(), false, merged).unwrap();

        assert_eq!(body["tools"][0]["type"], "local_shell");
        assert_eq!(body["tools"][0]["future_option"]["enabled"], true);
    }

    #[test]
    fn mode_descriptors_use_protocol_specific_provenance() {
        let provider = provider();
        let responses = provider.responses(GPT_5_6_SOL).unwrap();
        let chat = provider.chat_completions(GPT_5_6_SOL).unwrap();

        assert_eq!(responses.descriptor().protocol(), Some("openai.responses"));
        assert_eq!(chat.descriptor().protocol(), Some("openai"));
    }

    #[tokio::test]
    async fn tool_suppression_removes_local_default_and_call_tools_in_both_modes() {
        let server = MockServer::start().await;
        for (target, response) in [
            (
                "/v1/responses",
                json!({
                    "id": "resp_suppressed",
                    "model": GPT_5_6_SOL,
                    "status": "completed",
                    "output": [{"id": "msg_suppressed", "type": "message", "role": "assistant",
                        "content": [{"type": "output_text", "text": "ok"}]}]
                }),
            ),
            (
                "/v1/chat/completions",
                json!({
                    "id": "chat_suppressed",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]
                }),
            ),
        ] {
            Mock::given(method("POST"))
                .and(path(target))
                .respond_with(ResponseTemplate::new(200).set_body_json(response))
                .expect(1)
                .mount(&server)
                .await;
        }
        let provider = OpenAiProvider::builder(OpenAiCredential::unauthenticated())
            .with_endpoint(EndpointConfig::local_explicit(format!("{}/v1", server.uri())).unwrap())
            .with_replay_domain(ReplayDomain::custom(
                ReplayDomainId::new("tool-suppression").unwrap(),
            ))
            .with_responses_defaults(OpenAiResponsesOptions {
                parallel_tool_calls: Some(true),
                max_tool_calls: Some(3),
                tools: vec![
                    OpenAiResponsesTool::web_search(),
                    OpenAiResponsesTool::web_search_2025_08_26(),
                    OpenAiResponsesTool::web_search_preview(),
                    OpenAiResponsesTool::file_search(vec!["vs_fixture".into()]),
                    OpenAiResponsesTool::code_interpreter(),
                    OpenAiResponsesTool::Computer,
                    OpenAiResponsesTool::image_generation(),
                    OpenAiResponsesTool::mcp(OpenAiMcpTool::server(
                        "fixture",
                        "https://example.com/mcp",
                    )),
                    OpenAiResponsesTool::local_shell(),
                    OpenAiResponsesTool::Shell(OpenAiShellTool::default()),
                    OpenAiResponsesTool::apply_patch(),
                    OpenAiResponsesTool::ToolSearch(OpenAiToolSearchTool::server()),
                    OpenAiResponsesTool::programmatic_tool_calling(),
                ],
                ..OpenAiResponsesOptions::default()
            })
            .with_chat_completions_defaults(OpenAiChatCompletionsOptions {
                parallel_tool_calls: Some(true),
                ..OpenAiChatCompletionsOptions::default()
            })
            .build()
            .unwrap();
        let request = request()
            .with_tools([ToolSpec::new("lookup", None, json!({"type": "object"})).unwrap()])
            .with_tool_choice(siumai_core::ToolChoice::Named {
                name: "lookup".to_string(),
            });
        let responses = provider.responses(GPT_5_6_SOL).unwrap();
        assert!(responses.supports_tool_suppression());
        let options = CallOptions::default()
            .with_tools_disabled(true)
            .with_provider_options_for(
                &responses,
                &OpenAiResponsesOptions::default()
                    .with_tool(OpenAiResponsesTool::raw(json!({"type": "future_tool"})).unwrap())
                    .with_function_tool_options(
                        "lookup",
                        OpenAiFunctionToolOptions::default().with_strict(true),
                    ),
            )
            .unwrap();
        let provenance = ProviderProvenance::from_scope(
            responses.descriptor().scope(),
            responses.model_id().clone(),
        )
        .unwrap();
        let tool = json!({"type": "function", "name": "lookup", "parameters": {"type": "object"}});
        for (data, message) in [
            (
                json!({"type": "tool_search_output", "call_id": "search-1", "tools": [tool]}),
                "cannot replay tool_search_output items when tools are disabled",
            ),
            (
                json!({"type": "additional_tools", "role": "developer", "tools": [tool]}),
                "cannot replay additional_tools items when tools are disabled",
            ),
            (
                json!({"type": "mcp_list_tools", "id": "list-1", "server_label": "example", "tools": []}),
                "cannot replay mcp_list_tools items when tools are disabled",
            ),
            (
                json!({"type": "item_reference", "id": "history-1"}),
                "cannot replay item_reference items when tools are disabled",
            ),
            (
                json!({"type": "mcp_approval_response", "approval_request_id": "approval-1", "approve": true}),
                "cannot approve an MCP tool call when tools are disabled",
            ),
        ] {
            let item =
                OpaqueProviderItem::new(provenance.clone(), OPENAI_RESPONSES_OPAQUE_KIND, data)
                    .unwrap();
            let mut replay = request.clone();
            replay.messages.push(Message::new(
                MessageRole::Assistant,
                [ContentPart::ProviderOpaque(item)],
            ));
            let error = responses
                .generate(replay.clone(), options.clone())
                .await
                .unwrap_err();
            assert_eq!(error.kind(), ErrorKind::Unsupported);
            assert_eq!(error.message(), message);
            let Err(error) = responses.stream(replay, options.clone()).await else {
                panic!("tools-disabled stream accepted history that can load or activate tools");
            };
            assert_eq!(error.kind(), ErrorKind::Unsupported);
            assert_eq!(error.message(), message);
        }
        assert!(server.received_requests().await.unwrap().is_empty());

        let mut replay = request.clone();
        replay.messages.extend([
            Message::new(
                MessageRole::Assistant,
                [ContentPart::ToolCall(
                    ToolCall::local("call-1", "lookup", json!({})).unwrap(),
                )],
            ),
            Message::tool_result(ToolResult {
                call_id: "call-1".to_string(),
                name: "lookup".to_string(),
                outcome: ToolOutcome::Success {
                    value: json!({"ok": true}),
                },
            }),
        ]);
        let response = responses.generate(replay, options).await.unwrap();
        assert_eq!(response.output_text().as_deref(), Some("ok"));

        let chat = provider.chat_completions(GPT_5_6_SOL).unwrap();
        assert!(chat.supports_tool_suppression());
        let options = CallOptions::default()
            .with_tools_disabled(true)
            .with_provider_options_for(
                &chat,
                &OpenAiChatCompletionsOptions::default().with_web_search(
                    OpenAiChatWebSearchOptions {
                        search_context_size: Some(OpenAiWebSearchContextSize::High),
                        user_location: None,
                    },
                ),
            )
            .unwrap()
            .with_raw_provider_options_for(
                &chat,
                json!({"web_search_options": {}, "tool_choice": "auto"}),
            )
            .unwrap();
        let response = chat.generate(request, options).await.unwrap();
        assert_eq!(response.output_text().as_deref(), Some("ok"));
        let received = server.received_requests().await.unwrap();
        assert_eq!(received.len(), 2);
        for request in received {
            let body: Value = serde_json::from_slice(&request.body).unwrap();
            if request.url.path() == "/v1/responses" {
                assert!(body["input"].as_array().unwrap().iter().any(|item| {
                    item["type"] == "function_call_output" && item["call_id"] == "call-1"
                }));
            }
            for field in [
                "tools",
                "tool_choice",
                "parallel_tool_calls",
                "max_tool_calls",
                "web_search_options",
            ] {
                assert!(body.get(field).is_none(), "{field}");
            }
        }
    }

    #[tokio::test]
    async fn chat_direct_uses_the_shared_kernel_without_losing_wire_or_usage() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "chat-direct",
                "model": GPT_5_6_SOL,
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "direct kernel"},
                    "finish_reason": "stop"
                }],
                "usage": {
                    "prompt_tokens": 2,
                    "completion_tokens": 3,
                    "total_tokens": 5
                }
            })))
            .expect(1)
            .mount(&server)
            .await;

        let model = provider_for(&server)
            .await
            .chat_completions(GPT_5_6_SOL)
            .unwrap();
        let response = model
            .generate(request(), CallOptions::default())
            .await
            .unwrap();

        assert!(
            response
                .content()
                .iter()
                .any(|part| matches!(part, ContentPart::Text { text } if text == "direct kernel"))
        );
        assert_eq!(response.usage().input_tokens.value(), Some(2));
        assert_eq!(response.usage().output_tokens.value(), Some(3));

        let requests = server.received_requests().await.unwrap();
        let body: Value = serde_json::from_slice(&requests[0].body).unwrap();
        assert_eq!(body["model"], GPT_5_6_SOL);
        assert_eq!(body["messages"][0]["content"], "hello");
        assert_eq!(body.get("stream"), Some(&Value::Bool(false)));
    }

    #[tokio::test]
    async fn openai_provider_emits_the_common_attempt_sequence() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "chat-observed",
                "model": GPT_5_6_SOL,
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "observed"},
                    "finish_reason": "stop"
                }]
            })))
            .mount(&server)
            .await;
        let observer = Arc::new(RecordingObserver::default());
        let settings = siumai_transport::ProviderHttpTransportSettings::default()
            .with_observer(observer.clone());
        let provider = OpenAiProvider::builder(OpenAiCredential::unauthenticated())
            .with_endpoint(EndpointConfig::local_explicit(format!("{}/v1", server.uri())).unwrap())
            .with_replay_domain(ReplayDomain::custom(
                ReplayDomainId::new("openai-observer-test").unwrap(),
            ))
            .with_http_transport_settings(settings)
            .build()
            .unwrap();

        provider
            .chat_completions(GPT_5_6_SOL)
            .unwrap()
            .generate(request(), CallOptions::default())
            .await
            .unwrap();

        let events = observer.events.lock().unwrap();
        assert_eq!(events.len(), 4);
        assert!(matches!(
            events[0],
            TransportEvent::AttemptBudgetResolved { .. }
        ));
        assert!(matches!(events[1], TransportEvent::AttemptStarted { .. }));
        assert!(matches!(
            events[2],
            TransportEvent::ResponseHeadReceived { .. }
        ));
        assert!(matches!(
            events[3],
            TransportEvent::AttemptLoopFinished { .. }
        ));
        assert!(
            events
                .iter()
                .all(|event| event.call_id() == events[0].call_id())
        );
    }

    #[tokio::test]
    async fn chat_stream_keeps_late_usage_before_one_done_terminal() {
        let server = MockServer::start().await;
        let body = concat!(
            "data: {\"id\":\"chat-stream\",\"model\":\"gpt-5.6-sol\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"stream kernel\"},\"finish_reason\":\"stop\"}]}\n\n",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":4,\"completion_tokens\":5,\"total_tokens\":9}}\n\n",
            "data: [DONE]\n\n"
        );
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(body),
            )
            .expect(1)
            .mount(&server)
            .await;

        let model = provider_for(&server)
            .await
            .chat_completions(GPT_5_6_SOL)
            .unwrap();
        let events = model
            .stream(request(), CallOptions::default())
            .await
            .unwrap()
            .collect::<Vec<_>>()
            .await;

        assert_eq!(
            events
                .iter()
                .filter(|event| event.terminal().is_some())
                .count(),
            1
        );
        assert!(events.iter().any(
            |event| matches!(event, LanguageStreamEvent::TextDelta { delta, .. } if delta == "stream kernel")
        ));
        assert!(matches!(
            events.last(),
            Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }))
                if response.usage().input_tokens.value() == Some(4)
                    && response.usage().output_tokens.value() == Some(5)
        ));

        let requests = server.received_requests().await.unwrap();
        let request_body: Value = serde_json::from_slice(&requests[0].body).unwrap();
        assert_eq!(request_body["stream"], true);
        assert_eq!(request_body["stream_options"]["include_usage"], true);
    }

    #[tokio::test]
    async fn background_creation_preserves_non_terminal_native_response() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "resp_background",
                "created_at": 1,
                "model": "gpt-5.6-sol",
                "status": "queued",
                "output": []
            })))
            .expect(1)
            .mount(&server)
            .await;

        let model = provider_for(&server).await.responses(GPT_5_6_SOL).unwrap();
        let background = model
            .create_background(request(), CallOptions::default())
            .await
            .unwrap();
        assert_eq!(background.resource().status.as_str(), "queued");

        let requests = server.received_requests().await.unwrap();
        let body: Value = serde_json::from_slice(&requests[0].body).unwrap();
        assert_eq!(body["background"], true);
        assert_eq!(body["model"], GPT_5_6_SOL);
    }

    #[tokio::test]
    async fn native_generation_pairs_lossless_and_portable_views_from_one_request() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "resp_native",
                "created_at": 1,
                "model": "gpt-5.6-sol",
                "status": "completed",
                "output": [
                    {
                        "id": "msg_native",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{
                            "type": "output_text",
                            "text": "hello from native",
                            "annotations": []
                        }]
                    },
                    {
                        "id": "future_native",
                        "type": "future_provider_tool_call",
                        "status": "completed",
                        "private_payload": "native-secret"
                    }
                ],
                "usage": null,
                "error": null,
                "incomplete_details": null,
                "reasoning": null
            })))
            .expect(1)
            .mount(&server)
            .await;

        let model = provider_for(&server).await.responses(GPT_5_6_SOL).unwrap();
        let response = model
            .generate_native(request(), CallOptions::default())
            .await
            .unwrap();
        assert_eq!(response.native().output.len(), 2);
        assert!(
            response.portable().unwrap().content().iter().any(
                |part| matches!(part, ContentPart::Text { text } if text == "hello from native")
            )
        );
        assert!(!format!("{response:?}").contains("native-secret"));
    }

    #[tokio::test]
    async fn native_generation_preserves_failed_resource_and_portable_error() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "id": "resp_failed_native",
                "created_at": 1,
                "model": "gpt-5.6-sol",
                "status": "failed",
                "output": [
                    {
                        "id": "msg_partial",
                        "type": "message",
                        "role": "assistant",
                        "status": "incomplete",
                        "content": [{
                            "type": "output_text",
                            "text": "bounded partial",
                            "annotations": []
                        }]
                    },
                    {
                        "id": "call_unsafe",
                        "type": "function_call",
                        "status": "incomplete",
                        "call_id": "call_unsafe",
                        "name": "must_not_execute",
                        "arguments": "{\"unsafe\":true}"
                    }
                ],
                "usage": {"input_tokens": 7, "output_tokens": 3, "total_tokens": 10},
                "error": {"code": "server_error", "message": "provider detail"},
                "incomplete_details": null,
                "reasoning": null
            })))
            .expect(1)
            .mount(&server)
            .await;

        let model = provider_for(&server).await.responses(GPT_5_6_SOL).unwrap();
        let response = model
            .generate_native(request(), CallOptions::default())
            .await
            .unwrap();
        assert_eq!(response.native().status.as_str(), "failed");
        assert_eq!(response.native().output.len(), 2);
        let error = response.portable().unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Unavailable);
        assert_eq!(error.context().operation, Some(ModelOperation::Generate));
        let partial = error.partial().expect("bounded portable partial output");
        assert!(matches!(
            partial.content(),
            [siumai_core::PartialLanguageOutputPart::Text { text }] if text == "bounded partial"
        ));
        assert_eq!(partial.usage().input_tokens.value(), Some(7));
    }

    #[tokio::test]
    async fn native_stream_projects_to_portable_without_a_second_request() {
        let server = MockServer::start().await;
        let created = json!({
            "type": "response.created",
            "sequence_number": 0,
            "response": {
                "id": "resp_stream_native",
                "created_at": 1,
                "model": "gpt-5.6-sol",
                "status": "in_progress",
                "output": [],
                "usage": null,
                "error": null,
                "incomplete_details": null,
                "reasoning": null
            }
        });
        let completed = json!({
            "type": "response.completed",
            "sequence_number": 1,
            "response": {
                "id": "resp_stream_native",
                "created_at": 1,
                "model": "gpt-5.6-sol",
                "status": "completed",
                "output": [{
                    "id": "msg_stream_native",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{
                        "type": "output_text",
                        "text": "one request",
                        "annotations": []
                    }]
                }],
                "usage": null,
                "error": null,
                "incomplete_details": null,
                "reasoning": null
            }
        });
        let body = format!("data: {created}\n\ndata: {completed}\n\n");
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(body),
            )
            .expect(1)
            .mount(&server)
            .await;

        let model = provider_for(&server).await.responses(GPT_5_6_SOL).unwrap();
        let frames = model
            .stream_native(request(), CallOptions::default())
            .await
            .unwrap()
            .collect::<Vec<_>>()
            .await;
        let mut events = Vec::new();
        for frame in frames {
            let frame = frame.unwrap();
            if frame.is_terminal() {
                assert!(frame.replay_status().is_available());
            }
            events.extend(frame.into_portable_events());
        }
        assert_eq!(
            events
                .iter()
                .filter(|event| event.terminal().is_some())
                .count(),
            1
        );
        assert!(matches!(
            events.last(),
            Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }))
                if response.content().iter().any(
                    |part| matches!(part, ContentPart::Text { text } if text == "one request")
                )
        ));
    }

    #[tokio::test]
    async fn responses_stream_cancellation_preempts_buffered_terminal_frames() {
        let server = MockServer::start().await;
        let created = json!({
            "type": "response.created",
            "sequence_number": 0,
            "response": {
                "id": "resp_cancelled",
                "created_at": 1,
                "model": GPT_5_6_SOL,
                "status": "in_progress",
                "output": [],
                "usage": null,
                "error": null,
                "incomplete_details": null,
                "reasoning": null
            }
        });
        let completed = json!({
            "type": "response.completed",
            "sequence_number": 1,
            "response": {
                "id": "resp_cancelled",
                "created_at": 1,
                "model": GPT_5_6_SOL,
                "status": "completed",
                "output": [],
                "usage": null,
                "error": null,
                "incomplete_details": null,
                "reasoning": null
            }
        });
        let body = format!("data: {created}\n\ndata: {completed}\n\n");
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(body),
            )
            .expect(2)
            .mount(&server)
            .await;

        let model = provider_for(&server).await.responses(GPT_5_6_SOL).unwrap();

        let native_cancellation = Cancellation::new();
        let mut native = model
            .stream_native(
                request(),
                CallOptions::default().with_cancellation(native_cancellation.clone()),
            )
            .await
            .unwrap();
        assert!(!native.next().await.unwrap().unwrap().is_terminal());
        native_cancellation.cancel();
        let error = native.next().await.unwrap().unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Cancelled);
        assert_eq!(error.message(), "call cancelled");
        assert!(native.next().await.is_none());

        let portable_cancellation = Cancellation::new();
        let mut portable = model
            .stream(
                request(),
                CallOptions::default().with_cancellation(portable_cancellation.clone()),
            )
            .await
            .unwrap();
        assert!(matches!(
            portable.next().await,
            Some(LanguageStreamEvent::Started { .. })
        ));
        portable_cancellation.cancel();
        assert!(matches!(
            portable.next().await,
            Some(LanguageStreamEvent::Terminal(StreamTerminal::Cancelled { reason, .. }))
                if reason == "call cancelled"
        ));
        assert!(portable.next().await.is_none());
    }

    #[tokio::test]
    async fn responses_stream_maps_unexpected_eof_for_native_and_portable_routes() {
        let server = MockServer::start().await;
        let created = json!({
            "type": "response.created",
            "sequence_number": 0,
            "response": {
                "id": "resp_eof",
                "created_at": 1,
                "model": GPT_5_6_SOL,
                "status": "in_progress",
                "output": [],
                "usage": null,
                "error": null,
                "incomplete_details": null,
                "reasoning": null
            }
        });
        Mock::given(method("POST"))
            .and(path("/v1/responses"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(format!("data: {created}\n\n")),
            )
            .expect(2)
            .mount(&server)
            .await;

        let model = provider_for(&server).await.responses(GPT_5_6_SOL).unwrap();
        let native = model
            .stream_native(request(), CallOptions::default())
            .await
            .unwrap()
            .collect::<Vec<_>>()
            .await;
        assert_eq!(native.len(), 2);
        assert!(!native[0].as_ref().unwrap().is_terminal());
        assert_eq!(
            native[1].as_ref().unwrap_err().kind(),
            ErrorKind::UnexpectedEof
        );

        let portable = model
            .stream(request(), CallOptions::default())
            .await
            .unwrap()
            .collect::<Vec<_>>()
            .await;
        assert!(matches!(
            portable.first(),
            Some(LanguageStreamEvent::Started { .. })
        ));
        assert!(matches!(
            portable.last(),
            Some(LanguageStreamEvent::Terminal(StreamTerminal::Failed { error, .. }))
                if error.kind() == ErrorKind::UnexpectedEof
        ));
        assert_eq!(
            portable
                .iter()
                .filter(|event| event.terminal().is_some())
                .count(),
            1
        );
    }

    #[test]
    fn responses_preserve_encodable_intent_and_reject_unencodable_fields() {
        let provider = provider();
        let model = provider.responses(GPT_5_6_SOL).unwrap();
        let mut caller_request = request();
        caller_request.generation.temperature = Some(0.7);
        caller_request.generation.top_p = Some(0.9);
        let typed = OpenAiResponsesOptions {
            top_logprobs: Some(5),
            ..OpenAiResponsesOptions::default()
        };
        let call_options = CallOptions::default()
            .with_provider_options_for(&model, &typed)
            .unwrap();
        let merged = model
            .runtime
            .merge_options_for(&model, OpenAiApiMode::Responses, &call_options)
            .unwrap();

        let normalized_request =
            normalize_request(OpenAiApiMode::Responses, caller_request).unwrap();

        assert_eq!(normalized_request.generation.temperature, Some(0.7));
        assert_eq!(normalized_request.generation.top_p, Some(0.9));
        assert_eq!(merged.wire["top_logprobs"], 5);

        let mut with_seed = request();
        with_seed.generation.seed = Some(42);
        let error = normalize_request(OpenAiApiMode::Responses, with_seed).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);

        let mut with_stop = request();
        with_stop.generation.stop_sequences = vec!["stop".to_string()];
        let error = normalize_request(OpenAiApiMode::Responses, with_stop).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);

        let body = model
            .http_body(&normalized_request, false, merged)
            .expect("encodable caller intent reaches the Responses request");
        assert_eq!(body["temperature"], 0.7);
        assert_eq!(body["top_p"], 0.9);
        assert_eq!(body["top_logprobs"], 5);
    }

    #[test]
    fn responses_options_wire_include_obfuscation_and_system_message_mode() {
        let model = provider().responses(GPT_5_6_SOL).unwrap();
        let typed = OpenAiResponsesOptions::new()
            .with_include_obfuscation(false)
            .with_system_message_mode(
                siumai_protocol_openai::responses::SystemMessageMode::Instructions,
            );
        let call = CallOptions::default()
            .with_provider_options_for(&model, &typed)
            .unwrap();
        let request =
            LanguageRequest::new(vec![Message::system("Be concise."), Message::user("hello")]);

        let (req, merged) = prepare_request(
            &model.runtime,
            &model,
            OpenAiApiMode::Responses,
            request.clone(),
            &call,
        )
        .unwrap();
        let stream_body = model.http_body(&req, true, merged).unwrap();
        assert_eq!(stream_body["instructions"], "Be concise.");
        assert_eq!(stream_body["input"].as_array().unwrap().len(), 1);
        assert_eq!(stream_body["stream_options"]["include_obfuscation"], false);
        assert!(stream_body.get("system_message_mode").is_none());

        let (req, merged) = prepare_request(
            &model.runtime,
            &model,
            OpenAiApiMode::Responses,
            request,
            &call,
        )
        .unwrap();
        let buffered_body = model.http_body(&req, false, merged).unwrap();
        assert!(buffered_body.get("stream_options").is_none());
    }

    #[test]
    fn official_prompt_cache_breakpoint_guard_rejects_known_incompatible_models_only() {
        use crate::configured::catalog::{GPT_5_4, GPT_6_3_ASTRA};

        let official = OpenAiProvider::builder(OpenAiCredential::api_key("test-api-key"))
            .build()
            .unwrap();
        let _skills = official.skills();

        let shared_breakpoint = request_with_cache_markers(1);
        let responses_ttl_breakpoint = LanguageRequest::new(vec![Message::new(
            MessageRole::User,
            [MessagePart::text("prefix")
                .with_provider_annotation(
                    &super::super::responses_content::OpenAiResponsesContentOptions::new()
                        .with_cache_ttl(OpenAiPromptCacheTtl::ThirtyMinutes),
                )
                .unwrap()],
        )]);

        for incompatible in [GPT_5_5, GPT_5_4, "gpt-4o", "o3"] {
            let responses = official.responses(incompatible).unwrap();
            let err = prepare_request(
                &responses.runtime,
                &responses,
                OpenAiApiMode::Responses,
                shared_breakpoint.clone(),
                &CallOptions::default(),
            )
            .err()
            .unwrap();
            assert_eq!(err.kind(), ErrorKind::InvalidInput, "{incompatible}");

            let ttl_err = prepare_request(
                &responses.runtime,
                &responses,
                OpenAiApiMode::Responses,
                responses_ttl_breakpoint.clone(),
                &CallOptions::default(),
            )
            .err()
            .unwrap();
            assert_eq!(ttl_err.kind(), ErrorKind::InvalidInput, "{incompatible}");

            let chat = official.chat_completions(incompatible).unwrap();
            let chat_err = prepare_request(
                &chat.runtime,
                &chat,
                OpenAiApiMode::ChatCompletions,
                shared_breakpoint.clone(),
                &CallOptions::default(),
            )
            .err()
            .unwrap();
            assert_eq!(chat_err.kind(), ErrorKind::InvalidInput, "{incompatible}");
        }

        for allowed in [GPT_5_6_SOL, GPT_6_3_ASTRA, "gpt-7-future"] {
            let responses = official.responses(allowed).unwrap();
            assert!(
                prepare_request(
                    &responses.runtime,
                    &responses,
                    OpenAiApiMode::Responses,
                    shared_breakpoint.clone(),
                    &CallOptions::default(),
                )
                .is_ok(),
                "{allowed}"
            );
        }
    }
}
