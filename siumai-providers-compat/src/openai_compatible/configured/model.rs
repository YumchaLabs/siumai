use std::sync::Arc;

use async_trait::async_trait;
use siumai_core::stream::established_stream;
use siumai_core::{
    CallOptions, Error, ErrorContext, ErrorKind, LanguageCallError, LanguageModel, LanguageRequest,
    LanguageResponse, LanguageStream, LanguageStreamEvent, Model, ModelDescriptor, ModelFamily,
    ModelId, ModelOperation, ProviderOptionError, ProviderScope, StreamTerminal, Warning,
};
use siumai_protocol_openai::chat_completions::ChatCompletionsDialect;
use siumai_protocol_openai::responses::{
    RESPONSES_TARGET, ResponsesWireDialect, validate_tools_disabled_input,
};
use siumai_transport::{RequestHeaders, RequestTarget};

use crate::internal::http::language::{contextualize_terminal_error, model_error_context};

use super::codec_policy::{ChatCodecPolicy, CompatibleStreamDecoder, ResponsesCodecPolicy};
use super::execution::{
    DirectDecoder, DirectResponse, ExecutionContext, PreparedCall, PreparedJsonBody,
    SseStreamDecoder, StreamResponseContext, execute_direct, execute_sse,
};
use super::mode::OpenAiCompatibleApiMode;
use super::profile::LanguageModeProfile;
use super::provider::{CompatibleCallOptions, ProviderRuntime, is_tool_option};

/// Lightweight language model handle sharing one configured provider runtime.
#[derive(Clone)]
pub struct OpenAiCompatibleLanguageModel {
    pub(crate) runtime: Arc<ProviderRuntime>,
    mode: LanguageModeProfile,
    descriptor: ModelDescriptor,
}

impl OpenAiCompatibleLanguageModel {
    pub(crate) fn new(
        runtime: Arc<ProviderRuntime>,
        mode: LanguageModeProfile,
        model: ModelId,
    ) -> Self {
        let descriptor = ModelDescriptor::from_scope(
            mode.scope().clone(),
            model,
            ModelFamily::Language,
            runtime.instance_id.clone(),
        );
        Self {
            runtime,
            mode,
            descriptor,
        }
    }

    pub const fn api_mode(&self) -> OpenAiCompatibleApiMode {
        self.mode.api_mode()
    }

    fn prepare_call(
        &self,
        mut request: LanguageRequest,
        options: &CallOptions,
        stream: bool,
    ) -> Result<(EncodedCall, CompatibleDecoder), Error> {
        let tools_disabled = options.tools_disabled();
        if tools_disabled {
            if let Some(message) = self.runtime.profile.tool_suppression_error(self.model_id()) {
                return Err(Error::unsupported(message));
            }
            suppress_tools(&mut request);
        }
        let mode = self.api_mode();
        let model = self.model_id();
        let CompatibleCallOptions { typed, raw } = self
            .runtime
            .options_for(self, mode, options)
            .map_err(|source| option_error(mode, source))?;

        let (target, body, headers, warnings, decoder) = match &self.mode {
            LanguageModeProfile::ChatCompletions {
                scope,
                dialect,
                codec_policy,
            } => {
                let mut prepared = codec_policy.prepare(model, request, dialect.clone(), typed)?;
                if tools_disabled {
                    suppress_tools(&mut prepared.request);
                    prepared.extra.retain(|field, _| !is_tool_option(field));
                }
                let mut body = codec_policy.encode_request(scope, model, &prepared, stream)?;
                codec_policy
                    .apply_raw_body_overlay(&mut body, raw.as_ref())
                    .map_err(|source| option_error(mode, source))?;
                if tools_disabled && let Some(body) = body.as_object_mut() {
                    body.retain(|field, _| !is_tool_option(field));
                }
                (
                    self.runtime.chat_target.clone(),
                    body,
                    prepared.headers,
                    prepared.warnings,
                    CompatibleDecoder::Chat {
                        scope: scope.clone(),
                        model: model.clone(),
                        dialect: prepared.dialect,
                        codec_policy: codec_policy.clone(),
                    },
                )
            }
            LanguageModeProfile::Responses {
                scope,
                wire_dialect,
                codec_policy,
            } => {
                let mut prepared = codec_policy.prepare(model, request, typed)?;
                if tools_disabled {
                    suppress_tools(&mut prepared.request);
                    prepared.extra.retain(|field, _| !is_tool_option(field));
                    prepared.native_tools.clear();
                    prepared.function_tools.clear();
                }
                let mut body = codec_policy.encode_request(scope, model, &prepared, stream)?;
                codec_policy
                    .apply_raw_body_overlay(&mut body, raw.as_ref())
                    .map_err(|source| option_error(mode, source))?;
                if tools_disabled && let Some(body) = body.as_object_mut() {
                    body.retain(|field, _| !is_tool_option(field));
                    if let Some(input) = body.get("input").and_then(serde_json::Value::as_array) {
                        validate_tools_disabled_input(input)?;
                    }
                }
                let target = RequestTarget::new(RESPONSES_TARGET)
                    .map_err(|source| request_build_error(mode, source))?;
                (
                    target,
                    body,
                    prepared.headers,
                    prepared.warnings,
                    CompatibleDecoder::Responses {
                        scope: scope.clone(),
                        model: model.clone(),
                        wire_dialect: *wire_dialect,
                        codec_policy: codec_policy.clone(),
                    },
                )
            }
        };
        Ok((
            EncodedCall {
                target,
                body,
                headers,
                warnings,
            },
            decoder,
        ))
    }

    fn prepare<D>(
        &self,
        request: LanguageRequest,
        options: CallOptions,
        operation: ModelOperation,
        decoder: impl FnOnce(CompatibleDecoder) -> D,
    ) -> Result<(PreparedCall<D>, CallOptions), Error> {
        let context = model_error_context(operation, &self.descriptor);
        let options = options
            .resolve_deadline()
            .map_err(Error::from)
            .map_err(|error| error.with_context(context.clone()))?;
        let (encoded, config) = self
            .prepare_call(request, &options, operation == ModelOperation::Stream)
            .map_err(|error| error.with_context(context.clone()))?;
        let mode = self.api_mode();
        let call = encoded
            .into_prepared(
                &self.runtime.transport,
                self.runtime.replay_safety.clone(),
                decoder(config),
                execution_context(mode, context.clone()),
            )
            .map_err(|source| request_build_error(mode, source).with_context(context))?;
        Ok((call, options))
    }
}

impl std::fmt::Debug for OpenAiCompatibleLanguageModel {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("OpenAiCompatibleLanguageModel")
            .field("mode", &self.api_mode())
            .field("descriptor", &self.descriptor)
            .finish()
    }
}

impl Model for OpenAiCompatibleLanguageModel {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }
}

#[async_trait]
impl LanguageModel for OpenAiCompatibleLanguageModel {
    fn supports_tool_suppression(&self) -> bool {
        self.runtime
            .profile
            .tool_suppression_error(self.model_id())
            .is_none()
    }

    async fn generate(
        &self,
        request: LanguageRequest,
        options: CallOptions,
    ) -> Result<LanguageResponse, LanguageCallError> {
        let (call, options) =
            self.prepare(request, options, ModelOperation::Generate, |decoder| {
                decoder
            })?;
        execute_direct(&self.runtime.transport, call, options)
            .await
            .map_err(LanguageCallError::from)?
    }

    async fn stream(
        &self,
        request: LanguageRequest,
        options: CallOptions,
    ) -> Result<LanguageStream, Error> {
        let (call, options) = self.prepare(
            request,
            options,
            ModelOperation::Stream,
            CompatibleDecoder::into_sse_decoder,
        )?;
        let cancellation = options.cancellation().clone();
        let stream = execute_sse(&self.runtime.transport, call, options).await?;
        Ok(established_stream(cancellation, move |_| stream))
    }
}

fn suppress_tools(request: &mut LanguageRequest) {
    request.tools.clear();
    request.tool_choice = None;
}

struct EncodedCall {
    target: RequestTarget,
    body: serde_json::Value,
    headers: RequestHeaders,
    warnings: Vec<Warning>,
}

impl EncodedCall {
    fn into_prepared<D>(
        self,
        transport: &siumai_transport::ProviderTransport,
        replay_safety: siumai_transport::ReplaySafety,
        decoder: D,
        context: ExecutionContext,
    ) -> Result<PreparedCall<D>, siumai_transport::RequestBuildError> {
        let body = PreparedJsonBody::new(transport, &self.body)?;
        Ok(
            PreparedCall::new(self.target, body, replay_safety, decoder, context)
                .with_headers(self.headers)
                .with_warnings(self.warnings),
        )
    }
}

enum CompatibleDecoder {
    Chat {
        scope: Arc<ProviderScope>,
        model: ModelId,
        dialect: ChatCompletionsDialect,
        codec_policy: Arc<dyn ChatCodecPolicy>,
    },
    Responses {
        scope: Arc<ProviderScope>,
        model: ModelId,
        wire_dialect: ResponsesWireDialect,
        codec_policy: Arc<dyn ResponsesCodecPolicy>,
    },
}

impl CompatibleDecoder {
    fn into_sse_decoder(self) -> CompatibleSseDecoder {
        let decoder = match self {
            Self::Chat {
                scope,
                model,
                dialect,
                codec_policy,
            } => codec_policy.stream_decoder(scope.as_ref().clone(), model, dialect),
            Self::Responses {
                scope,
                model,
                wire_dialect,
                codec_policy,
            } => codec_policy.stream_decoder(scope.as_ref().clone(), model, wire_dialect),
        };
        CompatibleSseDecoder::new(decoder)
    }
}

impl DirectDecoder for CompatibleDecoder {
    type Output = Result<LanguageResponse, LanguageCallError>;

    fn decode(self, response: DirectResponse<'_>) -> Result<Self::Output, Error> {
        match self {
            Self::Chat {
                scope,
                model,
                dialect,
                codec_policy,
            } => codec_policy
                .decode_response(
                    &scope,
                    &model,
                    response.headers(),
                    response.body(),
                    &dialect,
                )
                .map(|response_value| Ok(append_warnings(response_value, response.warnings()))),
            Self::Responses {
                scope,
                model,
                codec_policy,
                ..
            } => Ok(codec_policy
                .decode_response(&scope, &model, response.headers(), response.body())
                .map(|response_value| append_warnings(response_value, response.warnings()))
                .map_err(|error| {
                    contextualize_call_error(error, response.error_context().clone())
                })),
        }
    }
}

struct CompatibleSseDecoder {
    inner: CompatibleStreamDecoder,
    warnings: Vec<Warning>,
    error_context: Option<ErrorContext>,
}

impl CompatibleSseDecoder {
    fn new(inner: CompatibleStreamDecoder) -> Self {
        Self {
            inner,
            warnings: Vec::new(),
            error_context: None,
        }
    }

    fn prepare_events(
        &self,
        mut events: Vec<LanguageStreamEvent>,
    ) -> Result<Vec<LanguageStreamEvent>, Error> {
        let context = self.error_context.as_ref().ok_or_else(|| {
            Error::new(
                ErrorKind::Internal,
                "compatible SSE decoder was not initialized",
            )
        })?;
        for event in &mut events {
            contextualize_terminal_error(event, context);
            attach_warnings(event, &self.warnings);
        }
        Ok(events)
    }
}

impl SseStreamDecoder for CompatibleSseDecoder {
    type Event = LanguageStreamEvent;

    fn start(&mut self, context: StreamResponseContext) -> Result<(), Error> {
        self.inner
            .set_response_diagnostics(context.diagnostics().clone());
        self.warnings = context.warnings().to_vec();
        self.error_context = Some(context.error_context().clone());
        Ok(())
    }

    fn decode(&mut self, data: &str) -> Result<Vec<Self::Event>, Error> {
        let events = self.inner.decode(data)?;
        self.prepare_events(events)
    }

    fn is_terminal(&self, event: &Self::Event) -> bool {
        event.terminal().is_some()
    }

    fn finish(&mut self) -> Result<Vec<Self::Event>, Error> {
        let events = self.inner.finish()?;
        self.prepare_events(events)
    }
}

fn append_warnings(mut response: LanguageResponse, warnings: &[Warning]) -> LanguageResponse {
    if warnings.is_empty() {
        return response;
    }
    let mut combined = response.warnings().to_vec();
    combined.extend_from_slice(warnings);
    response = response.with_warnings(combined);
    response
}

fn attach_warnings(event: &mut LanguageStreamEvent, warnings: &[Warning]) {
    if warnings.is_empty() {
        return;
    }
    if let LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }) = event {
        **response = append_warnings(response.as_ref().clone(), warnings);
    }
}

fn contextualize_call_error(error: LanguageCallError, context: ErrorContext) -> LanguageCallError {
    let (error, partial) = error.into_parts();
    LanguageCallError::new(error.with_context(context), partial)
}

fn option_error(mode: OpenAiCompatibleApiMode, source: ProviderOptionError) -> Error {
    Error::new(
        ErrorKind::InvalidInput,
        match mode {
            OpenAiCompatibleApiMode::Responses => {
                "provider options are invalid for the Responses API"
            }
            OpenAiCompatibleApiMode::ChatCompletions => {
                "provider options are invalid for Chat Completions"
            }
        },
    )
    .with_source(source)
}

fn request_build_error(
    mode: OpenAiCompatibleApiMode,
    source: siumai_transport::RequestBuildError,
) -> Error {
    Error::new(
        ErrorKind::InvalidInput,
        match mode {
            OpenAiCompatibleApiMode::Responses => {
                "Responses request violates the transport contract"
            }
            OpenAiCompatibleApiMode::ChatCompletions => {
                "Chat Completions request violates the transport contract"
            }
        },
    )
    .with_source(source)
}

fn execution_context(
    mode: OpenAiCompatibleApiMode,
    error_context: ErrorContext,
) -> ExecutionContext {
    match mode {
        OpenAiCompatibleApiMode::Responses => ExecutionContext::new(
            error_context,
            "Responses request violates the transport contract",
            "provider rejected the Responses request",
            "provider returned an invalid Responses SSE stream",
        ),
        OpenAiCompatibleApiMode::ChatCompletions => ExecutionContext::new(
            error_context,
            "Chat Completions request violates the transport contract",
            "provider rejected the Chat Completions request",
            "provider returned an invalid Chat Completions SSE stream",
        ),
    }
}
