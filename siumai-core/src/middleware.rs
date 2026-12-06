//! Composable middleware pipeline for [`LanguageModel`] instances.
//!
//! Middleware wraps any concrete or erased [`LanguageModel`] while preserving
//! its [`ModelDescriptor`], Registry [`RouteId`], configured-instance identity,
//! stream cancellation, and terminal invariants.

use std::fmt;
use std::sync::Arc;
use std::time::Instant;

use async_trait::async_trait;
use futures::StreamExt;

use crate::error::Error;
use crate::language::{
    ContentPart, GenerationConfig, LanguageCallError, LanguageRequest, LanguageResponse, Message,
};
use crate::model::{LanguageModel, Model, ModelDescriptor};
use crate::options::CallOptions;
use crate::provider::RouteId;
use crate::stream::{LanguageStream, LanguageStreamEvent, StreamTerminal, established_stream};

/// Continuation representing the remaining middleware chain plus the underlying model
/// for a non-streaming [`LanguageModel::generate`] call.
pub struct NextGenerate<'a> {
    model: &'a dyn LanguageModel,
    rest: &'a [Arc<dyn LanguageModelMiddleware>],
}

impl<'a> NextGenerate<'a> {
    /// Invoke the next layer in the middleware pipeline.
    pub async fn run(
        self,
        request: LanguageRequest,
        options: CallOptions,
    ) -> Result<LanguageResponse, LanguageCallError> {
        let Some((first, tail)) = self.rest.split_first() else {
            return self.model.generate(request, options).await;
        };
        let (request, options) = first
            .transform_request(request, options, self.model.descriptor())
            .map_err(LanguageCallError::from)?;
        let next = NextGenerate {
            model: self.model,
            rest: tail,
        };
        first.wrap_generate(request, options, next).await
    }

    /// Borrow the underlying model's immutable descriptor.
    pub fn descriptor(&self) -> &ModelDescriptor {
        self.model.descriptor()
    }
}

/// Continuation representing the remaining middleware chain plus the underlying model
/// for a streaming [`LanguageModel::stream`] call.
pub struct NextStream<'a> {
    model: &'a dyn LanguageModel,
    rest: &'a [Arc<dyn LanguageModelMiddleware>],
}

impl<'a> NextStream<'a> {
    /// Invoke the next layer in the middleware pipeline.
    pub async fn run(
        self,
        request: LanguageRequest,
        options: CallOptions,
    ) -> Result<LanguageStream, Error> {
        let Some((first, tail)) = self.rest.split_first() else {
            return self.model.stream(request, options).await;
        };
        let (request, options) =
            first.transform_request(request, options, self.model.descriptor())?;
        let next = NextStream {
            model: self.model,
            rest: tail,
        };
        first.wrap_stream(request, options, next).await
    }

    /// Invoke the remaining pipeline using `generate` instead of `stream`.
    ///
    /// Used by middleware such as [`SimulateStreamingMiddleware`].
    pub async fn run_generate(
        self,
        request: LanguageRequest,
        options: CallOptions,
    ) -> Result<LanguageResponse, LanguageCallError> {
        let next = NextGenerate {
            model: self.model,
            rest: self.rest,
        };
        next.run(request, options).await
    }

    /// Borrow the underlying model's immutable descriptor.
    pub fn descriptor(&self) -> &ModelDescriptor {
        self.model.descriptor()
    }
}

/// Composable interceptor around [`LanguageModel`] generation and streaming.
///
/// Layers execute outer-to-inner in registration order: the first added layer
/// transforms the request first and observes the response last.
///
/// Middleware must never bypass transport replay safety or mutate provider
/// credentials.
#[async_trait]
pub trait LanguageModelMiddleware: Send + Sync {
    /// Optionally transform the request and call options before forwarding.
    fn transform_request(
        &self,
        request: LanguageRequest,
        options: CallOptions,
        _model: &ModelDescriptor,
    ) -> Result<(LanguageRequest, CallOptions), Error> {
        Ok((request, options))
    }

    /// Intercept a non-streaming `generate` call.
    async fn wrap_generate<'a>(
        &'a self,
        request: LanguageRequest,
        options: CallOptions,
        next: NextGenerate<'a>,
    ) -> Result<LanguageResponse, LanguageCallError> {
        next.run(request, options).await
    }

    /// Intercept a streaming `stream` call.
    async fn wrap_stream<'a>(
        &'a self,
        request: LanguageRequest,
        options: CallOptions,
        next: NextStream<'a>,
    ) -> Result<LanguageStream, Error> {
        next.run(request, options).await
    }
}

/// A [`LanguageModel`] decorated with an ordered chain of [`LanguageModelMiddleware`].
///
/// Cloning is cheap (`Arc`-backed). The wrapper preserves the inner model's
/// [`ModelDescriptor`], Registry [`RouteId`], and configured-instance identity.
#[derive(Clone)]
pub struct WrappedLanguageModel {
    inner: Arc<dyn LanguageModel>,
    middlewares: Arc<[Arc<dyn LanguageModelMiddleware>]>,
}

impl fmt::Debug for WrappedLanguageModel {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("WrappedLanguageModel")
            .field("descriptor", self.inner.descriptor())
            .field("route_id", &self.inner.route_id())
            .field("middleware_count", &self.middlewares.len())
            .finish()
    }
}

impl WrappedLanguageModel {
    /// Wrap a concrete [`LanguageModel`] with an empty middleware stack.
    pub fn new<M>(model: M) -> Self
    where
        M: LanguageModel + 'static,
    {
        Self::from_shared(Arc::new(model))
    }

    /// Wrap an already type-erased [`Arc<dyn LanguageModel>`].
    pub fn from_shared(model: Arc<dyn LanguageModel>) -> Self {
        Self {
            inner: model,
            middlewares: Arc::from([]),
        }
    }

    /// Append one middleware layer to the pipeline.
    pub fn layer<L>(self, middleware: L) -> Self
    where
        L: LanguageModelMiddleware + 'static,
    {
        self.layer_shared(Arc::new(middleware))
    }

    /// Append one already shared middleware layer to the pipeline.
    pub fn layer_shared(self, middleware: Arc<dyn LanguageModelMiddleware>) -> Self {
        let mut next = Vec::with_capacity(self.middlewares.len() + 1);
        next.extend(self.middlewares.iter().cloned());
        next.push(middleware);
        Self {
            inner: self.inner,
            middlewares: Arc::from(next),
        }
    }

    /// Append a dynamic list of middleware layers to the pipeline.
    pub fn layers<I>(self, middlewares: I) -> Self
    where
        I: IntoIterator<Item = Arc<dyn LanguageModelMiddleware>>,
    {
        let mut next = self.middlewares.to_vec();
        next.extend(middlewares);
        Self {
            inner: self.inner,
            middlewares: Arc::from(next),
        }
    }

    /// Return the underlying wrapped model handle.
    pub fn inner(&self) -> &Arc<dyn LanguageModel> {
        &self.inner
    }

    /// Return the number of installed middleware layers.
    pub fn middleware_count(&self) -> usize {
        self.middlewares.len()
    }
}

/// Start wrapping a concrete [`LanguageModel`] in composable middleware layers.
pub fn wrap_language_model<M>(model: M) -> WrappedLanguageModel
where
    M: LanguageModel + 'static,
{
    WrappedLanguageModel::new(model)
}

/// Start wrapping an erased [`Arc<dyn LanguageModel>`] in composable middleware layers.
pub fn wrap_shared_language_model(model: Arc<dyn LanguageModel>) -> WrappedLanguageModel {
    WrappedLanguageModel::from_shared(model)
}

impl Model for WrappedLanguageModel {
    fn descriptor(&self) -> &ModelDescriptor {
        self.inner.descriptor()
    }

    fn route_id(&self) -> Option<&RouteId> {
        self.inner.route_id()
    }
}

#[async_trait]
impl LanguageModel for WrappedLanguageModel {
    async fn generate(
        &self,
        request: LanguageRequest,
        options: CallOptions,
    ) -> Result<LanguageResponse, LanguageCallError> {
        let next = NextGenerate {
            model: self.inner.as_ref(),
            rest: &self.middlewares,
        };
        next.run(request, options).await
    }

    async fn stream(
        &self,
        request: LanguageRequest,
        options: CallOptions,
    ) -> Result<LanguageStream, Error> {
        let next = NextStream {
            model: self.inner.as_ref(),
            rest: &self.middlewares,
        };
        next.run(request, options).await
    }
}

// ---------------------------------------------------------------------------
// Built-in middlewares
// ---------------------------------------------------------------------------

/// Applies default generation settings and optional default system instructions
/// when the incoming request leaves those fields unset.
#[derive(Debug, Clone, Default)]
pub struct DefaultSettingsMiddleware {
    generation: GenerationConfig,
    system: Option<String>,
}

impl DefaultSettingsMiddleware {
    pub fn new(generation: GenerationConfig) -> Self {
        Self {
            generation,
            system: None,
        }
    }

    pub fn with_system(mut self, system: impl Into<String>) -> Self {
        self.system = Some(system.into());
        self
    }
}

#[async_trait]
impl LanguageModelMiddleware for DefaultSettingsMiddleware {
    fn transform_request(
        &self,
        mut request: LanguageRequest,
        options: CallOptions,
        _model: &ModelDescriptor,
    ) -> Result<(LanguageRequest, CallOptions), Error> {
        if request.generation.max_output_tokens.is_none() {
            request.generation.max_output_tokens = self.generation.max_output_tokens;
        }
        if request.generation.temperature.is_none() {
            request.generation.temperature = self.generation.temperature;
        }
        if request.generation.top_p.is_none() {
            request.generation.top_p = self.generation.top_p;
        }
        if request.generation.stop_sequences.is_empty()
            && !self.generation.stop_sequences.is_empty()
        {
            request.generation.stop_sequences = self.generation.stop_sequences.clone();
        }
        if request.generation.seed.is_none() {
            request.generation.seed = self.generation.seed;
        }
        if request.generation.reasoning.is_none() {
            request.generation.reasoning = self.generation.reasoning;
        }
        if let Some(system) = &self.system {
            let has_system = request
                .messages
                .iter()
                .any(|msg| matches!(msg.role(), crate::MessageRole::System));
            if !has_system {
                request.messages.insert(0, Message::system(system.clone()));
            }
        }
        Ok((request, options))
    }
}

/// Extracts tagged reasoning blocks (such as `<think>...</think>`) emitted inside
/// text output into canonical [`ContentPart::Reasoning`] parts and
/// [`LanguageStreamEvent::ReasoningDelta`] events.
///
/// Already-native reasoning parts/events are preserved untouched. Tags split across
/// arbitrary streaming chunk boundaries are handled cleanly without dropping characters.
#[derive(Debug, Clone)]
pub struct ExtractReasoningMiddleware {
    open_tag: String,
    close_tag: String,
    start_with_reasoning: bool,
}

impl ExtractReasoningMiddleware {
    /// Extract `<think>...</think>` blocks by default.
    pub fn think() -> Self {
        Self::new("<think>", "</think>")
    }

    /// Extract reasoning delimited by custom opening and closing tags.
    pub fn new(open_tag: impl Into<String>, close_tag: impl Into<String>) -> Self {
        Self {
            open_tag: open_tag.into(),
            close_tag: close_tag.into(),
            start_with_reasoning: false,
        }
    }

    /// Treat output as starting inside a reasoning block (useful for models that
    /// omit the opening tag because the prompt template already inserted it).
    pub fn start_with_reasoning(mut self, enabled: bool) -> Self {
        self.start_with_reasoning = enabled;
        self
    }

    fn transform_response(&self, response: LanguageResponse) -> LanguageResponse {
        if self.open_tag.is_empty() || self.close_tag.is_empty() {
            return response;
        }
        let mut new_content = Vec::with_capacity(response.content().len());
        for part in response.content() {
            match part {
                ContentPart::Text { text } => {
                    let extracted = extract_tagged_reasoning(
                        text,
                        &self.open_tag,
                        &self.close_tag,
                        self.start_with_reasoning,
                    );
                    new_content.extend(extracted);
                }
                other => new_content.push(other.clone()),
            }
        }
        rebuild_response_with_content(&response, new_content)
    }
}

#[async_trait]
impl LanguageModelMiddleware for ExtractReasoningMiddleware {
    async fn wrap_generate<'a>(
        &'a self,
        request: LanguageRequest,
        options: CallOptions,
        next: NextGenerate<'a>,
    ) -> Result<LanguageResponse, LanguageCallError> {
        let response = next.run(request, options).await?;
        Ok(self.transform_response(response))
    }

    async fn wrap_stream<'a>(
        &'a self,
        request: LanguageRequest,
        options: CallOptions,
        next: NextStream<'a>,
    ) -> Result<LanguageStream, Error> {
        let cancel = options.cancellation().child();
        let upstream = next.run(request, options).await?;
        if self.open_tag.is_empty() || self.close_tag.is_empty() {
            return Ok(upstream);
        }
        let open_tag = self.open_tag.clone();
        let close_tag = self.close_tag.clone();
        let start_with_reasoning = self.start_with_reasoning;
        let middleware = self.clone();

        Ok(established_stream(cancel, move |_| {
            async_stream::stream! {
                let mut upstream = upstream;
                let mut parser = StreamingTagParser::new(
                    open_tag,
                    close_tag,
                    start_with_reasoning,
                );
                let mut reasoning_open = false;
                let mut text_open = false;
                let mut current_id = String::from("text-0");

                while let Some(event) = upstream.next().await {
                    match event {
                        LanguageStreamEvent::TextStart { id } => {
                            current_id = id;
                        }
                        LanguageStreamEvent::TextDelta { id, delta } => {
                            current_id = id;
                            for seg in parser.push(&delta) {
                                match seg {
                                    TagSegment::Reasoning(chunk) if !chunk.is_empty() => {
                                        if text_open {
                                            yield Ok(LanguageStreamEvent::TextEnd {
                                                id: current_id.clone(),
                                            });
                                            text_open = false;
                                        }
                                        if !reasoning_open {
                                            yield Ok(LanguageStreamEvent::ReasoningStart {
                                                id: format!("{current_id}-reasoning"),
                                            });
                                            reasoning_open = true;
                                        }
                                        yield Ok(LanguageStreamEvent::ReasoningDelta {
                                            id: format!("{current_id}-reasoning"),
                                            delta: chunk,
                                        });
                                    }
                                    TagSegment::Text(chunk) if !chunk.is_empty() => {
                                        if reasoning_open {
                                            yield Ok(LanguageStreamEvent::ReasoningEnd {
                                                id: format!("{current_id}-reasoning"),
                                            });
                                            reasoning_open = false;
                                        }
                                        if !text_open {
                                            yield Ok(LanguageStreamEvent::TextStart {
                                                id: current_id.clone(),
                                            });
                                            text_open = true;
                                        }
                                        yield Ok(LanguageStreamEvent::TextDelta {
                                            id: current_id.clone(),
                                            delta: chunk,
                                        });
                                    }
                                    _ => {}
                                }
                            }
                        }
                        LanguageStreamEvent::TextEnd { id } => {
                            current_id = id;
                            for seg in parser.finish() {
                                match seg {
                                    TagSegment::Reasoning(chunk) if !chunk.is_empty() => {
                                        if !reasoning_open {
                                            yield Ok(LanguageStreamEvent::ReasoningStart {
                                                id: format!("{current_id}-reasoning"),
                                            });
                                            reasoning_open = true;
                                        }
                                        yield Ok(LanguageStreamEvent::ReasoningDelta {
                                            id: format!("{current_id}-reasoning"),
                                            delta: chunk,
                                        });
                                    }
                                    TagSegment::Text(chunk) if !chunk.is_empty() => {
                                        if reasoning_open {
                                            yield Ok(LanguageStreamEvent::ReasoningEnd {
                                                id: format!("{current_id}-reasoning"),
                                            });
                                            reasoning_open = false;
                                        }
                                        if !text_open {
                                            yield Ok(LanguageStreamEvent::TextStart {
                                                id: current_id.clone(),
                                            });
                                            text_open = true;
                                        }
                                        yield Ok(LanguageStreamEvent::TextDelta {
                                            id: current_id.clone(),
                                            delta: chunk,
                                        });
                                    }
                                    _ => {}
                                }
                            }
                            if reasoning_open {
                                yield Ok(LanguageStreamEvent::ReasoningEnd {
                                    id: format!("{current_id}-reasoning"),
                                });
                                reasoning_open = false;
                            }
                            if text_open {
                                yield Ok(LanguageStreamEvent::TextEnd {
                                    id: current_id.clone(),
                                });
                                text_open = false;
                            }
                        }
                        LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }) => {
                            for seg in parser.finish() {
                                match seg {
                                    TagSegment::Reasoning(chunk) if !chunk.is_empty() => {
                                        if !reasoning_open {
                                            yield Ok(LanguageStreamEvent::ReasoningStart {
                                                id: format!("{current_id}-reasoning"),
                                            });
                                            reasoning_open = true;
                                        }
                                        yield Ok(LanguageStreamEvent::ReasoningDelta {
                                            id: format!("{current_id}-reasoning"),
                                            delta: chunk,
                                        });
                                    }
                                    TagSegment::Text(chunk) if !chunk.is_empty() => {
                                        if reasoning_open {
                                            yield Ok(LanguageStreamEvent::ReasoningEnd {
                                                id: format!("{current_id}-reasoning"),
                                            });
                                            reasoning_open = false;
                                        }
                                        if !text_open {
                                            yield Ok(LanguageStreamEvent::TextStart {
                                                id: current_id.clone(),
                                            });
                                            text_open = true;
                                        }
                                        yield Ok(LanguageStreamEvent::TextDelta {
                                            id: current_id.clone(),
                                            delta: chunk,
                                        });
                                    }
                                    _ => {}
                                }
                            }
                            if reasoning_open {
                                yield Ok(LanguageStreamEvent::ReasoningEnd {
                                    id: format!("{current_id}-reasoning"),
                                });
                                reasoning_open = false;
                            }
                            if text_open {
                                yield Ok(LanguageStreamEvent::TextEnd {
                                    id: current_id.clone(),
                                });
                                text_open = false;
                            }
                            let transformed = middleware.transform_response(*response);
                            yield Ok(LanguageStreamEvent::Terminal(StreamTerminal::Completed {
                                response: Box::new(transformed),
                            }));
                        }
                        other => {
                            yield Ok(other);
                        }
                    }
                }
            }
        }))
    }
}

/// Strips surrounding Markdown code fences (such as ```` ```json ... ``` ````)
/// from text responses. Useful for models that wrap structured JSON in prose fences.
#[derive(Debug, Clone, Copy, Default)]
pub struct ExtractJsonMiddleware;

impl ExtractJsonMiddleware {
    pub const fn new() -> Self {
        Self
    }
}

#[async_trait]
impl LanguageModelMiddleware for ExtractJsonMiddleware {
    async fn wrap_generate<'a>(
        &'a self,
        request: LanguageRequest,
        options: CallOptions,
        next: NextGenerate<'a>,
    ) -> Result<LanguageResponse, LanguageCallError> {
        let response = next.run(request, options).await?;
        let new_content = response
            .content()
            .iter()
            .map(|part| match part {
                ContentPart::Text { text } => ContentPart::Text {
                    text: strip_markdown_json_fence(text).to_string(),
                },
                other => other.clone(),
            })
            .collect();
        Ok(rebuild_response_with_content(&response, new_content))
    }
}

/// Simulates a [`LanguageStream`] by executing a non-streaming `generate` call
/// and emitting canonical stream events.
///
/// Note: because the full response is generated before the first event is emitted,
/// this middleware does not provide native time-to-first-token streaming or
/// mid-generation cost savings on cancellation.
#[derive(Debug, Clone, Copy, Default)]
pub struct SimulateStreamingMiddleware;

impl SimulateStreamingMiddleware {
    pub const fn new() -> Self {
        Self
    }
}

#[async_trait]
impl LanguageModelMiddleware for SimulateStreamingMiddleware {
    async fn wrap_stream<'a>(
        &'a self,
        request: LanguageRequest,
        options: CallOptions,
        next: NextStream<'a>,
    ) -> Result<LanguageStream, Error> {
        let cancel = options.cancellation().child();
        let response = next
            .run_generate(request, options)
            .await
            .map_err(Error::from)?;
        Ok(established_stream(cancel, move |_| {
            async_stream::stream! {
                yield Ok(LanguageStreamEvent::Started {
                    id: response.id().map(ToOwned::to_owned),
                    model: response.model().cloned(),
                });
                for (idx, part) in response.content().iter().enumerate() {
                    match part {
                        ContentPart::Text { text } => {
                            let id = format!("text-{idx}");
                            yield Ok(LanguageStreamEvent::TextStart { id: id.clone() });
                            if !text.is_empty() {
                                yield Ok(LanguageStreamEvent::TextDelta {
                                    id: id.clone(),
                                    delta: text.clone(),
                                });
                            }
                            yield Ok(LanguageStreamEvent::TextEnd { id });
                        }
                        ContentPart::Reasoning { text } => {
                            let id = format!("reasoning-{idx}");
                            yield Ok(LanguageStreamEvent::ReasoningStart { id: id.clone() });
                            if !text.is_empty() {
                                yield Ok(LanguageStreamEvent::ReasoningDelta {
                                    id: id.clone(),
                                    delta: text.clone(),
                                });
                            }
                            yield Ok(LanguageStreamEvent::ReasoningEnd { id });
                        }
                        ContentPart::ToolCall(call) => {
                            yield Ok(LanguageStreamEvent::ToolCall(call.clone()));
                        }
                        ContentPart::ToolResult(result) => {
                            yield Ok(LanguageStreamEvent::ToolResult(result.clone()));
                        }
                        ContentPart::Citation(citation) => {
                            yield Ok(LanguageStreamEvent::Citation(citation.clone()));
                        }
                        ContentPart::Refusal { reason } => {
                            yield Ok(LanguageStreamEvent::Refusal {
                                reason: reason.clone(),
                            });
                        }
                        ContentPart::ProviderOpaque(opaque) => {
                            yield Ok(LanguageStreamEvent::ProviderOpaque(opaque.clone()));
                        }
                        ContentPart::Media(_) => {}
                    }
                }
                yield Ok(LanguageStreamEvent::Terminal(StreamTerminal::Completed {
                    response: Box::new(response),
                }));
            }
        }))
    }
}

/// Emits structured, sanitized `tracing` events around model execution.
///
/// Records provider, model, API mode, latency, token counts, termination, and
/// error kind. Never logs prompts, tool arguments, credentials, or response text.
#[derive(Debug, Clone, Copy, Default)]
pub struct TracingMiddleware;

impl TracingMiddleware {
    pub const fn new() -> Self {
        Self
    }
}

#[async_trait]
impl LanguageModelMiddleware for TracingMiddleware {
    async fn wrap_generate<'a>(
        &'a self,
        request: LanguageRequest,
        options: CallOptions,
        next: NextGenerate<'a>,
    ) -> Result<LanguageResponse, LanguageCallError> {
        let descriptor = next.descriptor().clone();
        let started = Instant::now();
        let result = next.run(request, options).await;
        let elapsed_ms = started.elapsed().as_millis() as u64;
        match &result {
            Ok(response) => {
                tracing::info!(
                    target: "siumai::language",
                    provider = descriptor.provider().as_str(),
                    model = descriptor.model().as_str(),
                    api_mode = descriptor.api_mode().unwrap_or("default"),
                    elapsed_ms,
                    input_tokens = response.usage().input_tokens_opt(),
                    output_tokens = response.usage().output_tokens_opt(),
                    reasoning_tokens = response.usage().reasoning_tokens_opt(),
                    "language generate completed"
                );
            }
            Err(err) => {
                tracing::warn!(
                    target: "siumai::language",
                    provider = descriptor.provider().as_str(),
                    model = descriptor.model().as_str(),
                    api_mode = descriptor.api_mode().unwrap_or("default"),
                    elapsed_ms,
                    error_kind = ?err.kind(),
                    has_partial = err.partial().is_some(),
                    "language generate failed"
                );
            }
        }
        result
    }

    async fn wrap_stream<'a>(
        &'a self,
        request: LanguageRequest,
        options: CallOptions,
        next: NextStream<'a>,
    ) -> Result<LanguageStream, Error> {
        let descriptor = next.descriptor().clone();
        let started = Instant::now();
        let cancel = options.cancellation().child();
        match next.run(request, options).await {
            Ok(upstream) => {
                tracing::debug!(
                    target: "siumai::language",
                    provider = descriptor.provider().as_str(),
                    model = descriptor.model().as_str(),
                    api_mode = descriptor.api_mode().unwrap_or("default"),
                    establish_ms = started.elapsed().as_millis() as u64,
                    "language stream established"
                );
                Ok(established_stream(cancel, move |_| {
                    async_stream::stream! {
                        let mut upstream = upstream;
                        while let Some(event) = upstream.next().await {
                            if let LanguageStreamEvent::Terminal(terminal) = &event {
                                let elapsed_ms = started.elapsed().as_millis() as u64;
                                match terminal {
                                    StreamTerminal::Completed { response } => {
                                        tracing::info!(
                                            target: "siumai::language",
                                            provider = descriptor.provider().as_str(),
                                            model = descriptor.model().as_str(),
                                            api_mode = descriptor.api_mode().unwrap_or("default"),
                                            elapsed_ms,
                                            input_tokens = response.usage().input_tokens_opt(),
                                            output_tokens = response.usage().output_tokens_opt(),
                                            reasoning_tokens = response.usage().reasoning_tokens_opt(),
                                            "language stream completed"
                                        );
                                    }
                                    StreamTerminal::Failed { error, partial } => {
                                        tracing::warn!(
                                            target: "siumai::language",
                                            provider = descriptor.provider().as_str(),
                                            model = descriptor.model().as_str(),
                                            api_mode = descriptor.api_mode().unwrap_or("default"),
                                            elapsed_ms,
                                            error_kind = ?error.kind(),
                                            has_partial = partial.is_some(),
                                            "language stream failed"
                                        );
                                    }
                                    StreamTerminal::Cancelled { partial, .. } => {
                                        tracing::info!(
                                            target: "siumai::language",
                                            provider = descriptor.provider().as_str(),
                                            model = descriptor.model().as_str(),
                                            api_mode = descriptor.api_mode().unwrap_or("default"),
                                            elapsed_ms,
                                            has_partial = partial.is_some(),
                                            "language stream cancelled"
                                        );
                                    }
                                }
                            }
                            yield Ok(event);
                        }
                    }
                }))
            }
            Err(err) => {
                tracing::warn!(
                    target: "siumai::language",
                    provider = descriptor.provider().as_str(),
                    model = descriptor.model().as_str(),
                    api_mode = descriptor.api_mode().unwrap_or("default"),
                    elapsed_ms = started.elapsed().as_millis() as u64,
                    error_kind = ?err.kind(),
                    "language stream failed before establishment"
                );
                Err(err)
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

fn rebuild_response_with_content(
    original: &LanguageResponse,
    content: Vec<ContentPart>,
) -> LanguageResponse {
    let mut rebuilt = match LanguageResponse::new(
        original.termination().clone(),
        content,
        original.usage().clone(),
    ) {
        Ok(resp) => resp,
        Err(_) => return original.clone(),
    };
    if let Some(id) = original.id() {
        rebuilt = rebuilt.with_id(id);
    }
    if let Some(model) = original.model() {
        rebuilt = rebuilt.with_model(model.clone());
    }
    if !original.warnings().is_empty() {
        rebuilt = rebuilt.with_warnings(original.warnings().to_vec());
    }
    if !original.provider_metadata().is_empty() {
        rebuilt = rebuilt.with_provider_metadata(original.provider_metadata().clone());
    }
    rebuilt
}

#[derive(Debug, PartialEq, Eq)]
enum TagSegment {
    Reasoning(String),
    Text(String),
}

struct StreamingTagParser {
    open_tag: String,
    close_tag: String,
    in_reasoning: bool,
    buffer: String,
}

impl StreamingTagParser {
    fn new(open_tag: String, close_tag: String, start_with_reasoning: bool) -> Self {
        Self {
            open_tag,
            close_tag,
            in_reasoning: start_with_reasoning,
            buffer: String::new(),
        }
    }

    fn push(&mut self, delta: &str) -> Vec<TagSegment> {
        self.buffer.push_str(delta);
        let mut out = Vec::new();
        loop {
            let target = if self.in_reasoning {
                self.close_tag.as_str()
            } else {
                self.open_tag.as_str()
            };
            if let Some(pos) = self.buffer.find(target) {
                let prefix = self.buffer[..pos].to_string();
                self.buffer.drain(..pos + target.len());
                if !prefix.is_empty() {
                    out.push(if self.in_reasoning {
                        TagSegment::Reasoning(prefix)
                    } else {
                        TagSegment::Text(prefix)
                    });
                }
                self.in_reasoning = !self.in_reasoning;
            } else {
                let keep = trailing_prefix_len(&self.buffer, target);
                let flush_len = self.buffer.len() - keep;
                if flush_len > 0 {
                    let prefix = self.buffer[..flush_len].to_string();
                    self.buffer.drain(..flush_len);
                    out.push(if self.in_reasoning {
                        TagSegment::Reasoning(prefix)
                    } else {
                        TagSegment::Text(prefix)
                    });
                }
                break;
            }
        }
        out
    }

    fn finish(&mut self) -> Vec<TagSegment> {
        if self.buffer.is_empty() {
            return Vec::new();
        }
        let rem = std::mem::take(&mut self.buffer);
        vec![if self.in_reasoning {
            TagSegment::Reasoning(rem)
        } else {
            TagSegment::Text(rem)
        }]
    }
}

/// Returns the length of the longest suffix of `haystack` that is a proper prefix
/// of `needle`, respecting UTF-8 char boundaries.
fn trailing_prefix_len(haystack: &str, needle: &str) -> usize {
    let max_check = haystack.len().min(needle.len().saturating_sub(1));
    for len in (1..=max_check).rev() {
        let start = haystack.len() - len;
        if haystack.is_char_boundary(start) && needle.starts_with(&haystack[start..]) {
            return len;
        }
    }
    0
}

fn extract_tagged_reasoning(
    text: &str,
    open_tag: &str,
    close_tag: &str,
    start_with_reasoning: bool,
) -> Vec<ContentPart> {
    let mut parser = StreamingTagParser::new(
        open_tag.to_string(),
        close_tag.to_string(),
        start_with_reasoning,
    );
    let mut segments = parser.push(text);
    segments.extend(parser.finish());
    let mut parts = Vec::new();
    for seg in segments {
        match seg {
            TagSegment::Reasoning(r) => {
                let trimmed = r.trim();
                if !trimmed.is_empty() {
                    parts.push(ContentPart::Reasoning {
                        text: trimmed.to_string(),
                    });
                }
            }
            TagSegment::Text(t) => {
                let trimmed = if parts.is_empty() {
                    t.as_str()
                } else {
                    t.trim_start()
                };
                if !trimmed.is_empty() {
                    parts.push(ContentPart::Text {
                        text: trimmed.to_string(),
                    });
                }
            }
        }
    }
    parts
}

fn strip_markdown_json_fence(input: &str) -> &str {
    let trimmed = input.trim();
    if let Some(rest) = trimmed.strip_prefix("```") {
        let after_lang = match rest.find('\n') {
            Some(idx) => &rest[idx + 1..],
            None => rest,
        };
        if let Some(body) = after_lang.strip_suffix("```") {
            return body.trim();
        }
    }
    trimmed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::ErrorKind;
    use crate::language::LanguageCompletionReason;
    use crate::model::ModelFamily;
    use crate::provider::{ModelId, ProviderId};
    use crate::usage::Usage;

    struct StubModel {
        descriptor: ModelDescriptor,
        route: Option<RouteId>,
        response_text: String,
        chunks: Vec<String>,
        fail_stream: bool,
    }

    impl StubModel {
        fn new(response_text: impl Into<String>, chunks: Vec<&str>) -> Self {
            Self {
                descriptor: ModelDescriptor::new(
                    ProviderId::new("stub").unwrap(),
                    ModelId::new("stub-1").unwrap(),
                    ModelFamily::Language,
                ),
                route: Some(RouteId::new("primary").unwrap()),
                response_text: response_text.into(),
                chunks: chunks.into_iter().map(ToOwned::to_owned).collect(),
                fail_stream: false,
            }
        }
    }

    impl Model for StubModel {
        fn descriptor(&self) -> &ModelDescriptor {
            &self.descriptor
        }

        fn route_id(&self) -> Option<&RouteId> {
            self.route.as_ref()
        }
    }

    #[async_trait]
    impl LanguageModel for StubModel {
        async fn generate(
            &self,
            request: LanguageRequest,
            _options: CallOptions,
        ) -> Result<LanguageResponse, LanguageCallError> {
            let mut text = self.response_text.clone();
            if let Some(temp) = request.generation.temperature {
                text.push_str(&format!("|temp={temp}"));
            }
            Ok(LanguageResponse::new(
                crate::LanguageTermination::Completed(LanguageCompletionReason::Stop),
                vec![ContentPart::Text { text }],
                Usage::default()
                    .with_input_tokens(10)
                    .with_output_tokens(20),
            )
            .unwrap())
        }

        async fn stream(
            &self,
            _request: LanguageRequest,
            options: CallOptions,
        ) -> Result<LanguageStream, Error> {
            let chunks = self.chunks.clone();
            let full = self.response_text.clone();
            let fail = self.fail_stream;
            Ok(established_stream(
                options.cancellation().child(),
                move |_| {
                    async_stream::stream! {
                        yield Ok(LanguageStreamEvent::TextStart { id: "t0".into() });
                        for chunk in chunks {
                            yield Ok(LanguageStreamEvent::TextDelta {
                                id: "t0".into(),
                                delta: chunk,
                            });
                        }
                        if fail {
                            yield Ok(LanguageStreamEvent::Terminal(StreamTerminal::Failed {
                                error: Error::new(ErrorKind::Unavailable, "upstream failed mid-stream"),
                                partial: None,
                            }));
                            return;
                        }
                        yield Ok(LanguageStreamEvent::TextEnd { id: "t0".into() });
                        let resp = LanguageResponse::new(
                            crate::LanguageTermination::Completed(LanguageCompletionReason::Stop),
                            vec![ContentPart::Text { text: full }],
                            Usage::default(),
                        )
                        .unwrap();
                        yield Ok(LanguageStreamEvent::Terminal(StreamTerminal::Completed {
                            response: Box::new(resp),
                        }));
                    }
                },
            ))
        }
    }

    #[tokio::test]
    async fn wrapper_preserves_descriptor_route_and_instance_id() {
        let base = StubModel::new("hi", vec!["hi"]);
        let expected_instance = base.descriptor().instance_id().clone();
        let expected_route = base.route_id().cloned();
        let wrapped = wrap_language_model(base)
            .layer(DefaultSettingsMiddleware::new(
                GenerationConfig::default().with_temperature(0.5),
            ))
            .layer(TracingMiddleware::new());

        assert_eq!(wrapped.descriptor().instance_id(), &expected_instance);
        assert_eq!(wrapped.route_id(), expected_route.as_ref());
        assert_eq!(wrapped.middleware_count(), 2);

        let resp = wrapped
            .generate(
                LanguageRequest::new(vec![Message::user("hello")]),
                CallOptions::default(),
            )
            .await
            .unwrap();
        assert_eq!(resp.output_text().as_deref(), Some("hi|temp=0.5"));
    }

    #[tokio::test]
    async fn extract_reasoning_handles_split_tags_in_stream_and_generate() {
        let base = StubModel::new(
            "<think>step 1\nstep 2</think>Final answer",
            vec!["<th", "ink>step ", "1\nstep 2</thi", "nk>Final ", "answer"],
        );
        let wrapped = wrap_language_model(base).layer(ExtractReasoningMiddleware::think());

        let resp = wrapped
            .generate(
                LanguageRequest::new(vec![Message::user("q")]),
                CallOptions::default(),
            )
            .await
            .unwrap();
        assert_eq!(
            resp.content(),
            &[
                ContentPart::Reasoning {
                    text: "step 1\nstep 2".into()
                },
                ContentPart::Text {
                    text: "Final answer".into()
                }
            ]
        );

        let mut stream = wrapped
            .stream(
                LanguageRequest::new(vec![Message::user("q")]),
                CallOptions::default(),
            )
            .await
            .unwrap();
        let mut reasoning = String::new();
        let mut text = String::new();
        let mut completed = false;
        while let Some(event) = stream.next().await {
            match event {
                LanguageStreamEvent::ReasoningDelta { delta, .. } => reasoning.push_str(&delta),
                LanguageStreamEvent::TextDelta { delta, .. } => text.push_str(&delta),
                LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }) => {
                    completed = true;
                    assert_eq!(response.output_text().as_deref(), Some("Final answer"));
                }
                _ => {}
            }
        }
        assert!(completed);
        assert_eq!(reasoning, "step 1\nstep 2");
        assert_eq!(text, "Final answer");
    }

    #[tokio::test]
    async fn extract_reasoning_propagates_stream_failure_without_fabricating_completion() {
        let mut base = StubModel::new("", vec!["<think>partial"]);
        base.fail_stream = true;
        let wrapped = wrap_language_model(base).layer(ExtractReasoningMiddleware::think());
        let mut stream = wrapped
            .stream(
                LanguageRequest::new(vec![Message::user("q")]),
                CallOptions::default(),
            )
            .await
            .unwrap();
        let mut failed = false;
        while let Some(event) = stream.next().await {
            if let LanguageStreamEvent::Terminal(StreamTerminal::Failed { error, .. }) = event {
                assert_eq!(error.kind(), ErrorKind::Unavailable);
                failed = true;
            }
        }
        assert!(failed);
    }

    #[tokio::test]
    async fn extract_json_strips_markdown_fence() {
        let base = StubModel::new("```json\n{\"ok\":true}\n```", vec![]);
        let wrapped = wrap_language_model(base).layer(ExtractJsonMiddleware::new());
        let resp = wrapped
            .generate(
                LanguageRequest::new(vec![Message::user("q")]),
                CallOptions::default(),
            )
            .await
            .unwrap();
        assert_eq!(resp.output_text().as_deref(), Some("{\"ok\":true}"));
    }

    #[tokio::test]
    async fn simulate_streaming_emits_canonical_events() {
        let base = StubModel::new("hello world", vec![]);
        let wrapped = wrap_language_model(base).layer(SimulateStreamingMiddleware::new());
        let mut stream = wrapped
            .stream(
                LanguageRequest::new(vec![Message::user("q")]),
                CallOptions::default(),
            )
            .await
            .unwrap();
        let mut collected = String::new();
        let mut completed = false;
        while let Some(event) = stream.next().await {
            match event {
                LanguageStreamEvent::TextDelta { delta, .. } => collected.push_str(&delta),
                LanguageStreamEvent::Terminal(StreamTerminal::Completed { .. }) => {
                    completed = true;
                }
                _ => {}
            }
        }
        assert!(completed);
        assert_eq!(collected, "hello world");
    }
}
