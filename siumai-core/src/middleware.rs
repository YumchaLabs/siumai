//! Composable middleware pipeline for [`LanguageModel`] instances.
//!
//! Middleware wraps any concrete or erased [`LanguageModel`] while preserving
//! its [`ModelDescriptor`], Registry [`RouteId`], configured-instance identity,
//! stream cancellation, and terminal invariants.

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::sync::Arc;

use async_trait::async_trait;
use futures::StreamExt;

use crate::error::Error;
use crate::language::{
    ContentPart, GenerationConfig, LanguageRequest, LanguageResponse, Message,
    PartialLanguageOutput, PartialLanguageOutputPart,
};
use crate::model::{
    EmbeddingLimits, EmbeddingModel, EmbeddingRequest, EmbeddingResponse, ImageLimits, ImageModel,
    ImageRequest, ImageResponse, LanguageModel, Model, ModelDescriptor,
    StructuredOutputSchemaRules,
};
use crate::options::CallOptions;
use crate::provider::RouteId;
use crate::stream::{
    LanguageStream, LanguageStreamEvent, StreamTerminal, established_stream,
    established_stream_with_partial_policy, replay_response_events,
};

mod cache;
mod guardrail;
mod observer;

pub use crate::fallback::{
    FallbackConfigError, FallbackEvent, FallbackLanguageModel, FallbackLanguageModelBuilder,
    FallbackObserver, FallbackPlan, FallbackPolicy,
};
pub use cache::{CacheMiddleware, InMemoryResponseCache, ResponseCache};
pub use guardrail::{GuardrailDecision, GuardrailMiddleware, GuardrailMiddlewareBuilder};
pub use observer::{TelemetryEvent, TelemetryMiddleware, TracingMiddleware};

/// Continuation representing the remaining middleware chain plus the underlying model
/// for a non-streaming [`LanguageModel::generate`] call.
pub struct NextGenerate<'a> {
    model: &'a dyn LanguageModel,
    rest: &'a [Arc<dyn LanguageModelMiddleware>],
    tools_disabled: bool,
    simulated_stream: bool,
    force_uncached: bool,
}

impl<'a> NextGenerate<'a> {
    /// Invoke the next layer in the middleware pipeline.
    pub async fn run(
        self,
        request: LanguageRequest,
        options: CallOptions,
    ) -> Result<LanguageResponse, Error> {
        let tools_disabled = self.tools_disabled || options.tools_disabled();
        let mut options = options.with_tools_disabled(tools_disabled);
        let Some((first, tail)) = self.rest.split_first() else {
            options.simulated_stream = self.simulated_stream;
            return self.model.generate(request, options).await;
        };
        let (request, options) =
            first.transform_request(request, options, self.model.descriptor())?;
        let tools_disabled = tools_disabled || options.tools_disabled();
        let options = options.with_tools_disabled(tools_disabled);
        let next = NextGenerate {
            model: self.model,
            rest: tail,
            tools_disabled,
            simulated_stream: self.simulated_stream,
            force_uncached: self.force_uncached,
        };
        first.wrap_generate(request, options, next).await
    }

    /// Borrow the underlying model's immutable descriptor.
    pub fn descriptor(&self) -> &ModelDescriptor {
        self.model.descriptor()
    }

    pub(crate) fn is_simulated_stream(&self) -> bool {
        self.simulated_stream
    }
}

/// Continuation representing the remaining middleware chain plus the underlying model
/// for a streaming [`LanguageModel::stream`] call.
pub struct NextStream<'a> {
    model: &'a dyn LanguageModel,
    rest: &'a [Arc<dyn LanguageModelMiddleware>],
    tools_disabled: bool,
    force_uncached: bool,
}

impl<'a> NextStream<'a> {
    /// Invoke the next layer in the middleware pipeline.
    pub async fn run(
        self,
        request: LanguageRequest,
        options: CallOptions,
    ) -> Result<LanguageStream, Error> {
        let tools_disabled = self.tools_disabled || options.tools_disabled();
        let options = options.with_tools_disabled(tools_disabled);
        let Some((first, tail)) = self.rest.split_first() else {
            return self.model.stream(request, options).await;
        };
        let (request, options) =
            first.transform_request(request, options, self.model.descriptor())?;
        let tools_disabled = tools_disabled || options.tools_disabled();
        let options = options.with_tools_disabled(tools_disabled);
        let next = NextStream {
            model: self.model,
            rest: tail,
            tools_disabled,
            force_uncached: self.force_uncached,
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
    ) -> Result<LanguageResponse, Error> {
        let tools_disabled = self.tools_disabled || options.tools_disabled();
        let options = options.with_tools_disabled(tools_disabled);
        let next = NextGenerate {
            model: self.model,
            rest: self.rest,
            tools_disabled,
            simulated_stream: true,
            force_uncached: self.force_uncached,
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
    /// Whether a response cache before this layer must forward the call.
    #[doc(hidden)]
    fn requires_uncached_response(&self) -> bool {
        false
    }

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
    ) -> Result<LanguageResponse, Error> {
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

const MAX_WRAPPED_FALLBACK_DEPTH: usize = 16;

/// A [`LanguageModel`] decorated with an ordered chain of [`LanguageModelMiddleware`].
///
/// Cloning is cheap (`Arc`-backed). The wrapper preserves the inner model's
/// [`ModelDescriptor`], Registry [`RouteId`], fallback plan (with each candidate
/// wrapped by the same outer middleware layers), and configured-instance identity.
#[derive(Clone)]
pub struct WrappedLanguageModel {
    inner: Arc<dyn LanguageModel>,
    middlewares: Arc<[Arc<dyn LanguageModelMiddleware>]>,
    wrapped_fallback_candidates: Option<Arc<[Arc<dyn LanguageModel>]>>,
    force_uncached: bool,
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
    fn from_parts(
        inner: Arc<dyn LanguageModel>,
        middlewares: Arc<[Arc<dyn LanguageModelMiddleware>]>,
        depth: usize,
        force_uncached: bool,
    ) -> Self {
        let mut memo = HashMap::new();
        Self::from_parts_memoized(inner, middlewares, depth, force_uncached, &mut memo)
    }

    fn from_parts_memoized(
        inner: Arc<dyn LanguageModel>,
        middlewares: Arc<[Arc<dyn LanguageModelMiddleware>]>,
        depth: usize,
        force_uncached: bool,
        memo: &mut HashMap<(usize, usize, bool), Arc<dyn LanguageModel>>,
    ) -> Self {
        let propagate_uncached = force_uncached || inner.requires_uncached_response();
        let wrapped_fallback_candidates = if depth < MAX_WRAPPED_FALLBACK_DEPTH
            && !middlewares.is_empty()
        {
            inner.fallback_plan().map(|plan| {
                let candidates: Vec<Arc<dyn LanguageModel>> = plan
                    .candidates()
                    .iter()
                    .map(|candidate| {
                        let key = (
                            Arc::as_ptr(candidate).cast::<()>() as usize,
                            depth + 1,
                            propagate_uncached,
                        );
                        if let Some(cached) = memo.get(&key) {
                            return Arc::clone(cached);
                        }
                        let wrapped: Arc<dyn LanguageModel> = Arc::new(Self::from_parts_memoized(
                            Arc::clone(candidate),
                            Arc::clone(&middlewares),
                            depth + 1,
                            propagate_uncached,
                            memo,
                        ));
                        memo.insert(key, Arc::clone(&wrapped));
                        wrapped
                    })
                    .collect();
                Arc::from(candidates)
            })
        } else {
            None
        };
        Self {
            inner,
            middlewares,
            wrapped_fallback_candidates,
            force_uncached,
        }
    }

    /// Wrap a concrete [`LanguageModel`] with an empty middleware stack.
    pub fn new<M>(model: M) -> Self
    where
        M: LanguageModel + 'static,
    {
        Self::from_shared(Arc::new(model))
    }

    /// Wrap an already type-erased [`Arc<dyn LanguageModel>`].
    pub fn from_shared(model: Arc<dyn LanguageModel>) -> Self {
        Self::from_parts(model, Arc::from([]), 0, false)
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
        Self::from_parts(self.inner, Arc::from(next), 0, self.force_uncached)
    }

    /// Append a dynamic list of middleware layers to the pipeline.
    pub fn layers<I>(self, middlewares: I) -> Self
    where
        I: IntoIterator<Item = Arc<dyn LanguageModelMiddleware>>,
    {
        let mut next = self.middlewares.to_vec();
        next.extend(middlewares);
        Self::from_parts(self.inner, Arc::from(next), 0, self.force_uncached)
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
    ) -> Result<LanguageResponse, Error> {
        let next = NextGenerate {
            model: self.inner.as_ref(),
            rest: &self.middlewares,
            tools_disabled: options.tools_disabled(),
            simulated_stream: options.simulated_stream,
            force_uncached: self.force_uncached,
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
            tools_disabled: options.tools_disabled(),
            force_uncached: self.force_uncached,
        };
        next.run(request, options).await
    }

    fn supports_tool_suppression(&self) -> bool {
        self.inner.supports_tool_suppression()
    }

    fn structured_output_schema_rules(&self) -> StructuredOutputSchemaRules {
        self.inner.structured_output_schema_rules()
    }

    fn fallback_plan(&self) -> Option<FallbackPlan<'_>> {
        let plan = self.inner.fallback_plan()?;
        if let Some(candidates) = self.wrapped_fallback_candidates.as_deref() {
            Some(FallbackPlan::new(
                candidates,
                plan.policy(),
                plan.observer(),
            ))
        } else {
            Some(plan)
        }
    }

    fn requires_uncached_response(&self) -> bool {
        self.force_uncached || requires_uncached_response(self.inner.as_ref(), &self.middlewares)
    }
}

/// Continuation for [`EmbeddingModelMiddleware`].
pub struct NextEmbed<'a> {
    model: &'a dyn EmbeddingModel,
    rest: &'a [Arc<dyn EmbeddingModelMiddleware>],
}

impl<'a> NextEmbed<'a> {
    /// Forward the embedding request to the next middleware or inner [`EmbeddingModel`].
    pub async fn run(
        self,
        request: EmbeddingRequest,
        options: CallOptions,
    ) -> Result<EmbeddingResponse, Error> {
        let Some((first, tail)) = self.rest.split_first() else {
            return self.model.embed(request, options).await;
        };
        let next = NextEmbed {
            model: self.model,
            rest: tail,
        };
        first.wrap_embed(request, options, next).await
    }

    /// Borrow the target model's [`ModelDescriptor`].
    pub fn descriptor(&self) -> &ModelDescriptor {
        self.model.descriptor()
    }

    /// Borrow the optional Registry route associated with the target model.
    pub fn route_id(&self) -> Option<&RouteId> {
        self.model.route_id()
    }
}

/// Composable interceptor around [`EmbeddingModel`] calls.
#[async_trait]
pub trait EmbeddingModelMiddleware: Send + Sync {
    async fn wrap_embed<'a>(
        &'a self,
        request: EmbeddingRequest,
        options: CallOptions,
        next: NextEmbed<'a>,
    ) -> Result<EmbeddingResponse, Error> {
        next.run(request, options).await
    }
}

/// An [`EmbeddingModel`] decorated with an ordered chain of [`EmbeddingModelMiddleware`].
#[derive(Clone)]
pub struct WrappedEmbeddingModel {
    inner: Arc<dyn EmbeddingModel>,
    middlewares: Arc<[Arc<dyn EmbeddingModelMiddleware>]>,
}

impl fmt::Debug for WrappedEmbeddingModel {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("WrappedEmbeddingModel")
            .field("descriptor", self.inner.descriptor())
            .field("route_id", &self.inner.route_id())
            .field("middleware_count", &self.middlewares.len())
            .finish()
    }
}

impl WrappedEmbeddingModel {
    /// Wrap a concrete [`EmbeddingModel`] with an empty middleware stack.
    pub fn new<M>(model: M) -> Self
    where
        M: EmbeddingModel + 'static,
    {
        Self::from_shared(Arc::new(model))
    }

    /// Wrap an already type-erased [`Arc<dyn EmbeddingModel>`].
    pub fn from_shared(model: Arc<dyn EmbeddingModel>) -> Self {
        Self {
            inner: model,
            middlewares: Arc::from([]),
        }
    }

    /// Append one middleware layer to the pipeline.
    pub fn layer<L>(self, middleware: L) -> Self
    where
        L: EmbeddingModelMiddleware + 'static,
    {
        self.layer_shared(Arc::new(middleware))
    }

    /// Append one already shared middleware layer to the pipeline.
    pub fn layer_shared(self, middleware: Arc<dyn EmbeddingModelMiddleware>) -> Self {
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
        I: IntoIterator<Item = Arc<dyn EmbeddingModelMiddleware>>,
    {
        let mut next = self.middlewares.to_vec();
        next.extend(middlewares);
        Self {
            inner: self.inner,
            middlewares: Arc::from(next),
        }
    }

    /// Return the underlying wrapped model handle.
    pub fn inner(&self) -> &Arc<dyn EmbeddingModel> {
        &self.inner
    }

    /// Return the number of installed middleware layers.
    pub fn middleware_count(&self) -> usize {
        self.middlewares.len()
    }
}

/// Start wrapping a concrete [`EmbeddingModel`] in composable middleware layers.
pub fn wrap_embedding_model<M>(model: M) -> WrappedEmbeddingModel
where
    M: EmbeddingModel + 'static,
{
    WrappedEmbeddingModel::new(model)
}

/// Start wrapping an erased [`Arc<dyn EmbeddingModel>`] in composable middleware layers.
pub fn wrap_shared_embedding_model(model: Arc<dyn EmbeddingModel>) -> WrappedEmbeddingModel {
    WrappedEmbeddingModel::from_shared(model)
}

impl Model for WrappedEmbeddingModel {
    fn descriptor(&self) -> &ModelDescriptor {
        self.inner.descriptor()
    }

    fn route_id(&self) -> Option<&RouteId> {
        self.inner.route_id()
    }
}

#[async_trait]
impl EmbeddingModel for WrappedEmbeddingModel {
    fn limits(&self) -> EmbeddingLimits {
        self.inner.limits()
    }

    async fn embed(
        &self,
        request: EmbeddingRequest,
        options: CallOptions,
    ) -> Result<EmbeddingResponse, Error> {
        let next = NextEmbed {
            model: self.inner.as_ref(),
            rest: &self.middlewares,
        };
        next.run(request, options).await
    }
}

/// Continuation for [`ImageModelMiddleware`].
pub struct NextGenerateImage<'a> {
    model: &'a dyn ImageModel,
    rest: &'a [Arc<dyn ImageModelMiddleware>],
}

impl<'a> NextGenerateImage<'a> {
    /// Forward the image request to the next middleware or inner [`ImageModel`].
    pub async fn run(
        self,
        request: ImageRequest,
        options: CallOptions,
    ) -> Result<ImageResponse, Error> {
        let Some((first, tail)) = self.rest.split_first() else {
            return self.model.generate_image(request, options).await;
        };
        let next = NextGenerateImage {
            model: self.model,
            rest: tail,
        };
        first.wrap_generate_image(request, options, next).await
    }

    /// Borrow the target model's [`ModelDescriptor`].
    pub fn descriptor(&self) -> &ModelDescriptor {
        self.model.descriptor()
    }

    /// Borrow the optional Registry route associated with the target model.
    pub fn route_id(&self) -> Option<&RouteId> {
        self.model.route_id()
    }
}

/// Composable interceptor around [`ImageModel`] generation calls.
#[async_trait]
pub trait ImageModelMiddleware: Send + Sync {
    async fn wrap_generate_image<'a>(
        &'a self,
        request: ImageRequest,
        options: CallOptions,
        next: NextGenerateImage<'a>,
    ) -> Result<ImageResponse, Error> {
        next.run(request, options).await
    }
}

/// An [`ImageModel`] decorated with an ordered chain of [`ImageModelMiddleware`].
#[derive(Clone)]
pub struct WrappedImageModel {
    inner: Arc<dyn ImageModel>,
    middlewares: Arc<[Arc<dyn ImageModelMiddleware>]>,
}

impl fmt::Debug for WrappedImageModel {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("WrappedImageModel")
            .field("descriptor", self.inner.descriptor())
            .field("route_id", &self.inner.route_id())
            .field("middleware_count", &self.middlewares.len())
            .finish()
    }
}

impl WrappedImageModel {
    /// Wrap a concrete [`ImageModel`] with an empty middleware stack.
    pub fn new<M>(model: M) -> Self
    where
        M: ImageModel + 'static,
    {
        Self::from_shared(Arc::new(model))
    }

    /// Wrap an already type-erased [`Arc<dyn ImageModel>`].
    pub fn from_shared(model: Arc<dyn ImageModel>) -> Self {
        Self {
            inner: model,
            middlewares: Arc::from([]),
        }
    }

    /// Append one middleware layer to the pipeline.
    pub fn layer<L>(self, middleware: L) -> Self
    where
        L: ImageModelMiddleware + 'static,
    {
        self.layer_shared(Arc::new(middleware))
    }

    /// Append one already shared middleware layer to the pipeline.
    pub fn layer_shared(self, middleware: Arc<dyn ImageModelMiddleware>) -> Self {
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
        I: IntoIterator<Item = Arc<dyn ImageModelMiddleware>>,
    {
        let mut next = self.middlewares.to_vec();
        next.extend(middlewares);
        Self {
            inner: self.inner,
            middlewares: Arc::from(next),
        }
    }

    /// Return the underlying wrapped model handle.
    pub fn inner(&self) -> &Arc<dyn ImageModel> {
        &self.inner
    }

    /// Return the number of installed middleware layers.
    pub fn middleware_count(&self) -> usize {
        self.middlewares.len()
    }
}

/// Start wrapping a concrete [`ImageModel`] in composable middleware layers.
pub fn wrap_image_model<M>(model: M) -> WrappedImageModel
where
    M: ImageModel + 'static,
{
    WrappedImageModel::new(model)
}

/// Start wrapping an erased [`Arc<dyn ImageModel>`] in composable middleware layers.
pub fn wrap_shared_image_model(model: Arc<dyn ImageModel>) -> WrappedImageModel {
    WrappedImageModel::from_shared(model)
}

impl Model for WrappedImageModel {
    fn descriptor(&self) -> &ModelDescriptor {
        self.inner.descriptor()
    }

    fn route_id(&self) -> Option<&RouteId> {
        self.inner.route_id()
    }
}

#[async_trait]
impl ImageModel for WrappedImageModel {
    fn limits(&self) -> ImageLimits {
        self.inner.limits()
    }

    async fn generate_image(
        &self,
        request: ImageRequest,
        options: CallOptions,
    ) -> Result<ImageResponse, Error> {
        let next = NextGenerateImage {
            model: self.inner.as_ref(),
            rest: &self.middlewares,
        };
        next.run(request, options).await
    }
}

fn requires_uncached_response(
    model: &dyn LanguageModel,
    middlewares: &[Arc<dyn LanguageModelMiddleware>],
) -> bool {
    middlewares
        .iter()
        .any(|layer| layer.requires_uncached_response())
        || model.requires_uncached_response()
}

// ---------------------------------------------------------------------------
// Built-in middlewares
// ---------------------------------------------------------------------------

/// Applies default generation settings and optional default system instructions
/// when the incoming request leaves those fields unset.
#[derive(Clone, Default)]
pub struct DefaultSettingsMiddleware {
    generation: GenerationConfig,
    system: Option<String>,
}

impl fmt::Debug for DefaultSettingsMiddleware {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("DefaultSettingsMiddleware")
            .field("generation", &self.generation)
            .field("system_configured", &self.system.is_some())
            .field("system_utf8_bytes", &self.system.as_ref().map(String::len))
            .finish()
    }
}

impl DefaultSettingsMiddleware {
    /// Create a middleware that fills omitted [`GenerationConfig`] fields from `generation`.
    pub fn new(generation: GenerationConfig) -> Self {
        Self {
            generation,
            system: None,
        }
    }

    /// Prepend a default system instruction when the request contains no system message.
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
        if request.generation.top_k.is_none() {
            request.generation.top_k = self.generation.top_k;
        }
        if request.generation.presence_penalty.is_none() {
            request.generation.presence_penalty = self.generation.presence_penalty;
        }
        if request.generation.frequency_penalty.is_none() {
            request.generation.frequency_penalty = self.generation.frequency_penalty;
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

    fn transform_partial(&self, partial: PartialLanguageOutput) -> Option<PartialLanguageOutput> {
        if self.open_tag.is_empty() || self.close_tag.is_empty() {
            return Some(partial);
        }
        let (parts, usage) = partial.into_parts();
        let mut new_parts = Vec::with_capacity(parts.len());
        for part in parts {
            match part {
                PartialLanguageOutputPart::Text { text } => {
                    for seg in segment_tagged_reasoning(
                        &text,
                        &self.open_tag,
                        &self.close_tag,
                        self.start_with_reasoning,
                    ) {
                        match seg {
                            TagSegment::Reasoning(r) if !r.is_empty() => {
                                new_parts.push(PartialLanguageOutputPart::Reasoning { text: r });
                            }
                            TagSegment::Text(t) if !t.is_empty() => {
                                new_parts.push(PartialLanguageOutputPart::Text { text: t });
                            }
                            _ => {}
                        }
                    }
                }
                other => new_parts.push(other),
            }
        }
        rebuild_bounded_partial(new_parts, usage)
    }
}

struct ReasoningPartStreamState {
    parser: StreamingTagParser,
    reasoning_open: bool,
    text_open: bool,
}

impl ReasoningPartStreamState {
    fn new(open_tag: &str, close_tag: &str, start_with_reasoning: bool) -> Self {
        Self {
            parser: StreamingTagParser::new(
                open_tag.to_string(),
                close_tag.to_string(),
                start_with_reasoning,
            ),
            reasoning_open: false,
            text_open: false,
        }
    }

    fn emit_segments(
        &mut self,
        id: &str,
        segments: Vec<TagSegment>,
        out: &mut Vec<LanguageStreamEvent>,
    ) {
        for seg in segments {
            match seg {
                TagSegment::Reasoning(chunk) if !chunk.is_empty() => {
                    if self.text_open {
                        out.push(LanguageStreamEvent::TextEnd { id: id.to_string() });
                        self.text_open = false;
                    }
                    if !self.reasoning_open {
                        out.push(LanguageStreamEvent::ReasoningStart {
                            id: format!("{id}-reasoning"),
                        });
                        self.reasoning_open = true;
                    }
                    out.push(LanguageStreamEvent::ReasoningDelta {
                        id: format!("{id}-reasoning"),
                        delta: chunk,
                    });
                }
                TagSegment::Text(chunk) if !chunk.is_empty() => {
                    if self.reasoning_open {
                        out.push(LanguageStreamEvent::ReasoningEnd {
                            id: format!("{id}-reasoning"),
                        });
                        self.reasoning_open = false;
                    }
                    if !self.text_open {
                        out.push(LanguageStreamEvent::TextStart { id: id.to_string() });
                        self.text_open = true;
                    }
                    out.push(LanguageStreamEvent::TextDelta {
                        id: id.to_string(),
                        delta: chunk,
                    });
                }
                _ => {}
            }
        }
    }

    fn finish_and_close(mut self, id: &str, out: &mut Vec<LanguageStreamEvent>) {
        let segments = self.parser.finish();
        self.emit_segments(id, segments, out);
        if self.reasoning_open {
            out.push(LanguageStreamEvent::ReasoningEnd {
                id: format!("{id}-reasoning"),
            });
            self.reasoning_open = false;
        }
        if self.text_open {
            out.push(LanguageStreamEvent::TextEnd { id: id.to_string() });
            self.text_open = false;
        }
    }
}

#[async_trait]
impl LanguageModelMiddleware for ExtractReasoningMiddleware {
    async fn wrap_generate<'a>(
        &'a self,
        request: LanguageRequest,
        options: CallOptions,
        next: NextGenerate<'a>,
    ) -> Result<LanguageResponse, Error> {
        match next.run(request, options).await {
            Ok(response) => Ok(self.transform_response(response)),
            Err(mut error) => {
                if let Some(partial) = error.take_partial()
                    && let Some(transformed) = self.transform_partial(partial)
                {
                    error = error.with_partial(transformed);
                }
                Err(error)
            }
        }
    }

    async fn wrap_stream<'a>(
        &'a self,
        request: LanguageRequest,
        options: CallOptions,
        next: NextStream<'a>,
    ) -> Result<LanguageStream, Error> {
        let cancel = options.cancellation().child();
        let upstream = match next.run(request, options).await {
            Ok(stream) => stream,
            Err(mut error) => {
                if let Some(partial) = error.take_partial()
                    && let Some(transformed) = self.transform_partial(partial)
                {
                    error = error.with_partial(transformed);
                }
                return Err(error);
            }
        };
        if self.open_tag.is_empty() || self.close_tag.is_empty() {
            return Ok(upstream);
        }
        let open_tag = self.open_tag.clone();
        let close_tag = self.close_tag.clone();
        let start_with_reasoning = self.start_with_reasoning;
        let middleware = self.clone();
        let executed_descriptor = upstream.executed_descriptor().cloned();
        let executed_route = upstream.executed_route().cloned();
        let restricts_partial_text = upstream.restricts_partial_text();

        Ok(established_stream_with_partial_policy(cancel, restricts_partial_text, move |_| {
            async_stream::stream! {
                let mut upstream = upstream;
                let mut parts: BTreeMap<String, ReasoningPartStreamState> = BTreeMap::new();
                let mut emitted = Vec::new();

                while let Some(event) = upstream.next().await {
                    match event {
                        LanguageStreamEvent::TextStart { id } => {
                            if !parts.contains_key(&id) && parts.len() >= MAX_OPEN_TEXT_PARTS {
                                yield Err(Error::new(
                                    crate::ErrorKind::ResponseLimit,
                                    "too many concurrently open text stream parts",
                                ));
                                return;
                            }
                            parts.entry(id).or_insert_with(|| {
                                ReasoningPartStreamState::new(
                                    &open_tag,
                                    &close_tag,
                                    start_with_reasoning,
                                )
                            });
                        }
                        LanguageStreamEvent::TextDelta { id, delta } => {
                            if !parts.contains_key(&id) && parts.len() >= MAX_OPEN_TEXT_PARTS {
                                yield Err(Error::new(
                                    crate::ErrorKind::ResponseLimit,
                                    "too many concurrently open text stream parts",
                                ));
                                return;
                            }
                            let state = parts.entry(id.clone()).or_insert_with(|| {
                                ReasoningPartStreamState::new(
                                    &open_tag,
                                    &close_tag,
                                    start_with_reasoning,
                                )
                            });
                            let segments = state.parser.push(&delta);
                            emitted.clear();
                            state.emit_segments(&id, segments, &mut emitted);
                            for out in emitted.drain(..) {
                                yield Ok(out);
                            }
                        }
                        LanguageStreamEvent::TextEnd { id } => {
                            if let Some(state) = parts.remove(&id) {
                                emitted.clear();
                                state.finish_and_close(&id, &mut emitted);
                                for out in emitted.drain(..) {
                                    yield Ok(out);
                                }
                            }
                        }
                        LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }) => {
                            emitted.clear();
                            for (id, state) in std::mem::take(&mut parts) {
                                state.finish_and_close(&id, &mut emitted);
                            }
                            for out in emitted.drain(..) {
                                yield Ok(out);
                            }
                            let transformed = middleware.transform_response(*response);
                            yield Ok(LanguageStreamEvent::Terminal(StreamTerminal::Completed {
                                response: Box::new(transformed),
                            }));
                        }
                        LanguageStreamEvent::Terminal(StreamTerminal::Failed {
                            mut error,
                            partial,
                        }) => {
                            emitted.clear();
                            for (id, state) in std::mem::take(&mut parts) {
                                state.finish_and_close(&id, &mut emitted);
                            }
                            for out in emitted.drain(..) {
                                yield Ok(out);
                            }
                            let partial = partial.and_then(|partial| middleware.transform_partial(partial));
                            let error_partial = error.take_partial().and_then(|partial| middleware.transform_partial(partial));
                            yield Ok(LanguageStreamEvent::Terminal(StreamTerminal::Failed {
                                error: error.with_optional_partial(error_partial),
                                partial,
                            }));
                        }
                        LanguageStreamEvent::Terminal(StreamTerminal::Cancelled {
                            reason,
                            partial,
                        }) => {
                            emitted.clear();
                            for (id, state) in std::mem::take(&mut parts) {
                                state.finish_and_close(&id, &mut emitted);
                            }
                            for out in emitted.drain(..) {
                                yield Ok(out);
                            }
                            let partial = partial.and_then(|p| middleware.transform_partial(p));
                            yield Ok(LanguageStreamEvent::Terminal(StreamTerminal::Cancelled {
                                reason,
                                partial,
                            }));
                        }
                        other => {
                            yield Ok(other);
                        }
                    }
                }
            }
        })
        .inherit_execution_identity(executed_descriptor, executed_route))
    }
}

/// Strips surrounding Markdown code fences (such as ```` ```json ... ``` ````)
/// from text responses and streams. Useful for models that wrap structured JSON in prose fences.
#[derive(Debug, Clone, Copy, Default)]
pub struct ExtractJsonMiddleware;

impl ExtractJsonMiddleware {
    /// Create a new [`ExtractJsonMiddleware`] instance.
    pub const fn new() -> Self {
        Self
    }

    fn transform_response(response: LanguageResponse) -> LanguageResponse {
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
        rebuild_response_with_content(&response, new_content)
    }

    fn transform_partial(partial: PartialLanguageOutput) -> Option<PartialLanguageOutput> {
        let (parts, usage) = partial.into_parts();
        let new_parts = parts
            .into_iter()
            .map(|part| match part {
                PartialLanguageOutputPart::Text { text } => PartialLanguageOutputPart::Text {
                    text: strip_partial_markdown_json_fence(&text).to_string(),
                },
                other => other,
            })
            .collect();
        rebuild_bounded_partial(new_parts, usage)
    }
}

#[async_trait]
impl LanguageModelMiddleware for ExtractJsonMiddleware {
    async fn wrap_generate<'a>(
        &'a self,
        request: LanguageRequest,
        options: CallOptions,
        next: NextGenerate<'a>,
    ) -> Result<LanguageResponse, Error> {
        match next.run(request, options).await {
            Ok(response) => Ok(Self::transform_response(response)),
            Err(mut error) => {
                if let Some(partial) = error.take_partial()
                    && let Some(transformed) = Self::transform_partial(partial)
                {
                    error = error.with_partial(transformed);
                }
                Err(error)
            }
        }
    }

    async fn wrap_stream<'a>(
        &'a self,
        request: LanguageRequest,
        options: CallOptions,
        next: NextStream<'a>,
    ) -> Result<LanguageStream, Error> {
        let cancel = options.cancellation().child();
        let upstream = match next.run(request, options).await {
            Ok(stream) => stream,
            Err(mut error) => {
                if let Some(partial) = error.take_partial()
                    && let Some(transformed) = Self::transform_partial(partial)
                {
                    error = error.with_partial(transformed);
                }
                return Err(error);
            }
        };

        let executed_descriptor = upstream.executed_descriptor().cloned();
        let executed_route = upstream.executed_route().cloned();
        let restricts_partial_text = upstream.restricts_partial_text();

        Ok(established_stream_with_partial_policy(cancel, restricts_partial_text, move |_| {
            async_stream::stream! {
                let mut upstream = upstream;
                let mut strippers: BTreeMap<String, StreamingFenceStripper> = BTreeMap::new();
                let mut text_open: BTreeMap<String, bool> = BTreeMap::new();

                while let Some(event) = upstream.next().await {
                    match event {
                        LanguageStreamEvent::TextStart { id } => {
                            if !strippers.contains_key(&id) && strippers.len() >= MAX_OPEN_TEXT_PARTS {
                                yield Err(Error::new(
                                    crate::ErrorKind::ResponseLimit,
                                    "too many concurrently open text stream parts",
                                ));
                                return;
                            }
                            strippers.entry(id.clone()).or_default();
                            text_open.entry(id).or_insert(false);
                        }
                        LanguageStreamEvent::TextDelta { id, delta } => {
                            if !strippers.contains_key(&id) && strippers.len() >= MAX_OPEN_TEXT_PARTS {
                                yield Err(Error::new(
                                    crate::ErrorKind::ResponseLimit,
                                    "too many concurrently open text stream parts",
                                ));
                                return;
                            }
                            let stripper = strippers.entry(id.clone()).or_default();
                            let chunk = stripper.push(&delta);
                            if !chunk.is_empty() {
                                let open = text_open.entry(id.clone()).or_insert(false);
                                if !*open {
                                    yield Ok(LanguageStreamEvent::TextStart { id: id.clone() });
                                    *open = true;
                                }
                                yield Ok(LanguageStreamEvent::TextDelta { id, delta: chunk });
                            }
                        }
                        LanguageStreamEvent::TextEnd { id } => {
                            if let Some(stripper) = strippers.remove(&id) {
                                let tail = stripper.finish();
                                let open = text_open.remove(&id).unwrap_or(false);
                                if !tail.is_empty() {
                                    if !open {
                                        yield Ok(LanguageStreamEvent::TextStart { id: id.clone() });
                                    }
                                    yield Ok(LanguageStreamEvent::TextDelta {
                                        id: id.clone(),
                                        delta: tail,
                                    });
                                    yield Ok(LanguageStreamEvent::TextEnd { id });
                                } else if open {
                                    yield Ok(LanguageStreamEvent::TextEnd { id });
                                }
                            }
                        }
                        LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }) => {
                            for (id, stripper) in std::mem::take(&mut strippers) {
                                let tail = stripper.finish();
                                let open = text_open.remove(&id).unwrap_or(false);
                                if !tail.is_empty() {
                                    if !open {
                                        yield Ok(LanguageStreamEvent::TextStart { id: id.clone() });
                                    }
                                    yield Ok(LanguageStreamEvent::TextDelta {
                                        id: id.clone(),
                                        delta: tail,
                                    });
                                    yield Ok(LanguageStreamEvent::TextEnd { id });
                                } else if open {
                                    yield Ok(LanguageStreamEvent::TextEnd { id });
                                }
                            }
                            let transformed = Self::transform_response(*response);
                            yield Ok(LanguageStreamEvent::Terminal(StreamTerminal::Completed {
                                response: Box::new(transformed),
                            }));
                        }
                        LanguageStreamEvent::Terminal(StreamTerminal::Failed {
                            mut error,
                            partial,
                        }) => {
                            for (id, stripper) in std::mem::take(&mut strippers) {
                                let tail = stripper.finish();
                                let open = text_open.remove(&id).unwrap_or(false);
                                if !tail.is_empty() {
                                    if !open {
                                        yield Ok(LanguageStreamEvent::TextStart { id: id.clone() });
                                    }
                                    yield Ok(LanguageStreamEvent::TextDelta {
                                        id: id.clone(),
                                        delta: tail,
                                    });
                                    yield Ok(LanguageStreamEvent::TextEnd { id });
                                } else if open {
                                    yield Ok(LanguageStreamEvent::TextEnd { id });
                                }
                            }
                            let partial = partial.and_then(Self::transform_partial);
                            let error_partial = error.take_partial().and_then(Self::transform_partial);
                            yield Ok(LanguageStreamEvent::Terminal(StreamTerminal::Failed {
                                error: error.with_optional_partial(error_partial),
                                partial,
                            }));
                        }
                        LanguageStreamEvent::Terminal(StreamTerminal::Cancelled {
                            reason,
                            partial,
                        }) => {
                            for (id, stripper) in std::mem::take(&mut strippers) {
                                let tail = stripper.finish();
                                let open = text_open.remove(&id).unwrap_or(false);
                                if !tail.is_empty() {
                                    if !open {
                                        yield Ok(LanguageStreamEvent::TextStart { id: id.clone() });
                                    }
                                    yield Ok(LanguageStreamEvent::TextDelta {
                                        id: id.clone(),
                                        delta: tail,
                                    });
                                    yield Ok(LanguageStreamEvent::TextEnd { id });
                                } else if open {
                                    yield Ok(LanguageStreamEvent::TextEnd { id });
                                }
                            }
                            let partial = partial.and_then(Self::transform_partial);
                            yield Ok(LanguageStreamEvent::Terminal(StreamTerminal::Cancelled {
                                reason,
                                partial,
                            }));
                        }
                        other => {
                            yield Ok(other);
                        }
                    }
                }
            }
        })
        .inherit_execution_identity(executed_descriptor, executed_route))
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
    /// Create a new [`SimulateStreamingMiddleware`] instance.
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
        let cancellation = options.cancellation().clone();
        let response = next.run_generate(request, options).await?;
        let executed_descriptor = response.executed_descriptor().cloned();
        let executed_route = response.executed_route().cloned();
        Ok(established_stream(cancellation, move |_| {
            replay_response_events(response, None, false)
        })
        .inherit_execution_identity(executed_descriptor, executed_route))
    }
}

// ---------------------------------------------------------------------------
// Internal helpers
// ---------------------------------------------------------------------------

fn rebuild_response_with_content(
    original: &LanguageResponse,
    content: Vec<ContentPart>,
) -> LanguageResponse {
    original
        .clone()
        .with_content(content)
        .unwrap_or_else(|_| original.clone())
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

fn segment_tagged_reasoning(
    text: &str,
    open_tag: &str,
    close_tag: &str,
    start_with_reasoning: bool,
) -> Vec<TagSegment> {
    let mut parser = StreamingTagParser::new(
        open_tag.to_string(),
        close_tag.to_string(),
        start_with_reasoning,
    );
    let mut segments = parser.push(text);
    segments.extend(parser.finish());
    segments
}

fn extract_tagged_reasoning(
    text: &str,
    open_tag: &str,
    close_tag: &str,
    start_with_reasoning: bool,
) -> Vec<ContentPart> {
    let mut parts = Vec::new();
    for seg in segment_tagged_reasoning(text, open_tag, close_tag, start_with_reasoning) {
        match seg {
            TagSegment::Reasoning(r) if !r.is_empty() => {
                parts.push(ContentPart::Reasoning { text: r });
            }
            TagSegment::Text(t) if !t.is_empty() => {
                parts.push(ContentPart::Text { text: t });
            }
            _ => {}
        }
    }
    parts
}

const MAX_OPEN_TEXT_PARTS: usize = 128;

fn rebuild_bounded_partial(
    parts: Vec<PartialLanguageOutputPart>,
    mut usage: crate::Usage,
) -> Option<PartialLanguageOutput> {
    usage.provider.clear();
    let max_items = crate::DEFAULT_PARTIAL_LANGUAGE_OUTPUT_ITEM_COUNT_LIMIT;
    let max_item_bytes = crate::DEFAULT_PARTIAL_LANGUAGE_OUTPUT_ITEM_BYTE_LIMIT;
    let max_total_bytes = crate::DEFAULT_PARTIAL_LANGUAGE_OUTPUT_TOTAL_BYTE_LIMIT;

    let base_bytes = serde_json::to_vec(&serde_json::json!({
        "content": [],
        "usage": &usage,
    }))
    .ok()?
    .len();
    if base_bytes > max_total_bytes {
        return None;
    }

    // Collect the longest fitting prefix in a single O(N) pass without repeated cloning.
    let mut kept = Vec::with_capacity(parts.len().min(max_items));
    let mut running_bytes = base_bytes;
    for part in parts.into_iter().take(max_items) {
        let Ok(encoded) = serde_json::to_vec(&part) else {
            break;
        };
        let item_bytes = encoded.len();
        if item_bytes > max_item_bytes {
            break;
        }
        let extra = item_bytes + usize::from(!kept.is_empty());
        if running_bytes.saturating_add(extra) > max_total_bytes {
            break;
        }
        running_bytes += extra;
        kept.push(part);
    }

    if let Ok(partial) = PartialLanguageOutput::new(kept, usage.clone()) {
        Some(partial)
    } else {
        PartialLanguageOutput::new(Vec::new(), usage).ok()
    }
}

/// Strip a surrounding Markdown code fence (` ```<lang>\n...``` `) while keeping
/// non-fenced text verbatim so incremental streaming and terminal responses match.
fn strip_markdown_json_fence(input: &str) -> &str {
    let trimmed_start = input.trim_start();
    let Some(rest) = trimmed_start.strip_prefix("```") else {
        return input;
    };
    let Some(newline_idx) = rest.find('\n') else {
        // Incomplete opening fence line or single-line backticks with no newline.
        if let Some(body) = rest.strip_suffix("```") {
            return body.trim();
        }
        return input;
    };
    let body = &rest[newline_idx + 1..];
    let trimmed_end = body.trim_end();
    if let Some(without_close) = trimmed_end.strip_suffix("```") {
        without_close.trim_end()
    } else {
        body
    }
}

fn strip_partial_markdown_json_fence(input: &str) -> &str {
    let trimmed_start = input.trim_start();
    let Some(rest) = trimmed_start.strip_prefix("```") else {
        return input;
    };
    let Some(newline_idx) = rest.find('\n') else {
        return "";
    };
    let body = &rest[newline_idx + 1..];
    let trimmed_end = body.trim_end();
    if let Some(without_close) = trimmed_end.strip_suffix("```") {
        without_close.trim_end()
    } else {
        body
    }
}

const MAX_FENCE_HEADER_BYTES: usize = 128;
const MAX_FENCE_TRAILER_HOLDBACK_BYTES: usize = 64;

#[derive(Default)]
enum FenceStripState {
    #[default]
    Leading,
    OpeningHeader,
    Body,
    /// Closing ``` has been observed; buffer only trailing ASCII whitespace up to a hard cap.
    ClosingWhitespace,
    PassThrough,
}

#[derive(Default)]
struct StreamingFenceStripper {
    state: FenceStripState,
    buffer: String,
    trailer_holdback: String,
    closing_whitespace: String,
}

impl StreamingFenceStripper {
    fn push(&mut self, delta: &str) -> String {
        let mut out = String::new();
        match self.state {
            FenceStripState::PassThrough => {
                out.push_str(delta);
            }
            FenceStripState::Leading => {
                self.buffer.push_str(delta);
                let trimmed = self.buffer.trim_start();
                if trimmed.is_empty() {
                    if self.buffer.len() > MAX_FENCE_HEADER_BYTES {
                        self.state = FenceStripState::PassThrough;
                        out.push_str(&std::mem::take(&mut self.buffer));
                    }
                    return out;
                }
                if let Some(rest) = trimmed.strip_prefix("```") {
                    self.buffer = rest.to_string();
                    self.state = FenceStripState::OpeningHeader;
                    self.drain_opening_header(&mut out);
                } else if "```".starts_with(trimmed) {
                    // Still could be a split opening ``` fence.
                } else {
                    self.state = FenceStripState::PassThrough;
                    out.push_str(&std::mem::take(&mut self.buffer));
                }
            }
            FenceStripState::OpeningHeader => {
                self.buffer.push_str(delta);
                self.drain_opening_header(&mut out);
            }
            FenceStripState::Body => {
                self.push_body(delta, &mut out);
            }
            FenceStripState::ClosingWhitespace => {
                self.push_closing_whitespace(delta, &mut out);
            }
        }
        out
    }

    fn drain_opening_header(&mut self, out: &mut String) {
        if let Some(newline_idx) = self.buffer.find('\n') {
            let body = self.buffer[newline_idx + 1..].to_string();
            self.buffer.clear();
            self.state = FenceStripState::Body;
            self.push_body(&body, out);
        } else if self.buffer.len() > MAX_FENCE_HEADER_BYTES {
            let mut raw = String::from("```");
            raw.push_str(&std::mem::take(&mut self.buffer));
            self.state = FenceStripState::PassThrough;
            out.push_str(&raw);
        }
    }

    fn push_closing_whitespace(&mut self, chunk: &str, out: &mut String) {
        if chunk.bytes().all(|b| b.is_ascii_whitespace()) {
            // Keep bounded whitespace only; extra trailing spaces after a closing fence
            // are discarded if we finish in ClosingWhitespace.
            if self.closing_whitespace.len() < MAX_FENCE_TRAILER_HOLDBACK_BYTES {
                let take = (MAX_FENCE_TRAILER_HOLDBACK_BYTES - self.closing_whitespace.len())
                    .min(chunk.len());
                self.closing_whitespace.push_str(&chunk[..take]);
            }
            return;
        }
        // Non-whitespace arrived after ``` — it was NOT the final closing fence.
        let mut restored = std::mem::take(&mut self.trailer_holdback);
        restored.push_str(&std::mem::take(&mut self.closing_whitespace));
        restored.push_str(chunk);
        self.state = FenceStripState::Body;
        self.push_body(&restored, out);
    }

    fn push_body(&mut self, chunk: &str, out: &mut String) {
        self.trailer_holdback.push_str(chunk);
        let split_at = self
            .trailer_holdback
            .rfind(|ch: char| !ch.is_ascii_whitespace() && ch != '`')
            .map_or(0, |idx| {
                idx + self.trailer_holdback[idx..]
                    .chars()
                    .next()
                    .map_or(1, char::len_utf8)
            });
        if split_at > 0 {
            out.push_str(&self.trailer_holdback[..split_at]);
            self.trailer_holdback.drain(..split_at);
        }

        // If a candidate closing ``` fence is followed only by ASCII whitespace,
        // transition to ClosingWhitespace so arbitrarily long trailing whitespace stays O(1).
        if let Some(fence_pos) = self.trailer_holdback.rfind("```") {
            let after_fence = &self.trailer_holdback[fence_pos + 3..];
            if after_fence.bytes().all(|b| b.is_ascii_whitespace()) {
                let ws_keep = after_fence.len().min(MAX_FENCE_TRAILER_HOLDBACK_BYTES);
                self.closing_whitespace = after_fence[..ws_keep].to_string();
                self.trailer_holdback.truncate(fence_pos + 3);
                if self.trailer_holdback.len() > MAX_FENCE_TRAILER_HOLDBACK_BYTES {
                    let keep = self.trailer_holdback.len().saturating_sub(3);
                    if keep > MAX_FENCE_TRAILER_HOLDBACK_BYTES.saturating_sub(3) {
                        let flush = self.trailer_holdback.len() - 3;
                        out.push_str(&self.trailer_holdback[..flush]);
                        self.trailer_holdback.drain(..flush);
                    }
                }
                self.state = FenceStripState::ClosingWhitespace;
                return;
            }
        }

        // Always enforce a strict hard cap on trailer_holdback in Body state.
        if self.trailer_holdback.len() > MAX_FENCE_TRAILER_HOLDBACK_BYTES {
            let keep = trailing_prefix_len(&self.trailer_holdback, "```");
            let flush = self.trailer_holdback.len().saturating_sub(keep);
            if flush > 0 {
                out.push_str(&self.trailer_holdback[..flush]);
                self.trailer_holdback.drain(..flush);
            }
        }
    }

    fn finish(mut self) -> String {
        match self.state {
            FenceStripState::PassThrough => String::new(),
            FenceStripState::Leading => std::mem::take(&mut self.buffer),
            FenceStripState::OpeningHeader => {
                let mut raw = String::from("```");
                raw.push_str(&std::mem::take(&mut self.buffer));
                strip_markdown_json_fence(&raw).to_string()
            }
            FenceStripState::ClosingWhitespace | FenceStripState::Body => {
                let tail = self.trailer_holdback.trim_end();
                if let Some(before) = tail.strip_suffix("```") {
                    before.trim_end().to_string()
                } else {
                    self.trailer_holdback
                }
            }
        }
    }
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
        ) -> Result<LanguageResponse, Error> {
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
        let mut live_reasoning = String::new();
        let mut live_text = String::new();
        let mut failed = false;
        while let Some(event) = stream.next().await {
            match event {
                LanguageStreamEvent::ReasoningDelta { delta, .. } => {
                    live_reasoning.push_str(&delta)
                }
                LanguageStreamEvent::TextDelta { delta, .. } => live_text.push_str(&delta),
                LanguageStreamEvent::Terminal(StreamTerminal::Failed { error, partial }) => {
                    assert_eq!(error.kind(), ErrorKind::Unavailable);
                    let partial = partial.expect("partial output should be preserved");
                    assert_eq!(partial.output_text(), None);
                    assert_eq!(
                        partial.content(),
                        &[PartialLanguageOutputPart::Reasoning {
                            text: "partial".to_string()
                        }]
                    );
                    failed = true;
                }
                _ => {}
            }
        }
        assert!(failed);
        assert_eq!(live_reasoning, "partial");
        assert!(live_text.is_empty());
    }

    #[tokio::test]
    async fn extract_reasoning_preserves_whitespace_and_isolates_multiple_text_ids() {
        // Live streaming and terminal response must agree on whitespace outside tags.
        let base = StubModel::new("A<think>x</think> B", vec!["A<th", "ink>x</think>", " B"]);
        let wrapped = wrap_language_model(base).layer(ExtractReasoningMiddleware::think());

        let resp = wrapped
            .generate(
                LanguageRequest::new(vec![Message::user("q")]),
                CallOptions::default(),
            )
            .await
            .unwrap();
        assert_eq!(resp.output_text().as_deref(), Some("A B"));

        let mut stream = wrapped
            .stream(
                LanguageRequest::new(vec![Message::user("q")]),
                CallOptions::default(),
            )
            .await
            .unwrap();
        let mut live_text = String::new();
        let mut live_reasoning = String::new();
        let mut terminal_text = None;
        while let Some(event) = stream.next().await {
            match event {
                LanguageStreamEvent::TextDelta { delta, .. } => live_text.push_str(&delta),
                LanguageStreamEvent::ReasoningDelta { delta, .. } => {
                    live_reasoning.push_str(&delta)
                }
                LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }) => {
                    terminal_text = response.output_text();
                }
                _ => {}
            }
        }
        assert_eq!(live_reasoning, "x");
        assert_eq!(live_text, "A B");
        assert_eq!(terminal_text.as_deref(), Some("A B"));

        // Unclosed reasoning in text part t0 must not swallow normal text in t1.
        struct MultiPartModel(ModelDescriptor);
        impl Model for MultiPartModel {
            fn descriptor(&self) -> &ModelDescriptor {
                &self.0
            }
        }
        #[async_trait]
        impl LanguageModel for MultiPartModel {
            async fn generate(
                &self,
                _request: LanguageRequest,
                _options: CallOptions,
            ) -> Result<LanguageResponse, Error> {
                unreachable!()
            }
            async fn stream(
                &self,
                _request: LanguageRequest,
                options: CallOptions,
            ) -> Result<LanguageStream, Error> {
                Ok(established_stream(
                    options.cancellation().child(),
                    move |_| {
                        async_stream::stream! {
                            yield Ok(LanguageStreamEvent::TextStart { id: "t0".into() });
                            yield Ok(LanguageStreamEvent::TextDelta { id: "t0".into(), delta: "<think>unclosed".into() });
                            yield Ok(LanguageStreamEvent::TextEnd { id: "t0".into() });
                            yield Ok(LanguageStreamEvent::TextStart { id: "t1".into() });
                            yield Ok(LanguageStreamEvent::TextDelta { id: "t1".into(), delta: "visible".into() });
                            yield Ok(LanguageStreamEvent::TextEnd { id: "t1".into() });
                            let resp = LanguageResponse::new(
                                crate::LanguageTermination::Completed(LanguageCompletionReason::Stop),
                                vec![
                                    ContentPart::Text { text: "<think>unclosed".into() },
                                    ContentPart::Text { text: "visible".into() },
                                ],
                                Usage::default(),
                            ).unwrap();
                            yield Ok(LanguageStreamEvent::Terminal(StreamTerminal::Completed {
                                response: Box::new(resp),
                            }));
                        }
                    },
                ))
            }
        }

        let multi = wrap_language_model(MultiPartModel(ModelDescriptor::new(
            ProviderId::new("stub").unwrap(),
            ModelId::new("stub-multi").unwrap(),
            ModelFamily::Language,
        )))
        .layer(ExtractReasoningMiddleware::think());

        let mut stream = multi
            .stream(
                LanguageRequest::new(vec![Message::user("q")]),
                CallOptions::default(),
            )
            .await
            .unwrap();
        let mut multi_reasoning = String::new();
        let mut multi_text = String::new();
        let mut multi_terminal_text = None;
        while let Some(event) = stream.next().await {
            match event {
                LanguageStreamEvent::ReasoningDelta { delta, .. } => {
                    multi_reasoning.push_str(&delta)
                }
                LanguageStreamEvent::TextDelta { delta, .. } => multi_text.push_str(&delta),
                LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }) => {
                    multi_terminal_text = response.output_text();
                }
                _ => {}
            }
        }
        assert_eq!(multi_reasoning, "unclosed");
        assert_eq!(multi_text, "visible");
        assert_eq!(multi_terminal_text.as_deref(), Some("visible"));
    }

    #[tokio::test]
    async fn extract_json_strips_markdown_fence_in_generate_and_stream() {
        let base = StubModel::new(
            "```json\n{\"ok\":true}\n```",
            vec!["``", "`js", "on\n", "{\"ok\":", "true}\n`", "``"],
        );
        let wrapped = wrap_language_model(base).layer(ExtractJsonMiddleware::new());
        let resp = wrapped
            .generate(
                LanguageRequest::new(vec![Message::user("q")]),
                CallOptions::default(),
            )
            .await
            .unwrap();
        assert_eq!(resp.output_text().as_deref(), Some("{\"ok\":true}"));

        let mut stream = wrapped
            .stream(
                LanguageRequest::new(vec![Message::user("q")]),
                CallOptions::default(),
            )
            .await
            .unwrap();
        let mut streamed = String::new();
        let mut terminal = None;
        while let Some(event) = stream.next().await {
            match event {
                LanguageStreamEvent::TextDelta { delta, .. } => streamed.push_str(&delta),
                LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }) => {
                    terminal = response.output_text();
                }
                _ => {}
            }
        }
        assert_eq!(streamed, "{\"ok\":true}");
        assert_eq!(terminal.as_deref(), Some("{\"ok\":true}"));
    }

    #[test]
    fn default_settings_middleware_debug_redacts_system_prompt() {
        let mw = DefaultSettingsMiddleware::default().with_system("TOP_SECRET_SYSTEM_PROMPT");
        let debug = format!("{mw:?}");
        assert!(!debug.contains("TOP_SECRET_SYSTEM_PROMPT"));
        assert!(debug.contains("system_configured: true"));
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

    #[tokio::test]
    async fn middleware_preserves_tools_disabled_even_when_layer_replaces_call_options() {
        use std::sync::atomic::{AtomicBool, Ordering};

        struct InspectModel {
            desc: ModelDescriptor,
            saw_disabled: Arc<AtomicBool>,
        }
        impl Model for InspectModel {
            fn descriptor(&self) -> &ModelDescriptor {
                &self.desc
            }
        }
        #[async_trait]
        impl LanguageModel for InspectModel {
            async fn generate(
                &self,
                _request: LanguageRequest,
                options: CallOptions,
            ) -> Result<LanguageResponse, Error> {
                self.saw_disabled
                    .store(options.tools_disabled(), Ordering::SeqCst);
                Ok(LanguageResponse::new(
                    crate::LanguageTermination::Completed(LanguageCompletionReason::Stop),
                    vec![ContentPart::text("ok")],
                    Usage::default(),
                )
                .unwrap())
            }
            async fn stream(
                &self,
                _request: LanguageRequest,
                options: CallOptions,
            ) -> Result<LanguageStream, Error> {
                self.saw_disabled
                    .store(options.tools_disabled(), Ordering::SeqCst);
                Ok(established_stream(
                    options.cancellation().child(),
                    move |_| {
                        async_stream::stream! {
                            let resp = LanguageResponse::new(
                                crate::LanguageTermination::Completed(LanguageCompletionReason::Stop),
                                vec![ContentPart::text("ok")],
                                Usage::default(),
                            ).unwrap();
                            yield Ok(LanguageStreamEvent::Terminal(StreamTerminal::Completed {
                                response: Box::new(resp),
                            }));
                        }
                    },
                ))
            }
            fn supports_tool_suppression(&self) -> bool {
                true
            }
        }

        struct ReplacesOptionsMiddleware;
        #[async_trait]
        impl LanguageModelMiddleware for ReplacesOptionsMiddleware {
            fn transform_request(
                &self,
                request: LanguageRequest,
                _options: CallOptions,
                _model: &ModelDescriptor,
            ) -> Result<(LanguageRequest, CallOptions), Error> {
                Ok((request, CallOptions::default()))
            }
        }

        let desc = ModelDescriptor::new(
            ProviderId::new("stub").unwrap(),
            ModelId::new("m1").unwrap(),
            ModelFamily::Language,
        );
        let saw_disabled = Arc::new(AtomicBool::new(false));
        let wrapped = wrap_language_model(InspectModel {
            desc: desc.clone(),
            saw_disabled: Arc::clone(&saw_disabled),
        })
        .layer(ReplacesOptionsMiddleware);

        assert!(wrapped.supports_tool_suppression());
        wrapped
            .generate(
                LanguageRequest::new(vec![Message::user("hi")]),
                CallOptions::default().with_tools_disabled(true),
            )
            .await
            .unwrap();
        assert!(saw_disabled.load(Ordering::SeqCst));

        saw_disabled.store(false, Ordering::SeqCst);
        let mut stream = wrapped
            .stream(
                LanguageRequest::new(vec![Message::user("hi")]),
                CallOptions::default().with_tools_disabled(true),
            )
            .await
            .unwrap();
        while stream.next().await.is_some() {}
        assert!(saw_disabled.load(Ordering::SeqCst));

        // Also cover SimulateStreamingMiddleware (run_generate path).
        saw_disabled.store(false, Ordering::SeqCst);
        let simulated = wrap_language_model(InspectModel {
            desc,
            saw_disabled: Arc::clone(&saw_disabled),
        })
        .layer(ReplacesOptionsMiddleware)
        .layer(SimulateStreamingMiddleware::new());
        let mut stream = simulated
            .stream(
                LanguageRequest::new(vec![Message::user("hi")]),
                CallOptions::default().with_tools_disabled(true),
            )
            .await
            .unwrap();
        while stream.next().await.is_some() {}
        assert!(saw_disabled.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn extract_middlewares_transform_setup_error_partial_and_bound_open_parts() {
        struct SetupPartialFailModel(ModelDescriptor);
        impl Model for SetupPartialFailModel {
            fn descriptor(&self) -> &ModelDescriptor {
                &self.0
            }
        }
        #[async_trait]
        impl LanguageModel for SetupPartialFailModel {
            async fn generate(
                &self,
                _request: LanguageRequest,
                _options: CallOptions,
            ) -> Result<LanguageResponse, Error> {
                let partial = PartialLanguageOutput::new(
                    vec![PartialLanguageOutputPart::Text {
                        text: "<think>hidden</think>shown".to_string(),
                    }],
                    Usage::default(),
                )
                .unwrap();
                Err(Error::new(ErrorKind::Unavailable, "boom").with_partial(partial))
            }
            async fn stream(
                &self,
                _request: LanguageRequest,
                options: CallOptions,
            ) -> Result<LanguageStream, Error> {
                Ok(established_stream(
                    options.cancellation().child(),
                    move |_| {
                        async_stream::stream! {
                            for i in 0..=MAX_OPEN_TEXT_PARTS {
                                yield Ok(LanguageStreamEvent::TextStart { id: format!("p{i}") });
                            }
                        }
                    },
                ))
            }
        }

        let desc = ModelDescriptor::new(
            ProviderId::new("stub").unwrap(),
            ModelId::new("m2").unwrap(),
            ModelFamily::Language,
        );
        // Outer ExtractReasoning + inner SimulateStreaming: generate fails with tagged partial!
        let wrapped = wrap_language_model(SetupPartialFailModel(desc.clone()))
            .layer(ExtractReasoningMiddleware::think())
            .layer(SimulateStreamingMiddleware::new());
        let err = wrapped
            .stream(
                LanguageRequest::new(vec![Message::user("hi")]),
                CallOptions::default(),
            )
            .await
            .unwrap_err();
        let partial = err.partial().expect("partial preserved on setup error");
        assert_eq!(partial.output_text().as_deref(), Some("shown"));

        // Exceeding MAX_OPEN_TEXT_PARTS produces a typed ResponseLimit failure terminal.
        let capped = wrap_language_model(SetupPartialFailModel(desc))
            .layer(ExtractReasoningMiddleware::think());
        let mut stream = capped
            .stream(
                LanguageRequest::new(vec![Message::user("hi")]),
                CallOptions::default(),
            )
            .await
            .unwrap();
        let mut saw_limit = false;
        while let Some(event) = stream.next().await {
            if let LanguageStreamEvent::Terminal(StreamTerminal::Failed { error, .. }) = event {
                assert_eq!(error.kind(), ErrorKind::ResponseLimit);
                saw_limit = true;
            }
        }
        assert!(saw_limit);
    }

    #[test]
    fn extract_json_fence_parity_and_bounded_trailing_whitespace() {
        // Non-fenced JSON with whitespace stays verbatim in both modes.
        let raw = "  {\"a\":1}  ";
        assert_eq!(strip_markdown_json_fence(raw), raw);
        let mut stripper = StreamingFenceStripper::default();
        let mut streamed = stripper.push("  {\"a\"");
        streamed.push_str(&stripper.push(":1}  "));
        streamed.push_str(&stripper.finish());
        assert_eq!(streamed, raw);

        // Unclosed fence strips opening header consistently in both modes.
        let unclosed = "```json\n{\"a\":1";
        assert_eq!(strip_markdown_json_fence(unclosed), "{\"a\":1");
        let mut stripper = StreamingFenceStripper::default();
        let mut streamed = stripper.push("```json\n");
        streamed.push_str(&stripper.push("{\"a\":1"));
        streamed.push_str(&stripper.finish());
        assert_eq!(streamed, "{\"a\":1");

        // Long trailing whitespace after closing fence stays bounded and strips cleanly.
        let mut stripper = StreamingFenceStripper::default();
        let mut streamed = stripper.push("```json\n{\"a\":1}\n```");
        for _ in 0..20 {
            streamed.push_str(&stripper.push("        "));
        }
        assert!(stripper.closing_whitespace.len() <= MAX_FENCE_TRAILER_HOLDBACK_BYTES);
        streamed.push_str(&stripper.finish());
        assert_eq!(streamed, "{\"a\":1}");

        // O(N) partial truncation handles > 128 items cleanly.
        let many: Vec<_> = (0..300)
            .map(|i| PartialLanguageOutputPart::Text {
                text: format!("seg-{i}"),
            })
            .collect();
        let partial = rebuild_bounded_partial(many, Usage::default()).unwrap();
        assert_eq!(
            partial.content().len(),
            crate::DEFAULT_PARTIAL_LANGUAGE_OUTPUT_ITEM_COUNT_LIMIT
        );
    }
}
