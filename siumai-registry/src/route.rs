use std::collections::HashMap;
use std::fmt;
use std::sync::Arc;

use async_trait::async_trait;
use siumai_core::{
    AudioChunkStream, CallOptions, EmbeddingLimits, EmbeddingModel, EmbeddingRequest,
    EmbeddingResponse, Error, FallbackPlan, ImageEditModel, ImageEditRequest, ImageLimits,
    ImageModel, ImageRequest, ImageResponse, LanguageModel, LanguageRequest, LanguageResponse,
    LanguageStream, MaskSemantics, Model, ModelDescriptor, ModelLookupError, RerankLimits,
    RerankModel, RerankRequest, RerankResponse, RouteId, SpeechLimits, SpeechModel, SpeechRequest,
    SpeechResponse, SpeechStream, StreamingSpeechModel, StreamingTranscriptionModel,
    StreamingTranscriptionRequest, TranscriptionLimits, TranscriptionModel, TranscriptionRequest,
    TranscriptionResponse, TranscriptionStream, VideoJobId, VideoJobStatus, VideoModel,
    VideoRequest,
};

/// Route identity available while one model handle is resolved.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegistryModelContext {
    requested_route: RouteId,
    route: RouteId,
}

impl RegistryModelContext {
    pub(crate) fn new(requested_route: RouteId, route: RouteId) -> Self {
        Self {
            requested_route,
            route,
        }
    }

    /// Route present in the caller's `route:model` reference.
    pub fn requested_route(&self) -> &RouteId {
        &self.requested_route
    }

    /// Canonical configured route after alias resolution.
    pub fn route(&self) -> &RouteId {
        &self.route
    }
}

impl fmt::Display for RegistryModelContext {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.requested_route == self.route {
            write!(formatter, "route `{}`", self.route)
        } else {
            write!(
                formatter,
                "requested route `{}` (canonical route `{}`)",
                self.requested_route, self.route
            )
        }
    }
}

pub(crate) fn contextualize_lookup(error: ModelLookupError, route: &RouteId) -> ModelLookupError {
    match error {
        ModelLookupError::Construction { source } => ModelLookupError::Construction {
            source: ensure_error_route(source, route),
        },
        error => error,
    }
}

fn ensure_error_route(error: Error, route: &RouteId) -> Error {
    if error.context().route.is_some() {
        error
    } else {
        error.with_route(route.clone())
    }
}

fn effective_route(model: &(impl Model + ?Sized), route: RouteId) -> RouteId {
    model.route_id().cloned().unwrap_or(route)
}

fn resolve_options(options: CallOptions, route: &RouteId) -> Result<CallOptions, Error> {
    options
        .resolve_deadline()
        .map_err(Error::from)
        .map_err(|error| error.with_route(route.clone()))
}

pub(crate) fn with_language_route(
    context: &RegistryModelContext,
    model: Arc<dyn LanguageModel>,
) -> Arc<dyn LanguageModel> {
    Arc::new(RouteLanguageModel::new(model, context.route.clone()))
}

pub(crate) fn with_embedding_route(
    context: &RegistryModelContext,
    model: Arc<dyn EmbeddingModel>,
) -> Arc<dyn EmbeddingModel> {
    Arc::new(RouteEmbeddingModel::new(model, context.route.clone()))
}

pub(crate) fn with_rerank_route(
    context: &RegistryModelContext,
    model: Arc<dyn RerankModel>,
) -> Arc<dyn RerankModel> {
    Arc::new(RouteRerankModel::new(model, context.route.clone()))
}

pub(crate) fn with_image_route(
    context: &RegistryModelContext,
    model: Arc<dyn ImageModel>,
) -> Arc<dyn ImageModel> {
    Arc::new(RouteImageModel::new(model, context.route.clone()))
}

pub(crate) fn with_image_edit_route(
    context: &RegistryModelContext,
    model: Arc<dyn ImageEditModel>,
) -> Arc<dyn ImageEditModel> {
    Arc::new(RouteImageEditModel::new(model, context.route.clone()))
}

pub(crate) fn with_speech_route(
    context: &RegistryModelContext,
    model: Arc<dyn SpeechModel>,
) -> Arc<dyn SpeechModel> {
    Arc::new(RouteSpeechModel::new(model, context.route.clone()))
}

pub(crate) fn with_streaming_speech_route(
    context: &RegistryModelContext,
    model: Arc<dyn StreamingSpeechModel>,
) -> Arc<dyn StreamingSpeechModel> {
    Arc::new(RouteStreamingSpeechModel::new(model, context.route.clone()))
}

pub(crate) fn with_transcription_route(
    context: &RegistryModelContext,
    model: Arc<dyn TranscriptionModel>,
) -> Arc<dyn TranscriptionModel> {
    Arc::new(RouteTranscriptionModel::new(model, context.route.clone()))
}

pub(crate) fn with_streaming_transcription_route(
    context: &RegistryModelContext,
    model: Arc<dyn StreamingTranscriptionModel>,
) -> Arc<dyn StreamingTranscriptionModel> {
    Arc::new(RouteStreamingTranscriptionModel::new(
        model,
        context.route.clone(),
    ))
}

pub(crate) fn with_video_route(
    context: &RegistryModelContext,
    model: Arc<dyn VideoModel>,
) -> Arc<dyn VideoModel> {
    Arc::new(RouteVideoModel::new(model, context.route.clone()))
}

const MAX_ROUTE_FALLBACK_DEPTH: usize = 16;
type RoutedFallbackMemo = HashMap<(usize, usize, RouteId), Arc<dyn LanguageModel>>;

struct RouteLanguageModel {
    inner: Arc<dyn LanguageModel>,
    route: RouteId,
    routed_fallback_candidates: Option<Arc<[Arc<dyn LanguageModel>]>>,
}

impl RouteLanguageModel {
    fn new(inner: Arc<dyn LanguageModel>, route: RouteId) -> Self {
        let route = effective_route(inner.as_ref(), route);
        let mut memo = HashMap::new();
        Self::from_parts(inner, route, 0, &mut memo)
    }

    fn from_parts(
        inner: Arc<dyn LanguageModel>,
        route: RouteId,
        depth: usize,
        memo: &mut RoutedFallbackMemo,
    ) -> Self {
        let routed_fallback_candidates = if depth < MAX_ROUTE_FALLBACK_DEPTH {
            inner.fallback_plan().map(|plan| {
                let candidates: Vec<Arc<dyn LanguageModel>> = plan
                    .candidates()
                    .iter()
                    .map(|candidate| {
                        if candidate.fallback_plan().is_none() && candidate.route_id().is_some() {
                            return Arc::clone(candidate);
                        }
                        let route = effective_route(candidate.as_ref(), route.clone());
                        let key = (
                            Arc::as_ptr(candidate).cast::<()>() as usize,
                            depth + 1,
                            route.clone(),
                        );
                        if let Some(cached) = memo.get(&key) {
                            return Arc::clone(cached);
                        }
                        let wrapped: Arc<dyn LanguageModel> = Arc::new(Self::from_parts(
                            Arc::clone(candidate),
                            route,
                            depth + 1,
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
            route,
            routed_fallback_candidates,
        }
    }
}

impl Model for RouteLanguageModel {
    fn descriptor(&self) -> &ModelDescriptor {
        self.inner.descriptor()
    }

    fn route_id(&self) -> Option<&RouteId> {
        Some(&self.route)
    }
}

#[async_trait]
impl LanguageModel for RouteLanguageModel {
    async fn generate(
        &self,
        request: LanguageRequest,
        options: CallOptions,
    ) -> Result<LanguageResponse, Error> {
        let options = resolve_options(options, &self.route)?;
        self.inner
            .generate(
                request,
                options.with_selected_route_context(self.route.clone()),
            )
            .await
            .map(|response| {
                let route = response.executed_route().unwrap_or(&self.route).clone();
                response
                    .ensure_execution_identity(self.inner.descriptor().clone(), Some(route.clone()))
                    .ensure_executed_route(route)
            })
            .map_err(|error| ensure_error_route(error, &self.route))
    }

    async fn stream(
        &self,
        request: LanguageRequest,
        options: CallOptions,
    ) -> Result<LanguageStream, Error> {
        let options = resolve_options(options, &self.route)?;
        self.inner
            .stream(
                request,
                options.with_selected_route_context(self.route.clone()),
            )
            .await
            .map(|stream| {
                let route = stream.executed_route().unwrap_or(&self.route).clone();
                stream
                    .ensure_execution_identity(self.inner.descriptor().clone(), Some(route.clone()))
                    .with_route_context(route)
            })
            .map_err(|error| ensure_error_route(error, &self.route))
    }

    fn supports_tool_suppression(&self) -> bool {
        self.inner.supports_tool_suppression()
    }

    fn structured_output_schema_rules(&self) -> siumai_core::StructuredOutputSchemaRules {
        self.inner.structured_output_schema_rules()
    }

    fn fallback_plan(&self) -> Option<FallbackPlan<'_>> {
        let plan = self.inner.fallback_plan()?;
        if let Some(candidates) = self.routed_fallback_candidates.as_deref() {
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
        self.inner.requires_uncached_response()
    }
}

macro_rules! route_model_wrapper {
    ($wrapper:ident, $trait:ident, $limits:ident, $request:ident, $response:ident, $method:ident) => {
        struct $wrapper {
            inner: Arc<dyn $trait>,
            route: RouteId,
        }

        impl $wrapper {
            fn new(inner: Arc<dyn $trait>, route: RouteId) -> Self {
                let route = effective_route(inner.as_ref(), route);
                Self { inner, route }
            }
        }

        impl Model for $wrapper {
            fn descriptor(&self) -> &ModelDescriptor {
                self.inner.descriptor()
            }

            fn route_id(&self) -> Option<&RouteId> {
                Some(&self.route)
            }
        }

        #[async_trait]
        impl $trait for $wrapper {
            fn limits(&self) -> $limits {
                self.inner.limits()
            }

            async fn $method(
                &self,
                request: $request,
                options: CallOptions,
            ) -> Result<$response, Error> {
                let options = resolve_options(options, &self.route)?;
                self.inner
                    .$method(
                        request,
                        options.with_selected_route_context(self.route.clone()),
                    )
                    .await
                    .map_err(|error| ensure_error_route(error, &self.route))
            }
        }
    };
}

route_model_wrapper!(
    RouteEmbeddingModel,
    EmbeddingModel,
    EmbeddingLimits,
    EmbeddingRequest,
    EmbeddingResponse,
    embed
);
route_model_wrapper!(
    RouteRerankModel,
    RerankModel,
    RerankLimits,
    RerankRequest,
    RerankResponse,
    rerank
);
route_model_wrapper!(
    RouteImageModel,
    ImageModel,
    ImageLimits,
    ImageRequest,
    ImageResponse,
    generate_image
);
route_model_wrapper!(
    RouteSpeechModel,
    SpeechModel,
    SpeechLimits,
    SpeechRequest,
    SpeechResponse,
    synthesize
);
route_model_wrapper!(
    RouteStreamingSpeechModel,
    StreamingSpeechModel,
    SpeechLimits,
    SpeechRequest,
    SpeechStream,
    stream_speech
);
route_model_wrapper!(
    RouteTranscriptionModel,
    TranscriptionModel,
    TranscriptionLimits,
    TranscriptionRequest,
    TranscriptionResponse,
    transcribe
);

struct RouteStreamingTranscriptionModel {
    inner: Arc<dyn StreamingTranscriptionModel>,
    route: RouteId,
}

impl RouteStreamingTranscriptionModel {
    fn new(inner: Arc<dyn StreamingTranscriptionModel>, route: RouteId) -> Self {
        let route = effective_route(inner.as_ref(), route);
        Self { inner, route }
    }
}

impl Model for RouteStreamingTranscriptionModel {
    fn descriptor(&self) -> &ModelDescriptor {
        self.inner.descriptor()
    }

    fn route_id(&self) -> Option<&RouteId> {
        Some(&self.route)
    }
}

#[async_trait]
impl StreamingTranscriptionModel for RouteStreamingTranscriptionModel {
    async fn stream_transcribe(
        &self,
        request: StreamingTranscriptionRequest,
        audio: AudioChunkStream,
        options: CallOptions,
    ) -> Result<TranscriptionStream, Error> {
        let options = resolve_options(options, &self.route)?;
        self.inner
            .stream_transcribe(
                request,
                audio,
                options.with_selected_route_context(self.route.clone()),
            )
            .await
            .map_err(|error| ensure_error_route(error, &self.route))
    }
}

struct RouteImageEditModel {
    inner: Arc<dyn ImageEditModel>,
    route: RouteId,
}

impl RouteImageEditModel {
    fn new(inner: Arc<dyn ImageEditModel>, route: RouteId) -> Self {
        let route = effective_route(inner.as_ref(), route);
        Self { inner, route }
    }
}

impl Model for RouteImageEditModel {
    fn descriptor(&self) -> &ModelDescriptor {
        self.inner.descriptor()
    }

    fn route_id(&self) -> Option<&RouteId> {
        Some(&self.route)
    }
}

#[async_trait]
impl ImageEditModel for RouteImageEditModel {
    fn limits(&self) -> ImageLimits {
        self.inner.limits()
    }

    fn supported_mask_semantics(&self) -> Option<MaskSemantics> {
        self.inner.supported_mask_semantics()
    }

    async fn edit_image(
        &self,
        request: ImageEditRequest,
        options: CallOptions,
    ) -> Result<ImageResponse, Error> {
        let options = resolve_options(options, &self.route)?;
        self.inner
            .edit_image(
                request,
                options.with_selected_route_context(self.route.clone()),
            )
            .await
            .map_err(|error| ensure_error_route(error, &self.route))
    }
}

struct RouteVideoModel {
    inner: Arc<dyn VideoModel>,
    route: RouteId,
}

impl RouteVideoModel {
    fn new(inner: Arc<dyn VideoModel>, route: RouteId) -> Self {
        let route = effective_route(inner.as_ref(), route);
        Self { inner, route }
    }
}

impl Model for RouteVideoModel {
    fn descriptor(&self) -> &ModelDescriptor {
        self.inner.descriptor()
    }

    fn route_id(&self) -> Option<&RouteId> {
        Some(&self.route)
    }
}

#[async_trait]
impl VideoModel for RouteVideoModel {
    async fn submit_video(
        &self,
        request: VideoRequest,
        options: CallOptions,
    ) -> Result<VideoJobStatus, Error> {
        let options = resolve_options(options, &self.route)?;
        self.inner
            .submit_video(
                request,
                options.with_selected_route_context(self.route.clone()),
            )
            .await
            .map_err(|error| ensure_error_route(error, &self.route))
    }

    async fn video_status(
        &self,
        job_id: &VideoJobId,
        options: CallOptions,
    ) -> Result<VideoJobStatus, Error> {
        let options = resolve_options(options, &self.route)?;
        self.inner
            .video_status(
                job_id,
                options.with_selected_route_context(self.route.clone()),
            )
            .await
            .map_err(|error| ensure_error_route(error, &self.route))
    }
}

#[cfg(test)]
mod tests;
