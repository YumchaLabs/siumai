use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use siumai_core::{
    EmbeddingModel, ImageEditModel, ImageModel, LanguageModel, ModelId, ProviderRegistration,
    RerankModel, RouteId, SpeechModel, TranscriptionModel, VideoModel,
};

use crate::route::{
    RegistryModelContext, contextualize_lookup, with_embedding_route, with_image_edit_route,
    with_image_route, with_language_route, with_rerank_route, with_speech_route,
    with_transcription_route, with_video_route,
};
use crate::{RegistryBuildError, RegistryResolveError, TryIntoModelReference};

/// Immutable route table shared by cheap [`Registry`] handles.
#[derive(Debug, Clone, Default)]
pub struct RegistrySnapshot {
    routes: BTreeMap<RouteId, ProviderRegistration>,
    aliases: BTreeMap<RouteId, RouteId>,
}

impl RegistrySnapshot {
    pub fn routes(&self) -> impl ExactSizeIterator<Item = (&RouteId, &ProviderRegistration)> {
        self.routes.iter()
    }

    /// Return aliases flattened to their final provider route.
    pub fn aliases(&self) -> impl ExactSizeIterator<Item = (&RouteId, &RouteId)> {
        self.aliases.iter()
    }

    pub fn registration(&self, route: &RouteId) -> Option<&ProviderRegistration> {
        self.canonical_route(route)
            .and_then(|route| self.routes.get(route))
    }

    fn canonical_route(&self, route: &RouteId) -> Option<&RouteId> {
        if let Some((route, _)) = self.routes.get_key_value(route) {
            Some(route)
        } else {
            self.aliases.get(route)
        }
    }
}

/// A cheap immutable router over configured provider registrations.
#[derive(Debug, Clone, Default)]
pub struct Registry {
    snapshot: Arc<RegistrySnapshot>,
}

impl Registry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn builder() -> RegistryBuilder {
        RegistryBuilder::new()
    }

    pub fn from_snapshot(snapshot: Arc<RegistrySnapshot>) -> Self {
        Self { snapshot }
    }

    pub fn snapshot(&self) -> Arc<RegistrySnapshot> {
        self.snapshot.clone()
    }

    /// Start a new snapshot from the current immutable route table.
    pub fn edit(&self) -> RegistryBuilder {
        RegistryBuilder {
            routes: self.snapshot.routes.clone(),
            aliases: self.snapshot.aliases.clone(),
        }
    }

    pub fn language_model(
        &self,
        reference: impl TryIntoModelReference,
    ) -> Result<Arc<dyn LanguageModel>, RegistryResolveError> {
        let (registration, model, context) = self.resolve(reference)?;
        let model =
            registration
                .language_model(model)
                .map_err(|error| RegistryResolveError::Model {
                    context: context.clone(),
                    source: Box::new(contextualize_lookup(error, context.route())),
                })?;
        Ok(with_language_route(&context, model))
    }

    pub fn embedding_model(
        &self,
        reference: impl TryIntoModelReference,
    ) -> Result<Arc<dyn EmbeddingModel>, RegistryResolveError> {
        let (registration, model, context) = self.resolve(reference)?;
        let model =
            registration
                .embedding_model(model)
                .map_err(|error| RegistryResolveError::Model {
                    context: context.clone(),
                    source: Box::new(contextualize_lookup(error, context.route())),
                })?;
        Ok(with_embedding_route(&context, model))
    }

    pub fn rerank_model(
        &self,
        reference: impl TryIntoModelReference,
    ) -> Result<Arc<dyn RerankModel>, RegistryResolveError> {
        let (registration, model, context) = self.resolve(reference)?;
        let model =
            registration
                .rerank_model(model)
                .map_err(|error| RegistryResolveError::Model {
                    context: context.clone(),
                    source: Box::new(contextualize_lookup(error, context.route())),
                })?;
        Ok(with_rerank_route(&context, model))
    }

    pub fn image_model(
        &self,
        reference: impl TryIntoModelReference,
    ) -> Result<Arc<dyn ImageModel>, RegistryResolveError> {
        let (registration, model, context) = self.resolve(reference)?;
        let model =
            registration
                .image_model(model)
                .map_err(|error| RegistryResolveError::Model {
                    context: context.clone(),
                    source: Box::new(contextualize_lookup(error, context.route())),
                })?;
        Ok(with_image_route(&context, model))
    }

    pub fn image_edit_model(
        &self,
        reference: impl TryIntoModelReference,
    ) -> Result<Arc<dyn ImageEditModel>, RegistryResolveError> {
        let (registration, model, context) = self.resolve(reference)?;
        let model =
            registration
                .image_edit_model(model)
                .map_err(|error| RegistryResolveError::Model {
                    context: context.clone(),
                    source: Box::new(contextualize_lookup(error, context.route())),
                })?;
        Ok(with_image_edit_route(&context, model))
    }

    pub fn speech_model(
        &self,
        reference: impl TryIntoModelReference,
    ) -> Result<Arc<dyn SpeechModel>, RegistryResolveError> {
        let (registration, model, context) = self.resolve(reference)?;
        let model =
            registration
                .speech_model(model)
                .map_err(|error| RegistryResolveError::Model {
                    context: context.clone(),
                    source: Box::new(contextualize_lookup(error, context.route())),
                })?;
        Ok(with_speech_route(&context, model))
    }

    pub fn transcription_model(
        &self,
        reference: impl TryIntoModelReference,
    ) -> Result<Arc<dyn TranscriptionModel>, RegistryResolveError> {
        let (registration, model, context) = self.resolve(reference)?;
        let model = registration.transcription_model(model).map_err(|error| {
            RegistryResolveError::Model {
                context: context.clone(),
                source: Box::new(contextualize_lookup(error, context.route())),
            }
        })?;
        Ok(with_transcription_route(&context, model))
    }

    pub fn video_model(
        &self,
        reference: impl TryIntoModelReference,
    ) -> Result<Arc<dyn VideoModel>, RegistryResolveError> {
        let (registration, model, context) = self.resolve(reference)?;
        let model =
            registration
                .video_model(model)
                .map_err(|error| RegistryResolveError::Model {
                    context: context.clone(),
                    source: Box::new(contextualize_lookup(error, context.route())),
                })?;
        Ok(with_video_route(&context, model))
    }

    fn resolve(
        &self,
        reference: impl TryIntoModelReference,
    ) -> Result<(&ProviderRegistration, ModelId, RegistryModelContext), RegistryResolveError> {
        let reference = reference.try_into_model_reference()?;
        let (route, model) = reference.into_parts();
        let canonical_route = self
            .snapshot
            .canonical_route(&route)
            .cloned()
            .ok_or_else(|| RegistryResolveError::UnknownRoute {
                route: route.clone(),
            })?;
        let registration = self
            .snapshot
            .routes
            .get(&canonical_route)
            .expect("canonical route must have a registration");
        Ok((
            registration,
            model,
            RegistryModelContext::new(route, canonical_route),
        ))
    }
}

/// Mutable assembly for one immutable registry snapshot.
#[derive(Debug, Clone, Default)]
pub struct RegistryBuilder {
    routes: BTreeMap<RouteId, ProviderRegistration>,
    aliases: BTreeMap<RouteId, RouteId>,
}

impl RegistryBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(
        &mut self,
        route: RouteId,
        registration: ProviderRegistration,
    ) -> Result<&mut Self, RegistryBuildError> {
        if self.aliases.contains_key(&route) {
            return Err(RegistryBuildError::RouteAliasConflict { route });
        }
        if self.routes.contains_key(&route) {
            return Err(RegistryBuildError::DuplicateRoute { route });
        }
        self.routes.insert(route, registration);
        Ok(self)
    }

    /// Parse and register a route from its textual form.
    pub fn register_named(
        &mut self,
        route: impl AsRef<str>,
        registration: ProviderRegistration,
    ) -> Result<&mut Self, RegistryBuildError> {
        self.register(RouteId::new(route)?, registration)
    }

    /// Replace an existing route without mutating any previously built snapshot.
    pub fn replace(
        &mut self,
        route: RouteId,
        registration: ProviderRegistration,
    ) -> Result<&mut Self, RegistryBuildError> {
        let entry =
            self.routes
                .get_mut(&route)
                .ok_or_else(|| RegistryBuildError::MissingRoute {
                    route: route.clone(),
                })?;
        *entry = registration;
        Ok(self)
    }

    /// Parse and replace a route from its textual form.
    pub fn replace_named(
        &mut self,
        route: impl AsRef<str>,
        registration: ProviderRegistration,
    ) -> Result<&mut Self, RegistryBuildError> {
        self.replace(RouteId::new(route)?, registration)
    }

    pub fn alias(
        &mut self,
        alias: RouteId,
        target: RouteId,
    ) -> Result<&mut Self, RegistryBuildError> {
        if self.routes.contains_key(&alias) {
            return Err(RegistryBuildError::RouteAliasConflict { route: alias });
        }
        if self.aliases.contains_key(&alias) {
            return Err(RegistryBuildError::DuplicateAlias { alias });
        }
        self.aliases.insert(alias, target);
        Ok(self)
    }

    /// Parse and register an alias from textual route IDs.
    pub fn alias_named(
        &mut self,
        alias: impl AsRef<str>,
        target: impl AsRef<str>,
    ) -> Result<&mut Self, RegistryBuildError> {
        self.alias(RouteId::new(alias)?, RouteId::new(target)?)
    }

    pub fn build(self) -> Result<Registry, RegistryBuildError> {
        let aliases = flatten_aliases(&self.routes, &self.aliases)?;
        Ok(Registry::from_snapshot(Arc::new(RegistrySnapshot {
            routes: self.routes,
            aliases,
        })))
    }
}

fn flatten_aliases(
    routes: &BTreeMap<RouteId, ProviderRegistration>,
    aliases: &BTreeMap<RouteId, RouteId>,
) -> Result<BTreeMap<RouteId, RouteId>, RegistryBuildError> {
    aliases
        .keys()
        .map(|alias| {
            let mut current = alias;
            let mut visited = BTreeSet::new();
            loop {
                if !visited.insert(current.clone()) {
                    return Err(RegistryBuildError::AliasCycle {
                        route: current.clone(),
                    });
                }
                let Some(target) = aliases.get(current) else {
                    if routes.contains_key(current) {
                        return Ok((alias.clone(), current.clone()));
                    }
                    return Err(RegistryBuildError::UnknownAliasTarget {
                        alias: alias.clone(),
                        target: current.clone(),
                    });
                };
                current = target;
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    use async_trait::async_trait;
    use siumai_core::testing::MockLanguageModel;
    use siumai_core::{
        ApiModeId, CacheMiddleware, CallOptions, EmbeddingLimits, EmbeddingRequest,
        EmbeddingResponse, Error, ErrorContext, ErrorKind, GuardrailDecision, GuardrailMiddleware,
        ImageRequest, ImageResponse, LanguageCompletionReason, LanguageRequest, LanguageResponse,
        LanguageStream, Message, Model, ModelDescriptor, ModelFamily, ModelLookupError,
        ModelOperation, ProtocolId, ProviderId, ProviderInstanceId, ProviderScope, RerankRequest,
        RerankResponse, SpeechRequest, SpeechResponse, TranscriptionRequest, TranscriptionResponse,
        Usage, wrap_language_model, wrap_shared_language_model,
    };

    use super::*;

    #[derive(Debug)]
    struct FakeLanguageModel {
        descriptor: ModelDescriptor,
        runtime: Arc<usize>,
    }

    #[derive(Debug)]
    struct DeadlineLanguageModel {
        descriptor: ModelDescriptor,
        observed: Arc<Mutex<Vec<CallOptions>>>,
    }

    impl Model for FakeLanguageModel {
        fn descriptor(&self) -> &ModelDescriptor {
            &self.descriptor
        }
    }

    impl Model for DeadlineLanguageModel {
        fn descriptor(&self) -> &ModelDescriptor {
            &self.descriptor
        }
    }

    #[async_trait]
    impl LanguageModel for DeadlineLanguageModel {
        async fn generate(
            &self,
            _request: LanguageRequest,
            options: CallOptions,
        ) -> Result<LanguageResponse, Error> {
            self.observed.lock().unwrap().push(options);
            Ok(LanguageResponse::completed(
                Vec::new(),
                LanguageCompletionReason::Stop,
                Usage::default(),
            )
            .unwrap())
        }

        async fn stream(
            &self,
            _request: LanguageRequest,
            _options: CallOptions,
        ) -> Result<LanguageStream, Error> {
            unreachable!("deadline contract uses generate")
        }
    }

    #[async_trait]
    impl LanguageModel for FakeLanguageModel {
        async fn generate(
            &self,
            _request: LanguageRequest,
            _options: CallOptions,
        ) -> Result<LanguageResponse, Error> {
            Ok(LanguageResponse::completed(
                Vec::new(),
                LanguageCompletionReason::Stop,
                Usage::default(),
            )
            .unwrap()
            .with_id(self.runtime.to_string())
            .with_model(self.descriptor.model().clone()))
        }

        async fn stream(
            &self,
            _request: LanguageRequest,
            _options: CallOptions,
        ) -> Result<LanguageStream, Error> {
            unreachable!("registry tests only exercise construction")
        }
    }

    macro_rules! fake_family_model {
        ($name:ident, $trait:ident, $method:ident, $request:ty, $response:ty) => {
            #[derive(Debug)]
            struct $name {
                descriptor: ModelDescriptor,
            }

            impl Model for $name {
                fn descriptor(&self) -> &ModelDescriptor {
                    &self.descriptor
                }
            }

            #[async_trait]
            impl $trait for $name {
                async fn $method(
                    &self,
                    _request: $request,
                    _options: CallOptions,
                ) -> Result<$response, Error> {
                    unreachable!("registry tests only exercise construction")
                }
            }
        };
    }

    fake_family_model!(
        FakeEmbeddingModel,
        EmbeddingModel,
        embed,
        EmbeddingRequest,
        EmbeddingResponse
    );
    fake_family_model!(
        FakeRerankModel,
        RerankModel,
        rerank,
        RerankRequest,
        RerankResponse
    );
    fake_family_model!(
        FakeImageModel,
        ImageModel,
        generate_image,
        ImageRequest,
        ImageResponse
    );
    fake_family_model!(
        FakeSpeechModel,
        SpeechModel,
        synthesize,
        SpeechRequest,
        SpeechResponse
    );
    fake_family_model!(
        FakeTranscriptionModel,
        TranscriptionModel,
        transcribe,
        TranscriptionRequest,
        TranscriptionResponse
    );

    #[derive(Debug)]
    struct FailingEmbeddingModel {
        descriptor: ModelDescriptor,
        calls: Arc<AtomicUsize>,
    }

    #[derive(Debug)]
    struct FailingLanguageModel {
        descriptor: ModelDescriptor,
    }

    impl Model for FailingEmbeddingModel {
        fn descriptor(&self) -> &ModelDescriptor {
            &self.descriptor
        }
    }

    #[async_trait]
    impl EmbeddingModel for FailingEmbeddingModel {
        fn limits(&self) -> EmbeddingLimits {
            EmbeddingLimits {
                max_inputs: Some(7),
                max_input_tokens: None,
            }
        }

        async fn embed(
            &self,
            _request: EmbeddingRequest,
            _options: CallOptions,
        ) -> Result<EmbeddingResponse, Error> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Err(
                Error::new(ErrorKind::Provider, "scripted provider failure").with_context(
                    ErrorContext {
                        operation: Some(ModelOperation::Embed),
                        provider: Some(self.provider_id().clone()),
                        route: None,
                        model: Some(self.model_id().clone()),
                    },
                ),
            )
        }
    }

    impl Model for FailingLanguageModel {
        fn descriptor(&self) -> &ModelDescriptor {
            &self.descriptor
        }
    }

    #[async_trait]
    impl LanguageModel for FailingLanguageModel {
        async fn generate(
            &self,
            _request: LanguageRequest,
            _options: CallOptions,
        ) -> Result<LanguageResponse, Error> {
            Err(
                Error::new(ErrorKind::Provider, "scripted language failure").with_context(
                    ErrorContext {
                        operation: Some(ModelOperation::Generate),
                        provider: Some(self.provider_id().clone()),
                        route: None,
                        model: Some(self.model_id().clone()),
                    },
                ),
            )
        }

        async fn stream(
            &self,
            _request: LanguageRequest,
            _options: CallOptions,
        ) -> Result<LanguageStream, Error> {
            Err(Error::new(
                ErrorKind::Transport,
                "scripted stream establishment failure",
            )
            .with_context(ErrorContext {
                operation: Some(ModelOperation::Stream),
                provider: Some(self.provider_id().clone()),
                route: None,
                model: Some(self.model_id().clone()),
            }))
        }
    }

    fn registration(
        runtime: Arc<usize>,
        constructions: Arc<AtomicUsize>,
        mode: &str,
    ) -> ProviderRegistration {
        let scope = Arc::new(
            ProviderScope::new(ProviderId::new("fake").unwrap())
                .with_protocol(ProtocolId::new("native").unwrap())
                .with_api_mode(ApiModeId::new(mode).unwrap()),
        );
        let factory_scope = scope.clone();
        let instance_id = ProviderInstanceId::new();
        ProviderRegistration::from_language(
            scope,
            Arc::new(move |model| {
                constructions.fetch_add(1, Ordering::SeqCst);
                Ok(Arc::new(FakeLanguageModel {
                    descriptor: ModelDescriptor::from_scope(
                        factory_scope.clone(),
                        model,
                        ModelFamily::Language,
                        instance_id.clone(),
                    ),
                    runtime: runtime.clone(),
                }) as Arc<dyn LanguageModel>)
            }),
        )
    }

    fn all_family_registration() -> ProviderRegistration {
        let scope = Arc::new(ProviderScope::new(ProviderId::new("all-families").unwrap()));
        let instance_id = ProviderInstanceId::new();

        macro_rules! factory {
            ($model:ident, $trait:ident, $family:ident) => {{
                let scope = scope.clone();
                let instance_id = instance_id.clone();
                Arc::new(move |model| {
                    Ok(Arc::new($model {
                        descriptor: ModelDescriptor::from_scope(
                            scope.clone(),
                            model,
                            ModelFamily::$family,
                            instance_id.clone(),
                        ),
                    }) as Arc<dyn $trait>)
                })
            }};
        }

        ProviderRegistration::from_language(
            scope.clone(),
            Arc::new({
                let scope = scope.clone();
                let instance_id = instance_id.clone();
                move |model| {
                    Ok(Arc::new(FakeLanguageModel {
                        descriptor: ModelDescriptor::from_scope(
                            scope.clone(),
                            model,
                            ModelFamily::Language,
                            instance_id.clone(),
                        ),
                        runtime: Arc::new(1),
                    }) as Arc<dyn LanguageModel>)
                }
            }),
        )
        .bind_embedding(
            scope.clone(),
            factory!(FakeEmbeddingModel, EmbeddingModel, Embedding),
        )
        .unwrap()
        .bind_rerank(
            scope.clone(),
            factory!(FakeRerankModel, RerankModel, Rerank),
        )
        .unwrap()
        .bind_image(scope.clone(), factory!(FakeImageModel, ImageModel, Image))
        .unwrap()
        .bind_speech(
            scope.clone(),
            factory!(FakeSpeechModel, SpeechModel, Speech),
        )
        .unwrap()
        .bind_transcription(
            scope.clone(),
            factory!(FakeTranscriptionModel, TranscriptionModel, Transcription),
        )
        .unwrap()
    }

    fn failing_language_registration() -> ProviderRegistration {
        let scope = Arc::new(ProviderScope::new(ProviderId::new("failing").unwrap()));
        let factory_scope = scope.clone();
        let instance_id = ProviderInstanceId::new();
        ProviderRegistration::from_language(
            scope,
            Arc::new(move |model| {
                Ok(Arc::new(FailingLanguageModel {
                    descriptor: ModelDescriptor::from_scope(
                        factory_scope.clone(),
                        model,
                        ModelFamily::Language,
                        instance_id.clone(),
                    ),
                }) as Arc<dyn LanguageModel>)
            }),
        )
    }

    fn route(value: &str) -> RouteId {
        RouteId::new(value).unwrap()
    }

    #[tokio::test]
    async fn resolved_guarded_model_keeps_dynamic_policy_when_wrapped_by_a_cache() {
        let mock = MockLanguageModel::new().with_text("allowed");
        let blocked = Arc::new(AtomicBool::new(false));
        let guarded = wrap_language_model(mock.clone()).layer(
            GuardrailMiddleware::builder()
                .before_request({
                    let blocked = blocked.clone();
                    move |_, _| {
                        if blocked.load(Ordering::SeqCst) {
                            GuardrailDecision::Reject {
                                reason: "policy changed".into(),
                            }
                        } else {
                            GuardrailDecision::Allow
                        }
                    }
                })
                .build(),
        );
        let registration = ProviderRegistration::from_language(
            Arc::new(guarded.descriptor().scope().clone()),
            Arc::new(move |_| Ok(Arc::new(guarded.clone()) as Arc<dyn LanguageModel>)),
        );
        let mut builder = Registry::builder();
        builder.register_named("guarded", registration).unwrap();
        let routed = builder
            .build()
            .unwrap()
            .language_model("guarded:mock-model")
            .unwrap();
        assert!(routed.supports_tool_suppression());
        let model = wrap_shared_language_model(routed).layer(CacheMiddleware::in_memory(4));
        let request = LanguageRequest::new(vec![Message::user("fixture")]);
        let response = model
            .generate(request.clone(), CallOptions::default())
            .await
            .unwrap();
        assert_eq!(response.output_text().as_deref(), Some("allowed"));

        blocked.store(true, Ordering::SeqCst);
        let error = model
            .generate(request, CallOptions::default())
            .await
            .unwrap_err();
        assert_eq!(error.message(), "guardrail rejected the language request");
        assert_eq!(
            error.context().route.as_ref().map(RouteId::as_str),
            Some("guarded")
        );
        assert_eq!(mock.call_count(), 1);
    }

    #[tokio::test]
    async fn shared_caches_distinguish_canonical_routes_and_configured_instances() {
        for cache_inside_registry in [false, true] {
            let mock = MockLanguageModel::new()
                .with_text("primary")
                .with_text("alternate");
            let independent = MockLanguageModel::new().with_text("independent");
            assert_eq!(mock.descriptor(), independent.descriptor());
            let cache = CacheMiddleware::in_memory(8);
            let registration = |mock: &MockLanguageModel| {
                let scope = Arc::new(mock.descriptor().scope().clone());
                let mut wrapped = wrap_language_model(mock.clone());
                if cache_inside_registry {
                    wrapped = wrapped.layer(cache.clone());
                }
                ProviderRegistration::from_language(
                    scope,
                    Arc::new(move |_| Ok(Arc::new(wrapped.clone()) as Arc<dyn LanguageModel>)),
                )
            };
            let shared = registration(&mock);
            let mut builder = Registry::builder();
            builder.register_named("primary", shared.clone()).unwrap();
            builder.register_named("alternate", shared).unwrap();
            builder.alias_named("alias", "primary").unwrap();
            let registry = builder.build().unwrap();
            let mut builder = Registry::builder();
            builder
                .register_named("primary", registration(&independent))
                .unwrap();
            let other_registry = builder.build().unwrap();

            for (registry, route, expected) in [
                (&registry, "primary:mock-model", "primary"),
                (&registry, "alternate:mock-model", "alternate"),
                (&other_registry, "primary:mock-model", "independent"),
                (&registry, "alias:mock-model", "primary"),
            ] {
                let model = registry.language_model(route).unwrap();
                let mut model = wrap_shared_language_model(model);
                if !cache_inside_registry {
                    model = model.layer(cache.clone());
                }
                let response = model
                    .generate(
                        LanguageRequest::new(vec![Message::user("same prompt")]),
                        CallOptions::default(),
                    )
                    .await
                    .unwrap();
                assert_eq!(response.output_text().as_deref(), Some(expected));
            }
            assert_eq!(mock.call_count(), 2);
            assert_eq!(independent.call_count(), 1);
        }
    }

    #[tokio::test]
    async fn route_wrapper_resolves_relative_timeout_once_at_invocation() {
        let observed = Arc::new(Mutex::new(Vec::new()));
        let scope = Arc::new(ProviderScope::new(ProviderId::new("deadline").unwrap()));
        let factory_scope = scope.clone();
        let factory_observed = observed.clone();
        let instance_id = ProviderInstanceId::new();
        let registration = ProviderRegistration::from_language(
            scope,
            Arc::new(move |model| {
                Ok(Arc::new(DeadlineLanguageModel {
                    descriptor: ModelDescriptor::from_scope(
                        factory_scope.clone(),
                        model,
                        ModelFamily::Language,
                        instance_id.clone(),
                    ),
                    observed: factory_observed.clone(),
                }) as Arc<dyn LanguageModel>)
            }),
        );
        let mut builder = Registry::builder();
        builder.register_named("production", registration).unwrap();
        let model = builder
            .build()
            .unwrap()
            .language_model("production:model")
            .unwrap();
        let options = CallOptions::default()
            .with_timeout(Duration::from_secs(1))
            .unwrap();
        tokio::time::sleep(Duration::from_millis(150)).await;
        let invoked_at = Instant::now();

        model
            .generate(LanguageRequest::new(Vec::new()), options)
            .await
            .unwrap();

        {
            let observed_calls = observed.lock().unwrap();
            let options = observed_calls.first().expect("one delegated call");
            assert_eq!(options.timeout(), None);
            assert!(options.deadline().unwrap() >= invoked_at + Duration::from_millis(925));
        }

        let error = model
            .generate(
                LanguageRequest::new(Vec::new()),
                CallOptions::default().with_timeout(Duration::MAX).unwrap(),
            )
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
        assert_eq!(
            error.context().route.as_ref().map(RouteId::as_str),
            Some("production")
        );
        assert_eq!(observed.lock().unwrap().len(), 1);
    }

    #[test]
    fn resolves_unknown_models_through_aliases_and_preserves_model_colons() {
        let constructions = Arc::new(AtomicUsize::new(0));
        let mut builder = Registry::builder();
        builder
            .register(
                route("account-a"),
                registration(Arc::new(1), constructions.clone(), "responses"),
            )
            .unwrap()
            .alias(route("recommended"), route("primary"))
            .unwrap()
            .alias(route("primary"), route("account-a"))
            .unwrap();
        let registry = builder.build().unwrap();

        let model = registry
            .language_model("recommended:publisher:model:v2")
            .unwrap();
        assert_eq!(model.model_id().as_str(), "publisher:model:v2");
        assert_eq!(model.descriptor().api_mode(), Some("responses"));
        assert_eq!(constructions.load(Ordering::SeqCst), 1);
        assert_eq!(
            registry
                .snapshot()
                .aliases()
                .find(|(alias, _)| alias.as_str() == "recommended")
                .map(|(_, target)| target.as_str()),
            Some("account-a")
        );
    }

    #[test]
    fn resolves_all_six_stable_model_families_with_canonical_route_context() {
        let mut builder = Registry::builder();
        builder
            .register_named("all", all_family_registration())
            .unwrap()
            .alias_named("recommended", "all")
            .unwrap();
        let registry = builder.build().unwrap();

        macro_rules! assert_family_route {
            ($method:ident, $family:ident) => {
                for reference in ["all:model", "recommended:model"] {
                    let model = registry.$method(reference).unwrap();
                    assert_eq!(model.descriptor().family(), ModelFamily::$family);
                    assert_eq!(model.route_id().map(RouteId::as_str), Some("all"));
                }
            };
        }

        assert_family_route!(language_model, Language);
        assert_family_route!(embedding_model, Embedding);
        assert_family_route!(rerank_model, Rerank);
        assert_family_route!(image_model, Image);
        assert_family_route!(speech_model, Speech);
        assert_family_route!(transcription_model, Transcription);
    }

    #[test]
    fn reports_unknown_route_and_unsupported_family() {
        let mut builder = Registry::builder();
        builder
            .register(
                route("known"),
                registration(Arc::new(1), Arc::new(AtomicUsize::new(0)), "responses"),
            )
            .unwrap()
            .alias(route("recommended"), route("known"))
            .unwrap();
        let registry = builder.build().unwrap();

        assert!(matches!(
            registry.language_model("missing:model"),
            Err(RegistryResolveError::UnknownRoute { .. })
        ));
        let error = match registry.image_model("recommended:model") {
            Ok(_) => panic!("unsupported image family unexpectedly resolved"),
            Err(error) => error,
        };
        let RegistryResolveError::Model { context, source } = error else {
            panic!("expected a route-aware model lookup error");
        };
        assert_eq!(context.requested_route().as_str(), "recommended");
        assert_eq!(context.route().as_str(), "known");
        assert!(matches!(
            *source,
            ModelLookupError::UnsupportedFamily {
                family: ModelFamily::Image,
                ..
            }
        ));
    }

    #[test]
    fn construction_errors_preserve_requested_and_canonical_routes() {
        let scope = Arc::new(ProviderScope::new(ProviderId::new("failing").unwrap()));
        let registration = ProviderRegistration::from_language(
            scope,
            Arc::new(|_| {
                Err(ModelLookupError::Construction {
                    source: Error::new(ErrorKind::Configuration, "scripted construction failure"),
                })
            }),
        );
        let mut builder = Registry::builder();
        builder
            .register_named("production", registration)
            .unwrap()
            .alias_named("recommended", "production")
            .unwrap();
        let registry = builder.build().unwrap();

        let error = match registry.language_model("recommended:model") {
            Ok(_) => panic!("failing model unexpectedly resolved"),
            Err(error) => error,
        };
        let RegistryResolveError::Model { context, source } = error else {
            panic!("expected a route-aware construction error");
        };
        assert_eq!(context.requested_route().as_str(), "recommended");
        assert_eq!(context.route().as_str(), "production");
        let ModelLookupError::Construction { source } = *source else {
            panic!("expected a construction error source");
        };
        assert_eq!(
            source.context().route.as_ref().map(RouteId::as_str),
            Some("production")
        );
    }

    #[tokio::test]
    async fn language_call_errors_preserve_canonical_route_context() {
        let mut builder = Registry::builder();
        builder
            .register_named("production", failing_language_registration())
            .unwrap()
            .alias_named("recommended", "production")
            .unwrap();
        let registry = builder.build().unwrap();
        let model = registry.language_model("recommended:language-v1").unwrap();

        let direct = model
            .generate(LanguageRequest::new(Vec::new()), CallOptions::default())
            .await
            .unwrap_err();
        assert_eq!(
            direct.context().route.as_ref().map(RouteId::as_str),
            Some("production")
        );

        let stream = model
            .stream(LanguageRequest::new(Vec::new()), CallOptions::default())
            .await
            .unwrap_err();
        assert_eq!(
            stream.context().route.as_ref().map(RouteId::as_str),
            Some("production")
        );
    }

    #[tokio::test]
    async fn resolved_models_preserve_identity_limits_and_canonical_route_context() {
        let calls = Arc::new(AtomicUsize::new(0));
        let scope = Arc::new(ProviderScope::new(ProviderId::new("fake").unwrap()));
        let factory_scope = scope.clone();
        let instance_id = ProviderInstanceId::new();
        let factory_calls = calls.clone();
        let registration = ProviderRegistration::from_embedding(
            scope,
            Arc::new(move |model| {
                Ok(Arc::new(FailingEmbeddingModel {
                    descriptor: ModelDescriptor::from_scope(
                        factory_scope.clone(),
                        model,
                        ModelFamily::Embedding,
                        instance_id.clone(),
                    ),
                    calls: factory_calls.clone(),
                }) as Arc<dyn EmbeddingModel>)
            }),
        );
        let mut builder = Registry::builder();
        builder
            .register(route("production"), registration)
            .unwrap()
            .alias(route("recommended"), route("production"))
            .unwrap();
        let registry = builder.build().unwrap();
        let model = registry.embedding_model("recommended:embed-v1").unwrap();

        assert_eq!(model.descriptor().provider().as_str(), "fake");
        assert_eq!(model.descriptor().model().as_str(), "embed-v1");
        assert_eq!(model.descriptor().family(), ModelFamily::Embedding);
        assert_eq!(model.route_id().map(RouteId::as_str), Some("production"));
        assert_eq!(model.limits().max_inputs, Some(7));

        let error = model
            .embed(
                EmbeddingRequest::single("hello").unwrap(),
                CallOptions::default(),
            )
            .await
            .unwrap_err();
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(
            error.context().route.as_ref().map(RouteId::as_str),
            Some("production")
        );
        assert_eq!(
            error.context().provider.as_ref().map(ProviderId::as_str),
            Some("fake")
        );
        assert_eq!(
            error.context().model.as_ref().map(ModelId::as_str),
            Some("embed-v1")
        );
    }

    #[test]
    fn rejects_duplicates_conflicts_unknown_targets_and_cycles() {
        let registration = || registration(Arc::new(1), Arc::new(AtomicUsize::new(0)), "responses");
        let mut duplicate = Registry::builder();
        duplicate.register(route("one"), registration()).unwrap();
        assert!(matches!(
            duplicate.register(route("one"), registration()),
            Err(RegistryBuildError::DuplicateRoute { .. })
        ));

        let mut unknown = Registry::builder();
        unknown.alias(route("alias"), route("missing")).unwrap();
        assert!(matches!(
            unknown.build(),
            Err(RegistryBuildError::UnknownAliasTarget { .. })
        ));

        let mut cycle = Registry::builder();
        cycle.alias(route("a"), route("b")).unwrap();
        cycle.alias(route("b"), route("a")).unwrap();
        assert!(matches!(
            cycle.build(),
            Err(RegistryBuildError::AliasCycle { .. })
        ));

        let mut invalid = Registry::builder();
        assert!(matches!(
            invalid.register_named("route:model", registration()),
            Err(RegistryBuildError::InvalidRoute(_))
        ));
    }

    #[tokio::test]
    async fn replacement_creates_a_new_snapshot_without_rebinding_old_models() {
        let old_runtime = Arc::new(1usize);
        let new_runtime = Arc::new(2usize);
        let constructions = Arc::new(AtomicUsize::new(0));
        let mut builder = Registry::builder();
        builder
            .register(
                route("openai"),
                registration(old_runtime.clone(), constructions.clone(), "responses"),
            )
            .unwrap();
        let old_registry = builder.build().unwrap();
        let old_model = old_registry.language_model("openai:model").unwrap();

        let mut replacement = old_registry.edit();
        replacement
            .replace(
                route("openai"),
                registration(new_runtime, constructions, "chat-completions"),
            )
            .unwrap();
        let new_registry = replacement.build().unwrap();
        let new_model = new_registry.language_model("openai:model").unwrap();

        let old_response = old_model
            .generate(LanguageRequest::new(Vec::new()), CallOptions::default())
            .await
            .unwrap();
        let new_response = new_model
            .generate(LanguageRequest::new(Vec::new()), CallOptions::default())
            .await
            .unwrap();

        assert_eq!(old_model.descriptor().api_mode(), Some("responses"));
        assert_eq!(new_model.descriptor().api_mode(), Some("chat-completions"));
        assert_eq!(old_response.id(), Some("1"));
        assert_eq!(new_response.id(), Some("2"));
        assert_eq!(old_registry.snapshot().routes().len(), 1);
        assert_eq!(new_registry.snapshot().routes().len(), 1);
    }

    #[tokio::test]
    async fn distinct_routes_for_one_provider_keep_their_captured_runtimes() {
        let constructions = Arc::new(AtomicUsize::new(0));
        let mut builder = Registry::builder();
        builder
            .register(
                route("account-a"),
                registration(Arc::new(11), constructions.clone(), "chat-completions"),
            )
            .unwrap()
            .register(
                route("account-b"),
                registration(Arc::new(22), constructions, "responses"),
            )
            .unwrap();
        let registry = builder.build().unwrap();

        let account_a = registry.language_model("account-a:model").unwrap();
        let account_b = registry.language_model("account-b:model").unwrap();
        let response_a = account_a
            .generate(LanguageRequest::new(Vec::new()), CallOptions::default())
            .await
            .unwrap();
        let response_b = account_b
            .generate(LanguageRequest::new(Vec::new()), CallOptions::default())
            .await
            .unwrap();

        assert_eq!(account_a.provider_id(), account_b.provider_id());
        assert_eq!(account_a.descriptor().api_mode(), Some("chat-completions"));
        assert_eq!(account_b.descriptor().api_mode(), Some("responses"));
        assert_eq!(response_a.id(), Some("11"));
        assert_eq!(response_b.id(), Some("22"));
    }

    #[test]
    fn resolution_constructs_fresh_handles_without_a_registry_cache() {
        let constructions = Arc::new(AtomicUsize::new(0));
        let runtime = Arc::new(7usize);
        let mut builder = Registry::builder();
        builder
            .register(
                route("route"),
                registration(runtime, constructions.clone(), "responses"),
            )
            .unwrap();
        let registry = builder.build().unwrap();

        let handles = (0..64)
            .map(|_| {
                let registry = registry.clone();
                std::thread::spawn(move || registry.language_model("route:model").unwrap())
            })
            .collect::<Vec<_>>();
        for handle in handles {
            let _ = handle.join().unwrap();
        }
        assert_eq!(constructions.load(Ordering::SeqCst), 64);
    }

    #[test]
    fn resolves_typed_model_reference_and_new_families() {
        use siumai_core::{
            ImageEditModel, ImageEditRequest, MaskSemantics, VideoJobId, VideoJobStatus,
            VideoModel, VideoRequest,
        };

        #[derive(Debug)]
        struct FakeImageEditModel {
            descriptor: ModelDescriptor,
        }
        impl Model for FakeImageEditModel {
            fn descriptor(&self) -> &ModelDescriptor {
                &self.descriptor
            }
        }
        #[async_trait]
        impl ImageEditModel for FakeImageEditModel {
            fn supported_mask_semantics(&self) -> Option<MaskSemantics> {
                Some(MaskSemantics::TransparentIsEditable)
            }
            async fn edit_image(
                &self,
                _request: ImageEditRequest,
                _options: CallOptions,
            ) -> Result<ImageResponse, Error> {
                unreachable!("only testing registration and routing")
            }
        }

        #[derive(Debug)]
        struct FakeVideoModel {
            descriptor: ModelDescriptor,
        }
        impl Model for FakeVideoModel {
            fn descriptor(&self) -> &ModelDescriptor {
                &self.descriptor
            }
        }
        #[async_trait]
        impl VideoModel for FakeVideoModel {
            async fn submit_video(
                &self,
                _request: VideoRequest,
                _options: CallOptions,
            ) -> Result<VideoJobStatus, Error> {
                unreachable!("only testing registration and routing")
            }
            async fn video_status(
                &self,
                _job_id: &VideoJobId,
                _options: CallOptions,
            ) -> Result<VideoJobStatus, Error> {
                unreachable!("only testing registration and routing")
            }
        }

        let provider = ProviderId::new("openai").unwrap();
        let image_edit_scope = ProviderScope::new(provider.clone());
        let video_scope = ProviderScope::new(provider.clone());
        let edit_provider = provider.clone();
        let video_provider = provider.clone();
        let registration = ProviderRegistration::from_image_edit(
            image_edit_scope,
            Arc::new(move |model| {
                Ok(Arc::new(FakeImageEditModel {
                    descriptor: ModelDescriptor::new(
                        edit_provider.clone(),
                        model,
                        ModelFamily::ImageEdit,
                    ),
                }) as Arc<dyn ImageEditModel>)
            }),
        )
        .bind_video(
            video_scope,
            Arc::new(move |model| {
                Ok(Arc::new(FakeVideoModel {
                    descriptor: ModelDescriptor::new(
                        video_provider.clone(),
                        model,
                        ModelFamily::Video,
                    ),
                }) as Arc<dyn VideoModel>)
            }),
        )
        .unwrap();

        let mut builder = Registry::builder();
        builder.register_named("media", registration).unwrap();
        let registry = builder.build().unwrap();

        let parsed_edit = crate::ModelReference::parse("media:gpt-image-1.5").unwrap();
        let edit_by_ref = registry.image_edit_model(&parsed_edit).unwrap();
        assert_eq!(edit_by_ref.route_id(), Some(&route("media")));
        assert_eq!(
            edit_by_ref.supported_mask_semantics(),
            Some(MaskSemantics::TransparentIsEditable)
        );
        let edit_by_owned = registry.image_edit_model(parsed_edit).unwrap();
        assert_eq!(edit_by_owned.model_id().as_str(), "gpt-image-1.5");

        let video = registry.video_model("media:veo-3.1".to_owned()).unwrap();
        assert_eq!(video.route_id(), Some(&route("media")));
        assert_eq!(video.model_id().as_str(), "veo-3.1");

        let Err(resolve_err) = registry.video_model("missing:model") else {
            panic!("expected missing route resolution error");
        };
        let err: Error = resolve_err.into();
        assert_eq!(err.kind(), ErrorKind::Configuration);
    }

    #[test]
    fn route_language_model_exposes_fallback_plan_preserving_candidate_routes() {
        use siumai_core::FallbackLanguageModel;

        let mut builder = Registry::builder();
        builder
            .register(
                route("secondary"),
                registration(Arc::new(1), Arc::new(AtomicUsize::new(0)), "responses"),
            )
            .unwrap();
        let secondary_registry = builder.build().unwrap();
        let secondary_model = secondary_registry
            .language_model("secondary:backup")
            .unwrap();
        assert_eq!(secondary_model.route_id(), Some(&route("secondary")));

        let fallback_provider = ProviderId::new("primary-provider").unwrap();
        let fallback_scope = ProviderScope::new(fallback_provider.clone());
        let primary_reg = ProviderRegistration::from_language(
            fallback_scope,
            Arc::new(move |model| {
                let unrouted_primary: Arc<dyn LanguageModel> = Arc::new(FakeLanguageModel {
                    descriptor: ModelDescriptor::new(
                        fallback_provider.clone(),
                        model,
                        ModelFamily::Language,
                    ),
                    runtime: Arc::new(1),
                });
                let chain = FallbackLanguageModel::builder(unrouted_primary)
                    .fallback_shared(Arc::clone(&secondary_model))
                    .build()
                    .unwrap();
                Ok(Arc::new(chain) as Arc<dyn LanguageModel>)
            }),
        );
        let mut primary_builder = Registry::builder();
        primary_builder
            .register(route("primary"), primary_reg)
            .unwrap();
        let registry = primary_builder.build().unwrap();

        let resolved = registry.language_model("primary:main").unwrap();
        assert_eq!(resolved.route_id(), Some(&route("primary")));
        let plan = resolved
            .fallback_plan()
            .expect("RouteLanguageModel must expose inner fallback_plan");
        assert_eq!(plan.candidates().len(), 2);
        assert_eq!(plan.candidates()[0].route_id(), Some(&route("primary")));
        assert_eq!(plan.candidates()[1].route_id(), Some(&route("secondary")));
    }
}
