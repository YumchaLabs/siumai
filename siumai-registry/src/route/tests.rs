use siumai_core::{
    ErrorKind, FallbackLanguageModel, ImageEditInput, LanguageCompletionReason, ModelFamily,
    ModelId, ProviderId, Usage, testing::MockLanguageModel,
};

use super::*;

struct RouteFixture {
    descriptor: ModelDescriptor,
    route: Option<RouteId>,
    language_error_route: Option<RouteId>,
}

impl RouteFixture {
    fn new(family: ModelFamily) -> Self {
        Self {
            descriptor: ModelDescriptor::new(
                ProviderId::new("fixture").unwrap(),
                ModelId::new("model").unwrap(),
                family,
            ),
            route: None,
            language_error_route: None,
        }
    }

    fn assert_required_options(&self, options: &CallOptions) {
        let selection = options.provider_options_for(self).unwrap();
        assert!(selection.raw_override().is_some());
    }

    fn language_script(&self) -> MockLanguageModel {
        let model = MockLanguageModel::new().with_descriptor(self.descriptor.clone());
        match &self.language_error_route {
            Some(route) => model.with_error(provider_failure().with_route(route.clone())),
            None => model.with_text("ready"),
        }
    }
}

impl Model for RouteFixture {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }

    fn route_id(&self) -> Option<&RouteId> {
        self.route.as_ref()
    }
}

#[async_trait]
impl LanguageModel for RouteFixture {
    async fn generate(
        &self,
        request: LanguageRequest,
        options: CallOptions,
    ) -> Result<LanguageResponse, Error> {
        self.assert_required_options(&options);
        self.language_script().generate(request, options).await
    }

    async fn stream(
        &self,
        request: LanguageRequest,
        options: CallOptions,
    ) -> Result<LanguageStream, Error> {
        self.assert_required_options(&options);
        self.language_script().stream(request, options).await
    }
}

#[async_trait]
impl EmbeddingModel for RouteFixture {
    async fn embed(
        &self,
        _request: EmbeddingRequest,
        options: CallOptions,
    ) -> Result<EmbeddingResponse, Error> {
        self.assert_required_options(&options);
        Err(provider_failure())
    }
}

#[async_trait]
impl ImageEditModel for RouteFixture {
    async fn edit_image(
        &self,
        _request: ImageEditRequest,
        options: CallOptions,
    ) -> Result<ImageResponse, Error> {
        self.assert_required_options(&options);
        Err(provider_failure())
    }
}

#[async_trait]
impl VideoModel for RouteFixture {
    async fn submit_video(
        &self,
        _request: VideoRequest,
        options: CallOptions,
    ) -> Result<VideoJobStatus, Error> {
        self.assert_required_options(&options);
        Err(provider_failure())
    }

    async fn video_status(
        &self,
        _job: &VideoJobId,
        options: CallOptions,
    ) -> Result<VideoJobStatus, Error> {
        self.assert_required_options(&options);
        Err(provider_failure())
    }
}

fn provider_failure() -> Error {
    Error::new(ErrorKind::Provider, "fixture provider failure")
}

fn required_options(model: &(impl Model + ?Sized)) -> CallOptions {
    CallOptions::default()
        .with_raw_provider_json_for(model, br#"{"extra":true}"#)
        .unwrap()
}

fn route_context(name: &str) -> RegistryModelContext {
    let route = RouteId::new(name).unwrap();
    RegistryModelContext::new(route.clone(), route)
}

#[tokio::test]
async fn language_stamps_the_effective_route_on_response_and_stream() {
    let inner = route_context("inner");
    let outer = route_context("outer");
    let mut fixture = RouteFixture::new(ModelFamily::Language);
    fixture.route = Some(inner.route().clone());
    let model = with_language_route(&outer, Arc::new(fixture));
    assert_eq!(model.route_id(), Some(inner.route()));
    let request = LanguageRequest::new(Vec::new());
    let options = required_options(model.as_ref());

    let response = model
        .generate(request.clone(), options.clone())
        .await
        .unwrap();
    assert_eq!(response.executed_route(), model.route_id());
    assert_eq!(response.executed_descriptor(), Some(model.descriptor()));

    let stream = model.stream(request, options).await.unwrap();
    assert_eq!(stream.executed_route(), model.route_id());
    assert_eq!(stream.executed_descriptor(), Some(model.descriptor()));
}

#[tokio::test]
async fn language_keeps_a_route_recorded_without_a_descriptor() {
    let outer = route_context("outer");
    let executed_route = RouteId::new("delegated").unwrap();
    let response =
        LanguageResponse::completed(Vec::new(), LanguageCompletionReason::Stop, Usage::default())
            .unwrap()
            .ensure_executed_route(executed_route.clone());
    let model = with_language_route(
        &outer,
        Arc::new(MockLanguageModel::new().with_response(response)),
    );

    let response = model
        .generate(LanguageRequest::new(Vec::new()), CallOptions::default())
        .await
        .unwrap();
    assert_eq!(response.executed_route(), Some(&executed_route));
    assert_eq!(response.executed_descriptor(), Some(model.descriptor()));
}

#[tokio::test]
async fn nested_language_preserves_the_route_of_a_delegated_failure() {
    let inner = route_context("inner");
    let outer = route_context("outer");
    let executed_route = RouteId::new("delegated").unwrap();
    let mut fixture = RouteFixture::new(ModelFamily::Language);
    fixture.language_error_route = Some(executed_route.clone());
    let model = with_language_route(&outer, with_language_route(&inner, Arc::new(fixture)));
    let request = LanguageRequest::new(Vec::new());
    let options = required_options(model.as_ref());

    let generate_error = model
        .generate(request.clone(), options.clone())
        .await
        .unwrap_err();
    let stream_error = model.stream(request, options).await.unwrap_err();
    for error in [generate_error, stream_error] {
        assert_eq!(error.kind(), ErrorKind::Provider);
        assert_eq!(error.context().route.as_ref(), Some(&executed_route));
    }
}

#[test]
fn shared_unrouted_fallback_leaf_inherits_each_branch_route() {
    let shared: Arc<dyn LanguageModel> = Arc::new(RouteFixture::new(ModelFamily::Language));
    let [first, second] = ["first", "second"].map(|name| {
        let mut primary = RouteFixture::new(ModelFamily::Language);
        primary.route = Some(RouteId::new(name).unwrap());
        let branch = FallbackLanguageModel::builder(primary)
            .fallback_shared(Arc::clone(&shared))
            .build()
            .unwrap();
        Arc::new(branch) as Arc<dyn LanguageModel>
    });
    let root = FallbackLanguageModel::new([first, second]).unwrap();
    let model = with_language_route(&route_context("outer"), Arc::new(root));
    let plan = model.fallback_plan().unwrap();

    for (branch, expected) in plan.candidates().iter().zip(["first", "second"]) {
        let expected = RouteId::new(expected).unwrap();
        assert_eq!(branch.route_id(), Some(&expected));
        let branch_plan = branch.fallback_plan().unwrap();
        assert_eq!(branch_plan.candidates()[1].route_id(), Some(&expected));
    }
}

#[tokio::test]
async fn nested_non_language_handles_accept_options_bound_to_the_public_route() {
    let inner = route_context("inner");
    let outer = route_context("outer");
    let embedding = with_embedding_route(
        &outer,
        with_embedding_route(&inner, Arc::new(RouteFixture::new(ModelFamily::Embedding))),
    );
    let image_edit = with_image_edit_route(
        &outer,
        with_image_edit_route(&inner, Arc::new(RouteFixture::new(ModelFamily::ImageEdit))),
    );
    let video = with_video_route(
        &outer,
        with_video_route(&inner, Arc::new(RouteFixture::new(ModelFamily::Video))),
    );

    let embedding_error = embedding
        .embed(
            EmbeddingRequest::single("text").unwrap(),
            required_options(embedding.as_ref()),
        )
        .await
        .unwrap_err();
    let image = ImageEditInput::from_bytes("image/png", vec![1]).unwrap();
    let image_edit_error = image_edit
        .edit_image(
            ImageEditRequest::new("edit", vec![image]).unwrap(),
            required_options(image_edit.as_ref()),
        )
        .await
        .unwrap_err();
    let video_submit_error = video
        .submit_video(
            VideoRequest::new("clip").unwrap(),
            required_options(video.as_ref()),
        )
        .await
        .unwrap_err();
    let video_status_error = video
        .video_status(
            &VideoJobId::new("job").unwrap(),
            required_options(video.as_ref()),
        )
        .await
        .unwrap_err();

    for (public_route, error) in [
        (embedding.route_id(), embedding_error),
        (image_edit.route_id(), image_edit_error),
        (video.route_id(), video_submit_error),
        (video.route_id(), video_status_error),
    ] {
        assert_eq!(public_route, Some(inner.route()));
        assert_eq!(error.kind(), ErrorKind::Provider);
        assert_eq!(error.context().route.as_ref(), public_route);
    }
}
