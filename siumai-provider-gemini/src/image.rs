use std::sync::Arc;

use async_trait::async_trait;
use http::Method;
use http::header::{ACCEPT, HeaderValue};
use serde_json::Value;
use siumai_core::{
    CallOptions, Error, ErrorContext, ErrorKind, ImageLimits, ImageModel, ImageRequest,
    ImageResponse, Model, ModelDescriptor, ModelFamily, ModelId, ModelOperation,
    ProviderOptionError, ProviderOptionSelection, ProviderOptions, TypedProviderOptions,
};
use siumai_protocol_gemini::interactions::{
    ImageAspectRatio as ProtocolImageAspectRatio, ImageBackground,
    ImageMimeType as ProtocolImageMimeType, ImageResponseFormat, ImageSize as ProtocolImageSize,
    STABLE_V1_CREATE_TARGET, decode_image_response, encode_image_request,
};
use siumai_transport::{ReplaySafety, RequestBody, RequestHeaders, RequestPlan, RequestTarget};

use crate::http::{response_error, response_request_id};
use crate::models::{
    GEMINI_3_1_FLASH_LITE_IMAGE, GEMINI_3_PRO_IMAGE, GEMINI_NANO_BANANA_2_1, GEMINI_NANO_BANANA_3,
};
use crate::options::{GeminiImageAspectRatio, GeminiImageOptions, GeminiImageSize};
use crate::provider::ProviderRuntime;

const MAX_IMAGES_PER_CALL: u32 = 1;

/// Lightweight Gemini image handle sharing one configured Google runtime.
#[derive(Clone)]
pub struct GeminiImageModel {
    runtime: Arc<ProviderRuntime>,
    descriptor: ModelDescriptor,
}

impl GeminiImageModel {
    pub(crate) fn new(runtime: Arc<ProviderRuntime>, model: ModelId) -> Self {
        let descriptor = ModelDescriptor::from_scope(
            runtime.image_scope.clone(),
            model,
            ModelFamily::Image,
            runtime.instance_id.clone(),
        );
        Self {
            runtime,
            descriptor,
        }
    }

    fn options(&self, call: &CallOptions) -> Result<GeminiImageOptions, Error> {
        let selection = call.provider_options_for(self).map_err(option_error)?;
        merge_options(&self.runtime.image_defaults, &selection).map_err(option_error)
    }

    fn plan(
        &self,
        request: &ImageRequest,
        options: GeminiImageOptions,
    ) -> Result<RequestPlan, Error> {
        if request.size().is_some() {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "Gemini Interactions image models use typed image-size tiers instead of portable pixel dimensions",
            ));
        }
        if self
            .descriptor
            .scope()
            .replay_domain()
            .is_some_and(|domain| domain.audience().is_official())
        {
            validate_model_options(self.model_id(), &options)?;
        }
        let mut response_format = ImageResponseFormat::new();
        let mut mime_type = requested_media_type(request.format())?;
        if let Some(background) = options.background {
            response_format = response_format.with_background(background);
            if background == ImageBackground::Transparent && mime_type.is_none() {
                mime_type = Some(ProtocolImageMimeType::Png);
            }
        }
        if let Some(mime_type) = mime_type {
            response_format = response_format.with_mime_type(mime_type);
        }
        if let Some(aspect_ratio) = options.aspect_ratio {
            response_format =
                response_format.with_aspect_ratio(protocol_aspect_ratio(aspect_ratio));
        }
        if let Some(image_size) = options.image_size {
            response_format = response_format.with_image_size(protocol_image_size(image_size));
        }
        let body = encode_image_request(self.model_id(), request.prompt(), &response_format)?;
        let headers = RequestHeaders::new()
            .try_insert(ACCEPT, HeaderValue::from_static("application/json"))
            .map_err(request_build_error)?;
        RequestPlan::new(
            Method::POST,
            RequestTarget::new(STABLE_V1_CREATE_TARGET).map_err(request_build_error)?,
        )
        .with_headers(headers)
        .with_body(RequestBody::json(&body).map_err(request_build_error)?)
        .with_replay_safety(ReplaySafety::Never)
        .map_err(request_build_error)
    }

    fn contextualize(&self, error: Error) -> Error {
        error.with_context(ErrorContext {
            operation: Some(ModelOperation::GenerateImage),
            provider: Some(self.provider_id().clone()),
            route: None,
            model: Some(self.model_id().clone()),
        })
    }
}

fn validate_model_options(model: &ModelId, options: &GeminiImageOptions) -> Result<(), Error> {
    let model = model.as_str();
    if matches!(
        model,
        GEMINI_NANO_BANANA_2_1 | GEMINI_3_PRO_IMAGE | GEMINI_NANO_BANANA_3
    ) && options.image_size == Some(GeminiImageSize::Pixels512)
    {
        return Err(Error::unsupported(
            "the selected Gemini image model does not support the 512px image size",
        ));
    }
    if matches!(
        model,
        GEMINI_NANO_BANANA_2_1 | GEMINI_3_PRO_IMAGE | GEMINI_3_1_FLASH_LITE_IMAGE
    ) && (options.image_size == Some(GeminiImageSize::EightK) || options.background.is_some())
    {
        return Err(Error::unsupported(
            "the selected Gemini image model does not support 8K or background controls",
        ));
    }
    if model == GEMINI_3_1_FLASH_LITE_IMAGE
        && !matches!(options.image_size, None | Some(GeminiImageSize::OneK))
    {
        return Err(Error::unsupported(
            "Gemini 3.1 Flash Lite Image supports only the 1K image size",
        ));
    }
    if model == GEMINI_3_PRO_IMAGE
        && matches!(
            options.aspect_ratio,
            Some(
                GeminiImageAspectRatio::PortraitOneFour
                    | GeminiImageAspectRatio::PortraitOneEight
                    | GeminiImageAspectRatio::LandscapeFourOne
                    | GeminiImageAspectRatio::LandscapeEightOne
            )
        )
    {
        return Err(Error::unsupported(
            "the selected Gemini image model does not support the requested aspect ratio",
        ));
    }
    Ok(())
}

impl std::fmt::Debug for GeminiImageModel {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("GeminiImageModel")
            .field("descriptor", &self.descriptor)
            .finish()
    }
}

impl Model for GeminiImageModel {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }
}

#[async_trait]
impl ImageModel for GeminiImageModel {
    fn limits(&self) -> ImageLimits {
        ImageLimits {
            max_outputs_per_call: Some(MAX_IMAGES_PER_CALL),
        }
    }

    async fn generate_image(
        &self,
        request: ImageRequest,
        options: CallOptions,
    ) -> Result<ImageResponse, Error> {
        let options = options
            .resolve_deadline()
            .map_err(Error::from)
            .map_err(|error| self.contextualize(error))?;
        self.limits()
            .validate(&request)
            .map_err(|error| self.contextualize(error))?;
        let provider_options = self
            .options(&options)
            .map_err(|error| self.contextualize(error))?;
        let plan = self
            .plan(&request, provider_options)
            .map_err(|error| self.contextualize(error))?;
        let response = self
            .runtime
            .transport
            .execute(plan, options)
            .await
            .map_err(|error| self.contextualize(error))?;
        if !response.status().is_success() {
            return Err(self.contextualize(response_error(
                response,
                "Gemini rejected the Interactions image request",
            )));
        }
        let (_, headers, body) = response.into_parts();
        let request_id = response_request_id(&headers);
        let decoded =
            decode_image_response(&body, self.model_id(), request_id.as_deref(), Vec::new())
                .map_err(|error| self.contextualize(error))?;
        decoded
            .validate(&request)
            .map_err(|error| self.contextualize(error))?;
        Ok(decoded)
    }
}

fn requested_media_type(format: Option<&str>) -> Result<Option<ProtocolImageMimeType>, Error> {
    match format.map(str::to_ascii_lowercase).as_deref() {
        None => Ok(None),
        Some("jpg" | "jpeg" | "image/jpeg") => Ok(Some(ProtocolImageMimeType::Jpeg)),
        Some("png" | "image/png") => Ok(Some(ProtocolImageMimeType::Png)),
        Some(_) => Err(Error::new(
            ErrorKind::Unsupported,
            "stable-v1 Gemini Interactions supports explicit JPEG or PNG image output",
        )),
    }
}

fn protocol_aspect_ratio(value: GeminiImageAspectRatio) -> ProtocolImageAspectRatio {
    match value {
        GeminiImageAspectRatio::Square => ProtocolImageAspectRatio::Square,
        GeminiImageAspectRatio::PortraitOneFour => ProtocolImageAspectRatio::PortraitOneFour,
        GeminiImageAspectRatio::PortraitOneEight => ProtocolImageAspectRatio::PortraitOneEight,
        GeminiImageAspectRatio::PortraitTwoThree => ProtocolImageAspectRatio::PortraitTwoThree,
        GeminiImageAspectRatio::LandscapeThreeTwo => ProtocolImageAspectRatio::LandscapeThreeTwo,
        GeminiImageAspectRatio::PortraitThreeFour => ProtocolImageAspectRatio::PortraitThreeFour,
        GeminiImageAspectRatio::LandscapeFourOne => ProtocolImageAspectRatio::LandscapeFourOne,
        GeminiImageAspectRatio::LandscapeFourThree => ProtocolImageAspectRatio::LandscapeFourThree,
        GeminiImageAspectRatio::PortraitFourFive => ProtocolImageAspectRatio::PortraitFourFive,
        GeminiImageAspectRatio::LandscapeFiveFour => ProtocolImageAspectRatio::LandscapeFiveFour,
        GeminiImageAspectRatio::LandscapeEightOne => ProtocolImageAspectRatio::LandscapeEightOne,
        GeminiImageAspectRatio::PortraitNineSixteen => {
            ProtocolImageAspectRatio::PortraitNineSixteen
        }
        GeminiImageAspectRatio::LandscapeSixteenNine => {
            ProtocolImageAspectRatio::LandscapeSixteenNine
        }
        GeminiImageAspectRatio::Ultrawide => ProtocolImageAspectRatio::Ultrawide,
    }
}

fn protocol_image_size(value: GeminiImageSize) -> ProtocolImageSize {
    match value {
        GeminiImageSize::Pixels512 => ProtocolImageSize::Pixels512,
        GeminiImageSize::OneK => ProtocolImageSize::OneK,
        GeminiImageSize::TwoK => ProtocolImageSize::TwoK,
        GeminiImageSize::FourK => ProtocolImageSize::FourK,
        GeminiImageSize::EightK => ProtocolImageSize::EightK,
    }
}

fn merge_options(
    defaults: &GeminiImageOptions,
    selection: &ProviderOptionSelection<'_>,
) -> Result<GeminiImageOptions, ProviderOptionError> {
    let mut merged = defaults.clone();
    for options in selection.typed() {
        let value = decode_options(options)?;
        value.validate()?;
        if value.aspect_ratio.is_some() {
            merged.aspect_ratio = value.aspect_ratio;
        }
        if value.image_size.is_some() {
            merged.image_size = value.image_size;
        }
        if value.background.is_some() {
            merged.background = value.background;
        }
    }
    if selection.raw_override().is_some() {
        return Err(ProviderOptionError::Rejected {
            path: "$".to_string(),
            reason: "Gemini Interactions image generation only accepts typed provider options"
                .to_string(),
        });
    }
    merged.validate()?;
    Ok(merged)
}

fn decode_options(options: &ProviderOptions) -> Result<GeminiImageOptions, ProviderOptionError> {
    serde_json::from_value(Value::Object(options.value().clone())).map_err(|_| {
        ProviderOptionError::Rejected {
            path: "google".to_string(),
            reason: "options do not match the Gemini Interactions image schema".to_string(),
        }
    })
}

fn option_error(source: ProviderOptionError) -> Error {
    Error::new(
        ErrorKind::InvalidInput,
        "provider options are invalid for Gemini Interactions image generation",
    )
    .with_source(source)
}

fn request_build_error(source: siumai_transport::RequestBuildError) -> Error {
    Error::new(
        ErrorKind::InvalidInput,
        "Gemini Interactions request violates the transport contract",
    )
    .with_source(source)
}

#[cfg(test)]
mod tests {
    use crate::request_target;
    use std::time::Duration;
    use wiremock::matchers::{body_json, body_string_contains, header, method};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    use base64::Engine as _;
    use siumai_core::{
        ApiStability, Cancellation, ErrorDetail, ImageModel, MediaData, Model, ModelId,
        ReplayDomain, ReplayDomainId, ResourceKind, ResponseDiagnostics, UsageValue,
        VerifiedFidelity,
    };
    use siumai_transport::{EndpointConfig, RequestBody};

    use super::*;
    use crate::{GeminiCredential, GeminiProvider};

    const MODEL: &str = crate::models::GEMINI_3_1_FLASH_IMAGE;

    fn provider(base_url: String) -> GeminiProvider {
        GeminiProvider::builder(GeminiCredential::api_key("test-key"))
            .with_endpoint(EndpointConfig::local_explicit(base_url).unwrap())
            .with_replay_domain(ReplayDomain::custom(
                ReplayDomainId::new("gemini-test-endpoint").unwrap(),
            ))
            .build()
            .unwrap()
    }

    fn body_regex(pattern: &str) -> impl wiremock::Match {
        let pattern = regex::Regex::new(pattern).unwrap();
        move |request: &wiremock::Request| {
            std::str::from_utf8(&request.body).is_ok_and(|body| pattern.is_match(body))
        }
    }

    #[tokio::test]
    async fn nano_banana_3_encodes_8k_transparent_png_and_decodes_image_bytes() {
        use serde_json::json;

        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(request_target("/v1/interactions"))
            .and(body_json(json!({
                "model": GEMINI_NANO_BANANA_3,
                "input": "A paper boat",
                "response_format": {"type": "image", "image_size": "8K", "background": "transparent", "mime_type": "image/png"}
            })))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_bytes(json!({
                "id": "nano-3", "status": "completed", "model": GEMINI_NANO_BANANA_3,
                "steps": [{"type": "model_output", "content": [{"type": "image", "data": "AQID", "mime_type": "image/png"}]}]
            }).to_string()),
            )
            .expect(1)
            .mount(&server)
            .await;
        let model = provider(server.uri()).image(GEMINI_NANO_BANANA_3).unwrap();
        let settings = GeminiImageOptions::new()
            .with_image_size(GeminiImageSize::EightK)
            .with_background(ImageBackground::Transparent);
        let call = CallOptions::default()
            .with_provider_options_for(&model, &settings)
            .unwrap();
        let response = model
            .generate_image(ImageRequest::new("A paper boat").unwrap(), call)
            .await
            .unwrap();
        assert_eq!(response.metadata.model.as_ref(), Some(model.model_id()));
        assert_eq!(response.images[0].media_type, "image/png");
        assert_eq!(
            response.images[0].data,
            MediaData::Bytes(vec![1_u8, 2, 3].into())
        );
        server.verify().await;
    }

    fn success_body() -> String {
        let data = base64::engine::general_purpose::STANDARD.encode("image-0");
        serde_json::json!({
            "id": "interaction-1",
            "model": MODEL,
            "status": "completed",
            "steps": [{
                "type": "model_output",
                "content": [{
                    "type": "image",
                    "data": data,
                    "mime_type": "image/png"
                }]
            }],
            "usage": {
                "total_input_tokens": 7,
                "total_output_tokens": 11,
                "total_thought_tokens": 3,
                "total_cached_tokens": 2,
                "total_tokens": 18,
                "output_tokens_by_modality": [{"modality": "IMAGE", "tokens": 11}]
            },
            "service_tier": "default"
        })
        .to_string()
    }

    #[test]
    fn nano_banana_image_controls_follow_the_selected_model() {
        let provider = GeminiProvider::builder(GeminiCredential::api_key("fixture"))
            .build()
            .unwrap();
        let request = ImageRequest::new("mountains").unwrap();
        let current = provider.image(GEMINI_NANO_BANANA_2_1).unwrap();
        let small = GeminiImageOptions::new().with_image_size(GeminiImageSize::Pixels512);
        assert_eq!(
            current.plan(&request, small.clone()).unwrap_err().kind(),
            ErrorKind::Unsupported
        );
        for id in [MODEL, "gemini-future-image"] {
            assert!(
                provider
                    .image(id)
                    .unwrap()
                    .plan(&request, small.clone())
                    .is_ok()
            );
        }
        let wide = GeminiImageOptions::new()
            .with_aspect_ratio(GeminiImageAspectRatio::LandscapeEightOne)
            .with_image_size(GeminiImageSize::FourK);
        let plan = current.plan(&request, wide.clone()).unwrap();
        let RequestBody::Bytes { data, .. } = plan.body() else {
            panic!("expected JSON body")
        };
        let wire: Value = serde_json::from_slice(data).unwrap();
        assert_eq!(
            wire["response_format"],
            serde_json::json!({"type":"image", "aspect_ratio":"8:1", "image_size":"4K"})
        );
        assert_eq!(
            provider
                .image(GEMINI_3_PRO_IMAGE)
                .unwrap()
                .plan(&request, wide)
                .unwrap_err()
                .kind(),
            ErrorKind::Unsupported
        );
    }

    #[tokio::test]
    async fn invalid_configuration_and_portable_mismatches_fail_before_transport() {
        assert!(matches!(
            GeminiProvider::builder(GeminiCredential::api_key("bad\nkey")).build(),
            Err(crate::GeminiConfigError::InvalidCredential)
        ));
        let provider = provider("http://127.0.0.1:9".to_string());
        let model = provider.image(MODEL).unwrap();

        let count_error = model
            .generate_image(
                ImageRequest::new("mountains")
                    .unwrap()
                    .with_count(2)
                    .unwrap(),
                CallOptions::default(),
            )
            .await
            .unwrap_err();
        assert_eq!(count_error.kind(), ErrorKind::LimitExceeded);
        assert_eq!(
            count_error.detail(),
            Some(&ErrorDetail::LimitExceeded {
                resource: ResourceKind::ImageOutputs,
                actual: 2,
                maximum: 1,
            })
        );

        for request in [
            ImageRequest::new("mountains")
                .unwrap()
                .with_size(1024, 1024)
                .unwrap(),
            ImageRequest::new("mountains")
                .unwrap()
                .with_format("webp")
                .unwrap(),
        ] {
            assert_eq!(
                model
                    .generate_image(request, CallOptions::default())
                    .await
                    .unwrap_err()
                    .kind(),
                ErrorKind::Unsupported
            );
        }

        let future = provider.image("future-google-image-model").unwrap();
        assert_eq!(future.descriptor().api_mode(), Some("interactions"));
        assert_eq!(
            future
                .plan(
                    &ImageRequest::new("mountains").unwrap(),
                    GeminiImageOptions::default(),
                )
                .unwrap()
                .target()
                .as_str(),
            "v1/interactions"
        );
    }

    #[tokio::test]
    async fn direct_and_registration_paths_share_the_interactions_contract() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(request_target("/v1/interactions"))
            .and(header("x-goog-api-key", "test-key"))
            .and(header("accept", "application/json"))
            .and(body_regex(r#"\"model\":\"gemini-3.1-flash-image\""#))
            .and(body_string_contains(r#""input":"mountains""#))
            .and(body_string_contains(r#""type":"image""#))
            .and(body_string_contains(r#""mime_type":"image/jpeg""#))
            .and(body_string_contains(r#""aspect_ratio":"16:9""#))
            .and(body_string_contains(r#""image_size":"2K""#))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "application/json")
                    .insert_header("x-request-id", "request-1")
                    .set_body_bytes(success_body()),
            )
            .expect(2)
            .mount(&server)
            .await;
        let provider = provider(server.uri());
        let request = ImageRequest::new("mountains")
            .unwrap()
            .with_format("jpeg")
            .unwrap();
        let direct = provider.image(MODEL).unwrap();
        let typed = GeminiImageOptions::new()
            .with_aspect_ratio(GeminiImageAspectRatio::LandscapeSixteenNine)
            .with_image_size(GeminiImageSize::TwoK);
        let call = CallOptions::default()
            .with_provider_options_for(&direct, &typed)
            .unwrap();
        let direct_response = direct
            .generate_image(request.clone(), call.clone())
            .await
            .unwrap();
        let erased = provider
            .registration()
            .image_model(ModelId::new(MODEL).unwrap())
            .unwrap();
        let erased_response = erased.generate_image(request, call).await.unwrap();

        assert_eq!(direct.descriptor(), erased.descriptor());
        assert_eq!(direct_response, erased_response);
        assert_eq!(
            direct_response.metadata.request_id.as_deref(),
            Some("request-1")
        );
        assert_eq!(direct_response.usage.input_tokens, UsageValue::Known(7));
        assert_eq!(direct_response.usage.reasoning_tokens, UsageValue::Known(3));
        assert!(matches!(
            &direct_response.images[0].data,
            MediaData::Bytes(bytes) if bytes.as_ref() == b"image-0"
        ));
        server.verify().await;
    }

    #[test]
    fn official_flash_lite_image_accepts_default_or_1k() {
        use GeminiImageSize::*;

        let official = GeminiProvider::builder(GeminiCredential::api_key("fixture"))
            .build()
            .unwrap();
        let model = official.image(GEMINI_3_1_FLASH_LITE_IMAGE).unwrap();
        let request = ImageRequest::new("fixture").unwrap();
        assert!(model.plan(&request, GeminiImageOptions::new()).is_ok());
        assert!(
            model
                .plan(&request, GeminiImageOptions::new().with_image_size(OneK))
                .is_ok()
        );
        for size in [Pixels512, TwoK, FourK] {
            assert_eq!(
                model
                    .plan(&request, GeminiImageOptions::new().with_image_size(size))
                    .unwrap_err()
                    .kind(),
                ErrorKind::Unsupported
            );
        }
    }

    #[test]
    fn known_and_future_model_options_reach_the_exact_image_wire() {
        let provider = provider("http://127.0.0.1:9".to_string());
        let cases = [
            (
                crate::models::GEMINI_3_1_FLASH_LITE_IMAGE,
                GeminiImageAspectRatio::PortraitOneEight,
                GeminiImageSize::FourK,
                "1:8",
                "4K",
            ),
            (
                "private-image-next",
                GeminiImageAspectRatio::LandscapeFourOne,
                GeminiImageSize::Pixels512,
                "4:1",
                "512",
            ),
        ];

        for (model_id, aspect_ratio, image_size, wire_ratio, wire_size) in cases {
            let model = provider.image(model_id).expect("image model");
            let options = GeminiImageOptions::new()
                .with_aspect_ratio(aspect_ratio)
                .with_image_size(image_size);
            let plan = model
                .plan(
                    &ImageRequest::new("mountains")
                        .expect("image request")
                        .with_format("jpeg")
                        .expect("image output format"),
                    options,
                )
                .expect("image request plan");
            let RequestBody::Bytes { data, .. } = plan.body() else {
                panic!("expected JSON request body");
            };
            let body: Value = serde_json::from_slice(data).expect("image request JSON");

            assert_eq!(
                body,
                serde_json::json!({
                    "model": model_id,
                    "input": "mountains",
                    "response_format": {
                        "type": "image",
                        "mime_type": "image/jpeg",
                        "aspect_ratio": wire_ratio,
                        "image_size": wire_size
                    }
                })
            );
        }
    }

    #[test]
    fn profiles_distinguish_official_evidence_from_custom_compatibility() {
        let current = crate::GeminiProfile::current(ReplayDomain::official(
            ReplayDomainId::new("google-gemini-api").unwrap(),
        ))
        .unwrap();
        let claims = current.provider_profile().verified_claims().unwrap();
        assert_eq!(claims.len(), 6);
        assert!(
            claims
                .iter()
                .all(|claim| claim.fidelity() == VerifiedFidelity::Native)
        );
        assert!(claims.iter().any(|claim| {
            claim.scope().api_mode().as_str() == "interactions-speech"
                && claim.stability() == ApiStability::Experimental
        }));
        assert!(
            claims
                .iter()
                .filter(|claim| claim.scope().api_mode().as_str() != "interactions-speech")
                .all(|claim| claim.stability() == ApiStability::Stable)
        );
        let image_scope = claims
            .iter()
            .find(|claim| claim.scope().family() == ModelFamily::Image)
            .unwrap()
            .scope();
        let nano_banana = ModelId::new(GEMINI_NANO_BANANA_2_1).unwrap();
        let catalog = current.provider_profile().catalog().unwrap();
        let row = catalog.get(image_scope, &nano_banana).unwrap();
        assert_eq!(
            row.evidence().source().as_str(),
            crate::profile::IMAGE_SOURCE
        );
        assert!(row.operations().contains(&ModelOperation::GenerateImage));

        let custom = crate::GeminiProfile::custom(ReplayDomain::custom(
            ReplayDomainId::new("gemini-test-endpoint").unwrap(),
        ))
        .unwrap();
        assert!(custom.provider_profile().verified_claims().is_none());
        assert!(custom.provider_profile().catalog().is_none());
        assert_eq!(custom.provider_profile().generic_claims().unwrap().len(), 6);
    }

    #[tokio::test]
    async fn uri_output_and_unknown_usage_remain_representable() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(request_target("/v1/interactions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "application/json")
                    .set_body_bytes(
                        serde_json::json!({
                            "id": "interaction-uri",
                            "status": "completed",
                            "steps": [{
                                "type": "model_output",
                                "content": [{
                                    "type": "image",
                                    "uri": "https://example.invalid/image.png",
                                    "mime_type": "image/png"
                                }]
                            }]
                        })
                        .to_string(),
                    ),
            )
            .expect(1)
            .mount(&server)
            .await;
        let response = provider(server.uri())
            .image(MODEL)
            .unwrap()
            .generate_image(
                ImageRequest::new("mountains").unwrap(),
                CallOptions::default(),
            )
            .await
            .unwrap();
        assert!(matches!(
            &response.images[0].data,
            MediaData::Url(uri) if uri == "https://example.invalid/image.png"
        ));
        assert_eq!(response.usage.input_tokens, UsageValue::Unknown);
        server.verify().await;
    }

    #[tokio::test]
    async fn cancellation_is_checked_before_transport() {
        let provider = provider("http://127.0.0.1:9".to_string());
        let cancellation = Cancellation::new();
        cancellation.cancel();
        assert_eq!(
            provider
                .image(MODEL)
                .unwrap()
                .generate_image(
                    ImageRequest::new("mountains").unwrap(),
                    CallOptions::default().with_cancellation(cancellation),
                )
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::Cancelled
        );
    }

    #[tokio::test]
    async fn provider_errors_are_sanitized_and_never_replayed() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(request_target("/v1/interactions"))
            .respond_with(
                ResponseTemplate::new(500)
                    .insert_header("x-request-id", "canary-header-secret")
                    .set_body_bytes("canary-body-secret"),
            )
            .expect(1)
            .mount(&server)
            .await;
        let error = provider(server.uri())
            .image(MODEL)
            .unwrap()
            .generate_image(
                ImageRequest::new("mountains").unwrap(),
                CallOptions::default(),
            )
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Provider);
        assert_eq!(
            error.diagnostics().and_then(ResponseDiagnostics::status),
            Some(500)
        );
        let debug = format!("{error:?}");
        assert!(!debug.contains("canary-header-secret"));
        assert!(!debug.contains("canary-body-secret"));
        server.verify().await;
    }

    #[test]
    fn default_timeout_builder_remains_network_free() {
        let settings = siumai_transport::ProviderHttpTransportSettings::default()
            .with_call_timeout(Duration::from_secs(3))
            .unwrap();
        let provider = GeminiProvider::builder(GeminiCredential::unauthenticated())
            .with_http_transport_settings(settings)
            .build()
            .unwrap();
        let claim = provider
            .profile()
            .provider_profile()
            .verified_claims()
            .unwrap()
            .iter()
            .find(|claim| claim.scope().family() == ModelFamily::Image)
            .expect("Gemini profile has an image support claim");
        assert_eq!(claim.scope().api_mode().as_str(), "interactions");
    }
}
