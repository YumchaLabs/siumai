#![deny(unsafe_code)]

use serde_json::json;
use siumai_core::{
    CallOptions, ErrorKind, ImageEditInput, ImageEditMask, ImageEditModel, ImageEditModelProvider,
    ImageEditRequest, MaskSemantics, MediaData, Model, ModelFamily, ModelId, ModelOperation,
    ReplayDomain, ReplayDomainId, UsageValue,
};
use siumai_provider_openai::{
    OpenAiCredential, OpenAiImageBackground, OpenAiImageEditOptions, OpenAiImageEditQuality,
    OpenAiImageInputFidelity, OpenAiImageOutputFormat, OpenAiProvider, OpenAiProviderBuilder,
};
use siumai_transport::{EndpointConfig, ProviderHttpTransportSettings};
use wiremock::matchers::{body_string_contains, header, header_regex, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

const FIXTURE_KEY: &str = "image-edit-fixture-key";
const MODEL: &str = "future-image-editor";
const PATH: &str = "/v1/images/edits";

fn builder(server: &MockServer) -> OpenAiProviderBuilder {
    OpenAiProvider::builder(OpenAiCredential::api_key(FIXTURE_KEY))
        .with_endpoint(EndpointConfig::local_explicit(format!("{}/v1", server.uri())).unwrap())
        .with_replay_domain(ReplayDomain::custom(
            ReplayDomainId::new("image-edits").unwrap(),
        ))
        .with_http_transport_settings(ProviderHttpTransportSettings::strict_direct())
}

fn input(data: &'static [u8]) -> ImageEditInput {
    ImageEditInput::from_bytes("image/png", data).unwrap()
}

#[tokio::test]
async fn registry_image_editor_posts_multipart_mask_and_decodes_both_image_representations() {
    let server = MockServer::start().await;
    let provider = builder(&server)
        .with_image_edit_defaults(
            OpenAiImageEditOptions::default().with_quality(OpenAiImageEditQuality::Low),
        )
        .build()
        .unwrap();
    let id = ModelId::new(MODEL).unwrap();
    let model = provider
        .registration()
        .image_edit_model(id.clone())
        .unwrap();
    let direct = ImageEditModelProvider::image_edit_model(&provider, id.clone()).unwrap();
    assert_eq!(model.descriptor(), direct.descriptor());
    assert_eq!(model.family(), ModelFamily::ImageEdit);
    assert_eq!(
        model.supported_mask_semantics(),
        Some(MaskSemantics::TransparentIsEditable)
    );

    let mut mock = Mock::given(method("POST"))
        .and(path(PATH))
        .and(header(
            "authorization",
            format!("Bearer {FIXTURE_KEY}").as_str(),
        ))
        .and(header_regex(
            "content-type",
            r"^multipart/form-data; boundary=",
        ));
    for (name, value) in [
        ("model", MODEL),
        ("prompt", "Paint a blue sky"),
        ("size", "1024x1024"),
        ("n", "2"),
        ("input_fidelity", "high"),
        ("background", "transparent"),
        ("quality", "high"),
        ("output_format", "webp"),
        ("output_compression", "80"),
        ("user", "fixture-user"),
    ] {
        mock = mock.and(body_string_contains(format!(
            "name=\"{name}\"\r\n\r\n{value}\r\n"
        )));
    }
    let download = "https://example.com/output.webp?sig=fixture";
    mock.and(body_string_contains("name=\"image\"; filename=\"source.png\"\r\nContent-Type: image/png\r\n\r\nfixture-image\r\n"))
        .and(body_string_contains("name=\"mask\"; filename=\"mask.png\"\r\nContent-Type: image/png\r\n\r\nfixture-mask\r\n"))
        .respond_with(ResponseTemplate::new(200).insert_header("x-request-id", "req_edit").set_body_json(json!({
            "created": 1_800_000_000,
            "data": [{"b64_json":"aW1hZ2U=", "revised_prompt":"A blue sky"}, {"url": download}],
            "usage": {"input_tokens": 12, "output_tokens": 8, "total_tokens": 20}
        })))
        .expect(1)
        .mount(&server)
        .await;

    let options = OpenAiImageEditOptions::default()
        .with_input_fidelity(OpenAiImageInputFidelity::High)
        .with_background(OpenAiImageBackground::Transparent)
        .with_quality(OpenAiImageEditQuality::High)
        .with_output_format(OpenAiImageOutputFormat::Webp)
        .with_output_compression(80)
        .unwrap()
        .with_user("fixture-user")
        .unwrap();
    assert!(!format!("{options:?}").contains("fixture-user"));
    let call = CallOptions::default()
        .with_provider_options_for(model.as_ref(), &options)
        .unwrap();
    let request = ImageEditRequest::new(
        "Paint a blue sky",
        vec![input(b"fixture-image").with_filename("source.png").unwrap()],
    )
    .unwrap()
    .with_mask(ImageEditMask::new(
        input(b"fixture-mask"),
        MaskSemantics::TransparentIsEditable,
    ))
    .with_size(1024, 1024)
    .unwrap()
    .with_count(2)
    .unwrap()
    .with_format("image/webp")
    .unwrap();
    let result = model.edit_image(request, call).await.unwrap();
    assert_eq!(
        result.images[0].data,
        MediaData::Bytes(b"image".as_slice().into())
    );
    assert_eq!(
        result.images[0].revised_prompt.as_deref(),
        Some("A blue sky")
    );
    assert_eq!(result.images[1].data, MediaData::Url(download.into()));
    assert!(
        result
            .images
            .iter()
            .all(|image| image.media_type == "image/webp")
    );
    assert_eq!(result.metadata.request_id.as_deref(), Some("req_edit"));
    assert_eq!(result.metadata.model, Some(id));
    assert_eq!(result.usage.total_tokens, UsageValue::Known(20));
    assert_eq!(result.provider["created"], 1_800_000_000);
}

#[tokio::test]
async fn repeated_image_parts_and_private_http_errors_follow_the_edit_contract() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path(PATH))
        .and(body_string_contains("name=\"image[]\"; filename=\"image.png\"\r\nContent-Type: image/png\r\n\r\nfirst\r\n"))
        .and(body_string_contains("name=\"image[]\"; filename=\"guide.webp\"\r\nContent-Type: image/webp\r\n\r\nsecond\r\n"))
        .respond_with(ResponseTemplate::new(400).insert_header("x-request-id", "req_bad_edit").set_body_json(json!({
            "error":{"message": "private-prompt https://example.com/in?sig=private-image", "code":"invalid_image"}
        })))
        .expect(1)
        .mount(&server)
        .await;
    let model = builder(&server).build().unwrap().image_edit(MODEL).unwrap();
    let webp = ImageEditInput::from_bytes("image/webp", b"second".as_slice())
        .unwrap()
        .with_filename("guide.webp")
        .unwrap();
    let request = ImageEditRequest::new("private-prompt", vec![input(b"first"), webp]).unwrap();
    let error = model
        .edit_image(request, CallOptions::default())
        .await
        .unwrap_err();
    assert_eq!(error.context().operation, Some(ModelOperation::EditImage));
    let diagnostic = format!("{error:?} {error}");
    for private in [FIXTURE_KEY, "private-prompt", "private-image"] {
        assert!(!diagnostic.contains(private));
    }
}

#[tokio::test]
async fn invalid_masks_urls_and_format_conflicts_fail_before_transport() {
    let server = MockServer::start().await;
    let model = builder(&server).build().unwrap().image_edit(MODEL).unwrap();
    let request = ImageEditRequest::new("Retouch", vec![input(b"fixture-image")]).unwrap();
    let mut empty = input(b"placeholder");
    empty.data = MediaData::Bytes(Default::default());
    let options =
        OpenAiImageEditOptions::default().with_background(OpenAiImageBackground::Transparent);
    let typed = CallOptions::default()
        .with_provider_options_for(&model, &options)
        .unwrap();
    for (request, call) in [
        (
            request.clone().with_mask(ImageEditMask::new(
                input(b"mask"),
                MaskSemantics::WhiteIsEditable,
            )),
            CallOptions::default(),
        ),
        (
            request.clone().with_mask(ImageEditMask::new(
                empty,
                MaskSemantics::TransparentIsEditable,
            )),
            CallOptions::default(),
        ),
        (request.with_format("jpeg").unwrap(), typed),
        (
            ImageEditRequest::new(
                "Retouch",
                vec![
                    ImageEditInput::from_url("image/png", "http://example.com/input.png").unwrap(),
                ],
            )
            .unwrap(),
            CallOptions::default(),
        ),
    ] {
        let error = model.edit_image(request, call).await.unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
    }
    assert!(server.received_requests().await.unwrap().is_empty());
}

#[tokio::test]
async fn url_and_mixed_inputs_use_json_image_edits_endpoint() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path(PATH))
        .and(header("content-type", "application/json"))
        .and(wiremock::matchers::body_json(json!({
            "model": MODEL,
            "prompt": "Blend sunset",
            "images": [
                {"image_url": "https://example.com/input.png"},
                {"image_url": "data:image/png;base64,Zmlyc3Q="}
            ],
            "mask": {"image_url": "https://example.com/mask.png"},
            "quality": "xhigh",
            "output_format": "gif"
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "created": 1_800_000_001,
            "data": [{"b64_json": "R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7"}]
        })))
        .expect(1)
        .mount(&server)
        .await;

    let model = builder(&server).build().unwrap().image_edit(MODEL).unwrap();
    let options = OpenAiImageEditOptions::default()
        .with_quality(OpenAiImageEditQuality::Xhigh)
        .with_output_format(OpenAiImageOutputFormat::Gif);
    let call = CallOptions::default()
        .with_provider_options_for(&model, &options)
        .unwrap();
    let request = ImageEditRequest::new(
        "Blend sunset",
        vec![
            ImageEditInput::from_url("image/png", "https://example.com/input.png").unwrap(),
            input(b"first"),
        ],
    )
    .unwrap()
    .with_mask(ImageEditMask::new(
        ImageEditInput::from_url("image/png", "https://example.com/mask.png").unwrap(),
        MaskSemantics::TransparentIsEditable,
    ));
    let response = model.edit_image(request, call).await.unwrap();
    assert_eq!(response.images[0].media_type, "image/gif");
}

#[tokio::test]
async fn known_image_edit_models_enforce_fidelity_quality_and_format_contracts() {
    let official = OpenAiProvider::builder(OpenAiCredential::api_key(FIXTURE_KEY))
        .build()
        .unwrap();
    let request = ImageEditRequest::new("Retouch", vec![input(b"img")]).unwrap();

    // Official gpt-image-2 must reject input_fidelity, xhigh quality, and svg output before transport.
    let gpt2 = official.image_edit("gpt-image-2").unwrap();
    for options in [
        OpenAiImageEditOptions::default().with_input_fidelity(OpenAiImageInputFidelity::High),
        OpenAiImageEditOptions::default().with_quality(OpenAiImageEditQuality::Xhigh),
        OpenAiImageEditOptions::default().with_output_format(OpenAiImageOutputFormat::Svg),
    ] {
        let call = CallOptions::default()
            .with_provider_options_for(&gpt2, &options)
            .unwrap();
        let error = gpt2.edit_image(request.clone(), call).await.unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
    }

    // Official gpt-image-2.5 rejects gif/svg and input_fidelity before transport.
    let gpt25 = official.image_edit("gpt-image-2.5-sunburst").unwrap();
    for options in [
        OpenAiImageEditOptions::default().with_output_format(OpenAiImageOutputFormat::Gif),
        OpenAiImageEditOptions::default().with_input_fidelity(OpenAiImageInputFidelity::Low),
    ] {
        let call = CallOptions::default()
            .with_provider_options_for(&gpt25, &options)
            .unwrap();
        assert_eq!(
            gpt25
                .edit_image(request.clone(), call)
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
    }

    let server = MockServer::start().await;
    let provider = builder(&server).build().unwrap();
    Mock::given(method("POST"))
        .and(path(PATH))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "created": 1_800_000_002,
            "data": [{"b64_json": "PHN2Zz48L3N2Zz4="}]
        })))
        .expect(1)
        .mount(&server)
        .await;
    let gpt26 = provider.image_edit("gpt-image-2.6-flare").unwrap();
    let valid_26 = CallOptions::default()
        .with_provider_options_for(
            &gpt26,
            &OpenAiImageEditOptions::default()
                .with_quality(OpenAiImageEditQuality::Max)
                .with_output_format(OpenAiImageOutputFormat::Svg),
        )
        .unwrap();
    let svg_resp = gpt26.edit_image(request, valid_26).await.unwrap();
    assert_eq!(svg_resp.images[0].media_type, "image/svg+xml");
}
