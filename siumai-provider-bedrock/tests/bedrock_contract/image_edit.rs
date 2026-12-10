use std::fmt::Write as _;

use base64::{Engine as _, engine::general_purpose::STANDARD};
use serde_json::json;
use sha2::{Digest, Sha256};
use siumai_core::{
    CallOptions, ErrorKind, ImageEditInput, ImageEditMask, ImageEditModel, ImageEditModelProvider,
    ImageEditRequest, MaskSemantics, MediaData, Model, ModelFamily, ModelId, ModelLifecycle,
    ModelOperation,
};
use siumai_provider_bedrock::{
    BedrockCredential, BedrockImageEditOptions, BedrockImageQuality, BedrockOutpaintingMode,
    BedrockProvider,
    models::{
        AMAZON_NOVA_CANVAS, AMAZON_TITAN_IMAGE_GENERATOR_V2, CLAUDE_SONNET_4_6, CLAUDE_SONNET_5_5,
    },
};
use wiremock::matchers::{body_json, header, header_regex, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

use super::{PNG, custom_builder, custom_provider};

// Two opaque pixels. The portable inputs are white, black. The wire mask is black, white.
const WHITE_MASK: &str =
    "iVBORw0KGgoAAAANSUhEUgAAAAIAAAABAQAAAADcWUInAAAACklEQVR4nGNoAAAAggCBd81ytgAAAABJRU5ErkJggg==";
const INDEXED_WHITE_MASK: &str = "iVBORw0KGgoAAAANSUhEUgAAAAIAAAABAQMAAADO7O3JAAAABlBMVEUAAAD///+l2Z/dAAAACklEQVR4nGNoAAAAggCBd81ytgAAAABJRU5ErkJggg==";
const BLACK_MASK: &str = "iVBORw0KGgoAAAANSUhEUgAAAAIAAAABAQMAAADO7O3JAAAABlBMVEX///8AAABVwtN+AAAACklEQVR4nGNoAAAAggCBd81ytgAAAABJRU5ErkJggg==";

fn input(encoded: &str) -> ImageEditInput {
    ImageEditInput::from_bytes("image/png", STANDARD.decode(encoded).unwrap()).unwrap()
}

#[tokio::test]
async fn registry_inpainting_inverts_the_mask_and_signs_invoke_model() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/model/amazon.nova-canvas-v1%3A0/invoke"))
        .and(header_regex("authorization", r"^AWS4-HMAC-SHA256 Credential=FIXTUREACCESS/\d{8}/us-east-1/bedrock/aws4_request,"))
        .and(header("x-amz-security-token", "fixture-session"))
        .and(body_json(json!({
            "taskType":"INPAINTING",
            "inPaintingParams":{"text":"Paint a blue sky", "image":WHITE_MASK, "maskImage":BLACK_MASK},
            "imageGenerationConfig":{"numberOfImages":1}
        })))
        .respond_with(ResponseTemplate::new(200)
            .insert_header("x-amzn-requestid", "req-edit")
            .set_body_json(json!({"images":[BLACK_MASK]})))
        .expect(2)
        .mount(&server)
        .await;

    let provider = custom_builder(&server, "fixture-image-edit")
        .with_credential(
            BedrockCredential::sigv4("FIXTUREACCESS", "fixture-secret")
                .with_session_token("fixture-session")
                .unwrap(),
        )
        .build()
        .unwrap();
    let id = ModelId::new(AMAZON_NOVA_CANVAS).unwrap();
    let direct = ImageEditModelProvider::image_edit_model(&provider, id.clone()).unwrap();
    let model = provider
        .registration()
        .unwrap()
        .image_edit_model(id.clone())
        .unwrap();
    assert_eq!(model.descriptor(), direct.descriptor());
    assert_eq!(
        model.descriptor().instance_id(),
        direct.descriptor().instance_id()
    );
    assert_eq!(model.family(), ModelFamily::ImageEdit);
    assert_eq!(
        model.supported_mask_semantics(),
        Some(MaskSemantics::WhiteIsEditable)
    );

    for mask in [WHITE_MASK, INDEXED_WHITE_MASK] {
        let request = ImageEditRequest::new("Paint a blue sky", vec![input(WHITE_MASK)])
            .unwrap()
            .with_mask(ImageEditMask::new(
                input(mask),
                MaskSemantics::WhiteIsEditable,
            ));
        let response = model
            .edit_image(request, CallOptions::default())
            .await
            .unwrap();
        assert_eq!(
            response.images[0].data,
            MediaData::Bytes(STANDARD.decode(BLACK_MASK).unwrap().into())
        );
        assert_eq!(response.images[0].media_type, "image/png");
        assert_eq!(response.metadata.request_id.as_deref(), Some("req-edit"));
        assert_eq!(response.metadata.model.as_ref(), Some(&id));
        assert!(response.usage.total_tokens.is_unknown());
    }
    for request in server.received_requests().await.unwrap() {
        let mut hash = String::with_capacity(64);
        for byte in Sha256::digest(&request.body) {
            write!(&mut hash, "{byte:02x}").unwrap();
        }
        assert_eq!(
            request.headers["x-amz-content-sha256"].to_str().unwrap(),
            hash
        );
    }
}

#[tokio::test]
async fn titan_outpainting_applies_typed_mode_prompt_and_generation_controls() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/model/amazon.titan-image-generator-v2%3A0/invoke"))
        .and(body_json(json!({
            "taskType":"OUTPAINTING",
            "outPaintingParams":{"image":PNG, "text":"Extend the background", "maskPrompt":"the subject",
                "negativeText":"clouds", "outPaintingMode":"PRECISE"},
            "imageGenerationConfig":{"numberOfImages":2, "quality":"premium", "cfgScale":7.0, "seed":21}
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"images":[PNG, PNG]})))
        .expect(1)
        .mount(&server)
        .await;
    let model = custom_provider(&server)
        .image_edit(AMAZON_TITAN_IMAGE_GENERATOR_V2)
        .unwrap();
    let mut edit = BedrockImageEditOptions::default()
        .with_outpainting_mode(BedrockOutpaintingMode::Precise)
        .with_mask_prompt("the subject");
    edit.negative_text = Some("clouds".into());
    edit.quality = Some(BedrockImageQuality::Premium);
    edit.cfg_scale = Some(7.0);
    edit.seed = Some(21);
    assert!(!format!("{edit:?}").contains("the subject"));
    let options = CallOptions::default()
        .with_provider_options_for(&model, &edit)
        .unwrap();
    let request = ImageEditRequest::new("Extend the background", vec![input(PNG)])
        .unwrap()
        .with_count(2)
        .unwrap();
    assert_eq!(
        model
            .edit_image(request, options)
            .await
            .unwrap()
            .images
            .len(),
        2
    );
}

#[tokio::test]
async fn invalid_masks_and_conflicting_mask_sources_fail_before_transport() {
    let server = MockServer::start().await;
    let model = custom_provider(&server)
        .image_edit(AMAZON_NOVA_CANVAS)
        .unwrap();
    let request = ImageEditRequest::new("Retouch", vec![input(WHITE_MASK)]).unwrap();
    let mut empty = input(WHITE_MASK);
    empty.data = MediaData::Bytes(Default::default());
    let options = CallOptions::default()
        .with_provider_options_for(
            &model,
            &BedrockImageEditOptions::default().with_mask_prompt("the subject"),
        )
        .unwrap();
    for (input, semantics, options) in [
        (
            input(WHITE_MASK),
            MaskSemantics::TransparentIsEditable,
            CallOptions::default(),
        ),
        (
            empty,
            MaskSemantics::WhiteIsEditable,
            CallOptions::default(),
        ),
        (
            input(PNG),
            MaskSemantics::WhiteIsEditable,
            CallOptions::default(),
        ),
        (input(WHITE_MASK), MaskSemantics::WhiteIsEditable, options),
    ] {
        let request = request
            .clone()
            .with_mask(ImageEditMask::new(input, semantics));
        let error = model.edit_image(request, options).await.unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
        assert_eq!(error.context().operation, Some(ModelOperation::EditImage));
    }
    assert!(server.received_requests().await.unwrap().is_empty());
}

#[tokio::test]
async fn future_model_accepts_prompt_only_mask_and_redacts_in_band_failures() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/model/vendor.future-editor%3A0/invoke"))
        .and(body_json(json!({
            "taskType":"INPAINTING",
            "inPaintingParams":{"image":PNG, "text":"fixture-private-prompt", "maskPrompt":"fixture-private-prompt"},
            "imageGenerationConfig":{"numberOfImages":1}
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"error":"fixture-private-response"})))
        .expect(1)
        .mount(&server)
        .await;
    let model = custom_provider(&server)
        .image_edit("vendor.future-editor:0")
        .unwrap();
    let request = ImageEditRequest::new("fixture-private-prompt", vec![input(PNG)]).unwrap();
    let error = model
        .edit_image(request, CallOptions::default())
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Provider);
    assert!(!format!("{error:?} {error}").contains("fixture-private"));
}

#[test]
fn official_catalog_preserves_historical_image_ids_and_dates_claude_hints() {
    let provider = BedrockProvider::builder()
        .with_region("us-east-1")
        .with_credential(BedrockCredential::api_key("fixture"))
        .build()
        .unwrap();
    let profile = provider.profile();
    let catalog = profile.catalog().unwrap();
    for (family, operation, ids, lifecycle) in [
        (
            ModelFamily::Language,
            ModelOperation::Generate,
            [CLAUDE_SONNET_4_6, CLAUDE_SONNET_5_5],
            ModelLifecycle::Active,
        ),
        (
            ModelFamily::ImageEdit,
            ModelOperation::EditImage,
            [AMAZON_NOVA_CANVAS, AMAZON_TITAN_IMAGE_GENERATOR_V2],
            ModelLifecycle::Retired { replacement: None },
        ),
    ] {
        let scope = profile
            .verified_claims()
            .unwrap()
            .iter()
            .find(|claim| claim.scope().family() == family)
            .unwrap()
            .scope();
        for id in ids {
            let row = catalog.get(scope, &ModelId::new(id).unwrap()).unwrap();
            assert_eq!(row.lifecycle(), &lifecycle);
            assert!(row.operations().contains(&operation));
            assert_eq!(
                row.evidence().verified_at().value().to_string(),
                "2026-12-10"
            );
        }
    }
}
