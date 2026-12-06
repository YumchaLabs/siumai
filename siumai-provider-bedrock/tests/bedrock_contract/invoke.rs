use base64::{Engine, engine::general_purpose::STANDARD};
use serde_json::json;
use siumai_core::{
    CallOptions, EmbeddingModel, EmbeddingRequest, ErrorKind, ImageModel, ImageRequest, MediaData,
    UsageValue,
};
use siumai_provider_bedrock::{
    BedrockEmbeddingInputType, BedrockEmbeddingOptions, BedrockEmbeddingTruncate,
    BedrockEmbeddingType, BedrockImageOptions, BedrockImageQuality, BedrockImageStyle, models,
};
use wiremock::{
    Mock, MockServer, ResponseTemplate,
    matchers::{body_json, method, path},
};

use super::custom_provider;

#[tokio::test]
async fn titan_v2_invokes_one_input_with_dimensions_normalization_and_float_vectors() {
    let server = MockServer::start().await;
    let model = custom_provider(&server)
        .embedding(models::AMAZON_TITAN_EMBED_TEXT_V2)
        .unwrap();
    let floats = vec![0.25_f32; 256];
    Mock::given(method("POST")).and(path("/model/amazon.titan-embed-text-v2%3A0/invoke"))
        .and(body_json(json!({"inputText":"fixture text","dimensions":256,"normalize":false,"embeddingTypes":["float","binary"]})))
        .respond_with(ResponseTemplate::new(200).insert_header("x-amzn-requestid", "fixture-embed-id").set_body_json(json!({
            "embedding": floats,
            "embeddingsByType":{"float": floats,"binary":[1,0]},
            "inputTextTokenCount":5,
        }))).expect(1).mount(&server).await;
    let mut native = BedrockEmbeddingOptions::default();
    native.normalize = Some(false);
    native.embedding_types = vec![BedrockEmbeddingType::Float, BedrockEmbeddingType::Binary];
    let response = model
        .embed(
            EmbeddingRequest::single("fixture text")
                .unwrap()
                .with_dimensions(256)
                .unwrap(),
            CallOptions::default()
                .with_provider_options(&native)
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.embeddings, vec![floats]);
    assert_eq!(
        response.metadata.request_id.as_deref(),
        Some("fixture-embed-id")
    );
    assert_eq!(response.usage.no_cache_input_tokens(), UsageValue::Known(5));
    assert_eq!(response.usage.output_tokens, UsageValue::Unknown);
    assert_eq!(
        response.provider["bedrock"]["embeddings"]["binary"],
        json!([[1, 0]])
    );
    for request in [
        EmbeddingRequest::new(["one", "two"]).unwrap(),
        EmbeddingRequest::single("one")
            .unwrap()
            .with_dimensions(3)
            .unwrap(),
    ] {
        let error = model
            .embed(request, CallOptions::default())
            .await
            .unwrap_err();
        assert!(matches!(
            error.kind(),
            ErrorKind::Unsupported | ErrorKind::InvalidInput
        ));
    }
    native.dimensions = Some(512);
    let error = model
        .embed(
            EmbeddingRequest::single("fixture text")
                .unwrap()
                .with_dimensions(256)
                .unwrap(),
            CallOptions::default()
                .with_provider_options(&native)
                .unwrap(),
        )
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidInput);
    native.embedding_types = vec![BedrockEmbeddingType::Binary];
    assert!(
        CallOptions::default()
            .with_provider_options(&native)
            .is_err()
    );
    assert_eq!(server.received_requests().await.unwrap().len(), 1);
}

#[tokio::test]
async fn cohere_v3_batches_inputs_and_retains_requested_extra_encodings() {
    let server = MockServer::start().await;
    let model = custom_provider(&server)
        .embedding(models::COHERE_EMBED_ENGLISH_V3)
        .unwrap();
    Mock::given(path("/model/cohere.embed-english-v3/invoke"))
        .and(body_json(json!({"texts":["query one","query two"],"input_type":"search_query","truncate":"END","embedding_types":["float","int8"]})))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"embeddings":{"float":[[0.125,0.25],[0.5,0.75]],"int8":[[5,-8],[7,9]]},"texts":["private echo"]})))
        .expect(1).mount(&server).await;
    let mut options = BedrockEmbeddingOptions::default();
    options.input_type = Some(BedrockEmbeddingInputType::SearchQuery);
    options.truncate = Some(BedrockEmbeddingTruncate::End);
    options.embedding_types = vec![BedrockEmbeddingType::Float, BedrockEmbeddingType::Int8];
    let response = model
        .embed(
            EmbeddingRequest::new(["query one", "query two"]).unwrap(),
            CallOptions::default()
                .with_provider_options_for(&model, &options)
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(
        response.embeddings,
        vec![vec![0.125, 0.25], vec![0.5, 0.75]]
    );
    assert_eq!(response.usage.input_tokens, UsageValue::Unknown);
    assert_eq!(
        response.provider["bedrock"]["embeddings"]["int8"],
        json!([[5, -8], [7, 9]])
    );
    assert!(!format!("{response:?}").contains("private echo"));
}

#[tokio::test]
async fn cohere_v4_encodes_output_dimensions_and_translates_truncation() {
    let server = MockServer::start().await;
    let model = custom_provider(&server)
        .embedding("cohere.embed-v4")
        .unwrap();
    let vector = vec![0.5_f32; 256];
    Mock::given(path("/model/cohere.embed-v4/invoke"))
        .and(body_json(json!({"texts":["text"],"input_type":"search_document","truncate":"LEFT","output_dimension":256})))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"embeddings":[vector]}))).expect(1).mount(&server).await;
    let mut native = BedrockEmbeddingOptions::default();
    native.dimensions = Some(256);
    native.truncate = Some(BedrockEmbeddingTruncate::Start);
    let response = model
        .embed(
            EmbeddingRequest::single("text").unwrap(),
            CallOptions::default()
                .with_provider_options(&native)
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.first(), Some(vector.as_slice()));
}

#[tokio::test]
async fn embed_rejects_wrong_count_and_non_finite_floats() {
    let server = MockServer::start().await;
    let provider = custom_provider(&server);
    for (model_id, payload, request) in [
        (
            "cohere.embed-fixture",
            r#"{"embeddings":[[0.25]]}"#,
            EmbeddingRequest::new(["first", "second"]).unwrap(),
        ),
        (
            "future.embed-v1",
            r#"{"embedding":[3.5e38]}"#,
            EmbeddingRequest::single("one").unwrap(),
        ),
    ] {
        Mock::given(path(format!("/model/{model_id}/invoke")))
            .respond_with(ResponseTemplate::new(200).set_body_raw(payload, "application/json"))
            .expect(1)
            .mount(&server)
            .await;
        let error = provider
            .embedding(model_id)
            .unwrap()
            .embed(request, CallOptions::default())
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::ProtocolViolation);
    }
}

const PNG: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVQIHWP4z8DwHwAFgAI/ScLttAAAAABJRU5ErkJggg==";

#[tokio::test]
async fn invokes_nova_canvas_and_titan_image_generator_as_text_image() {
    let server = MockServer::start().await;
    let provider = custom_provider(&server);
    let cases = [
        (
            models::AMAZON_NOVA_CANVAS,
            "/model/amazon.nova-canvas-v1%3A0/invoke",
            Some(BedrockImageStyle::Photorealism),
        ),
        (
            models::AMAZON_TITAN_IMAGE_GENERATOR_V2,
            "/model/amazon.titan-image-generator-v2%3A0/invoke",
            None,
        ),
    ];
    for (id, target, style) in cases {
        let model = provider.image(id).unwrap();
        let mut params = json!({"text":"fixture prompt","negativeText":"fixture-negative-canary"});
        if style.is_some() {
            params["style"] = json!("PHOTOREALISM");
        }
        Mock::given(path(target)).and(body_json(json!({"taskType":"TEXT_IMAGE","textToImageParams":params,
            "imageGenerationConfig":{"numberOfImages":2,"width":1024,"height":1024,"cfgScale":6.5,"seed":123,"quality":"premium"}})))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"images":[PNG,PNG]}))).expect(1).mount(&server).await;
        let request = ImageRequest::new("fixture prompt")
            .unwrap()
            .with_count(2)
            .unwrap()
            .with_size(1024, 1024)
            .unwrap()
            .with_format("png")
            .unwrap();
        let mut native = BedrockImageOptions::default();
        native.negative_text = Some("fixture-negative-canary".to_owned());
        native.cfg_scale = Some(6.5);
        native.quality = Some(BedrockImageQuality::Premium);
        native.seed = Some(123);
        native.style = style;
        assert!(!format!("{native:?}").contains("canary"));
        let response = model
            .generate_image(
                request,
                CallOptions::default()
                    .with_provider_options_for(&model, &native)
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.images.len(), 2);
        let expected = STANDARD.decode(PNG).unwrap();
        assert!(
            response
                .images
                .iter()
                .all(|image| image.media_type == "image/png"
                    && matches!(&image.data, MediaData::Bytes(data) if data.as_ref() == expected))
        );
        assert_eq!(response.usage.input_tokens, UsageValue::Unknown);
    }
}

#[tokio::test]
async fn image_failures_preserve_png_bounds_and_never_replay() {
    let server = MockServer::start().await;
    let provider = custom_provider(&server);
    let cases = [
        (
            "bad-base64",
            200,
            json!({"images":["invalid-private-image-canary"]}),
            ErrorKind::ProtocolViolation,
        ),
        (
            "not-png",
            200,
            json!({"images":["YWJjZA=="]}),
            ErrorKind::ProtocolViolation,
        ),
        (
            "partial",
            200,
            json!({"images":[]}),
            ErrorKind::PartialResult,
        ),
        (
            "body-error",
            200,
            json!({"error":"private-image-canary"}),
            ErrorKind::Provider,
        ),
        (
            "unavailable",
            503,
            json!({"message":"private-image-canary"}),
            ErrorKind::Unavailable,
        ),
    ];
    for (id, status, payload, expected) in cases {
        Mock::given(path(format!("/model/{id}/invoke")))
            .respond_with(ResponseTemplate::new(status).set_body_json(payload))
            .expect(1)
            .mount(&server)
            .await;
        let error = provider
            .image(id)
            .unwrap()
            .generate_image(
                ImageRequest::new("private-prompt-canary").unwrap(),
                CallOptions::default().with_max_attempts(3).unwrap(),
            )
            .await
            .unwrap_err();
        assert_eq!(error.kind(), expected);
        assert!(!format!("{error:?} {error}").contains("canary"));
    }
}
