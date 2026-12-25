use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use futures_util::StreamExt;
use serde_json::{Value, json};
use siumai_core::{
    ApiStability, CallOptions, Cancellation, ContentPart, EmbeddingModel, EmbeddingRequest,
    ErrorDetail, ErrorKind, LanguageCompletionReason, LanguageModel, LanguageRequest,
    LanguageStreamEvent, LanguageTermination, Message, Model, ModelFamily, ModelId, ModelOperation,
    ReasoningEffort, RerankCandidate, RerankModel, RerankRequest, ResourceKind, StreamTerminal,
    StructuredOutputSpec, ToolChoice, ToolOutcome, ToolResult, ToolSpec, TranscriptionRequest,
    UsageValue, VerifiedFidelity,
};
use siumai_transport::{
    EndpointConfig, ProviderHttpTransportSettings, RetryPolicy, TransportEvent, TransportObserver,
};
use wiremock::matchers::{body_json, body_string_contains, header, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

use crate::provider_options::{
    CohereChatOptions, CohereDocument, CohereEmbeddingInputType, CohereEmbeddingOptions,
    CohereEmbeddingTruncate, CohereEmbeddingType, CohereRerankOptions, CohereSafetyMode,
    CohereThinking, CohereToolPlan,
};

use super::{
    CohereEmbeddingInput, CohereEmbeddingPart, CohereProvider, CohereTranscriptionOptions,
    CohereTranscriptionRequest,
};

#[derive(Default)]
struct RecordingObserver {
    events: Mutex<Vec<TransportEvent>>,
}

impl TransportObserver for RecordingObserver {
    fn observe(&self, event: &TransportEvent) {
        self.events.lock().unwrap().push(event.clone());
    }
}

fn test_provider(server: &MockServer) -> CohereProvider {
    test_provider_with_retry(server, RetryPolicy::default())
}

fn test_provider_with_retry(server: &MockServer, retry_policy: RetryPolicy) -> CohereProvider {
    let endpoint = EndpointConfig::local_explicit(format!("{}/v2", server.uri()))
        .expect("loopback Cohere endpoint");
    CohereProvider::builder("test-api-key")
        .with_endpoint(endpoint)
        .with_http_transport_settings(
            ProviderHttpTransportSettings::default().with_retry_policy(retry_policy),
        )
        .build()
        .expect("configured Cohere provider")
}

fn candidates() -> Vec<RerankCandidate> {
    vec![
        RerankCandidate::new("sunny day at the beach")
            .expect("candidate")
            .with_id("sunny")
            .expect("candidate ID"),
        RerankCandidate::new("rainy day in the city")
            .expect("candidate")
            .with_id("rainy")
            .expect("candidate ID"),
    ]
}

#[test]
fn static_configuration_is_validated_and_debug_is_redacted() {
    let error = CohereProvider::builder("").build().unwrap_err();
    assert!(matches!(error, super::CohereConfigError::InvalidApiKey));

    let debug = format!("{:?}", CohereProvider::builder("canary-api-key"));
    assert!(!debug.contains("canary-api-key"));
}

#[test]
fn official_profile_covers_current_native_models() {
    let provider = CohereProvider::builder("test-api-key")
        .build()
        .expect("configured Cohere provider");
    let profile = provider.profile().provider_profile();
    let claims = profile.verified_claims().expect("verified claims");
    assert_eq!(claims.len(), 4);
    assert!(claims.iter().all(|claim| {
        claim.fidelity() == VerifiedFidelity::Native && claim.stability() == ApiStability::Stable
    }));
    let language = claims
        .iter()
        .find(|claim| claim.scope().family() == ModelFamily::Language)
        .unwrap();
    assert_eq!(language.scope().protocol().as_str(), "cohere-native");
    assert_eq!(language.scope().api_mode().as_str(), "v2-chat");
    assert_eq!(
        language.evidence().verified_at().value().to_string(),
        "2026-12-10"
    );
    assert_eq!(
        profile.catalog().expect("model catalog").iter().count(),
        crate::models::CURRENT_LANGUAGE_MODELS.len()
            + crate::models::language::DEPRECATED.len()
            + crate::models::language::RETIRED.len()
            + crate::models::CURRENT_TRANSCRIPTION_MODELS.len()
            + crate::models::CURRENT_EMBEDDING_MODELS.len()
            + crate::models::CURRENT_RERANK_MODELS.len()
    );
    let native_claims = provider.support_manifest().native_claims();
    assert_eq!(native_claims.len(), 2);
    let surfaces: Vec<&str> = native_claims
        .iter()
        .filter_map(|claim| claim.scope().binding().surface_id().map(|id| id.as_str()))
        .collect();
    assert_eq!(surfaces, vec!["audio-transcriptions", "models"]);
}

#[test]
fn retired_command_ids_are_advisory_and_remain_callable() {
    let provider = CohereProvider::builder("test-api-key").build().unwrap();
    let catalog = provider.profile().provider_profile().catalog().unwrap();
    for id in ["command", "command-r", "command-r-plus"] {
        let model = provider.language(id).unwrap();
        let row = catalog
            .iter()
            .find(|row| row.model() == model.model_id())
            .unwrap();
        assert!(matches!(
            row.lifecycle(),
            siumai_core::ModelLifecycle::Retired { .. }
        ));
        assert_eq!(
            row.evidence().verified_at().value().to_string(),
            "2026-12-10"
        );
    }
}

#[tokio::test]
async fn modeled_transcription_sends_multipart_and_decodes_word_timestamps() {
    let server = MockServer::start().await;
    let model_id = crate::models::transcription::TRANSCRIBE_2;
    Mock::given(method("POST"))
        .and(path("/v2/audio/transcriptions"))
        .and(body_string_contains(format!("name=\"model\"\r\n\r\n{model_id}\r\n")))
        .and(body_string_contains("name=\"language\"\r\n\r\nen\r\n"))
        .and(body_string_contains("name=\"temperature\"\r\n\r\n0.25\r\n"))
        .and(body_string_contains("name=\"response_format\"\r\n\r\nverbose_json\r\n"))
        .and(body_string_contains("name=\"timestamp_granularities[]\"\r\n\r\nword\r\n"))
        .and(body_string_contains("name=\"file\"; filename=\"audio.wav\""))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "text": "hello world", "duration": 1.5, "language": "en",
            "words": [{"word": "hello", "start": 0.1, "end": 0.5}, {"word": "world", "start": 0.58, "end": 1.1}]
        }))).expect(1).mount(&server).await;
    let model = test_provider(&server)
        .registration()
        .transcription_model(ModelId::new(model_id).unwrap())
        .unwrap();
    let options = CohereTranscriptionOptions::new()
        .with_temperature(0.25)
        .with_word_timestamps(true);
    let call = CallOptions::default()
        .with_provider_options_for(&model, &options)
        .unwrap();
    let request = TranscriptionRequest::new(vec![1_u8, 2, 3], "audio/wav")
        .unwrap()
        .with_language("en")
        .unwrap();
    let result = model.transcribe(request, call).await.unwrap();
    let received = server.received_requests().await.unwrap();
    let body = std::str::from_utf8(&received[0].body).unwrap();
    let (_, last_part) = body
        .rsplit_once("form-data; name=\"")
        .expect("multipart form-data disposition");
    assert!(last_part.starts_with("file\"; filename=\"audio.wav\"\r\n"));
    assert_eq!(result.text, "hello world");
    assert_eq!(result.language.as_deref(), Some("en"));
    assert_eq!(result.duration_seconds, Some(1.5));
    assert_eq!(result.metadata.model, Some(ModelId::new(model_id).unwrap()));
    assert_eq!(result.segments.len(), 2);
    assert_eq!(result.segments[1].text, "world");
    assert_eq!(result.segments[1].start_seconds, 0.58);
    assert_eq!(result.segments[1].end_seconds, 1.1);
    assert_eq!(result.usage.input_tokens, UsageValue::Unknown);
}

#[tokio::test]
async fn modeled_transcription_defaults_to_auto_only_for_transcribe_2() {
    use siumai_core::TranscriptionModel;

    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v2/audio/transcriptions"))
        .and(body_string_contains("name=\"language\"\r\n\r\nauto\r\n"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(json!({"text": "hello", "language": "auto"})),
        )
        .expect(1)
        .mount(&server)
        .await;
    let provider = test_provider(&server);
    let request = TranscriptionRequest::new(vec![1_u8], "audio/wav").unwrap();
    let nano = provider
        .transcription(crate::models::transcription::TRANSCRIBE_2_NANO)
        .unwrap();
    assert_eq!(
        nano.transcribe(request.clone(), CallOptions::default())
            .await
            .unwrap()
            .language,
        None
    );
    let earlier = provider
        .transcription(crate::models::transcription::TRANSCRIBE_MARCH_2026)
        .unwrap();
    assert_eq!(
        earlier
            .transcribe(request, CallOptions::default())
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert!(provider.transcription("private-audio-next").is_ok());
}

#[tokio::test]
async fn audio_transcription_uses_model_less_multipart_contract() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v2/audio/transcriptions"))
        .and(header("authorization", "Bearer test-api-key"))
        .and(header("accept", "application/json"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("x-request-id", "transcription-request")
                .set_body_json(serde_json::json!({ "text": "hello world" })),
        )
        .expect(1)
        .mount(&server)
        .await;

    let provider = test_provider(&server);
    let response = provider
        .transcriptions()
        .create(
            CohereTranscriptionRequest::new(vec![1_u8, 2, 3], "audio/wav", "en")
                .unwrap()
                .with_temperature(0.25)
                .unwrap(),
            CallOptions::default(),
        )
        .await
        .unwrap();

    assert_eq!(response.text, "hello world");
    assert_eq!(response.language, None);
    assert_eq!(
        response.metadata.request_id.as_deref(),
        Some("transcription-request")
    );
    assert_eq!(response.usage.input_tokens, UsageValue::Unknown);

    let requests = server.received_requests().await.unwrap();
    let body = String::from_utf8_lossy(&requests[0].body);
    for expected in [
        "name=\"file\"",
        "filename=\"audio.wav\"",
        "name=\"language\"",
        "\r\n\r\nen\r\n",
        "name=\"temperature\"",
        "\r\n\r\n0.25\r\n",
    ] {
        assert!(
            body.contains(expected),
            "missing multipart value {expected}"
        );
    }
    assert!(!body.contains("name=\"model\""));
}

#[test]
fn canonical_requests_reject_empty_embedding_and_rerank_inputs() {
    assert!(EmbeddingRequest::new(Vec::<String>::new()).is_err());
    assert!(EmbeddingRequest::single("   ").is_err());
    assert!(RerankRequest::new("query", Vec::new()).is_err());
    assert!(RerankRequest::new("   ", candidates()).is_err());
}

#[tokio::test]
async fn embedding_and_rerank_resolve_relative_deadlines_before_planning() {
    let provider = CohereProvider::builder("test-api-key")
        .with_endpoint(
            EndpointConfig::local_explicit("http://127.0.0.1:9/v2").expect("local endpoint"),
        )
        .build()
        .expect("provider");
    let options = CallOptions::default()
        .with_timeout(Duration::MAX)
        .expect("relative timeout is validated at invocation");

    let embedding_error = provider
        .embedding("future-embedding")
        .unwrap()
        .embed(EmbeddingRequest::single("hello").unwrap(), options.clone())
        .await
        .unwrap_err();
    assert_eq!(embedding_error.kind(), ErrorKind::InvalidInput);
    assert_eq!(embedding_error.message(), "invalid call options");

    let rerank_error = provider
        .reranker("future-reranker")
        .unwrap()
        .rerank(
            RerankRequest::new("weather", candidates()).unwrap(),
            options,
        )
        .await
        .unwrap_err();
    assert_eq!(rerank_error.kind(), ErrorKind::InvalidInput);
    assert_eq!(rerank_error.message(), "invalid call options");
}

#[tokio::test]
async fn native_provider_http_settings_install_the_attempt_observer() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v2/embed"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "embeddings": {"float": [[0.1]]},
            "meta": {"billed_units": {"input_tokens": 1}}
        })))
        .expect(1)
        .mount(&server)
        .await;
    let observer = Arc::new(RecordingObserver::default());
    let endpoint = EndpointConfig::local_explicit(format!("{}/v2", server.uri())).unwrap();
    let provider = CohereProvider::builder("test-api-key")
        .with_endpoint(endpoint)
        .with_http_transport_settings(
            ProviderHttpTransportSettings::default().with_observer(observer.clone()),
        )
        .build()
        .unwrap();

    provider
        .embedding("future-embedding")
        .unwrap()
        .embed(
            EmbeddingRequest::single("hello").unwrap(),
            CallOptions::default(),
        )
        .await
        .unwrap();

    let events = observer.events.lock().unwrap();
    assert!(matches!(
        events.as_slice(),
        [
            TransportEvent::AttemptBudgetResolved { .. },
            TransportEvent::AttemptStarted { .. },
            TransportEvent::ResponseHeadReceived { .. },
            TransportEvent::AttemptLoopFinished { .. }
        ]
    ));
    assert!(
        events
            .iter()
            .all(|event| event.call_id() == events[0].call_id())
    );
}

#[test]
fn models_share_one_runtime_and_registration_exposes_only_native_families() {
    let provider = CohereProvider::builder("test-api-key")
        .build()
        .expect("configured Cohere provider");
    let embedding = provider.embedding("embed-v4.0").expect("embedding model");
    let rerank = provider.reranker("rerank-v3.5").expect("rerank model");
    assert_eq!(
        std::sync::Arc::as_ptr(&embedding.runtime),
        std::sync::Arc::as_ptr(&rerank.runtime)
    );

    let registration = provider.registration();
    assert_eq!(
        registration.families().collect::<Vec<_>>(),
        vec![
            ModelFamily::Language,
            ModelFamily::Embedding,
            ModelFamily::Rerank,
            ModelFamily::Transcription,
        ]
    );
    let erased_embedding = registration
        .embedding_model(ModelId::new("embed-v4.0").expect("model ID"))
        .expect("erased embedding model");
    let erased_rerank = registration
        .rerank_model(ModelId::new("rerank-v3.5").expect("model ID"))
        .expect("erased rerank model");
    assert_eq!(embedding.descriptor(), erased_embedding.descriptor());
    assert_eq!(rerank.descriptor(), erased_rerank.descriptor());
    assert_eq!(
        embedding.descriptor().instance_id(),
        rerank.descriptor().instance_id()
    );
    assert_eq!(
        embedding.descriptor().instance_id(),
        erased_embedding.descriptor().instance_id()
    );

    let separately_built = CohereProvider::builder("test-api-key")
        .build()
        .expect("separately configured Cohere provider");
    let separate_embedding = separately_built
        .embedding("embed-v4.0")
        .expect("embedding model");
    assert_ne!(
        embedding.descriptor().instance_id(),
        separate_embedding.descriptor().instance_id()
    );
    assert!(
        registration
            .embedding_model(ModelId::new("future-embed-model").expect("future model ID"))
            .is_ok()
    );

    let custom = CohereProvider::builder("test-api-key")
        .with_endpoint(EndpointConfig::local_explicit("http://127.0.0.1:9/v2").unwrap())
        .build()
        .unwrap();
    assert!(
        custom
            .profile()
            .provider_profile()
            .generic_claim()
            .is_some()
    );
    assert!(custom.support_manifest().native_claims().is_empty());
}

#[tokio::test]
async fn direct_and_erased_models_share_embedding_and_rerank_wire_contracts() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v2/embed"))
        .and(header("authorization", "Bearer test-api-key"))
        .and(header("accept", "application/json"))
        .and(body_json(serde_json::json!({
            "model": "embed-v4.0",
            "embedding_types": ["float"],
            "texts": ["sunny day", "rainy day"],
            "input_type": "search_document",
            "truncate": "END"
        })))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("x-request-id", "embed-request")
                .set_body_json(serde_json::json!({
                    "id": "embed-response",
                    "embeddings": { "float": [[0.1, 0.2], [0.3, 0.4]] },
                    "meta": {
                        "api_version": { "version": "2" },
                        "billed_units": { "input_tokens": 10 }
                    }
                })),
        )
        .expect(2)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v2/rerank"))
        .and(header("authorization", "Bearer test-api-key"))
        .and(body_json(serde_json::json!({
            "model": "rerank-v3.5",
            "query": "rainy day",
            "documents": ["sunny day at the beach", "rainy day in the city"],
            "top_n": 2,
            "max_tokens_per_doc": 1000,
            "priority": 1
        })))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("x-request-id", "rerank-request")
                .set_body_json(serde_json::json!({
                    "id": "rerank-response",
                    "results": [
                        { "index": 1, "relevance_score": 0.9 },
                        { "index": 0, "relevance_score": 0.1 }
                    ],
                    "meta": {
                        "api_version": { "version": "2" },
                        "billed_units": { "search_units": 1 }
                    }
                })),
        )
        .expect(2)
        .mount(&server)
        .await;

    let provider = test_provider(&server);
    let registration = provider.registration();
    let embedding_request =
        EmbeddingRequest::new(["sunny day", "rainy day"]).expect("embedding request");
    let embedding = provider.embedding("embed-v4.0").expect("embedding model");
    let typed_embedding_options = CohereEmbeddingOptions::new()
        .with_input_type(CohereEmbeddingInputType::SearchDocument)
        .with_truncate(CohereEmbeddingTruncate::End);
    let embedding_options = CallOptions::default()
        .with_provider_options_for(&embedding, &typed_embedding_options)
        .expect("Cohere embedding call options");
    let direct_embedding = embedding
        .embed(embedding_request.clone(), embedding_options.clone())
        .await
        .expect("direct embedding response");
    let erased_embedding = registration
        .embedding_model(ModelId::new("embed-v4.0").expect("model ID"))
        .expect("erased embedding model")
        .embed(embedding_request, embedding_options)
        .await
        .expect("erased embedding response");
    assert_eq!(direct_embedding, erased_embedding);
    assert_eq!(direct_embedding.usage.input_tokens, UsageValue::Known(10));
    assert_eq!(
        direct_embedding.metadata.request_id.as_deref(),
        Some("embed-request")
    );

    let rerank_request = RerankRequest::new("rainy day", candidates())
        .expect("rerank request")
        .with_top_n(2)
        .expect("top n");
    let reranker = provider.reranker("rerank-v3.5").expect("rerank model");
    let typed_rerank_options = CohereRerankOptions::new()
        .with_max_tokens_per_doc(1000)
        .with_priority(1);
    let rerank_options = CallOptions::default()
        .with_provider_options_for(&reranker, &typed_rerank_options)
        .expect("Cohere rerank call options");
    let direct_rerank = reranker
        .rerank(rerank_request.clone(), rerank_options.clone())
        .await
        .expect("direct rerank response");
    let erased_rerank = registration
        .rerank_model(ModelId::new("rerank-v3.5").expect("model ID"))
        .expect("erased rerank model")
        .rerank(rerank_request, rerank_options)
        .await
        .expect("erased rerank response");
    assert_eq!(direct_rerank, erased_rerank);
    assert_eq!(direct_rerank.results[0].candidate_id(), Some("rainy"));
    assert_eq!(
        direct_rerank.usage.provider.get("search_units"),
        Some(&serde_json::json!(1))
    );
    assert_eq!(direct_rerank.usage.input_tokens, UsageValue::Unknown);
}

#[tokio::test]
async fn embed_v2_mixes_ordered_image_and_text_inputs_and_preserves_vector_types() {
    const MODEL: &str = crate::models::embedding::EMBED_V5_PRO;
    const IMAGE: &str = "data:image/png;base64,AQID";
    let server = MockServer::start().await;
    let image = json!({"type": "image_url", "image_url": {"url": IMAGE}});
    Mock::given(method("POST"))
        .and(path("/v2/embed"))
        .and(body_json(json!({
            "model": MODEL, "input_type": "search_query", "output_dimension": 256,
            "embedding_types": ["float", "int8", "ubinary"],
            "inputs": [{"content": [image.clone()]}, {"content": [{"type": "text", "text": "caption"}, image]}]
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "mixed", "embeddings": {"float": [vec![0.5; 256], vec![0.25; 256]],
                "int8": [vec![-1; 256], vec![2; 256]], "ubinary": [vec![255; 32], vec![127; 32]]},
            "meta": {"billed_units": {"input_tokens": 2, "image_tokens": 18}}
        }))).expect(1).mount(&server).await;
    let model = test_provider(&server).embedding(MODEL).unwrap();
    let options = CohereEmbeddingOptions::new()
        .with_output_dimension(256)
        .with_embedding_types([
            CohereEmbeddingType::Float,
            CohereEmbeddingType::Int8,
            CohereEmbeddingType::Ubinary,
        ]);
    let inputs = [
        CohereEmbeddingInput::new([CohereEmbeddingPart::ImageUrl(IMAGE.to_string())]),
        CohereEmbeddingInput::new([
            CohereEmbeddingPart::Text("caption".to_string()),
            CohereEmbeddingPart::ImageUrl(IMAGE.to_string()),
        ]),
    ];
    let call = CallOptions::default()
        .with_provider_options_for(&model, &options)
        .unwrap();
    let response = model.embed_multimodal(&inputs, call).await.unwrap();
    assert_eq!(response.embeddings.float.unwrap()[1], vec![0.25; 256]);
    assert_eq!(response.embeddings.int8.unwrap()[0], vec![-1; 256]);
    assert_eq!(response.embeddings.ubinary.unwrap()[0], vec![255; 32]);
    assert_eq!(response.usage.input_tokens, UsageValue::Known(20));
    assert_eq!(response.usage.provider["image_tokens"], 18);
}

#[tokio::test]
async fn portable_embeddings_forward_dimensions_and_keep_quantized_vectors() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v2/embed"))
        .and(body_json(json!({
            "model": "future-embed", "texts": ["hello"], "input_type": "search_query",
            "embedding_types": ["float", "uint8"], "output_dimension": 256
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "embeddings": {"float": [vec![0.25; 256]], "uint8": [vec![200; 256]]}
        })))
        .expect(1)
        .mount(&server)
        .await;
    let model = test_provider(&server).embedding("future-embed").unwrap();
    let settings = CohereEmbeddingOptions::new()
        .with_embedding_types([CohereEmbeddingType::Float, CohereEmbeddingType::Uint8]);
    let request = EmbeddingRequest::single("hello")
        .unwrap()
        .with_dimensions(256)
        .unwrap();
    let call = CallOptions::default()
        .with_provider_options_for(&model, &settings)
        .unwrap();
    let response = model.embed(request, call).await.unwrap();
    assert_eq!(response.embeddings[0], vec![0.25; 256]);
    assert_eq!(
        response.provider["cohere.embedding_vectors"]["uint8"],
        json!([vec![200; 256]])
    );
}

#[tokio::test]
async fn embedding_usage_preserves_known_zero_and_absence() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v2/embed"))
        .and(body_json(serde_json::json!({
            "model": "embed-v4.0",
            "embedding_types": ["float"],
            "texts": ["known zero"],
            "input_type": "search_query"
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "embeddings": { "float": [[0.0]] },
            "meta": { "billed_units": { "input_tokens": 0 } }
        })))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v2/embed"))
        .and(body_json(serde_json::json!({
            "model": "embed-v4.0",
            "embedding_types": ["float"],
            "texts": ["unknown"],
            "input_type": "search_query"
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "embeddings": { "float": [[0.0]] },
            "meta": { "billed_units": {} }
        })))
        .expect(1)
        .mount(&server)
        .await;
    let model = test_provider(&server)
        .embedding("embed-v4.0")
        .expect("embedding model");

    let zero = model
        .embed(
            EmbeddingRequest::single("known zero").expect("embedding request"),
            CallOptions::default(),
        )
        .await
        .expect("known-zero response");
    let unknown = model
        .embed(
            EmbeddingRequest::single("unknown").expect("embedding request"),
            CallOptions::default(),
        )
        .await
        .expect("unknown-usage response");
    assert_eq!(zero.usage.input_tokens, UsageValue::Known(0));
    assert_eq!(unknown.usage.input_tokens, UsageValue::Unknown);
}

#[tokio::test]
async fn future_embedding_dimension_reaches_wire_and_response_length_is_checked() {
    const FUTURE_MODEL: &str = "private-embed-next";

    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v2/embed"))
        .and(body_json(serde_json::json!({
            "model": FUTURE_MODEL,
            "embedding_types": ["float"],
            "texts": ["dimension match"],
            "input_type": "search_query",
            "output_dimension": 512
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "embeddings": { "float": [vec![0.0_f32; 512]] },
            "meta": {}
        })))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v2/embed"))
        .and(body_json(serde_json::json!({
            "model": FUTURE_MODEL,
            "embedding_types": ["float"],
            "texts": ["dimension mismatch"],
            "input_type": "search_query",
            "output_dimension": 512
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "embeddings": { "float": [[0.0, 0.0]] },
            "meta": {}
        })))
        .expect(1)
        .mount(&server)
        .await;

    let model = test_provider(&server)
        .embedding(FUTURE_MODEL)
        .expect("future embedding model");
    let options = CohereEmbeddingOptions::new().with_output_dimension(512);
    let call = CallOptions::default()
        .with_provider_options_for(&model, &options)
        .expect("Cohere embedding call options");

    let response = model
        .embed(
            EmbeddingRequest::single("dimension match").expect("embedding request"),
            call.clone(),
        )
        .await
        .expect("future model response");
    assert_eq!(response.embeddings[0].len(), 512);

    let mismatch = model
        .embed(
            EmbeddingRequest::single("dimension mismatch").expect("embedding request"),
            call,
        )
        .await
        .unwrap_err();
    assert_eq!(mismatch.kind(), ErrorKind::ProtocolViolation);
}

#[tokio::test]
async fn provider_limits_and_dimension_conflicts_fail_before_network_io() {
    let provider = CohereProvider::builder("test-api-key")
        .build()
        .expect("configured Cohere provider");
    let embedding = provider.embedding("embed-v4.0").expect("embedding model");
    let embedding_error = embedding
        .embed(
            EmbeddingRequest::new((0..97).map(|index| format!("input {index}")))
                .expect("embedding request"),
            CallOptions::default(),
        )
        .await
        .unwrap_err();
    assert_eq!(embedding_error.kind(), ErrorKind::LimitExceeded);
    assert!(matches!(
        embedding_error.detail(),
        Some(ErrorDetail::LimitExceeded {
            resource: ResourceKind::EmbeddingInputs,
            actual: 97,
            maximum: 96
        })
    ));

    let invalid_dimension = provider
        .embedding("private-embed-next")
        .expect("future embedding model")
        .embed(
            EmbeddingRequest::single("hello")
                .expect("embedding request")
                .with_dimensions(4096)
                .expect("non-zero dimensions"),
            CallOptions::default(),
        )
        .await
        .unwrap_err();
    assert_eq!(invalid_dimension.kind(), ErrorKind::InvalidInput);

    let conflict = embedding
        .embed(
            EmbeddingRequest::single("hello")
                .expect("embedding request")
                .with_dimensions(256)
                .expect("dimensions"),
            CallOptions::default()
                .with_provider_options_for(
                    &embedding,
                    &CohereEmbeddingOptions::new().with_output_dimension(512),
                )
                .expect("Cohere embedding call options"),
        )
        .await
        .unwrap_err();
    assert_eq!(conflict.kind(), ErrorKind::InvalidInput);

    let rerank = provider.reranker("rerank-v3.5").expect("rerank model");
    let rerank_error = rerank
        .rerank(
            RerankRequest::new(
                "query",
                (0..1001)
                    .map(|index| RerankCandidate::new(format!("candidate {index}")).unwrap())
                    .collect(),
            )
            .expect("rerank request"),
            CallOptions::default(),
        )
        .await
        .unwrap_err();
    assert_eq!(rerank_error.kind(), ErrorKind::LimitExceeded);
    assert!(matches!(
        rerank_error.detail(),
        Some(ErrorDetail::LimitExceeded {
            resource: ResourceKind::RerankCandidates,
            actual: 1001,
            maximum: 1000
        })
    ));
}

#[tokio::test]
async fn invalid_response_cardinality_and_identity_are_protocol_errors() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v2/embed"))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "embeddings": { "float": [[0.1]] },
            "meta": {}
        })))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v2/rerank"))
        .and(body_json(serde_json::json!({
            "model": "rerank-v3.5",
            "query": "identity query",
            "documents": ["sunny day at the beach", "rainy day in the city"],
            "top_n": 2
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "results": [
                { "index": 2, "relevance_score": 0.9 },
                { "index": 0, "relevance_score": 0.1 }
            ],
            "meta": {}
        })))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v2/rerank"))
        .and(body_json(serde_json::json!({
            "model": "rerank-v3.5",
            "query": "partial query",
            "documents": ["sunny day at the beach", "rainy day in the city"],
            "top_n": 2
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
            "results": [
                { "index": 1, "relevance_score": 0.9 }
            ],
            "meta": {}
        })))
        .expect(1)
        .mount(&server)
        .await;
    let provider = test_provider(&server);

    let embedding_error = provider
        .embedding("embed-v4.0")
        .expect("embedding model")
        .embed(
            EmbeddingRequest::new(["one", "two"]).expect("embedding request"),
            CallOptions::default(),
        )
        .await
        .unwrap_err();
    assert_eq!(embedding_error.kind(), ErrorKind::ProtocolViolation);

    let rerank_error = provider
        .reranker("rerank-v3.5")
        .expect("rerank model")
        .rerank(
            RerankRequest::new("identity query", candidates())
                .expect("rerank request")
                .with_top_n(2)
                .expect("top n"),
            CallOptions::default(),
        )
        .await
        .unwrap_err();
    assert_eq!(rerank_error.kind(), ErrorKind::ProtocolViolation);

    let partial_error = provider
        .reranker("rerank-v3.5")
        .expect("rerank model")
        .rerank(
            RerankRequest::new("partial query", candidates())
                .expect("rerank request")
                .with_top_n(2)
                .expect("top n"),
            CallOptions::default(),
        )
        .await
        .unwrap_err();
    assert_eq!(partial_error.kind(), ErrorKind::PartialResult);
    assert!(matches!(
        partial_error.detail(),
        Some(ErrorDetail::PartialResult {
            resource: ResourceKind::RerankCandidates,
            expected: 2,
            actual: 1
        })
    ));
}

#[tokio::test]
async fn cancellation_and_deadline_are_propagated_by_call_options() {
    let server = MockServer::start().await;
    let model = test_provider(&server)
        .embedding("embed-v4.0")
        .expect("embedding model");
    let cancellation = Cancellation::new();
    cancellation.cancel();
    let cancelled = model
        .embed(
            EmbeddingRequest::single("cancelled").expect("embedding request"),
            CallOptions::default().with_cancellation(cancellation),
        )
        .await
        .unwrap_err();
    assert_eq!(cancelled.kind(), ErrorKind::Cancelled);

    let timed_out = model
        .embed(
            EmbeddingRequest::single("timed out").expect("embedding request"),
            CallOptions::default().with_deadline(Instant::now()),
        )
        .await
        .unwrap_err();
    assert_eq!(timed_out.kind(), ErrorKind::Timeout);
}

#[tokio::test]
async fn non_idempotent_posts_are_never_replayed() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v2/embed"))
        .respond_with(ResponseTemplate::new(500).set_body_string("retry canary"))
        .expect(1)
        .mount(&server)
        .await;
    let retry_policy = RetryPolicy::new(3).expect("retry policy");
    let error = test_provider_with_retry(&server, retry_policy)
        .embedding("embed-v4.0")
        .expect("embedding model")
        .embed(
            EmbeddingRequest::single("hello").expect("embedding request"),
            CallOptions::default(),
        )
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Unavailable);
    assert!(error.is_retryable());
}

#[tokio::test]
async fn provider_errors_keep_remote_material_out_of_default_diagnostics() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v2/rerank"))
        .respond_with(
            ResponseTemplate::new(400)
                .insert_header("x-request-id", "safe-request-id")
                .insert_header("x-private-canary", "canary-header-secret")
                .set_body_string("canary-body-secret"),
        )
        .expect(1)
        .mount(&server)
        .await;
    let error = test_provider(&server)
        .reranker("rerank-v3.5")
        .expect("rerank model")
        .rerank(
            RerankRequest::new("query", candidates()).expect("rerank request"),
            CallOptions::default(),
        )
        .await
        .unwrap_err();

    let debug = format!("{error:?}");
    assert!(!debug.contains("canary-header-secret"));
    assert!(!debug.contains("canary-body-secret"));
    assert_eq!(
        error.diagnostics().and_then(|value| value.status()),
        Some(400)
    );
    assert_eq!(
        error.diagnostics().and_then(|value| value.request_id()),
        Some("safe-request-id")
    );
    let (_, sensitive_body) = error
        .sensitive_response()
        .expect("explicit sensitive response")
        .expose();
    assert_eq!(sensitive_body, b"canary-body-secret");
}

fn chat_response(body: Value) -> ResponseTemplate {
    ResponseTemplate::new(200).set_body_json(body)
}

fn chat_sse(frames: impl IntoIterator<Item = Value>) -> ResponseTemplate {
    let body: String = frames
        .into_iter()
        .map(|frame| {
            format!(
                "event: {}\ndata: {frame}\n\n",
                frame["type"].as_str().unwrap()
            )
        })
        .collect();
    ResponseTemplate::new(200).set_body_raw(body, "text/event-stream")
}

#[tokio::test]
async fn native_chat_preserves_open_models_thinking_and_structured_output() {
    let server = MockServer::start().await;
    let schema =
        json!({"type":"object", "properties":{"ok":{"type":"boolean"}}, "required":["ok"]});
    Mock::given(method("POST"))
        .and(path("/v2/chat"))
        .and(header("authorization", "Bearer test-api-key"))
        .and(header("accept", "application/json"))
        .and(body_json(json!({
            "model":"future-command", "stream":false,
            "messages":[
                {"role":"system", "content":[{"type":"text", "text":"Return JSON"}]},
                {"role":"user", "content":[{"type":"text", "text":"Check this"}]}
            ],
            "response_format":{"type":"json_object", "json_schema":schema},
            "thinking":{"type":"enabled", "token_budget":128}, "safety_mode":"STRICT",
            "temperature":0.25, "p":0.75, "k":25, "max_tokens":256,
            "stop_sequences":["END"], "seed":42, "frequency_penalty":0.5, "presence_penalty":0.25
        })))
        .respond_with(chat_response(json!({
            "id":"resp-structured", "finish_reason":"STOP_SEQUENCE",
            "message":{"role":"assistant", "content":[
                {"type":"thinking", "thinking":"consider the schema"},
                {"type":"text", "text":"{\"ok\":true}"}
            ]},
            "usage":{"tokens":{"input_tokens":0.0}, "billed_units":{"output_tokens":1}}
        })))
        .expect(1)
        .mount(&server)
        .await;

    let provider = test_provider(&server);
    let direct = provider.language("future-command").unwrap();
    let model = provider
        .registration()
        .language_model(direct.model_id().clone())
        .unwrap();
    assert_eq!(model.descriptor(), direct.descriptor());
    let options = CohereChatOptions::new()
        .with_thinking(CohereThinking::Enabled {
            token_budget: Some(128),
        })
        .with_safety_mode(CohereSafetyMode::Strict)
        .with_frequency_penalty(0.5)
        .with_presence_penalty(0.25)
        .with_k(25);
    let call = CallOptions::default()
        .with_provider_options_for(&direct, &options)
        .unwrap();
    let request = LanguageRequest::new(vec![Message::user("Check this")])
        .with_system("Return JSON")
        .with_structured_output(StructuredOutputSpec {
            name: "test".to_owned(),
            description: None,
            schema,
            strict: true,
        })
        .with_reasoning(ReasoningEffort::High)
        .with_temperature(0.25)
        .with_top_p(0.75)
        .with_max_output_tokens(256)
        .with_stop_sequences(["END"])
        .with_seed(42);
    let response = model.generate(request, call).await.unwrap();

    assert_eq!(response.id(), Some("resp-structured"));
    assert_eq!(response.model(), Some(direct.model_id()));
    assert_eq!(
        response.termination(),
        &LanguageTermination::Completed(LanguageCompletionReason::Stop)
    );
    assert_eq!(response.output_text().as_deref(), Some(r#"{"ok":true}"#));
    assert!(
        matches!(&response.content()[0], ContentPart::Reasoning { text } if text == "consider the schema")
    );
    assert_eq!(response.usage().input_tokens, UsageValue::Known(0));
    assert_eq!(response.usage().output_tokens, UsageValue::Unknown);
    assert_eq!(response.usage().total_tokens, UsageValue::Unknown);
}

#[tokio::test]
async fn native_chat_encodes_tools_and_suppresses_declarations_on_replay() {
    let server = MockServer::start().await;
    let schema =
        json!({"type":"object", "properties":{"city":{"type":"string"}}, "required":["city"]});
    let call_json = json!({"id":"call-weather", "type":"function", "function":{"name":"weather", "arguments":"{\"city\":\"Paris\"}"}});
    Mock::given(method("POST"))
        .and(path("/v2/chat"))
        .and(body_json(json!({
            "model":"future-command", "stream":false,
            "messages":[{"role":"user", "content":[{"type":"text", "text":"Weather?"}]}],
            "tool_choice":"REQUIRED", "strict_tools":true,
            "tools":[{"type":"function", "function":{"name":"weather", "parameters":schema}}]
        })))
        .respond_with(chat_response(json!({
            "id":"resp-tool", "finish_reason":"TOOL_CALL",
            "message":{"role":"assistant", "tool_plan":"Check the weather", "tool_calls":[call_json]}
        })))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v2/chat"))
        .and(body_json(json!({
            "model":"future-command", "stream":false,
            "messages":[
                {"role":"user", "content":[{"type":"text", "text":"Weather?"}]},
                {"role":"assistant", "tool_plan":"Check the weather", "tool_calls":[call_json]},
                {"role":"tool", "tool_call_id":"call-weather", "content":"{\"forecast\":\"sunny\"}"}
            ],
            "thinking":{"type":"disabled"}, "documents":[{"id":"doc-1", "data":{"title":"Forecast"}}]
        })))
        .respond_with(chat_response(json!({
            "id":"resp-text", "finish_reason":"COMPLETE", "message":{"role":"assistant",
                "content":[{"type":"text", "text":"Sunny"}], "citations":[{"start":0, "end":5,
                    "text":"Sunny", "sources":[{"type":"document", "id":"doc-1", "document":{"title":"Forecast"}}]}]}
        })))
        .expect(1)
        .mount(&server)
        .await;

    let model = test_provider(&server).language("future-command").unwrap();
    assert!(model.supports_tool_suppression());
    let options = CohereChatOptions::new().with_strict_tools(true);
    let call = CallOptions::default()
        .with_provider_options_for(&model, &options)
        .unwrap();
    let mut request = LanguageRequest::new(vec![Message::user("Weather?")])
        .with_tools([ToolSpec::new("weather", None, schema).unwrap()])
        .with_tool_choice(ToolChoice::Required);
    let response = model.generate(request.clone(), call).await.unwrap();
    assert_eq!(
        response.termination(),
        &LanguageTermination::Completed(LanguageCompletionReason::ToolCalls)
    );
    let [ContentPart::ToolCall(tool)] = response.content() else {
        panic!("expected one tool call")
    };
    assert_eq!(tool.arguments(), &json!({"city":"Paris"}));
    let plan = CohereToolPlan::from_response(&response).unwrap();
    assert!(!format!("{plan:?}").contains("Check the weather"));
    request.messages.push(
        Message::assistant_parts([ContentPart::ToolCall(tool.clone())])
            .unwrap()
            .with_provider_annotation(&plan)
            .unwrap(),
    );
    request.messages.push(Message::tool_result(ToolResult {
        call_id: tool.id().to_owned(),
        name: tool.name().to_owned(),
        outcome: ToolOutcome::Success {
            value: json!({"forecast":"sunny"}),
        },
    }));
    let documents = vec![CohereDocument::Data {
        id: Some("doc-1".to_owned()),
        data: [("title".to_owned(), json!("Forecast"))].into(),
    }];
    let options = options.with_documents(documents);
    assert!(!format!("{options:?}").contains("Forecast"));
    let call = CallOptions::default()
        .with_tools_disabled(true)
        .with_provider_options_for(&model, &options)
        .unwrap();
    let response = model
        .generate(request.with_reasoning(ReasoningEffort::None), call)
        .await
        .unwrap();
    assert_eq!(response.output_text().as_deref(), Some("Sunny"));
    assert!(
        response
            .content()
            .iter()
            .any(|part| matches!(part, ContentPart::Citation(citation)
        if citation.source_id == "doc-1" && citation.title.as_deref() == Some("Forecast")
        && citation.start == Some(0) && citation.end == Some(5)))
    );
}

#[tokio::test]
async fn chat_logprobs_reach_both_wire_modes_and_keep_only_documented_metadata() {
    let server = MockServer::start().await;
    let first = json!({"text": "hello", "token_ids": [31], "logprobs": [-0.25]});
    let second = json!({"text": "!", "token_ids": [32], "logprobs": [-0.5]});
    let mut wire_first = first.clone();
    wire_first["unknown"] = json!({"authorization": "private fixture"});
    let body = |stream| {
        json!({"model": "future-command", "stream": stream, "logprobs": true,
        "messages": [{"role": "user", "content": [{"type": "text", "text": "hello"}]}]})
    };
    Mock::given(method("POST"))
        .and(path("/v2/chat"))
        .and(body_json(body(false)))
        .respond_with(chat_response(
            json!({"id": "resp-sync", "finish_reason": "COMPLETE",
                "message": {"role": "assistant", "content": [{"type": "text", "text": "hello!"}]},
                "logprobs": [wire_first, second]
            }),
        ))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST")).and(path("/v2/chat")).and(body_json(body(true)))
        .respond_with(chat_sse([
            json!({"type": "message-start", "id": "resp-sse"}),
            json!({"type": "content-start", "index": 0, "delta": {"message": {"content": {"type": "text"}}}}),
            json!({"type": "content-delta", "index": 0, "logprobs": wire_first,
                "delta": {"message": {"content": {"text": "hello"}}}}),
            json!({"type": "content-delta", "index": 0, "logprobs": second,
                "delta": {"message": {"content": {"text": "!"}}}}),
            json!({"type": "content-end", "index": 0}),
            json!({"type": "message-end", "delta": {"finish_reason": "COMPLETE"}}),
        ])).expect(1).mount(&server).await;
    let model = test_provider(&server).language("future-command").unwrap();
    let call = CallOptions::default()
        .with_provider_options_for(&model, &CohereChatOptions::new().with_logprobs(true))
        .unwrap();
    let request = LanguageRequest::new(vec![Message::user("hello")]);
    let direct = model.generate(request.clone(), call.clone()).await.unwrap();
    let stream = model
        .stream(request, call)
        .await
        .unwrap()
        .collect::<Vec<_>>()
        .await;
    let Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response })) = stream.last()
    else {
        panic!("expected successful Cohere stream");
    };
    for response in [&direct, response.as_ref()] {
        assert_eq!(
            response.provider_metadata()["cohere"]["logprobs"],
            json!([first, second])
        );
    }
}

#[tokio::test]
async fn native_chat_sse_decodes_blocks_and_settles_once() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v2/chat"))
        .and(header("accept", "text/event-stream"))
        .and(body_json(json!({"model":"future-command", "stream":true,
            "messages":[{"role":"user", "content":[{"type":"text", "text":"hello"}]}]})))
        .respond_with(chat_sse([
            json!({"type":"message-start","id":"resp-stream","delta":{"message":{"role":"assistant"}}}),
            json!({"type":"content-start","index":0,"delta":{"message":{"content":{"type":"thinking"}}}}),
            json!({"type":"content-delta","index":0,"delta":{"message":{"content":{"thinking":"compare"}}}}),
            json!({"type":"content-end","index":0}),
            json!({"type":"content-start","index":1,"delta":{"message":{"content":{"type":"text","text":"Hello"}}}}),
            json!({"type":"content-delta","index":1,"delta":{"message":{"content":{"text":"!"}}}}),
            json!({"type":"content-end","index":1}),
            json!({"type":"tool-plan-delta","delta":{"message":{"tool_plan":"look up"}}}),
            json!({"type":"tool-call-start","index":0,"delta":{"message":{"tool_calls":{
                "id":"call-1","type":"function","function":{"name":"lookup","arguments":"{"}}}}}),
            json!({"type":"tool-call-delta","index":0,"delta":{"message":{"tool_calls":{
                "function":{"arguments":"\"key\":1}"}}}}}),
            json!({"type":"tool-call-end","index":0}),
            json!({"type":"citation-start","index":0,"delta":{"message":{"citations":{
                "start":0,"end":5,"text":"Hello","sources":[{"type":"document","id":"doc-1"}]}}}}),
            json!({"type":"citation-end","index":0}),
            json!({"type":"message-end","delta":{"finish_reason":"TOOL_CALL","usage":{"tokens":{
                "input_tokens":9,"output_tokens":3}}}}),
            json!({"type":"message-end","delta":{"finish_reason":"ERROR"}}),
        ]))
        .expect(1)
        .mount(&server)
        .await;
    let model = test_provider(&server).language("future-command").unwrap();
    let events = model
        .stream(
            LanguageRequest::new(vec![Message::user("hello")]),
            CallOptions::default(),
        )
        .await
        .unwrap()
        .collect::<Vec<_>>()
        .await;
    assert_eq!(
        events
            .iter()
            .filter(|event| event.terminal().is_some())
            .count(),
        1
    );
    assert!(
        matches!(&events[0], LanguageStreamEvent::Started { id:Some(id), .. } if id == "resp-stream")
    );
    assert!(events.iter().any(|event| matches!(event,
        LanguageStreamEvent::ReasoningDelta { id, delta } if id == "content-0" && delta == "compare")));
    assert!(events.iter().any(|event| matches!(event,
        LanguageStreamEvent::ReasoningEnd { id } if id == "tool-plan")));
    assert!(events.iter().any(|event| matches!(event,
        LanguageStreamEvent::ToolCall(call) if call.arguments() == &json!({"key":1}))));
    assert!(events.iter().any(|event| matches!(event,
        LanguageStreamEvent::Citation(citation) if citation.source_id == "doc-1")));
    assert!(events.iter().any(|event| matches!(event,
        LanguageStreamEvent::Usage(update) if update.usage().total_tokens == UsageValue::Known(12))));
    let Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response })) = events.last()
    else {
        panic!("expected a completed stream")
    };
    assert_eq!(response.output_text().as_deref(), Some("Hello!"));
    assert_eq!(
        CohereToolPlan::from_response(response).unwrap().tool_plan,
        "look up"
    );
    assert_eq!(response.usage().output_tokens, UsageValue::Known(3));
}

#[tokio::test]
async fn native_chat_sse_eof_and_provider_error_retain_partial_output() {
    let server = MockServer::start().await;
    let model = test_provider(&server).language("future-command").unwrap();
    for (end, kind) in [
        (None, ErrorKind::UnexpectedEof),
        (Some("ERROR"), ErrorKind::Provider),
    ] {
        let mut frames = vec![
            json!({"type":"message-start","id":"resp-failed"}),
            json!({"type":"content-start","delta":{"message":{"content":{"type":"text"}}}}),
            json!({"type":"content-delta","delta":{"message":{"content":{"text":"partial"}}}}),
        ];
        if let Some(reason) = end {
            frames.push(json!({"type":"message-end","delta":{"finish_reason":reason}}));
        }
        Mock::given(method("POST"))
            .and(path("/v2/chat"))
            .respond_with(chat_sse(frames))
            .expect(1)
            .mount(&server)
            .await;
        let stream = model
            .stream(
                LanguageRequest::new(vec![Message::user("hello")]),
                CallOptions::default(),
            )
            .await
            .unwrap();
        let events = stream.collect::<Vec<_>>().await;
        assert_eq!(
            events
                .iter()
                .filter(|event| event.terminal().is_some())
                .count(),
            1
        );
        let Some(LanguageStreamEvent::Terminal(StreamTerminal::Failed { error, partial })) =
            events.last()
        else {
            panic!("expected a failed stream")
        };
        assert_eq!(error.kind(), kind);
        assert_eq!(error.context().operation, Some(ModelOperation::Stream));
        assert_eq!(
            partial.as_ref().unwrap().output_text().as_deref(),
            Some("partial")
        );
        server.verify().await;
        server.reset().await;
    }
}

#[tokio::test]
async fn native_chat_sse_rejects_a_message_end_without_a_frame_delimiter() {
    let server = MockServer::start().await;
    let model = test_provider(&server).language("future-command").unwrap();
    let body = concat!(
        "data: {\"type\":\"message-start\"}\n\n",
        "data: {\"type\":\"message-end\",\"delta\":{\"finish_reason\":\"COMPLETE\"}}\n",
    );
    Mock::given(method("POST"))
        .and(path("/v2/chat"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(body, "text/event-stream"))
        .expect(1)
        .mount(&server)
        .await;

    let events = model
        .stream(
            LanguageRequest::new(vec![Message::user("hello")]),
            CallOptions::default(),
        )
        .await
        .unwrap()
        .collect::<Vec<_>>()
        .await;
    let [
        LanguageStreamEvent::Started { .. },
        LanguageStreamEvent::Terminal(StreamTerminal::Failed { error, .. }),
    ] = events.as_slice()
    else {
        panic!("expected one failed terminal after message-start: {events:?}");
    };
    assert_eq!(error.kind(), ErrorKind::Protocol);
    assert_eq!(error.context().operation, Some(ModelOperation::Stream));
    assert_eq!(
        error
            .sensitive_source()
            .and_then(|source| source.expose().downcast_ref()),
        Some(&siumai_transport::framing::SseFrameError::UnexpectedEof),
    );
}

#[tokio::test]
async fn native_chat_replays_cited_assistant_text_on_the_next_turn() {
    use siumai_core::MessageRole;

    let server = MockServer::start().await;
    let model = test_provider(&server).language("future-command").unwrap();
    Mock::given(method("POST"))
        .and(path("/v2/chat"))
        .respond_with(chat_response(json!({
            "id":"cited", "finish_reason":"COMPLETE", "message":{"role":"assistant",
                "content":[{"type":"text","text":"Sunny"}],
                "citations":[{"text":"Sunny","sources":[{"id":"doc-1"}]}]}
        })))
        .expect(1)
        .mount(&server)
        .await;
    let prompt = Message::user("Weather?");
    let response = model
        .generate(
            LanguageRequest::new(vec![prompt.clone()]),
            CallOptions::default(),
        )
        .await
        .unwrap();
    assert!(matches!(&response.content()[1], ContentPart::Citation(_)));
    let history = Message::new(
        MessageRole::Assistant,
        response
            .content()
            .iter()
            .cloned()
            .map(siumai_core::MessagePart::new),
    );
    server.verify().await;
    server.reset().await;
    Mock::given(method("POST"))
        .and(path("/v2/chat"))
        .and(body_json(
            json!({"model":"future-command","stream":false,"messages":[
                {"role":"user","content":[{"type":"text","text":"Weather?"}]},
                {"role":"assistant","content":[{"type":"text","text":"Sunny"}]},
                {"role":"user","content":[{"type":"text","text":"And tomorrow?"}]}
            ]}),
        ))
        .respond_with(chat_response(
            json!({"id":"second","finish_reason":"COMPLETE",
            "message":{"role":"assistant","content":[{"type":"text","text":"Cloudy"}]}}),
        ))
        .expect(1)
        .mount(&server)
        .await;
    let replay = LanguageRequest::new(vec![prompt, history, Message::user("And tomorrow?")]);
    assert_eq!(
        model
            .generate(replay, CallOptions::default())
            .await
            .unwrap()
            .output_text()
            .as_deref(),
        Some("Cloudy")
    );
}

#[test]
fn historical_hosted_tool_activity_cannot_be_replayed_as_a_function() {
    use siumai_core::{ExecutionOwner, ProviderId};

    let owner = ExecutionOwner::Provider {
        provider: ProviderId::new("cohere").unwrap(),
    };
    let result = super::chat_wire::validate_historical_tool_owner(&owner);
    assert_eq!(result.unwrap_err().kind(), ErrorKind::Unsupported);
    assert!(super::chat_wire::validate_historical_tool_owner(&ExecutionOwner::Local).is_ok());
}

#[tokio::test]
async fn native_chat_citations_bound_fanout_and_carry_shared_text_once() {
    let server = MockServer::start().await;
    let model = test_provider(&server).language("future-command").unwrap();
    let request = LanguageRequest::new(vec![Message::user("hello")]);
    let shared = "shared ".repeat(1024);
    let large_title = "x".repeat(600_000);
    for (sources, limited) in [
        (
            vec![json!({"id":"a"}), json!({"id":"b"}), json!({"id":"c"})],
            false,
        ),
        (vec![json!({"id":"doc"}); 257], true),
        (
            vec![json!({"id":"doc","document":{"title":large_title}})],
            true,
        ),
    ] {
        let citation = json!({"text":shared,"sources":sources});
        Mock::given(method("POST"))
            .and(path("/v2/chat"))
            .and(header("accept", "application/json"))
            .respond_with(chat_response(
                json!({"id":"cited","finish_reason":"COMPLETE",
                "message":{"role":"assistant","citations":[citation]}}),
            ))
            .expect(1)
            .mount(&server)
            .await;
        Mock::given(method("POST"))
            .and(path("/v2/chat"))
            .and(header("accept", "text/event-stream"))
            .respond_with(chat_sse([
                json!({"type":"message-start","id":"cited"}),
                json!({"type":"citation-start","delta":{"message":{"citations":citation}}}),
                json!({"type":"citation-end"}),
                json!({"type":"message-end","delta":{"finish_reason":"COMPLETE"}}),
            ]))
            .expect(1)
            .mount(&server)
            .await;
        let sync = model
            .generate(request.clone(), CallOptions::default())
            .await;
        let events = model
            .stream(request.clone(), CallOptions::default())
            .await
            .unwrap()
            .collect::<Vec<_>>()
            .await;
        assert_eq!(
            events
                .iter()
                .filter(|event| event.terminal().is_some())
                .count(),
            1
        );
        if limited {
            let error: siumai_core::Error = sync.unwrap_err();
            assert_eq!(error.kind(), ErrorKind::ResponseLimit);
            assert!(
                matches!(events.last(), Some(LanguageStreamEvent::Terminal(StreamTerminal::Failed { error, .. })) if error.kind() == ErrorKind::ResponseLimit)
            );
        } else {
            let assert_citations = |content: &[ContentPart]| {
                let [
                    ContentPart::Citation(first),
                    ContentPart::Citation(second),
                    ContentPart::Citation(third),
                ] = content
                else {
                    panic!("expected three citations")
                };
                assert_eq!(
                    first.provider["cohere"]["text"].as_str(),
                    Some(shared.as_str())
                );
                assert!(second.provider["cohere"]["text"].is_null());
                assert!(third.provider["cohere"]["text"].is_null());
            };
            assert_citations(sync.unwrap().content());
            let Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response })) =
                events.last()
            else {
                panic!("expected a completed stream")
            };
            assert_citations(response.content());
        }
        server.verify().await;
        server.reset().await;
    }
}

#[tokio::test]
async fn native_chat_limits_tool_plans_in_sync_stream_and_history() {
    use siumai_core::{MessageAnnotationTarget, ToolCall, TypedProviderAnnotation};

    // Exercise replay-time validation on an annotation written by an older caller.
    #[derive(serde::Serialize)]
    struct LegacyPlan {
        tool_plan: String,
    }
    impl TypedProviderAnnotation for LegacyPlan {
        type Target = MessageAnnotationTarget;
        const NAMESPACE: &'static str = "cohere";
        const API_MODE: Option<&'static str> = Some(super::profile::CHAT_API_MODE_ID);
    }

    let server = MockServer::start().await;
    let model = test_provider(&server).language("future-command").unwrap();
    let limit = super::chat_limits::MAX_TOOL_PLAN_BYTES;
    let long = "x".repeat(limit + 1);
    let history = Message::assistant_parts([ContentPart::ToolCall(
        ToolCall::local("call-1", "lookup", json!({})).unwrap(),
    )])
    .unwrap();
    assert!(
        history
            .clone()
            .with_provider_annotation(&CohereToolPlan::new(long.clone()))
            .is_err()
    );
    for assistant in [
        history
            .with_provider_annotation(&LegacyPlan {
                tool_plan: long.clone(),
            })
            .unwrap(),
        Message::assistant("text")
            .with_provider_annotation(&CohereToolPlan::new("orphan"))
            .unwrap(),
    ] {
        let error: siumai_core::Error = model
            .generate(
                LanguageRequest::new(vec![Message::user("hello"), assistant]),
                CallOptions::default(),
            )
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
    }
    assert!(server.received_requests().await.unwrap().is_empty());
    Mock::given(method("POST"))
        .and(path("/v2/chat"))
        .and(header("accept", "application/json"))
        .respond_with(chat_response(
            json!({"id":"oversized","finish_reason":"COMPLETE",
            "message":{"role":"assistant","tool_plan":long}}),
        ))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v2/chat"))
        .and(header("accept", "text/event-stream"))
        .respond_with(chat_sse([
            json!({"type":"message-start"}),
            json!({"type":"tool-plan-delta","delta":{"message":{"tool_plan":"x".repeat(limit)}}}),
            json!({"type":"tool-plan-delta","delta":{"message":{"tool_plan":"y"}}}),
            json!({"type":"message-end","delta":{"finish_reason":"COMPLETE"}}),
        ]))
        .expect(1)
        .mount(&server)
        .await;
    let request = LanguageRequest::new(vec![Message::user("hello")]);
    let error: siumai_core::Error = model
        .generate(request.clone(), CallOptions::default())
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::ResponseLimit);
    let events = model
        .stream(request, CallOptions::default())
        .await
        .unwrap()
        .collect::<Vec<_>>()
        .await;
    assert!(
        matches!(events.last(), Some(LanguageStreamEvent::Terminal(StreamTerminal::Failed { error, .. })) if error.kind() == ErrorKind::ResponseLimit)
    );
    let deltas = events
        .iter()
        .filter_map(|event| match event {
            LanguageStreamEvent::ReasoningDelta { delta, .. } => Some(delta.len()),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(deltas, [limit]);
}

#[test]
fn strict_tools_count_nested_schema_fields_across_the_request() {
    let schema = |count, nested| {
        let fields: serde_json::Map<_, _> = (0..count)
            .map(|i| (format!("field{i}"), json!({"type":"string"})))
            .collect();
        if nested {
            json!({"type":"object","required":["rows"],"properties":{"rows":{
                "type":"array","items":{"type":"object","properties":fields}
            }}})
        } else {
            json!({"type":"object","required":["field0"],"properties":fields})
        }
    };
    for (tools, allowed) in [
        (
            vec![ToolSpec::new("one", None, schema(199, true)).unwrap()],
            true,
        ),
        (
            vec![ToolSpec::new("one", None, schema(200, true)).unwrap()],
            false,
        ),
        (
            vec![
                ToolSpec::new("one", None, schema(99, true)).unwrap(),
                ToolSpec::new("two", None, schema(101, false)).unwrap(),
            ],
            false,
        ),
    ] {
        let request = LanguageRequest::new(vec![Message::user("hello")]).with_tools(tools);
        let result = super::chat_wire::encode_request(
            &ModelId::new("future-command").unwrap(),
            request,
            CohereChatOptions::new().with_strict_tools(true),
            false,
            false,
        );
        if allowed {
            assert!(result.is_ok());
        } else {
            assert!(result.unwrap_err().message().contains("200 fields"));
        }
    }
    let mut nested = json!({"type":"string"});
    for _ in 0..=super::chat_limits::MAX_SCHEMA_DEPTH {
        nested = json!({"type":"array","items":nested});
    }
    let schema = json!({"type":"object","required":["value"],"properties":{"value":nested}});
    let request = LanguageRequest::new(vec![Message::user("hello")])
        .with_tools([ToolSpec::new("deep", None, schema).unwrap()]);
    let result = super::chat_wire::encode_request(
        &ModelId::new("future-command").unwrap(),
        request,
        CohereChatOptions::new().with_strict_tools(true),
        false,
        false,
    );
    assert!(result.unwrap_err().message().contains("nesting"));
}

#[tokio::test]
async fn native_chat_bounds_portable_and_typed_output_schemas_before_encoding() {
    use super::provider_options::CohereResponseFormat;

    let server = MockServer::start().await;
    let model = test_provider(&server).language("future-command").unwrap();
    let mut nested = json!(true);
    for _ in 0..=super::chat_limits::MAX_SCHEMA_DEPTH {
        nested = json!([nested]);
    }
    for schema in [
        json!({"type":"object","description":"\"".repeat(31 * 1024)}),
        json!({"type":"object","allOf":nested}),
    ] {
        let typed =
            CohereChatOptions::new().with_response_format(CohereResponseFormat::JsonObject {
                json_schema: Some(schema.clone()),
            });
        assert!(
            matches!(CallOptions::default().with_provider_options_for(&model, &typed),
            Err(siumai_core::ProviderOptionError::Rejected { path, .. }) if path == "responseFormat.json_schema")
        );
        let request = LanguageRequest::new(vec![Message::user("hello")]).with_structured_output(
            StructuredOutputSpec {
                name: "result".to_owned(),
                description: None,
                schema,
                strict: true,
            },
        );
        let error: siumai_core::Error = model
            .generate(request, CallOptions::default())
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
    }
    assert!(server.received_requests().await.unwrap().is_empty());
}

#[tokio::test]
async fn chat_encodes_image_bytes_tool_parts_generation_controls_and_typed_citation_priority() {
    use siumai_core::{MediaPart, MessagePart, ToolCall, ToolResultPart};

    use crate::provider_options::{CohereCitationMode, CohereCitationOptions};

    let server = MockServer::start().await;
    let model = test_provider(&server)
        .language("command-a-03-2025")
        .unwrap();

    Mock::given(method("POST"))
        .and(path("/v2/chat"))
        .and(body_json(json!({
            "model": "command-a-03-2025",
            "stream": false,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "describe"},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AQID"}}
                    ]
                },
                {
                    "role": "assistant",
                    "tool_calls": [{
                        "id": "call-1",
                        "type": "function",
                        "function": {"name": "inspect", "arguments": "{}"}
                    }]
                },
                {
                    "role": "tool",
                    "tool_call_id": "call-1",
                    "content": [
                        {"type": "text", "text": "found"},
                        {"type": "document", "document": {"data": {"ok": true}}},
                        {"type": "text", "text": "42"},
                        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,BAU="}}
                    ]
                }
            ],
            "k": 40,
            "frequency_penalty": 0.4,
            "presence_penalty": 0.6,
            "citation_options": {"mode": "ACCURATE"},
            "priority": 10
        })))
        .respond_with(chat_response(json!({
            "id": "resp-null-args",
            "finish_reason": "FUTURE_VENDOR_STOP",
            "message": {
                "role": "assistant",
                "content": [{"type": "text", "text": "ok"}],
                "tool_calls": [
                    {"id": "call-empty", "type": "function", "function": {"name": "ping", "arguments": ""}},
                    {"id": "call-null", "type": "function", "function": {"name": "pong", "arguments": "null"}},
                    {"id": "call-absent", "type": "function", "function": {"name": "noop"}}
                ]
            }
        })))
        .expect(1)
        .mount(&server)
        .await;

    let options = CohereChatOptions::new()
        .with_citation_options(CohereCitationOptions::new(CohereCitationMode::Accurate))
        .with_priority(10);
    let call = CallOptions::default()
        .with_provider_options_for(&model, &options)
        .unwrap();
    let request = LanguageRequest::new(vec![
        Message::user_parts([
            MessagePart::text("describe"),
            MessagePart::image_bytes("image/png", vec![1_u8, 2, 3]),
        ])
        .unwrap(),
        Message::assistant_parts([ContentPart::ToolCall(
            ToolCall::local("call-1", "inspect", json!({})).unwrap(),
        )])
        .unwrap(),
        Message::tool_result(ToolResult {
            call_id: "call-1".to_owned(),
            name: "inspect".to_owned(),
            outcome: ToolOutcome::parts(vec![
                ToolResultPart::text("found"),
                ToolResultPart::json(json!({"ok": true})),
                ToolResultPart::json(json!(42)),
                ToolResultPart::media(MediaPart::bytes("image/jpeg", vec![4_u8, 5])),
            ]),
        }),
    ])
    .with_top_k(40)
    .with_frequency_penalty(0.4)
    .with_presence_penalty(0.6);

    let response = model.generate(request, call).await.unwrap();
    assert_eq!(
        response.termination(),
        &LanguageTermination::Completed(LanguageCompletionReason::Other(
            "FUTURE_VENDOR_STOP".to_owned()
        ))
    );
    let calls: Vec<_> = response.tool_calls().collect();
    assert_eq!(calls.len(), 3);
    for call in calls {
        assert_eq!(call.arguments(), &json!({}));
    }

    // Stream also normalizes "null" tool arguments and preserves unknown finish_reason
    Mock::given(method("POST"))
        .and(path("/v2/chat"))
        .respond_with(chat_sse([
            json!({"type": "message-start", "id": "resp-stream-other"}),
            json!({"type": "tool-call-start", "index": 0, "delta": {"message": {"tool_calls": {
                "id": "call-s1", "type": "function", "function": {"name": "ping", "arguments": "null"}
            }}}}),
            json!({"type": "tool-call-end", "index": 0}),
            json!({"type": "message-end", "delta": {"finish_reason": "CUSTOM_DONE"}}),
        ]))
        .expect(1)
        .mount(&server)
        .await;
    let events = model
        .stream(
            LanguageRequest::new(vec![Message::user("hi")]),
            CallOptions::default(),
        )
        .await
        .unwrap()
        .collect::<Vec<_>>()
        .await;
    let Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response })) = events.last()
    else {
        panic!("expected completed stream: {events:?}");
    };
    assert_eq!(
        response.termination(),
        &LanguageTermination::Completed(LanguageCompletionReason::Other("CUSTOM_DONE".to_owned()))
    );
    assert_eq!(
        response.tool_calls().next().unwrap().arguments(),
        &json!({})
    );

    // Range & conflict validation on portable controls and priority
    for mode in [
        CohereCitationMode::Enabled,
        CohereCitationMode::Disabled,
        CohereCitationMode::Fast,
        CohereCitationMode::Accurate,
        CohereCitationMode::Off,
    ] {
        assert!(
            CallOptions::default()
                .with_provider_options_for(
                    &model,
                    &CohereChatOptions::new().with_citation_mode(mode)
                )
                .is_ok()
        );
    }
    assert!(
        CallOptions::default()
            .with_provider_options_for(&model, &CohereChatOptions::new().with_priority(999))
            .is_ok()
    );
    assert!(
        CallOptions::default()
            .with_provider_options_for(&model, &CohereChatOptions::new().with_priority(1000))
            .is_err()
    );
    for invalid_req in [
        LanguageRequest::new(vec![Message::user("hi")]).with_top_k(501),
        LanguageRequest::new(vec![Message::user("hi")]).with_frequency_penalty(-0.1),
        LanguageRequest::new(vec![Message::user("hi")]).with_presence_penalty(1.2),
    ] {
        assert_eq!(
            model
                .generate(invalid_req, CallOptions::default())
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
    }
}
