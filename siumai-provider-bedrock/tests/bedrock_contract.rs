#![deny(unsafe_code)]

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use async_trait::async_trait;
use serde_json::json;
use siumai_core::{
    CallOptions, EmbeddingModel, EmbeddingRequest, Error, ErrorKind, LanguageModel,
    LanguageRequest, Message, Model, ModelFamily, ModelId, ModelLifecycle, ModelOperation,
    Provider, ReplayDomain, ReplayDomainId,
};
use siumai_provider_bedrock::{
    AuthRefresh, BedrockConfigError, BedrockCredential, BedrockCredentialSource, BedrockProvider,
    BedrockProviderBuilder, BedrockSigV4Credentials, CredentialRevision, models,
};
use siumai_transport::{EndpointConfig, ProviderHttpTransportSettings};
use wiremock::{
    Mock, MockServer, ResponseTemplate,
    matchers::{body_json, header, method, path},
};

#[path = "bedrock_contract/converse.rs"]
mod converse;
#[path = "bedrock_contract/eventstream.rs"]
mod eventstream;
#[path = "bedrock_contract/invoke.rs"]
mod invoke;
#[path = "bedrock_contract/rerank.rs"]
mod rerank;

const PNG: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVQIHWP4z8DwHwAFgAI/ScLttAAAAABJRU5ErkJggg==";

fn custom_builder(server: &MockServer, replay: &str) -> BedrockProviderBuilder {
    BedrockProvider::builder()
        .with_region("us-east-1")
        .with_endpoint(EndpointConfig::local_explicit(server.uri()).unwrap())
        .with_replay_domain(ReplayDomain::custom(ReplayDomainId::new(replay).unwrap()))
        .with_http_transport_settings(ProviderHttpTransportSettings::strict_direct())
}

fn custom_provider(server: &MockServer) -> BedrockProvider {
    custom_builder(server, "fixture-gateway")
        .with_credential(BedrockCredential::unauthenticated())
        .build()
        .unwrap()
}

fn prompt() -> LanguageRequest {
    LanguageRequest::new(vec![Message::user("fixture prompt")])
}

#[test]
fn official_endpoints_validate_regions_and_publish_family_identity() {
    for (region, suffix) in [
        ("us-east-1", "amazonaws.com"),
        ("eu-west-1", "amazonaws.com"),
        ("ap-northeast-1", "amazonaws.com"),
        ("us-gov-west-1", "amazonaws.com"),
        ("cn-north-1", "amazonaws.com.cn"),
        ("eusc-de-east-1", "amazonaws.eu"),
    ] {
        let provider = BedrockProvider::builder()
            .with_region(region)
            .with_credential(BedrockCredential::api_key("fixture-bearer"))
            .build()
            .unwrap();
        assert_eq!(
            provider.endpoint().audience().host(),
            format!("bedrock-runtime.{region}.{suffix}")
        );
        assert_eq!(provider.provider_id().as_str(), "amazon-bedrock");
        assert_eq!(provider.profile().verified_claims().unwrap().len(), 2);
        let language = provider
            .language("arn:aws:bedrock:eu-west-1:123456789012:inference-profile/vendor.future-v2:0")
            .unwrap();
        let embedding = provider.clone().embedding("future.embed-v2").unwrap();
        assert_eq!(language.descriptor().platform(), Some("aws"));
        assert_eq!(language.descriptor().protocol(), Some("bedrock-converse"));
        assert_eq!(language.descriptor().api_mode(), Some("converse"));
        assert_eq!(embedding.descriptor().protocol(), Some("bedrock-invoke"));
        assert_eq!(embedding.descriptor().api_mode(), Some("invoke"));
        assert_eq!(embedding.family(), ModelFamily::Embedding);
        assert_eq!(
            language.descriptor().instance_id(),
            embedding.descriptor().instance_id()
        );
        let registration = provider.registration().unwrap();
        assert!(registration.supports_family(ModelFamily::Language));
        assert!(registration.supports_family(ModelFamily::Embedding));
        assert!(!registration.supports_family(ModelFamily::Image));
        assert!(!registration.supports_family(ModelFamily::ImageEdit));
    }
    for invalid in [
        "",
        " ",
        "US-east-1",
        "us-east-1 ",
        "us/east-1",
        "us\\east-1",
        "us.east-1",
        "us-east-1#x",
        "us-east-1\r\n",
        "us--east-1",
        "us-east-01",
        "localhost",
    ] {
        let result = BedrockProvider::builder()
            .with_region(invalid)
            .with_credential(BedrockCredential::api_key("fixture-key"))
            .build();
        assert!(matches!(result, Err(BedrockConfigError::InvalidRegion)));
    }
}

#[test]
fn official_catalog_dates_claude_language_advisories() {
    let provider = BedrockProvider::builder()
        .with_region("us-east-1")
        .with_credential(BedrockCredential::api_key("fixture"))
        .build()
        .unwrap();
    let profile = provider.profile();
    let claims = profile.verified_claims().unwrap();
    assert!(!claims.iter().any(|claim| {
        matches!(
            claim.scope().family(),
            ModelFamily::Image | ModelFamily::ImageEdit
        )
    }));
    let scope = claims
        .iter()
        .find(|claim| claim.scope().family() == ModelFamily::Language)
        .unwrap()
        .scope();
    let catalog = profile.catalog().unwrap();
    for (ids, date) in [
        (
            [models::CLAUDE_SONNET_4_6, models::CLAUDE_SONNET_5_5],
            "2026-12-10",
        ),
        (
            [models::CLAUDE_OPUS_5_6, models::CLAUDE_SONNET_5_6],
            "2026-12-24",
        ),
    ] {
        for id in ids {
            let row = catalog.get(scope, &ModelId::new(id).unwrap()).unwrap();
            assert_eq!(row.lifecycle(), &ModelLifecycle::Active);
            assert!(row.operations().contains(&ModelOperation::Generate));
            assert!(row.operations().contains(&ModelOperation::Stream));
            assert_eq!(row.evidence().verified_at().value().to_string(), date);
        }
    }
}

#[test]
fn custom_endpoint_requires_explicit_auth_and_custom_replay() {
    let builder = |url| {
        BedrockProvider::builder()
            .with_region("us-east-1")
            .with_endpoint(EndpointConfig::custom(url).unwrap())
    };
    let audience = ReplayDomainId::new("fixture-gateway").unwrap();
    let replay = ReplayDomain::custom(audience.clone());
    assert!(matches!(
        builder("http://localhost:8080")
            .with_replay_domain(replay.clone())
            .build(),
        Err(BedrockConfigError::MissingCredential)
    ));
    assert!(matches!(
        builder("http://localhost:8080")
            .with_credential(BedrockCredential::unauthenticated())
            .build(),
        Err(BedrockConfigError::CustomEndpointRequiresReplayDomain)
    ));
    assert!(matches!(
        builder("http://localhost:8080")
            .with_replay_domain(ReplayDomain::official(audience))
            .with_credential(BedrockCredential::unauthenticated())
            .build(),
        Err(BedrockConfigError::ReplayAudienceMismatch)
    ));
    for official in [
        "https://bedrock-runtime.us-east-1.amazonaws.com",
        "https://bedrock-runtime-fips.us-east-1.api.aws",
        "https://bedrock-runtime.cn-north-1.amazonaws.com.cn",
    ] {
        assert!(matches!(
            builder(official)
                .with_replay_domain(replay.clone())
                .with_credential(BedrockCredential::unauthenticated())
                .build(),
            Err(BedrockConfigError::OfficialEndpointRequiresAuthentication)
        ));
    }
    assert!(matches!(
        BedrockProvider::builder()
            .with_region("us-east-1")
            .with_credential(BedrockCredential::unauthenticated())
            .build(),
        Err(BedrockConfigError::OfficialEndpointRequiresAuthentication)
    ));
}

#[tokio::test]
async fn bearer_targets_the_encoded_arn_and_provider_errors_stay_redacted() {
    let server = MockServer::start().await;
    let arn = "arn:aws:bedrock:us-east-1:123456789012:inference-profile/us.vendor.v2:0";
    Mock::given(method("POST"))
        .and(path("/model/arn%3Aaws%3Abedrock%3Aus-east-1%3A123456789012%3Ainference-profile%2Fus.vendor.v2%3A0/converse"))
        .and(header("authorization", "Bearer fixture-bearer-canary"))
        .and(header("accept", "application/json"))
        .and(header("content-type", "application/json"))
        .and(body_json(json!({"messages":[{"role":"user","content":[{"text":"fixture prompt"}]}]})))
        .respond_with(ResponseTemplate::new(429).insert_header("x-amzn-errortype", "ThrottlingException:client").set_body_json(json!({"message":"fixture-private-body-canary"})))
        .expect(1).mount(&server).await;
    let provider = custom_builder(&server, "fixture-bearer-target")
        .with_credential(BedrockCredential::api_key("fixture-bearer-canary"))
        .build()
        .unwrap();
    let model = provider.language(arn).unwrap();
    let error = model
        .generate(prompt(), CallOptions::default().without_retry())
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::RateLimited);
    assert_eq!(error.diagnostics().unwrap().status(), Some(429));
    for output in [
        format!("{provider:?} {model:?} {error:?} {error}"),
        serde_json::to_string(&error).unwrap(),
    ] {
        assert!(!output.contains("canary"));
        assert!(!output.contains("fixture prompt"));
    }
}

#[tokio::test]
async fn static_sigv4_applies_payload_hash_timestamp_and_session_token() {
    let server = MockServer::start().await;
    Mock::given(path("/model/vendor.future-v1%3A0/converse"))
        .respond_with(converse::text_response())
        .expect(1)
        .mount(&server)
        .await;
    let credential = BedrockCredential::sigv4("FIXTUREACCESS", "fixture-secret-canary")
        .with_session_token("fixture-session-canary")
        .unwrap();
    assert!(!format!("{credential:?}").contains("canary"));
    let provider = custom_builder(&server, "fixture-signing-target")
        .with_region("eusc-de-east-1")
        .with_credential(credential)
        .build()
        .unwrap();
    provider
        .language("vendor.future-v1:0")
        .unwrap()
        .generate(prompt(), CallOptions::default())
        .await
        .unwrap();
    let requests = server.received_requests().await.unwrap();
    let request = &requests[0];
    let headers = &request.headers;
    assert_eq!(
        request.body,
        br#"{"messages":[{"role":"user","content":[{"text":"fixture prompt"}]}]}"#
    );
    assert_eq!(
        headers["x-amz-content-sha256"].to_str().unwrap(),
        "2d75929c39dd3248557b4a80fed439feaf8973b36d2f5cef342bdc5dc51cc0c3"
    );
    let date = headers["x-amz-date"].to_str().unwrap();
    jiff::civil::DateTime::strptime("%Y%m%dT%H%M%SZ", date).unwrap();
    assert_eq!(headers["x-amz-security-token"], "fixture-session-canary");
    assert_eq!(
        headers["host"].to_str().unwrap(),
        server.uri().trim_start_matches("http://")
    );
    let auth = headers["authorization"].to_str().unwrap();
    assert!(auth.starts_with(&format!("AWS4-HMAC-SHA256 Credential=FIXTUREACCESS/{}/eusc-de-east-1/bedrock/aws4_request, SignedHeaders=content-type;host;x-amz-content-sha256;x-amz-date;x-amz-security-token, Signature=", &date[..8])));
    assert_eq!(auth.rsplit_once('=').unwrap().1.len(), 64);
}

struct RotatingSource(AtomicUsize);

#[async_trait]
impl BedrockCredentialSource for RotatingSource {
    async fn credentials(
        &self,
        refresh: AuthRefresh,
    ) -> Result<(BedrockSigV4Credentials, CredentialRevision), Error> {
        let round = self.0.fetch_add(1, Ordering::SeqCst);
        let (key, token) = match (round, refresh) {
            (0, AuthRefresh::Current) => ("FIRSTACCESS", "fixture-token-first"),
            (1, AuthRefresh::AfterUnauthorized { rejected_revision })
                if rejected_revision == CredentialRevision::new(10) =>
            {
                ("SECONDACCESS", "fixture-token-second")
            }
            _ => {
                return Err(Error::new(
                    ErrorKind::Authentication,
                    "unexpected fixture credentials revision",
                ));
            }
        };
        Ok((
            BedrockSigV4Credentials::new(key, "fixture-secret")
                .unwrap()
                .with_session_token(token)
                .unwrap(),
            CredentialRevision::new(10 + round as u64),
        ))
    }
}

#[tokio::test]
async fn sigv4_source_refreshes_the_rejected_revision_only_for_replay_safe_calls() {
    let server = MockServer::start().await;
    let source = Arc::new(RotatingSource(AtomicUsize::new(0)));
    Mock::given(path("/model/amazon.titan-embed-text-v1/invoke"))
        .and(header("x-amz-security-token", "fixture-token-first"))
        .respond_with(
            ResponseTemplate::new(403)
                .insert_header("x-amzn-errortype", "ExpiredTokenException:client"),
        )
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(path("/model/amazon.titan-embed-text-v1/invoke"))
        .and(header("x-amz-security-token", "fixture-token-second"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(json!({"embedding":[0.25,0.5],"inputTextTokenCount":4})),
        )
        .expect(1)
        .mount(&server)
        .await;
    let provider = custom_builder(&server, "fixture-rotation")
        .with_credential(BedrockCredential::sigv4_provider(source.clone()))
        .build()
        .unwrap();
    let model = provider
        .embedding(models::AMAZON_TITAN_EMBED_TEXT_V1)
        .unwrap();
    assert_eq!(source.0.load(Ordering::SeqCst), 0);
    let response = model
        .embed(
            EmbeddingRequest::single("fixture text").unwrap(),
            CallOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(response.first(), Some([0.25, 0.5].as_slice()));
    assert_eq!(source.0.load(Ordering::SeqCst), 2);
    let source = Arc::new(RotatingSource(AtomicUsize::new(0)));
    Mock::given(path("/model/future.conversation/converse"))
        .and(header("x-amz-security-token", "fixture-token-first"))
        .respond_with(
            ResponseTemplate::new(403).insert_header("x-amzn-errortype", "ExpiredTokenException"),
        )
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(path("/model/future.conversation/converse"))
        .and(header("x-amz-security-token", "fixture-token-second"))
        .respond_with(converse::text_response())
        .expect(1)
        .mount(&server)
        .await;
    let provider = custom_builder(&server, "fixture-pre-exec-refresh")
        .with_credential(BedrockCredential::sigv4_provider(source.clone()))
        .build()
        .unwrap();
    // v0.13.0 pre-execution retries permit one credential refresh on ExpiredTokenException
    let refreshed = provider
        .language("future.conversation")
        .unwrap()
        .generate(prompt(), CallOptions::default())
        .await
        .unwrap();
    assert_eq!(refreshed.output_text().as_deref(), Some("fixture answer"));
    assert_eq!(source.0.load(Ordering::SeqCst), 2);

    // Explicit without_retry() forbids refreshing even pre-execution rejections
    let no_retry_source = Arc::new(RotatingSource(AtomicUsize::new(0)));
    Mock::given(path("/model/future.no-retry/converse"))
        .and(header("x-amz-security-token", "fixture-token-first"))
        .respond_with(
            ResponseTemplate::new(403).insert_header("x-amzn-errortype", "ExpiredTokenException"),
        )
        .expect(1)
        .mount(&server)
        .await;
    let no_retry_provider = custom_builder(&server, "fixture-no-replay")
        .with_credential(BedrockCredential::sigv4_provider(no_retry_source.clone()))
        .build()
        .unwrap();
    let error = no_retry_provider
        .language("future.no-retry")
        .unwrap()
        .generate(prompt(), CallOptions::default().without_retry())
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Authentication);
    assert_eq!(no_retry_source.0.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn sigv4_access_denied_does_not_refresh_or_retry_an_embedding() {
    let server = MockServer::start().await;
    let source = Arc::new(RotatingSource(AtomicUsize::new(0)));
    Mock::given(path("/model/amazon.titan-embed-text-v1/invoke"))
        .and(header("x-amz-security-token", "fixture-token-first"))
        .respond_with(
            ResponseTemplate::new(403).insert_header("x-amzn-errortype", "AccessDeniedException"),
        )
        .expect(1)
        .mount(&server)
        .await;
    let provider = custom_builder(&server, "fixture-access-denied")
        .with_credential(BedrockCredential::sigv4_provider(source.clone()))
        .build()
        .unwrap();
    let error = provider
        .embedding(models::AMAZON_TITAN_EMBED_TEXT_V1)
        .unwrap()
        .embed(
            EmbeddingRequest::single("fixture text").unwrap(),
            CallOptions::default().with_max_attempts(3).unwrap(),
        )
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Authorization);
    assert_eq!(source.0.load(Ordering::SeqCst), 1);
}
