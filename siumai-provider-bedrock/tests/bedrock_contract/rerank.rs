use serde_json::{Value, json};
use siumai_core::{
    CallOptions, ErrorKind, Model, ModelFamily, ModelId, ModelLifecycle, ModelOperation,
    RerankCandidate, RerankModel, RerankRequest,
};
use siumai_provider_bedrock::{BedrockCredential, BedrockProvider, BedrockRerankOptions, models};
use wiremock::{
    Mock, MockServer, ResponseTemplate,
    matchers::{body_json, header, method, path},
};

use super::{RotatingSource, custom_builder, custom_provider};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

const FUTURE_MODEL: &str = "vendor.future-rerank-v1:0";

fn request() -> RerankRequest {
    RerankRequest::new(
        "fixture query",
        vec![
            RerankCandidate::new("first")
                .unwrap()
                .with_id("first-id")
                .unwrap(),
            RerankCandidate::new("second")
                .unwrap()
                .with_id("second-id")
                .unwrap(),
            RerankCandidate::new("third").unwrap(),
        ],
    )
    .unwrap()
    .with_top_n(2)
    .unwrap()
}

fn results() -> Value {
    json!({"results":[{"index":1,"relevanceScore":0.875},{"index":0,"relevanceScore":0.25}]})
}

#[test]
fn aws_rerank_registration_uses_agent_runtime_and_sigv4() {
    for (region, domain) in [
        ("us-east-1", "amazonaws.com"),
        ("cn-north-1", "amazonaws.com.cn"),
        ("us-gov-west-1", "amazonaws.com"),
        ("eusc-de-east-1", "amazonaws.eu"),
    ] {
        let provider = BedrockProvider::builder()
            .with_region(region)
            .with_credential(BedrockCredential::sigv4("FIXTUREACCESS", "fixture-secret"))
            .build()
            .unwrap();
        let model = provider.rerank(FUTURE_MODEL).unwrap();
        assert_eq!(
            model.endpoint().audience().host(),
            format!("bedrock-agent-runtime.{region}.{domain}")
        );
        assert_eq!(model.descriptor().api_mode(), Some("rerank"));
        let registered = provider
            .registration()
            .unwrap()
            .rerank_model(ModelId::new(FUTURE_MODEL).unwrap())
            .unwrap();
        assert_eq!(registered.descriptor(), model.descriptor());
        let profile = provider.profile();
        let claim = profile
            .verified_claims()
            .unwrap()
            .iter()
            .find(|claim| claim.scope().family() == ModelFamily::Rerank)
            .unwrap();
        assert_eq!(
            claim.evidence().verified_at().value().to_string(),
            "2026-12-07"
        );
        for id in [models::AMAZON_RERANK_1_0, models::COHERE_RERANK_3_5] {
            let advisory = profile
                .catalog()
                .unwrap()
                .get(claim.scope(), &ModelId::new(id).unwrap())
                .unwrap();
            assert_eq!(advisory.lifecycle(), &ModelLifecycle::Active);
            assert!(advisory.operations().contains(&ModelOperation::Rerank));
        }
    }

    let bearer = BedrockProvider::builder()
        .with_region("us-east-1")
        .with_credential(BedrockCredential::api_key("fixture"))
        .build()
        .unwrap();
    assert!(bearer.rerank(models::AMAZON_RERANK_1_0).is_err());
    assert!(
        !bearer
            .registration()
            .unwrap()
            .supports_family(ModelFamily::Rerank)
    );
}

#[tokio::test]
async fn rerank_posts_exact_aws_shape_and_preserves_ranked_indices_scores_and_ids() {
    let server = MockServer::start().await;
    let provider = custom_builder(&server, "fixture-rerank")
        .with_region("us-gov-west-1")
        .with_credential(BedrockCredential::api_key("fixture-gateway-key"))
        .build()
        .unwrap();
    let model = provider.rerank(FUTURE_MODEL).unwrap();
    let mut native = BedrockRerankOptions::default();
    native
        .additional_model_request_fields
        .insert("top_n".into(), json!(2));
    let options = CallOptions::default()
        .with_provider_options_for(&model, &native)
        .unwrap();
    Mock::given(method("POST")).and(path("/rerank"))
        .and(header("content-type", "application/json"))
        .and(header("authorization", "Bearer fixture-gateway-key"))
        .and(body_json(json!({
            "queries":[{"type":"TEXT","textQuery":{"text":"fixture query"}}],
            "rerankingConfiguration":{
                "type":"BEDROCK_RERANKING_MODEL",
                "bedrockRerankingConfiguration":{
                    "modelConfiguration":{
                        "modelArn":"arn:aws-us-gov:bedrock:us-gov-west-1::foundation-model/vendor.future-rerank-v1:0",
                        "additionalModelRequestFields":{"top_n":2}
                    },
                    "numberOfResults":2
                }
            },
            "sources":[
                {"type":"INLINE","inlineDocumentSource":{"type":"TEXT","textDocument":{"text":"first"}}},
                {"type":"INLINE","inlineDocumentSource":{"type":"TEXT","textDocument":{"text":"second"}}},
                {"type":"INLINE","inlineDocumentSource":{"type":"TEXT","textDocument":{"text":"third"}}}
            ]
        })))
        .respond_with(ResponseTemplate::new(200).insert_header("x-amzn-requestid", "fixture-rerank-id").set_body_json(results()))
        .expect(1).mount(&server).await;
    let response = model.rerank(request(), options).await.unwrap();
    assert_eq!(
        response
            .results
            .iter()
            .map(|entry| (entry.index(), entry.score(), entry.candidate_id()))
            .collect::<Vec<_>>(),
        vec![(1, 0.875, Some("second-id")), (0, 0.25, Some("first-id")),]
    );
    assert_eq!(
        response.metadata.request_id.as_deref(),
        Some("fixture-rerank-id")
    );
    assert_eq!(response.usage.input_tokens_opt(), None);
}

#[tokio::test]
async fn rerank_sigv4_source_refreshes_only_the_rejected_revision() {
    let server = MockServer::start().await;
    let source = Arc::new(RotatingSource(AtomicUsize::new(0)));
    Mock::given(path("/rerank"))
        .and(header("x-amz-security-token", "fixture-token-first"))
        .respond_with(
            ResponseTemplate::new(403)
                .insert_header("x-amzn-errortype", "ExpiredTokenException:client"),
        )
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(path("/rerank"))
        .and(header("x-amz-security-token", "fixture-token-second"))
        .respond_with(ResponseTemplate::new(200).set_body_json(results()))
        .expect(1)
        .mount(&server)
        .await;
    let model = custom_builder(&server, "fixture-rerank-refresh")
        .with_credential(BedrockCredential::sigv4_provider(source.clone()))
        .build()
        .unwrap()
        .rerank(models::AMAZON_RERANK_1_0)
        .unwrap();
    assert_eq!(source.0.load(Ordering::SeqCst), 0);
    model
        .rerank(
            request(),
            CallOptions::default().with_max_attempts(2).unwrap(),
        )
        .await
        .unwrap();
    let requests = server.received_requests().await.unwrap();
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[0].body, requests[1].body);
    assert!(
        requests[1].headers["authorization"]
            .to_str()
            .unwrap()
            .contains("/us-east-1/bedrock/aws4_request")
    );
    assert_eq!(source.0.load(Ordering::SeqCst), 2);
}

#[tokio::test]
async fn rerank_native_pagination_preserves_an_explicit_arn_and_checks_tokens() {
    let server = MockServer::start().await;
    let arn = "arn:aws-cn:bedrock:cn-north-1::foundation-model/vendor.future-rerank-v1:0";
    let model = custom_provider(&server).rerank(arn).unwrap();
    Mock::given(path("/rerank")).and(move |request: &wiremock::Request| {
        let wire = serde_json::from_slice::<Value>(&request.body).unwrap();
        wire["rerankingConfiguration"]["bedrockRerankingConfiguration"]["modelConfiguration"]["modelArn"] == arn
            && wire.get("nextToken").is_none()
    }).respond_with(ResponseTemplate::new(200).set_body_json(json!({
        "results":[{"index":1,"relevanceScore":0.875}],"nextToken":"private-token-canary"
    }))).expect(1).mount(&server).await;
    Mock::given(path("/rerank"))
        .and(|request: &wiremock::Request| {
            serde_json::from_slice::<Value>(&request.body).unwrap()["nextToken"]
                == "private-token-canary"
        })
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "results":[{"index":0,"relevanceScore":0.25}]
        })))
        .expect(1)
        .mount(&server)
        .await;
    let page = model
        .rerank_page(request(), CallOptions::default())
        .await
        .unwrap();
    assert_eq!(page.response.results[0].index(), 1);
    assert!(!format!("{page:?}").contains("private-token-canary"));
    let mut native = BedrockRerankOptions::default();
    native.next_token = page.next_token().map(str::to_owned);
    assert!(!format!("{native:?}").contains("private-token-canary"));
    let options = CallOptions::default()
        .with_provider_options_for(&model, &native)
        .unwrap();
    assert_eq!(
        model
            .rerank(request(), options.clone())
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    let page = model.rerank_page(request(), options).await.unwrap();
    assert_eq!(page.response.results[0].index(), 0);
    assert!(page.next_token().is_none());
    for token in ["bad\nvalue".into(), "x".repeat(2049)] {
        native.next_token = Some(token);
        assert!(
            CallOptions::default()
                .with_provider_options_for(&model, &native)
                .is_err()
        );
    }
}

#[tokio::test]
async fn rerank_validates_limits_and_redacts_aws_failures() {
    let server = MockServer::start().await;
    let model = custom_provider(&server)
        .rerank(models::COHERE_RERANK_3_5)
        .unwrap();
    let candidates = vec![RerankCandidate::new("fixture").unwrap(); 1001];
    for (request, kind) in [
        (
            RerankRequest::new("fixture", candidates).unwrap(),
            ErrorKind::LimitExceeded,
        ),
        (
            RerankRequest::new(
                "é".repeat(32_001),
                vec![RerankCandidate::new("fixture").unwrap()],
            )
            .unwrap(),
            ErrorKind::InvalidInput,
        ),
    ] {
        assert_eq!(
            model
                .rerank(request, CallOptions::default())
                .await
                .unwrap_err()
                .kind(),
            kind
        );
    }
    assert!(server.received_requests().await.unwrap().is_empty());

    let mock = Mock::given(path("/rerank"))
        .respond_with(
            ResponseTemplate::new(403)
                .insert_header("x-amzn-errortype", "AccessDeniedException:client")
                .set_body_json(json!({"message":"private-body-canary"})),
        )
        .expect(1)
        .mount_as_scoped(&server)
        .await;
    let error = model
        .rerank(request(), CallOptions::default())
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Authorization);
    assert_eq!(error.diagnostics().unwrap().status(), Some(403));
    assert!(!format!("{error:?} {error}").contains("private-body-canary"));
    drop(mock);

    Mock::given(path("/rerank"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "results":[{"index":0,"relevanceScore":0.875},{"index":0,"relevanceScore":0.25}]
        })))
        .expect(1)
        .mount(&server)
        .await;
    assert_eq!(
        model
            .rerank(request(), CallOptions::default())
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::ProtocolViolation
    );
}
