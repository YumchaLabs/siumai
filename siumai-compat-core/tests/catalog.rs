#![cfg(any(feature = "openai-compatible", feature = "anthropic-compatible"))]
#![deny(unsafe_code)]

use serde_json::json;
use siumai_core::{
    CallOptions, ErrorKind, ModelListLimits, ModelListRequest, RemoteModelCatalog, list_all_models,
    probe_catalog_connection,
};
use wiremock::matchers::{header, method, path, query_param, query_param_is_missing};
use wiremock::{Mock, MockServer, Request, ResponseTemplate};

fn get_models() -> wiremock::MockBuilder {
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .and(header("accept", "application/json"))
        .and(|r: &Request| r.body.is_empty())
}

#[cfg(feature = "openai-compatible")]
mod openai {
    use super::*;
    use siumai_compat_core::openai_compatible::OpenAiCompatibleProvider;
    use siumai_core::DEFAULT_MODEL_LIST_MAX_MODELS;
    use siumai_transport::{ProviderHttpTransportSettings, RetryPolicy, TransportLimits};

    fn provider(server: &MockServer) -> OpenAiCompatibleProvider {
        OpenAiCompatibleProvider::custom("proxy", format!("{}/v1", server.uri()))
            .unwrap()
            .build()
            .unwrap()
    }

    #[tokio::test]
    async fn envelope_and_probe_use_local_limits_and_configured_transport() {
        let server = MockServer::start().await;
        let provider =
            OpenAiCompatibleProvider::custom("proxy", format!("{}/v1?tenant=test", server.uri()))
                .unwrap()
                .with_api_key("offline")
                .build()
                .unwrap();
        get_models()
            .and(header("authorization", "Bearer offline"))
            .and(query_param("tenant", "test"))
            .and(query_param_is_missing("limit"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"data": [
                {"id":"org/future", "name":"Model A", "owned_by":"vendor", "created":42,
                 "context_length":8192, "architecture":{"modality":"text"}, "private":"ignored"},
                {"id":"model-b", "display_name":"Model B", "created_at":"2024-01-01T01:00:00+01:00",
                 "architecture":"x".repeat(1025)}
            ]})))
            .expect(4)
            .mount(&server)
            .await;
        let page = provider
            .list_models_page(
                ModelListRequest::new().with_limit(1),
                CallOptions::default(),
            )
            .await
            .unwrap();
        assert!(page.has_more && page.next_cursor.is_none());
        assert_eq!(page.models.len(), 1);
        let info = &page.models[0];
        assert_eq!(info.id.as_str(), "org/future");
        assert_eq!(info.display_name.as_deref(), Some("Model A"));
        assert_eq!(info.created_at, Some(42));
        assert_eq!(info.owned_by.as_deref(), Some("vendor"));
        assert_eq!(info.provider["context_length"], 8192);
        assert_eq!(info.provider["architecture"]["modality"], "text");
        assert!(!info.provider.contains_key("private"));
        let probe = probe_catalog_connection(&provider, CallOptions::default())
            .await
            .unwrap();
        assert_eq!(probe.provider_id.as_str(), "proxy");
        assert_eq!(probe.observed_model_count, 1);
        assert!(probe.has_more);
        let all = list_all_models(
            &provider,
            CallOptions::default(),
            ModelListLimits::default(),
        )
        .await
        .unwrap();
        assert_eq!(all.len(), 2);
        assert_eq!(all[1].display_name.as_deref(), Some("Model B"));
        assert_eq!(all[1].created_at, Some(1704067200));
        assert!(!all[1].provider.contains_key("architecture"));
        let err = list_all_models(
            &provider,
            CallOptions::default(),
            ModelListLimits::default().with_page_size(1),
        )
        .await
        .unwrap_err();
        assert_eq!(err.kind(), ErrorKind::ResponseLimit);
    }

    #[tokio::test]
    async fn bare_array_exact_limit_and_idempotent_retry() {
        let server = MockServer::start().await;
        let provider = OpenAiCompatibleProvider::custom("proxy", format!("{}/v1/", server.uri()))
            .unwrap()
            .with_http_transport_settings(
                ProviderHttpTransportSettings::default()
                    .with_retry_policy(RetryPolicy::new(2).unwrap()),
            )
            .build()
            .unwrap();
        get_models()
            .respond_with(ResponseTemplate::new(503))
            .up_to_n_times(1)
            .expect(1)
            .mount(&server)
            .await;
        get_models()
            .and(|r: &Request| r.url.query().is_none())
            .respond_with(
                ResponseTemplate::new(200).set_body_json(json!([{"id":"m", "created_at":123}])),
            )
            .expect(1)
            .mount(&server)
            .await;
        let page = provider
            .list_models_page(
                ModelListRequest::new().with_limit(1),
                CallOptions::default(),
            )
            .await
            .unwrap();
        assert!(!page.has_more && page.next_cursor.is_none());
        assert_eq!(page.models[0].id.as_str(), "m");
        assert_eq!(page.models[0].created_at, Some(123));
    }

    #[tokio::test]
    async fn invalid_requests_and_cursors_never_dispatch() {
        let server = MockServer::start().await;
        for (cursor, kind) in [
            (" ", ErrorKind::InvalidInput),
            ("next", ErrorKind::Unsupported),
        ] {
            let err = provider(&server)
                .list_models_page(
                    ModelListRequest::new().with_cursor(cursor),
                    CallOptions::default(),
                )
                .await
                .unwrap_err();
            assert_eq!(err.kind(), kind);
        }
        assert!(server.received_requests().await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn rejections_keep_status_and_redact_body() {
        for (status, kind) in [(401, ErrorKind::Authentication), (404, ErrorKind::Provider)] {
            let server = MockServer::start().await;
            get_models()
                .respond_with(
                    ResponseTemplate::new(status)
                        .set_body_json(json!({"error":{"message":"private-response"}})),
                )
                .expect(1)
                .mount(&server)
                .await;
            let err = probe_catalog_connection(&provider(&server), CallOptions::default())
                .await
                .unwrap_err();
            assert_eq!(err.kind(), kind);
            assert_eq!(err.status(), Some(status));
            assert!(!format!("{err:?} {err}").contains("private-response"));
        }
    }

    #[tokio::test]
    async fn malformed_shapes_and_invalid_ids_even_beyond_limit_are_rejected() {
        for body in [
            json!(null),
            json!(false),
            json!({}),
            json!({"data":{}}),
            json!([{}]),
            json!([["positional", null, null, null, null, null, null, null]]),
            json!([{"id":"ok"}, {"id":" invalid"}]),
            json!({"data":[{"id":123}]}),
        ] {
            let server = MockServer::start().await;
            get_models()
                .respond_with(ResponseTemplate::new(200).set_body_json(body))
                .mount(&server)
                .await;
            let err = probe_catalog_connection(&provider(&server), CallOptions::default())
                .await
                .unwrap_err();
            assert_eq!(err.kind(), ErrorKind::ProtocolViolation);
        }
    }

    #[tokio::test]
    async fn probe_does_not_bypass_page_or_transport_limits() {
        let server = MockServer::start().await;
        get_models()
            .respond_with(ResponseTemplate::new(200).set_body_json(vec![
                json!({"id":"m"});
                DEFAULT_MODEL_LIST_MAX_MODELS
                    + 2
            ]))
            .expect(2)
            .mount(&server)
            .await;
        let settings = ProviderHttpTransportSettings::default()
            .with_limits(TransportLimits {
                max_response_bytes: 16,
                ..Default::default()
            })
            .unwrap();
        let small = OpenAiCompatibleProvider::custom("small", format!("{}/v1", server.uri()))
            .unwrap()
            .with_http_transport_settings(settings)
            .build()
            .unwrap();
        for catalog in [provider(&server), small] {
            let err = probe_catalog_connection(&catalog, CallOptions::default())
                .await
                .unwrap_err();
            assert_eq!(err.kind(), ErrorKind::ResponseLimit);
        }
    }

    #[tokio::test]
    async fn server_has_more_fails_closed_on_collection_and_provider_options_are_rejected() {
        let server = MockServer::start().await;
        get_models()
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "data": [{ "id": "m1" }],
                "has_more": true
            })))
            .expect(2)
            .mount(&server)
            .await;
        let catalog = provider(&server);

        let probe = probe_catalog_connection(&catalog, CallOptions::default())
            .await
            .unwrap();
        assert!(probe.has_more);

        let err = list_all_models(&catalog, CallOptions::default(), ModelListLimits::default())
            .await
            .unwrap_err();
        assert_eq!(err.kind(), ErrorKind::ResponseLimit);

        #[derive(serde::Serialize)]
        struct DummyOption {
            flag: bool,
        }
        impl siumai_core::TypedProviderOptions for DummyOption {
            const NAMESPACE: &'static str = "proxy";
            const MODEL_FAMILY: siumai_core::ModelFamily = siumai_core::ModelFamily::Language;
        }
        let model = catalog.language("m1").unwrap();
        let opts = CallOptions::default()
            .with_provider_options_for(&model, &DummyOption { flag: true })
            .unwrap();
        let err = catalog
            .list_models_page(ModelListRequest::new(), opts)
            .await
            .unwrap_err();
        assert_eq!(err.kind(), ErrorKind::InvalidInput);
    }
}

#[cfg(feature = "anthropic-compatible")]
mod anthropic {
    use super::*;
    use siumai_compat_core::anthropic_compatible::{
        AnthropicCompatibleCredential, AnthropicCompatibleProfile, AnthropicCompatibleProvider,
    };
    use siumai_core::{PlatformId, ProfileId, ProviderId, ReplayDomainId};

    fn provider(
        server: &MockServer,
        credential: AnthropicCompatibleCredential,
    ) -> AnthropicCompatibleProvider {
        let profile = AnthropicCompatibleProfile::local_explicit(
            ProfileId::new("local").unwrap(),
            ProviderId::new("proxy").unwrap(),
            PlatformId::new("test").unwrap(),
            format!("{}/v1?tenant=one", server.uri()),
            ReplayDomainId::new("test").unwrap(),
            "2023-06-01",
        )
        .unwrap();
        AnthropicCompatibleProvider::builder(profile, credential)
            .build()
            .unwrap()
    }

    #[tokio::test]
    async fn probe_and_pagination_preserve_version_auth_opaque_cursor_and_time() {
        let server = MockServer::start().await;
        let provider = provider(&server, AnthropicCompatibleCredential::api_key("offline"));
        let request = || {
            get_models()
                .and(header("x-api-key", "offline"))
                .and(header("anthropic-version", "2023-06-01"))
                .and(query_param("tenant", "one"))
                .and(query_param("limit", "1"))
        };
        let cursor = "abc +&=%/#?中";
        let created = "2024-01-01T00:00:00.125Z";
        request().and(query_param_is_missing("after_id")).respond_with(ResponseTemplate::new(200)
            .set_body_json(json!({"data":[{"id":"first", "display_name":"First", "created_at":created}],"has_more":true,"last_id":cursor}))).expect(2).mount(&server).await;
        request()
            .and(query_param("after_id", cursor))
            .respond_with(ResponseTemplate::new(200).set_body_json(
                json!({"data":[{"id":"second"}],"has_more":false,"last_id":"ignored"}),
            ))
            .expect(1)
            .mount(&server)
            .await;
        let probe = probe_catalog_connection(&provider, CallOptions::default())
            .await
            .unwrap();
        assert_eq!(probe.sample_model_id.unwrap().as_str(), "first");
        assert!(probe.has_more);
        let models = list_all_models(
            &provider,
            CallOptions::default(),
            ModelListLimits::default().with_page_size(1),
        )
        .await
        .unwrap();
        assert_eq!(models.len(), 2);
        assert_eq!(models[0].display_name.as_deref(), Some("First"));
        assert_eq!(models[0].created_at, Some(1704067200));
        assert_eq!(models[0].provider["created_at"], created);
        assert_eq!(models[1].id.as_str(), "second");
    }

    #[tokio::test]
    async fn bearer_proxy_can_omit_pagination_fields() {
        let server = MockServer::start().await;
        let provider = provider(&server, AnthropicCompatibleCredential::bearer("offline"));
        get_models()
            .and(header("authorization", "Bearer offline"))
            .and(query_param_is_missing("limit"))
            .and(query_param_is_missing("after_id"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({"data":[{"id":"only"}]})))
            .expect(1)
            .mount(&server)
            .await;
        let page = provider
            .list_models_page(ModelListRequest::new(), CallOptions::default())
            .await
            .unwrap();
        assert!(!page.has_more && page.next_cursor.is_none());
        assert_eq!(page.models[0].id.as_str(), "only");
    }

    #[tokio::test]
    async fn invalid_request_and_unusable_continuations_fail_closed() {
        for body in [
            json!({"data":[], "has_more":true}),
            json!({"data":[], "has_more":true,"last_id":"\n"}),
            json!([]),
            json!([[], false, null]),
        ] {
            let server = MockServer::start().await;
            let provider = provider(&server, AnthropicCompatibleCredential::unauthenticated());
            get_models()
                .respond_with(ResponseTemplate::new(200).set_body_json(body))
                .expect(1)
                .mount(&server)
                .await;
            let err = provider
                .list_models_page(
                    ModelListRequest::new().with_limit(0),
                    CallOptions::default(),
                )
                .await
                .unwrap_err();
            assert_eq!(err.kind(), ErrorKind::InvalidInput);
            let err = probe_catalog_connection(&provider, CallOptions::default())
                .await
                .unwrap_err();
            assert_eq!(err.kind(), ErrorKind::ProtocolViolation);
        }
    }
}
