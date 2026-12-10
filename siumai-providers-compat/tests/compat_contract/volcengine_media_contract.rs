use siumai_core::{CallOptions, ImageModel, ImageRequest, MediaData, ModelFamily};
use siumai_core::{ReplayDomain, ReplayDomainId};
use siumai_providers_compat::volcengine::models::{
    DREAMINA_SEEDANCE_2_0_260128, SEEDREAM_5_0_260128,
};
use siumai_providers_compat::volcengine::{
    ArkImageOptions, ArkVideoCreateRequest, ArkVideoTaskListQuery, ArkVideoTaskStatus,
    VolcengineCredential, VolcengineProvider,
};
use siumai_transport::EndpointConfig;
use wiremock::matchers::{body_string_contains, method, path};
use wiremock::{Mock, MockServer, Request, ResponseTemplate};

fn test_provider(base_url: &str) -> VolcengineProvider {
    VolcengineProvider::builder(VolcengineCredential::unauthenticated())
        .with_endpoint(EndpointConfig::local_explicit(base_url).expect("local endpoint"))
        .with_replay_domain(ReplayDomain::custom(
            ReplayDomainId::new("volcengine-media-test").expect("replay domain"),
        ))
        .build()
        .expect("provider")
}

#[tokio::test]
async fn portable_image_adapter_projects_one_bounded_seedream_call() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/api/v3/images/generations"))
        .and(|request: &Request| request.url.query().is_none())
        .and(body_string_contains(format!(
            r#""model":"{SEEDREAM_5_0_260128}""#
        )))
        .and(body_string_contains(r#""prompt":"draw a small moon""#))
        .and(body_string_contains(r#""size":"1024x1024""#))
        .and(body_string_contains(r#""output_format":"png""#))
        .and(body_string_contains(r#""response_format":"b64_json""#))
        .and(body_string_contains(r#""watermark":false"#))
        .respond_with(ResponseTemplate::new(200).set_body_raw(
            r#"{"created":1786118400,"data":[{"b64_json":"aW1hZ2U="}]}"#,
            "application/json",
        ))
        .expect(1)
        .mount(&server)
        .await;
    let provider = test_provider(&format!("{}/api/v3", server.uri()));
    let request = ImageRequest::new("draw a small moon")
        .expect("request")
        .with_size(1024, 1024)
        .expect("size")
        .with_format("image/png")
        .expect("format");
    let options = ArkImageOptions::new().with_watermark(false);
    let model = provider.image(SEEDREAM_5_0_260128).expect("model");
    let call_options = CallOptions::default()
        .with_provider_options_for(&model, &options)
        .expect("call options");

    let response = model
        .generate_image(request, call_options)
        .await
        .expect("response");

    assert_eq!(response.images.len(), 1);
    assert_eq!(response.images[0].media_type, "image/png");
    assert!(matches!(
        &response.images[0].data,
        MediaData::Bytes(bytes) if bytes.as_ref() == b"image"
    ));
    assert!(provider.registration().supports_family(ModelFamily::Image));
    server.verify().await;
}

#[tokio::test]
async fn native_video_tasks_cover_create_retrieve_list_and_delete() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/api/v3/contents/generations/tasks"))
        .and(|request: &Request| request.url.query().is_none())
        .and(body_string_contains(format!(
            r#""model":"{DREAMINA_SEEDANCE_2_0_260128}""#
        )))
        .and(body_string_contains(r#""text":"ocean at sunrise""#))
        .and(body_string_contains(r#""return_last_frame":true"#))
        .respond_with(
            ResponseTemplate::new(200).set_body_raw(r#"{"id":"cgt-media-1"}"#, "application/json"),
        )
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/api/v3/contents/generations/tasks/cgt-media-1"))
        .and(|request: &Request| request.url.query().is_none())
        .respond_with(ResponseTemplate::new(200).set_body_raw(format!(
            r#"{{"id":"cgt-media-1","model":"{DREAMINA_SEEDANCE_2_0_260128}","status":"succeeded","content":{{"video_url":"https://media.example.test/private.mp4"}},"usage":{{"completion_tokens":42}}}}"#
        ), "application/json"))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("GET"))
        .and(path("/api/v3/contents/generations/tasks"))
        .and(|request: &Request| {
            request.url.query() == Some("task_ids=cgt-media-1&status=succeeded&page_num=1&page_size=10")
        })
        .respond_with(ResponseTemplate::new(200).set_body_raw(format!(
            r#"{{"items":[{{"id":"cgt-media-1","model":"{DREAMINA_SEEDANCE_2_0_260128}","status":"succeeded"}}],"total":1,"page_num":1,"page_size":10}}"#
        ), "application/json"))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("DELETE"))
        .and(path("/api/v3/contents/generations/tasks/cgt-media-1"))
        .and(|request: &Request| request.url.query().is_none())
        .respond_with(ResponseTemplate::new(200).set_body_raw("{}", "application/json"))
        .expect(1)
        .mount(&server)
        .await;
    let provider = test_provider(&format!("{}/api/v3", server.uri()));
    let tasks = provider.video_tasks();
    let created = tasks
        .create(
            ArkVideoCreateRequest::text(DREAMINA_SEEDANCE_2_0_260128, "ocean at sunrise")
                .expect("request")
                .with_return_last_frame(true),
        )
        .await
        .expect("create");
    let task = tasks.retrieve(&created.id).await.expect("retrieve");
    assert_eq!(task.status, ArkVideoTaskStatus::Succeeded);
    assert!(
        task.content
            .as_ref()
            .and_then(|value| value.video_url.as_ref())
            .is_some()
    );
    assert!(!format!("{task:?}").contains("private.mp4"));

    let query = ArkVideoTaskListQuery::new()
        .with_task_ids([created.id.clone()])
        .expect("ids")
        .with_status(ArkVideoTaskStatus::Succeeded)
        .expect("status")
        .with_page(1, 10)
        .expect("page");
    let listed = tasks.list(&query).await.expect("list");
    assert_eq!(listed.items.len(), 1);
    assert_eq!(listed.total, Some(1));
    let deleted = tasks.delete(&created.id).await.expect("delete");
    assert_eq!(deleted.task_id, created.id);

    server.verify().await;
}
