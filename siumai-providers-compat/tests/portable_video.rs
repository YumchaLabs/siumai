#![cfg(any(
    feature = "alibaba",
    feature = "minimax",
    feature = "volcengine",
    feature = "xai"
))]
#![deny(unsafe_code)]

use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
use std::time::Duration;

use serde_json::{Value, json};
use siumai_core::{
    CallOptions, ImageEditInput, MediaData, Model, ModelFamily, ModelId, ProviderRegistration,
    VideoJobId, VideoJobState, VideoJobStatus, VideoModel, VideoModelProvider, VideoPollOptions,
    VideoRequest,
};
#[cfg(any(feature = "minimax", feature = "volcengine", feature = "xai"))]
use siumai_core::{ReplayDomain, ReplayDomainId};
use siumai_providers_compat::wait_for_video;
use siumai_transport::EndpointConfig;
use wiremock::matchers::{body_json, method, path};
use wiremock::{Mock, MockServer, Request, ResponseTemplate};

const MODEL: &str = "future-video-model";
const JOB: &str = "job-fixture";
const FAILED_JOB: &str = "job-failed";
const PROMPT: &str = "A paper boat crosses a lake";
#[cfg(any(feature = "alibaba", feature = "xai"))]
const IMAGE_URL: &str = "https://example.com/first.png";
const VIDEO_URL: &str = "https://example.com/video.mp4?token=artifact-canary";
const PRIVATE_ERROR: &str = "provider failure contains private prompt and media URLs";

fn local_endpoint(server: &MockServer, suffix: &str) -> EndpointConfig {
    EndpointConfig::local_explicit(format!("{}{suffix}", server.uri())).unwrap()
}

#[cfg(any(feature = "minimax", feature = "volcengine", feature = "xai"))]
fn replay_domain() -> ReplayDomain {
    ReplayDomain::custom(ReplayDomainId::new("portable-video-fixture").unwrap())
}

fn registered<P: VideoModelProvider>(
    provider: &P,
    registration: ProviderRegistration,
) -> Arc<dyn VideoModel> {
    let id = ModelId::new(MODEL).unwrap();
    let direct = provider.video_model(id.clone()).unwrap();
    let erased = registration.video_model(id).unwrap();
    assert_eq!(erased.descriptor(), direct.descriptor());
    assert_eq!(
        erased.descriptor().instance_id(),
        direct.descriptor().instance_id()
    );
    assert_eq!(erased.family(), ModelFamily::Video);
    erased
}

fn request(image: ImageEditInput) -> VideoRequest {
    VideoRequest::new(PROMPT)
        .unwrap()
        .with_aspect_ratio("16:9")
        .unwrap()
        .with_duration_seconds(5)
        .unwrap()
        .with_reference_image(image)
}

async fn mock_submission(server: &MockServer, route: &str, request: Value, response: Value) {
    Mock::given(method("POST"))
        .and(path(route))
        .and(body_json(request))
        .respond_with(ResponseTemplate::new(200).set_body_json(response))
        .expect(1)
        .mount(server)
        .await;
}

async fn mock_status(server: &MockServer, route: &str, states: [Value; 3], failure: Value) {
    let polls = AtomicUsize::new(0);
    Mock::given(method("GET"))
        .and(path(format!("{route}/{JOB}")))
        .respond_with(move |_: &Request| {
            let index = polls.fetch_add(1, Ordering::Relaxed);
            ResponseTemplate::new(200).set_body_json(&states[index.min(states.len() - 1)])
        })
        .expect(3)
        .mount(server)
        .await;
    Mock::given(method("GET"))
        .and(path(format!("{route}/{FAILED_JOB}")))
        .respond_with(ResponseTemplate::new(200).set_body_json(failure))
        .expect(1)
        .mount(server)
        .await;
}

async fn assert_lifecycle(model: Arc<dyn VideoModel>, request: VideoRequest) -> VideoJobStatus {
    let submitted = model
        .submit_video(request, CallOptions::default())
        .await
        .unwrap();
    assert_eq!(submitted.id.as_str(), JOB);
    assert_eq!(submitted.state, VideoJobState::Queued);
    let queued = model
        .video_status(&submitted.id, CallOptions::default())
        .await
        .unwrap();
    assert_eq!(queued.state, VideoJobState::Queued);
    assert!(queued.videos.is_empty());
    assert!(queued.usage.provider.is_empty());
    let completed = wait_for_video(
        model.as_ref(),
        &submitted.id,
        VideoPollOptions {
            poll_interval: Duration::ZERO,
            max_polls: 2,
            ..VideoPollOptions::default()
        },
        CallOptions::default(),
    )
    .await
    .unwrap();
    assert_eq!(completed.id, submitted.id);
    assert_eq!(completed.state, VideoJobState::Succeeded);
    assert_eq!(completed.metadata.model.as_ref(), Some(model.model_id()));
    assert_eq!(completed.videos.len(), 1);
    assert_eq!(completed.videos[0].media_type, "video/mp4");
    assert_eq!(completed.videos[0].duration_seconds, Some(5));
    assert_eq!(
        completed.videos[0].data,
        MediaData::Url(VIDEO_URL.to_owned())
    );
    assert!(!format!("{completed:?}").contains("artifact-canary"));
    let failed = model
        .video_status(
            &VideoJobId::new(FAILED_JOB).unwrap(),
            CallOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(failed.state, VideoJobState::Failed);
    assert!(failed.videos.is_empty());
    assert!(failed.failure_message.is_some());
    assert!(!format!("{failed:?}").contains(PRIVATE_ERROR));
    assert!(
        !serde_json::to_string(&failed)
            .unwrap()
            .contains(PRIVATE_ERROR)
    );
    completed
}

#[cfg(feature = "alibaba")]
#[tokio::test]
async fn alibaba_portable_video_uses_the_native_wan_task_and_video_only_registration() {
    use siumai_providers_compat::alibaba::{
        AlibabaCredential, AlibabaProvider, experimental::AlibabaVideoProviderBuilderExt,
    };

    let server = MockServer::start().await;
    let provider = AlibabaProvider::builder(AlibabaCredential::unauthenticated())
        .with_video_endpoint(local_endpoint(&server, "/api/v1"))
        .build()
        .unwrap();
    let model = registered(&provider, provider.registration().unwrap());
    mock_submission(&server, "/api/v1/services/aigc/video-generation/video-synthesis", json!({
        "model": MODEL, "input": {"prompt": PROMPT, "media": [{"type":"first_frame", "url":IMAGE_URL}]},
        "parameters": {"ratio":"16:9", "duration":5, "resolution":"720P"}
    }), json!({"output":{"task_id":JOB, "task_status":"PENDING"}})).await;
    mock_status(&server, "/api/v1/tasks", [
        json!({"output":{"task_id":JOB, "task_status":"PENDING"}, "usage":{}}),
        json!({"output":{"task_id":JOB, "task_status":"RUNNING"}}),
        json!({"output":{"task_id":JOB, "task_status":"SUCCEEDED", "video_url":VIDEO_URL}, "usage":{"output_video_duration":5.0, "duration":6.5, "SR":720.0}}),
    ], json!({"output":{"task_id":FAILED_JOB, "task_status":"FAILED", "code":"InvalidInput", "message":PRIVATE_ERROR}})).await;
    let completed = assert_lifecycle(
        model,
        request(ImageEditInput::from_url("image/png", IMAGE_URL).unwrap()),
    )
    .await;
    assert_eq!(completed.usage.provider["duration"], json!(6.5));
    assert_eq!(completed.usage.provider["SR"], json!(720.0));
    assert_eq!(completed.usage.provider.len(), 2);
    assert!(completed.usage.total_tokens.is_unknown());
}

#[cfg(feature = "volcengine")]
#[tokio::test]
async fn ark_portable_video_projects_inline_image_and_queries_the_native_task() {
    use siumai_providers_compat::volcengine::{VolcengineCredential, VolcengineProvider};

    let server = MockServer::start().await;
    let provider = VolcengineProvider::builder(VolcengineCredential::unauthenticated())
        .with_endpoint(local_endpoint(&server, "/api/v3"))
        .with_replay_domain(replay_domain())
        .build()
        .unwrap();
    let model = registered(&provider, provider.registration());
    let route = "/api/v3/contents/generations/tasks";
    mock_submission(&server, route, json!({
        "model": MODEL, "content": [{"type":"text", "text":PROMPT},
            {"type":"image_url", "role":"first_frame", "image_url":{"url":"data:image/png;base64,cmVm"}}],
        "ratio":"16:9", "duration":5
    }), json!({"id":JOB})).await;
    mock_status(&server, route, [
        json!({"id":JOB, "status":"queued"}),
        json!({"id":JOB, "status":"running"}),
        json!({"id":JOB, "status":"succeeded", "content":{"video_url":VIDEO_URL}, "duration":5}),
    ], json!({"id":FAILED_JOB, "status":"failed", "error":{"message":PRIVATE_ERROR}})).await;
    assert_lifecycle(
        model,
        request(ImageEditInput::from_bytes("image/png", b"ref".as_slice()).unwrap()),
    )
    .await;
}

#[cfg(feature = "xai")]
#[tokio::test]
async fn grok_portable_video_projects_the_first_frame_and_polls_the_native_job() {
    use siumai_providers_compat::xai::{XaiCredential, XaiProvider};

    let server = MockServer::start().await;
    let provider = XaiProvider::builder(XaiCredential::unauthenticated())
        .with_endpoint(local_endpoint(&server, "/v1"))
        .with_replay_domain(replay_domain())
        .build()
        .unwrap();
    let model = registered(&provider, provider.registration());
    mock_submission(&server, "/v1/videos/generations", json!({
        "model": MODEL, "prompt":PROMPT, "aspect_ratio":"16:9", "duration":5, "image":{"url":IMAGE_URL}
    }), json!({"request_id":JOB})).await;
    mock_status(
        &server,
        "/v1/videos",
        [
            json!({"status":"pending"}),
            json!({"status":"pending", "progress":0.25}),
            json!({"status":"done", "progress":1.0,"video":{"url":VIDEO_URL,"duration":5.0}}),
        ],
        json!({"status":"failed", "error":{"code":"invalid_input", "message":PRIVATE_ERROR}}),
    )
    .await;
    assert_lifecycle(
        model,
        request(ImageEditInput::from_url("image/png", IMAGE_URL).unwrap()),
    )
    .await;

    Mock::given(method("GET"))
        .and(path("/v1/videos/job-cost"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "status": "done",
            "progress": 1.0,
            "video": {"url": VIDEO_URL, "duration": 5.0},
            "usage": {"cost_in_usd_ticks": 42_000}
        })))
        .expect(1)
        .mount(&server)
        .await;
    let cost_model = registered(&provider, provider.registration());
    let status = cost_model
        .video_status(
            &siumai_core::VideoJobId::new("job-cost").unwrap(),
            CallOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(status.provider["cost_in_usd_ticks"], json!(42_000));
}

#[cfg(feature = "minimax")]
#[tokio::test]
async fn minimax_portable_video_projects_h3_reference_input_and_queries_v2() {
    use siumai_providers_compat::minimax::{MinimaxCredential, MinimaxProvider};

    let server = MockServer::start().await;
    let provider = MinimaxProvider::builder(MinimaxCredential::unauthenticated())
        .with_messages_endpoint(local_endpoint(&server, "/anthropic/v1"))
        .with_openai_endpoint(local_endpoint(&server, "/v1"))
        .with_resource_endpoint(local_endpoint(&server, "/"))
        .with_language_replay_domain(replay_domain())
        .build()
        .unwrap();
    let model = registered(&provider, provider.registration());
    mock_submission(&server, "/v2/video_generation", json!({
        "model": MODEL, "content": [{"type":"text", "text":PROMPT},
            {"type":"image_url", "role":"reference_image", "image_url":{"url":"data:image/png;base64,cmVm"}}],
        "ratio":"16:9", "duration":5, "resolution":"768P"
    }), json!({"task_id":JOB})).await;
    mock_status(&server, "/v2/query/video_generation", [
        json!({"task":{"id":JOB, "status":"queued", "usage":{}}}),
        json!({"task":{"id":JOB, "status":"running"}}),
        json!({"task":{"id":JOB, "status":"succeeded", "content":{"url":VIDEO_URL}, "duration":5,
            "usage":{"output_seconds":0, "completion_tokens":42}}}),
    ], json!({"task":{"id":FAILED_JOB, "status":"failed", "error":{"message":PRIVATE_ERROR}}})).await;
    let completed = assert_lifecycle(
        model,
        request(ImageEditInput::from_bytes("image/png", b"ref".as_slice()).unwrap()),
    )
    .await;
    assert_eq!(completed.usage.provider["output_seconds"], json!(0));
    assert_eq!(completed.usage.provider.len(), 1);
    assert_eq!(completed.usage.output_tokens_opt(), Some(42));
    assert!(completed.usage.input_tokens.is_unknown());
    assert!(completed.usage.total_tokens.is_unknown());
}
