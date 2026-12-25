use crate::request_target;
#[cfg(any(unix, windows))]
use std::ffi::OsString;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use wiremock::matchers::{body_json, header, method};
use wiremock::{Mock, MockServer, ResponseTemplate};

use async_trait::async_trait;
use futures::StreamExt;
use serde_json::{Value, json};
use siumai_core::{
    CallOptions, ContentPart, EmbeddingModel, EmbeddingRequest, Error, ErrorDetail, ErrorKind,
    ImageModel, ImageRequest, LanguageCompletionReason, LanguageModel, LanguageRequest,
    LanguageStreamEvent, LanguageTermination, MediaData, Message, Model, ModelFamily, ModelId,
    ModelLookupError, Provider, ReasoningEffort, ReplayDomain, ReplayDomainId, ResourceKind,
    StreamTerminal, StructuredOutputSpec, ToolChoice, ToolSpec, TypedProviderOptions,
    UpstreamSupportStatus, UsageValue, VerifiedFidelity,
};
use siumai_transport::{EndpointConfig, NoAuth, ProviderHttpTransportSettings, RetryPolicy};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};

use super::provider::env_access_token_credential;
use super::*;

const PROJECT: &str = "test-project";
const REGION: &str = "us-central1";
const PUBLISHER: &str = "/v1/projects/test-project/locations/us-central1/publishers/google";
const EXPRESS_PUBLISHER: &str = "/v1/publishers/google";
const FUTURE_MODEL: &str = "vertex-future-99.1";
const TOKEN: &str = "test-vertex-bearer";
const KEY: &str = "test-vertex-api-key";

fn standard(project: &str, location: &str) -> VertexGeminiProviderBuilder {
    VertexGeminiProvider::builder()
        .with_project_location(project, location)
        .with_bearer_token(TOKEN)
}

#[tokio::test]
async fn vertex_veo_polls_the_publisher_model_and_decodes_cloud_storage_video() {
    use siumai_core::{ImageEditInput, VideoJobState, VideoModel, VideoRequest};

    let server = MockServer::start().await;
    let model_id = crate::VEO_3_1_GENERATE_001;
    let name = format!(
        "projects/{PROJECT}/locations/{REGION}/publishers/google/models/{model_id}/operations/op-1"
    );
    Mock::given(method("POST"))
        .and(request_target(format!("{PUBLISHER}/models/{model_id}:predictLongRunning")))
        .and(body_json(json!({"instances": [{
            "prompt": "A paper boat", "image": {"gcsUri": "gs://test-bucket/boat.png", "mimeType": "image/png"}
        }], "parameters": {"generateAudio": false}})))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_bytes(json!({"name": name, "done": false}).to_string()),
        )
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(request_target(format!(
            "{PUBLISHER}/models/{model_id}:fetchPredictOperation"
        )))
        .and(body_json(json!({"operationName": name})))
        .respond_with(
            ResponseTemplate::new(200).set_body_bytes(
                json!({"name": name, "done": true, "response": {
                    "videos": [{"gcsUri": "gs://test-bucket/boat.mp4", "mimeType": "video/mp4"}]
                }})
                .to_string(),
            ),
        )
        .expect(1)
        .mount(&server)
        .await;
    let provider = local_provider(
        &server,
        PUBLISHER,
        VertexGeminiCredential::access_token(TOKEN),
    );
    let model = provider.video(model_id).unwrap();
    let config = VertexVeoOptions(crate::GeminiVeoConfig::new().with_generate_audio(false));
    let call = CallOptions::default()
        .with_provider_options_for(&model, &config)
        .unwrap();
    let request = VideoRequest::new("A paper boat")
        .unwrap()
        .with_reference_image(
            ImageEditInput::from_url("image/png", "gs://test-bucket/boat.png").unwrap(),
        );
    let running = model.submit_video(request, call).await.unwrap();
    assert_eq!(running.state, VideoJobState::Running);
    let finished = model
        .video_status(&running.id, CallOptions::default())
        .await
        .unwrap();
    assert_eq!(finished.state, VideoJobState::Succeeded);
    assert_eq!(
        finished.videos[0].data,
        MediaData::Url("gs://test-bucket/boat.mp4".to_string())
    );
    server.verify().await;
}

#[test]
fn vertex_model_lifecycle_uses_the_cloud_catalog() {
    use siumai_core::ModelLifecycle;

    let provider = standard(PROJECT, REGION).build().unwrap();
    let catalog = provider.profile().catalog().unwrap();
    for (model, expected) in [
        (crate::GEMINI_HELIUM, ModelLifecycle::Active),
        (
            crate::GEMINI_4_ARGON,
            ModelLifecycle::Deprecated {
                replacement: Some(ModelId::new(crate::GEMINI_4_CARBON).unwrap()),
            },
        ),
        (crate::GEMINI_4_HYDROGEN, ModelLifecycle::Active),
        (
            crate::GEMINI_3_6_FLASH,
            ModelLifecycle::Deprecated {
                replacement: Some(ModelId::new(crate::GEMINI_4_HYDROGEN).unwrap()),
            },
        ),
        (
            crate::GEMINI_3_7_FLASH,
            ModelLifecycle::Deprecated {
                replacement: Some(ModelId::new(crate::GEMINI_4_HYDROGEN).unwrap()),
            },
        ),
    ] {
        let row = catalog
            .iter()
            .find(|row| row.model().as_str() == model)
            .unwrap();
        assert_eq!(row.lifecycle(), &expected);
        assert_eq!(
            row.evidence().verified_at().value().to_string(),
            "2026-12-21"
        );
    }
    assert!(provider.language(FUTURE_MODEL).is_ok());
}

fn custom_replay(id: &str) -> ReplayDomain {
    ReplayDomain::custom(ReplayDomainId::new(id).unwrap())
}

fn local_provider(
    server: &MockServer,
    publisher: &str,
    credential: VertexGeminiCredential,
) -> VertexGeminiProvider {
    local_provider_builder(format!("{}{publisher}", server.uri()), credential)
        .build()
        .unwrap()
}

fn local_provider_builder(
    base_url: String,
    credential: VertexGeminiCredential,
) -> VertexGeminiProviderBuilder {
    VertexGeminiProvider::builder()
        .with_endpoint(EndpointConfig::local_explicit(base_url).unwrap())
        .with_auth(credential.into_auth().unwrap())
        .with_replay_domain(custom_replay("vertex-test-audience"))
}

async fn read_http_request(reader: &mut BufReader<TcpStream>) -> (String, Vec<u8>) {
    let mut head = String::new();
    loop {
        let offset = head.len();
        assert!(reader.read_line(&mut head).await.unwrap() > 0);
        if &head[offset..] == "\r\n" {
            break;
        }
    }
    let length: usize = request_header(&head, "content-length")
        .unwrap()
        .parse()
        .unwrap();
    assert!(length < 4096);
    let mut body = vec![0; length];
    reader.read_exact(&mut body).await.unwrap();
    (head, body)
}

fn request_header<'a>(head: &'a str, key: &str) -> Option<&'a str> {
    head.lines().find_map(|line| {
        let (name, value) = line.split_once(':')?;
        name.eq_ignore_ascii_case(key).then(|| value.trim())
    })
}

#[test]
fn official_endpoints_and_profiles_follow_vertex_addressing() {
    for (location, host) in [
        ("global", "aiplatform.googleapis.com"),
        (REGION, "us-central1-aiplatform.googleapis.com"),
        (
            "asia-northeast1",
            "asia-northeast1-aiplatform.googleapis.com",
        ),
        ("eu", "aiplatform.eu.rep.googleapis.com"),
        ("us", "aiplatform.us.rep.googleapis.com"),
    ] {
        let provider = standard(PROJECT, location).build().unwrap();
        let endpoint = provider.endpoint();
        assert!(endpoint.policy().official_origin().is_some());
        assert_eq!(endpoint.audience().host(), host);
        assert_eq!(
            endpoint.expose_base_url().as_str(),
            format!("https://{host}/v1/projects/{PROJECT}/locations/{location}/publishers/google")
        );
        let claims = provider.profile().verified_claims().unwrap();
        assert_eq!(claims.len(), 4);
        assert!(
            claims
                .iter()
                .all(|claim| claim.fidelity() == VerifiedFidelity::Native)
        );
        for claim in claims {
            let status = if claim.scope().family() == ModelFamily::Image {
                UpstreamSupportStatus::Retired
            } else {
                UpstreamSupportStatus::Active
            };
            assert_eq!(claim.evidence().upstream().support_status(), Some(status));
        }
    }
    let express = VertexGeminiProvider::builder()
        .with_express_api_key(KEY)
        .build()
        .unwrap();
    assert_eq!(
        express.endpoint().expose_base_url().as_str(),
        "https://aiplatform.googleapis.com/v1/publishers/google"
    );
    assert_eq!(express.profile().verified_claims().unwrap().len(), 1);
    assert_eq!(
        express.registration().families().collect::<Vec<_>>(),
        [ModelFamily::Language]
    );
    assert!(matches!(
        express.embedding(FUTURE_MODEL),
        Err(ModelLookupError::UnsupportedFamily {
            family: ModelFamily::Embedding,
            ..
        })
    ));
    assert!(matches!(
        express.image(FUTURE_MODEL),
        Err(ModelLookupError::UnsupportedFamily {
            family: ModelFamily::Image,
            ..
        })
    ));
}

#[test]
fn project_ids_are_path_segments_and_distinct_replay_callers() {
    for (project, segment) in [
        ("my-project-123", "my-project-123"),
        ("123456789012", "123456789012"),
        ("example.com:my-project", "example.com%3Amy-project"),
        (
            "cloud.example.com:my-project",
            "cloud.example.com%3Amy-project",
        ),
    ] {
        let provider = standard(project, REGION).build().unwrap();
        assert_eq!(
            provider.endpoint().expose_base_url().path(),
            format!("/v1/projects/{segment}/locations/{REGION}/publishers/google")
        );
    }
    let model = |project, region| {
        standard(project, region)
            .build()
            .unwrap()
            .language(FUTURE_MODEL)
            .unwrap()
    };
    let scoped = model("example.com:my-project", REGION);
    let scope = scoped.descriptor().scope();
    let same = model("example.com:my-project", REGION);
    assert!(scope.shares_replay_domain(same.descriptor().scope()));
    for distinct in [
        model("example.org:my-project", REGION),
        model("example.com:my-project", "global"),
        model("my-project", REGION),
    ] {
        assert!(!scope.shares_replay_domain(distinct.descriptor().scope()));
    }
}

#[test]
fn unsafe_endpoint_and_model_segments_fail_during_local_construction() {
    for project in [
        "",
        ".",
        "..",
        "a/b",
        r"a\b",
        "a%2fb",
        "a?b",
        "a#b",
        " my-project",
        "my-project\r",
        "-my-project",
        "example..com:my-project",
        ".example.com:my-project",
        "example.com.:my-project",
        "example.-com:my-project",
        "example.com:-my-project",
        "example.com:my-project-",
        "example.com:my/project",
        r"example.com:my\project",
        "example.com:my%2fproject",
        "example.com:my?project",
        "example.com:my#project",
        "example.com:my project",
        "example.com:my\0project",
        "example.com:my:project",
        "example.com_my-project",
        "项目",
        &"p".repeat(64),
    ] {
        assert!(matches!(
            standard(project, REGION).build(),
            Err(VertexGeminiConfigError::Endpoint(
                VertexGeminiEndpointError::InvalidProject
            ))
        ));
    }
    for location in [
        "",
        "-global",
        "global-",
        "Global",
        "a.b",
        "a/b",
        "global:443",
        "a@b",
        "a%2fb",
        "地区",
        &"l".repeat(53),
    ] {
        assert!(matches!(
            standard(PROJECT, location).build(),
            Err(VertexGeminiConfigError::Endpoint(
                VertexGeminiEndpointError::InvalidLocation
            ))
        ));
    }
    let provider = standard("123456789012", REGION).build().unwrap();
    for model in [
        ".",
        "..",
        "models/id",
        "future?key=q",
        "future:predict",
        r"a\b",
        "a%2fb",
        &"m".repeat(257),
    ] {
        assert!(matches!(
            provider.language(model),
            Err(ModelLookupError::InvalidModelReference { .. })
        ));
        assert!(matches!(
            provider.embedding(model),
            Err(ModelLookupError::InvalidModelReference { .. })
        ));
        assert!(matches!(
            provider.image(model),
            Err(ModelLookupError::InvalidModelReference { .. })
        ));
    }
}

#[test]
fn endpoint_modes_enforce_credential_and_replay_provenance() {
    let endpoint = || {
        EndpointConfig::public_custom("https://vertex.example.invalid/v1/publishers/google")
            .unwrap()
    };
    assert!(matches!(
        standard(PROJECT, REGION)
            .with_endpoint(endpoint())
            .with_replay_domain(custom_replay("gateway"))
            .build(),
        Err(VertexGeminiConfigError::CustomEndpointRequiresExplicitAuth)
    ));
    assert!(matches!(
        VertexGeminiProvider::builder()
            .with_express_api_key(KEY)
            .with_endpoint(endpoint())
            .with_replay_domain(custom_replay("gateway"))
            .build(),
        Err(VertexGeminiConfigError::CustomEndpointRequiresExplicitAuth)
    ));
    assert!(matches!(
        VertexGeminiProvider::builder()
            .with_endpoint(endpoint())
            .with_auth(Arc::new(NoAuth))
            .build(),
        Err(VertexGeminiConfigError::CustomEndpointRequiresReplayDomain)
    ));
    let official = ReplayDomain::official(ReplayDomainId::new(VERTEX_GEMINI_PROVIDER_ID).unwrap());
    assert!(matches!(
        VertexGeminiProvider::builder()
            .with_endpoint(endpoint())
            .with_auth(Arc::new(NoAuth))
            .with_replay_domain(official)
            .build(),
        Err(VertexGeminiConfigError::ReplayAudienceMismatch)
    ));
    assert!(matches!(
        standard(PROJECT, REGION)
            .with_replay_domain(custom_replay("gateway"))
            .build(),
        Err(VertexGeminiConfigError::ReplayAudienceMismatch)
    ));
    assert!(matches!(
        VertexGeminiProvider::builder()
            .with_express_api_key(KEY)
            .with_bearer_token(TOKEN)
            .build(),
        Err(VertexGeminiConfigError::CredentialEndpointMismatch)
    ));
    assert!(matches!(
        VertexGeminiProvider::builder()
            .with_express_api_key(KEY)
            .with_project_location(PROJECT, REGION)
            .build(),
        Err(VertexGeminiConfigError::CredentialEndpointMismatch)
    ));

    let custom = VertexGeminiProvider::builder()
        .with_endpoint(endpoint())
        .with_auth(Arc::new(NoAuth))
        .with_replay_domain(custom_replay("gateway"))
        .build()
        .unwrap();
    assert!(custom.endpoint().policy().requires_tls());
    assert!(custom.profile().verified_claims().is_none());
    assert_eq!(custom.profile().generic_claims().unwrap().len(), 4);
}

#[test]
fn credentials_validate_and_redact_static_material() {
    let access_token = VertexGeminiAccessToken::new(TOKEN).unwrap();
    assert!(!format!("{access_token:?}").contains(TOKEN));
    let credential = VertexGeminiCredential::access_token(TOKEN);
    assert!(!format!("{credential:?}").contains(TOKEN));
    let credential = VertexGeminiCredential::express_api_key(KEY);
    assert!(!format!("{credential:?}").contains(KEY));
    let express = VertexGeminiProvider::builder().with_express_api_key(KEY);
    assert!(!format!("{express:?}").contains(KEY));
    assert!(!format!("{:?}", express.build().unwrap()).contains(KEY));
    let bearer = standard(PROJECT, REGION);
    assert!(!format!("{bearer:?}").contains(TOKEN));
    assert!(!format!("{:?}", bearer.build().unwrap()).contains(TOKEN));

    for invalid in [
        "",
        " ",
        "canary secret",
        "canary\r\nsecret",
        "cánary",
        "canary=secret",
        "=",
        &"t".repeat(16 * 1024 + 1),
    ] {
        let error = VertexGeminiProvider::builder()
            .with_project_location(PROJECT, REGION)
            .with_bearer_token(invalid)
            .build()
            .unwrap_err();
        assert!(matches!(
            error,
            VertexGeminiConfigError::Credential(VertexGeminiCredentialError::InvalidAccessToken)
        ));
        assert!(!format!("{error:?} {error}").contains("canary"));
    }
    for invalid in [
        "",
        "canary secret",
        "canary\nsecret",
        "cánary",
        &"k".repeat(16 * 1024 + 1),
    ] {
        let error = VertexGeminiProvider::builder()
            .with_express_api_key(invalid)
            .build()
            .unwrap_err();
        assert!(matches!(
            error,
            VertexGeminiConfigError::Credential(VertexGeminiCredentialError::InvalidApiKey)
        ));
        assert!(!format!("{error:?} {error}").contains("canary"));
    }
    assert!(VertexGeminiAccessToken::new("ya29.Example_+/-~=").is_ok());
}

#[test]
fn registry_registration_preserves_identity_and_future_model_ids() {
    let provider = standard(PROJECT, REGION).build().unwrap();
    let registration = provider.registration();
    assert_eq!(provider.provider_id().as_str(), VERTEX_GEMINI_PROVIDER_ID);
    assert_eq!(registration.provider_id(), provider.provider_id());
    assert_eq!(
        registration.families().collect::<Vec<_>>(),
        [
            ModelFamily::Language,
            ModelFamily::Embedding,
            ModelFamily::Image,
            ModelFamily::Video,
        ]
    );
    let future_id = ModelId::new("private-Future_3.9@20261206").unwrap();
    for (family, descriptor) in [
        (
            ModelFamily::Language,
            registration
                .language_model(future_id.clone())
                .unwrap()
                .descriptor()
                .clone(),
        ),
        (
            ModelFamily::Embedding,
            registration
                .embedding_model(future_id.clone())
                .unwrap()
                .descriptor()
                .clone(),
        ),
        (
            ModelFamily::Image,
            registration
                .image_model(future_id.clone())
                .unwrap()
                .descriptor()
                .clone(),
        ),
    ] {
        assert_eq!(descriptor.model(), &future_id);
        assert_eq!(descriptor.scope(), registration.scope(family).unwrap());
        assert_eq!(descriptor.scope().platform().unwrap().as_str(), "vertex-ai");
    }
    assert_eq!(
        provider
            .language(future_id.as_str())
            .unwrap()
            .descriptor()
            .instance_id(),
        registration
            .language_model(future_id)
            .unwrap()
            .descriptor()
            .instance_id(),
    );
    assert!(matches!(
        registration.language_model(ModelId::new("models/future").unwrap()),
        Err(ModelLookupError::InvalidModelReference { .. })
    ));
}

#[test]
fn environment_runs_in_subprocesses() {
    const CASE: &str = "SIUMAI_VERTEX_ENV_TEST_CASE";
    if let Ok(case) = std::env::var(CASE) {
        match case.as_str() {
            "fallback" | "primary" | "global" => {
                let provider = VertexGeminiProvider::from_env().unwrap();
                let location = match case.as_str() {
                    "fallback" => "europe-west4",
                    "primary" => REGION,
                    _ => "global",
                };
                assert_eq!(
                    provider.endpoint().expose_base_url().path(),
                    format!("/v1/projects/{PROJECT}/locations/{location}/publishers/google")
                );
            }
            "express" => {
                let provider = VertexGeminiProviderBuilder::from_env()
                    .unwrap()
                    .build()
                    .unwrap();
                assert_eq!(
                    provider.endpoint().expose_base_url().path(),
                    EXPRESS_PUBLISHER
                );
            }
            "missing-project" => assert!(matches!(
                VertexGeminiProvider::from_env(),
                Err(VertexGeminiConfigError::MissingProject)
            )),
            "missing-token" => assert!(matches!(
                VertexGeminiProvider::from_env(),
                Err(VertexGeminiConfigError::MissingAccessToken)
            )),
            "invalid-token" => assert!(matches!(
                VertexGeminiProvider::from_env(),
                Err(VertexGeminiConfigError::Credential(
                    VertexGeminiCredentialError::InvalidAccessToken
                ))
            )),
            "non-unicode" => assert!(matches!(
                VertexGeminiProviderBuilder::from_env(),
                Err(VertexGeminiConfigError::InvalidEnvironmentVariable(
                    "GOOGLE_VERTEX_API_KEY"
                ))
            )),
            _ => panic!("unknown environment test case"),
        }
        return;
    }

    let child = |case: &str| {
        let mut command = Command::new(std::env::current_exe().unwrap());
        command.args(["--exact", "vertex::tests::environment_runs_in_subprocesses"]);
        for name in [
            "GOOGLE_VERTEX_PROJECT",
            "GOOGLE_CLOUD_PROJECT",
            "GOOGLE_VERTEX_LOCATION",
            "GOOGLE_CLOUD_LOCATION",
            "GOOGLE_VERTEX_ACCESS_TOKEN",
            "GOOGLE_VERTEX_API_KEY",
        ] {
            command.env_remove(name);
        }
        command.env(CASE, case);
        command
    };
    let cases: &[(&str, &[(&str, &str)])] = &[
        (
            "fallback",
            &[
                ("GOOGLE_CLOUD_PROJECT", PROJECT),
                ("GOOGLE_CLOUD_LOCATION", "europe-west4"),
                ("GOOGLE_VERTEX_ACCESS_TOKEN", TOKEN),
            ],
        ),
        (
            "primary",
            &[
                ("GOOGLE_VERTEX_PROJECT", PROJECT),
                ("GOOGLE_CLOUD_PROJECT", "other-project"),
                ("GOOGLE_VERTEX_LOCATION", REGION),
                ("GOOGLE_CLOUD_LOCATION", "europe-west4"),
                ("GOOGLE_VERTEX_ACCESS_TOKEN", TOKEN),
            ],
        ),
        (
            "global",
            &[
                ("GOOGLE_VERTEX_PROJECT", PROJECT),
                ("GOOGLE_VERTEX_ACCESS_TOKEN", TOKEN),
            ],
        ),
        (
            "express",
            &[
                ("GOOGLE_VERTEX_API_KEY", KEY),
                ("GOOGLE_VERTEX_PROJECT", "invalid path"),
            ],
        ),
        ("missing-project", &[]),
        ("missing-token", &[("GOOGLE_CLOUD_PROJECT", PROJECT)]),
        (
            "invalid-token",
            &[
                ("GOOGLE_VERTEX_PROJECT", PROJECT),
                ("GOOGLE_VERTEX_ACCESS_TOKEN", ""),
            ],
        ),
    ];
    for &(case, variables) in cases {
        assert_child(case, child(case).envs(variables.iter().copied()));
    }
    #[cfg(any(unix, windows))]
    assert_child(
        "non-unicode",
        child("non-unicode").env("GOOGLE_VERTEX_API_KEY", invalid_unicode()),
    );
}

fn assert_child(case: &str, command: &mut Command) {
    let result = command.output().unwrap();
    assert!(
        result.status.success(),
        "{case}: {}{}",
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );
    assert!(String::from_utf8_lossy(&result.stdout).contains("1 passed"));
}

#[cfg(windows)]
fn invalid_unicode() -> OsString {
    use std::os::windows::ffi::OsStringExt;
    OsString::from_wide(&[0xd800])
}

#[cfg(unix)]
fn invalid_unicode() -> OsString {
    use std::os::unix::ffi::OsStringExt;
    OsString::from_vec(vec![0xff])
}

#[tokio::test]
async fn environment_token_source_rotates_on_the_same_http_connection() {
    let current_token = Arc::new(Mutex::new(Some(TOKEN.to_owned())));
    // Read from a fixture instead of mutating process-wide environment variables.
    let credential = env_access_token_credential({
        let current_token = current_token.clone();
        move || Ok(current_token.lock().unwrap().clone())
    })
    .unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base_url = format!("http://{}{PUBLISHER}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move {
        let (socket, _) = listener.accept().await.unwrap();
        let mut reader = BufReader::new(socket);
        let body = generated_response(json!([{"text": "ok"}])).to_string();
        let response = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        for token in [TOKEN, "rotated-vertex-token"] {
            let (head, _) = read_http_request(&mut reader).await;
            assert!(head.starts_with(&format!(
                "POST {PUBLISHER}/models/{FUTURE_MODEL}:generateContent HTTP/1.1"
            )));
            assert_eq!(
                request_header(&head, "authorization"),
                Some(format!("Bearer {token}").as_str())
            );
            reader
                .get_mut()
                .write_all(response.as_bytes())
                .await
                .unwrap();
        }
    });
    let provider = local_provider_builder(base_url, credential)
        .with_http_transport_settings(
            ProviderHttpTransportSettings::default()
                .with_call_timeout(Duration::from_secs(5))
                .unwrap(),
        )
        .build()
        .unwrap();
    let model = provider.language(FUTURE_MODEL).unwrap();
    let request = LanguageRequest::new(vec![Message::user("hello")]);
    for token in [TOKEN, "rotated-vertex-token"] {
        *current_token.lock().unwrap() = Some(token.to_owned());
        let response = model
            .generate(request.clone(), CallOptions::default())
            .await
            .unwrap();
        assert_eq!(response.output_text().as_deref(), Some("ok"));
    }
    server.await.unwrap();
    *current_token.lock().unwrap() = None;
    let error = model
        .generate(request, CallOptions::default())
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Authentication);
}

#[test]
fn native_thought_replay_matches_platform_project_and_location() {
    use siumai_protocol_gemini::generate_content::{
        GenerateContentLanguageConfig, decode_language_response, encode_language_request,
    };

    let developer =
        crate::GeminiProvider::builder(crate::GeminiCredential::api_key("developer-test-key"))
            .build()
            .unwrap()
            .generate_content(FUTURE_MODEL)
            .unwrap();
    let vertex = standard(PROJECT, REGION)
        .build()
        .unwrap()
        .language(FUTURE_MODEL)
        .unwrap();
    let same_project = standard(PROJECT, REGION)
        .build()
        .unwrap()
        .language(FUTURE_MODEL)
        .unwrap();
    let other_project = standard("other-project", REGION)
        .build()
        .unwrap()
        .language(FUTURE_MODEL)
        .unwrap();
    let other_region = standard(PROJECT, "global")
        .build()
        .unwrap()
        .language(FUTURE_MODEL)
        .unwrap();
    let express = || {
        VertexGeminiProvider::builder()
            .with_express_api_key(KEY)
            .build()
            .unwrap()
            .language(FUTURE_MODEL)
            .unwrap()
    };
    let express_a = express();
    let express_clone = express_a.clone();
    let express_b = express();
    let custom = |label: &str| {
        VertexGeminiProvider::builder()
            .with_endpoint(
                EndpointConfig::public_custom(
                    "https://vertex.example.invalid/v1/publishers/google",
                )
                .unwrap(),
            )
            .with_auth(Arc::new(NoAuth))
            .with_replay_domain(custom_replay(label))
            .build()
            .unwrap()
            .language(FUTURE_MODEL)
            .unwrap()
    };
    let custom_a = custom("account-a");
    let custom_b = custom("account-b");

    let response = generated_response(
        json!([{"text": "signed", "thought": true, "thoughtSignature": "c2ln"}]),
    )
    .to_string();
    let replay_from = |source: &VertexGeminiLanguageModel| {
        let message = decode_language_response(
            response.as_bytes(),
            source.descriptor().scope(),
            source.model_id(),
        )
        .unwrap()
        .into_result()
        .unwrap()
        .project_assistant_history()
        .into_message()
        .unwrap();
        LanguageRequest::new(vec![
            Message::user("begin"),
            message,
            Message::user("continue"),
        ])
    };
    let encode = |request: &LanguageRequest, target: &VertexGeminiLanguageModel| {
        encode_language_request(
            request,
            target.model_id(),
            target.descriptor().scope(),
            &GenerateContentLanguageConfig::new(),
        )
    };
    let vertex_history = replay_from(&vertex);
    assert_eq!(
        encode(&vertex_history, &same_project).unwrap()["contents"][1]["parts"][0]["thoughtSignature"],
        "c2ln"
    );
    assert!(encode(&replay_from(&express_a), &express_clone).is_ok());
    for (request, target) in [
        (&vertex_history, &developer),
        (&vertex_history, &other_project),
        (&vertex_history, &other_region),
        (&vertex_history, &express_a),
        (&vertex_history, &custom_a),
        (&replay_from(&developer), &vertex),
        (&replay_from(&express_a), &express_b),
        (&replay_from(&custom_a), &custom_b),
    ] {
        assert_eq!(
            encode(request, target).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
    }
}

fn generated_response(parts: Value) -> Value {
    json!({
        "responseId": "vertex-response",
        "candidates": [{"index": 0, "content": {"role": "model", "parts": parts}, "finishReason": "STOP"}]
    })
}

fn tool_schema() -> Value {
    json!({"type": "object", "properties": {"key": {"type": "string"}}, "required": ["key"]})
}

fn lookup_tool() -> ToolSpec {
    ToolSpec::new(
        "lookup",
        Some("Find an item by key".to_owned()),
        tool_schema(),
    )
    .unwrap()
}

#[tokio::test]
async fn generate_uses_vertex_publisher_wire_for_media_and_function_tools() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(request_target(format!("{PUBLISHER}/models/{FUTURE_MODEL}:generateContent")))
        .and(header("authorization", "Bearer test-vertex-bearer"))
        .and(|request: &wiremock::Request| !request.headers.contains_key("x-goog-api-key"))
        .and(header("accept", "application/json"))
        .and(body_json(json!({
            "contents": [{"role": "user", "parts": [
                {"text": "look up this image"},
                {"inlineData": {"mimeType": "image/png", "data": "aW1hZ2U="}}
            ]}],
            "tools": [{"functionDeclarations": [{
                "name": "lookup",
                "parametersJsonSchema": tool_schema(),
            }]}],
            "toolConfig": {"functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": ["lookup"]}}
        })))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "application/json")
                .insert_header("x-goog-request-id", "vertex-http-request")
                .set_body_bytes(generated_response(json!([
            {"functionCall": {"id": "call-1", "name": "lookup", "args": {"key": "image"}}, "thoughtSignature": "c2ln"}
        ])).to_string()),
        )
        .expect(1)
        .mount(&server)
        .await;
    let provider = local_provider(
        &server,
        PUBLISHER,
        VertexGeminiCredential::access_token(TOKEN),
    );
    let model = provider
        .registration()
        .language_model(ModelId::new(FUTURE_MODEL).unwrap())
        .unwrap();
    let request = LanguageRequest::new(vec![
        Message::user_parts([
            ContentPart::text("look up this image"),
            ContentPart::image_bytes("image/png", "image"),
        ])
        .unwrap(),
    ])
    .with_tools([ToolSpec::new("lookup", None, tool_schema()).unwrap()])
    .with_tool_choice(ToolChoice::Named {
        name: "lookup".to_owned(),
    });
    let response = model
        .generate(request, CallOptions::default())
        .await
        .unwrap();
    assert_eq!(
        response.termination(),
        &LanguageTermination::Completed(LanguageCompletionReason::ToolCalls)
    );
    assert!(response.content().iter().any(|part| matches!(part, ContentPart::ToolCall(call)
        if call.id() == "call-1" && call.name() == "lookup" && call.arguments() == &json!({"key": "image"}))));
    assert!(
        response
            .content()
            .iter()
            .any(|part| matches!(part, ContentPart::ProviderOpaque(item)
        if item.provenance().matches_replay_target(model.descriptor().scope())))
    );
    assert_eq!(
        response.provider_metadata()["google.request_id"],
        "vertex-http-request"
    );
    server.verify().await;
}

#[tokio::test]
async fn structured_output_and_thinking_preserve_tool_suppression() {
    let server = MockServer::start().await;
    let schema =
        json!({"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]});
    Mock::given(method("POST"))
        .and(request_target(format!(
            "{PUBLISHER}/models/{FUTURE_MODEL}:generateContent"
        )))
        .and(header("authorization", "Bearer test-vertex-bearer"))
        .and(body_json(json!({
            "contents": [{"role": "user", "parts": [{"text": "hello"}]}],
            "generationConfig": {
                "topK": 20,
                "thinkingConfig": {"includeThoughts": true, "thinkingLevel": "LOW"},
                "responseFormat": [{"text": {"mimeType": "APPLICATION_JSON", "schema": schema}}],
            },
        })))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "application/json")
                .set_body_bytes(generated_response(json!([{"text": "{\"ok\":true}"}])).to_string()),
        )
        .expect(1)
        .mount(&server)
        .await;
    let provider = local_provider(
        &server,
        PUBLISHER,
        VertexGeminiCredential::access_token(TOKEN),
    );
    let model = provider.language(FUTURE_MODEL).unwrap();
    let settings = VertexGeminiGenerateContentOptions::new()
        .with_top_k(20)
        .with_thinking(GeminiGenerateContentThinking::new().with_include_thoughts(true))
        .with_google_search()
        .with_hosted_tool(GeminiGenerateContentHostedTool::GoogleMaps {
            enable_widget: Some(true),
        })
        .with_cached_content("projects/test-project/locations/us-central1/cachedContents/example");
    assert!(model.supports_tool_suppression());
    assert!(
        CallOptions::default()
            .with_provider_options_for(&model, &crate::GeminiGenerateContentOptions::new())
            .is_err()
    );
    let options = CallOptions::default().with_tools_disabled(true)
        .with_provider_options_for(&model, &settings).unwrap()
        .with_raw_provider_options_for(&model, json!({"tools": [{"googleSearch": {}}], "toolConfig": {"functionCallingConfig": {"mode": "ANY"}}})).unwrap();
    let request = LanguageRequest::new(vec![Message::user("hello")])
        .with_reasoning(ReasoningEffort::Low)
        .with_tools([lookup_tool()])
        .with_tool_choice(ToolChoice::Named {
            name: "lookup".to_owned(),
        })
        .with_structured_output(StructuredOutputSpec {
            name: "example".to_owned(),
            description: None,
            schema,
            strict: true,
        });
    let response = model.generate(request, options).await.unwrap();
    assert_eq!(response.output_text().as_deref(), Some("{\"ok\":true}"));
    server.verify().await;
}

#[tokio::test]
async fn vertex_hosted_tools_and_cache_reference_use_native_publisher_requests() {
    let server = MockServer::start().await;
    let path = format!("{PUBLISHER}/models/{FUTURE_MODEL}:generateContent");
    let stream_path = format!("{PUBLISHER}/models/{FUTURE_MODEL}:streamGenerateContent");
    let user_turn = json!({"role":"user","parts":[{"text":"hello"}]});
    let settings = json!([
        {"category":"HARM_CATEGORY_JAILBREAK","threshold":"BLOCK_ONLY_HIGH","method":"SEVERITY"},
        {"category":"HARM_CATEGORY_HARASSMENT","threshold":"BLOCK_MEDIUM_AND_ABOVE","method":"PROBABILITY"},
    ]);
    let config = json!({"mediaResolution":"MEDIA_RESOLUTION_HIGH"});
    let cache_name = "projects/123456789012/locations/us-central1/cachedContents/cache-example_1";
    let body = generated_response(json!([{"text":"answer"}]));
    Mock::given(method("POST"))
        .and(request_target(path.clone()))
        .and(body_json(json!({"contents":[user_turn],"tools":[{"googleSearch":{"blockingConfidence":"BLOCK_HIGH_AND_ABOVE"}}],"safetySettings":settings,"generationConfig":config})))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_bytes(body.to_string()),
        )
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(request_target(path.clone()))
        .and(body_json(
            json!({"contents":[user_turn],"tools":[{"googleSearch":{}}]}),
        ))
        .respond_with(ResponseTemplate::new(200).set_body_bytes(body.to_string()))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(request_target(path.clone()))
        .and(body_json(json!({"contents":[user_turn],"tools":[{"googleSearch":{"searchTypes":{"webSearch":{},"imageSearch":{}}}}]})))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_bytes(body.to_string()),
        )
        .expect(1)
        .mount(&server)
        .await;
    let code = json!({"executableCode":{"language":"PYTHON","code":"print(4)"}});
    let output = json!({"codeExecutionResult":{"outcome":"OUTCOME_OK","output":"4\n"}});
    Mock::given(method("POST"))
        .and(request_target(path.clone()))
        .and(body_json(
            json!({"contents":[user_turn],"tools":[{"codeExecution":{}}]}),
        ))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_bytes(generated_response(json!([code,output,{"text":"4"}])).to_string()),
        )
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(request_target(path.clone()))
        .and(body_json(
            json!({"contents":[user_turn],"tools":[{"urlContext":{}}]}),
        ))
        .respond_with(ResponseTemplate::new(200).set_body_bytes(body.to_string()))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(request_target(path))
        .and(body_json(
            json!({"contents":[user_turn],"tools":[{"googleMaps":{"enableWidget":false}}]}),
        ))
        .respond_with(ResponseTemplate::new(200).set_body_bytes(body.to_string()))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(request_target(format!("{stream_path}?alt=sse")))
        .and(body_json(json!({"contents":[user_turn],"cachedContent":cache_name,"safetySettings":settings,"generationConfig":config})))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_bytes(format!("data: {body}\n\n")),
        )
        .expect(1)
        .mount(&server)
        .await;

    let model = local_provider_builder(
        format!("{}{PUBLISHER}", server.uri()),
        VertexGeminiCredential::access_token(TOKEN),
    )
    .with_generate_content_defaults(VertexGeminiGenerateContentOptions::new().with_google_search())
    .build()
    .unwrap()
    .language(FUTURE_MODEL)
    .unwrap();
    let settings = VertexGeminiGenerateContentOptions::new()
        .with_media_resolution(GeminiGenerateContentMediaResolution::High)
        .with_safety_setting(
            GeminiGenerateContentSafetySetting::new(
                GeminiGenerateContentHarmCategory::Jailbreak,
                GeminiGenerateContentHarmBlockThreshold::BlockOnlyHigh,
            )
            .with_method(GeminiGenerateContentHarmBlockMethod::Severity),
        )
        .with_safety_setting(
            GeminiGenerateContentSafetySetting::new(
                GeminiGenerateContentHarmCategory::Harassment,
                GeminiGenerateContentHarmBlockThreshold::BlockMediumAndAbove,
            )
            .with_method(GeminiGenerateContentHarmBlockMethod::Probability),
        );
    let request = LanguageRequest::new(vec![Message::user("hello")]);
    let call = |options: &VertexGeminiGenerateContentOptions| {
        CallOptions::default()
            .with_provider_options_for(&model, options)
            .unwrap()
    };
    for options in [
        VertexGeminiGenerateContentOptions::new(),
        VertexGeminiGenerateContentOptions::new()
            .with_google_search_types(GeminiGenerateContentSearchTypes::WebAndImage),
        settings.clone().with_google_search_blocking_confidence(
            GeminiGenerateContentPhishBlockThreshold::BlockHighAndAbove,
        ),
        VertexGeminiGenerateContentOptions::new().with_url_context(),
        VertexGeminiGenerateContentOptions::new().with_hosted_tool(
            GeminiGenerateContentHostedTool::GoogleMaps {
                enable_widget: Some(false),
            },
        ),
    ] {
        assert_eq!(
            model
                .generate(request.clone(), call(&options))
                .await
                .unwrap()
                .output_text()
                .as_deref(),
            Some("answer")
        );
    }
    let response = model
        .generate(
            request.clone(),
            call(&VertexGeminiGenerateContentOptions::new().with_code_execution()),
        )
        .await
        .unwrap();
    let opaque = response
        .content()
        .iter()
        .filter_map(|part| match part {
            ContentPart::ProviderOpaque(item) => Some(item),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(
        opaque.iter().map(|item| item.data()).collect::<Vec<_>>(),
        [&code, &output]
    );
    assert!(opaque.iter().all(|item| {
        item.provenance()
            .matches_replay_target(model.descriptor().scope())
    }));
    let events = model
        .stream(
            request,
            call(
                &settings
                    .with_hosted_tools([])
                    .with_cached_content(cache_name),
            ),
        )
        .await
        .unwrap()
        .collect::<Vec<_>>()
        .await;
    assert!(
        matches!(events.last().and_then(LanguageStreamEvent::terminal), Some(StreamTerminal::Completed { response }) if response.output_text().as_deref() == Some("answer"))
    );
    server.verify().await;
}

#[tokio::test]
async fn vertex_google_search_conflicts_are_rejected_before_transport() {
    let server = MockServer::start().await;
    let path = format!("{PUBLISHER}/models/{FUTURE_MODEL}:generateContent");
    Mock::given(method("POST"))
        .and(request_target(path))
        .respond_with(ResponseTemplate::new(200))
        .expect(0)
        .mount(&server)
        .await;
    let model = local_provider(
        &server,
        PUBLISHER,
        VertexGeminiCredential::access_token(TOKEN),
    )
    .language(FUTURE_MODEL)
    .unwrap();
    let settings = VertexGeminiGenerateContentOptions::new().with_google_search();
    let prompt = LanguageRequest::new(vec![Message::user("hello")]).with_tools([lookup_tool()]);
    let call = CallOptions::default()
        .with_provider_options_for(&model, &settings)
        .unwrap();
    assert_eq!(
        model.generate(prompt, call).await.unwrap_err().kind(),
        ErrorKind::Unsupported
    );
    for invalid in [
        settings.clone().with_code_execution(),
        settings.with_url_context(),
    ] {
        assert!(
            matches!(invalid.validate(), Err(siumai_core::ProviderOptionError::Rejected { path, .. }) if path == "hostedTools")
        );
    }
    server.verify().await;
}

#[test]
fn vertex_validation_checks_cache_scope_syntax_and_unique_controls() {
    for valid in [
        "projects/my-project/locations/us-central1/cachedContents/Ab_12-xy",
        "projects/123456789012/locations/global/cachedContents/1234567890123",
    ] {
        let options = VertexGeminiGenerateContentOptions::new().with_cached_content(valid);
        options.validate().unwrap();
        assert!(!format!("{options:?}").contains(valid));
    }
    for invalid in [
        "cachedContents/demo",
        "projects/p/locations/global/cachedContents/demo",
        "projects/Test-project/locations/global/cachedContents/demo",
        "projects/domain.test:project/locations/global/cachedContents/demo",
        "projects/-test-project/locations/global/cachedContents/demo",
        "projects/my-project/locations/us-central1./cachedContents/demo",
        "projects/my-project/locations/us%2Fcentral1/cachedContents/demo",
        "projects/my-project/locations/US-central1/cachedContents/demo",
        "projects/my-project/locations/global/cachedContents/demo?x=sentinel",
        "projects/my-project/locations/global/cachedContents/demo#sentinel",
        "projects/my-project/locations/global/cachedContents/demo/sentinel",
        "projects/my-project/locations/global/cachedContents/demo\\sentinel",
        "projects/my-project/locations/global/cachedContents/..",
        "projects/my-project/locations/global/cachedContents/",
    ] {
        let options = VertexGeminiGenerateContentOptions::new().with_cached_content(invalid);
        assert!(
            matches!(options.validate(), Err(siumai_core::ProviderOptionError::Rejected { path, .. }) if path == "cachedContent")
        );
        assert!(!format!("{options:?}").contains(invalid));
    }
    let setting = GeminiGenerateContentSafetySetting::new(
        GeminiGenerateContentHarmCategory::Harassment,
        GeminiGenerateContentHarmBlockThreshold::Off,
    );
    let retired = VertexGeminiGenerateContentOptions::new().with_safety_setting(
        GeminiGenerateContentSafetySetting::new(
            GeminiGenerateContentHarmCategory::CivicIntegrity,
            GeminiGenerateContentHarmBlockThreshold::BlockOnlyHigh,
        ),
    );
    assert!(
        matches!(retired.validate(), Err(siumai_core::ProviderOptionError::Rejected { path, .. }) if path == "safetySettings")
    );
    assert!(
        VertexGeminiGenerateContentOptions::new()
            .with_safety_setting(setting)
            .with_safety_setting(setting)
            .validate()
            .is_err()
    );
    assert!(
        VertexGeminiGenerateContentOptions::new()
            .with_url_context()
            .with_url_context()
            .validate()
            .is_err()
    );
}

#[tokio::test]
async fn xhigh_thinking_uses_the_vertex_wire_and_preserves_conflict_validation() {
    let server = MockServer::start().await;
    let provider = local_provider(
        &server,
        PUBLISHER,
        VertexGeminiCredential::access_token(TOKEN),
    );
    let model = provider.language(FUTURE_MODEL).unwrap();
    Mock::given(method("POST"))
        .and(request_target(format!("{PUBLISHER}/models/{FUTURE_MODEL}:generateContent")))
        .and(body_json(json!({
            "contents": [{"role": "user", "parts": [{"text": "hello"}]}],
            "generationConfig": {"thinkingConfig": {"includeThoughts": true, "thinkingLevel": "XHIGH"}},
        })))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "application/json")
                .set_body_bytes(generated_response(json!([{"text": "hello"}])).to_string()),
        )
        .expect(1)
        .mount(&server)
        .await;
    let request =
        LanguageRequest::new(vec![Message::user("hello")]).with_reasoning(ReasoningEffort::XHigh);
    let settings = VertexGeminiGenerateContentOptions::new()
        .with_thinking(GeminiGenerateContentThinking::new().with_include_thoughts(true));
    let call = CallOptions::default()
        .with_provider_options_for(&model, &settings)
        .unwrap();
    model.generate(request.clone(), call).await.unwrap();

    let conflicting = VertexGeminiGenerateContentOptions::new()
        .with_thinking(GeminiGenerateContentThinking::new().with_budget(100));
    let call = CallOptions::default()
        .with_provider_options_for(&model, &conflicting)
        .unwrap();
    assert_eq!(
        model.generate(request, call).await.unwrap_err().kind(),
        ErrorKind::Configuration
    );
    assert_eq!(
        model
            .generate(
                LanguageRequest::new(vec![Message::user("hello")])
                    .with_reasoning(ReasoningEffort::Max),
                CallOptions::default(),
            )
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::Unsupported
    );
    server.verify().await;
}

#[test]
fn thinking_budget_range_and_exclusivity_are_checked_in_options_and_wire_encoding() {
    use siumai_protocol_gemini::generate_content::GenerateContentLanguageConfig;

    let model = standard(PROJECT, REGION)
        .build()
        .unwrap()
        .language(FUTURE_MODEL)
        .unwrap();
    let encode = |thinking: GeminiGenerateContentThinking| {
        encode_vertex_language_request(
            LanguageRequest::new(vec![Message::user("hello")]),
            model.model_id(),
            model.descriptor().scope(),
            &GenerateContentLanguageConfig::new().with_thinking(thinking.protocol_config()),
        )
    };
    for budget in [-1, 0, 100] {
        let thinking = GeminiGenerateContentThinking::new().with_budget(budget);
        assert!(
            VertexGeminiGenerateContentOptions::new()
                .with_thinking(thinking)
                .validate()
                .is_ok()
        );
        assert_eq!(
            encode(thinking).unwrap()["generationConfig"]["thinkingConfig"],
            json!({"thinkingBudget": budget})
        );
    }
    for (thinking, reason) in [
        (
            GeminiGenerateContentThinking::new().with_budget(-2),
            "at least -1",
        ),
        (
            GeminiGenerateContentThinking::new()
                .with_budget(-1)
                .with_level(GeminiGenerateContentThinkingLevel::Low),
            "mutually exclusive",
        ),
    ] {
        let settings = VertexGeminiGenerateContentOptions::new().with_thinking(thinking);
        let typed = settings.validate().unwrap_err();
        assert!(typed.to_string().contains(reason));
        assert!(
            CallOptions::default()
                .with_provider_options_for(&model, &settings)
                .is_err()
        );
        assert_eq!(
            decode_language_options(serde_json::to_value(settings).unwrap()).unwrap_err(),
            typed
        );
        let wire = encode(thinking).unwrap_err();
        assert_eq!(wire.kind(), ErrorKind::Configuration);
        assert!(wire.message().contains(reason));
    }
}

#[test]
fn vertex_function_names_keep_their_wire_constraints_without_descriptions() {
    use siumai_protocol_gemini::generate_content::GenerateContentLanguageConfig;

    let model = standard(PROJECT, REGION)
        .build()
        .unwrap()
        .language(FUTURE_MODEL)
        .unwrap();
    let encode = |name: &str| {
        encode_vertex_language_request(
            LanguageRequest::new(vec![Message::user("hello")]).with_tools([ToolSpec::new(
                name,
                None,
                tool_schema(),
            )
            .unwrap()]),
            model.model_id(),
            model.descriptor().scope(),
            &GenerateContentLanguageConfig::new(),
        )
    };
    assert!(encode("_lookup").is_ok());
    for name in ["0lookup", "-lookup", &"a".repeat(65)] {
        assert_eq!(encode(name).unwrap_err().kind(), ErrorKind::InvalidInput);
    }
}

struct CountingTokenSource(AtomicUsize);

#[async_trait]
impl VertexGeminiTokenSource for CountingTokenSource {
    async fn token(&self) -> Result<VertexGeminiAccessToken, Error> {
        let call = self.0.fetch_add(1, Ordering::SeqCst) + 1;
        VertexGeminiAccessToken::new(format!("dynamic-token-{call}")).map_err(|source| {
            Error::new(ErrorKind::Authentication, "invalid test token").with_source(source)
        })
    }
}

#[tokio::test]
async fn streaming_resolves_dynamic_auth_and_settles_after_trailing_usage() {
    let server = MockServer::start().await;
    let source = Arc::new(CountingTokenSource(AtomicUsize::new(0)));
    let official = VertexGeminiProvider::builder()
        .with_project_location(PROJECT, REGION)
        .with_token_source(source.clone())
        .build()
        .unwrap();
    let _ = official
        .registration()
        .language_model(ModelId::new(FUTURE_MODEL).unwrap())
        .unwrap();
    let provider = local_provider(
        &server,
        PUBLISHER,
        VertexGeminiCredential::dynamic(source.clone()),
    );
    let model = provider.language(FUTURE_MODEL).unwrap();
    assert_eq!(source.0.load(Ordering::SeqCst), 0);
    let frames = [
        json!({"responseId": "stream-1", "candidates": [{"index": 0, "content": {"role": "model", "parts": [
            {"text": "reasoning", "thought": true, "thoughtSignature": "c2ln"}
        ]}}]}),
        json!({"responseId": "stream-1", "candidates": [{"index": 0, "finishReason": "STOP", "content": {"role": "model", "parts": [
            {"text": "hello"}, {"functionCall": {"id": "lookup-1", "name": "lookup", "args": {"key": "a"}}}
        ]}}]}),
        json!({"responseId": "stream-1", "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 2, "thoughtsTokenCount": 3, "totalTokenCount": 10}}),
    ];
    Mock::given(method("POST"))
        .and(request_target(format!("{PUBLISHER}/models/{FUTURE_MODEL}:streamGenerateContent?alt=sse")))
        .and(header("accept", "text/event-stream"))
        .and(header("authorization", "Bearer dynamic-token-1"))
        .and(body_json(json!({
            "contents": [{"role": "user", "parts": [{"text": "hello"}]}],
            "tools": [{"functionDeclarations": [{"name": "lookup", "parametersJsonSchema": tool_schema()}]}],
            "generationConfig": {"thinkingConfig": {"includeThoughts": true}},
        })))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_bytes(frames
                .iter()
                .map(|frame| format!("data: {frame}\n\n"))
                .collect::<String>()),
        )
        .expect(1)
        .mount(&server)
        .await;
    let request = LanguageRequest::new(vec![Message::user("hello")]).with_tools([ToolSpec::new(
        "lookup",
        Some(String::new()),
        tool_schema(),
    )
    .unwrap()]);
    let settings = VertexGeminiGenerateContentOptions::new()
        .with_thinking(GeminiGenerateContentThinking::new().with_include_thoughts(true));
    let call = CallOptions::default()
        .with_provider_options_for(&model, &settings)
        .unwrap();
    let events = model
        .stream(request, call)
        .await
        .unwrap()
        .collect::<Vec<_>>()
        .await;
    assert_eq!(source.0.load(Ordering::SeqCst), 1);
    assert!(events.iter().any(
        |event| matches!(event, LanguageStreamEvent::TextDelta { delta, .. } if delta == "hello")
    ));
    assert!(events.iter().any(|event| matches!(event, LanguageStreamEvent::ReasoningDelta { delta, .. } if delta == "reasoning")));
    assert!(events.iter().any(|event| matches!(event, LanguageStreamEvent::ToolCall(call) if call.id() == "lookup-1" && call.arguments() == &json!({"key": "a"}))));
    assert!(events.iter().any(|event| matches!(event, LanguageStreamEvent::Usage(update) if update.usage.total_tokens == UsageValue::Known(10))));
    assert_eq!(
        events
            .iter()
            .filter_map(LanguageStreamEvent::terminal)
            .count(),
        1
    );
    let Some(StreamTerminal::Completed { response }) =
        events.last().and_then(LanguageStreamEvent::terminal)
    else {
        panic!("expected a completed Vertex stream, got {events:?}");
    };
    assert_eq!(response.output_text().as_deref(), Some("hello"));
    assert_eq!(
        response.termination(),
        &LanguageTermination::Completed(LanguageCompletionReason::ToolCalls)
    );
    assert_eq!(response.usage().input_tokens, UsageValue::Known(5));
    assert_eq!(response.usage().reasoning_tokens, UsageValue::Known(3));
    assert_eq!(response.usage().total_tokens, UsageValue::Known(10));
    server.verify().await;

    Mock::given(method("POST"))
        .and(request_target(format!(
            "{PUBLISHER}/models/{FUTURE_MODEL}:generateContent"
        )))
        .and(header("authorization", "Bearer dynamic-token-2"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "application/json")
                .set_body_bytes(generated_response(json!([{"text": "again"}])).to_string()),
        )
        .expect(1)
        .mount(&server)
        .await;
    let response = model
        .generate(
            LanguageRequest::new(vec![Message::user("hello again")]),
            CallOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(response.output_text().as_deref(), Some("again"));
    assert_eq!(source.0.load(Ordering::SeqCst), 2);
    server.verify().await;
}

struct FailingTokenSource;

#[async_trait]
impl VertexGeminiTokenSource for FailingTokenSource {
    async fn token(&self) -> Result<VertexGeminiAccessToken, Error> {
        Err(Error::new(
            ErrorKind::Authentication,
            "canary-dynamic-credential",
        ))
    }
}

#[tokio::test]
async fn dynamic_auth_failure_is_sanitized_before_submission() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(request_target(format!(
            "{PUBLISHER}/models/{FUTURE_MODEL}:generateContent"
        )))
        .respond_with(ResponseTemplate::new(200))
        .expect(0)
        .mount(&server)
        .await;
    let provider = local_provider(
        &server,
        PUBLISHER,
        VertexGeminiCredential::dynamic(Arc::new(FailingTokenSource)),
    );
    let error = provider
        .language(FUTURE_MODEL)
        .unwrap()
        .generate(
            LanguageRequest::new(vec![Message::user("hello")]),
            CallOptions::default(),
        )
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Authentication);
    assert!(error.sensitive_source().is_some());
    for diagnostic in [
        format!("{error:?}"),
        error.to_string(),
        serde_json::to_string(&error).unwrap(),
    ] {
        assert!(!diagnostic.contains("canary-dynamic-credential"));
    }
    server.verify().await;
}

#[tokio::test]
async fn streaming_distinguishes_setup_failure_from_unexpected_eof() {
    let server = MockServer::start().await;
    let target = format!("{PUBLISHER}/models/{FUTURE_MODEL}:streamGenerateContent");
    Mock::given(method("POST"))
        .and(request_target(format!("{target}?alt=sse")))
        .and(body_json(json!({
            "contents": [{"role": "user", "parts": [{"text": "forbidden"}]}],
        })))
        .respond_with(
            ResponseTemplate::new(403)
                .insert_header("content-type", "application/json")
                .set_body_bytes("private-error-body"),
        )
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(request_target(format!("{target}?alt=sse")))
        .and(body_json(json!({
            "contents": [{"role": "user", "parts": [{"text": "hello"}]}],
        })))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_bytes(format!(
            "data: {}\n\n",
            json!({"candidates": [{"content": {"role": "model", "parts": [{"text": "partial"}]}}]})
        )),
        )
        .expect(1)
        .mount(&server)
        .await;
    let provider = local_provider(
        &server,
        PUBLISHER,
        VertexGeminiCredential::access_token(TOKEN),
    );
    let model = provider.language(FUTURE_MODEL).unwrap();
    let error = model
        .stream(
            LanguageRequest::new(vec![Message::user("forbidden")]),
            CallOptions::default(),
        )
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Authorization);
    assert!(!format!("{error:?}").contains("private-error-body"));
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
            .filter_map(LanguageStreamEvent::terminal)
            .count(),
        1
    );
    let Some(StreamTerminal::Failed { error, partial }) =
        events.last().and_then(LanguageStreamEvent::terminal)
    else {
        panic!("expected a failed terminal for an unfinished Vertex stream");
    };
    assert_eq!(error.kind(), ErrorKind::UnexpectedEof);
    assert_eq!(
        partial
            .as_ref()
            .and_then(|output| output.output_text())
            .as_deref(),
        Some("partial")
    );
    server.verify().await;
}

#[tokio::test]
async fn express_generation_uses_publisher_path_and_key_header() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(request_target(format!(
            "{EXPRESS_PUBLISHER}/models/{FUTURE_MODEL}:generateContent"
        )))
        .and(header("x-goog-api-key", KEY))
        .and(|request: &wiremock::Request| !request.headers.contains_key("authorization"))
        .and(body_json(
            json!({"contents": [{"role": "user", "parts": [{"text": "hello"}]}]}),
        ))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "application/json")
                .set_body_bytes(generated_response(json!([{"text": "express"}])).to_string()),
        )
        .expect(1)
        .mount(&server)
        .await;
    let provider = local_provider(
        &server,
        EXPRESS_PUBLISHER,
        VertexGeminiCredential::express_api_key(KEY),
    );
    let response = provider
        .language(FUTURE_MODEL)
        .unwrap()
        .generate(
            LanguageRequest::new(vec![Message::user("hello")]),
            CallOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(response.output_text().as_deref(), Some("express"));
    server.verify().await;
}

#[tokio::test]
async fn vertex_text_embedding_uses_predict_and_preserves_input_usage() {
    let server = MockServer::start().await;
    let provider = local_provider(
        &server,
        PUBLISHER,
        VertexGeminiCredential::access_token(TOKEN),
    );
    let model = provider
        .registration()
        .embedding_model(ModelId::new(FUTURE_MODEL).unwrap())
        .unwrap();
    let request = EmbeddingRequest::new(["first", "second"])
        .unwrap()
        .with_dimensions(2)
        .unwrap();
    for (second_stats, usage) in [
        (json!({"token_count": 3.0}), UsageValue::Known(10)),
        (Value::Null, UsageValue::Unknown),
    ] {
        let mock = Mock::given(method("POST"))
            .and(request_target(format!("{PUBLISHER}/models/{FUTURE_MODEL}:predict")))
            .and(header("authorization", "Bearer test-vertex-bearer"))
            .and(body_json(json!({"instances": [{"content": "first"}, {"content": "second"}],
                "parameters": {"autoTruncate": false, "outputDimensionality": 2}})))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "application/json")
                    .insert_header("x-request-id", "embed-1")
                    .set_body_bytes(json!({"predictions": [
                {"embeddings": {"values": [0.25, -0.5], "statistics": {"token_count": 7, "truncated": false}}},
                {"embeddings": {"values": [-0.75, 1.0], "statistics": second_stats}},
            ]}).to_string()),
            )
            .expect(1)
            .mount_as_scoped(&server)
            .await;
        let response = model
            .embed(request.clone(), CallOptions::default())
            .await
            .unwrap();
        assert_eq!(response.embeddings, [vec![0.25, -0.5], vec![-0.75, 1.0]]);
        assert_eq!(response.metadata.request_id.as_deref(), Some("embed-1"));
        assert_eq!(response.usage.input_tokens, usage);
        drop(mock);
    }
}

#[tokio::test]
async fn vertex_predict_rejects_gemini_embedding_2_before_authentication() {
    let server = MockServer::start().await;
    let source = Arc::new(CountingTokenSource(AtomicUsize::new(0)));
    let provider = local_provider(
        &server,
        PUBLISHER,
        VertexGeminiCredential::dynamic(source.clone()),
    );
    for id in [crate::GEMINI_EMBEDDING_2, "gemini-embedding-2-preview"] {
        let model = provider.embedding(id).unwrap();
        let error = model
            .embed(
                EmbeddingRequest::single("hello").unwrap(),
                CallOptions::default(),
            )
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Unsupported);
        assert!(error.message().contains("embedContent"));
    }
    assert_eq!(source.0.load(Ordering::SeqCst), 0);
}

#[tokio::test]
async fn vertex_predict_enforces_advertised_batch_limits_and_known_dimensions() {
    let server = MockServer::start().await;
    let source = Arc::new(CountingTokenSource(AtomicUsize::new(0)));
    let provider = local_provider(
        &server,
        PUBLISHER,
        VertexGeminiCredential::dynamic(source.clone()),
    );
    let single = EmbeddingRequest::single("hello").unwrap();
    for invalid_dim in [-1, 0] {
        assert!(
            serde_json::from_value::<EmbeddingRequest>(
                json!({"inputs": ["hello"], "dimensions": invalid_dim})
            )
            .is_err()
        );
    }

    let cases = [
        (crate::GEMINI_EMBEDDING_001, 1, 3072),
        ("text-embedding-005", 250, 768),
        ("gemini-embedding-2-future", 250, i32::MAX as u32),
    ];
    for (id, batch_limit, dimension_limit) in cases {
        let model = provider.embedding(id).unwrap();
        assert_eq!(model.limits().max_inputs, Some(batch_limit));
        let too_many = EmbeddingRequest::new(vec!["hello"; batch_limit + 1]).unwrap();
        assert_eq!(
            model.limits().validate(&too_many).unwrap_err().kind(),
            ErrorKind::LimitExceeded
        );
        assert_eq!(
            model
                .embed(too_many, CallOptions::default())
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::LimitExceeded
        );
        assert_eq!(
            model
                .embed(
                    single.clone().with_dimensions(dimension_limit + 1).unwrap(),
                    CallOptions::default()
                )
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput,
        );
    }
    assert_eq!(source.0.load(Ordering::SeqCst), 0);

    for (id, batch_size, dimensions) in [
        (crate::GEMINI_EMBEDDING_001, 1, 3072),
        ("text-embedding-005", 1, 768),
        ("text-embedding-005", 250, 1),
        ("gemini-embedding-2-future", 1, 769),
    ] {
        let model = provider.embedding(id).unwrap();
        let request = EmbeddingRequest::new(vec!["hello"; batch_size])
            .unwrap()
            .with_dimensions(dimensions)
            .unwrap();
        model.limits().validate(&request).unwrap();
        let mock = Mock::given(method("POST"))
            .and(request_target(format!("{PUBLISHER}/models/{id}:predict")))
            .and(body_json(json!({
                "instances": vec![json!({"content": "hello"}); batch_size],
                "parameters": {"autoTruncate": false, "outputDimensionality": dimensions},
            })))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "application/json")
                    .set_body_bytes(json!({"predictions": vec![json!({"embeddings": {"values": vec![0.25; dimensions as usize]}}); batch_size]}).to_string()),
            )
            .expect(1)
            .mount_as_scoped(&server)
            .await;
        let response = model.embed(request, CallOptions::default()).await.unwrap();
        assert_eq!(response.embeddings.len(), batch_size);
        assert_eq!(response.embeddings[0].len(), dimensions as usize);
        drop(mock);
    }
}

#[tokio::test]
async fn vertex_predict_does_not_resubmit_after_the_server_reads_the_body_and_disconnects() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base_url = format!("http://{}{PUBLISHER}", listener.local_addr().unwrap());
    let source = Arc::new(CountingTokenSource(AtomicUsize::new(0)));
    let provider =
        local_provider_builder(base_url, VertexGeminiCredential::dynamic(source.clone()))
            .with_http_transport_settings(
                ProviderHttpTransportSettings::default()
                    .with_call_timeout(Duration::from_secs(5))
                    .unwrap()
                    .with_retry_policy(
                        RetryPolicy::new(3)
                            .unwrap()
                            .with_backoff(Duration::ZERO, Duration::ZERO),
                    ),
            )
            .build()
            .unwrap();
    let server = tokio::spawn(async move {
        let (socket, _) = listener.accept().await.unwrap();
        read_http_request(&mut BufReader::new(socket)).await
    });
    let model = provider.embedding(crate::GEMINI_EMBEDDING_001).unwrap();
    let error = model
        .embed(
            EmbeddingRequest::single("hello").unwrap(),
            CallOptions::default(),
        )
        .await
        .unwrap_err();
    let (head, body) = server.await.unwrap();
    assert!(head.starts_with(&format!(
        "POST {PUBLISHER}/models/gemini-embedding-001:predict HTTP/1.1"
    )));
    assert_eq!(
        serde_json::from_slice::<Value>(&body).unwrap(),
        json!({
            "instances": [{"content": "hello"}], "parameters": {"autoTruncate": false}
        })
    );
    assert_eq!(error.kind(), ErrorKind::Transport);
    assert_eq!(source.0.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn vertex_embedding_rejects_truncated_or_invalid_predictions() {
    let server = MockServer::start().await;
    let provider = local_provider(
        &server,
        PUBLISHER,
        VertexGeminiCredential::access_token(TOKEN),
    );
    let model = provider.embedding(FUTURE_MODEL).unwrap();
    let request = EmbeddingRequest::single("hello").unwrap();
    assert_eq!(
        model
            .embed(
                request.clone().with_dimensions(u32::MAX).unwrap(),
                CallOptions::default(),
            )
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    let target = format!("{PUBLISHER}/models/{FUTURE_MODEL}:predict");
    for statistics in [
        json!({"token_count": 3, "truncated": true}),
        json!({"token_count": -1}),
        json!({"token_count": 2.5}),
    ] {
        let mock = Mock::given(method("POST"))
            .and(request_target(target.clone()))
            .and(body_json(json!({
                "instances": [{"content": "hello"}],
                "parameters": {"autoTruncate": false},
            })))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "application/json")
                    .set_body_bytes(json!({"predictions": [{"embeddings": {"values": [0.25], "statistics": statistics}}]}).to_string()),
            )
            .expect(1)
            .mount_as_scoped(&server)
            .await;
        let error = model
            .embed(request.clone(), CallOptions::default())
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::ProtocolViolation);
        drop(mock);
    }
}

#[tokio::test]
async fn vertex_imagen_uses_predict_and_decodes_inline_images_in_order() {
    let server = MockServer::start().await;
    let model_id = "imagen-4.0-generate-001";
    Mock::given(method("POST"))
        .and(request_target(format!("{PUBLISHER}/models/{model_id}:predict")))
        .and(header("authorization", "Bearer test-vertex-bearer"))
        .and(body_json(json!({
            "instances": [{"prompt": "a snowy mountain"}],
            "parameters": {"sampleCount": 2, "outputOptions": {"mimeType": "image/png"}},
        })))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "application/json")
                .insert_header("x-goog-request-id", "image-1")
                .set_body_bytes(json!({"predictions": [
            {"bytesBase64Encoded": "Zmlyc3Q=", "mimeType": "image/png"},
            {"bytesBase64Encoded": "c2Vjb25k", "mimeType": "image/png", "prompt": "a snowy peak"},
        ]}).to_string()),
        )
        .expect(1)
        .mount(&server)
        .await;
    let provider = local_provider(
        &server,
        PUBLISHER,
        VertexGeminiCredential::access_token(TOKEN),
    );
    let model = provider
        .registration()
        .image_model(ModelId::new(model_id).unwrap())
        .unwrap();
    let request = ImageRequest::new("a snowy mountain")
        .unwrap()
        .with_count(2)
        .unwrap()
        .with_format("png")
        .unwrap();
    let response = model
        .generate_image(request, CallOptions::default())
        .await
        .unwrap();
    assert_eq!(response.images[0].data, MediaData::Bytes("first".into()));
    assert_eq!(response.images[1].data, MediaData::Bytes("second".into()));
    assert_eq!(response.images[1].media_type, "image/png");
    assert_eq!(
        response.images[1].revised_prompt.as_deref(),
        Some("a snowy peak")
    );
    assert_eq!(response.metadata.request_id.as_deref(), Some("image-1"));
    assert_eq!(response.usage.input_tokens, UsageValue::Unknown);
    server.verify().await;
}

#[tokio::test]
async fn vertex_imagen_validates_output_count_format_and_prediction_data() {
    let server = MockServer::start().await;
    let provider = local_provider(
        &server,
        PUBLISHER,
        VertexGeminiCredential::access_token(TOKEN),
    );
    let model = provider.image(FUTURE_MODEL).unwrap();
    let request = ImageRequest::new("a snowy mountain").unwrap();
    for (invalid, kind) in [
        (
            request.clone().with_count(5).unwrap(),
            ErrorKind::LimitExceeded,
        ),
        (
            request.clone().with_format("gif").unwrap(),
            ErrorKind::Unsupported,
        ),
        (
            request.clone().with_size(1024, 1024).unwrap(),
            ErrorKind::Unsupported,
        ),
    ] {
        let error = model
            .generate_image(invalid, CallOptions::default())
            .await
            .unwrap_err();
        assert_eq!(error.kind(), kind);
    }
    let request = request.with_count(2).unwrap().with_format("jpeg").unwrap();
    let target = format!("{PUBLISHER}/models/{FUTURE_MODEL}:predict");
    for (predictions, kind) in [
        (
            json!([
                {"bytesBase64Encoded": "aW1hZ2U=", "mimeType": "image/jpeg"},
                {"raiFilteredReason": "filtered"},
            ]),
            ErrorKind::PartialResult,
        ),
        (
            json!([{"bytesBase64Encoded": "invalid-canary-data!", "mimeType": "image/jpeg"}]),
            ErrorKind::ProtocolViolation,
        ),
        (
            json!([{"bytesBase64Encoded": "aW1hZ2U=", "mimeType": "image/png"}]),
            ErrorKind::ProtocolViolation,
        ),
    ] {
        let mock = Mock::given(method("POST"))
            .and(request_target(target.clone()))
            .and(body_json(json!({
                "instances": [{"prompt": "a snowy mountain"}],
                "parameters": {"sampleCount": 2, "outputOptions": {"mimeType": "image/jpeg"}},
            })))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "application/json")
                    .set_body_bytes(json!({"predictions": predictions}).to_string()),
            )
            .expect(1)
            .mount_as_scoped(&server)
            .await;
        let error = model
            .generate_image(request.clone(), CallOptions::default())
            .await
            .unwrap_err();
        assert_eq!(error.kind(), kind);
        if kind == ErrorKind::PartialResult {
            assert_eq!(
                error.detail(),
                Some(&ErrorDetail::PartialResult {
                    resource: ResourceKind::ImageOutputs,
                    expected: 2,
                    actual: 1,
                })
            );
        }
        assert!(!format!("{error:?} {error}").contains("invalid-canary-data"));
        drop(mock);
    }
}

#[tokio::test]
async fn vertex_generate_content_sends_cache_control_and_media_processing() {
    let server = MockServer::start().await;
    let target = format!(
        "{PUBLISHER}/models/{}:generateContent",
        crate::GEMINI_HELIUM
    );
    Mock::given(method("POST"))
        .and(request_target(target))
        .and(body_json(json!({
            "contents": [{
                "role": "user",
                "parts": [
                    {
                        "fileData": {
                            "mimeType": "video/mp4",
                            "fileUri": "gs://bucket/clip.mp4"
                        },
                        "mediaProcessing": "AGENTIC"
                    },
                    {"text": "Inspect"}
                ]
            }],
            "cacheControl": {"mode": "OFF"}
        })))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "application/json")
                .set_body_bytes(
                    json!({
                        "candidates": [{
                            "content": {"role": "model", "parts": [{"text": "ok"}]},
                            "finishReason": "STOP"
                        }]
                    })
                    .to_string(),
                ),
        )
        .expect(1)
        .mount(&server)
        .await;

    let provider = local_provider(
        &server,
        PUBLISHER,
        VertexGeminiCredential::access_token(TOKEN),
    );
    let model = provider.language(crate::GEMINI_HELIUM).unwrap();
    let controls = VertexGeminiGenerateContentControls::new()
        .with_cache_control(GeminiGenerateContentCacheControl::off());
    let call = CallOptions::default()
        .with_provider_options_for(&model, &controls)
        .unwrap();
    let video = siumai_core::MessagePart::from(ContentPart::Media(siumai_core::MediaPart {
        media_type: "video/mp4".to_string(),
        data: MediaData::Url("gs://bucket/clip.mp4".to_string()),
        name: None,
    }))
    .with_provider_annotation(&GeminiGenerateContentMediaProcessing::agentic())
    .unwrap();
    let request = LanguageRequest::new(vec![Message::new(
        siumai_core::MessageRole::User,
        [video, siumai_core::MessagePart::text("Inspect")],
    )]);
    let response = model.generate(request, call).await.unwrap();
    assert_eq!(response.output_text().as_deref(), Some("ok"));
    server.verify().await;
}

#[tokio::test]
async fn vertex_dynamic_token_source_supports_refresh_and_retries_on_401() {
    struct RotatingSource {
        calls: AtomicUsize,
    }

    #[async_trait]
    impl VertexGeminiTokenSource for RotatingSource {
        async fn token(&self) -> Result<VertexGeminiAccessToken, Error> {
            let n = self.calls.fetch_add(1, Ordering::SeqCst);
            let value = if n == 0 {
                "expired-vertex-token"
            } else {
                "refreshed-vertex-token"
            };
            VertexGeminiAccessToken::new(value).map_err(|source| {
                Error::new(ErrorKind::Authentication, "bad token").with_source(source)
            })
        }
    }

    let source = Arc::new(RotatingSource {
        calls: AtomicUsize::new(0),
    });
    let auth = VertexGeminiCredential::dynamic(source.clone())
        .into_auth()
        .unwrap();
    assert!(auth.supports_refresh());

    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(request_target(format!(
            "{PUBLISHER}/models/{FUTURE_MODEL}:generateContent"
        )))
        .and(header("authorization", "Bearer expired-vertex-token"))
        .respond_with(ResponseTemplate::new(401).set_body_json(json!({
            "error": {"code": 401, "status": "UNAUTHENTICATED", "message": "expired"}
        })))
        .expect(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(request_target(format!(
            "{PUBLISHER}/models/{FUTURE_MODEL}:generateContent"
        )))
        .and(header("authorization", "Bearer refreshed-vertex-token"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "application/json")
                .set_body_bytes(generated_response(json!([{"text": "refreshed ok"}])).to_string()),
        )
        .expect(1)
        .mount(&server)
        .await;

    let provider = local_provider_builder(
        format!("{}{PUBLISHER}", server.uri()),
        VertexGeminiCredential::dynamic(source.clone()),
    )
    .with_http_transport_settings(
        ProviderHttpTransportSettings::default().with_retry_policy(
            RetryPolicy::new(2)
                .unwrap()
                .with_backoff(Duration::ZERO, Duration::ZERO),
        ),
    )
    .build()
    .unwrap();
    let model = provider.language(FUTURE_MODEL).unwrap();
    let response = model
        .generate(
            LanguageRequest::new(vec![Message::user("hello")]),
            CallOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(response.output_text().as_deref(), Some("refreshed ok"));
    assert_eq!(source.calls.load(Ordering::SeqCst), 2);
    server.verify().await;
}

#[tokio::test]
async fn vertex_gemini_image_routes_through_generate_content_with_usage_and_keeps_imagen_predict() {
    let server = MockServer::start().await;
    let gemini_model = crate::GEMINI_3_1_FLASH_IMAGE;
    Mock::given(method("POST"))
        .and(request_target(format!(
            "{PUBLISHER}/models/{gemini_model}:generateContent"
        )))
        .and(body_json(json!({
            "contents": [{"role": "user", "parts": [{"text": "A cobalt owl"}]}],
            "generationConfig": {
                "responseModalities": ["IMAGE"],
                "imageConfig": {
                    "aspectRatio": "16:9",
                    "imageSize": "2K",
                    "personGeneration": "allow_adult",
                    "outputMimeType": "image/png"
                },
                "seed": 42
            }
        })))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "application/json")
                .insert_header("x-goog-request-id", "vertex-img-req-1")
                .set_body_bytes(
                    json!({
                        "responseId": "vertex-img-resp-1",
                        "modelVersion": gemini_model,
                        "candidates": [{
                            "content": {
                                "role": "model",
                                "parts": [{
                                    "inlineData": {
                                        "mimeType": "image/png",
                                        "data": "AQIDBA=="
                                    }
                                }]
                            },
                            "finishReason": "STOP"
                        }],
                        "usageMetadata": {
                            "promptTokenCount": 9,
                            "candidatesTokenCount": 1290,
                            "candidatesTokensDetails": [{"modality": "IMAGE", "tokenCount": 1290}],
                            "totalTokenCount": 1299
                        }
                    })
                    .to_string(),
                ),
        )
        .expect(1)
        .mount(&server)
        .await;

    Mock::given(method("POST"))
        .and(request_target(format!(
            "{PUBLISHER}/models/imagen-4.0-generate-001:predict"
        )))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "application/json")
                .set_body_bytes(
                    json!({
                        "predictions": [{
                            "bytesBase64Encoded": "AQID",
                            "mimeType": "image/png"
                        }]
                    })
                    .to_string(),
                ),
        )
        .expect(1)
        .mount(&server)
        .await;

    let provider = local_provider(
        &server,
        PUBLISHER,
        VertexGeminiCredential::access_token(TOKEN),
    );
    let image_model = provider.image(gemini_model).unwrap();
    let opts = VertexGeminiImageOptions::new()
        .with_aspect_ratio(crate::GeminiImageAspectRatio::LandscapeSixteenNine)
        .with_image_size(crate::GeminiImageSize::TwoK)
        .with_person_generation(VertexGeminiPersonGeneration::AllowAdult);
    let req = ImageRequest::new("A cobalt owl")
        .unwrap()
        .with_aspect_ratio("16:9")
        .unwrap()
        .with_seed(42)
        .with_format("image/png")
        .unwrap();
    let response = image_model
        .generate_image(
            req,
            CallOptions::default()
                .with_provider_options_for(&image_model, &opts)
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.images.len(), 1);
    assert_eq!(response.images[0].media_type, "image/png");
    assert_eq!(
        response.images[0].data,
        MediaData::Bytes(vec![1, 2, 3, 4].into())
    );
    assert_eq!(response.usage.input_tokens_opt(), Some(9));
    assert_eq!(response.usage.output_tokens_opt(), Some(1290));
    assert_eq!(response.usage.total_tokens_opt(), Some(1299));
    assert_eq!(
        response.metadata.request_id.as_deref(),
        Some("vertex-img-req-1")
    );

    // Conflicting portable vs typed aspect ratio fails locally.
    let conflict_req = ImageRequest::new("conflict")
        .unwrap()
        .with_aspect_ratio("1:1")
        .unwrap();
    assert_eq!(
        image_model
            .generate_image(
                conflict_req,
                CallOptions::default()
                    .with_provider_options_for(&image_model, &opts)
                    .unwrap(),
            )
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );

    // Legacy Imagen model still uses :predict.
    let imagen = provider.image("imagen-4.0-generate-001").unwrap();
    let imagen_resp = imagen
        .generate_image(
            ImageRequest::new("A red kite").unwrap(),
            CallOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(imagen_resp.images.len(), 1);
    server.verify().await;
}
