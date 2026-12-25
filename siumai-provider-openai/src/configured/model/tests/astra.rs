use std::time::Duration;

use siumai_core::{MediaPart, TypedProviderAnnotation};
use siumai_protocol_openai::responses::decode_response;
use siumai_transport::{ProviderHttpTransportSettings, RetryPolicy};

use super::*;
use crate::{
    GPT_6_3_ASTRA, OpenAiAudioInputFormat, OpenAiAudioInputOptions, OpenAiFileReference,
    OpenAiResponsesContentOptions, OpenAiResponsesMediaIntent,
};

fn official_with_scope(caller: &str) -> OpenAiProvider {
    OpenAiProvider::builder(OpenAiCredential::api_key("fixture-key"))
        .with_replay_domain(
            ReplayDomain::official(ReplayDomainId::new("official").unwrap())
                .with_caller_scope(ReplayDomainId::new(caller).unwrap()),
        )
        .build()
        .unwrap()
}

fn responses_body(
    model: &OpenAiResponsesModel,
    request: LanguageRequest,
    stream: bool,
) -> Result<Value, Error> {
    let (request, options) = prepare_request(
        &model.runtime,
        model,
        OpenAiApiMode::Responses,
        request,
        &CallOptions::default(),
    )?;
    model.http_body(&request, stream, options)
}

fn inline_audio(media_type: &str) -> MessagePart {
    ContentPart::Media(MediaPart::bytes(media_type, b"\0\x01\x02\x03".as_slice())).into()
}

fn user(part: MessagePart) -> LanguageRequest {
    LanguageRequest::new(vec![Message::new(MessageRole::User, [part])])
}

#[test]
fn content_annotations_keep_the_legacy_encoding_and_bind_file_ids() {
    fn copy<T: Copy>(value: T) -> T {
        value
    }
    let old = copy(OpenAiContentOptions::prompt_cache_breakpoint());
    assert_eq!(serde_json::to_value(old).unwrap(), json!({}));
    assert_eq!(OpenAiContentOptions::NAMESPACE, "openai");
    assert_eq!(OpenAiContentOptions::API_MODE, None);
    assert_eq!(OpenAiResponsesContentOptions::NAMESPACE, "openai.responses");
    assert_eq!(OpenAiResponsesContentOptions::API_MODE, Some("responses"));

    let provider = official_with_scope("project-canary");
    let files = provider.files();
    let file = files.reference("file-private_canary").unwrap();
    assert_eq!(file.file_id(), "file-private_canary");
    assert_eq!(
        file.scope(),
        provider
            .responses(GPT_6_3_ASTRA)
            .unwrap()
            .descriptor()
            .scope()
    );
    let debug = format!("{file:?}");
    assert!(!debug.contains("private_canary") && !debug.contains("project-canary"));
    let serialized = serde_json::to_value(&file).unwrap();
    assert_eq!(
        serde_json::from_value::<OpenAiFileReference>(serialized.clone()).unwrap(),
        file
    );
    for field in [
        "provider_id",
        "platform_id",
        "protocol_id",
        "api_mode_id",
        "replay_kind",
        "replay_domain_id",
        "caller_scope_id",
    ] {
        let mut incomplete = serialized.clone();
        incomplete.as_object_mut().unwrap().remove(field);
        assert!(serde_json::from_value::<OpenAiFileReference>(incomplete).is_err());
    }
    let mut wrong_mode = serialized;
    wrong_mode["api_mode_id"] = json!("chat-completions");
    assert!(serde_json::from_value::<OpenAiFileReference>(wrong_mode).is_err());

    for id in [
        "",
        "file/invalid",
        "file-x\n",
        "file-音",
        "File-x",
        "other",
        &format!("file{}", "0".repeat(61)),
    ] {
        assert!(files.reference(id).is_err());
    }
    assert!(files.reference(format!("file{}", "0".repeat(60))).is_ok());
    assert!(
        OpenAiProvider::builder(OpenAiCredential::api_key("fixture"))
            .build()
            .unwrap()
            .files()
            .reference("file-fixture")
            .is_err()
    );
}

#[test]
fn stateless_replay_preserves_audio_sources_formats_and_cache_order() {
    let provider = official_with_scope("project-one");
    let model = provider.responses(GPT_6_3_ASTRA).unwrap();
    let file = provider.files().reference("file-sample").unwrap();
    let pcm = inline_audio("audio/pcm")
        .with_provider_annotation(&OpenAiResponsesContentOptions::new().with_media(
            OpenAiResponsesMediaIntent::Audio(OpenAiAudioInputOptions::inline().with_format(
                OpenAiAudioInputFormat::Pcm {
                    sample_rate: 16_000,
                },
            )),
        ))
        .unwrap()
        .with_provider_annotation(&OpenAiContentOptions::prompt_cache_breakpoint())
        .unwrap();
    let stored = MessagePart::text("")
        .with_provider_annotation(&OpenAiContentOptions::prompt_cache_breakpoint())
        .unwrap()
        .with_provider_annotation(
            &OpenAiResponsesContentOptions::new()
                .with_cache_ttl(OpenAiPromptCacheTtl::TwelveHours)
                .with_media(OpenAiResponsesMediaIntent::Audio(
                    OpenAiAudioInputOptions::from_file(file.clone()),
                )),
        )
        .unwrap();
    let request = LanguageRequest::new(vec![Message::new(
        MessageRole::User,
        [
            MessagePart::text("prefix"),
            pcm,
            stored,
            MessagePart::text("Compare these clips"),
        ],
    )]);
    let first = responses_body(&model, request.clone(), false).unwrap();
    assert_eq!(
        first["input"][0]["content"],
        json!([
            {"type": "input_text", "text": "prefix"},
            {"type": "input_audio", "audio_url": "data:audio/pcm;base64,AAECAw==",
                "format": {"type": "audio/pcm", "sample_rate": 16000}, "prompt_cache_breakpoint": {"mode": "explicit"}},
            {"type": "input_audio", "file_id": "file-sample", "prompt_cache_breakpoint": {"mode": "explicit", "ttl": "12h"}},
            {"type": "input_text", "text": "Compare these clips"},
        ])
    );
    let reply = json!({
        "id": "resp_fixture", "model": GPT_6_3_ASTRA, "status": "completed", "output": [{
            "type": "message", "id": "msg_fixture", "role": "assistant", "status": "completed",
            "content": [{"type": "output_text", "text": "First answer", "annotations": []}],
        }],
    });
    let decoded = decode_response(
        &serde_json::to_vec(&reply).unwrap(),
        model.descriptor().scope(),
        model.model_id(),
    )
    .unwrap();
    let mut replay = request.clone();
    replay.messages.push(
        decoded
            .portable()
            .unwrap()
            .project_assistant_history()
            .into_message()
            .unwrap(),
    );
    replay
        .messages
        .push(Message::text(MessageRole::User, "Which clip was louder?"));
    let round_trip: LanguageRequest =
        serde_json::from_value(serde_json::to_value(replay).unwrap()).unwrap();
    let second = responses_body(&model, round_trip, true).unwrap();
    assert_eq!(second["input"][0], first["input"][0]);
    assert_eq!(second["input"][1], reply["output"][0]);
    assert_eq!(
        second["input"][2]["content"][0]["text"],
        "Which clip was louder?"
    );
    assert_eq!(second["stream"], true);
    assert!(second.get("previous_response_id").is_none());
    assert!(!second.to_string().contains("project-one"));

    let foreign = official_with_scope("project-two")
        .responses(GPT_6_3_ASTRA)
        .unwrap();
    assert_eq!(
        responses_body(&foreign, request, false).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );

    let document = MessagePart::text("")
        .with_provider_annotation(
            &OpenAiResponsesContentOptions::new()
                .with_media(OpenAiResponsesMediaIntent::File(Some(file))),
        )
        .unwrap();
    assert_eq!(
        responses_body(&model, user(document), false).unwrap()["input"][0]["content"][0],
        json!({"type": "input_file", "file_id": "file-sample"})
    );
}

#[test]
fn automatic_audio_is_scoped_to_official_astra_responses() {
    let official = official_with_scope("project-one");
    let astra = official.responses(GPT_6_3_ASTRA).unwrap();
    let audio = inline_audio("audio/wav");
    assert_eq!(
        responses_body(&astra, user(audio.clone()), false).unwrap()["input"][0]["content"][0]["type"],
        "input_audio"
    );
    for model in [
        official.responses(GPT_6_2_ASTRA).unwrap(),
        official.responses("gpt-6.3-astra-future").unwrap(),
        provider().responses(GPT_6_3_ASTRA).unwrap(),
    ] {
        assert_eq!(
            responses_body(&model, user(audio.clone()), false).unwrap()["input"][0]["content"][0]["type"],
            "input_file"
        );
        let explicit = audio
            .clone()
            .with_provider_annotation(&OpenAiResponsesContentOptions::new().with_media(
                OpenAiResponsesMediaIntent::Audio(OpenAiAudioInputOptions::inline()),
            ))
            .unwrap();
        assert_eq!(
            responses_body(&model, user(explicit), false)
                .unwrap_err()
                .kind(),
            ErrorKind::Unsupported
        );
    }
    let forced = audio
        .with_provider_annotation(
            &OpenAiResponsesContentOptions::new()
                .with_cache_ttl(OpenAiPromptCacheTtl::ThirtyMinutes)
                .with_media(OpenAiResponsesMediaIntent::File(None)),
        )
        .unwrap();
    let input = responses_body(&astra, user(forced.clone()), false).unwrap();
    assert_eq!(
        input["input"][0]["content"][0],
        json!({
            "type": "input_file", "filename": "input", "file_data": "data:audio/wav;base64,AAECAw==",
            "prompt_cache_breakpoint": {"mode": "explicit", "ttl": "30m"},
        })
    );
    let chat = official.chat_completions(GPT_6_3_ASTRA).unwrap();
    let (request, merged) = prepare_request(
        &chat.runtime,
        &chat,
        OpenAiApiMode::ChatCompletions,
        user(forced),
        &CallOptions::default(),
    )
    .unwrap();
    let error = chat.body(&request, false, merged).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Unsupported);
    assert!(
        error
            .message()
            .contains("content annotations require the Responses API")
    );
}

#[test]
fn official_astra_checks_final_reasoning_and_tier_controls_in_both_modes() {
    let provider = official_with_scope("project-one");
    let responses = provider.responses(GPT_6_3_ASTRA).unwrap();
    let chat = provider.chat_completions(GPT_6_3_ASTRA).unwrap();
    let call = CallOptions::default()
        .with_provider_options_for(
            &responses,
            &OpenAiResponsesOptions {
                reasoning: Some(OpenAiReasoning::default().with_effort(OpenAiReasoningEffort::Max)),
                service_tier: Some(OpenAiServiceTier::Fast),
                ..Default::default()
            },
        )
        .unwrap();
    let (request, options) = prepare_request(
        &responses.runtime,
        &responses,
        OpenAiApiMode::Responses,
        super::request(),
        &call,
    )
    .unwrap();
    let body = responses.http_body(&request, true, options).unwrap();
    assert_eq!(body["reasoning"]["effort"], "max");
    assert_eq!(body["service_tier"], "fast");
    let call = CallOptions::default()
        .with_provider_options_for(
            &chat,
            &OpenAiChatCompletionsOptions {
                reasoning_effort: Some(OpenAiReasoningEffort::Low),
                service_tier: Some(OpenAiServiceTier::Fast),
                ..Default::default()
            },
        )
        .unwrap();
    let (request, options) = prepare_request(
        &chat.runtime,
        &chat,
        OpenAiApiMode::ChatCompletions,
        super::request().with_reasoning(siumai_core::ReasoningEffort::None),
        &call,
    )
    .unwrap();
    let body = chat.body(&request, true, options).unwrap();
    assert_eq!(body["reasoning_effort"], "low");
    assert_eq!(body["service_tier"], "fast");

    for invalid in [
        json!({"reasoning": {"mode": "pro"}}),
        json!({"reasoning": {"effort": "minimal"}}),
        json!({"service_tier": "ultrafast"}),
    ] {
        let call = CallOptions::default()
            .with_raw_provider_options_for(&responses, invalid)
            .unwrap();
        assert_eq!(
            prepare_request(
                &responses.runtime,
                &responses,
                OpenAiApiMode::Responses,
                super::request(),
                &call
            )
            .err()
            .unwrap()
            .kind(),
            ErrorKind::Unsupported
        );
    }
    let no_reasoning = super::request().with_reasoning(siumai_core::ReasoningEffort::None);
    assert_eq!(
        prepare_request(
            &chat.runtime,
            &chat,
            OpenAiApiMode::ChatCompletions,
            no_reasoning,
            &CallOptions::default()
        )
        .err()
        .unwrap()
        .kind(),
        ErrorKind::Unsupported
    );
}

#[tokio::test]
async fn overload_preserves_http_diagnostics_across_pre_execution_retries_and_blocks_ambiguous_replay()
 {
    let server = MockServer::start().await;
    Mock::given(method("POST")).and(path("/v1/responses"))
        .respond_with(ResponseTemplate::new(503).insert_header("retry-after", "0").set_body_json(json!({
            "error": {"type": "service_unavailable_error", "code": "server_is_overloaded", "message": "private-response-canary"},
        }))).expect(4).mount(&server).await;
    let retry = RetryPolicy::new(2)
        .unwrap()
        .with_backoff(Duration::ZERO, Duration::ZERO)
        .with_jitter(false);
    let provider = OpenAiProvider::builder(OpenAiCredential::unauthenticated())
        .with_endpoint(EndpointConfig::local_explicit(format!("{}/v1", server.uri())).unwrap())
        .with_replay_domain(ReplayDomain::custom(
            ReplayDomainId::new("fixture").unwrap(),
        ))
        .with_http_transport_settings(
            ProviderHttpTransportSettings::default().with_retry_policy(retry),
        )
        .build()
        .unwrap();
    let model = provider.responses(GPT_6_3_ASTRA).unwrap();
    let error = model
        .generate(request(), CallOptions::default())
        .await
        .unwrap_err();
    let setup_error = model
        .stream(request(), CallOptions::default())
        .await
        .err()
        .unwrap();
    for error in [error, setup_error] {
        assert_eq!(error.kind(), ErrorKind::Unavailable);
        let diagnostics = error.diagnostics().unwrap();
        assert_eq!(diagnostics.status(), Some(503));
        assert_eq!(diagnostics.retry_after(), Some(Duration::ZERO));
        assert_eq!(diagnostics.provider_code(), Some("server_is_overloaded"));
        assert_eq!(
            diagnostics.provider_type(),
            Some("service_unavailable_error")
        );
        assert!(!format!("{error:?} {error}").contains("private-response-canary"));
    }

    let ambiguous_server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .respond_with(ResponseTemplate::new(500).set_body_json(json!({
            "error": {"type": "server_error", "code": "internal_error", "message": "private-500-canary"},
        })))
        .expect(2)
        .mount(&ambiguous_server)
        .await;
    let ambiguous_provider = OpenAiProvider::builder(OpenAiCredential::unauthenticated())
        .with_endpoint(
            EndpointConfig::local_explicit(format!("{}/v1", ambiguous_server.uri())).unwrap(),
        )
        .with_replay_domain(ReplayDomain::custom(
            ReplayDomainId::new("fixture-ambiguous").unwrap(),
        ))
        .with_http_transport_settings(
            ProviderHttpTransportSettings::default().with_retry_policy(
                RetryPolicy::new(2)
                    .unwrap()
                    .with_backoff(Duration::ZERO, Duration::ZERO)
                    .with_jitter(false),
            ),
        )
        .build()
        .unwrap();
    let ambiguous_model = ambiguous_provider.responses(GPT_6_3_ASTRA).unwrap();
    let _ = ambiguous_model
        .generate(request(), CallOptions::default())
        .await
        .unwrap_err();
    let _ = ambiguous_model
        .stream(request(), CallOptions::default())
        .await
        .err()
        .unwrap();
}
