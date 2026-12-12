use super::*;

struct ContentOptions(ResponsesContentNodeOptions);

impl ResponsesContentAnnotationResolver for ContentOptions {
    fn resolve_content(
        &self,
        _: &ContentAnnotations,
    ) -> Result<ResponsesContentNodeOptions, Error> {
        Ok(self.0.clone())
    }
}

fn scoped_files(caller_scope: &str) -> ProviderScope {
    scope().with_replay_domain(
        ReplayDomain::official(ReplayDomainId::new("test-endpoint").unwrap())
            .with_caller_scope(ReplayDomainId::new(caller_scope).unwrap()),
    )
}

fn encode_part(
    scope: &ProviderScope,
    role: MessageRole,
    part: impl Into<MessagePart>,
    audio_input: bool,
    node: ResponsesContentNodeOptions,
) -> Result<Value, Error> {
    let request = LanguageRequest::new(vec![Message::new(role, [part.into()])]);
    let options = RequestEncodingOptions::default()
        .with_media_dialect(ResponsesMediaDialect::native().with_audio_input(audio_input));
    let mut body = encode_request_with_content_resolver(
        scope,
        &model(),
        &request,
        &options,
        &ContentOptions(node),
    )?;
    Ok(body["input"][0]["content"][0].take())
}

fn pcm(rate: u32) -> ResponsesContentNodeOptions {
    ResponsesContentNodeOptions::default().with_media(ResponsesMediaIntent::Audio {
        file: None,
        format: Some(ResponsesAudioFormat::Pcm { sample_rate: rate }),
    })
}

#[test]
fn direct_audio_and_generic_files_use_the_configured_media_dialect() {
    for format in [
        ResponsesAudioFormat::Wav,
        ResponsesAudioFormat::Mp3,
        ResponsesAudioFormat::M4a,
        ResponsesAudioFormat::Webm,
        ResponsesAudioFormat::Ogg,
    ] {
        let media = format.media_type();
        let part =
            ContentPart::Media(MediaPart::bytes(media, b"test".as_slice()).with_name("clip"));
        let node = ResponsesContentNodeOptions::default().with_media(ResponsesMediaIntent::Audio {
            file: None,
            format: Some(format),
        });
        assert_eq!(
            encode_part(
                &scope(),
                MessageRole::User,
                part.clone(),
                true,
                node.clone()
            )
            .unwrap(),
            json!({"type": "input_audio", "audio_url": format!("data:{media};base64,dGVzdA=="), "format": {"type": media}}),
        );
        let unannotated = encode_part(
            &scope(),
            MessageRole::User,
            part.clone(),
            true,
            ResponsesContentNodeOptions::default(),
        )
        .unwrap();
        assert_eq!(unannotated["type"], "input_audio");
        assert!(unannotated.get("format").is_none());
        let baseline = encode_part(
            &scope(),
            MessageRole::User,
            part.clone(),
            false,
            ResponsesContentNodeOptions::default(),
        )
        .unwrap();
        assert_eq!(
            baseline,
            json!({"type": "input_file", "filename": "clip", "file_data": format!("data:{media};base64,dGVzdA==")})
        );
        assert_eq!(
            encode_part(
                &scope(),
                MessageRole::User,
                part.clone(),
                true,
                ResponsesContentNodeOptions::default().with_media(ResponsesMediaIntent::File(None))
            )
            .unwrap(),
            baseline
        );
        assert_eq!(
            encode_part(&scope(), MessageRole::User, part, false, node)
                .unwrap_err()
                .kind(),
            ErrorKind::Unsupported
        );
    }
}

#[test]
fn extensible_pcm_and_float_wav_enforce_the_direct_audio_duration_limit() {
    for float in [false, true] {
        let encode = |samples| {
            let part = ContentPart::Media(MediaPart::bytes(
                "audio/wav",
                extensible_wave(samples, 1, float),
            ));
            encode_part(
                &scope(),
                MessageRole::User,
                part,
                true,
                ResponsesContentNodeOptions::default(),
            )
        };
        assert_eq!(encode(1200).unwrap()["type"], "input_audio");
        assert!(encode(1201).unwrap_err().message().contains("20 minutes"));
    }
}

#[test]
fn audio_data_url_preserves_pcm_metadata_and_cache_breakpoint() {
    let part = ContentPart::Media(MediaPart::url(
        "audio/pcm",
        "data:audio/pcm;base64,AAECAw==",
    ));
    for rate in [8_000, 48_000] {
        assert_eq!(
            encode_part(
                &scope(),
                MessageRole::User,
                part.clone(),
                true,
                pcm(rate).with_cache_breakpoint(ResponsesCacheBreakpoint::TwelveHours)
            )
            .unwrap(),
            json!({
                "type": "input_audio", "audio_url": "data:audio/pcm;base64,AAECAw==",
                "format": {"type": "audio/pcm", "sample_rate": rate},
                "prompt_cache_breakpoint": {"mode": "explicit", "ttl": "12h"},
            }),
        );
    }
    for rate in [7_999, 48_001] {
        assert_eq!(
            encode_part(&scope(), MessageRole::User, part.clone(), true, pcm(rate))
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
    }
    assert_eq!(
        encode_part(
            &scope(),
            MessageRole::User,
            part,
            true,
            ResponsesContentNodeOptions::default()
        )
        .unwrap_err()
        .kind(),
        ErrorKind::InvalidInput
    );
    for format in [
        json!({"type": "audio/pcm"}),
        json!({"type": "audio/pcm", "sample_rate": 8000.5}),
        json!({"type": "audio/pcm", "sample_rate": 7999}),
        json!({"type": "audio/wav", "sample_rate": null}),
        json!({"type": "audio/wav", "sample_rate": 8000}),
    ] {
        assert!(serde_json::from_value::<ResponsesAudioFormat>(format).is_err());
    }
}

#[test]
fn rejects_unencodable_audio_sources_and_contexts() {
    let node = ResponsesContentNodeOptions::default();
    for (media, annotation, kind) in [
        (
            MediaPart::url("audio/wav", "https://example.invalid/private?token=secret"),
            node.clone(),
            ErrorKind::InvalidInput,
        ),
        (
            MediaPart::url("audio/wav", "data:audio/ogg;base64,AAE="),
            node.clone(),
            ErrorKind::InvalidInput,
        ),
        (
            MediaPart::url("audio/wav", "data:audio/wav;base64,!!!"),
            node.clone(),
            ErrorKind::InvalidInput,
        ),
        (
            MediaPart::url("audio/pcm", "data:audio/pcm;base64,AA=="),
            pcm(8_000),
            ErrorKind::InvalidInput,
        ),
        (
            MediaPart::bytes("audio/pcm", b"".as_slice()),
            pcm(8_000),
            ErrorKind::InvalidInput,
        ),
        (
            MediaPart::bytes("audio/wav", b"test".as_slice()),
            pcm(8_000),
            ErrorKind::InvalidInput,
        ),
        (
            MediaPart::bytes("audio/flac", b"test".as_slice()),
            node.clone(),
            ErrorKind::Unsupported,
        ),
    ] {
        let error = encode_part(
            &scope(),
            MessageRole::User,
            ContentPart::Media(media),
            true,
            annotation,
        )
        .unwrap_err();
        assert_eq!(error.kind(), kind, "{error:?}");
        assert!(!format!("{error:?} {error}").contains("token=secret"));
    }
    for role in [
        MessageRole::Assistant,
        MessageRole::System,
        MessageRole::Developer,
    ] {
        let part = ContentPart::Media(MediaPart::bytes("audio/ogg", b"test".as_slice()));
        assert_eq!(
            encode_part(&scope(), role, part, true, node.clone())
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
    }
}

#[test]
fn uploaded_audio_requires_one_source_and_the_same_replay_domain() {
    let scope = scoped_files("test-project");
    let file = ResponsesFileReference::new("file-private_recording", scope.clone()).unwrap();
    let node = ResponsesContentNodeOptions::default().with_media(ResponsesMediaIntent::Audio {
        file: Some(file.clone()),
        format: Some(ResponsesAudioFormat::Pcm { sample_rate: 8_000 }),
    });
    assert_eq!(
        encode_part(
            &scope,
            MessageRole::User,
            MessagePart::text(""),
            true,
            node.clone()
        )
        .unwrap(),
        json!({"type": "input_audio", "file_id": "file-private_recording", "format": {"type": "audio/pcm", "sample_rate": 8000}})
    );
    for (target, part) in [
        (scoped_files("other-project"), MessagePart::text("")),
        (scope.clone(), MessagePart::text("preserve this text")),
        (
            scope.clone(),
            MessagePart::new(ContentPart::Media(MediaPart::bytes(
                "audio/pcm",
                b"\0\0".as_slice(),
            ))),
        ),
    ] {
        assert_eq!(
            encode_part(&target, MessageRole::User, part, true, node.clone())
                .unwrap_err()
                .kind(),
            ErrorKind::InvalidInput
        );
    }
    assert!(!format!("{file:?} {node:?}").contains("private_recording"));
}

#[test]
fn inbound_portable_projection_rejects_native_audio_and_experimental_shapes() {
    for part in [
        json!({"type": "input_audio", "file_id": "file-example"}),
        json!({"type": "input_audio", "audio_url": "data:audio/pcm;base64,AAE=", "format": {"type": "audio/pcm", "sample_rate": 8000}}),
        json!({"type": "input_video_reference", "execution": "client", "video_id": "example"}),
    ] {
        let body = json!({"model": "fixture", "input": [{"role": "user", "content": [part]}]});
        assert_eq!(
            decode_responses_request(&serde_json::to_vec(&body).unwrap())
                .unwrap_err()
                .kind(),
            ErrorKind::Unsupported
        );
    }
    assert_eq!(
        decode_responses_request(
            br#"{"model":"fixture","input":"hello","reasoning":{"deadline":"24h"}}"#
        )
        .unwrap_err()
        .kind(),
        ErrorKind::Unsupported
    );
    assert_eq!(
        decode_responses_request(
            br#"{"model":"fixture","input":"hello","reasoning":{"experimental":{"persistent":{"deadline":"24h"}}}}"#
        )
        .unwrap_err()
        .kind(),
        ErrorKind::Unsupported
    );
}
