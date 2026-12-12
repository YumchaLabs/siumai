use base64::{Engine as _, engine::general_purpose::STANDARD};

use super::*;

const IMAGE: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+kv3cAAAAASUVORK5CYII=";

fn read_call(execution: ResponsesVideoExecution) -> Value {
    let mut item = json!({
        "id": "vr_1", "call_id": "call_read", "type": "video_read_call", "status": "completed",
        "execution": execution, "start_seconds": 1.0, "end_seconds": 3.0,
        "modalities": ["frames", "audio"], "compression": 0.05,
        "frames": {"fps": 2, "crop": {"x": 0, "y": 2, "width": 200, "height": 100},
            "size": {"width": 120, "height": 60}}
    });
    match execution {
        ResponsesVideoExecution::Server => item["file_id"] = json!("file-recording"),
        ResponsesVideoExecution::Client => item["video_id"] = json!("local-source"),
    }
    item
}

fn metadata_call(execution: ResponsesVideoExecution) -> Value {
    let mut item = json!({"type": "video_metadata_call", "id": "vm_1", "call_id": "call_meta", "execution": execution});
    match execution {
        ResponsesVideoExecution::Client => item["video_id"] = json!("local-source"),
        ResponsesVideoExecution::Server => item["file_id"] = json!("file-recording"),
    }
    item
}

fn hosted_output(image_url: &str) -> Vec<Value> {
    vec![
        metadata_call(ResponsesVideoExecution::Server),
        json!({"type": "video_metadata_call_output", "id": "vmo_1", "call_id": "call_meta", "execution": "server",
            "output": {"duration_seconds": 12.0, "width": 1920, "height": 1080, "has_audio": true}}),
        read_call(ResponsesVideoExecution::Server),
        json!({"type": "video_read_call_output", "id": "vro_1", "call_id": "call_read", "status": "completed", "execution": "server",
            "output": {"frames": [{"timestamp_seconds": 1.0, "image_url": image_url}],
                "audio": {"start_seconds": 1.0, "audio_url": "data:audio/pcm;base64,AAAA"},
                "prompt_cache_breakpoint": {"mode": "explicit", "ttl": "12h"}}, "future": true}),
    ]
}

fn response(output: &[Value]) -> Value {
    json!({"id": "resp_video", "model": model(), "status": "completed", "output": output})
}

fn decode_item(item: Value) -> OutputItem {
    serde_json::from_value(item).unwrap()
}

fn frame(
    decoder: &mut ResponsesStreamDecoder,
    event: Value,
) -> Result<DecodedResponsesStreamFrame, Error> {
    decoder.decode_native(&event.to_string())
}

#[test]
fn video_id_has_an_exact_utf8_byte_bound_and_a_redacted_debug() {
    let text = "é".repeat(32);
    let id = ResponsesVideoId::new(text.clone()).unwrap();
    assert_eq!(id.as_str(), text);
    assert!(!format!("{id:?}").contains(&text));
    assert!(ResponsesVideoId::new("é".repeat(33)).is_err());
    assert!(serde_json::from_value::<ResponsesVideoId>(json!("")).is_err());
}

#[test]
fn hosted_video_items_decode_to_typed_views_and_replay_losslessly() {
    let output = hosted_output(IMAGE);
    let wire = decode_response_resource(response(&output).to_string().as_bytes()).unwrap();
    let items = wire.video_items().collect::<Vec<_>>();
    assert!(
        matches!(items[0], ResponsesVideoItem::MetadataCall(call) if call.file_id.as_deref() == Some("file-recording"))
    );
    assert!(
        matches!(items[1], ResponsesVideoItem::MetadataOutput(result) if matches!(&result.output,
        ResponsesVideoResult::Data(data) if data.source_fps.is_none() && data.width == 1920))
    );
    assert!(
        matches!(items[2], ResponsesVideoItem::ReadCall(call) if call.compression == Some(0.05)
        && call.frames.as_ref().unwrap().crop.unwrap().y == 2)
    );
    assert!(
        matches!(items[3], ResponsesVideoItem::ReadOutput(result) if matches!(&result.output,
        ResponsesVideoResult::Data(data) if data.prompt_cache_breakpoint == Some(ResponsesCacheBreakpoint::TwelveHours)))
    );
    validate_native_output(&wire).unwrap();
    assert_eq!(serde_json::to_value(&wire.output).unwrap(), json!(output));
    assert!(!format!("{items:?}").contains(IMAGE));
}

#[test]
fn replay_rejects_incomplete_video_items_reused_identities_and_reordered_results() {
    let output = hosted_output(IMAGE);
    for invalid in [
        {
            let mut items = output.clone();
            items[2]["status"] = json!("incomplete");
            items
        },
        {
            let mut items = output.clone();
            items[3]["output"] = Value::Null;
            items
        },
        {
            let mut items = output.clone();
            items[3]["id"] = items[0]["id"].clone();
            items
        },
        {
            let mut items = output.clone();
            items.swap(2, 3);
            items
        },
        {
            let mut items = output.clone();
            items.pop();
            items
        },
    ] {
        let decoded: ResponseWire = serde_json::from_value(response(&invalid)).unwrap();
        assert_eq!(
            validate_native_output(&decoded).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
    }
}

#[test]
fn native_stream_reconciles_sparse_events_and_backfills_completed_video_and_timing() {
    let mut decoder = ResponsesStreamDecoder::new(scope(), model());
    let output = hosted_output(IMAGE);
    let timing = json!({"type": "reasoning_deadline", "id": "rd_1", "deadline": "2026-12-13T10:00:00Z", "reason": "activated"});
    let added = frame(
        &mut decoder,
        json!({"type": "response.output_item.added", "output_index": 0,
        "item": {"type": "video_metadata_call", "id": "vm_1", "call_id": "call_meta"}}),
    )
    .unwrap();
    assert!(added.native().video_item().is_none());
    let mut sparse_done = output[0].clone();
    sparse_done.as_object_mut().unwrap().remove("call_id");
    let done = frame(
        &mut decoder,
        json!({"type": "response.output_item.done", "output_index": 0, "item": sparse_done}),
    )
    .unwrap();
    assert!(
        matches!(done.native().video_item(), Some(ResponsesVideoItem::MetadataCall(call)) if call.call_id == "call_meta")
    );
    assert_eq!(done.native().wire().field("item").unwrap(), &sparse_done);
    for (index, item) in [
        (1, &output[1]),
        (2, &output[2]),
        (3, &output[3]),
        (4, &timing),
    ] {
        let placeholder = json!({"id": item["id"], "type": item["type"], "status": "in_progress"});
        let added = frame(&mut decoder, json!({"type": "response.output_item.added", "output_index": index, "item": placeholder})).unwrap();
        assert!(added.native().video_item().is_none());
        frame(
            &mut decoder,
            json!({"type": "response.output_item.done", "output_index": index, "item": item}),
        )
        .unwrap();
    }
    let mut read_output = output[3].clone();
    read_output["output"]["frames"][0]
        .as_object_mut()
        .unwrap()
        .remove("image_url");
    read_output["output"]
        .as_object_mut()
        .unwrap()
        .remove("prompt_cache_breakpoint");
    let terminal = json!({"type": "response.completed", "response": response(&[output[1].clone(), output[2].clone(), read_output])});
    let decoded = frame(&mut decoder, terminal.clone()).unwrap();
    assert_eq!(
        decoded
            .portable_events()
            .iter()
            .filter(|event| event.terminal().is_some())
            .count(),
        1
    );
    assert!(decoder.replay_status().is_available());
    let canonical = decoder.terminal_response().unwrap();
    validate_native_output(canonical).unwrap();
    assert_eq!(
        serde_json::to_value(&canonical.output).unwrap(),
        json!(output.into_iter().chain([timing]).collect::<Vec<_>>())
    );
    assert!(decoder.finish().unwrap().is_empty());
    assert!(frame(&mut decoder, terminal).is_err());
}

#[test]
fn video_stream_rejects_changed_identity_and_reordered_terminal_snapshot() {
    let call = metadata_call(ResponsesVideoExecution::Client);
    let read = read_call(ResponsesVideoExecution::Client);
    let mut decoder = ResponsesStreamDecoder::new(scope(), model());
    frame(
        &mut decoder,
        json!({"type": "response.output_item.added", "output_index": 0, "item": call}),
    )
    .unwrap();
    let mut changed = call.clone();
    changed["call_id"] = json!("wrong-call");
    assert_eq!(
        frame(
            &mut decoder,
            json!({"type": "response.output_item.done", "output_index": 0, "item": changed})
        )
        .unwrap_err()
        .kind(),
        ErrorKind::Protocol
    );

    let mut decoder = ResponsesStreamDecoder::new(scope(), model());
    for (index, item) in [(0, &call), (1, &read)] {
        frame(
            &mut decoder,
            json!({"type": "response.output_item.added", "output_index": index, "item": item}),
        )
        .unwrap();
    }
    assert_eq!(
        frame(
            &mut decoder,
            json!({"type": "response.completed", "response": response(&[read, call])})
        )
        .unwrap_err()
        .kind(),
        ErrorKind::Protocol
    );
}

#[test]
fn sparse_read_call_backfills_nested_crop_and_size_without_hiding_conflicts() {
    let added = read_call(ResponsesVideoExecution::Client);
    for conflict in [None, Some("done"), Some("terminal")] {
        let mut decoder = ResponsesStreamDecoder::new(scope(), model());
        frame(
            &mut decoder,
            json!({"type": "response.output_item.added", "output_index": 0, "item": added}),
        )
        .unwrap();
        let mut done = json!({"type": "video_read_call", "id": "vr_1", "status": "completed",
            "start_seconds": 1.0, "end_seconds": 3.0, "modalities": ["frames", "audio"], "compression": 0.05,
            "frames": {"crop": {"width": 200}, "size": {"height": 60}}});
        if conflict == Some("done") {
            done["frames"]["size"]["width"] = json!(90);
        }
        let decoded = frame(
            &mut decoder,
            json!({"type": "response.output_item.done", "output_index": 0, "item": done}),
        )
        .unwrap();
        assert_eq!(decoded.native().wire().field("item"), Some(&done));
        let Some(ResponsesVideoItem::ReadCall(call)) = decoded.native().video_item() else {
            panic!("reconciled read call expected");
        };
        let frames = call.frames.as_ref().unwrap();
        assert_eq!(frames.fps, 2.0);
        assert_eq!(frames.crop.unwrap().y, 2);
        assert_eq!(
            frames.size.unwrap().width,
            if conflict == Some("done") { 90 } else { 120 }
        );

        let mut terminal = json!({"type": "video_read_call", "id": "vr_1", "frames": {"crop": {"y": 2}, "size": {"height": 60}}});
        if conflict == Some("terminal") {
            terminal["frames"]["crop"]["y"] = json!(3);
        }
        frame(
            &mut decoder,
            json!({"type": "response.completed", "response": response(&[terminal])}),
        )
        .unwrap();
        assert_eq!(
            decoder.replay_status().provider_item_conflicts(),
            usize::from(conflict.is_some())
        );
        let mut expected = added.clone();
        match conflict {
            Some("done") => expected["frames"]["size"]["width"] = json!(90),
            Some("terminal") => expected["frames"]["crop"]["y"] = json!(3),
            _ => {}
        }
        assert_eq!(
            decoder.terminal_response().unwrap().output[0]
                .to_value()
                .unwrap(),
            expected
        );
    }
}

#[test]
fn native_terminal_recovers_assistant_phase_and_encrypted_reasoning() {
    let mut decoder = ResponsesStreamDecoder::new(scope(), model());
    let reasoning = json!({"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "encrypted-state"});
    let message = json!({"type": "message", "id": "msg_1", "role": "assistant", "content": [], "phase": "final_answer"});
    let output = [reasoning, message];
    let missing = ["encrypted_content", "phase"];
    let mut terminal = output.clone();
    for (index, (item, field)) in output.iter().zip(missing).enumerate() {
        terminal[index].as_object_mut().unwrap().remove(field);
        frame(&mut decoder, json!({"type": "response.output_item.added", "output_index": index, "item": terminal[index]})).unwrap();
        frame(
            &mut decoder,
            json!({"type": "response.output_item.done", "output_index": index, "item": item}),
        )
        .unwrap();
    }
    frame(
        &mut decoder,
        json!({"type": "response.completed", "response": response(&terminal)}),
    )
    .unwrap();
    assert!(decoder.replay_status().is_available());
    assert_eq!(
        serde_json::to_value(&decoder.terminal_response().unwrap().output).unwrap(),
        json!(output)
    );
}

#[test]
fn client_outputs_use_original_call_ids_and_validate_requested_media() {
    let metadata = decode_item(metadata_call(ResponsesVideoExecution::Client));
    let Some(ResponsesVideoItem::MetadataCall(metadata)) = metadata.video_item() else {
        panic!("metadata call expected");
    };
    let properties = ResponsesVideoMetadata {
        duration_seconds: 12.0,
        width: 1280,
        height: 720,
        has_audio: true,
        source_fps: None,
    };
    assert!(
        ResponsesClientVideoOutput::metadata(
            metadata,
            ResponsesVideoResult::Data(properties.clone())
        )
        .is_err()
    );
    let properties = ResponsesVideoMetadata {
        source_fps: Some(29.97),
        ..properties
    };
    let result =
        ResponsesClientVideoOutput::metadata(metadata, ResponsesVideoResult::Data(properties))
            .unwrap();
    let (encoded, _) = result.encode(1024).unwrap();
    assert_eq!(
        encoded,
        json!({"type": "video_metadata_call_output", "execution": "client", "call_id": "call_meta",
        "output": {"duration_seconds": 12.0, "width": 1280, "height": 720, "has_audio": true, "source_fps": 29.97}})
    );
    let read = decode_item(read_call(ResponsesVideoExecution::Client));
    let Some(ResponsesVideoItem::ReadCall(read)) = read.video_item() else {
        panic!("read call expected");
    };
    let media = ResponsesVideoMedia::default()
        .with_frames(vec![
            ResponsesVideoFrame::new(1.0, IMAGE),
            ResponsesVideoFrame::new(1.5, IMAGE),
        ])
        .with_audio(ResponsesVideoAudio::new(1.0, wave_url(100)))
        .with_prompt_cache_breakpoint(ResponsesCacheBreakpoint::ThirtyMinutes);
    let output =
        ResponsesClientVideoOutput::read(read, ResponsesVideoResult::Data(media.clone())).unwrap();
    assert!(output.encode(100).is_err());
    let (encoded, _) = output.encode(4096).unwrap();
    assert_eq!(encoded["call_id"], "call_read");
    assert_eq!(encoded["status"], "completed");
    assert_eq!(encoded["execution"], "client");
    assert_eq!(
        encoded["output"]["prompt_cache_breakpoint"],
        json!({"mode": "explicit", "ttl": "30m"})
    );
    for invalid in [
        media.clone().with_frames(vec![
            ResponsesVideoFrame::new(1.0, IMAGE),
            ResponsesVideoFrame::new(1.0, IMAGE),
        ]),
        media
            .clone()
            .with_frames(vec![ResponsesVideoFrame::new(3.0, IMAGE)]),
        media.clone().with_frames(vec![ResponsesVideoFrame::new(
            1.0,
            "https://example.com/frame.png",
        )]),
        media.clone().with_frames(vec![ResponsesVideoFrame::new(
            1.0,
            "data:image/jpeg;base64,AAAA",
        )]),
        media
            .clone()
            .with_audio(ResponsesVideoAudio::new(1.0, wave_url(99))),
        media.with_audio(ResponsesVideoAudio::new(1.1, wave_url(100))),
    ] {
        assert!(
            ResponsesClientVideoOutput::read(read, ResponsesVideoResult::Data(invalid)).is_err()
        );
    }
    let hosted = decode_item(read_call(ResponsesVideoExecution::Server));
    let Some(ResponsesVideoItem::ReadCall(hosted)) = hosted.video_item() else {
        panic!("hosted read call expected");
    };
    assert!(
        ResponsesClientVideoOutput::read(
            hosted,
            ResponsesVideoResult::Diagnostic("Not available".into())
        )
        .is_err()
    );
}

fn wave_url(samples: u32) -> String {
    let data_size = samples * 2;
    let mut bytes = b"RIFF".to_vec();
    bytes.extend((36 + data_size).to_le_bytes());
    bytes.extend(b"WAVEfmt \x10\0\0\0\x01\0\x01\0\x40\x1f\0\0\x80\x3e\0\0\x02\0\x10\0data");
    bytes.extend(data_size.to_le_bytes());
    bytes.resize(44 + data_size as usize, 0);
    format!("data:audio/wav;base64,{}", STANDARD.encode(bytes))
}

#[test]
fn client_video_extensible_wav_enforces_minimum_duration_and_read_end() {
    let mut wire = read_call(ResponsesVideoExecution::Client);
    wire["modalities"] = json!(["audio"]);
    wire["frames"] = Value::Null;
    let read = decode_item(wire);
    let Some(ResponsesVideoItem::ReadCall(read)) = read.video_item() else {
        panic!("audio read call expected");
    };
    for float in [false, true] {
        let encode = |samples| {
            let data = STANDARD.encode(extensible_wave(samples, 8_000, float));
            let audio = ResponsesVideoAudio::new(1.0, format!("data:audio/wav;base64,{data}"));
            ResponsesClientVideoOutput::read(
                read,
                ResponsesVideoResult::Data(ResponsesVideoMedia::default().with_audio(audio)),
            )
        };
        assert!(encode(99).unwrap_err().message().contains("12.5 ms"));
        assert!(encode(100).is_ok());
        assert!(encode(16_000).is_ok());
        assert!(
            encode(16_001)
                .unwrap_err()
                .message()
                .contains("beyond the requested interval")
        );
    }
}

#[test]
fn native_input_charges_canonical_media_and_native_items_against_one_body_limit() {
    let output = hosted_output(IMAGE);
    let wire: ResponseWire = serde_json::from_value(response(&output)).unwrap();
    let request = LanguageRequest::new(vec![Message::new(
        MessageRole::User,
        [MessagePart::new(ContentPart::Media(MediaPart::bytes(
            "image/png",
            vec![0; 800],
        )))],
    )]);
    let options = RequestEncodingOptions::new(false);
    struct NoMediaAnnotations;
    impl ResponsesContentAnnotationResolver for NoMediaAnnotations {
        fn resolve_content(
            &self,
            _: &ContentAnnotations,
        ) -> Result<ResponsesContentNodeOptions, Error> {
            Ok(ResponsesContentNodeOptions::default())
        }
    }
    let insertions = [ResponsesInputInsertion {
        before_message: 1,
        item: ResponsesContinuationItem::Output(&wire.output),
    }];
    let encode = |maximum| {
        encode_request_with_native_input(
            &scope(),
            &model(),
            &request,
            &options,
            &NoMediaAnnotations,
            ResponsesNativeInput {
                insertions: &insertions,
                previous_output: &[],
                maximum_bytes: maximum,
            },
        )
    };
    let body = encode(8192).unwrap();
    let size = serde_json::to_vec(&body).unwrap().len();
    assert_eq!(encode(size).unwrap(), body);
    assert_eq!(
        encode(size - 1).unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert!(encode(512).unwrap_err().message().contains("media"));
}
