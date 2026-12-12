use siumai_core::MediaPart;
use siumai_transport::{ProviderHttpTransportSettings, TransportLimits};
use wiremock::matchers::{body_json, body_partial_json};

use super::*;
use crate::{
    GPT_6_3_ASTRA, OpenAiClientVideoOutput, OpenAiResponsesContentOptions, OpenAiResponsesInput,
    OpenAiResponsesInputTokenCountRequest, OpenAiResponsesRetrieveOptions,
    OpenAiVideoCacheBreakpoint, OpenAiVideoFrame, OpenAiVideoId, OpenAiVideoItem, OpenAiVideoMedia,
    OpenAiVideoMetadata, OpenAiVideoReadExecution, OpenAiVideoReference, OpenAiVideoResult,
};

const PNG: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+kv3cAAAAASUVORK5CYII=";

pub(super) fn local_provider(server: &MockServer) -> crate::OpenAiProviderBuilder {
    OpenAiProvider::builder(OpenAiCredential::unauthenticated())
        .with_endpoint(EndpointConfig::local_explicit(format!("{}/v1", server.uri())).unwrap())
        .with_replay_domain(
            ReplayDomain::custom(ReplayDomainId::new("video-http-test").unwrap())
                .with_caller_scope(ReplayDomainId::new("fixture-project").unwrap()),
        )
}

fn video_options(execution: OpenAiVideoReadExecution) -> OpenAiResponsesOptions {
    OpenAiResponsesOptions::default().with_tool(OpenAiResponsesTool::video_read(execution))
}

fn source_message(reference: OpenAiVideoReference) -> Message {
    let options = OpenAiResponsesContentOptions::new()
        .with_video(reference)
        .with_cache_ttl(OpenAiPromptCacheTtl::TwelveHours);
    let part = MessagePart::text("")
        .with_provider_annotation(&options)
        .unwrap();
    Message::new(
        MessageRole::User,
        [MessagePart::text("Describe the clip."), part],
    )
}

fn client_source() -> Message {
    source_message(OpenAiVideoReference::Client(
        OpenAiVideoId::new("caller-source").unwrap(),
    ))
}

fn client_calls() -> Vec<Value> {
    vec![
        json!({"type": "video_metadata_call", "id": "vm_1", "call_id": "call_meta", "execution": "client", "video_id": "caller-source"}),
        json!({"type": "video_read_call", "id": "vr_1", "call_id": "call_read", "status": "completed", "execution": "client", "video_id": "caller-source",
            "start_seconds": 1.0, "end_seconds": 2.0, "modalities": ["frames"], "frames": {"fps": 1.0}, "compression": 0.05}),
    ]
}

fn resource(id: &str, output: &[Value]) -> Value {
    json!({"id": id, "model": GPT_6_3_ASTRA, "status": "completed", "output": output})
}

fn client_results(batch: &crate::OpenAiResponsesOutputBatch) -> [OpenAiClientVideoOutput; 2] {
    let items = batch.video_items().collect::<Vec<_>>();
    let [
        OpenAiVideoItem::MetadataCall(metadata),
        OpenAiVideoItem::ReadCall(read),
    ] = items.as_slice()
    else {
        panic!("client calls expected");
    };
    let metadata = OpenAiClientVideoOutput::metadata(
        metadata,
        OpenAiVideoResult::Data(OpenAiVideoMetadata {
            duration_seconds: 2.0,
            width: 640,
            height: 480,
            has_audio: false,
            source_fps: Some(30.0),
        }),
    )
    .unwrap();
    let read = OpenAiClientVideoOutput::read(
        read,
        OpenAiVideoResult::Data(
            OpenAiVideoMedia::default()
                .with_frames(vec![OpenAiVideoFrame::new(1.0, PNG)])
                .with_prompt_cache_breakpoint(OpenAiVideoCacheBreakpoint::ThirtyMinutes),
        ),
    )
    .unwrap();
    [metadata, read]
}

fn client_results_wire() -> [Value; 2] {
    [
        json!({"type": "video_metadata_call_output", "execution": "client", "call_id": "call_meta", "output": {"duration_seconds": 2.0, "width": 640, "height": 480, "has_audio": false, "source_fps": 30.0}}),
        json!({"type": "video_read_call_output", "execution": "client", "status": "completed", "call_id": "call_read",
            "output": {"frames": [{"timestamp_seconds": 1.0, "image_url": PNG}], "prompt_cache_breakpoint": {"mode": "explicit", "ttl": "30m"}}}),
    ]
}

#[tokio::test]
async fn video_request_policy_checks_final_tools_modes_and_user_anchors_before_submission() {
    let server = MockServer::start().await;
    let provider = local_provider(&server).build().unwrap();
    let model = provider.responses(GPT_6_3_ASTRA).unwrap();
    let hosted_ref =
        OpenAiVideoReference::server(provider.files().reference("file-recording").unwrap());
    let source = LanguageRequest::new(vec![source_message(hosted_ref.clone())]);
    let client_request = LanguageRequest::new(vec![client_source()]);
    let server_tool = video_options(OpenAiVideoReadExecution::Server);
    let client_tool = video_options(OpenAiVideoReadExecution::Client);
    let with = |options: &OpenAiResponsesOptions| {
        CallOptions::default()
            .with_provider_options_for(&model, options)
            .unwrap()
    };

    assert_eq!(
        model
            .generate(client_request.clone(), with(&client_tool))
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::Unsupported
    );
    assert_eq!(
        model
            .stream(client_request.clone(), with(&client_tool))
            .await
            .err()
            .unwrap()
            .kind(),
        ErrorKind::Unsupported
    );
    for (request, options, expected) in [
        (source.clone(), with(&client_tool), "execution mode"),
        (client_request.clone(), with(&server_tool), "execution mode"),
        (
            source.clone(),
            CallOptions::default(),
            "require the video_read tool",
        ),
        (
            source.clone(),
            with(&server_tool).with_tools_disabled(true),
            "require the video_read tool",
        ),
        (
            source.clone(),
            with(
                &server_tool
                    .clone()
                    .with_tool(OpenAiResponsesTool::video_read(
                        OpenAiVideoReadExecution::Server,
                    )),
            ),
            "at most one",
        ),
        (
            source.clone(),
            with(&server_tool)
                .with_raw_provider_options_for(&model, json!({"multi_agent": {"enabled": true}}))
                .unwrap(),
            "multi_agent",
        ),
        (
            source.clone(),
            with(&server_tool)
                .with_raw_provider_options_for(&model, json!({"conversation": "conv_1"}))
                .unwrap(),
            "Conversations",
        ),
        (
            client_request,
            with(&client_tool)
                .with_raw_provider_options_for(&model, json!({"conversation": "conv_1"}))
                .unwrap(),
            "Conversations",
        ),
        (
            source
                .clone()
                .with_tools([ToolSpec::new("lookup", None, json!({"type": "object"})).unwrap()]),
            with(&server_tool),
            "client-handled",
        ),
        (
            source.clone(),
            with(&server_tool.clone().with_tool(
                OpenAiToolSearchTool::client("Look up tools", json!({"type": "object"})).into(),
            )),
            "client-handled",
        ),
        (
            LanguageRequest::new(vec![Message::new(
                MessageRole::Assistant,
                [hosted_ref.into_part().unwrap()],
            )]),
            with(&server_tool),
            "user message",
        ),
    ] {
        let error = model.generate_native(request, options).await.unwrap_err();
        assert!(error.message().contains(expected), "{error}");
    }
    for source in [
        MediaPart::bytes("video/mp4", [1, 2, 3].as_slice()),
        MediaPart::url("video/mp4", "https://example.com/recording.mp4"),
    ] {
        let request = LanguageRequest::new(vec![Message::new(
            MessageRole::User,
            [MessagePart::new(ContentPart::Media(source))],
        )]);
        assert_eq!(
            model
                .generate_native(request, with(&server_tool))
                .await
                .unwrap_err()
                .kind(),
            ErrorKind::Unsupported
        );
    }
    let resource = provider.responses_resource();
    for tool in [
        server_tool.tools[0].clone(),
        OpenAiResponsesTool::raw(json!({"type": "video_read", "execution": "client"})).unwrap(),
    ] {
        let error = resource
            .count_input_tokens(
                OpenAiResponsesInputTokenCountRequest::new().with_tool(tool),
                CallOptions::default(),
            )
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Unsupported);
    }
    assert!(server.received_requests().await.unwrap().is_empty());
}

#[tokio::test]
async fn stored_http_continuation_validates_call_order_and_sends_only_new_item_outputs() {
    let server = MockServer::start().await;
    let provider = local_provider(&server)
        .with_responses_defaults(video_options(OpenAiVideoReadExecution::Client))
        .build()
        .unwrap();
    let model = provider.responses(GPT_6_3_ASTRA).unwrap();
    let expected_source = json!({"type": "input_video_reference", "execution": "client", "video_id": "caller-source", "prompt_cache_breakpoint": {"mode": "explicit", "ttl": "12h"}});
    Mock::given(method("POST")).and(path("/v1/responses")).and(body_partial_json(json!({
        "input": [{"role": "user", "content": [{"type": "input_text", "text": "Describe the clip."}, expected_source]}],
        "tools": [{"type": "video_read", "execution": "client"}]
    }))).respond_with(ResponseTemplate::new(200).set_body_json(resource("resp_stored", &client_calls()))).expect(1).mount(&server).await;

    let first = model
        .generate_native(
            LanguageRequest::new(vec![client_source()]),
            CallOptions::default(),
        )
        .await
        .unwrap();
    let batch = first.output_batch().unwrap();
    let [metadata, read] = client_results(&batch);
    let stored = OpenAiResponsesInput::from_previous_response(batch);
    let invalid = stored
        .clone()
        .with_video_output(read.clone())
        .with_video_output(metadata.clone());
    assert!(
        model
            .generate_native(invalid, CallOptions::default())
            .await
            .unwrap_err()
            .message()
            .contains("provider output order")
    );
    let missing = stored.clone().with_video_output(metadata.clone());
    assert!(
        model
            .generate_native(missing, CallOptions::default())
            .await
            .unwrap_err()
            .message()
            .contains("missing results")
    );
    let interrupted = stored
        .clone()
        .with_video_output(metadata.clone())
        .with_message(Message::user("Continue."))
        .with_video_output(read.clone());
    assert!(
        model
            .generate_native(interrupted, CallOptions::default())
            .await
            .unwrap_err()
            .message()
            .contains("precede the next message")
    );
    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .and(body_json(json!({
            "model": GPT_6_3_ASTRA, "stream": false, "previous_response_id": "resp_stored",
            "tools": [{"type": "video_read", "execution": "client"}],
            "input": client_results_wire(),
        })))
        .respond_with(ResponseTemplate::new(200).set_body_json(resource("resp_answer", &[])))
        .expect(1)
        .mount(&server)
        .await;
    let result = model
        .generate_native(
            stored.with_video_output(metadata).with_video_output(read),
            CallOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(result.native().id, "resp_answer");
    assert_eq!(server.received_requests().await.unwrap().len(), 2);
}

#[tokio::test]
async fn stateless_http_replays_client_calls_and_new_results_in_wire_order() {
    let server = MockServer::start().await;
    let provider = local_provider(&server)
        .with_responses_defaults(OpenAiResponsesOptions {
            store: Some(false),
            include: vec![OpenAiResponseInclude::ReasoningEncryptedContent],
            ..video_options(OpenAiVideoReadExecution::Client)
        })
        .build()
        .unwrap();
    let model = provider.responses(GPT_6_3_ASTRA).unwrap();
    let request = LanguageRequest::new(vec![client_source()]).with_tools([ToolSpec::new(
        "lookup",
        None,
        json!({"type": "object"}),
    )
    .unwrap()]);
    let mut body = json!({"model": GPT_6_3_ASTRA, "stream": false, "store": false,
        "include": ["reasoning.encrypted_content"], "tools": [{"type": "function", "name": "lookup", "parameters": {"type": "object"}}, {"type": "video_read", "execution": "client"}],
        "input": [{"role": "user", "content": [{"type": "input_text", "text": "Describe the clip."},
            {"type": "input_video_reference", "execution": "client", "video_id": "caller-source", "prompt_cache_breakpoint": {"mode": "explicit", "ttl": "12h"}}]}]});
    let [metadata_call, read_call]: [Value; 2] = client_calls().try_into().unwrap();
    let output = [
        json!({"type": "reasoning", "id": "rs_client", "summary": [], "encrypted_content": "encrypted-client-reasoning"}),
        metadata_call,
        json!({"type": "function_call", "id": "fc_label", "call_id": "call_label", "name": "lookup", "arguments": "{}", "status": "completed"}),
        read_call,
    ];
    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .and(body_json(body.clone()))
        .respond_with(ResponseTemplate::new(200).set_body_json(resource("resp_client", &output)))
        .expect(1)
        .mount(&server)
        .await;
    let batch = model
        .generate_native(request.clone(), CallOptions::default())
        .await
        .unwrap()
        .output_batch()
        .unwrap();
    let [metadata, read] = client_results(&batch);
    let stored = OpenAiResponsesInput::from_previous_response(batch.clone())
        .with_video_output(metadata.clone())
        .with_video_output(read.clone());
    assert!(
        model
            .generate_native(stored, CallOptions::default())
            .await
            .unwrap_err()
            .message()
            .contains("unstored OpenAI turn")
    );

    let input = OpenAiResponsesInput::from(request)
        .with_output(batch.clone())
        .with_video_output(metadata)
        .with_message(Message::tool_result(ToolResult {
            call_id: "call_label".into(),
            name: "lookup".into(),
            outcome: ToolOutcome::Success {
                value: json!("fixture label"),
            },
        }))
        .with_video_output(read);
    let mut duplicate_call = client_calls().remove(1);
    duplicate_call["call_id"] = json!("call_meta");
    duplicate_call["id"] = json!("vr_duplicate");
    Mock::given(method("GET"))
        .and(path("/v1/responses/resp_duplicate"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(resource("resp_duplicate", &[duplicate_call])),
        )
        .expect(1)
        .mount(&server)
        .await;
    let duplicate = provider
        .responses_resource()
        .retrieve_output_batch(
            "resp_duplicate",
            OpenAiResponsesRetrieveOptions::default(),
            CallOptions::default(),
        )
        .await
        .unwrap();
    for duplicate in [batch, duplicate] {
        let error = model
            .generate_native(input.clone().with_output(duplicate), CallOptions::default())
            .await
            .unwrap_err();
        assert!(
            error
                .message()
                .contains("duplicate native item or call identities")
        );
    }

    let [metadata, read] = client_results_wire();
    body["input"]
        .as_array_mut()
        .unwrap()
        .extend(output.into_iter().chain([
        metadata,
        json!({"type": "function_call_output", "call_id": "call_label", "output": "fixture label"}),
        read,
    ]));
    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .and(body_json(body))
        .respond_with(ResponseTemplate::new(200).set_body_json(resource("resp_answer", &[])))
        .expect(1)
        .mount(&server)
        .await;
    let response = model
        .generate_native(input, CallOptions::default())
        .await
        .unwrap();
    assert_eq!(response.native().id, "resp_answer");
}

fn hosted_history() -> Vec<Value> {
    let frame = format!(
        "data:image/png;base64,iVBORw0KGgoA{}",
        "AAAA".repeat(272_000)
    );
    vec![
        json!({"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "opaque-ciphertext"}),
        json!({"type": "video_read_call", "id": "vr_1", "call_id": "call_read", "status": "completed", "execution": "server", "file_id": "file-recording",
            "start_seconds": 1.0, "end_seconds": 2.0, "modalities": ["frames"], "frames": {"fps": 1.0}, "compression": 0.05}),
        json!({"type": "video_read_call_output", "id": "vro_1", "call_id": "call_read", "status": "completed", "execution": "server",
            "output": {"frames": [{"timestamp_seconds": 1.0, "image_url": frame}], "prompt_cache_breakpoint": {"mode": "explicit"}}}),
        json!({"type": "message", "id": "msg_1", "role": "assistant", "phase": "final_answer", "status": "completed", "content": [{"type": "output_text", "text": "A slide.", "annotations": []}]}),
    ]
}

#[tokio::test]
async fn stateless_http_replays_large_hosted_output_without_core_opaque_items() {
    let server = MockServer::start().await;
    let defaults = OpenAiResponsesOptions {
        store: Some(false),
        include: vec![OpenAiResponseInclude::ReasoningEncryptedContent],
        ..video_options(OpenAiVideoReadExecution::Server)
    };
    let provider = local_provider(&server)
        .with_responses_defaults(defaults)
        .build()
        .unwrap();
    let model = provider.responses(GPT_6_3_ASTRA).unwrap();
    let source = LanguageRequest::new(vec![source_message(OpenAiVideoReference::Server(
        provider.files().reference("file-recording").unwrap(),
    ))]);
    let output = hosted_history();
    let start_input = json!({"role": "user", "content": [
        {"type": "input_text", "text": "Describe the clip."},
        {"type": "input_video_reference", "execution": "server", "file_id": "file-recording", "prompt_cache_breakpoint": {"mode": "explicit", "ttl": "12h"}}
    ]});
    let mut body = json!({"model": GPT_6_3_ASTRA, "input": [start_input], "stream": false, "store": false,
        "include": ["reasoning.encrypted_content"], "tools": [{"type": "video_read", "execution": "server"}]});
    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .and(body_json(body.clone()))
        .respond_with(ResponseTemplate::new(200).set_body_json(resource("resp_hosted", &output)))
        .expect(2)
        .mount(&server)
        .await;
    let error = model
        .generate(source.clone(), CallOptions::default())
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::ResponseLimit);
    assert!(error.message().contains("native Responses"));
    let native = model
        .generate_native(source.clone(), CallOptions::default())
        .await
        .unwrap();
    assert_eq!(
        native.portable().unwrap_err().kind(),
        ErrorKind::ResponseLimit
    );
    assert_eq!(native.video_items().count(), 2);
    let batch = native.output_batch().unwrap();
    let follow_up = Message::user("Describe the title.");
    let input = OpenAiResponsesInput::from(source)
        .with_output(batch)
        .with_message(follow_up);
    body["input"].as_array_mut().unwrap().extend(output);
    body["input"].as_array_mut().unwrap().push(
        json!({"role": "user", "content": [{"type": "input_text", "text": "Describe the title."}]}),
    );
    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .and(body_json(body))
        .respond_with(ResponseTemplate::new(200).set_body_json(resource("resp_follow_up", &[])))
        .expect(1)
        .mount(&server)
        .await;
    let result = model
        .generate_native(input.clone(), CallOptions::default())
        .await
        .unwrap();
    assert_eq!(result.native().id, "resp_follow_up");

    let constrained = local_provider(&server)
        .with_http_transport_settings(
            ProviderHttpTransportSettings::default()
                .with_limits(TransportLimits {
                    max_request_bytes: 1024 * 1024,
                    ..TransportLimits::default()
                })
                .unwrap(),
        )
        .with_responses_defaults(OpenAiResponsesOptions {
            store: Some(false),
            ..video_options(OpenAiVideoReadExecution::Server)
        })
        .build()
        .unwrap();
    let error = constrained
        .responses(GPT_6_3_ASTRA)
        .unwrap()
        .generate_native(input, CallOptions::default())
        .await
        .unwrap_err();
    assert!(error.message().contains("byte limit"));
}

#[tokio::test]
async fn oversized_hosted_sse_has_one_portable_terminal_and_a_replayable_native_frame() {
    let server = MockServer::start().await;
    let provider = local_provider(&server)
        .with_responses_defaults(video_options(OpenAiVideoReadExecution::Server))
        .build()
        .unwrap();
    let model = provider.responses(GPT_6_3_ASTRA).unwrap();
    let request = LanguageRequest::new(vec![source_message(OpenAiVideoReference::server(
        provider.files().reference("file-recording").unwrap(),
    ))]);
    let output = hosted_history();
    let terminal =
        json!({"type": "response.completed", "response": resource("resp_sse_hosted", &output)});
    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .and(body_partial_json(json!({"stream": true})))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_raw(format!("data: {terminal}\n\n"), "text/event-stream"),
        )
        .expect(2)
        .mount(&server)
        .await;
    let mut portable = model
        .stream(request.clone(), CallOptions::default())
        .await
        .unwrap();
    let mut terminals = 0;
    while let Some(event) = portable.next().await {
        if let Some(terminal) = event.terminal() {
            let StreamTerminal::Failed { error, .. } = terminal else {
                panic!("expected a portable response limit");
            };
            assert_eq!(error.kind(), ErrorKind::ResponseLimit);
            terminals += 1;
        }
    }
    assert_eq!(terminals, 1);

    let mut native = model
        .stream_native(request, CallOptions::default())
        .await
        .unwrap();
    let frame = native.next().await.unwrap().unwrap();
    assert!(
        matches!(frame.terminal(), Some(StreamTerminal::Failed { error, .. }) if error.kind() == ErrorKind::ResponseLimit)
    );
    assert_eq!(
        frame.canonical_terminal_response().unwrap().status.as_str(),
        "completed"
    );
    let batch = frame.output_batch().unwrap();
    assert_eq!(serde_json::to_value(batch.items()).unwrap(), json!(output));
    assert!(native.next().await.is_none());
}

#[tokio::test]
async fn stored_hosted_follow_up_does_not_require_media_urls_from_the_previous_response() {
    let server = MockServer::start().await;
    let provider = local_provider(&server)
        .with_responses_defaults(video_options(OpenAiVideoReadExecution::Server))
        .build()
        .unwrap();
    let model = provider.responses(GPT_6_3_ASTRA).unwrap();
    let request = LanguageRequest::new(vec![source_message(OpenAiVideoReference::server(
        provider.files().reference("file-recording").unwrap(),
    ))]);
    let mut output = hosted_history();
    output[2]["output"]["frames"][0]
        .as_object_mut()
        .unwrap()
        .remove("image_url");
    Mock::given(method("GET"))
        .and(path("/v1/responses/resp_omitted"))
        .respond_with(ResponseTemplate::new(200).set_body_json(resource("resp_omitted", &output)))
        .expect(1)
        .mount(&server)
        .await;
    let batch = provider
        .responses_resource()
        .retrieve_output_batch(
            "resp_omitted",
            OpenAiResponsesRetrieveOptions::default(),
            CallOptions::default(),
        )
        .await
        .unwrap();
    let new_message = Message::user("Summarize the title.");
    let inline = OpenAiResponsesInput::from(request)
        .with_output(batch.clone())
        .with_message(new_message.clone());
    assert!(
        model
            .generate_native(inline, CallOptions::default())
            .await
            .unwrap_err()
            .message()
            .contains("requires the media URLs")
    );
    Mock::given(method("POST")).and(path("/v1/responses")).and(body_json(json!({
        "model": GPT_6_3_ASTRA, "stream": false, "previous_response_id": "resp_omitted",
        "tools": [{"type": "video_read", "execution": "server"}],
        "input": [{"role": "user", "content": [{"type": "input_text", "text": "Summarize the title."}]}],
    }))).respond_with(ResponseTemplate::new(200).set_body_json(resource("resp_follow_up", &[]))).expect(1).mount(&server).await;
    let response = model
        .generate_native(
            OpenAiResponsesInput::from_previous_response(batch).with_message(new_message),
            CallOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(response.native().id, "resp_follow_up");
}

#[tokio::test]
async fn native_stream_and_retrieval_bind_output_batches_to_replay_domain_and_model() {
    let server = MockServer::start().await;
    let provider = local_provider(&server)
        .with_responses_defaults(video_options(OpenAiVideoReadExecution::Client))
        .build()
        .unwrap();
    let model = provider.responses(GPT_6_3_ASTRA).unwrap();
    let [metadata, read]: [Value; 2] = client_calls().try_into().unwrap();
    let events = [
        json!({"type": "response.output_item.added", "output_index": 0, "item": {"type": "video_metadata_call", "id": "vm_1"}}),
        json!({"type": "response.output_item.done", "output_index": 0, "item": metadata}),
        json!({"type": "response.completed", "response": resource("resp_stream", &[read])}),
    ].iter().map(|event| format!("data: {event}\n\n")).collect::<String>();
    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .and(body_partial_json(json!({"stream": true})))
        .respond_with(ResponseTemplate::new(200).set_body_raw(events, "text/event-stream"))
        .expect(1)
        .mount(&server)
        .await;
    let mut stream = model
        .stream_native(
            LanguageRequest::new(vec![client_source()]),
            CallOptions::default(),
        )
        .await
        .unwrap();
    let added = stream.next().await.unwrap().unwrap();
    assert!(added.video_item().is_none());
    assert!(added.output_batch().is_err());
    let done = stream.next().await.unwrap().unwrap();
    assert!(matches!(
        done.video_item(),
        Some(OpenAiVideoItem::MetadataCall(_))
    ));
    let terminal = stream.next().await.unwrap().unwrap();
    assert!(terminal.is_terminal());
    assert_eq!(terminal.terminal_video_items().count(), 2);
    assert!(stream.next().await.is_none());
    let streamed = terminal.output_batch().unwrap();

    Mock::given(method("GET"))
        .and(path("/v1/responses/resp_stream"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(resource("resp_stream", &client_calls())),
        )
        .expect(1)
        .mount(&server)
        .await;
    let retrieved = provider
        .responses_resource()
        .retrieve_output_batch(
            "resp_stream",
            OpenAiResponsesRetrieveOptions::default(),
            CallOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(retrieved.items(), streamed.items());
    let other_model = provider.responses("another-model").unwrap();
    let input = OpenAiResponsesInput::from_previous_response(retrieved);
    assert!(
        other_model
            .generate_native(input.clone(), CallOptions::default())
            .await
            .unwrap_err()
            .message()
            .contains("different model")
    );
    let foreign = local_provider(&server)
        .with_replay_domain(ReplayDomain::custom(
            ReplayDomainId::new("foreign-endpoint").unwrap(),
        ))
        .build()
        .unwrap()
        .responses(GPT_6_3_ASTRA)
        .unwrap();
    assert!(
        foreign
            .generate_native(input, CallOptions::default())
            .await
            .unwrap_err()
            .message()
            .contains("different replay scope")
    );
}

#[tokio::test]
async fn background_video_enforces_inline_unstored_history_and_omits_previous_response() {
    let server = MockServer::start().await;
    let provider = local_provider(&server)
        .with_responses_defaults(video_options(OpenAiVideoReadExecution::Server))
        .build()
        .unwrap();
    let model = provider.responses(GPT_6_3_ASTRA).unwrap();
    let source = LanguageRequest::new(vec![source_message(OpenAiVideoReference::Server(
        provider.files().reference("file-recording").unwrap(),
    ))]);
    for (input, fields) in [
        (source.clone(), json!({"store": true})),
        (
            source.clone(),
            json!({"store": false, "previous_response_id": "resp_1"}),
        ),
        (
            source.clone(),
            json!({"store": false, "previous_response_id": null}),
        ),
        (LanguageRequest::new(Vec::new()), json!({"store": false})),
    ] {
        let options = CallOptions::default()
            .with_raw_provider_options_for(&model, fields)
            .unwrap();
        assert!(
            model
                .create_background(input, options)
                .await
                .unwrap_err()
                .message()
                .contains("inline input history")
        );
    }
    assert!(server.received_requests().await.unwrap().is_empty());
    Mock::given(method("POST")).and(path("/v1/responses")).and(body_partial_json(json!({"background": true, "store": false, "stream": false})))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"id": "resp_background", "model": GPT_6_3_ASTRA, "status": "queued", "output": []}))).expect(1).mount(&server).await;
    let options = CallOptions::default()
        .with_raw_provider_options_for(&model, json!({"store": false}))
        .unwrap();
    let result = model
        .create_background(OpenAiResponsesInput::from(source), options)
        .await
        .unwrap();
    assert_eq!(result.resource().status.as_str(), "queued");
}
