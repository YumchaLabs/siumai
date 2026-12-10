use std::time::Instant;

use futures::StreamExt;
use serde_json::json;
use siumai_core::testing::{
    MockEmbeddingModel, MockImageModel, MockLanguageModel, MockRerankModel, MockSpeechModel,
    MockTranscriptionModel,
};
use siumai_core::{
    CallOptions, Cancellation, ContentPart, EmbeddingLimits, EmbeddingModel, EmbeddingRequest,
    Error, ErrorKind, ImageLimits, ImageModel, ImageRequest, LanguageCompletionReason,
    LanguageModel, LanguageRequest, LanguageStreamEvent, LanguageTermination, MediaData, Message,
    MessagePart, Model, RerankCandidate, RerankLimits, RerankModel, RerankRequest, RerankResult,
    SpeechLimits, SpeechModel, SpeechRequest, StreamTerminal, ToolCall, TranscriptionLimits,
    TranscriptionModel, TranscriptionRequest,
};

fn prompt() -> LanguageRequest {
    LanguageRequest::new(vec![Message::user("request fixture")])
}

#[tokio::test]
async fn inactive_language_calls_record_attempts_without_consuming_script_or_calling_handler() {
    let mock = MockLanguageModel::new().with_text("available");
    let token = Cancellation::new();
    token.cancel();
    let cancelled = CallOptions::default().with_cancellation(token);
    let expired = CallOptions::default().with_deadline(Instant::now());

    for (options, expected) in [
        (cancelled.clone(), ErrorKind::Cancelled),
        (expired.clone(), ErrorKind::Timeout),
    ] {
        assert_eq!(
            mock.stream(prompt(), options.clone())
                .await
                .unwrap_err()
                .kind(),
            expected
        );
        assert_eq!(
            mock.generate(prompt(), options).await.unwrap_err().kind(),
            expected
        );
        assert_eq!(mock.remaining_turns(), 1);
    }
    assert_eq!(mock.call_count(), 4);
    assert_eq!(mock.recorded_requests(), vec![prompt(); 4]);
    let response = mock
        .generate(prompt(), CallOptions::default())
        .await
        .unwrap();
    assert_eq!(response.output_text().as_deref(), Some("available"));

    let fallback =
        MockLanguageModel::new().with_handler(|_, _| panic!("inactive call executed fallback"));
    assert_eq!(
        fallback
            .stream(prompt(), cancelled)
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::Cancelled
    );
    assert_eq!(
        fallback
            .generate(prompt(), expired)
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::Timeout
    );
    assert_eq!(fallback.call_count(), 2);
}

#[tokio::test]
async fn inactive_calls_preserve_scripted_turns_across_non_language_families() {
    let token = Cancellation::new();
    token.cancel();
    let cancelled = CallOptions::default().with_cancellation(token);
    let expired = CallOptions::default().with_deadline(Instant::now());
    macro_rules! check {
        ($mock:expr, $method:ident, $request:expr) => {{
            let mock = $mock;
            let request = $request;
            for (options, expected) in [
                (cancelled.clone(), ErrorKind::Cancelled),
                (expired.clone(), ErrorKind::Timeout),
            ] {
                assert_eq!(
                    mock.$method(request.clone(), options)
                        .await
                        .unwrap_err()
                        .kind(),
                    expected
                );
            }
            mock.$method(request.clone(), CallOptions::default())
                .await
                .unwrap();
            assert_eq!(mock.call_count(), 3);
            assert_eq!(mock.recorded_requests(), vec![request; 3]);
        }};
    }
    check!(
        MockEmbeddingModel::new().with_embedding(vec![1.0]),
        embed,
        EmbeddingRequest::new(["a"]).unwrap()
    );
    check!(
        MockImageModel::new().with_image_bytes("image/png", vec![1]),
        generate_image,
        ImageRequest::new("image").unwrap()
    );
    check!(
        MockSpeechModel::new().with_audio_bytes("audio/wav", vec![1]),
        synthesize,
        SpeechRequest::new("speech").unwrap()
    );
    check!(
        MockTranscriptionModel::new().with_text("words"),
        transcribe,
        TranscriptionRequest::new(vec![1], "audio/wav").unwrap()
    );
    check!(
        MockRerankModel::new().with_results(vec![]),
        rerank,
        RerankRequest::new("q", vec![RerankCandidate::new("a").unwrap()]).unwrap()
    );
}

#[tokio::test]
async fn mock_recording_byte_limits_evict_old_payloads_and_keep_attempt_counts() {
    let first = LanguageRequest::new(vec![Message::user("first")]);
    let second = LanguageRequest::new(vec![Message::user("later")]);
    let large = LanguageRequest::new(vec![Message::user("x".repeat(4_096))]);
    let byte_limit = serde_json::to_vec(&first).unwrap().len();
    let mock = MockLanguageModel::new()
        .with_text("a")
        .with_text("b")
        .with_text("c")
        .with_recording_byte_limit(byte_limit);
    mock.generate(first.clone(), CallOptions::default())
        .await
        .unwrap();
    mock.generate(large, CallOptions::default()).await.unwrap();
    assert_eq!(mock.clone().recorded_requests(), vec![first]);

    mock.stream(second.clone(), CallOptions::default())
        .await
        .unwrap()
        .for_each(|_| async {})
        .await;
    assert_eq!(mock.call_count(), 3);
    assert_eq!(mock.recorded_requests(), vec![second]);
    assert!(mock.recorded_calls()[0].is_stream);
    mock.clone().with_recording_byte_limit(0);
    assert!(mock.recorded_calls().is_empty());
    assert_eq!(mock.call_count(), 3);

    let embedding = MockEmbeddingModel::new()
        .with_embedding(vec![1.0])
        .with_recording_byte_limit(0);
    embedding
        .embed(
            EmbeddingRequest::new(["fixture"]).unwrap(),
            CallOptions::default(),
        )
        .await
        .unwrap();
    assert!(embedding.recorded_requests().is_empty());
    assert_eq!(embedding.call_count(), 1);
}

#[tokio::test]
async fn reasoning_tool_calls_json_and_refusals_use_canonical_content() {
    let mock = MockLanguageModel::new()
        .with_provider_id("fixture")
        .with_model_id("fixture-v2")
        .with_reasoning("thought", "answer")
        .with_tool_call("lookup", json!({"key": 42}))
        .with_tool_call("lookup", json!({}))
        .with_tool_call_id("explicit", "lookup", json!({}))
        .with_tool_calls(vec![ToolCall::local("batch", "lookup", json!({})).unwrap()])
        .with_json(json!({"answer": 42}))
        .with_refusal(Some("declined".to_owned()));
    assert_eq!(mock.provider_id().as_str(), "fixture");
    assert_eq!(mock.model_id().as_str(), "fixture-v2");
    assert!(mock.supports_tool_suppression());
    assert!(
        !mock
            .clone()
            .with_tool_suppression(false)
            .supports_tool_suppression()
    );

    let options = CallOptions::default();
    let events: Vec<_> = mock
        .stream(prompt(), options.clone())
        .await
        .unwrap()
        .collect()
        .await;
    assert!(matches!(
        events.as_slice(),
        [LanguageStreamEvent::Started { model: Some(model), .. },
         LanguageStreamEvent::ReasoningStart { .. },
         LanguageStreamEvent::ReasoningDelta { delta, .. },
         LanguageStreamEvent::ReasoningEnd { .. },
         LanguageStreamEvent::TextStart { .. },
         LanguageStreamEvent::TextDelta { .. },
         LanguageStreamEvent::TextEnd { .. },
         LanguageStreamEvent::Terminal(StreamTerminal::Completed { response })]
            if model.as_str() == "fixture-v2" && delta == "thought"
                && response.output_text().as_deref() == Some("answer")
    ));

    let events: Vec<_> = mock
        .stream(prompt(), options.clone())
        .await
        .unwrap()
        .collect()
        .await;
    assert!(matches!(
        events.as_slice(),
        [LanguageStreamEvent::Started { .. },
         LanguageStreamEvent::ToolInputStart { id, name, .. },
         LanguageStreamEvent::ToolInputDelta { id: delta_id, delta },
         LanguageStreamEvent::ToolCall(call),
         LanguageStreamEvent::Terminal(StreamTerminal::Completed { response })]
            if id == "mock-call-1" && name == "lookup" && delta_id == id
                && serde_json::from_str::<serde_json::Value>(delta).unwrap() == json!({"key": 42})
                && call.id() == id
                && *response.termination() == LanguageTermination::Completed(LanguageCompletionReason::ToolCalls)
    ));
    for id in ["mock-call-2", "explicit", "batch"] {
        let response = mock.generate(prompt(), options.clone()).await.unwrap();
        assert!(matches!(response.content(), [ContentPart::ToolCall(call)] if call.id() == id));
    }

    let response = mock.generate(prompt(), options.clone()).await.unwrap();
    assert_eq!(response.output_text().as_deref(), Some(r#"{"answer":42}"#));
    let events: Vec<_> = mock
        .stream(prompt(), options)
        .await
        .unwrap()
        .collect()
        .await;
    assert!(matches!(
        events.as_slice(),
        [LanguageStreamEvent::Started { .. },
         LanguageStreamEvent::Refusal { reason: Some(reason) },
         LanguageStreamEvent::Terminal(StreamTerminal::Completed { response })]
            if reason == "declined"
                && *response.termination() == LanguageTermination::Completed(LanguageCompletionReason::Refusal)
    ));
}

#[tokio::test]
async fn raw_scripts_and_stream_errors_use_bounded_canonical_terminals() {
    let interrupted = || Error::new(ErrorKind::Unavailable, "test stream failure");
    let mock = MockLanguageModel::new()
        .with_error(interrupted())
        .with_stream_error(["part", "ial"], interrupted())
        .with_stream_error(["incomplete"], interrupted())
        .with_stream_events(vec![Ok(LanguageStreamEvent::TextDelta {
            id: "text".to_owned(),
            delta: "before EOF".to_owned(),
        })])
        .with_chunks(["start", "later"]);
    let options = CallOptions::default();
    assert_eq!(
        mock.stream(prompt(), options.clone())
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::Unavailable
    );
    let events: Vec<_> = mock
        .stream(prompt(), options.clone())
        .await
        .unwrap()
        .collect()
        .await;
    assert!(matches!(
        events.last(),
        Some(LanguageStreamEvent::Terminal(StreamTerminal::Failed { error, partial: Some(partial) }))
            if error.kind() == ErrorKind::Unavailable && partial.output_text().as_deref() == Some("partial")
    ));
    let error = mock.generate(prompt(), options.clone()).await.unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Unavailable);
    assert_eq!(
        error.partial().unwrap().output_text().as_deref(),
        Some("incomplete")
    );
    let error = mock.generate(prompt(), options.clone()).await.unwrap_err();
    assert_eq!(error.kind(), ErrorKind::UnexpectedEof);
    assert_eq!(
        error.partial().unwrap().output_text().as_deref(),
        Some("before EOF")
    );

    let cancellation = Cancellation::new();
    let mut stream = mock
        .stream(prompt(), options.with_cancellation(cancellation.clone()))
        .await
        .unwrap();
    while !matches!(
        stream.next().await.unwrap(),
        LanguageStreamEvent::TextDelta { .. }
    ) {}
    cancellation.cancel();
    assert!(matches!(
        stream.next().await,
        Some(LanguageStreamEvent::Terminal(StreamTerminal::Cancelled { partial: Some(partial), .. }))
            if partial.output_text().as_deref() == Some("start")
    ));
    assert!(stream.next().await.is_none());
}

#[tokio::test]
async fn echo_uses_the_last_user_message_and_recording_remains_bounded() {
    let mock = MockLanguageModel::echo().with_text("scripted first");
    let multi_part =
        Message::user_parts([MessagePart::text("one"), MessagePart::text("two")]).unwrap();
    let request = LanguageRequest::new(vec![
        Message::user("older"),
        multi_part,
        Message::assistant("ignored"),
    ]);
    let options = CallOptions::default();
    let response = mock
        .generate(request.clone(), options.clone())
        .await
        .unwrap();
    assert_eq!(response.output_text().as_deref(), Some("scripted first"));
    let response = mock
        .generate(request.clone(), options.clone())
        .await
        .unwrap();
    assert_eq!(response.output_text().as_deref(), Some("onetwo"));
    for _ in 0..1_024 {
        mock.generate(prompt(), options.clone()).await.unwrap();
    }
    assert_eq!(mock.call_count(), 1_026);
    assert_eq!(mock.recorded_requests(), vec![prompt(); 1_024]);
    assert_eq!(mock.last_request(), Some(prompt()));
    assert!(!format!("{mock:?} {:?}", mock.recorded_calls()[0]).contains("request fixture"));
    mock.clone().reset_recordings();
    assert_eq!(mock.call_count(), 0);
    assert!(mock.recorded_calls().is_empty());
}

#[tokio::test]
async fn non_language_models_record_calls_validate_limits_and_exhaust_the_script() {
    let options = CallOptions::default();
    let unavailable = || Error::new(ErrorKind::Unavailable, "test setup failure");
    let request = EmbeddingRequest::new(["a", "b"]).unwrap();
    let embedding = MockEmbeddingModel::new()
        .with_limits(EmbeddingLimits {
            max_inputs: Some(2),
            ..EmbeddingLimits::default()
        })
        .with_embeddings(vec![vec![1.0], vec![2.0]])
        .with_error(unavailable());
    assert_eq!(embedding.limits().max_inputs, Some(2));
    assert_eq!(
        embedding
            .clone()
            .embed(request.clone(), options.clone())
            .await
            .unwrap()
            .embeddings,
        vec![vec![1.0], vec![2.0]]
    );
    assert_eq!(
        embedding
            .embed(request.clone(), options.clone())
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::Unavailable
    );
    assert_eq!(
        embedding
            .embed(request.clone(), options.clone())
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(embedding.recorded_requests(), vec![request; 3]);
    assert_eq!(embedding.call_count(), 3);

    let request = ImageRequest::new("fixture").unwrap();
    let image = MockImageModel::new()
        .with_image_bytes("image/png", vec![1, 2])
        .with_limits(ImageLimits {
            max_outputs_per_call: Some(1),
        });
    let error = image
        .clone()
        .generate_image(request.clone().with_count(2).unwrap(), options.clone())
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::LimitExceeded);
    let response = image
        .clone()
        .generate_image(request.clone(), options.clone())
        .await
        .unwrap();
    assert_eq!(response.images[0].data, MediaData::Bytes(vec![1, 2].into()));
    assert_eq!(image.recorded_requests().last(), Some(&request));
    assert_eq!(
        image
            .generate_image(request, options.clone())
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(image.call_count(), 3);

    let request = SpeechRequest::new("hi").unwrap();
    let speech = MockSpeechModel::new()
        .with_audio_bytes("audio/wav", vec![3, 4])
        .with_limits(SpeechLimits {
            max_text_chars: Some(2),
            ..SpeechLimits::default()
        });
    let response = speech
        .clone()
        .synthesize(request.clone(), options.clone())
        .await
        .unwrap();
    assert_eq!(response.audio.as_ref(), &[3, 4]);
    assert_eq!(speech.recorded_requests(), vec![request]);
    assert_eq!(speech.call_count(), 1);

    let request = TranscriptionRequest::new(vec![1], "audio/wav").unwrap();
    let transcription = MockTranscriptionModel::new()
        .with_text("hello")
        .with_limits(TranscriptionLimits {
            max_audio_bytes: Some(1),
            ..TranscriptionLimits::default()
        });
    assert_eq!(
        transcription
            .clone()
            .transcribe(request.clone(), options.clone())
            .await
            .unwrap()
            .text,
        "hello"
    );
    assert_eq!(transcription.recorded_requests(), vec![request]);
    assert_eq!(transcription.call_count(), 1);

    let request =
        RerankRequest::new("query", vec![RerankCandidate::new("fixture").unwrap()]).unwrap();
    let result = RerankResult::new(0, 0.71, None).unwrap();
    let rerank = MockRerankModel::new()
        .with_results(vec![result.clone()])
        .with_limits(RerankLimits {
            max_candidates: Some(1),
        });
    assert_eq!(
        rerank
            .clone()
            .rerank(request.clone(), options)
            .await
            .unwrap()
            .results,
        vec![result]
    );
    assert_eq!(rerank.recorded_requests(), vec![request]);
    assert_eq!(rerank.call_count(), 1);
}

#[tokio::test]
async fn mock_models_expose_route_id_schema_rules_and_recorded_options() {
    use std::time::Duration;

    use siumai_core::{
        ModelDescriptor, ModelFamily, ModelId, ProviderId, RouteId, StructuredOutputSchemaRules,
    };

    let route = RouteId::new("primary-route").unwrap();
    let rules = StructuredOutputSchemaRules {
        close_objects: true,
        all_properties_required_nullable: true,
        ..StructuredOutputSchemaRules::default()
    };
    let mock = MockLanguageModel::new()
        .with_route_id(route.clone())
        .with_structured_output_schema_rules(rules)
        .with_text("ok");
    assert_eq!(mock.route_id(), Some(&route));
    assert_eq!(mock.structured_output_schema_rules(), rules);

    let options = CallOptions::default()
        .with_timeout(Duration::from_secs(5))
        .unwrap()
        .with_tools_disabled(true);
    mock.generate(prompt(), options).await.unwrap();

    let calls = mock.recorded_calls();
    assert_eq!(calls.len(), 1);
    let siumai_core::testing::RecordedCall {
        request: recorded_request,
        tools_disabled,
        is_stream,
        has_deadline,
    } = calls[0].clone();
    assert_eq!(recorded_request, prompt());
    assert!(tools_disabled);
    assert!(!is_stream);
    assert!(has_deadline);
    let recorded_options = mock.recorded_options();
    assert_eq!(recorded_options.len(), 1);
    assert!(recorded_options[0].tools_disabled());
    assert_eq!(recorded_options[0].timeout(), Some(Duration::from_secs(5)));

    let stream_only = MockLanguageModel::new().stream_only().with_text("streamed");
    assert_eq!(
        stream_only
            .generate(prompt(), CallOptions::default())
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::Internal
    );
    assert_eq!(stream_only.remaining_turns(), 1);
    let mut stream = stream_only
        .stream(prompt(), CallOptions::default())
        .await
        .unwrap();
    let mut completed = None;
    while let Some(event) = stream.next().await {
        if let LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }) = event {
            completed = Some(*response);
        }
    }
    assert_eq!(
        completed.unwrap().output_text().as_deref(),
        Some("streamed")
    );

    #[derive(serde::Serialize)]
    struct LargeOption {
        payload: String,
    }
    impl siumai_core::TypedProviderOptions for LargeOption {
        const NAMESPACE: &'static str = "mock";
        const MODEL_FAMILY: ModelFamily = ModelFamily::Language;
    }
    let bounded = MockLanguageModel::echo().with_recording_byte_limit(256);
    let oversized_options = CallOptions::default()
        .with_provider_options_for(
            &bounded,
            &LargeOption {
                payload: "x".repeat(512),
            },
        )
        .unwrap();
    bounded.generate(prompt(), oversized_options).await.unwrap();
    assert_eq!(bounded.call_count(), 1);
    assert!(bounded.recorded_calls().is_empty());
    assert!(bounded.recorded_options().is_empty());

    let embed_route = RouteId::new("embed-route").unwrap();
    let embed = MockEmbeddingModel::new()
        .with_descriptor(ModelDescriptor::new(
            ProviderId::new("custom").unwrap(),
            ModelId::new("embed-v1").unwrap(),
            ModelFamily::Embedding,
        ))
        .with_route_id(embed_route.clone())
        .with_embedding(vec![0.5]);
    assert_eq!(embed.route_id(), Some(&embed_route));
    assert_eq!(embed.provider_id().as_str(), "custom");
    assert_eq!(embed.model_id().as_str(), "embed-v1");
    let invalid_embed = MockEmbeddingModel::new()
        .with_descriptor(ModelDescriptor::new(
            ProviderId::new("custom").unwrap(),
            ModelId::new("wrong-family").unwrap(),
            ModelFamily::Language,
        ))
        .with_embedding(vec![0.5]);
    assert_eq!(
        invalid_embed
            .embed(
                EmbeddingRequest::new(["a"]).unwrap(),
                CallOptions::default()
            )
            .await
            .unwrap_err()
            .kind(),
        ErrorKind::InvalidInput
    );
}
