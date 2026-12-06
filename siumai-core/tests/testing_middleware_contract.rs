use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use futures::StreamExt;
use serde_json::json;
use siumai_core::testing::MockLanguageModel;
use siumai_core::{
    ApiModeId, CacheMiddleware, CallOptions, Cancellation, ContentPart, Error, ErrorKind,
    GuardrailDecision, GuardrailMiddleware, InMemoryResponseCache, LanguageCompletionReason,
    LanguageIncompleteReason, LanguageModel, LanguageRequest, LanguageResponse,
    LanguageStreamEvent, LanguageTermination, Message, Model, ModelId, ResponseCache,
    StreamTerminal, StructuredOutputSpec, TelemetryMiddleware, TracingMiddleware, Usage,
    UsageUpdate, wrap_language_model,
};

fn request() -> LanguageRequest {
    LanguageRequest::new(vec![Message::user("test prompt")])
}

fn text_response(text: &str) -> LanguageResponse {
    LanguageResponse::completed(
        vec![ContentPart::text(text)],
        LanguageCompletionReason::Stop,
        Usage::default(),
    )
    .unwrap()
}

#[tokio::test]
async fn language_mock_shares_script_and_recordings_across_call_modes() {
    let mock = MockLanguageModel::new()
        .with_chunks(["hel", "lo"])
        .with_chunks(["wor", "ld"]);
    let clone = mock.clone();
    let response = clone
        .generate(request(), CallOptions::default())
        .await
        .unwrap();
    assert_eq!(response.output_text().as_deref(), Some("hello"));

    let events = clone
        .stream(request(), CallOptions::default().with_tools_disabled(true))
        .await
        .unwrap()
        .collect::<Vec<_>>()
        .await;
    assert!(matches!(
        events.as_slice(),
        [
            LanguageStreamEvent::Started { .. },
            LanguageStreamEvent::TextStart { .. },
            LanguageStreamEvent::TextDelta { delta: first, .. },
            LanguageStreamEvent::TextDelta { delta: second, .. },
            LanguageStreamEvent::TextEnd { .. },
            LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }),
        ] if first == "wor" && second == "ld" && response.output_text().as_deref() == Some("world")
    ));
    assert_eq!(mock.recorded_requests(), vec![request(), request()]);
    assert_eq!(mock.recorded_tools_disabled(), vec![false, true]);
    assert_eq!(mock.remaining_turns(), 0);
    let error = clone
        .generate(request(), CallOptions::default())
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidInput);
    assert_eq!(error.message(), "mock language model script exhausted");
    assert_eq!(mock.call_count(), 3);
}

#[tokio::test]
async fn cache_replay_still_runs_outer_guardrails_and_reports_the_stream_failure() {
    let observed = Arc::new(Mutex::new(Vec::new()));
    let mock = MockLanguageModel::new().with_text("blocked output");
    let model = wrap_language_model(mock.clone())
        .layer(TelemetryMiddleware::new({
            let observed = Arc::clone(&observed);
            move |event| observed.lock().unwrap().push(event)
        }))
        .layer(
            GuardrailMiddleware::builder()
                .after_stream_text(|text, _| GuardrailDecision::Reject {
                    reason: text.to_owned(),
                })
                .build(),
        )
        .layer(CacheMiddleware::in_memory(8));

    model
        .generate(request(), CallOptions::default())
        .await
        .unwrap();
    let events = model
        .stream(request(), CallOptions::default())
        .await
        .unwrap()
        .collect::<Vec<_>>()
        .await;
    assert!(matches!(
        events.last(),
        Some(LanguageStreamEvent::Terminal(StreamTerminal::Failed { error, partial }))
            if error.kind() == ErrorKind::InvalidInput
                && !error.to_string().contains("blocked output")
                && partial.as_ref().and_then(|partial| partial.output_text()).is_none()
    ));
    assert_eq!(mock.call_count(), 1);
    let observed = observed.lock().unwrap();
    assert_eq!(observed.len(), 2);
    assert_eq!(observed[1].error_kind, Some(ErrorKind::InvalidInput));
    assert!(observed[1].is_stream);
    assert!(observed[1].time_to_first_token.is_some());
}

#[tokio::test]
async fn telemetry_observes_setup_errors_stream_failures_cancellation_and_drop_once() {
    let unavailable = || Error::new(ErrorKind::Unavailable, "test failure");
    let mock = MockLanguageModel::new()
        .with_error(unavailable())
        .with_error(unavailable())
        .with_stream_events(vec![
            Ok(LanguageStreamEvent::Usage(UsageUpdate::snapshot(
                Usage::default().with_output_tokens(2),
            ))),
            Ok(LanguageStreamEvent::Usage(UsageUpdate::delta(
                Usage::default().with_output_tokens(3),
            ))),
            Err(unavailable()),
        ])
        .with_chunks(["some", "text"])
        .with_text("never consumed");
    let observed = Arc::new(Mutex::new(Vec::new()));
    let model = wrap_language_model(mock).layer(TelemetryMiddleware::new({
        let observed = Arc::clone(&observed);
        move |event| observed.lock().unwrap().push(event)
    }));
    let options = CallOptions::default();
    assert!(model.generate(request(), options.clone()).await.is_err());
    assert!(model.stream(request(), options.clone()).await.is_err());
    let events: Vec<_> = model
        .stream(request(), options.clone())
        .await
        .unwrap()
        .collect()
        .await;
    assert!(matches!(
        events.last(),
        Some(LanguageStreamEvent::Terminal(StreamTerminal::Failed { .. }))
    ));

    let cancellation = Cancellation::new();
    let mut stream = model
        .stream(
            request(),
            options.clone().with_cancellation(cancellation.clone()),
        )
        .await
        .unwrap();
    while !matches!(
        stream.next().await.unwrap(),
        LanguageStreamEvent::TextDelta { .. }
    ) {}
    cancellation.cancel();
    assert!(matches!(
        stream.next().await,
        Some(LanguageStreamEvent::Terminal(
            StreamTerminal::Cancelled { .. }
        ))
    ));
    drop(stream);

    let stream = model.stream(request(), options).await.unwrap();
    assert_eq!(observed.lock().unwrap().len(), 4);
    drop(stream);

    let observed = observed.lock().unwrap();
    assert_eq!(observed.len(), 5);
    assert_eq!(observed[0].error_kind, Some(ErrorKind::Unavailable));
    assert!(!observed[0].is_stream);
    assert!(observed[0].usage.is_none());
    assert_eq!(observed[1].error_kind, Some(ErrorKind::Unavailable));
    assert!(observed[1].is_stream);
    assert!(observed[1].time_to_first_token.is_none());
    let usage = observed[2].usage.as_ref().unwrap();
    assert_eq!(usage.output_tokens_opt(), Some(5));
    assert_eq!(usage.input_tokens_opt(), None);
    assert!(observed[2].time_to_first_token.is_none());
    assert!(observed[3].cancelled);
    assert!(observed[3].time_to_first_token.is_some());
    assert_eq!(observed[3].error_kind, Some(ErrorKind::Cancelled));
    assert!(observed[4].cancelled);
    assert!(observed[4].time_to_first_token.is_none());
}

#[tokio::test]
async fn guardrails_cannot_be_bypassed_by_an_outer_cache_even_on_a_nested_model() {
    let cache = CacheMiddleware::in_memory(4);
    let mock = MockLanguageModel::new().with_text("cached");
    let options = CallOptions::default();
    wrap_language_model(mock.clone())
        .layer(cache.clone())
        .generate(request(), options.clone())
        .await
        .unwrap();
    let guardrail = GuardrailMiddleware::builder()
        .before_request(|request, _| GuardrailDecision::Reject {
            reason: format!("{request:?}"),
        })
        .build();
    let guarded = wrap_language_model(mock.clone()).layer(guardrail);
    let model = wrap_language_model(Arc::new(guarded)).layer(cache);

    let error = model
        .generate(request(), options.clone())
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidInput);
    assert_eq!(error.message(), "guardrail rejected the language request");
    assert!(!format!("{error:?}").contains("test prompt"));
    assert_eq!(
        model.stream(request(), options).await.unwrap_err().kind(),
        ErrorKind::InvalidInput
    );
    assert_eq!(mock.call_count(), 1);
}

#[tokio::test]
async fn stream_guardrail_checks_terminal_text_and_fails_closed_over_its_limit() {
    let mock = MockLanguageModel::new()
        .with_stream_events(vec![
            Ok(LanguageStreamEvent::TextDelta {
                id: "text".to_owned(),
                delta: "allowed".to_owned(),
            }),
            Ok(LanguageStreamEvent::Terminal(StreamTerminal::Completed {
                response: Box::new(text_response("blocked terminal text")),
            })),
        ])
        .with_chunks(["x".repeat(64 * 1024), "late suffix".to_owned()]);
    let model = wrap_language_model(mock.clone()).layer(
        GuardrailMiddleware::builder()
            .after_stream_text(|text, _| {
                if text.contains("blocked") {
                    GuardrailDecision::Reject {
                        reason: text.to_owned(),
                    }
                } else {
                    GuardrailDecision::Allow
                }
            })
            .build(),
    );

    for kind in [ErrorKind::InvalidInput, ErrorKind::ResponseLimit] {
        let events: Vec<_> = model
            .stream(request(), CallOptions::default().with_tools_disabled(true))
            .await
            .unwrap()
            .collect()
            .await;
        assert!(matches!(
            events.last(),
            Some(LanguageStreamEvent::Terminal(StreamTerminal::Failed { error, partial: Some(partial) }))
                if error.kind() == kind && partial.content().is_empty()
        ));
    }
    assert_eq!(mock.recorded_tools_disabled(), vec![true, true]);
}

#[tokio::test]
async fn response_guardrail_runs_in_both_modes_and_only_retains_usage() {
    let response = LanguageResponse::completed(
        vec![ContentPart::text("private response")],
        LanguageCompletionReason::Stop,
        Usage::default()
            .with_output_tokens(4)
            .with_provider_value("details", "private metadata"),
    )
    .unwrap();
    let mock = MockLanguageModel::new()
        .with_response(response.clone())
        .with_response(response);
    let model = wrap_language_model(mock).layer(
        GuardrailMiddleware::builder()
            .after_response(|response, _| GuardrailDecision::Reject {
                reason: response.output_text().unwrap(),
            })
            .build(),
    );
    let error = model
        .generate(request(), CallOptions::default())
        .await
        .unwrap_err();
    let partial = error.partial().unwrap();
    assert!(partial.content().is_empty());
    assert_eq!(partial.usage().output_tokens_opt(), Some(4));
    assert!(partial.usage().provider.is_empty());
    assert!(!format!("{error:?}").contains("private"));

    let events: Vec<_> = model
        .stream(request(), CallOptions::default())
        .await
        .unwrap()
        .collect()
        .await;
    assert!(matches!(
        events.last(),
        Some(LanguageStreamEvent::Terminal(StreamTerminal::Failed { error, partial: Some(partial) }))
            if error.kind() == ErrorKind::InvalidInput && partial.content().is_empty()
                && partial.usage().output_tokens_opt() == Some(4)
    ));
}

#[tokio::test]
async fn cache_keys_sort_nested_json_and_keep_tool_suppression_and_api_modes_distinct() {
    let mock = MockLanguageModel::new()
        .with_text("first")
        .with_text("suppressed")
        .with_text("second mode");
    let cache = CacheMiddleware::in_memory(5);
    let model = wrap_language_model(mock.clone()).layer(cache.clone());
    let schema = |schema| {
        request().with_structured_output(StructuredOutputSpec {
            name: "fixture".to_owned(),
            description: None,
            strict: true,
            schema,
        })
    };
    let first = schema(json!({"type":"object", "properties": {"a":{},"b":{}}}));
    let reordered = schema(json!({"properties": {"b":{},"a":{}}, "type":"object"}));
    let options = CallOptions::default();

    let events: Vec<_> = model
        .stream(first, options.clone())
        .await
        .unwrap()
        .collect()
        .await;
    assert!(matches!(
        events.last(),
        Some(LanguageStreamEvent::Terminal(
            StreamTerminal::Completed { .. }
        ))
    ));
    let response = model
        .generate(reordered.clone(), options.clone())
        .await
        .unwrap();
    assert_eq!(response.output_text().as_deref(), Some("first"));

    let disabled = options.clone().with_tools_disabled(true);
    for _ in 0..2 {
        let response = model
            .generate(reordered.clone(), disabled.clone())
            .await
            .unwrap();
        assert_eq!(response.output_text().as_deref(), Some("suppressed"));
    }

    let descriptor = mock
        .descriptor()
        .clone()
        .with_api_mode(ApiModeId::new("other").unwrap());
    let alternate = wrap_language_model(mock.clone().with_descriptor(descriptor)).layer(cache);
    let response = alternate.generate(reordered, options).await.unwrap();
    assert_eq!(response.output_text().as_deref(), Some("second mode"));
    assert_eq!(mock.recorded_tools_disabled(), vec![false, true, false]);
}

#[tokio::test]
async fn cache_bypasses_invalid_oversized_and_provider_specific_requests() {
    let mock = MockLanguageModel::echo();
    let store = Arc::new(InMemoryResponseCache::new(10));
    let model = wrap_language_model(mock.clone()).layer(CacheMiddleware::new(store.clone()));
    let default = CallOptions::default();
    let provider_options = default
        .clone()
        .with_raw_provider_options_for(&mock, json!({"special": true}))
        .unwrap();
    let large_media =
        Message::user_parts([ContentPart::image_bytes("image/png", vec![0; 8 * 1024 + 1])])
            .unwrap();
    let deep = (0..80).fold(json!({}), |value, _| json!({"nested": value}));
    let deep_schema = StructuredOutputSpec {
        name: "deep".to_owned(),
        description: None,
        schema: deep,
        strict: true,
    };
    let requests = [
        (request().with_temperature(0.75), default.clone()),
        (request().with_temperature(f64::NAN), default.clone()),
        (
            LanguageRequest::new(vec![Message::user("x".repeat(64 * 1024))]),
            default.clone(),
        ),
        (LanguageRequest::new(vec![large_media]), default.clone()),
        (
            request().with_structured_output(deep_schema),
            default.clone(),
        ),
        (request(), provider_options),
    ];
    for (request, options) in &requests {
        model
            .generate(request.clone(), options.clone())
            .await
            .unwrap();
        model
            .generate(request.clone(), options.clone())
            .await
            .unwrap();
    }
    assert_eq!(mock.call_count(), requests.len() * 2);
    assert!(store.is_empty());

    let model = wrap_language_model(mock.clone())
        .layer(CacheMiddleware::new(store.clone()).cache_non_deterministic(true));
    for _ in 0..2 {
        model
            .generate(request().with_temperature(0.75), default.clone())
            .await
            .unwrap();
    }
    assert_eq!(mock.call_count(), requests.len() * 2 + 1);
    assert_eq!(store.len(), 1);
}

#[tokio::test]
async fn cache_inserts_only_successful_stop_responses_and_honors_call_cancellation() {
    let mock = MockLanguageModel::new()
        .with_error(Error::new(ErrorKind::Transport, "test failure"))
        .with_response(
            LanguageResponse::incomplete(
                vec![],
                LanguageIncompleteReason::MaxOutputTokens,
                Usage::default(),
            )
            .unwrap(),
        )
        .with_stream_error(
            ["partial"],
            Error::new(ErrorKind::Unavailable, "test failure"),
        )
        .with_refusal(None)
        .with_tool_call("lookup", json!({}))
        .with_chunks(["call", "cancelled"])
        .with_text("accepted");
    let store = Arc::new(InMemoryResponseCache::new(2));
    let model = wrap_language_model(mock.clone()).layer(CacheMiddleware::new(store.clone()));
    let options = CallOptions::default();
    assert!(model.generate(request(), options.clone()).await.is_err());
    let incomplete: Vec<_> = model
        .stream(request(), options.clone())
        .await
        .unwrap()
        .collect()
        .await;
    assert!(
        matches!(incomplete.last(), Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response })) if matches!(response.termination(), LanguageTermination::Incomplete(_)))
    );
    let failed: Vec<_> = model
        .stream(request(), options.clone())
        .await
        .unwrap()
        .collect()
        .await;
    assert!(matches!(
        failed.last(),
        Some(LanguageStreamEvent::Terminal(StreamTerminal::Failed { .. }))
    ));
    for _ in 0..2 {
        model.generate(request(), options.clone()).await.unwrap();
    }
    let cancellation = Cancellation::new();
    let mut stream = model
        .stream(
            request(),
            options.clone().with_cancellation(cancellation.clone()),
        )
        .await
        .unwrap();
    assert!(stream.next().await.is_some());
    cancellation.cancel();
    assert!(matches!(
        stream.next().await,
        Some(LanguageStreamEvent::Terminal(
            StreamTerminal::Cancelled { .. }
        ))
    ));
    assert!(store.is_empty());

    let response = model.generate(request(), options.clone()).await.unwrap();
    assert_eq!(response.output_text().as_deref(), Some("accepted"));
    assert_eq!(store.len(), 1);
    let error = model
        .generate(request(), options.clone().with_cancellation(cancellation))
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Cancelled);
    let error = model
        .stream(request(), options.with_deadline(Instant::now()))
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Timeout);
    assert_eq!(mock.call_count(), 7);
}

#[test]
fn in_memory_cache_eviction_is_bounded_fifo_and_debug_is_redacted() {
    let cache = InMemoryResponseCache::new(2);
    cache.insert("private key A".to_owned(), text_response("private body"));
    cache.insert("private key B".to_owned(), text_response("private body"));
    assert!(cache.get("private key A").is_some());
    cache.insert("private key A".to_owned(), text_response("replacement"));
    cache.insert("private key C".to_owned(), text_response("private body"));
    assert_eq!(cache.len(), 2);
    assert!(cache.get("private key A").is_none());
    assert!(cache.get("private key B").is_some());
    assert!(!format!("{cache:?}").contains("private"));
    cache.clear();
    assert!(cache.is_empty());

    let cache = InMemoryResponseCache::new(0);
    cache.insert("a".to_owned(), text_response("a"));
    assert_eq!(cache.len(), 1);
    cache.insert("b".to_owned(), text_response("b"));
    assert_eq!(cache.len(), 1);
    assert!(cache.get("a").is_none());
}

#[derive(Default)]
struct TraceFields(BTreeMap<String, String>);

impl tracing::field::Visit for TraceFields {
    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
        self.0.insert(field.name().to_owned(), format!("{value:?}"));
    }
}

#[derive(Default)]
struct TraceCapture {
    spans: Mutex<Vec<TraceFields>>,
    records: Mutex<Vec<TraceFields>>,
    events: Mutex<Vec<TraceFields>>,
}

struct TraceSubscriber(Arc<TraceCapture>);

impl tracing::Subscriber for TraceSubscriber {
    fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
        metadata.target() == "siumai::language"
    }

    fn new_span(&self, attrs: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        let mut fields = TraceFields::default();
        attrs.record(&mut fields);
        let mut spans = self.0.spans.lock().unwrap();
        spans.push(fields);
        tracing::span::Id::from_u64(spans.len() as u64)
    }

    fn record(&self, _: &tracing::span::Id, values: &tracing::span::Record<'_>) {
        let mut fields = TraceFields::default();
        values.record(&mut fields);
        self.0.records.lock().unwrap().push(fields);
    }

    fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}

    fn event(&self, event: &tracing::Event<'_>) {
        let mut fields = TraceFields::default();
        event.record(&mut fields);
        self.0.events.lock().unwrap().push(fields);
    }

    fn enter(&self, _: &tracing::span::Id) {}

    fn exit(&self, _: &tracing::span::Id) {}
}

#[tokio::test]
async fn tracing_emits_sanitized_genai_attributes_and_only_known_token_counts() {
    let captured = Arc::new(TraceCapture::default());
    let _subscriber = tracing::subscriber::set_default(TraceSubscriber(captured.clone()));
    let response = LanguageResponse::completed(
        vec![ContentPart::text("sensitive response fixture")],
        LanguageCompletionReason::Other("sensitive provider reason".to_owned()),
        Usage::default()
            .with_output_tokens(3)
            .with_reasoning_tokens(0)
            .with_provider_value("details", "sensitive usage metadata"),
    )
    .unwrap()
    .with_model(ModelId::new("resolved-model").unwrap());
    let mock = MockLanguageModel::new().with_response(response);
    let descriptor = mock
        .descriptor()
        .clone()
        .with_api_mode(ApiModeId::new("test-api").unwrap());
    let model =
        wrap_language_model(mock.with_descriptor(descriptor)).layer(TracingMiddleware::new());
    model
        .stream(request(), CallOptions::default())
        .await
        .unwrap()
        .for_each(|_| async {})
        .await;

    let spans = captured.spans.lock().unwrap();
    assert_eq!(spans.len(), 1);
    assert_eq!(spans[0].0["gen_ai.operation.name"], r#""chat""#);
    assert_eq!(spans[0].0["gen_ai.provider.name"], r#""mock""#);
    assert_eq!(spans[0].0["gen_ai.request.model"], r#""mock-model""#);
    assert_eq!(spans[0].0["siumai.api_mode"], r#""test-api""#);
    let records = captured.records.lock().unwrap();
    assert!(
        records
            .iter()
            .any(|record| record.0.contains_key("gen_ai.response.finish_reasons"))
    );
    let events = captured.events.lock().unwrap();
    assert_eq!(events.len(), 1);
    let fields = &events[0].0;
    assert_eq!(fields["gen_ai.response.model"], r#""resolved-model""#);
    assert_eq!(fields["gen_ai.response.finish_reasons"], r#""other""#);
    assert_eq!(fields["gen_ai.usage.output_tokens"], "3");
    assert_eq!(fields["gen_ai.usage.reasoning_tokens"], "0");
    assert!(!fields.contains_key("gen_ai.usage.input_tokens"));
    let elapsed = fields["siumai.elapsed_ms"].parse::<f64>().unwrap();
    let ttft = fields["siumai.ttft_ms"].parse::<f64>().unwrap();
    assert!(ttft <= elapsed);
    assert!(!format!("{fields:?}").contains("sensitive"));
    assert!(!format!("{fields:?}").contains("test prompt"));
}
