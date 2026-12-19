use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use futures::StreamExt;
use serde_json::json;
use siumai_core::testing::MockLanguageModel;
use siumai_core::{
    ApiModeId, CacheMiddleware, CallOptions, Cancellation, ContentPart, DefaultSettingsMiddleware,
    Error, ErrorKind, ExecutionOwner, ExtractJsonMiddleware, ExtractReasoningMiddleware,
    FallbackLanguageModel, GuardrailDecision, GuardrailMiddleware, InMemoryResponseCache,
    LanguageCompletionReason, LanguageIncompleteReason, LanguageModel, LanguageRequest,
    LanguageResponse, LanguageStreamEvent, LanguageTermination, Message, Model, ModelId,
    OpaqueProviderItem, PartialLanguageOutput, PartialLanguageOutputPart, ProtocolId, ProviderId,
    ProviderProvenance, ProviderScope, ReplayDomain, ReplayDomainId, ResponseCache, RouteId,
    SimulateStreamingMiddleware, StreamTerminal, StructuredOutputSpec, TelemetryMiddleware,
    ToolCall, ToolSpec, TracingMiddleware, Usage, UsageUpdate, wrap_language_model,
};

fn request() -> LanguageRequest {
    LanguageRequest::new(vec![Message::user("test prompt")])
}

fn structured_request(schema: serde_json::Value) -> LanguageRequest {
    request().with_structured_output(StructuredOutputSpec {
        name: "fixture".to_owned(),
        description: None,
        strict: true,
        schema,
    })
}

fn text_response(text: &str) -> LanguageResponse {
    LanguageResponse::completed(
        vec![ContentPart::text(text)],
        LanguageCompletionReason::Stop,
        Usage::default(),
    )
    .unwrap()
}

fn text_delta(text: impl Into<String>) -> Result<LanguageStreamEvent, Error> {
    Ok(LanguageStreamEvent::TextDelta {
        id: "text".into(),
        delta: text.into(),
    })
}

fn completed(response: LanguageResponse) -> Result<LanguageStreamEvent, Error> {
    Ok(LanguageStreamEvent::Terminal(StreamTerminal::Completed {
        response: Box::new(response),
    }))
}

async fn terminal_event(model: &impl LanguageModel) -> LanguageStreamEvent {
    terminal_event_for(model, request()).await
}

async fn terminal_event_for(
    model: &impl LanguageModel,
    request: LanguageRequest,
) -> LanguageStreamEvent {
    model
        .stream(request, CallOptions::default())
        .await
        .unwrap()
        .fold(None, |_, event| async { Some(event) })
        .await
        .unwrap()
}

fn reject_blocked(text: &str) -> GuardrailDecision {
    if text.contains("blocked") {
        GuardrailDecision::Reject {
            reason: text.into(),
        }
    } else {
        GuardrailDecision::Allow
    }
}

fn stream_text_guardrail() -> GuardrailMiddleware {
    GuardrailMiddleware::builder()
        .after_stream_text(|text, _| reject_blocked(text))
        .build()
}

fn partial_text(text: &str) -> PartialLanguageOutput {
    PartialLanguageOutput::new(
        vec![PartialLanguageOutputPart::Text { text: text.into() }],
        Usage::default().with_input_tokens(0).with_output_tokens(1),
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
        .with_stream_events(vec![
            text_delta("private response"),
            Ok(LanguageStreamEvent::Usage(UsageUpdate::snapshot(
                Usage::default().with_output_tokens(6).with_input_tokens(0),
            ))),
            completed(response),
        ]);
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
                && partial.usage().output_tokens_opt() == Some(6)
                && partial.usage().input_tokens_opt() == Some(0)
                && partial.usage().total_tokens_opt().is_none()
                && partial.usage().provider.is_empty()
    ));
}

async fn assert_stream_text(model: &impl LanguageModel, request: LanguageRequest, expected: &str) {
    let event = terminal_event_for(model, request).await;
    let LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }) = event else {
        panic!("unexpected terminal: {event:?}");
    };
    assert_eq!(response.output_text().as_deref(), Some(expected));
}

#[tokio::test]
async fn structured_output_retries_bypass_the_cache_by_default() {
    let mock = MockLanguageModel::new()
        .with_text("{")
        .with_text("{}")
        .with_text("{")
        .with_text("{}");
    let store = Arc::new(RecordingCache::default());
    let model = wrap_language_model(mock.clone()).layer(CacheMiddleware::new(store.clone()));
    let request = structured_request(json!({"type":"object"}));

    for expected in ["{", "{}"] {
        let response = model
            .generate(request.clone(), CallOptions::default())
            .await
            .unwrap();
        assert_eq!(response.output_text().as_deref(), Some(expected));
    }
    for expected in ["{", "{}"] {
        assert_stream_text(&model, request.clone(), expected).await;
    }
    assert_eq!(mock.call_count(), 4);
    assert!(store.lookups.lock().unwrap().is_empty());
    assert!(store.inserts.lock().unwrap().is_empty());
}

#[tokio::test]
async fn structured_output_cache_opt_in_replays_raw_text_across_call_modes() {
    let mock = MockLanguageModel::new().with_text("{").with_text("[");
    let model = wrap_language_model(mock.clone())
        .layer(CacheMiddleware::in_memory(2).cache_structured_output(true));
    let object = structured_request(json!({"type":"object"}));
    let array = structured_request(json!({"type":"array"}));

    let generated = model
        .generate(object.clone(), CallOptions::default())
        .await
        .unwrap();
    assert_eq!(generated.output_text().as_deref(), Some("{"));
    assert_stream_text(&model, object, "{").await;

    assert_stream_text(&model, array.clone(), "[").await;
    let replayed = model.generate(array, CallOptions::default()).await.unwrap();
    assert_eq!(replayed.output_text().as_deref(), Some("["));
    assert_eq!(mock.call_count(), 2);
}

#[tokio::test]
async fn structured_output_cache_opt_in_still_bypasses_deep_and_oversized_schemas() {
    let mock = MockLanguageModel::echo();
    let store = Arc::new(RecordingCache::default());
    let model = wrap_language_model(mock.clone())
        .layer(CacheMiddleware::new(store.clone()).cache_structured_output(true));
    let deep = (0..80).fold(json!({}), |value, _| json!({"nested": value}));
    let oversized = json!({"description": "x".repeat(64 * 1024)});
    for schema in [deep, oversized] {
        let request = structured_request(schema);
        model
            .generate(request.clone(), CallOptions::default())
            .await
            .unwrap();
        assert!(matches!(
            terminal_event_for(&model, request).await,
            LanguageStreamEvent::Terminal(StreamTerminal::Completed { .. })
        ));
    }
    assert_eq!(mock.call_count(), 4);
    assert!(store.lookups.lock().unwrap().is_empty());
    assert!(store.inserts.lock().unwrap().is_empty());
}

#[tokio::test]
async fn cache_keys_preserve_schema_property_order_and_distinguish_tool_suppression_and_api_modes()
{
    let mock = MockLanguageModel::new()
        .with_text("first")
        .with_text("reordered")
        .with_text("suppressed")
        .with_text("second mode");
    let cache = CacheMiddleware::in_memory(5).cache_structured_output(true);
    let model = wrap_language_model(mock.clone()).layer(cache.clone());
    let first = structured_request(json!({"type":"object", "properties": {"a":{},"b":{}}}));
    let reordered = structured_request(json!({"type":"object", "properties": {"b":{},"a":{}}}));
    let options = CallOptions::default();

    let events: Vec<_> = model
        .stream(first.clone(), options.clone())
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
    for (request, expected) in [(first, "first"), (reordered.clone(), "reordered")] {
        let response = model.generate(request, options.clone()).await.unwrap();
        assert_eq!(response.output_text().as_deref(), Some(expected));
    }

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
    assert_eq!(
        mock.recorded_tools_disabled(),
        vec![false, false, true, false]
    );
}

#[tokio::test]
async fn simulated_streaming_applies_inner_stream_text_policy_only_to_streams() {
    let mock = MockLanguageModel::new()
        .with_text("blocked")
        .with_text("blocked")
        .with_text("x".repeat(64 * 1024 + 1));
    let model = wrap_language_model(mock)
        .layer(SimulateStreamingMiddleware::new())
        .layer(DefaultSettingsMiddleware::default())
        .layer(stream_text_guardrail());

    let ordinary = model
        .generate(request(), CallOptions::default())
        .await
        .unwrap();
    assert_eq!(ordinary.output_text().as_deref(), Some("blocked"));
    for kind in [ErrorKind::InvalidInput, ErrorKind::ResponseLimit] {
        let error = model
            .stream(request(), CallOptions::default())
            .await
            .unwrap_err();
        assert_eq!(error.kind(), kind);
        assert!(error.partial().unwrap().content().is_empty());
        assert!(!error.to_string().contains("blocked"));
    }
}

#[tokio::test]
async fn simulated_streaming_preserves_stream_text_policy_across_nested_wrappers_and_fallback() {
    let primary = MockLanguageModel::new()
        .with_error(Error::new(ErrorKind::Unavailable, "primary unavailable"))
        .with_error(Error::new(ErrorKind::Unavailable, "primary unavailable"));
    let guarded = wrap_language_model(
        MockLanguageModel::new()
            .with_text("blocked")
            .with_text("blocked"),
    )
    .layer(stream_text_guardrail());
    let fallback = FallbackLanguageModel::builder(primary)
        .fallback(guarded)
        .build()
        .unwrap();
    let model = wrap_language_model(fallback).layer(SimulateStreamingMiddleware::new());
    let ordinary = model
        .generate(request(), CallOptions::default())
        .await
        .unwrap();
    assert_eq!(ordinary.output_text().as_deref(), Some("blocked"));
    let error = model
        .stream(request(), CallOptions::default())
        .await
        .unwrap_err();
    assert_eq!(error.message(), "guardrail rejected the streamed text");
    assert!(error.partial().unwrap().content().is_empty());
}

#[tokio::test]
async fn generate_error_partials_go_through_response_policy_and_keep_original_error() {
    let mock = MockLanguageModel::new();
    for text in [
        "allowed".to_owned(),
        "blocked".to_owned(),
        "x".repeat(64 * 1024 + 1),
    ] {
        mock.clone().with_error(
            Error::new(ErrorKind::Unavailable, "original failure")
                .with_source(std::io::Error::other("private provider source"))
                .with_partial(partial_text(&text)),
        );
    }
    let model = wrap_language_model(mock).layer(
        GuardrailMiddleware::builder()
            .after_response(|response, _| reject_blocked(&response.output_text().unwrap()))
            .build(),
    );
    for expected in [Some("allowed"), None, None] {
        let error = model
            .generate(request(), CallOptions::default())
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Unavailable);
        assert_eq!(error.message(), "original failure");
        assert_eq!(
            error.sensitive_source().unwrap().expose().to_string(),
            "private provider source"
        );
        let partial = error.partial().unwrap();
        assert_eq!(partial.output_text().as_deref(), expected);
        assert_eq!(partial.usage().input_tokens_opt(), Some(0));
        assert_eq!(partial.usage().output_tokens_opt(), Some(1));
        assert!(partial.usage().provider.is_empty());
    }
}

#[tokio::test]
async fn stream_guardrail_sanitizes_failure_and_cancellation_partials_with_observed_usage() {
    let mock = MockLanguageModel::new();
    for cancelled in [false, true] {
        for over_limit in [false, true] {
            let text = if over_limit {
                "x".repeat(64 * 1024 + 1)
            } else {
                "allowed live text".into()
            };
            let partial = Some(partial_text(if over_limit { "allowed" } else { "blocked" }));
            let terminal = if cancelled {
                StreamTerminal::Cancelled {
                    reason: "requested".into(),
                    partial,
                }
            } else {
                StreamTerminal::Failed {
                    error: Error::new(ErrorKind::Unavailable, "original failure")
                        .with_partial(partial_text("blocked nested partial")),
                    partial,
                }
            };
            mock.clone().with_stream_events(vec![
                text_delta(text),
                Ok(LanguageStreamEvent::Usage(UsageUpdate::snapshot(
                    Usage::default()
                        .with_input_tokens(0)
                        .with_output_tokens(4)
                        .with_provider_value("private", "details"),
                ))),
                Ok(LanguageStreamEvent::Usage(UsageUpdate::delta(
                    Usage::default().with_output_tokens(2),
                ))),
                Ok(LanguageStreamEvent::Usage(UsageUpdate::snapshot(
                    Usage::default().with_output_tokens(3),
                ))),
                Ok(LanguageStreamEvent::Terminal(terminal)),
            ]);
        }
    }
    let model = wrap_language_model(mock).layer(stream_text_guardrail());
    for cancelled in [false, false, true, true] {
        let event = terminal_event(&model).await;
        let partial = match event {
            LanguageStreamEvent::Terminal(StreamTerminal::Failed { error, partial })
                if !cancelled =>
            {
                assert_eq!(error.kind(), ErrorKind::Unavailable);
                assert!(
                    error
                        .partial()
                        .is_none_or(|partial| partial.content().is_empty())
                );
                partial
            }
            LanguageStreamEvent::Terminal(StreamTerminal::Cancelled { reason, partial })
                if cancelled =>
            {
                assert_eq!(reason, "requested");
                partial
            }
            event => panic!("unexpected terminal: {event:?}"),
        }
        .unwrap();
        assert!(partial.content().is_empty());
        assert!(partial.usage().provider.is_empty());
        assert_eq!(partial.usage().input_tokens_opt(), Some(0));
        assert_eq!(partial.usage().output_tokens_opt(), Some(6));
        assert_eq!(partial.usage().total_tokens_opt(), None);
    }
}

#[tokio::test]
async fn guarded_partial_policy_survives_rewrapping_and_blocks_observed_text_on_cancellation() {
    for guardrail in [
        stream_text_guardrail(),
        GuardrailMiddleware::builder()
            .after_response(|response, _| reject_blocked(&response.output_text().unwrap()))
            .build(),
    ] {
        let primary =
            MockLanguageModel::new().with_error(Error::new(ErrorKind::Unavailable, "unavailable"));
        let guarded = wrap_language_model(MockLanguageModel::new().with_stream_events(vec![
            Ok(LanguageStreamEvent::Usage(UsageUpdate::delta(
                Usage::default().with_output_tokens(8),
            ))),
            text_delta("blocked text\n"),
            completed(text_response("blocked text")),
        ]))
        .layer(guardrail);
        let extracted = wrap_language_model(guarded).layer(ExtractJsonMiddleware);
        let model = FallbackLanguageModel::builder(primary)
            .fallback(extracted)
            .build()
            .unwrap();
        let cancellation = Cancellation::new();
        let mut stream = model
            .stream(
                request(),
                CallOptions::default().with_cancellation(cancellation.clone()),
            )
            .await
            .unwrap()
            .with_route_context(RouteId::new("fixture").unwrap());
        assert!(stream.restricts_partial_text());
        assert!(stream.executed_descriptor().is_some());
        assert_eq!(
            stream.executed_route().map(RouteId::as_str),
            Some("fixture")
        );
        while let Some(event) = stream.next().await {
            match event {
                LanguageStreamEvent::TextDelta { delta, .. } => {
                    assert!(delta.contains("blocked"));
                    cancellation.cancel();
                    break;
                }
                LanguageStreamEvent::Terminal(_) => panic!("expected a text delta before terminal"),
                _ => {}
            }
        }
        assert!(matches!(
            stream.next().await,
            Some(LanguageStreamEvent::Terminal(StreamTerminal::Cancelled {
                partial: Some(partial), ..
            })) if partial.content().is_empty() && partial.usage().output_tokens_opt() == Some(8)
        ));
    }
}

#[tokio::test]
async fn stream_guardrail_keeps_approved_partial_with_reconciled_usage() {
    let error_partial = PartialLanguageOutput::new(
        vec![PartialLanguageOutputPart::Text {
            text: "allowed".into(),
        }],
        Usage::default().with_cache_read_tokens(2),
    )
    .unwrap();
    let model = wrap_language_model(MockLanguageModel::new().with_stream_events(vec![
        text_delta("allowed"),
        Ok(LanguageStreamEvent::Usage(UsageUpdate::delta(
            Usage::default().with_output_tokens(6),
        ))),
        Ok(LanguageStreamEvent::Terminal(StreamTerminal::Failed {
            error: Error::new(ErrorKind::Provider, "failure").with_partial(error_partial),
            partial: Some(partial_text("allowed")),
        })),
    ]))
    .layer(stream_text_guardrail());
    let LanguageStreamEvent::Terminal(StreamTerminal::Failed { error, partial }) =
        terminal_event(&model).await
    else {
        panic!("expected a failed terminal");
    };
    for partial in [partial.as_ref().unwrap(), error.partial().unwrap()] {
        assert_eq!(partial.output_text().as_deref(), Some("allowed"));
        assert_eq!(partial.usage().input_tokens_opt(), Some(0));
        assert_eq!(partial.usage().output_tokens_opt(), Some(6));
        assert_eq!(partial.usage().cache_read_tokens_opt(), Some(2));
    }
}

#[tokio::test]
async fn cache_does_not_replay_clean_terminal_text_after_guardrail_rejects_live_deltas() {
    let mock = MockLanguageModel::new();
    for _ in 0..2 {
        mock.clone().with_stream_events(vec![
            text_delta("blocked delta"),
            completed(text_response("clean")),
        ]);
    }
    let store = Arc::new(InMemoryResponseCache::new(4));
    let model = wrap_language_model(mock.clone())
        .layer(stream_text_guardrail())
        .layer(CacheMiddleware::new(store.clone()));

    for _ in 0..2 {
        let event = terminal_event(&model).await;
        assert!(
            matches!(event, LanguageStreamEvent::Terminal(StreamTerminal::Failed { error, .. })
            if error.kind() == ErrorKind::InvalidInput)
        );
    }
    assert_eq!(mock.call_count(), 2);
    assert!(store.is_empty());
}

#[tokio::test]
async fn cached_stream_terminal_preserves_counts_observed_before_completion() {
    let terminal = LanguageResponse::completed(
        vec![ContentPart::text("answer")],
        LanguageCompletionReason::Stop,
        Usage::default().with_output_tokens(1),
    )
    .unwrap();
    let mock = MockLanguageModel::new().with_stream_events(vec![
        text_delta("answer"),
        Ok(LanguageStreamEvent::Usage(UsageUpdate::snapshot(
            Usage::default().with_input_tokens(0).with_output_tokens(4),
        ))),
        Ok(LanguageStreamEvent::Usage(UsageUpdate::delta(
            Usage::default().with_output_tokens(2),
        ))),
        Ok(LanguageStreamEvent::Usage(UsageUpdate::snapshot(
            Usage::default().with_output_tokens(3),
        ))),
        completed(terminal),
    ]);
    let model = wrap_language_model(mock.clone()).layer(CacheMiddleware::in_memory(4));
    for expected in [(None, Some(1)), (Some(0), Some(6))] {
        let event = terminal_event(&model).await;
        let LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }) = event else {
            panic!("unexpected terminal: {event:?}");
        };
        assert_eq!(
            (
                response.usage().input_tokens_opt(),
                response.usage().output_tokens_opt()
            ),
            expected
        );
        assert_eq!(response.usage().total_tokens_opt(), None);
    }
    assert_eq!(mock.call_count(), 1);
}

#[tokio::test]
async fn cache_skips_policy_relevant_events_omitted_from_terminal_response() {
    let scope = ProviderScope::new(ProviderId::new("mock").unwrap())
        .with_protocol(ProtocolId::new("fixture").unwrap())
        .with_replay_domain(ReplayDomain::official(
            ReplayDomainId::new("fixture").unwrap(),
        ));
    let opaque = OpaqueProviderItem::new(
        ProviderProvenance::from_scope(&scope, ModelId::new("mock-model").unwrap()).unwrap(),
        "state",
        json!({"key": "value"}),
    )
    .unwrap();
    let extra_events = [
        LanguageStreamEvent::Refusal {
            reason: Some("declined".into()),
        },
        LanguageStreamEvent::ToolInputStart {
            id: "call".into(),
            name: "lookup".into(),
            owner: ExecutionOwner::Local,
        },
        LanguageStreamEvent::ToolInputDelta {
            id: "call".into(),
            delta: "{}".into(),
        },
        LanguageStreamEvent::ToolCall(ToolCall::local("call", "lookup", json!({})).unwrap()),
        LanguageStreamEvent::ProviderOpaque(opaque.clone()),
        LanguageStreamEvent::ProviderDeferred {
            id: "queued".into(),
            state: opaque,
        },
    ];
    let mock = MockLanguageModel::new();
    let expected_calls = extra_events.len();
    for extra in extra_events {
        mock.clone().with_stream_events(vec![
            text_delta("answer"),
            Ok(extra),
            completed(text_response("answer")),
        ]);
    }
    let store = Arc::new(InMemoryResponseCache::new(4));
    let model = wrap_language_model(mock.clone()).layer(CacheMiddleware::new(store.clone()));
    for _ in 0..expected_calls {
        assert!(matches!(
            terminal_event(&model).await,
            LanguageStreamEvent::Terminal(StreamTerminal::Completed { .. })
        ));
        assert!(store.is_empty());
    }
    assert_eq!(mock.call_count(), expected_calls);
}

#[tokio::test]
async fn cache_namespaces_isolate_middleware_configurations_on_one_model() {
    let tagged = "<think>reasoning</think>answer";
    let mock = MockLanguageModel::new().with_text(tagged).with_text(tagged);
    let cache = CacheMiddleware::in_memory(4);
    let raw = wrap_language_model(mock.clone())
        .layer(cache.clone().with_namespace("raw"))
        .layer(ExtractReasoningMiddleware::new("<other>", "</other>"));
    let extracted = wrap_language_model(mock.clone())
        .layer(cache.with_namespace("extracted"))
        .layer(ExtractReasoningMiddleware::think());
    for (model, expected) in [
        (&raw, tagged),
        (&extracted, "answer"),
        (&raw, tagged),
        (&extracted, "answer"),
    ] {
        let response = model
            .generate(request(), CallOptions::default())
            .await
            .unwrap();
        assert_eq!(response.output_text().as_deref(), Some(expected));
    }
    assert_eq!(mock.call_count(), 2);
}

#[derive(Default)]
struct RecordingCache {
    lookups: Mutex<Vec<String>>,
    inserts: Mutex<Vec<String>>,
}

impl ResponseCache for RecordingCache {
    fn get(&self, key: &str) -> Option<LanguageResponse> {
        self.lookups.lock().unwrap().push(key.to_owned());
        None
    }

    fn insert(&self, key: String, _: LanguageResponse) {
        self.inserts.lock().unwrap().push(key);
    }
}

#[tokio::test]
async fn cache_backends_receive_only_namespaced_digests_and_salt_separates_keys() {
    let request = LanguageRequest::new(vec![Message::user("private prompt canary")]).with_tools([
        ToolSpec::new(
            "lookup",
            None,
            json!({"description": "private tool canary"}),
        )
        .unwrap(),
    ]);
    let mock = MockLanguageModel::new()
        .with_text("answer")
        .with_text("answer")
        .with_text("answer");
    let store = Arc::new(RecordingCache::default());
    let cache = CacheMiddleware::new(store.clone()).with_namespace("pipeline");
    let salted = cache.clone().with_key_salt(b"private key salt".to_vec());
    assert!(!format!("{salted:?}").contains("private key salt"));
    let unsalted = wrap_language_model(mock.clone()).layer(cache);
    unsalted
        .generate(request.clone(), CallOptions::default())
        .await
        .unwrap();
    let salted = wrap_language_model(mock).layer(salted);
    salted
        .generate(request.clone(), CallOptions::default())
        .await
        .unwrap();
    salted
        .stream(request, CallOptions::default())
        .await
        .unwrap()
        .for_each(|_| async {})
        .await;

    let lookups = store.lookups.lock().unwrap();
    let inserts = store.inserts.lock().unwrap();
    assert_eq!(*lookups, *inserts);
    assert_eq!(lookups.len(), 3);
    assert_ne!(lookups[0], lookups[1]);
    assert_eq!(lookups[1], lookups[2]);
    for key in lookups.iter() {
        let digest = key.strip_prefix("siumai:v1:pipeline:").unwrap();
        assert_eq!(digest.len(), 64);
        assert!(
            digest
                .bytes()
                .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
        );
        assert!(!key.contains("private"));
    }
}

#[tokio::test]
async fn cache_middleware_skips_oversized_responses_before_sending_to_backend() {
    let response = text_response("small text").with_provider_metadata(BTreeMap::from([(
        "private metadata".into(),
        json!("x".repeat(1024 * 1024)),
    )]));
    let mock = MockLanguageModel::new()
        .with_response(response.clone())
        .with_response(response);
    let store = Arc::new(RecordingCache::default());
    let model = wrap_language_model(mock.clone()).layer(CacheMiddleware::new(store.clone()));

    let response = model
        .generate(request(), CallOptions::default())
        .await
        .unwrap();
    assert_eq!(response.output_text().as_deref(), Some("small text"));
    assert!(matches!(
        terminal_event(&model).await,
        LanguageStreamEvent::Terminal(StreamTerminal::Completed { .. })
    ));
    assert!(store.inserts.lock().unwrap().is_empty());
    assert_eq!(mock.call_count(), 2);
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
    let requests = [
        (request().with_temperature(0.75), default.clone()),
        (request().with_temperature(f64::NAN), default.clone()),
        (
            LanguageRequest::new(vec![Message::user("x".repeat(64 * 1024))]),
            default.clone(),
        ),
        (LanguageRequest::new(vec![large_media]), default.clone()),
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

#[test]
fn in_memory_cache_bounds_entry_and_total_bytes_including_keys_and_replacements() {
    let small = text_response("small");
    let small_bytes = 1 + serde_json::to_vec(&small).unwrap().len();
    let cache = InMemoryResponseCache::new(8)
        .with_max_entry_bytes(small_bytes + 10)
        .with_max_total_bytes(small_bytes * 2);
    cache.insert("a".into(), small.clone());
    cache.insert("b".into(), small.clone());
    cache.insert("x".repeat(12), small.clone());
    cache.insert("a".into(), text_response("x".repeat(100).as_str()));
    assert_eq!(cache.len(), 2);
    assert_eq!(cache.get("a").unwrap(), small);
    assert!(cache.get("b").is_some());

    cache.insert("c".into(), small.clone());
    assert!(cache.get("a").is_none());
    assert!(cache.get("b").is_some());
    assert!(cache.get("c").is_some());

    let replacement = text_response("larger");
    cache.insert("b".into(), replacement.clone());
    assert_eq!(cache.get("b").unwrap(), replacement);
    assert!(cache.get("c").is_none());
    assert_eq!(cache.len(), 1);
    cache.clear();
    cache.insert("a".into(), small.clone());
    cache.insert("b".into(), small);
    assert_eq!(cache.len(), 2);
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
    .with_model(ModelId::new("sensitive-upstream-model").unwrap());
    let mock = MockLanguageModel::new()
        .with_stream_events(vec![
            Ok(LanguageStreamEvent::Started {
                id: None,
                model: Some(ModelId::new("sensitive-started-model").unwrap()),
            }),
            text_delta("sensitive response fixture"),
            Ok(LanguageStreamEvent::Usage(UsageUpdate::snapshot(
                Usage::default().with_output_tokens(8),
            ))),
            Ok(LanguageStreamEvent::Usage(UsageUpdate::delta(
                Usage::default().with_output_tokens(2),
            ))),
            Ok(LanguageStreamEvent::Usage(UsageUpdate::snapshot(
                Usage::default().with_output_tokens(5),
            ))),
            completed(response),
        ])
        .with_text("matching");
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
    model
        .generate(request(), CallOptions::default())
        .await
        .unwrap();

    let spans = captured.spans.lock().unwrap();
    assert_eq!(spans.len(), 2);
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
    assert_eq!(events.len(), 2);
    let fields = &events[0].0;
    assert!(!fields.contains_key("gen_ai.response.model"));
    assert_eq!(fields["gen_ai.response.finish_reasons"], r#"["other"]"#);
    assert_eq!(fields["gen_ai.usage.output_tokens"], "10");
    assert_eq!(fields["gen_ai.usage.reasoning.output_tokens"], "0");
    assert!(!fields.contains_key("gen_ai.usage.reasoning_tokens"));
    assert!(!fields.contains_key("gen_ai.usage.input_tokens"));
    let elapsed = fields["siumai.elapsed_ms"].parse::<f64>().unwrap();
    let ttft = fields["siumai.ttft_ms"].parse::<f64>().unwrap();
    assert!(ttft <= elapsed);
    assert_eq!(events[1].0["gen_ai.response.model"], r#""mock-model""#);
    assert_eq!(events[1].0["gen_ai.response.finish_reasons"], r#"["stop"]"#);
    assert!(
        records
            .iter()
            .filter_map(|record| record.0.get("gen_ai.response.model"))
            .all(|model| model == r#""mock-model""#)
    );
    for entry in spans.iter().chain(records.iter()).chain(events.iter()) {
        assert!(!format!("{:?}", entry.0).contains("sensitive"));
    }
    assert!(!format!("{fields:?}").contains("test prompt"));
}

#[tokio::test]
async fn tracing_reports_error_type_without_finish_reason_on_setup_and_transport_errors() {
    let captured = Arc::new(TraceCapture::default());
    let _subscriber = tracing::subscriber::set_default(TraceSubscriber(captured.clone()));
    let transport = || Error::new(ErrorKind::Transport, "transport failure");
    let mock = MockLanguageModel::new()
        .with_error(transport())
        .with_error(transport())
        .with_stream_events(vec![
            Ok(LanguageStreamEvent::Started {
                id: None,
                model: Some(ModelId::new("private-started-model").unwrap()),
            }),
            Err(transport()),
        ]);
    let model = wrap_language_model(mock).layer(TracingMiddleware::new());
    model
        .generate(request(), CallOptions::default())
        .await
        .unwrap_err();
    model
        .stream(request(), CallOptions::default())
        .await
        .unwrap_err();
    model
        .stream(request(), CallOptions::default())
        .await
        .unwrap()
        .for_each(|_| async {})
        .await;

    let events = captured.events.lock().unwrap();
    assert_eq!(events.len(), 3);
    for event in events.iter() {
        assert_eq!(event.0["error.type"], "Transport");
        assert!(!event.0.contains_key("gen_ai.response.finish_reasons"));
        assert!(!event.0.contains_key("gen_ai.response.model"));
    }
    assert!(captured.records.lock().unwrap().iter().all(|record| {
        !record.0.contains_key("gen_ai.response.finish_reasons")
            && !record.0.contains_key("gen_ai.response.model")
    }));
}

#[tokio::test]
async fn embedding_and_image_middleware_wrappers_are_publicly_usable() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use async_trait::async_trait;
    use siumai_core::{
        EmbeddingModel, EmbeddingModelMiddleware, EmbeddingRequest, EmbeddingResponse, ImageModel,
        ImageModelMiddleware, ImageRequest, ImageResponse, ModelDescriptor, ModelFamily, NextEmbed,
        NextGenerateImage, ResponseMetadata, wrap_embedding_model, wrap_image_model,
    };

    struct DummyEmbedding(ModelDescriptor);
    impl Model for DummyEmbedding {
        fn descriptor(&self) -> &ModelDescriptor {
            &self.0
        }
    }
    #[async_trait]
    impl EmbeddingModel for DummyEmbedding {
        async fn embed(
            &self,
            request: EmbeddingRequest,
            _options: CallOptions,
        ) -> Result<EmbeddingResponse, Error> {
            Ok(EmbeddingResponse {
                embeddings: vec![vec![request.inputs().len() as f32]],
                metadata: ResponseMetadata::default(),
                usage: Usage::default(),
                warnings: Vec::new(),
                provider: Default::default(),
            })
        }
    }

    struct CountingEmbedMiddleware(Arc<AtomicUsize>);
    #[async_trait]
    impl EmbeddingModelMiddleware for CountingEmbedMiddleware {
        async fn wrap_embed<'a>(
            &'a self,
            request: EmbeddingRequest,
            options: CallOptions,
            next: NextEmbed<'a>,
        ) -> Result<EmbeddingResponse, Error> {
            self.0.fetch_add(1, Ordering::SeqCst);
            next.run(request, options).await
        }
    }

    let embed_calls = Arc::new(AtomicUsize::new(0));
    let embed_desc = ModelDescriptor::new(
        ProviderId::new("mock").unwrap(),
        ModelId::new("embed-1").unwrap(),
        ModelFamily::Embedding,
    );
    let wrapped_embed = wrap_embedding_model(DummyEmbedding(embed_desc.clone()))
        .layer(CountingEmbedMiddleware(Arc::clone(&embed_calls)));
    assert_eq!(wrapped_embed.descriptor(), &embed_desc);
    assert_eq!(wrapped_embed.middleware_count(), 1);
    let embed_resp = wrapped_embed
        .embed(
            EmbeddingRequest::new(["hello"]).unwrap(),
            CallOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(embed_resp.embeddings, vec![vec![1.0]]);
    assert_eq!(embed_calls.load(Ordering::SeqCst), 1);

    struct DummyImage(ModelDescriptor);
    impl Model for DummyImage {
        fn descriptor(&self) -> &ModelDescriptor {
            &self.0
        }
    }
    #[async_trait]
    impl ImageModel for DummyImage {
        async fn generate_image(
            &self,
            _request: ImageRequest,
            _options: CallOptions,
        ) -> Result<ImageResponse, Error> {
            Ok(ImageResponse {
                images: Vec::new(),
                metadata: ResponseMetadata::default(),
                usage: Usage::default(),
                warnings: Vec::new(),
                provider: Default::default(),
            })
        }
    }

    struct CountingImageMiddleware(Arc<AtomicUsize>);
    #[async_trait]
    impl ImageModelMiddleware for CountingImageMiddleware {
        async fn wrap_generate_image<'a>(
            &'a self,
            request: ImageRequest,
            options: CallOptions,
            next: NextGenerateImage<'a>,
        ) -> Result<ImageResponse, Error> {
            self.0.fetch_add(1, Ordering::SeqCst);
            next.run(request, options).await
        }
    }

    let image_calls = Arc::new(AtomicUsize::new(0));
    let image_desc = ModelDescriptor::new(
        ProviderId::new("mock").unwrap(),
        ModelId::new("img-1").unwrap(),
        ModelFamily::Image,
    );
    let wrapped_image = wrap_image_model(DummyImage(image_desc.clone()))
        .layer(CountingImageMiddleware(Arc::clone(&image_calls)));
    assert_eq!(wrapped_image.descriptor(), &image_desc);
    assert_eq!(wrapped_image.middleware_count(), 1);
    wrapped_image
        .generate_image(
            ImageRequest::new("draw a lighthouse").unwrap(),
            CallOptions::default(),
        )
        .await
        .unwrap();
    assert_eq!(image_calls.load(Ordering::SeqCst), 1);
}

#[test]
fn image_edit_and_video_request_deserialization_enforces_invariants() {
    use siumai_core::{ImageEditInput, ImageEditRequest, VideoJobId, VideoRequest};

    // Empty images list rejected
    assert!(
        serde_json::from_str::<ImageEditRequest>(
            r#"{"prompt":"edit","images":[],"mask":null,"count":1,"size":null,"format":null}"#
        )
        .is_err()
    );
    // Empty prompt rejected
    assert!(
        serde_json::from_str::<ImageEditRequest>(
            r#"{"prompt":"   ","images":[{"media_type":"image/png","data":{"Url":"https://example.com/a.png"},"filename":null}],"mask":null,"count":1,"size":null,"format":null}"#
        )
        .is_err()
    );
    // Zero count rejected
    assert!(
        serde_json::from_str::<ImageEditRequest>(
            r#"{"prompt":"edit","images":[{"media_type":"image/png","data":{"Url":"https://example.com/a.png"},"filename":null}],"mask":null,"count":0,"size":null,"format":null}"#
        )
        .is_err()
    );
    // Empty input bytes rejected
    assert!(
        serde_json::from_str::<ImageEditInput>(
            r#"{"media_type":"image/png","data":{"Bytes":[]},"filename":null}"#
        )
        .is_err()
    );
    // Empty video prompt rejected
    assert!(
        serde_json::from_str::<VideoRequest>(
            r#"{"prompt":"","aspect_ratio":null,"duration_seconds":5,"reference_image":null}"#
        )
        .is_err()
    );
    // Zero video duration rejected
    assert!(
        serde_json::from_str::<VideoRequest>(
            r#"{"prompt":"a wave","aspect_ratio":null,"duration_seconds":0,"reference_image":null}"#
        )
        .is_err()
    );
    // Empty video job ID rejected
    assert!(serde_json::from_str::<VideoJobId>(r#""   ""#).is_err());

    // Valid round-trips succeed
    let edit = ImageEditRequest::new(
        "remove background",
        vec![ImageEditInput::from_url("image/png", "https://example.com/a.png").unwrap()],
    )
    .unwrap();
    let edit_rt: ImageEditRequest =
        serde_json::from_str(&serde_json::to_string(&edit).unwrap()).unwrap();
    assert_eq!(edit_rt, edit);

    let video = VideoRequest::new("sunrise over mountains")
        .unwrap()
        .with_duration_seconds(5)
        .unwrap();
    let video_rt: VideoRequest =
        serde_json::from_str(&serde_json::to_string(&video).unwrap()).unwrap();
    assert_eq!(video_rt, video);
}

#[tokio::test]
async fn wrapped_fallback_leaf_candidates_bypass_cache_middleware() {
    use siumai_core::{
        CacheMiddleware, FallbackLanguageModel, InMemoryResponseCache, wrap_shared_language_model,
    };

    let primary = MockLanguageModel::new()
        .with_provider_id("provider-a")
        .with_model_id("model-a")
        .with_text("primary-fresh")
        .with_error(Error::new(
            ErrorKind::Unavailable,
            "primary temporarily down",
        ));
    let secondary = MockLanguageModel::new()
        .with_provider_id("provider-b")
        .with_model_id("model-b")
        .with_text("secondary-fallback");
    let primary_handle = primary.clone();
    let fallback = FallbackLanguageModel::builder(primary)
        .fallback(secondary)
        .build()
        .unwrap();
    let cache = Arc::new(InMemoryResponseCache::new(16));
    let wrapped = wrap_shared_language_model(Arc::new(fallback)).layer(CacheMiddleware::new(cache));
    let plan = wrapped.fallback_plan().expect("wrapped fallback plan");
    let leaf_primary = &plan.candidates()[0];
    assert!(leaf_primary.requires_uncached_response());

    let request = LanguageRequest::new(vec![Message::user("hello")]);
    let first = leaf_primary
        .generate(request.clone(), CallOptions::default())
        .await
        .unwrap();
    assert_eq!(first.output_text().as_deref(), Some("primary-fresh"));

    // Second call on the expanded leaf must not return the stale cached response.
    let second = leaf_primary
        .generate(request, CallOptions::default())
        .await
        .unwrap_err();
    assert_eq!(second.kind(), ErrorKind::Unavailable);
    assert_eq!(primary_handle.call_count(), 2);
}

#[test]
fn wrapping_shared_fallback_dag_memoizes_shared_subtrees() {
    use siumai_core::{
        DefaultSettingsMiddleware, FallbackLanguageModel, GenerationConfig,
        wrap_shared_language_model,
    };

    let leaf: Arc<dyn LanguageModel> = Arc::new(MockLanguageModel::new());
    let mut node = leaf;
    // Build a 14-level diamond DAG (2^14 = 16,384 paths, only 15 unique nodes).
    for _ in 0..14 {
        let next = FallbackLanguageModel::new([Arc::clone(&node), Arc::clone(&node)]).unwrap();
        node = Arc::new(next);
    }
    let wrapped = wrap_shared_language_model(node)
        .layer(DefaultSettingsMiddleware::new(GenerationConfig::default()));
    let top_plan = wrapped.fallback_plan().expect("top fallback plan");
    assert!(Arc::ptr_eq(
        &top_plan.candidates()[0],
        &top_plan.candidates()[1]
    ));
}
