use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use futures::StreamExt;
use serde::Serialize;
use serde_json::json;
use siumai_core::middleware::{CacheMiddleware, FallbackPolicy, SimulateStreamingMiddleware};
use siumai_core::testing::MockLanguageModel;
use siumai_core::{
    CallOptions, Cancellation, ContentPart, Error, ErrorContext, ErrorKind, FallbackConfigError,
    FallbackEvent, FallbackLanguageModel, FallbackObserver, LanguageCompletionReason,
    LanguageModel, LanguageRequest, LanguageResponse, LanguageStreamEvent, MAX_FALLBACK_CANDIDATES,
    Message, Model, ModelDescriptor, ModelFamily, ModelId, ModelOperation, PartialLanguageOutput,
    PartialLanguageOutputPart, PlatformId, ProviderId, ProviderOptionError,
    ProviderOptionSelection, ResponseDiagnostics, RouteId, StreamTerminal, TypedProviderOptions,
    Usage, wrap_language_model,
};

fn prompt() -> LanguageRequest {
    LanguageRequest::new(vec![Message::user("private prompt fixture")])
}

fn observations() -> (Arc<Mutex<Vec<FallbackEvent>>>, FallbackObserver) {
    let events = Arc::new(Mutex::new(Vec::new()));
    let recorded = Arc::clone(&events);
    let observer = Arc::new(move |event: &FallbackEvent| {
        recorded.lock().unwrap().push(event.clone());
    });
    (events, observer)
}

#[tokio::test]
async fn primary_success_preserves_identity_and_reports_zero_failed_attempts() {
    let primary = MockLanguageModel::new()
        .with_provider_id("openai")
        .with_model_id("primary")
        .with_text("first");
    let secondary = MockLanguageModel::new().with_text("second");
    let (events, observer) = observations();
    let model = FallbackLanguageModel::builder(primary.clone())
        .fallback(secondary.clone())
        .observer(observer)
        .build()
        .unwrap();

    let response = model
        .generate(prompt(), CallOptions::default())
        .await
        .unwrap();
    assert_eq!(response.output_text().as_deref(), Some("first"));
    assert!(std::ptr::eq(model.descriptor(), primary.descriptor()));
    assert_eq!(primary.recorded_requests(), [prompt()]);
    assert_eq!(secondary.call_count(), 0);
    assert_eq!(
        *events.lock().unwrap(),
        [FallbackEvent::Succeeded {
            attempt: 0,
            total_candidates: 2,
            provider: primary.provider_id().clone(),
            model: primary.model_id().clone(),
            failed_attempts: 0,
        }]
    );
}

#[tokio::test]
async fn transient_failures_advance_in_order() {
    let primary = MockLanguageModel::new()
        .with_provider_id("openai")
        .with_error(Error::new(ErrorKind::RateLimited, "rate limited"));
    let secondary = MockLanguageModel::new()
        .with_provider_id("anthropic")
        .with_error(Error::new(ErrorKind::Unavailable, "unavailable"));
    let tertiary = MockLanguageModel::new()
        .with_provider_id("gemini")
        .with_text("third");
    let (events, observer) = observations();
    let model = FallbackLanguageModel::builder(primary.clone())
        .fallback(secondary.clone())
        .fallback_shared(Arc::new(tertiary.clone()))
        .observer(observer)
        .build()
        .unwrap();

    let response = model
        .generate(prompt(), CallOptions::default().with_tools_disabled(true))
        .await
        .unwrap();
    assert_eq!(response.output_text().as_deref(), Some("third"));
    assert_eq!(response.executed_descriptor(), Some(tertiary.descriptor()));
    assert_eq!(response.executed_route(), None);
    for candidate in [&primary, &secondary, &tertiary] {
        assert_eq!(candidate.recorded_requests(), [prompt()]);
        assert_eq!(candidate.recorded_tools_disabled(), [true]);
    }
    assert_eq!(
        *events.lock().unwrap(),
        [
            FallbackEvent::AttemptFailed {
                attempt: 0,
                total_candidates: 3,
                provider: primary.provider_id().clone(),
                model: primary.model_id().clone(),
                next_provider: secondary.provider_id().clone(),
                next_model: secondary.model_id().clone(),
                error_kind: ErrorKind::RateLimited,
            },
            FallbackEvent::AttemptFailed {
                attempt: 1,
                total_candidates: 3,
                provider: secondary.provider_id().clone(),
                model: secondary.model_id().clone(),
                next_provider: tertiary.provider_id().clone(),
                next_model: tertiary.model_id().clone(),
                error_kind: ErrorKind::Unavailable,
            },
            FallbackEvent::Succeeded {
                attempt: 2,
                total_candidates: 3,
                provider: tertiary.provider_id().clone(),
                model: tertiary.model_id().clone(),
                failed_attempts: 2,
            },
        ]
    );
}

#[tokio::test]
async fn policy_can_opt_in_to_uncertain_failures_for_generation_and_stream_setup() {
    for kind in [
        ErrorKind::Timeout,
        ErrorKind::Transport,
        ErrorKind::Provider,
    ] {
        let primary = MockLanguageModel::new()
            .with_error(Error::new(kind, "primary failed"))
            .with_error(Error::new(kind, "primary failed"));
        let secondary = MockLanguageModel::new()
            .with_text("second")
            .with_text("second");
        let policy = FallbackPolicy::default().fail_over_on_uncertain_failures(true);
        assert!(format!("{policy:?}").contains("fail_over_on_uncertain_failures: true"));
        let model = FallbackLanguageModel::builder(primary)
            .fallback(secondary.clone())
            .policy(policy)
            .build()
            .unwrap();

        let response = model
            .generate(prompt(), CallOptions::default())
            .await
            .unwrap();
        assert_eq!(response.output_text().as_deref(), Some("second"));
        let output = model
            .stream(prompt(), CallOptions::default())
            .await
            .unwrap()
            .collect::<Vec<_>>()
            .await;
        assert!(matches!(
            output.last(),
            Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }))
                if response.output_text().as_deref() == Some("second")
        ));
        assert_eq!(secondary.call_count(), 2);
    }
}

#[tokio::test]
async fn default_policy_stops_on_uncertain_and_non_transient_failures() {
    for kind in [
        ErrorKind::Timeout,
        ErrorKind::Transport,
        ErrorKind::Provider,
        ErrorKind::InvalidInput,
        ErrorKind::Cancelled,
        ErrorKind::Authentication,
        ErrorKind::Authorization,
        ErrorKind::Configuration,
        ErrorKind::Unsupported,
        ErrorKind::LimitExceeded,
        ErrorKind::ProtocolViolation,
    ] {
        let primary = MockLanguageModel::new()
            .with_provider_id("openai")
            .with_model_id("first")
            .with_error(Error::new(kind, "primary failed"))
            .with_error(Error::new(kind, "primary failed"));
        let secondary = MockLanguageModel::new().with_text("unused");
        let (events, observer) = observations();
        let model = FallbackLanguageModel::builder(primary.clone())
            .fallback(secondary.clone())
            .observer(observer)
            .build()
            .unwrap();

        for stream in [false, true] {
            let error = call_error(&model, CallOptions::default(), stream).await;
            assert_eq!(error.kind(), kind);
            assert_eq!(error.message(), "primary failed");
        }
        assert_eq!(primary.call_count(), 2);
        assert_eq!(secondary.call_count(), 0);
        let exhausted = FallbackEvent::Exhausted {
            attempts: 1,
            total_candidates: 2,
            last_provider: primary.provider_id().clone(),
            last_model: primary.model_id().clone(),
            last_error_kind: kind,
        };
        assert_eq!(*events.lock().unwrap(), [exhausted.clone(), exhausted]);
    }
}

#[tokio::test]
async fn policy_can_opt_in_to_auth_and_unsupported_failures() {
    for (kind, policy) in [
        (
            ErrorKind::Authentication,
            FallbackPolicy::default().fail_over_on_auth_errors(true),
        ),
        (
            ErrorKind::Authorization,
            FallbackPolicy::default().fail_over_on_auth_errors(true),
        ),
        (
            ErrorKind::Unsupported,
            FallbackPolicy::default().fail_over_on_unsupported(true),
        ),
    ] {
        let primary = MockLanguageModel::new().with_error(Error::new(kind, "primary failed"));
        let model = FallbackLanguageModel::builder(primary)
            .fallback(MockLanguageModel::new().with_text("second"))
            .policy(policy)
            .build()
            .unwrap();
        let response = model
            .generate(prompt(), CallOptions::default())
            .await
            .unwrap();
        assert_eq!(response.output_text().as_deref(), Some("second"));
    }
}

#[tokio::test]
async fn custom_predicate_replaces_defaults_but_cannot_bypass_cancellation() {
    let primary = MockLanguageModel::new()
        .with_error(Error::unsupported("primary unsupported"))
        .with_error(Error::new(ErrorKind::RateLimited, "primary rate limited"))
        .with_error(Error::cancelled("primary cancelled"));
    let secondary = MockLanguageModel::new().with_text("second");
    let model = FallbackLanguageModel::builder(primary)
        .fallback(secondary.clone())
        .policy(
            FallbackPolicy::default().with_error_predicate(Arc::new(|error| {
                assert_ne!(error.kind(), ErrorKind::Cancelled);
                error.kind() == ErrorKind::Unsupported
            })),
        )
        .build()
        .unwrap();

    assert_eq!(
        model
            .generate(prompt(), CallOptions::default())
            .await
            .unwrap()
            .output_text()
            .as_deref(),
        Some("second")
    );
    for kind in [ErrorKind::RateLimited, ErrorKind::Cancelled] {
        let error = model
            .generate(prompt(), CallOptions::default())
            .await
            .unwrap_err();
        assert_eq!(error.kind(), kind);
    }
    assert_eq!(secondary.call_count(), 1);
}

fn partial_output() -> PartialLanguageOutput {
    PartialLanguageOutput::new(
        vec![PartialLanguageOutputPart::Text {
            text: "private partial fixture".into(),
        }],
        Usage::default(),
    )
    .unwrap()
}

#[tokio::test]
async fn partial_generation_is_replayed_only_after_explicit_opt_in() {
    let primary = MockLanguageModel::new().with_handler(|_, _| {
        Err(Error::new(ErrorKind::Transport, "primary failed").with_partial(partial_output()))
    });
    let secondary = MockLanguageModel::new().with_text("second");
    let model = FallbackLanguageModel::builder(primary.clone())
        .fallback(secondary.clone())
        .policy(FallbackPolicy::default().with_error_predicate(Arc::new(|_| true)))
        .build()
        .unwrap();
    let error = model
        .generate(prompt(), CallOptions::default())
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Transport);
    assert_eq!(error.partial(), Some(&partial_output()));
    assert_eq!(secondary.call_count(), 0);

    let model = FallbackLanguageModel::builder(primary)
        .fallback(secondary.clone())
        .policy(
            FallbackPolicy::default()
                .fail_over_on_uncertain_failures(true)
                .allow_partial_failover(true),
        )
        .build()
        .unwrap();
    assert_eq!(
        model
            .generate(prompt(), CallOptions::default())
            .await
            .unwrap()
            .output_text()
            .as_deref(),
        Some("second")
    );
    assert_eq!(secondary.call_count(), 1);
}

#[tokio::test]
async fn exhaustion_returns_the_last_error_with_context_and_partial_output() {
    let primary =
        MockLanguageModel::new().with_error(Error::new(ErrorKind::Unavailable, "first failed"));
    let secondary = MockLanguageModel::new()
        .with_provider_id("anthropic")
        .with_model_id("second");
    let context = ErrorContext {
        operation: Some(ModelOperation::Generate),
        provider: Some(secondary.provider_id().clone()),
        model: Some(secondary.model_id().clone()),
        route: Some(RouteId::new("standby").unwrap()),
    };
    let secondary = secondary.with_error(
        Error::new(ErrorKind::Unavailable, "second failed")
            .with_context(context.clone())
            .with_diagnostics(ResponseDiagnostics::default().with_status(503))
            .with_partial(partial_output())
            .with_source(std::io::Error::other("private error source fixture")),
    );
    let (events, observer) = observations();
    let model = FallbackLanguageModel::builder(primary)
        .fallback(secondary.clone())
        .observer(observer)
        .build()
        .unwrap();

    let error = model
        .generate(prompt(), CallOptions::default())
        .await
        .unwrap_err();
    assert_eq!(error.context(), &context);
    assert_eq!(error.partial(), Some(&partial_output()));
    assert_eq!(error.diagnostics().unwrap().status(), Some(503));
    assert!(error.sensitive_source().is_some());
    let events = events.lock().unwrap();
    assert_eq!(events.len(), 2);
    assert_eq!(
        events[1],
        FallbackEvent::Exhausted {
            attempts: 2,
            total_candidates: 2,
            last_provider: secondary.provider_id().clone(),
            last_model: secondary.model_id().clone(),
            last_error_kind: ErrorKind::Unavailable,
        }
    );
}

async fn call_error(model: &FallbackLanguageModel, options: CallOptions, stream: bool) -> Error {
    if stream {
        model.stream(prompt(), options).await.unwrap_err()
    } else {
        model.generate(prompt(), options).await.unwrap_err()
    }
}

#[tokio::test]
async fn preexisting_cancellation_and_expiry_do_not_reach_any_candidate() {
    let cancellation = Cancellation::new();
    cancellation.cancel();
    for has_secondary in [false, true] {
        let primary = MockLanguageModel::new().with_text("first");
        let secondary = MockLanguageModel::new().with_text("second");
        let builder = FallbackLanguageModel::builder(primary.clone());
        let builder = if has_secondary {
            builder.fallback(secondary.clone())
        } else {
            builder
        };
        let model = builder.build().unwrap();
        for stream in [false, true] {
            let cancelled = CallOptions::default().with_cancellation(cancellation.clone());
            let expired = CallOptions::default().with_deadline(Instant::now());
            assert_eq!(
                call_error(&model, cancelled, stream).await.kind(),
                ErrorKind::Cancelled
            );
            assert_eq!(
                call_error(&model, expired, stream).await.kind(),
                ErrorKind::Timeout
            );
        }
        assert_eq!(primary.call_count(), 0);
        assert_eq!(secondary.call_count(), 0);
    }
}

#[tokio::test]
async fn cancellation_at_the_transition_preserves_partial_output_and_failure_source() {
    for stream in [false, true] {
        let cancellation = Cancellation::new();
        let token = cancellation.clone();
        let primary = MockLanguageModel::new().with_error(
            Error::new(ErrorKind::Unavailable, "primary failed")
                .with_partial(partial_output())
                .with_source(std::io::Error::other("private error source fixture")),
        );
        let secondary = MockLanguageModel::new().with_text("second");
        let (events, record) = observations();
        let model = FallbackLanguageModel::builder(primary)
            .fallback(secondary.clone())
            .policy(FallbackPolicy::default().allow_partial_failover(true))
            .observer(Arc::new(move |event| {
                record(event);
                if matches!(event, FallbackEvent::AttemptFailed { .. }) {
                    token.cancel();
                }
            }))
            .build()
            .unwrap();
        let error = call_error(
            &model,
            CallOptions::default().with_cancellation(cancellation),
            stream,
        )
        .await;
        assert_eq!(error.kind(), ErrorKind::Cancelled);
        assert_eq!(error.partial(), Some(&partial_output()));
        let prior = error.sensitive_source().unwrap().expose();
        let prior = prior.downcast_ref::<Error>().unwrap();
        assert_eq!(prior.kind(), ErrorKind::Unavailable);
        assert!(
            prior
                .sensitive_source()
                .unwrap()
                .expose()
                .is::<std::io::Error>()
        );
        let source = std::error::Error::source(&error).unwrap();
        let diagnostics = format!("{error:?} {error} {source:?} {source}");
        assert!(!diagnostics.contains("private error source fixture"));
        assert!(!diagnostics.contains("private partial fixture"));
        assert_eq!(secondary.call_count(), 0);
        assert!(matches!(
            events.lock().unwrap().as_slice(),
            [
                FallbackEvent::AttemptFailed { attempt: 0, .. },
                FallbackEvent::Exhausted {
                    attempts: 1,
                    last_error_kind: ErrorKind::Cancelled,
                    ..
                },
            ]
        ));
    }
}

#[tokio::test]
async fn relative_timeout_is_resolved_once_and_other_controls_survive() {
    let observed = Arc::new(Mutex::new(Vec::new()));
    let inspect = |_: &LanguageRequest, options: &CallOptions| {
        assert_eq!(options.timeout(), None);
        assert_eq!(options.retry().maximum_attempts(), Some(1));
        assert!(options.tools_disabled());
        options.deadline().unwrap()
    };
    let primary = MockLanguageModel::new().with_handler({
        let observed = Arc::clone(&observed);
        move |request, options| {
            observed.lock().unwrap().push(inspect(request, options));
            Err(Error::new(ErrorKind::Timeout, "primary timed out locally"))
        }
    });
    let secondary = MockLanguageModel::new().with_handler({
        let observed = Arc::clone(&observed);
        move |request, options| {
            observed.lock().unwrap().push(inspect(request, options));
            Ok(text_response("second"))
        }
    });
    let model = FallbackLanguageModel::builder(primary)
        .fallback(secondary)
        .policy(FallbackPolicy::default().fail_over_on_uncertain_failures(true))
        .build()
        .unwrap();
    let options = CallOptions::default()
        .with_timeout(Duration::from_secs(60))
        .unwrap()
        .without_retry()
        .with_tools_disabled(true);
    model.generate(prompt(), options).await.unwrap();
    let observed = observed.lock().unwrap();
    assert_eq!(observed.len(), 2);
    assert_eq!(observed[0], observed[1]);
}

#[tokio::test]
async fn stream_setup_error_fails_over_to_the_next_stream() {
    let primary = MockLanguageModel::new()
        .with_provider_id("openai")
        .with_error(Error::new(ErrorKind::RateLimited, "primary rate limited"));
    let secondary = MockLanguageModel::new()
        .with_provider_id("anthropic")
        .with_chunks(["second", " stream"]);
    let (events, observer) = observations();
    let model = FallbackLanguageModel::builder(primary.clone())
        .fallback(secondary.clone())
        .observer(observer)
        .build()
        .unwrap();
    let stream = model
        .stream(prompt(), CallOptions::default())
        .await
        .unwrap();
    assert!(matches!(
        events.lock().unwrap().as_slice(),
        [
            FallbackEvent::AttemptFailed {
                error_kind: ErrorKind::RateLimited,
                ..
            },
            FallbackEvent::Succeeded {
                attempt: 1,
                failed_attempts: 1,
                ..
            },
        ]
    ));
    let output = stream.collect::<Vec<_>>().await;
    assert!(matches!(
        output.last(),
        Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }))
            if response.output_text().as_deref() == Some("second stream")
    ));
    for candidate in [&primary, &secondary] {
        assert_eq!(candidate.recorded_requests(), [prompt()]);
        assert!(candidate.recorded_calls()[0].is_stream);
    }
}

#[tokio::test]
async fn established_stream_never_fails_over_even_before_the_first_delta() {
    for chunks in [vec![], vec!["private delta fixture"]] {
        let primary = MockLanguageModel::new().with_stream_error(
            chunks.clone(),
            Error::new(ErrorKind::Transport, "primary stream failed"),
        );
        let secondary = MockLanguageModel::new().with_text("unused");
        let (events, observer) = observations();
        let model = FallbackLanguageModel::builder(primary)
            .fallback(secondary.clone())
            .policy(
                FallbackPolicy::default()
                    .fail_over_on_uncertain_failures(true)
                    .allow_partial_failover(true),
            )
            .observer(observer)
            .build()
            .unwrap();

        let stream = model
            .stream(prompt(), CallOptions::default())
            .await
            .unwrap();
        let output = stream.collect::<Vec<_>>().await;
        let deltas = output
            .iter()
            .filter_map(|event| match event {
                LanguageStreamEvent::TextDelta { delta, .. } => Some(delta.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(deltas, chunks);
        assert!(matches!(
            output.last(),
            Some(LanguageStreamEvent::Terminal(StreamTerminal::Failed { error, .. }))
                if error.kind() == ErrorKind::Transport && error.message() == "primary stream failed"
        ));
        assert!(matches!(
            events.lock().unwrap().as_slice(),
            [FallbackEvent::Succeeded { attempt: 0, .. }]
        ));
        assert_eq!(secondary.call_count(), 0);
    }
}

#[tokio::test]
async fn simulated_stream_setup_failure_with_partial_output_does_not_replay() {
    let primary = wrap_language_model(MockLanguageModel::new().with_error(
        Error::new(ErrorKind::Unavailable, "primary failed").with_partial(partial_output()),
    ))
    .layer(SimulateStreamingMiddleware::new());
    let secondary = MockLanguageModel::new().with_text("unused");
    let model = FallbackLanguageModel::builder(primary)
        .fallback(secondary.clone())
        .build()
        .unwrap();
    let error = model
        .stream(prompt(), CallOptions::default())
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Unavailable);
    assert_eq!(error.partial(), Some(&partial_output()));
    assert_eq!(secondary.call_count(), 0);
}

#[tokio::test]
async fn tool_suppression_requires_support_from_every_candidate() {
    for (primary_supports, secondary_supports, expected) in [
        (true, true, true),
        (true, false, false),
        (false, true, false),
        (false, false, false),
    ] {
        let primary = MockLanguageModel::new().with_tool_suppression(primary_supports);
        let secondary = MockLanguageModel::new().with_tool_suppression(secondary_supports);
        let model = FallbackLanguageModel::builder(primary.clone())
            .fallback(secondary.clone())
            .build()
            .unwrap();
        assert_eq!(model.supports_tool_suppression(), expected);
        if !expected {
            for stream in [false, true] {
                let options = CallOptions::default().with_tools_disabled(true);
                assert_eq!(
                    call_error(&model, options, stream).await.kind(),
                    ErrorKind::Unsupported
                );
            }
            assert_eq!(primary.call_count(), 0);
            assert_eq!(secondary.call_count(), 0);
        }
    }
}

#[derive(Serialize)]
struct OpenAiFixtureOptions {
    mode: &'static str,
}

impl TypedProviderOptions for OpenAiFixtureOptions {
    const NAMESPACE: &'static str = "openai";
    const MODEL_FAMILY: ModelFamily = ModelFamily::Language;
}

#[derive(Serialize)]
struct AnthropicFixtureOptions {
    limit: u32,
}

impl TypedProviderOptions for AnthropicFixtureOptions {
    const NAMESPACE: &'static str = "anthropic";
    const MODEL_FAMILY: ModelFamily = ModelFamily::Language;
}

fn text_response(text: &str) -> LanguageResponse {
    LanguageResponse::completed(
        vec![ContentPart::text(text)],
        LanguageCompletionReason::Stop,
        Usage::default(),
    )
    .unwrap()
}

fn selecting_options(
    model: MockLanguageModel,
    handler: impl Fn(ProviderOptionSelection<'_>) -> Result<LanguageResponse, Error>
    + Send
    + Sync
    + 'static,
) -> MockLanguageModel {
    let identity = model.clone();
    model.with_handler(move |_, options| {
        let selection = options.provider_options_for(&identity).map_err(|source| {
            Error::invalid_input("options did not match candidate").with_source(source)
        })?;
        handler(selection)
    })
}

#[tokio::test]
async fn cross_provider_options_are_strict_by_default_and_stripped_only_on_opt_in() {
    let primary = selecting_options(
        MockLanguageModel::new().with_provider_id("openai"),
        |selected| {
            let mut typed = selected.typed();
            assert_eq!(typed.next().unwrap().value()["mode"], "primary-only");
            assert!(typed.next().is_none());
            assert_eq!(
                selected.raw_override().unwrap().value()["primary_raw"],
                true
            );
            Err(Error::new(ErrorKind::RateLimited, "primary rate limited"))
        },
    );
    let secondary = selecting_options(
        MockLanguageModel::new().with_provider_id("anthropic"),
        |selected| {
            let mut typed = selected.typed();
            assert_eq!(typed.next().unwrap().value()["limit"], 42);
            assert!(typed.next().is_none());
            assert!(selected.raw_override().is_none());
            Ok(text_response("second"))
        },
    );
    let options = CallOptions::default()
        .with_provider_options_for(
            &primary,
            &OpenAiFixtureOptions {
                mode: "primary-only",
            },
        )
        .unwrap()
        .with_raw_provider_options_for(&primary, json!({"primary_raw": true}))
        .unwrap()
        .with_optional_provider_options_for(&secondary, &AnthropicFixtureOptions { limit: 42 })
        .unwrap();
    let builder = FallbackLanguageModel::builder(primary).fallback(secondary);
    let model = builder.clone().build().unwrap();
    let error = model.generate(prompt(), options.clone()).await.unwrap_err();
    let source = error.sensitive_source().unwrap().expose();
    assert!(matches!(
        source.downcast_ref::<ProviderOptionError>(),
        Some(ProviderOptionError::NamespaceMismatch { expected, actual })
            if expected == "anthropic" && actual == "openai"
    ));

    let model = builder
        .policy(FallbackPolicy::default().strip_mismatched_provider_options(true))
        .build()
        .unwrap();
    let output = model
        .stream(prompt(), options)
        .await
        .unwrap()
        .collect::<Vec<_>>()
        .await;
    assert!(matches!(
        output.last(),
        Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }))
            if response.output_text().as_deref() == Some("second")
    ));
}

#[tokio::test]
async fn nested_fallback_strips_required_options_against_each_leaf() {
    for streaming in [false, true] {
        let first = selecting_options(
            MockLanguageModel::new().with_provider_id("openai"),
            |selected| {
                assert_eq!(selected.typed().next().unwrap().value()["mode"], "keep");
                Err(Error::new(ErrorKind::Unavailable, "primary unavailable"))
            },
        );
        let different = selecting_options(
            MockLanguageModel::new().with_provider_id("anthropic"),
            |selected| {
                assert!(selected.typed().next().is_none());
                Err(Error::new(
                    ErrorKind::Unavailable,
                    "nested primary unavailable",
                ))
            },
        );
        let final_candidate = selecting_options(first.clone(), |selected| {
            assert_eq!(selected.typed().next().unwrap().value()["mode"], "keep");
            Ok(text_response("preserved"))
        });
        let options = CallOptions::default()
            .with_provider_options_for(&first, &OpenAiFixtureOptions { mode: "keep" })
            .unwrap();
        let nested = FallbackLanguageModel::builder(different)
            .fallback(final_candidate)
            .build()
            .unwrap();
        let model = FallbackLanguageModel::builder(first)
            .fallback(wrap_language_model(nested))
            .policy(FallbackPolicy::default().strip_mismatched_provider_options(true))
            .build()
            .unwrap();
        if streaming {
            let terminal = model
                .stream(prompt(), options)
                .await
                .unwrap()
                .fold(None, |_, event| async { Some(event) })
                .await;
            assert!(matches!(
                terminal,
                Some(LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }))
                    if response.output_text().as_deref() == Some("preserved")
            ));
        } else {
            let response = model.generate(prompt(), options).await.unwrap();
            assert_eq!(response.output_text().as_deref(), Some("preserved"));
        }
    }
}

#[test]
fn out_of_range_option_preparation_cannot_panic_in_observer() {
    let first = MockLanguageModel::new().with_provider_id("openai");
    let different = MockLanguageModel::new().with_provider_id("anthropic");
    let (events, observer) = observations();
    let model = FallbackLanguageModel::builder(first.clone())
        .observer(observer)
        .build()
        .unwrap();
    let options = CallOptions::default()
        .with_provider_options_for(&first, &OpenAiFixtureOptions { mode: "first" })
        .unwrap();
    let error = model
        .options_for_candidate(usize::MAX, &different, options)
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidInput);
    assert!(events.lock().unwrap().is_empty());
}

#[tokio::test]
async fn required_provider_options_are_checked_even_when_candidates_ignore_them() {
    for stream in [false, true] {
        let primary = MockLanguageModel::new()
            .with_provider_id("openai")
            .with_handler(|_, _| Err(Error::new(ErrorKind::Unavailable, "first failed")));
        let secondary = MockLanguageModel::new()
            .with_provider_id("anthropic")
            .with_handler(|_, _| Ok(text_response("second")));
        let (events, observer) = observations();
        let builder = FallbackLanguageModel::builder(primary.clone())
            .fallback(secondary.clone())
            .observer(observer);

        let options = CallOptions::default()
            .with_provider_options_for(&secondary, &AnthropicFixtureOptions { limit: 42 })
            .unwrap();
        let model = builder
            .clone()
            .policy(FallbackPolicy::default().strip_mismatched_provider_options(true))
            .build()
            .unwrap();
        let error = call_error(&model, options, stream).await;
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
        assert_eq!(primary.call_count(), 0);
        assert_eq!(secondary.call_count(), 0);
        assert!(events.lock().unwrap().is_empty());

        let options = CallOptions::default()
            .with_provider_options_for(&primary, &OpenAiFixtureOptions { mode: "first" })
            .unwrap();
        let model = builder.build().unwrap();
        let error = call_error(&model, options, stream).await;
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
        let source = error.sensitive_source().unwrap().expose();
        assert!(matches!(
            source.downcast_ref::<ProviderOptionError>(),
            Some(ProviderOptionError::NamespaceMismatch { expected, actual })
                if expected == "anthropic" && actual == "openai"
        ));
        assert_eq!(primary.call_count(), 1);
        assert_eq!(secondary.call_count(), 0);
        assert!(matches!(
            events.lock().unwrap().as_slice(),
            [
                FallbackEvent::AttemptFailed { attempt: 0, .. },
                FallbackEvent::Exhausted { attempts: 1, last_provider, last_error_kind: ErrorKind::InvalidInput, .. }
            ] if last_provider == primary.provider_id()
        ));
    }
}

#[tokio::test]
async fn optional_provider_options_select_each_target_without_stripping() {
    let primary = selecting_options(
        MockLanguageModel::new().with_provider_id("openai"),
        |selected| {
            assert_eq!(selected.typed().next().unwrap().value()["mode"], "first");
            Err(Error::new(ErrorKind::Unavailable, "first failed"))
        },
    );
    let secondary = selecting_options(
        MockLanguageModel::new().with_provider_id("anthropic"),
        |selected| {
            assert_eq!(selected.typed().next().unwrap().value()["limit"], 42);
            Ok(text_response("second"))
        },
    );
    let options = CallOptions::default()
        .with_optional_provider_options_for(&primary, &OpenAiFixtureOptions { mode: "first" })
        .unwrap()
        .with_optional_provider_options_for(&secondary, &AnthropicFixtureOptions { limit: 42 })
        .unwrap();
    let model = FallbackLanguageModel::builder(primary)
        .fallback(secondary)
        .build()
        .unwrap();
    assert_eq!(
        model
            .generate(prompt(), options)
            .await
            .unwrap()
            .output_text()
            .as_deref(),
        Some("second")
    );
}

#[tokio::test]
async fn option_stripping_uses_configured_instance_not_just_provider_name() {
    let primary = MockLanguageModel::new()
        .with_provider_id("openai")
        .with_model_id("first")
        .with_handler(|_, _| Err(Error::new(ErrorKind::Unavailable, "first failed")));
    for same_instance in [true, false] {
        let mut alternate = MockLanguageModel::new()
            .with_provider_id("openai")
            .with_model_id("second");
        if same_instance {
            alternate = alternate.with_descriptor(ModelDescriptor::from_scope(
                primary.descriptor().scope().clone(),
                ModelId::new("second").unwrap(),
                ModelFamily::Language,
                primary.descriptor().instance_id().clone(),
            ));
        }
        let alternate = selecting_options(alternate, move |selected| {
            assert_eq!(selected.typed().len(), usize::from(same_instance));
            if let Some(options) = selected.typed().next() {
                assert_eq!(options.value()["mode"], "instance-bound");
            }
            Ok(text_response("second"))
        });
        let options = CallOptions::default()
            .with_provider_options_for(
                &primary,
                &OpenAiFixtureOptions {
                    mode: "instance-bound",
                },
            )
            .unwrap();
        let model = FallbackLanguageModel::builder(primary.clone())
            .fallback(alternate)
            .policy(FallbackPolicy::default().strip_mismatched_provider_options(true))
            .build()
            .unwrap();
        assert_eq!(
            model
                .generate(prompt(), options)
                .await
                .unwrap()
                .output_text()
                .as_deref(),
            Some("second")
        );
    }
}

#[tokio::test]
async fn debug_and_observations_expose_only_fallback_metadata() {
    let descriptor = ModelDescriptor::new(
        ProviderId::new("openai").unwrap(),
        ModelId::new("first").unwrap(),
        ModelFamily::Language,
    )
    .with_platform(PlatformId::new("nonpublic-scope-marker").unwrap());
    let primary = MockLanguageModel::new()
        .with_descriptor(descriptor)
        .with_error(
            Error::new(ErrorKind::Transport, "private diagnostic fixture")
                .with_partial(partial_output())
                .with_source(std::io::Error::other("private error source fixture")),
        );
    let (events, observer) = observations();
    let builder = FallbackLanguageModel::builder(primary)
        .fallback(MockLanguageModel::new().with_text("private answer fixture"))
        .policy(
            FallbackPolicy::default()
                .fail_over_on_uncertain_failures(true)
                .allow_partial_failover(true),
        )
        .observer(observer);
    let builder_debug = format!("{builder:?}");
    let model = builder.build().unwrap();
    model
        .generate(prompt(), CallOptions::default())
        .await
        .unwrap();
    let debug = format!("{builder_debug} {model:?} {:?}", *events.lock().unwrap());
    for exposed in ["candidate_count: 2", "openai", "first", "Transport"] {
        assert!(debug.contains(exposed));
    }
    for redacted in [
        "nonpublic-scope-marker",
        "private prompt fixture",
        "private answer fixture",
        "private diagnostic fixture",
        "private partial fixture",
        "private error source fixture",
    ] {
        assert!(!debug.contains(redacted));
    }
}

#[test]
fn both_constructors_validate_and_bound_candidates() {
    let maximum = MAX_FALLBACK_CANDIDATES;
    assert_eq!(
        FallbackLanguageModel::new([]).unwrap_err(),
        FallbackConfigError::EmptyCandidates
    );
    let shared: Arc<dyn LanguageModel> = Arc::new(MockLanguageModel::new());
    let model =
        FallbackLanguageModel::new(std::iter::repeat_n(Arc::clone(&shared), maximum)).unwrap();
    assert_eq!(model.candidates().len(), maximum);
    assert!(Arc::ptr_eq(&model.candidates()[0], &shared));
    assert!(std::ptr::eq(model.candidates(), model.clone().candidates()));

    assert_eq!(
        FallbackLanguageModel::new(std::iter::repeat_n(Arc::clone(&shared), maximum + 2))
            .unwrap_err(),
        FallbackConfigError::TooManyCandidates {
            count: maximum + 2,
            maximum
        }
    );
    let builder = (0..maximum - 1).fold(
        FallbackLanguageModel::builder(MockLanguageModel::new()),
        |builder, _| builder.fallback_shared(Arc::clone(&shared)),
    );
    assert_eq!(builder.clone().build().unwrap().candidates().len(), maximum);
    assert_eq!(
        builder.fallback_shared(shared).build().unwrap_err(),
        FallbackConfigError::TooManyCandidates {
            count: maximum + 1,
            maximum
        }
    );
}

#[test]
fn oversized_iterator_is_not_drained_to_count_candidates() {
    let maximum = MAX_FALLBACK_CANDIDATES;
    let shared: Arc<dyn LanguageModel> = Arc::new(MockLanguageModel::new());
    let mut consumed = 0;
    let candidates = std::iter::from_fn(|| {
        consumed += 1;
        assert!(consumed <= maximum + 1);
        Some(Arc::clone(&shared))
    });
    let error = FallbackLanguageModel::new(candidates).unwrap_err();
    assert_eq!(consumed, maximum + 1);
    assert_eq!(
        error,
        FallbackConfigError::TooManyCandidates {
            count: maximum + 1,
            maximum
        }
    );
}

#[tokio::test]
async fn outer_cache_cannot_store_fallback_responses_under_the_primary_identity() {
    let primary = MockLanguageModel::new()
        .with_error(Error::new(ErrorKind::Unavailable, "first failed"))
        .with_text("first");
    let secondary = MockLanguageModel::new().with_text("second");
    let model = FallbackLanguageModel::builder(primary.clone())
        .fallback(secondary.clone())
        .build()
        .unwrap();
    let wrapped = wrap_language_model(model).layer(CacheMiddleware::in_memory(2));
    for expected in ["second", "first"] {
        let response = wrapped
            .generate(prompt(), CallOptions::default())
            .await
            .unwrap();
        assert_eq!(response.output_text().as_deref(), Some(expected));
    }
    assert_eq!(primary.call_count(), 2);
    assert_eq!(secondary.call_count(), 1);
}

#[tokio::test]
async fn content_transform_middlewares_preserve_fallback_execution_identity() {
    use siumai_core::{
        ExtractJsonMiddleware, ExtractReasoningMiddleware, LanguageStreamEvent,
        SimulateStreamingMiddleware, StreamTerminal,
    };

    let primary_route = RouteId::new("route-primary").unwrap();
    let backup_route = RouteId::new("route-backup").unwrap();

    let make_fallback = |text: &str| {
        let primary = RoutedMock {
            inner: MockLanguageModel::new()
                .with_provider_id("primary")
                .with_model_id("primary-model")
                .with_error(Error::new(ErrorKind::Unavailable, "primary down")),
            route: primary_route.clone(),
        };
        let backup = RoutedMock {
            inner: MockLanguageModel::new()
                .with_provider_id("backup")
                .with_model_id("backup-model")
                .with_text(text)
                .with_text(text),
            route: backup_route.clone(),
        };
        let expected_descriptor = backup.descriptor().clone();
        let fallback = FallbackLanguageModel::builder(primary)
            .fallback(backup)
            .build()
            .unwrap();
        (fallback, expected_descriptor)
    };

    // ExtractJsonMiddleware (sync + stream)
    let (fb, backup_desc) = make_fallback("```json\n{\"ok\":true}\n```");
    let wrapped = wrap_language_model(fb).layer(ExtractJsonMiddleware::new());
    let sync_resp = wrapped
        .generate(prompt(), CallOptions::default())
        .await
        .unwrap();
    assert_eq!(sync_resp.output_text().as_deref(), Some("{\"ok\":true}"));
    assert_eq!(sync_resp.executed_descriptor(), Some(&backup_desc));
    assert_eq!(sync_resp.executed_route(), Some(&backup_route));

    let (fb, backup_desc) = make_fallback("```json\n{\"ok\":true}\n```");
    let wrapped = wrap_language_model(fb).layer(ExtractJsonMiddleware::new());
    let mut stream = wrapped
        .stream(prompt(), CallOptions::default())
        .await
        .unwrap();
    assert_eq!(stream.executed_descriptor(), Some(&backup_desc));
    assert_eq!(stream.executed_route(), Some(&backup_route));
    let mut terminal_resp = None;
    while let Some(event) = stream.next().await {
        if let LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }) = event {
            terminal_resp = Some(*response);
        }
    }
    let terminal_resp = terminal_resp.unwrap();
    assert_eq!(terminal_resp.executed_descriptor(), Some(&backup_desc));
    assert_eq!(terminal_resp.executed_route(), Some(&backup_route));

    // ExtractReasoningMiddleware (sync + stream)
    let (fb, backup_desc) = make_fallback("<think>plan</think>answer");
    let wrapped = wrap_language_model(fb).layer(ExtractReasoningMiddleware::think());
    let sync_resp = wrapped
        .generate(prompt(), CallOptions::default())
        .await
        .unwrap();
    assert_eq!(sync_resp.output_text().as_deref(), Some("answer"));
    assert_eq!(sync_resp.executed_descriptor(), Some(&backup_desc));
    assert_eq!(sync_resp.executed_route(), Some(&backup_route));

    let (fb, backup_desc) = make_fallback("<think>plan</think>answer");
    let wrapped = wrap_language_model(fb).layer(ExtractReasoningMiddleware::think());
    let mut stream = wrapped
        .stream(prompt(), CallOptions::default())
        .await
        .unwrap();
    assert_eq!(stream.executed_descriptor(), Some(&backup_desc));
    assert_eq!(stream.executed_route(), Some(&backup_route));
    let mut terminal_resp = None;
    while let Some(event) = stream.next().await {
        if let LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }) = event {
            terminal_resp = Some(*response);
        }
    }
    let terminal_resp = terminal_resp.unwrap();
    assert_eq!(terminal_resp.executed_descriptor(), Some(&backup_desc));
    assert_eq!(terminal_resp.executed_route(), Some(&backup_route));

    // SimulateStreamingMiddleware (stream)
    let (fb, backup_desc) = make_fallback("simulated");
    let wrapped = wrap_language_model(fb).layer(SimulateStreamingMiddleware::new());
    let stream = wrapped
        .stream(prompt(), CallOptions::default())
        .await
        .unwrap();
    assert_eq!(stream.executed_descriptor(), Some(&backup_desc));
    assert_eq!(stream.executed_route(), Some(&backup_route));
}

#[tokio::test]
async fn nested_fallback_does_not_graft_outer_route_onto_unrouted_inner_candidate() {
    let route_a = RouteId::new("route-a").unwrap();
    let routed_a = RoutedMock {
        inner: MockLanguageModel::new()
            .with_provider_id("provider-a")
            .with_model_id("model-a")
            .with_error(Error::new(ErrorKind::Unavailable, "a down"))
            .with_error(Error::new(ErrorKind::Unavailable, "a down")),
        route: route_a,
    };
    let direct_b = MockLanguageModel::new()
        .with_provider_id("provider-b")
        .with_model_id("model-b")
        .with_text("from-direct-b")
        .with_text("from-direct-b");
    let direct_b_desc = direct_b.descriptor().clone();
    let inner = FallbackLanguageModel::builder(routed_a)
        .fallback(direct_b)
        .build()
        .unwrap();
    let outer_fallback = MockLanguageModel::new()
        .with_provider_id("provider-c")
        .with_model_id("model-c")
        .with_text("unused");
    let outer = FallbackLanguageModel::builder(inner)
        .fallback(outer_fallback)
        .build()
        .unwrap();

    let resp = outer
        .generate(prompt(), CallOptions::default())
        .await
        .unwrap();
    assert_eq!(resp.output_text().as_deref(), Some("from-direct-b"));
    assert_eq!(resp.executed_descriptor(), Some(&direct_b_desc));
    assert_eq!(resp.executed_route(), None);

    let stream = outer
        .stream(prompt(), CallOptions::default())
        .await
        .unwrap();
    assert_eq!(stream.executed_descriptor(), Some(&direct_b_desc));
    assert_eq!(stream.executed_route(), None);
}

struct RoutedMock {
    inner: MockLanguageModel,
    route: RouteId,
}

impl Model for RoutedMock {
    fn descriptor(&self) -> &ModelDescriptor {
        self.inner.descriptor()
    }

    fn route_id(&self) -> Option<&RouteId> {
        Some(&self.route)
    }
}

#[async_trait::async_trait]
impl LanguageModel for RoutedMock {
    async fn generate(
        &self,
        request: LanguageRequest,
        options: CallOptions,
    ) -> Result<LanguageResponse, Error> {
        self.inner.generate(request, options).await
    }

    async fn stream(
        &self,
        request: LanguageRequest,
        options: CallOptions,
    ) -> Result<siumai_core::LanguageStream, Error> {
        self.inner.stream(request, options).await
    }
}
