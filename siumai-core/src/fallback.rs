//! Ordered failover for caller-configured language models.

use std::fmt;
use std::sync::Arc;
use std::time::Instant;

use async_trait::async_trait;
use futures::future::{BoxFuture, pending};
use futures::{FutureExt, pin_mut, select_biased};
use futures_timer::Delay;

use crate::error::{Error, ErrorKind, StreamProbeFailure};
use crate::language::{LanguageRequest, LanguageResponse};
use crate::model::{LanguageModel, Model, ModelDescriptor, StructuredOutputSchemaRules};
use crate::options::{CallOptions, Cancellation};
use crate::provider::{ModelId, ProviderId, RouteId};
use crate::stream::LanguageStream;

/// The maximum number of candidates in one fallback chain, including the primary.
pub const MAX_FALLBACK_CANDIDATES: usize = 16;

/// Invalid fallback candidate configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum FallbackConfigError {
    /// No candidate models were supplied.
    #[error("a fallback language model requires at least one candidate")]
    EmptyCandidates,
    /// Candidate count exceeded [`MAX_FALLBACK_CANDIDATES`].
    #[error("fallback candidate count {count} exceeds the maximum of {maximum}")]
    TooManyCandidates {
        /// The supplied count, or a lower bound for an iterator of unknown length.
        count: usize,
        /// Maximum permitted candidate count.
        maximum: usize,
    },
}

type ErrorPredicate = dyn Fn(&Error) -> bool + Send + Sync;

/// Decide whether a failed call may advance to the next configured model.
///
/// By default, only rate limits and unavailability are eligible. Cancellation
/// always stops failover. Use [`Self::fail_over_on_uncertain_failures`] to opt in
/// when the call can safely be repeated after uncertain submission.
#[derive(Clone, Default)]
pub struct FallbackPolicy {
    fail_over_on_auth_errors: bool,
    fail_over_on_unsupported: bool,
    fail_over_on_uncertain_failures: bool,
    fail_over_on_pre_output_stream_errors: bool,
    allow_partial_failover: bool,
    strip_mismatched_provider_options: bool,
    predicate: Option<Arc<ErrorPredicate>>,
}

impl FallbackPolicy {
    /// Allow failover on authentication and authorization errors.
    pub fn fail_over_on_auth_errors(mut self, enabled: bool) -> Self {
        self.fail_over_on_auth_errors = enabled;
        self
    }

    /// Allow failover on unsupported requests.
    pub fn fail_over_on_unsupported(mut self, enabled: bool) -> Self {
        self.fail_over_on_unsupported = enabled;
        self
    }

    /// Allow failover on timeout, transport, and provider errors. Defaults to `false`.
    ///
    /// Enable this only when repeating the call is safe. The provider may have
    /// accepted or billed the request, or started hosted tools, before the failure.
    pub fn fail_over_on_uncertain_failures(mut self, enabled: bool) -> Self {
        self.fail_over_on_uncertain_failures = enabled;
        self
    }

    /// Allow failover on an established stream's failure before output. Defaults to `false`.
    ///
    /// Enable this only when the request is safe to repeat across candidates. A stream can
    /// report an early overload or rate limit after its start notification; the absence of
    /// visible output does not prove that a provider has not started work or billed the call.
    ///
    /// The probe can skip one initial `Started` event. The first event after that optional
    /// preamble commits the stream (including a second `Started` or any usage), except a failed
    /// terminal with no partial output in either the terminal or the error. Such a failure uses
    /// the normal failover rules: `RateLimited` and `Unavailable` are eligible by default;
    /// `Timeout`, `Transport`, and `Provider` require
    /// [`Self::fail_over_on_uncertain_failures`] or a custom predicate.
    /// Neither a custom predicate nor [`Self::allow_partial_failover`] can permit replay of
    /// a cancelled attempt, an interrupted probe, or a stream failure with partial output.
    /// Standalone [`FallbackLanguageModel`] probes with a deadline use the `futures-timer`
    /// shared background timer thread.
    pub fn fail_over_on_pre_output_stream_errors(mut self, enabled: bool) -> Self {
        self.fail_over_on_pre_output_stream_errors = enabled;
        self
    }

    /// Whether a stream is probed for failures before it commits output.
    pub fn pre_output_stream_failover_enabled(&self) -> bool {
        self.fail_over_on_pre_output_stream_errors
    }

    /// Allow another attempt despite partial output on a failed generation or
    /// stream setup. This can repeat work. It never allows failover on partial output
    /// reported by an established stream.
    pub fn allow_partial_failover(mut self, enabled: bool) -> Self {
        self.allow_partial_failover = enabled;
        self
    }

    /// Replace the built-in error-kind rules and their opt-in toggles. The
    /// cancellation and partial-output guards still apply.
    pub fn with_error_predicate(
        mut self,
        predicate: Arc<dyn Fn(&Error) -> bool + Send + Sync>,
    ) -> Self {
        self.predicate = Some(predicate);
        self
    }

    /// Drop nonmatching required provider options on fallback attempts only.
    ///
    /// By default, required options retain their fail-closed behavior. To
    /// configure alternatives without relaxing required options, use
    /// [`CallOptions::with_optional_provider_options_for`] for each candidate
    /// whose options may be ignored on other targets.
    ///
    /// Opting in does not retarget options. Matching entries, including when
    /// only the model ID changes within the same configured instance and
    /// scope, and optional entries retain the usual selection semantics.
    pub fn strip_mismatched_provider_options(mut self, enabled: bool) -> Self {
        self.strip_mismatched_provider_options = enabled;
        self
    }

    fn allows_failover(&self, error: &Error) -> bool {
        let has_partial = error.partial().is_some();
        if error.kind() == ErrorKind::Cancelled
            || error.stream_probe_failure() == Some(StreamProbeFailure::Interrupted)
            || (error.is_pre_output_stream_failure()
                && (has_partial || !self.pre_output_stream_failover_enabled()))
            || (has_partial && !self.allow_partial_failover)
        {
            return false;
        }
        if let Some(predicate) = &self.predicate {
            return predicate(error);
        }
        match error.kind() {
            ErrorKind::RateLimited | ErrorKind::Unavailable => true,
            ErrorKind::Timeout | ErrorKind::Transport | ErrorKind::Provider => {
                self.fail_over_on_uncertain_failures
            }
            ErrorKind::Authentication | ErrorKind::Authorization => self.fail_over_on_auth_errors,
            ErrorKind::Unsupported => self.fail_over_on_unsupported,
            _ => false,
        }
    }
}

impl fmt::Debug for FallbackPolicy {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("FallbackPolicy")
            .field("fail_over_on_auth_errors", &self.fail_over_on_auth_errors)
            .field("fail_over_on_unsupported", &self.fail_over_on_unsupported)
            .field(
                "fail_over_on_uncertain_failures",
                &self.fail_over_on_uncertain_failures,
            )
            .field(
                "fail_over_on_pre_output_stream_errors",
                &self.fail_over_on_pre_output_stream_errors,
            )
            .field("allow_partial_failover", &self.allow_partial_failover)
            .field(
                "strip_mismatched_provider_options",
                &self.strip_mismatched_provider_options,
            )
            .field("custom_predicate", &self.predicate.is_some())
            .finish()
    }
}

/// A fallback notification containing only candidate IDs, counts, and error kinds.
///
/// Indices are zero-based. For streams, these events describe setup and,
/// when enabled, probing before the stream is returned to the caller.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum FallbackEvent {
    /// The policy allows the next candidate, subject to cancellation and deadline checks.
    AttemptFailed {
        attempt: usize,
        total_candidates: usize,
        provider: ProviderId,
        model: ModelId,
        next_provider: ProviderId,
        next_model: ModelId,
        error_kind: ErrorKind,
    },
    /// A response or committed stream was returned by a candidate. A committed
    /// stream can still end in failure and does not emit another fallback event.
    Succeeded {
        attempt: usize,
        total_candidates: usize,
        provider: ProviderId,
        model: ModelId,
        failed_attempts: usize,
    },
    /// The call ended unsuccessfully. The IDs refer to the last attempted
    /// candidate, and the error kind describes the error returned to the caller.
    Exhausted {
        attempts: usize,
        total_candidates: usize,
        last_provider: ProviderId,
        last_model: ModelId,
        last_error_kind: ErrorKind,
    },
}

/// A synchronous callback invoked inline for fallback decisions.
pub type FallbackObserver = Arc<dyn Fn(&FallbackEvent) + Send + Sync>;

/// A language model that tries caller-supplied candidates in order.
///
/// Use only candidates that may receive the same request. Provider-native
/// request state is not translated and remains subject to candidate validation.
/// A relative timeout is resolved once for the whole call. By default a stream is
/// committed as soon as a candidate establishes it. With
/// [`FallbackPolicy::fail_over_on_pre_output_stream_errors`], eligible early failures
/// are instead handled during establishment, without exposing the failed attempt's
/// start event. An ineligible or last-candidate failure detected by the probe is
/// returned as an outer error and reported as [`FallbackEvent::Exhausted`]. Failures
/// with partial output remain on the established stream. Once the stream is returned
/// to the caller, no other candidate is attempted. If cancellation or the deadline
/// prevents failover, the error retains the previous failure and any partial output.
/// Required provider options are validated against each candidate before it is
/// called. A tool-free call requires tool suppression support from every candidate.
///
/// The descriptor and route identify the primary, not the responding model.
/// The built-in cache bypasses multi-candidate chains because its key would
/// otherwise attribute fallback responses to the primary. Wrap individual
/// candidates in cache middleware for per-candidate caching.
///
/// ```
/// use siumai_core::{CallOptions, Error, ErrorKind, FallbackLanguageModel, LanguageModel,
///     LanguageRequest, Message};
/// use siumai_core::testing::MockLanguageModel;
///
/// # async fn example() -> Result<(), Box<dyn std::error::Error>> {
/// let primary = MockLanguageModel::new()
///     .with_error(Error::new(ErrorKind::Unavailable, "primary unavailable"));
/// let secondary = MockLanguageModel::new().with_text("ready");
/// let model = FallbackLanguageModel::builder(primary).fallback(secondary).build()?;
/// let request = LanguageRequest::new(vec![Message::user("status")]);
/// let response = model.generate(request, CallOptions::default()).await?;
/// assert_eq!(response.output_text().as_deref(), Some("ready"));
/// # Ok(())
/// # }
/// ```
#[derive(Clone)]
pub struct FallbackLanguageModel {
    candidates: Arc<[Arc<dyn LanguageModel>]>,
    policy: FallbackPolicy,
    observer: Option<FallbackObserver>,
}

impl FallbackLanguageModel {
    /// Configure an ordered list of shared candidates with the default policy.
    pub fn new(
        models: impl IntoIterator<Item = Arc<dyn LanguageModel>>,
    ) -> Result<Self, FallbackConfigError> {
        let models = models.into_iter();
        let minimum = models.size_hint().0;
        let candidates: Vec<_> = models.take(MAX_FALLBACK_CANDIDATES + 1).collect();
        FallbackLanguageModelBuilder {
            candidate_count: candidates.len().max(minimum),
            candidates,
            policy: FallbackPolicy::default(),
            observer: None,
        }
        .build()
    }

    /// Start an ordered chain with a primary model.
    pub fn builder(primary: impl LanguageModel + 'static) -> FallbackLanguageModelBuilder {
        FallbackLanguageModelBuilder {
            candidates: vec![Arc::new(primary)],
            candidate_count: 1,
            policy: FallbackPolicy::default(),
            observer: None,
        }
    }

    /// Borrow the ordered candidates, starting with the primary.
    pub fn candidates(&self) -> &[Arc<dyn LanguageModel>] {
        &self.candidates
    }

    /// Borrow the configured failover policy.
    pub fn policy(&self) -> &FallbackPolicy {
        &self.policy
    }

    /// Borrow the optional fallback observer.
    pub fn observer(&self) -> Option<&FallbackObserver> {
        self.observer.as_ref()
    }

    /// Decide whether a failed candidate call may advance to the next candidate.
    pub fn allows_failover(&self, error: &Error) -> bool {
        self.policy.allows_failover(error)
    }

    /// Prepare candidate-scoped call options (including optional mismatched
    /// provider-option stripping on fallback attempts).
    pub fn options_for_candidate(
        &self,
        attempt: usize,
        candidate: &dyn LanguageModel,
        options: CallOptions,
    ) -> Result<CallOptions, Error> {
        self.options_for_attempt(attempt, candidate, options)
    }

    fn options_for_attempt(
        &self,
        attempt: usize,
        candidate: &dyn LanguageModel,
        mut options: CallOptions,
    ) -> Result<CallOptions, Error> {
        let strip_mismatched = options.strip_mismatched_fallback_options
            || (attempt > 0 && self.policy.strip_mismatched_provider_options);
        if candidate.fallback_plan().is_some() {
            options.strip_mismatched_fallback_options = strip_mismatched;
            return Ok(options);
        }
        options.strip_mismatched_fallback_options = false;
        if strip_mismatched {
            options = options.without_mismatched_required_provider_options(candidate);
        }
        options.provider_options_for(candidate).map_err(|source| {
            let error = Error::invalid_input("invalid provider options for fallback candidate")
                .with_source(source);
            self.observe_exhausted(attempt, error.kind());
            error
        })?;
        Ok(options)
    }

    fn observe(&self, event: impl FnOnce() -> FallbackEvent) {
        if let Some(observer) = &self.observer {
            observer(&event());
        }
    }

    fn observe_exhausted(&self, attempts: usize, last_error_kind: ErrorKind) {
        if let Some(last) = attempts
            .checked_sub(1)
            .and_then(|index| self.candidates.get(index))
        {
            self.observe(|| FallbackEvent::Exhausted {
                attempts,
                total_candidates: self.candidates.len(),
                last_provider: last.provider_id().clone(),
                last_model: last.model_id().clone(),
                last_error_kind,
            });
        }
    }

    async fn call<'model, Output>(
        &'model self,
        request: LanguageRequest,
        options: CallOptions,
        invoke: impl Fn(
            &'model dyn LanguageModel,
            LanguageRequest,
            CallOptions,
        ) -> BoxFuture<'model, Result<Output, Error>>,
        stamp: impl Fn(&'model dyn LanguageModel, Output) -> Output,
    ) -> Result<Output, Error> {
        let options = options.resolve_deadline().map_err(Error::from)?;
        ensure_active(&options)?;
        if options.tools_disabled() && !self.supports_tool_suppression() {
            return Err(Error::unsupported(
                "fallback candidates must all support tool suppression",
            ));
        }
        let total_candidates = self.candidates.len();
        let mut attempt = 0;
        let (candidate, result) = loop {
            let candidate = self.candidates[attempt].as_ref();
            let Some(next) = self.candidates.get(attempt + 1) else {
                let options = self.options_for_attempt(attempt, candidate, options)?;
                break (candidate, invoke(candidate, request, options).await);
            };
            let attempt_options = self.options_for_attempt(attempt, candidate, options.clone())?;
            let result = invoke(candidate, request.clone(), attempt_options).await;
            let Err(failed) = result else {
                break (candidate, result);
            };
            if !self.allows_failover(&failed) {
                break (candidate, Err(failed));
            }
            self.observe(|| FallbackEvent::AttemptFailed {
                attempt,
                total_candidates,
                provider: candidate.provider_id().clone(),
                model: candidate.model_id().clone(),
                next_provider: next.provider_id().clone(),
                next_model: next.model_id().clone(),
                error_kind: failed.kind(),
            });
            if let Err(interruption) = ensure_active(&options) {
                break (candidate, Err(failover_interrupted(interruption, failed)));
            }
            attempt += 1;
        };

        match result {
            Ok(output) => {
                self.observe(|| FallbackEvent::Succeeded {
                    attempt,
                    total_candidates,
                    provider: candidate.provider_id().clone(),
                    model: candidate.model_id().clone(),
                    failed_attempts: attempt,
                });
                Ok(stamp(candidate, output))
            }
            Err(error) => {
                self.observe_exhausted(attempt + 1, error.kind());
                Err(error)
            }
        }
    }
}

/// Borrowed view of an ordered fallback chain exposed through [`LanguageModel::fallback_plan`].
///
/// Allows runtime engines to prepare per-candidate history projection and
/// structured-output schema lowering right before each candidate attempt without
/// downcasting or losing policy/observer semantics.
#[derive(Clone, Copy)]
pub struct FallbackPlan<'a> {
    candidates: &'a [Arc<dyn LanguageModel>],
    policy: &'a FallbackPolicy,
    observer: Option<&'a FallbackObserver>,
}

impl<'a> FallbackPlan<'a> {
    /// Construct a borrowed fallback plan from candidates, policy, and an optional observer.
    pub fn new(
        candidates: &'a [Arc<dyn LanguageModel>],
        policy: &'a FallbackPolicy,
        observer: Option<&'a FallbackObserver>,
    ) -> Self {
        Self {
            candidates,
            policy,
            observer,
        }
    }

    /// Borrow the ordered slice of fallback candidate models.
    pub fn candidates(&self) -> &'a [Arc<dyn LanguageModel>] {
        self.candidates
    }

    /// Borrow the governing failover policy.
    pub fn policy(&self) -> &'a FallbackPolicy {
        self.policy
    }

    /// Borrow the optional fallback observer callback.
    pub fn observer(&self) -> Option<&'a FallbackObserver> {
        self.observer
    }

    /// Return whether the policy allows advancing to the next candidate after `error`.
    pub fn allows_failover(&self, error: &Error) -> bool {
        self.policy.allows_failover(error)
    }

    /// Whether to probe established streams for pre-output failures before committing them.
    pub fn fail_over_on_pre_output_stream_errors(&self) -> bool {
        self.policy.pre_output_stream_failover_enabled()
    }

    /// Return whether mismatched required provider options should be stripped on fallback attempts.
    pub fn strip_mismatched_provider_options(&self) -> bool {
        self.policy.strip_mismatched_provider_options
    }

    /// Prepare candidate-scoped call options, optionally stripping mismatched
    /// required provider options when a failover boundary allows it.
    pub fn options_for_candidate(
        &self,
        candidate: &dyn LanguageModel,
        options: CallOptions,
        strip_mismatched: bool,
    ) -> Result<CallOptions, Error> {
        let options = if strip_mismatched {
            options.without_mismatched_required_provider_options(candidate)
        } else {
            options
        };
        options.provider_options_for(candidate).map_err(|source| {
            Error::invalid_input("invalid provider options for fallback candidate")
                .with_source(source)
        })?;
        Ok(options)
    }

    /// Emit a fallback lifecycle event to the configured observer, if present.
    pub fn observe(&self, event: FallbackEvent) {
        if let Some(observer) = self.observer {
            observer(&event);
        }
    }
}

/// Retain the failure that preceded a cancellation or deadline interruption.
#[doc(hidden)]
pub fn failover_interrupted(mut interruption: Error, mut failed: Error) -> Error {
    if failed.stream_probe_failure().is_some() {
        interruption = interruption.with_stream_probe_failure(StreamProbeFailure::Interrupted);
    }
    if let Some(partial) = failed.take_partial() {
        interruption = interruption.with_partial(partial);
    }
    interruption.with_source(failed)
}

fn ensure_active(options: &CallOptions) -> Result<(), Error> {
    if options.cancellation().is_cancelled() {
        return Err(Error::cancelled(
            "language call cancelled before candidate invocation",
        ));
    }
    if options
        .deadline()
        .is_some_and(|deadline| Instant::now() >= deadline)
    {
        return Err(Error::new(
            ErrorKind::Timeout,
            "language call deadline elapsed before candidate invocation",
        ));
    }
    Ok(())
}

async fn wait_probe_interruption(cancellation: &Cancellation, deadline: Option<Instant>) -> Error {
    let cancelled = cancellation.cancelled().fuse();
    let elapsed = async {
        if let Some(deadline) = deadline {
            let now = Instant::now();
            if now < deadline {
                Delay::new(deadline - now).await;
            }
        } else {
            pending::<()>().await;
        }
    }
    .fuse();
    pin_mut!(cancelled, elapsed);
    let error = select_biased! {
        _ = cancelled => Error::cancelled("language call cancelled during stream probe"),
        _ = elapsed => Error::new(ErrorKind::Timeout, "language call deadline elapsed during stream probe"),
    };
    error.with_stream_probe_failure(StreamProbeFailure::Interrupted)
}

fn debug_candidates(
    formatter: &mut fmt::Formatter<'_>,
    name: &str,
    count: usize,
    candidates: &[Arc<dyn LanguageModel>],
) -> fmt::Result {
    let ids: Vec<_> = candidates
        .iter()
        .map(|candidate| (candidate.provider_id(), candidate.model_id()))
        .collect();
    formatter
        .debug_struct(name)
        .field("candidate_count", &count)
        .field("candidates", &ids)
        .finish_non_exhaustive()
}

impl fmt::Debug for FallbackLanguageModel {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        debug_candidates(
            formatter,
            "FallbackLanguageModel",
            self.candidates.len(),
            &self.candidates,
        )
    }
}

impl Model for FallbackLanguageModel {
    fn descriptor(&self) -> &ModelDescriptor {
        self.candidates[0].descriptor()
    }

    fn route_id(&self) -> Option<&RouteId> {
        self.candidates[0].route_id()
    }
}

#[async_trait]
impl LanguageModel for FallbackLanguageModel {
    async fn generate(
        &self,
        request: LanguageRequest,
        options: CallOptions,
    ) -> Result<LanguageResponse, Error> {
        self.call(
            request,
            options,
            |model, request, options| model.generate(request, options),
            |candidate, response| {
                response.ensure_execution_identity(
                    candidate.descriptor().clone(),
                    candidate.route_id().cloned(),
                )
            },
        )
        .await
    }

    async fn stream(
        &self,
        request: LanguageRequest,
        options: CallOptions,
    ) -> Result<LanguageStream, Error> {
        self.call(
            request,
            options,
            |model, request, options| {
                if !self.policy.pre_output_stream_failover_enabled() {
                    return model.stream(request, options);
                }
                Box::pin(async move {
                    let cancellation = options.cancellation().clone();
                    let deadline = options.deadline();
                    let descriptor = model.descriptor().clone();
                    let route = model.route_id().cloned();
                    model
                        .stream(request, options)
                        .await?
                        .ensure_execution_identity(descriptor, route)
                        .probe_pre_output(|_| wait_probe_interruption(&cancellation, deadline))
                        .await
                })
            },
            |candidate, stream| {
                stream.ensure_execution_identity(
                    candidate.descriptor().clone(),
                    candidate.route_id().cloned(),
                )
            },
        )
        .await
    }

    fn supports_tool_suppression(&self) -> bool {
        self.candidates
            .iter()
            .all(|model| model.supports_tool_suppression())
    }

    fn structured_output_schema_rules(&self) -> StructuredOutputSchemaRules {
        self.candidates[0].structured_output_schema_rules()
    }

    fn fallback_plan(&self) -> Option<FallbackPlan<'_>> {
        Some(FallbackPlan::new(
            &self.candidates,
            &self.policy,
            self.observer.as_ref(),
        ))
    }

    fn requires_uncached_response(&self) -> bool {
        self.candidates.len() > 1 || self.candidates[0].requires_uncached_response()
    }
}

/// Build an ordered language fallback chain with a policy and optional observer.
#[derive(Clone)]
pub struct FallbackLanguageModelBuilder {
    candidates: Vec<Arc<dyn LanguageModel>>,
    candidate_count: usize,
    policy: FallbackPolicy,
    observer: Option<FallbackObserver>,
}

impl FallbackLanguageModelBuilder {
    /// Append a candidate to try after the preceding candidates fail.
    pub fn fallback(self, model: impl LanguageModel + 'static) -> Self {
        self.fallback_shared(Arc::new(model))
    }

    /// Append a shared language model without wrapping it in another `Arc`.
    pub fn fallback_shared(mut self, model: Arc<dyn LanguageModel>) -> Self {
        self.candidate_count = self.candidate_count.saturating_add(1);
        if self.candidates.len() < MAX_FALLBACK_CANDIDATES {
            self.candidates.push(model);
        }
        self
    }

    /// Replace the default failover policy.
    pub fn policy(mut self, policy: FallbackPolicy) -> Self {
        self.policy = policy;
        self
    }

    /// Report fallback decisions without exposing request or error contents.
    pub fn observer(mut self, observer: FallbackObserver) -> Self {
        self.observer = Some(observer);
        self
    }

    /// Validate the candidate count and finish the chain.
    pub fn build(self) -> Result<FallbackLanguageModel, FallbackConfigError> {
        if self.candidate_count > MAX_FALLBACK_CANDIDATES {
            return Err(FallbackConfigError::TooManyCandidates {
                count: self.candidate_count,
                maximum: MAX_FALLBACK_CANDIDATES,
            });
        }
        if self.candidates.is_empty() {
            return Err(FallbackConfigError::EmptyCandidates);
        }
        Ok(FallbackLanguageModel {
            candidates: self.candidates.into(),
            policy: self.policy,
            observer: self.observer,
        })
    }
}

impl fmt::Debug for FallbackLanguageModelBuilder {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        debug_candidates(
            formatter,
            "FallbackLanguageModelBuilder",
            self.candidate_count,
            &self.candidates,
        )
    }
}
