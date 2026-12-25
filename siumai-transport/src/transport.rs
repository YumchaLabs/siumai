//! One bounded HTTP execution path for configured providers.

use std::collections::BTreeMap;
use std::fmt;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::task::{Context, Poll};
use std::time::{Duration, Instant, SystemTime};

use bytes::{Bytes, BytesMut};
use futures_util::{Stream, StreamExt};
use http::header::{HeaderMap, HeaderName, HeaderValue, RETRY_AFTER};
use http::{Method, StatusCode};
use reqwest::dns::{Addrs, Name, Resolve as ReqwestResolve, Resolving};
use reqwest::redirect;
use siumai_core::{
    CallOptions, Cancellation, Error, ErrorKind, PublicDiagnosticText, ResponseDiagnostics,
    SensitiveResponse,
};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use crate::auth::{AuthApplier, AuthContext, AuthRefresh, NoAuth, append_credential_query};
use crate::endpoint::{EndpointConfig, Resolver as ProviderResolver, SystemResolver};
use crate::replay::{is_common_credential_header, is_transport_controlled};
use crate::settings::ProviderHttpTransportSettings;
use crate::{
    EndpointError, HttpTransportRoute, ReplaySafety, RequestBuildError, RequestPlan,
    TransportConfigError, TransportLimits,
};

const ERROR_BODY_CAPTURE_BYTES: usize = 64 * 1024;

/// Opaque correlation token for one provider HTTP transport execution.
///
/// The token carries no provider, model, account, route, URL, or payload
/// identity. It remains stable across retries within one execution.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct TransportCallId(uuid::Uuid);

impl TransportCallId {
    fn new() -> Self {
        Self(uuid::Uuid::new_v4())
    }
}

impl fmt::Debug for TransportCallId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_tuple("TransportCallId")
            .field(&self.0)
            .finish()
    }
}

/// Sanitized reason for consuming another attempt from the logical-call budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum RetryReason {
    Transport,
    Unauthorized,
    RateLimited,
    ServerUnavailable,
}

/// Structural authority that limits whether another attempt may occur.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum RetryLimit {
    ReplaySafety,
    ProviderPolicy,
    CallerCap,
    ServerDelayPolicy,
    CallDeadline,
}

/// Payload-free result of the transport-owned attempt loop.
///
/// A buffered call ends when its response is ready to return. A streaming call
/// ends when its byte stream is established; later body or protocol events are
/// intentionally outside this observation boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum AttemptLoopOutcome {
    ResponseReturned { status: StatusCode },
    StreamEstablished { status: StatusCode },
    Failed { kind: ErrorKind },
    Cancelled,
    TimedOut,
}

/// Read-only, payload-free transport observation.
///
/// Events expose only bounded structural retry and lifecycle data. They never
/// contain URLs, headers, credentials, bodies, prompts, provider error bodies,
/// or provider/model/account identity.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum TransportEvent {
    AttemptBudgetResolved {
        call_id: TransportCallId,
        provider_maximum_attempts: u8,
        caller_maximum_attempts: Option<u8>,
        effective_maximum_attempts: u8,
        limiting_authority: RetryLimit,
    },
    AttemptStarted {
        call_id: TransportCallId,
        method: Method,
        attempt: u8,
        maximum_attempts: u8,
    },
    ResponseHeadReceived {
        call_id: TransportCallId,
        status: StatusCode,
        attempt: u8,
        retry_reason: Option<RetryReason>,
        server_retry_after: Option<Duration>,
    },
    RetryScheduled {
        call_id: TransportCallId,
        reason: RetryReason,
        completed_attempts: u8,
        delay: Duration,
    },
    RetryDeclined {
        call_id: TransportCallId,
        reason: RetryReason,
        completed_attempts: u8,
        delay: Option<Duration>,
        limiting_authority: RetryLimit,
    },
    AttemptLoopFinished {
        call_id: TransportCallId,
        attempts: u8,
        outcome: AttemptLoopOutcome,
    },
}

impl TransportEvent {
    /// Return the payload-free correlation token for this execution.
    pub fn call_id(&self) -> TransportCallId {
        match self {
            Self::AttemptBudgetResolved { call_id, .. }
            | Self::AttemptStarted { call_id, .. }
            | Self::ResponseHeadReceived { call_id, .. }
            | Self::RetryScheduled { call_id, .. }
            | Self::RetryDeclined { call_id, .. }
            | Self::AttemptLoopFinished { call_id, .. } => *call_id,
        }
    }
}

/// Observer that cannot inspect or mutate URLs, headers, or bodies.
///
/// Observation runs synchronously on the transport execution task. Implementors
/// should perform bounded work and hand off any blocking export asynchronously.
pub trait TransportObserver: Send + Sync {
    fn observe(&self, event: &TransportEvent);
}

/// Provider-owned classification for statuses outside the standard HTTP retry set.
/// The transport retains replay proof, attempt budgeting, backoff, and deadlines.
pub trait RetryClassifier: Send + Sync {
    fn classify_status(&self, status: StatusCode) -> Option<RetryReason>;

    /// Classify a response using its validated headers as well as its status.
    fn classify_response_head(
        &self,
        status: StatusCode,
        _headers: &HeaderMap,
    ) -> Option<RetryReason> {
        self.classify_status(status)
    }
}

#[derive(Debug, Default)]
struct NoAdditionalRetryClassifier;

impl RetryClassifier for NoAdditionalRetryClassifier {
    fn classify_status(&self, _status: StatusCode) -> Option<RetryReason> {
        None
    }
}

/// Builder for one provider-runtime-level transport.
pub struct ProviderTransportBuilder {
    endpoint: EndpointConfig,
    resolver: Arc<dyn ProviderResolver>,
    auth: Arc<dyn AuthApplier>,
    retry_classifier: Arc<dyn RetryClassifier>,
    http_transport_settings: ProviderHttpTransportSettings,
}

impl ProviderTransportBuilder {
    pub fn new(endpoint: EndpointConfig) -> Self {
        Self {
            endpoint,
            resolver: Arc::new(SystemResolver),
            auth: Arc::new(NoAuth),
            retry_classifier: Arc::new(NoAdditionalRetryClassifier),
            http_transport_settings: ProviderHttpTransportSettings::default(),
        }
    }

    pub fn with_resolver(mut self, resolver: Arc<dyn ProviderResolver>) -> Self {
        self.resolver = resolver;
        self
    }

    pub fn with_auth(mut self, auth: Arc<dyn AuthApplier>) -> Self {
        self.auth = auth;
        self
    }

    pub fn with_retry_classifier(mut self, classifier: Arc<dyn RetryClassifier>) -> Self {
        self.retry_classifier = classifier;
        self
    }

    /// Apply the complete provider stateless-HTTP infrastructure settings.
    ///
    /// Endpoint, authentication, DNS resolution, provider retry
    /// classification, and per-request replay proof remain separate inputs.
    pub fn with_http_transport_settings(mut self, settings: ProviderHttpTransportSettings) -> Self {
        self.http_transport_settings = settings;
        self
    }

    /// Validate static settings without performing DNS, I/O, or credential work.
    pub fn build(self) -> Result<ProviderTransport, TransportConfigError> {
        self.http_transport_settings.validate()?;
        self.http_transport_settings
            .route()
            .validate_for_endpoint(&self.endpoint)?;
        let limits = self.http_transport_settings.limits();
        let admission_capacity = limits
            .max_in_flight_requests
            .checked_add(limits.max_queued_requests)
            .ok_or(TransportConfigError::CapacityOverflow)?;
        let maximum_in_flight = limits.max_in_flight_requests;
        let client = if let Some(custom) = self.http_transport_settings.custom_client() {
            HttpRouteReqwestClient::from_custom_client(custom.clone())
        } else {
            let mut builder = guarded_client_builder(
                self.http_transport_settings.connect_timeout(),
                self.http_transport_settings.read_timeout(),
                limits,
            );
            if let Some(tls_config) = self.http_transport_settings.tls_config() {
                builder = tls_config.apply_to(builder);
            }
            HttpRouteReqwestClient::build(
                self.http_transport_settings.route(),
                builder,
                Some(&self.endpoint),
                self.resolver,
            )?
        };
        Ok(ProviderTransport {
            inner: Arc::new(TransportInner {
                endpoint: self.endpoint,
                auth: self.auth,
                retry_classifier: self.retry_classifier,
                http_transport_settings: self.http_transport_settings,
                client,
                admission: Arc::new(Semaphore::new(admission_capacity)),
                in_flight: Arc::new(Semaphore::new(maximum_in_flight)),
                buffered_response_bytes: Arc::new(AtomicUsize::new(0)),
            }),
        })
    }
}

/// Cloneable provider transport. Clones share DNS proof, pool, and admission limits.
#[derive(Clone)]
pub struct ProviderTransport {
    inner: Arc<TransportInner>,
}

impl ProviderTransport {
    pub fn builder(endpoint: EndpointConfig) -> ProviderTransportBuilder {
        ProviderTransportBuilder::new(endpoint)
    }

    pub fn endpoint(&self) -> &EndpointConfig {
        &self.inner.endpoint
    }

    #[cfg(test)]
    pub(crate) fn shares_runtime(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    pub fn limits(&self) -> &TransportLimits {
        self.inner.http_transport_settings.limits()
    }

    /// Execute and buffer one response within the configured decompressed-byte limit.
    pub async fn execute(
        &self,
        plan: RequestPlan,
        options: CallOptions,
    ) -> Result<TransportResponse, Error> {
        let call_id = TransportCallId::new();
        let pending = self.begin(call_id, plan, options).await?;
        let PendingResponse {
            response,
            attempts,
            controls,
            permits: _permits,
        } = pending;
        let result = async {
            let limits = self.inner.http_transport_settings.limits();
            let status = response.status();
            let headers =
                ResponseHeaders::checked(response.headers().clone(), limits).map_err(|error| {
                    response_limit_error(status, response.headers(), Vec::new(), error)
                })?;
            if let Some(length) = response.content_length() {
                if length > limits.max_response_bytes as u64 {
                    return Err(response_limit_error(
                        status,
                        response.headers(),
                        Vec::new(),
                        "response Content-Length exceeds the configured limit",
                    ));
                }
                let exceeds_aggregate = usize::try_from(length).ok().is_none_or(|len| {
                    self.inner
                        .buffered_response_bytes
                        .load(Ordering::Acquire)
                        .saturating_add(len)
                        > limits.max_total_buffered_response_bytes
                });
                if exceeds_aggregate {
                    return Err(response_limit_error(
                        status,
                        response.headers(),
                        Vec::new(),
                        "aggregate buffered response bytes exceed the configured limit",
                    ));
                }
            }

            let mut buffered_guard =
                BufferedBytesGuard::new(self.inner.buffered_response_bytes.clone());
            let mut body = BytesMut::new();
            let mut stream = response.bytes_stream();
            loop {
                let next = run_controlled(stream.next(), &controls.cancellation, controls.deadline)
                    .await?;
                let Some(chunk) = next else {
                    break;
                };
                let chunk = chunk.map_err(transport_source_error)?;
                if body.len().saturating_add(chunk.len()) > limits.max_response_bytes {
                    return Err(response_limit_error(
                        status,
                        headers.expose(),
                        bounded_body_prefix(&body, Some(&chunk), limits.max_response_bytes),
                        "response body exceeds the configured limit",
                    ));
                }
                if !buffered_guard
                    .try_reserve(chunk.len(), limits.max_total_buffered_response_bytes)
                {
                    return Err(response_limit_error(
                        status,
                        headers.expose(),
                        Vec::new(),
                        "aggregate buffered response bytes exceed the configured limit",
                    ));
                }
                body.extend_from_slice(&chunk);
            }
            Ok(TransportResponse {
                status,
                headers,
                body: body.freeze(),
                attempts,
            })
        }
        .await;

        match result {
            Ok(response) => {
                self.finish_attempt_loop(
                    call_id,
                    attempts,
                    AttemptLoopOutcome::ResponseReturned {
                        status: response.status(),
                    },
                );
                Ok(response)
            }
            Err(error) => Err(self.finish_attempt_loop_error(call_id, attempts, error)),
        }
    }

    /// Establish a response byte stream. Once returned, no transport replay occurs.
    pub async fn execute_stream(
        &self,
        plan: RequestPlan,
        options: CallOptions,
    ) -> Result<TransportStreamResponse, Error> {
        let call_id = TransportCallId::new();
        let pending = self.begin(call_id, plan, options).await?;
        let attempts = pending.attempts;
        let result = (|| {
            let limits = self.inner.http_transport_settings.limits();
            let status = pending.response.status();
            let headers = ResponseHeaders::checked(pending.response.headers().clone(), limits)
                .map_err(|error| {
                    response_limit_error(status, pending.response.headers(), Vec::new(), error)
                })?;
            if let Some(length) = pending.response.content_length()
                && length > limits.max_response_bytes as u64
            {
                return Err(response_limit_error(
                    status,
                    pending.response.headers(),
                    Vec::new(),
                    "response Content-Length exceeds the configured limit",
                ));
            }
            let body = TransportByteStream::new(
                pending.response.bytes_stream(),
                pending.controls,
                pending.permits,
                limits.max_response_bytes,
                status,
                headers.clone(),
            );
            Ok(TransportStreamResponse {
                status,
                headers,
                body,
                attempts,
            })
        })();

        match result {
            Ok(response) => {
                self.finish_attempt_loop(
                    call_id,
                    attempts,
                    AttemptLoopOutcome::StreamEstablished {
                        status: response.status(),
                    },
                );
                Ok(response)
            }
            Err(error) => Err(self.finish_attempt_loop_error(call_id, attempts, error)),
        }
    }

    async fn begin(
        &self,
        call_id: TransportCallId,
        plan: RequestPlan,
        options: CallOptions,
    ) -> Result<PendingResponse, Error> {
        let options = options.resolve_deadline().map_err(Error::from)?;
        let controls = CallControls {
            deadline: effective_deadline(
                options.deadline(),
                self.inner.http_transport_settings.call_timeout(),
            ),
            cancellation: options.cancellation().child(),
        };
        let provider_maximum_attempts = self
            .inner
            .http_transport_settings
            .retry_policy()
            .max_attempts();
        let caller_maximum_attempts = options.retry().maximum_attempts();
        let (maximum_attempts, budget_limit) = match caller_maximum_attempts {
            Some(maximum) if maximum < provider_maximum_attempts => {
                (maximum, RetryLimit::CallerCap)
            }
            _ => (provider_maximum_attempts, RetryLimit::ProviderPolicy),
        };
        self.observe(TransportEvent::AttemptBudgetResolved {
            call_id,
            provider_maximum_attempts,
            caller_maximum_attempts,
            effective_maximum_attempts: maximum_attempts,
            limiting_authority: budget_limit,
        });
        let permits = self
            .acquire(&controls)
            .await
            .map_err(|error| self.finish_attempt_loop_error(call_id, 0, error))?;
        let prepared = plan
            .prepare(self.inner.http_transport_settings.limits())
            .map_err(request_build_error)
            .map_err(|error| self.finish_attempt_loop_error(call_id, 0, error))?;
        let base_headers = merge_request_headers(
            self.inner.http_transport_settings.default_headers(),
            options.headers(),
            &prepared.headers,
            self.inner.http_transport_settings.limits(),
        )
        .map_err(request_build_error)
        .map_err(|error| self.finish_attempt_loop_error(call_id, 0, error))?;
        let url = self
            .inner
            .endpoint
            .request_url(plan.target())
            .map_err(endpoint_runtime_error)
            .map_err(|error| self.finish_attempt_loop_error(call_id, 0, error))?;
        let idempotency = match plan.replay_safety() {
            ReplaySafety::IdempotencyKey(header) => Some((
                header.name().clone(),
                HeaderValue::from_str(&uuid::Uuid::new_v4().to_string())
                    .expect("UUIDs are valid header values"),
            )),
            ReplaySafety::Never | ReplaySafety::SemanticallyIdempotent => None,
        };
        let mut attempts = 0_u8;
        let mut refresh = AuthRefresh::Current;
        let mut refreshed_once = false;

        loop {
            attempts = attempts.saturating_add(1);
            self.observe(TransportEvent::AttemptStarted {
                call_id,
                method: plan.method().clone(),
                attempt: attempts,
                maximum_attempts,
            });
            let attempt = self
                .send_attempt(AttemptRequest {
                    plan: &plan,
                    base_headers: &base_headers,
                    body: &prepared.body,
                    url: url.clone(),
                    idempotency: idempotency.as_ref(),
                    refresh,
                    controls: &controls,
                })
                .await;
            let (response, credential_revision) = match attempt {
                Ok(response) => response,
                Err(failure) => {
                    let retryable = failure.is_retryable();
                    let replay_permitted = plan.replay_safety().permits_replay();
                    if !retryable || !replay_permitted || attempts >= maximum_attempts {
                        if retryable {
                            let authority = if !replay_permitted {
                                RetryLimit::ReplaySafety
                            } else {
                                budget_limit
                            };
                            self.observe_retry_declined(
                                call_id,
                                RetryReason::Transport,
                                attempts,
                                None,
                                authority,
                            );
                        }
                        let error = failure.into_error();
                        return Err(self.finish_attempt_loop_error(call_id, attempts, error));
                    }
                    let delay = match self.retry_delay(attempts, None, &controls) {
                        RetryDelay::Schedule(delay) => delay,
                        RetryDelay::Decline { .. } => {
                            return Err(self.finish_attempt_loop_error(
                                call_id,
                                attempts,
                                Error::new(
                                    ErrorKind::Internal,
                                    "local retry delay was declined unexpectedly",
                                ),
                            ));
                        }
                        RetryDelay::DeadlineExceeded => {
                            self.observe_retry_declined(
                                call_id,
                                RetryReason::Transport,
                                attempts,
                                None,
                                RetryLimit::CallDeadline,
                            );
                            return Err(self.finish_attempt_loop_error(
                                call_id,
                                attempts,
                                Error::new(
                                    ErrorKind::Timeout,
                                    "provider retry delay exceeds the call deadline",
                                ),
                            ));
                        }
                    };
                    if let Err(error) = self
                        .wait_before_retry(
                            call_id,
                            RetryReason::Transport,
                            attempts,
                            delay,
                            &controls,
                        )
                        .await
                    {
                        return Err(self.finish_attempt_loop_error(call_id, attempts, error));
                    }
                    refresh = AuthRefresh::Current;
                    continue;
                }
            };

            if self.inner.client.validate_response_peer(&response).is_err() {
                return Err(self.finish_attempt_loop_error(
                    call_id,
                    attempts,
                    Error::new(
                        ErrorKind::Transport,
                        "connected peer does not match the validated endpoint",
                    ),
                ));
            }
            if let Err(error) = ResponseHeaders::validate(
                response.headers(),
                self.inner.http_transport_settings.limits(),
            ) {
                let error =
                    response_limit_error(response.status(), response.headers(), Vec::new(), error);
                return Err(self.finish_attempt_loop_error(call_id, attempts, error));
            }
            let retry_reason = standard_retry_reason(response.status()).or_else(|| {
                self.inner
                    .retry_classifier
                    .classify_response_head(response.status(), response.headers())
            });
            let can_refresh = matches!(retry_reason, Some(RetryReason::Unauthorized))
                && self.inner.auth.supports_refresh()
                && !refreshed_once
                && credential_revision.is_some();
            let retry_reason = match retry_reason {
                Some(RetryReason::Unauthorized) if !can_refresh => None,
                reason => reason,
            };
            let server_retry_after = retry_reason.and_then(|_| retry_after(response.headers()));
            self.observe(TransportEvent::ResponseHeadReceived {
                call_id,
                status: response.status(),
                attempt: attempts,
                retry_reason,
                server_retry_after,
            });

            let Some(reason) = retry_reason else {
                return Ok(PendingResponse {
                    response,
                    attempts,
                    controls,
                    permits,
                });
            };
            let replay_permitted = plan.replay_safety().permits_replay()
                || is_pre_execution_rejection(response.status(), reason);
            if !replay_permitted {
                self.observe_retry_declined(
                    call_id,
                    reason,
                    attempts,
                    server_retry_after,
                    RetryLimit::ReplaySafety,
                );
                return Ok(PendingResponse {
                    response,
                    attempts,
                    controls,
                    permits,
                });
            }
            if attempts >= maximum_attempts {
                self.observe_retry_declined(
                    call_id,
                    reason,
                    attempts,
                    server_retry_after,
                    budget_limit,
                );
                return Ok(PendingResponse {
                    response,
                    attempts,
                    controls,
                    permits,
                });
            }
            let delay = match self.retry_delay(attempts, server_retry_after, &controls) {
                RetryDelay::Schedule(delay) => delay,
                RetryDelay::Decline {
                    delay,
                    limiting_authority,
                } => {
                    self.observe_retry_declined(
                        call_id,
                        reason,
                        attempts,
                        Some(delay),
                        limiting_authority,
                    );
                    return Ok(PendingResponse {
                        response,
                        attempts,
                        controls,
                        permits,
                    });
                }
                RetryDelay::DeadlineExceeded => {
                    self.observe_retry_declined(
                        call_id,
                        reason,
                        attempts,
                        None,
                        RetryLimit::CallDeadline,
                    );
                    return Err(self.finish_attempt_loop_error(
                        call_id,
                        attempts,
                        Error::new(
                            ErrorKind::Timeout,
                            "provider retry delay exceeds the call deadline",
                        ),
                    ));
                }
            };
            drop(response);
            if let Err(error) = self
                .wait_before_retry(call_id, reason, attempts, delay, &controls)
                .await
            {
                return Err(self.finish_attempt_loop_error(call_id, attempts, error));
            }
            if can_refresh {
                let Some(rejected_revision) = credential_revision else {
                    return Err(self.finish_attempt_loop_error(
                        call_id,
                        attempts,
                        Error::new(
                            ErrorKind::Internal,
                            "credential refresh revision was unavailable",
                        ),
                    ));
                };
                refreshed_once = true;
                refresh = AuthRefresh::AfterUnauthorized { rejected_revision };
            } else {
                refresh = AuthRefresh::Current;
            }
        }
    }

    async fn send_attempt(
        &self,
        request: AttemptRequest<'_>,
    ) -> Result<(reqwest::Response, Option<crate::CredentialRevision>), AttemptFailure> {
        let AttemptRequest {
            plan,
            base_headers,
            body,
            mut url,
            idempotency,
            refresh,
            controls,
        } = request;
        let mut headers = base_headers.clone();
        if let Some((name, value)) = idempotency
            && headers.insert(name, value.clone()).is_some()
        {
            return Err(AttemptFailure::Fatal(request_build_error(
                RequestBuildError::IdempotencyHeaderConflict,
            )));
        }
        let patch = run_controlled(
            self.inner.auth.apply(
                AuthContext::new(
                    self.inner.endpoint.audience(),
                    plan.method(),
                    &url,
                    &headers,
                    body,
                ),
                refresh,
            ),
            &controls.cancellation,
            controls.deadline,
        )
        .await
        .map_err(AttemptFailure::Fatal)?
        .map_err(AttemptFailure::Fatal)?;
        let (credential_headers, credential_query, credential_revision) = patch.into_parts();
        for (name, value) in credential_headers.iter() {
            if headers.contains_key(name) {
                return Err(AttemptFailure::Fatal(request_build_error(
                    RequestBuildError::ProtectedHeader,
                )));
            }
            headers.insert(name.clone(), value.clone());
        }
        let limits = self.inner.http_transport_settings.limits();
        if headers.len() > limits.max_header_count
            || headers
                .values()
                .any(|value| value.as_bytes().len() > limits.max_header_value_bytes)
        {
            return Err(AttemptFailure::Fatal(request_build_error(
                RequestBuildError::TooManyHeaders,
            )));
        }
        append_credential_query(&mut url, credential_query)
            .map_err(request_build_error)
            .map_err(AttemptFailure::Fatal)?;
        if !self.inner.endpoint.audience().matches(&url) {
            return Err(AttemptFailure::Fatal(endpoint_runtime_error(
                crate::EndpointError::AudienceMismatch,
            )));
        }

        let request = self
            .inner
            .client
            .request(plan.method().clone(), url)
            .headers(headers)
            .body(body.clone());
        let response = run_controlled(request.send(), &controls.cancellation, controls.deadline)
            .await
            .map_err(AttemptFailure::Fatal)?
            .map_err(|error| AttemptFailure::Replayable(transport_source_error(error)))?;
        Ok((response, credential_revision))
    }

    async fn acquire(&self, controls: &CallControls) -> Result<CallPermits, Error> {
        let admission = self
            .inner
            .admission
            .clone()
            .try_acquire_owned()
            .map_err(|_| Error::new(ErrorKind::Transport, "transport request queue is full"))?;
        let in_flight = run_controlled(
            self.inner.in_flight.clone().acquire_owned(),
            &controls.cancellation,
            controls.deadline,
        )
        .await?
        .map_err(|_| Error::new(ErrorKind::Internal, "transport admission control is closed"))?;
        Ok(CallPermits {
            _admission: admission,
            _in_flight: in_flight,
        })
    }

    fn retry_delay(
        &self,
        completed_attempts: u8,
        retry_after: Option<Duration>,
        controls: &CallControls,
    ) -> RetryDelay {
        let delay = if let Some(retry_after) = retry_after {
            retry_after
        } else {
            let retry_policy = self.inner.http_transport_settings.retry_policy();
            let upper = retry_policy.backoff_for(completed_attempts);
            if upper.is_zero() || !retry_policy.uses_jitter() {
                upper
            } else {
                let upper_millis = upper.as_millis().min(u128::from(u64::MAX)) as u64;
                Duration::from_millis(rand::random_range(0..=upper_millis))
            }
        };
        if retry_after.is_some()
            && delay
                > self
                    .inner
                    .http_transport_settings
                    .retry_policy()
                    .max_server_delay()
        {
            return RetryDelay::Decline {
                delay,
                limiting_authority: RetryLimit::ServerDelayPolicy,
            };
        }
        let retry_at = Instant::now().checked_add(delay);
        if let Some(deadline) = controls.deadline {
            if retry_at.is_none_or(|retry_at| retry_at >= deadline) {
                return if retry_after.is_some() {
                    RetryDelay::Decline {
                        delay,
                        limiting_authority: RetryLimit::CallDeadline,
                    }
                } else {
                    RetryDelay::DeadlineExceeded
                };
            }
        } else if retry_at.is_none() {
            return if retry_after.is_some() {
                RetryDelay::Decline {
                    delay,
                    limiting_authority: RetryLimit::ServerDelayPolicy,
                }
            } else {
                RetryDelay::DeadlineExceeded
            };
        }
        RetryDelay::Schedule(delay)
    }

    async fn wait_before_retry(
        &self,
        call_id: TransportCallId,
        reason: RetryReason,
        completed_attempts: u8,
        delay: Duration,
        controls: &CallControls,
    ) -> Result<(), Error> {
        self.observe(TransportEvent::RetryScheduled {
            call_id,
            reason,
            completed_attempts,
            delay,
        });
        if !delay.is_zero() {
            run_controlled(
                tokio::time::sleep(delay),
                &controls.cancellation,
                controls.deadline,
            )
            .await?;
        }
        Ok(())
    }

    fn observe_retry_declined(
        &self,
        call_id: TransportCallId,
        reason: RetryReason,
        completed_attempts: u8,
        delay: Option<Duration>,
        limiting_authority: RetryLimit,
    ) {
        self.observe(TransportEvent::RetryDeclined {
            call_id,
            reason,
            completed_attempts,
            delay,
            limiting_authority,
        });
    }

    fn observe(&self, event: TransportEvent) {
        self.inner
            .http_transport_settings
            .observer()
            .observe(&event);
    }

    fn finish_attempt_loop(
        &self,
        call_id: TransportCallId,
        attempts: u8,
        outcome: AttemptLoopOutcome,
    ) {
        self.observe(TransportEvent::AttemptLoopFinished {
            call_id,
            attempts,
            outcome,
        });
    }

    fn finish_attempt_loop_error(
        &self,
        call_id: TransportCallId,
        attempts: u8,
        error: Error,
    ) -> Error {
        let outcome = match error.kind() {
            ErrorKind::Cancelled => AttemptLoopOutcome::Cancelled,
            ErrorKind::Timeout => AttemptLoopOutcome::TimedOut,
            kind => AttemptLoopOutcome::Failed { kind },
        };
        self.finish_attempt_loop(call_id, attempts, outcome);
        error
    }
}

enum RetryDelay {
    Schedule(Duration),
    Decline {
        delay: Duration,
        limiting_authority: RetryLimit,
    },
    DeadlineExceeded,
}

impl fmt::Debug for ProviderTransport {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ProviderTransport")
            .field("endpoint", &self.inner.endpoint)
            .field(
                "http_transport_settings",
                &self.inner.http_transport_settings,
            )
            .finish()
    }
}

struct TransportInner {
    endpoint: EndpointConfig,
    auth: Arc<dyn AuthApplier>,
    retry_classifier: Arc<dyn RetryClassifier>,
    http_transport_settings: ProviderHttpTransportSettings,
    client: HttpRouteReqwestClient,
    admission: Arc<Semaphore>,
    in_flight: Arc<Semaphore>,
    buffered_response_bytes: Arc<AtomicUsize>,
}

struct BufferedBytesGuard {
    counter: Arc<AtomicUsize>,
    reserved: usize,
}

impl BufferedBytesGuard {
    fn new(counter: Arc<AtomicUsize>) -> Self {
        Self {
            counter,
            reserved: 0,
        }
    }

    fn try_reserve(&mut self, additional: usize, maximum: usize) -> bool {
        if additional == 0 {
            return true;
        }
        let mut current = self.counter.load(Ordering::Acquire);
        loop {
            let Some(next) = current.checked_add(additional) else {
                return false;
            };
            if next > maximum {
                return false;
            }
            match self.counter.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    self.reserved = self.reserved.saturating_add(additional);
                    return true;
                }
                Err(observed) => current = observed,
            }
        }
    }
}

impl Drop for BufferedBytesGuard {
    fn drop(&mut self) {
        if self.reserved > 0 {
            self.counter.fetch_sub(self.reserved, Ordering::Release);
        }
    }
}

struct GuardedDnsResolver {
    endpoint: EndpointConfig,
    resolver: Arc<dyn ProviderResolver>,
}

#[derive(Clone)]
struct HttpRouteReqwestClient {
    client: reqwest::Client,
    network_endpoint: Option<EndpointConfig>,
    require_remote_peer: bool,
}

impl HttpRouteReqwestClient {
    /// Build one route-aware client from caller-owned lifecycle settings.
    ///
    /// `direct_endpoint` is supplied by provider transport so Direct keeps its
    /// existing DNS and peer guard. MCP passes `None` so Direct keeps its
    /// existing origin-resolution behavior; a trusted CONNECT route always
    /// guards the proxy endpoint instead. The caller still owns validation of
    /// the logical request destination; this adapter owns only the selected
    /// network route and peer.
    fn from_custom_client(client: reqwest::Client) -> Self {
        Self {
            client,
            network_endpoint: None,
            require_remote_peer: false,
        }
    }

    fn build(
        route: &HttpTransportRoute,
        builder: reqwest::ClientBuilder,
        direct_endpoint: Option<&EndpointConfig>,
        resolver: Arc<dyn ProviderResolver>,
    ) -> Result<Self, TransportConfigError> {
        Self::build_with_proxy_env(
            route,
            builder,
            direct_endpoint,
            resolver,
            &ProxyEnvSnapshot::from_process_env(),
        )
    }

    fn build_with_proxy_env(
        route: &HttpTransportRoute,
        builder: reqwest::ClientBuilder,
        direct_endpoint: Option<&EndpointConfig>,
        resolver: Arc<dyn ProviderResolver>,
        proxy_env: &ProxyEnvSnapshot,
    ) -> Result<Self, TransportConfigError> {
        // Apply mandatory security invariants LAST so a caller's client customizer
        // can never re-enable automatic redirects, referers, or client-level retries.
        let mut builder = builder
            .redirect(redirect::Policy::none())
            .referer(false)
            .retry(reqwest::retry::never());

        match route {
            HttpTransportRoute::SystemProxy => {
                if let Some(endpoint) = direct_endpoint {
                    if let Some(proxy_url) = proxy_env.resolve_proxy_for(endpoint.expose_base_url())
                    {
                        // An environment proxy applies to this provider origin: route
                        // explicitly through that proxy. Destination DNS and peer selection
                        // are delegated to the configured environment proxy.
                        let proxy = reqwest::Proxy::all(proxy_url)
                            .map_err(|_| TransportConfigError::ClientBuild)?;
                        let client = builder
                            .no_proxy()
                            .proxy(proxy)
                            .build()
                            .map_err(|_| TransportConfigError::ClientBuild)?;
                        Ok(Self {
                            client,
                            network_endpoint: None,
                            require_remote_peer: false,
                        })
                    } else {
                        // No environment proxy applies (or NO_PROXY matched): this request
                        // connects directly, so enforce full EndpointConfig DNS and peer guards.
                        let network_endpoint = endpoint.clone();
                        let client = builder
                            .no_proxy()
                            .dns_resolver(GuardedDnsResolver {
                                endpoint: network_endpoint.clone(),
                                resolver,
                            })
                            .build()
                            .map_err(|_| TransportConfigError::ClientBuild)?;
                        Ok(Self {
                            client,
                            network_endpoint: Some(network_endpoint),
                            require_remote_peer: false,
                        })
                    }
                } else {
                    // Caller without a fixed provider endpoint (e.g., MCP Streamable HTTP):
                    // allow reqwest to consult standard environment proxy variables directly.
                    let client = builder
                        .build()
                        .map_err(|_| TransportConfigError::ClientBuild)?;
                    Ok(Self {
                        client,
                        network_endpoint: None,
                        require_remote_peer: false,
                    })
                }
            }
            HttpTransportRoute::Direct => {
                let network_endpoint = direct_endpoint.cloned();
                builder = builder.no_proxy();
                if let Some(endpoint) = &network_endpoint {
                    builder = builder.dns_resolver(GuardedDnsResolver {
                        endpoint: endpoint.clone(),
                        resolver,
                    });
                }
                let client = builder
                    .build()
                    .map_err(|_| TransportConfigError::ClientBuild)?;
                Ok(Self {
                    client,
                    network_endpoint,
                    require_remote_peer: false,
                })
            }
            HttpTransportRoute::TrustedConnect(_) => {
                let network_endpoint = route.proxy().map(|proxy| proxy.endpoint().clone());
                builder = builder.no_proxy();
                if let Some(endpoint) = &network_endpoint {
                    builder = builder.dns_resolver(GuardedDnsResolver {
                        endpoint: endpoint.clone(),
                        resolver,
                    });
                }
                if let Some(proxy_config) = route.build_reqwest_proxy()? {
                    builder = builder.proxy(proxy_config);
                }
                let client = builder
                    .build()
                    .map_err(|_| TransportConfigError::ClientBuild)?;
                Ok(Self {
                    client,
                    network_endpoint,
                    require_remote_peer: true,
                })
            }
        }
    }

    /// Start one request without exposing the configured reqwest client.
    fn request(&self, method: Method, url: impl reqwest::IntoUrl) -> reqwest::RequestBuilder {
        self.client.request(method, url)
    }

    /// Validate the connected network peer selected for this route.
    fn validate_response_peer(&self, response: &reqwest::Response) -> Result<(), EndpointError> {
        match (&self.network_endpoint, response.remote_addr()) {
            (Some(endpoint), Some(remote)) => endpoint.validate_remote(remote),
            (Some(_), None) if self.require_remote_peer => Err(EndpointError::AddressNotAllowed),
            (Some(_) | None, None) | (None, Some(_)) => Ok(()),
        }
    }
}

impl ReqwestResolve for GuardedDnsResolver {
    fn resolve(&self, name: Name) -> Resolving {
        let endpoint = self.endpoint.clone();
        let resolver = self.resolver.clone();
        let requested_host = name.as_str().to_owned();
        Box::pin(async move {
            let addresses = endpoint
                .resolve_for_connector(&requested_host, resolver.as_ref())
                .await
                .map_err(|error| {
                    Box::new(error) as Box<dyn std::error::Error + Send + Sync + 'static>
                })?;
            Ok(Box::new(addresses.into_iter()) as Addrs)
        })
    }
}

pub(crate) fn build_guarded_client(
    endpoint: &EndpointConfig,
    resolver: Arc<dyn ProviderResolver>,
    connect_timeout: Duration,
    read_timeout: Duration,
    limits: &TransportLimits,
) -> Result<reqwest::Client, reqwest::Error> {
    guarded_client_builder(connect_timeout, read_timeout, limits)
        .no_proxy()
        .dns_resolver(GuardedDnsResolver {
            endpoint: endpoint.clone(),
            resolver,
        })
        .build()
}

fn guarded_client_builder(
    connect_timeout: Duration,
    read_timeout: Duration,
    limits: &TransportLimits,
) -> reqwest::ClientBuilder {
    let maximum_header_bytes = limits
        .max_header_count
        .saturating_mul(limits.max_header_value_bytes)
        .min(u32::MAX as usize) as u32;
    reqwest::Client::builder()
        .redirect(redirect::Policy::none())
        .referer(false)
        .retry(reqwest::retry::never())
        .connect_timeout(connect_timeout)
        .read_timeout(read_timeout)
        .http2_max_header_list_size(maximum_header_bytes)
        .pool_max_idle_per_host(limits.max_idle_connections_per_host)
        .tcp_nodelay(true)
        .user_agent(concat!("siumai-transport/", env!("CARGO_PKG_VERSION")))
}

#[derive(Default, Clone, Debug)]
struct ProxyEnvSnapshot {
    http_proxy: Option<String>,
    https_proxy: Option<String>,
    all_proxy: Option<String>,
    no_proxy: Option<String>,
}

impl ProxyEnvSnapshot {
    fn from_process_env() -> Self {
        let is_cgi = std::env::var_os("REQUEST_METHOD").is_some();
        Self::from_lookup(is_cgi, |name| std::env::var(name).ok())
    }

    /// Capture proxy settings using `hyper-util` / RFC 3875 CGI (`httpoxy`) protection:
    /// when `REQUEST_METHOD` is set, untrusted `HTTP_PROXY` is ignored for HTTP targets
    /// and only `CGI_HTTP_PROXY` (if present) is honored.
    fn from_lookup(is_cgi: bool, mut lookup: impl FnMut(&str) -> Option<String>) -> Self {
        let mut read_first = |names: &[&str]| -> Option<String> {
            for name in names {
                if let Some(value) = lookup(name) {
                    let trimmed = value.trim();
                    if !trimmed.is_empty() {
                        return Some(trimmed.to_string());
                    }
                }
            }
            None
        };
        let http_proxy = if is_cgi {
            read_first(&["CGI_HTTP_PROXY"])
        } else {
            read_first(&["HTTP_PROXY", "http_proxy"])
        };
        Self {
            http_proxy,
            https_proxy: read_first(&["HTTPS_PROXY", "https_proxy"]),
            all_proxy: read_first(&["ALL_PROXY", "all_proxy"]),
            no_proxy: read_first(&["NO_PROXY", "no_proxy"]),
        }
    }

    fn resolve_proxy_for(&self, target: &reqwest::Url) -> Option<&str> {
        if let Some(no_proxy) = self.no_proxy.as_deref()
            && matches_no_proxy(no_proxy, target)
        {
            return None;
        }
        match target.scheme() {
            "https" => self.https_proxy.as_deref().or(self.all_proxy.as_deref()),
            "http" => self.http_proxy.as_deref().or(self.all_proxy.as_deref()),
            _ => self.all_proxy.as_deref(),
        }
    }
}

fn matches_no_proxy(no_proxy: &str, target: &reqwest::Url) -> bool {
    let Some(raw_host) = target.host_str() else {
        return false;
    };
    let target_host = raw_host
        .trim_start_matches('[')
        .trim_end_matches(']')
        .to_ascii_lowercase();
    let target_port = target.port_or_known_default();
    let target_ip = target_host.parse::<std::net::IpAddr>().ok();

    for entry in no_proxy.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        if entry == "*" {
            return true;
        }
        if let Some((cidr_ip, prefix_str)) = entry.split_once('/') {
            let cidr_clean = cidr_ip.trim_start_matches('[').trim_end_matches(']');
            if let (Some(ip), Ok(net_ip), Ok(prefix)) = (
                target_ip,
                cidr_clean.parse::<std::net::IpAddr>(),
                prefix_str.parse::<u8>(),
            ) && ip_in_cidr(ip, net_ip, prefix)
            {
                return true;
            }
            continue;
        }
        let (pattern_host, pattern_port) = split_no_proxy_host_port(entry);
        if let Some(required_port) = pattern_port
            && target_port != Some(required_port)
        {
            continue;
        }
        let normalized = pattern_host
            .trim_start_matches('[')
            .trim_end_matches(']')
            .trim_start_matches('.')
            .to_ascii_lowercase();
        if normalized.is_empty() {
            continue;
        }
        if let (Some(ip), Ok(pattern_ip)) = (target_ip, normalized.parse::<std::net::IpAddr>()) {
            if ip == pattern_ip {
                return true;
            }
            continue;
        }
        if target_host == normalized {
            return true;
        }
        if target_ip.is_none()
            && target_host.ends_with(&normalized)
            && target_host
                .as_bytes()
                .get(target_host.len().saturating_sub(normalized.len() + 1))
                == Some(&b'.')
        {
            return true;
        }
    }
    false
}

fn split_no_proxy_host_port(entry: &str) -> (&str, Option<u16>) {
    if let Some(rest) = entry.strip_prefix('[')
        && let Some((host, after)) = rest.split_once(']')
    {
        if let Some(port_str) = after.strip_prefix(':')
            && let Ok(port) = port_str.parse::<u16>()
        {
            return (host, Some(port));
        }
        return (host, None);
    }
    if let Some((host, port_str)) = entry.rsplit_once(':')
        && !host.contains(':')
        && let Ok(port) = port_str.parse::<u16>()
    {
        return (host, Some(port));
    }
    (entry, None)
}

fn ip_in_cidr(ip: std::net::IpAddr, net: std::net::IpAddr, prefix: u8) -> bool {
    match (ip, net) {
        (std::net::IpAddr::V4(ip), std::net::IpAddr::V4(net)) if prefix <= 32 => {
            if prefix == 0 {
                return true;
            }
            let mask = u32::MAX << (32 - prefix);
            (u32::from(ip) & mask) == (u32::from(net) & mask)
        }
        (std::net::IpAddr::V6(ip), std::net::IpAddr::V6(net)) if prefix <= 128 => {
            if prefix == 0 {
                return true;
            }
            let mask = u128::MAX << (128 - prefix);
            (u128::from(ip) & mask) == (u128::from(net) & mask)
        }
        _ => false,
    }
}

struct PendingResponse {
    response: reqwest::Response,
    attempts: u8,
    controls: CallControls,
    permits: CallPermits,
}

struct AttemptRequest<'a> {
    plan: &'a RequestPlan,
    base_headers: &'a HeaderMap,
    body: &'a Bytes,
    url: reqwest::Url,
    idempotency: Option<&'a (HeaderName, HeaderValue)>,
    refresh: AuthRefresh,
    controls: &'a CallControls,
}

enum AttemptFailure {
    Replayable(Error),
    Fatal(Error),
}

impl AttemptFailure {
    fn is_retryable(&self) -> bool {
        matches!(self, Self::Replayable(_))
    }

    fn into_error(self) -> Error {
        match self {
            Self::Replayable(error) | Self::Fatal(error) => error,
        }
    }
}

struct CallControls {
    deadline: Option<Instant>,
    cancellation: Cancellation,
}

struct CallPermits {
    _admission: OwnedSemaphorePermit,
    _in_flight: OwnedSemaphorePermit,
}

/// Response headers with redacted `Debug` and explicit access.
#[derive(Clone)]
pub struct ResponseHeaders(HeaderMap);

impl ResponseHeaders {
    fn checked(headers: HeaderMap, limits: &TransportLimits) -> Result<Self, &'static str> {
        Self::validate(&headers, limits)?;
        Ok(Self(headers))
    }

    pub(crate) fn validate(
        headers: &HeaderMap,
        limits: &TransportLimits,
    ) -> Result<(), &'static str> {
        if headers.len() > limits.max_header_count {
            return Err("response has too many headers");
        }
        if headers
            .values()
            .any(|value| value.as_bytes().len() > limits.max_header_value_bytes)
        {
            return Err("response header exceeds the configured limit");
        }
        Ok(())
    }

    /// Explicit access for protocol and provider error decoding.
    pub fn expose(&self) -> &HeaderMap {
        &self.0
    }

    pub fn get(&self, name: &HeaderName) -> Option<&HeaderValue> {
        self.0.get(name)
    }

    /// Extract the bounded server retry-after hint from response headers (`retry-after-ms` or `Retry-After`).
    pub fn retry_after(&self) -> Option<Duration> {
        retry_after_from_headers(&self.0)
    }

    /// Build the bounded diagnostic context that may accompany a response or in-band stream failure.
    pub fn diagnostics(&self) -> ResponseDiagnostics {
        headers_diagnostics(&self.0)
    }
}

pub(crate) fn headers_diagnostics(headers: &HeaderMap) -> ResponseDiagnostics {
    let request_id = [
        "x-request-id",
        "request-id",
        "x-goog-request-id",
        "x-amzn-requestid",
    ]
    .into_iter()
    .find_map(|name| headers.get(name).and_then(public_response_identifier));
    let mut diagnostics = ResponseDiagnostics::default();
    if let Some(request_id) = request_id {
        diagnostics = diagnostics.with_request_id(request_id);
    }
    if let Some(retry_after) = retry_after_from_headers(headers) {
        diagnostics = diagnostics.with_retry_after(retry_after);
    }
    diagnostics
}

fn public_response_identifier(value: &HeaderValue) -> Option<PublicDiagnosticText> {
    let value = value.to_str().ok()?;
    if value.is_empty()
        || value.len() > 256
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b':'))
    {
        return None;
    }
    PublicDiagnosticText::new(value.to_owned()).ok()
}

impl fmt::Debug for ResponseHeaders {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ResponseHeaders")
            .field("count", &self.0.len())
            .field("contents", &"[REDACTED]")
            .finish()
    }
}

/// Fully buffered transport response. Body access is explicit and `Debug` is redacted.
pub struct TransportResponse {
    status: StatusCode,
    headers: ResponseHeaders,
    body: Bytes,
    attempts: u8,
}

impl TransportResponse {
    pub fn status(&self) -> StatusCode {
        self.status
    }

    pub fn headers(&self) -> &ResponseHeaders {
        &self.headers
    }

    pub fn body(&self) -> &Bytes {
        &self.body
    }

    pub fn attempts(&self) -> u8 {
        self.attempts
    }

    pub fn into_parts(self) -> (StatusCode, ResponseHeaders, Bytes) {
        (self.status, self.headers, self.body)
    }
}

impl fmt::Debug for TransportResponse {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("TransportResponse")
            .field("status", &self.status)
            .field("headers", &self.headers)
            .field("body_bytes", &self.body.len())
            .field("body", &"[REDACTED]")
            .field("attempts", &self.attempts)
            .finish()
    }
}

/// Established response byte stream with bounded consumption and drop cancellation.
type RawByteStream = Pin<Box<dyn Stream<Item = Result<Bytes, reqwest::Error>> + Send>>;

pub struct TransportByteStream {
    inner: Option<RawByteStream>,
    cancellation: Cancellation,
    cancellation_wait: Pin<Box<dyn Future<Output = ()> + Send>>,
    deadline_wait: Option<Pin<Box<tokio::time::Sleep>>>,
    permits: Option<CallPermits>,
    maximum_bytes: usize,
    consumed_bytes: usize,
    status: StatusCode,
    headers: ResponseHeaders,
    terminated: bool,
}

impl TransportByteStream {
    fn new<S>(
        stream: S,
        controls: CallControls,
        permits: CallPermits,
        maximum_bytes: usize,
        status: StatusCode,
        headers: ResponseHeaders,
    ) -> Self
    where
        S: Stream<Item = Result<Bytes, reqwest::Error>> + Send + 'static,
    {
        let cancellation = controls.cancellation;
        let cancellation_wait = {
            let cancellation = cancellation.clone();
            Box::pin(async move { cancellation.cancelled().await })
                as Pin<Box<dyn Future<Output = ()> + Send>>
        };
        let deadline_wait = controls
            .deadline
            .map(|deadline| Box::pin(tokio::time::sleep_until(deadline.into())));
        Self {
            inner: Some(Box::pin(stream)),
            cancellation,
            cancellation_wait,
            deadline_wait,
            permits: Some(permits),
            maximum_bytes,
            consumed_bytes: 0,
            status,
            headers,
            terminated: false,
        }
    }

    fn terminate(&mut self) {
        self.terminated = true;
        self.inner = None;
        self.permits = None;
    }
}

impl fmt::Debug for TransportByteStream {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("TransportByteStream")
            .field("consumed_bytes", &self.consumed_bytes)
            .field("maximum_bytes", &self.maximum_bytes)
            .field("terminated", &self.terminated)
            .finish()
    }
}

impl Stream for TransportByteStream {
    type Item = Result<Bytes, Error>;

    fn poll_next(self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        if this.terminated {
            return Poll::Ready(None);
        }
        if this.cancellation_wait.as_mut().poll(context).is_ready() {
            this.terminate();
            return Poll::Ready(Some(Err(Error::cancelled("response stream was cancelled"))));
        }
        if this
            .deadline_wait
            .as_mut()
            .is_some_and(|deadline| deadline.as_mut().poll(context).is_ready())
        {
            this.terminate();
            return Poll::Ready(Some(Err(Error::new(
                ErrorKind::Timeout,
                "response stream deadline elapsed",
            ))));
        }
        let Some(inner) = this.inner.as_mut() else {
            this.terminate();
            return Poll::Ready(None);
        };
        match inner.as_mut().poll_next(context) {
            Poll::Pending => Poll::Pending,
            Poll::Ready(None) => {
                this.terminate();
                Poll::Ready(None)
            }
            Poll::Ready(Some(Err(error))) => {
                this.terminate();
                Poll::Ready(Some(Err(transport_source_error(error))))
            }
            Poll::Ready(Some(Ok(chunk))) => {
                this.consumed_bytes = this.consumed_bytes.saturating_add(chunk.len());
                if this.consumed_bytes > this.maximum_bytes {
                    let error = response_limit_error(
                        this.status,
                        this.headers.expose(),
                        Vec::new(),
                        "response body exceeds the configured limit",
                    );
                    this.terminate();
                    Poll::Ready(Some(Err(error)))
                } else {
                    Poll::Ready(Some(Ok(chunk)))
                }
            }
        }
    }
}

impl Drop for TransportByteStream {
    fn drop(&mut self) {
        self.cancellation.cancel();
        self.terminate();
    }
}

/// Metadata and body for an established streaming response.
pub struct TransportStreamResponse {
    status: StatusCode,
    headers: ResponseHeaders,
    body: TransportByteStream,
    attempts: u8,
}

impl TransportStreamResponse {
    pub fn status(&self) -> StatusCode {
        self.status
    }

    pub fn headers(&self) -> &ResponseHeaders {
        &self.headers
    }

    pub fn attempts(&self) -> u8 {
        self.attempts
    }

    pub fn into_body(self) -> TransportByteStream {
        self.body
    }

    pub fn into_parts(self) -> (StatusCode, ResponseHeaders, TransportByteStream) {
        (self.status, self.headers, self.body)
    }
}

impl fmt::Debug for TransportStreamResponse {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("TransportStreamResponse")
            .field("status", &self.status)
            .field("headers", &self.headers)
            .field("body", &self.body)
            .field("attempts", &self.attempts)
            .finish()
    }
}

pub(crate) async fn run_controlled<F>(
    future: F,
    cancellation: &Cancellation,
    deadline: Option<Instant>,
) -> Result<F::Output, Error>
where
    F: Future,
{
    if cancellation.is_cancelled() {
        return Err(Error::cancelled("transport call was cancelled"));
    }
    if deadline.is_some_and(|deadline| deadline <= Instant::now()) {
        return Err(Error::new(ErrorKind::Timeout, "transport deadline elapsed"));
    }
    tokio::pin!(future);
    match deadline {
        Some(deadline) => {
            let sleep = tokio::time::sleep_until(deadline.into());
            tokio::pin!(sleep);
            tokio::select! {
                biased;
                _ = cancellation.cancelled() => Err(Error::cancelled("transport call was cancelled")),
                _ = &mut sleep => Err(Error::new(ErrorKind::Timeout, "transport deadline elapsed")),
                output = &mut future => Ok(output),
            }
        }
        None => {
            tokio::select! {
                biased;
                _ = cancellation.cancelled() => Err(Error::cancelled("transport call was cancelled")),
                output = &mut future => Ok(output),
            }
        }
    }
}

fn standard_retry_reason(status: StatusCode) -> Option<RetryReason> {
    match status {
        StatusCode::UNAUTHORIZED => Some(RetryReason::Unauthorized),
        StatusCode::TOO_MANY_REQUESTS => Some(RetryReason::RateLimited),
        StatusCode::REQUEST_TIMEOUT
        | StatusCode::TOO_EARLY
        | StatusCode::INTERNAL_SERVER_ERROR
        | StatusCode::BAD_GATEWAY
        | StatusCode::SERVICE_UNAVAILABLE
        | StatusCode::GATEWAY_TIMEOUT => Some(RetryReason::ServerUnavailable),
        status if status.as_u16() == 529 => Some(RetryReason::ServerUnavailable),
        _ => None,
    }
}

/// Return whether an HTTP rejection proves the server refused the request before
/// executing any non-idempotent side effect.
fn is_pre_execution_rejection(status: StatusCode, reason: RetryReason) -> bool {
    match reason {
        RetryReason::Unauthorized | RetryReason::RateLimited => true,
        RetryReason::ServerUnavailable => {
            matches!(
                status,
                StatusCode::TOO_EARLY | StatusCode::SERVICE_UNAVAILABLE
            ) || status.as_u16() == 529
        }
        RetryReason::Transport => false,
    }
}

fn merge_request_headers(
    default_headers: &crate::RequestHeaders,
    call_headers: &[(String, String)],
    plan_headers: &HeaderMap,
    limits: &TransportLimits,
) -> Result<HeaderMap, RequestBuildError> {
    let mut merged = default_headers.clone_inner();
    for (raw_name, raw_value) in call_headers {
        let name = HeaderName::from_bytes(raw_name.as_bytes())
            .map_err(|_| RequestBuildError::InvalidHeaderValue)?;
        if is_transport_controlled(&name) || is_common_credential_header(&name) {
            return Err(RequestBuildError::ProtectedHeader);
        }
        let value =
            HeaderValue::from_str(raw_value).map_err(|_| RequestBuildError::InvalidHeaderValue)?;
        merged.insert(name, value);
    }
    for (name, value) in plan_headers {
        merged.insert(name.clone(), value.clone());
    }
    if merged.len() > limits.max_header_count {
        return Err(RequestBuildError::TooManyHeaders);
    }
    if merged
        .values()
        .any(|value| value.as_bytes().len() > limits.max_header_value_bytes)
    {
        return Err(RequestBuildError::HeaderValueTooLarge);
    }
    Ok(merged)
}

/// Parse a standard HTTP `Retry-After` header value (delta-seconds or IMF-fixdate / HTTP-date).
///
/// Past HTTP-dates normalize to [`Duration::ZERO`]. Malformed or empty values return `None`.
pub fn parse_retry_after(value: &str) -> Option<Duration> {
    parse_retry_after_at(value, SystemTime::now())
}

fn parse_retry_after_at(value: &str, now: SystemTime) -> Option<Duration> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.bytes().all(|byte| byte.is_ascii_digit())
        && let Ok(seconds) = trimmed.parse::<u64>()
    {
        return Some(Duration::from_secs(seconds));
    }
    let retry_at = httpdate::parse_http_date(trimmed).ok()?;
    Some(retry_at.duration_since(now).unwrap_or_default())
}

/// Parse a `retry-after-ms` header value (unsigned integer milliseconds).
///
/// Empty, negative, fractional, or non-ASCII-digit values return `None`.
pub fn parse_retry_after_ms(value: &str) -> Option<Duration> {
    let trimmed = value.trim();
    if trimmed.is_empty() || !trimmed.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    trimmed.parse::<u64>().ok().map(Duration::from_millis)
}

/// Extract the bounded server retry-after hint from HTTP response headers for public diagnostics.
///
/// Prefers `retry-after-ms` when valid and within [`siumai_core::MAX_RETRY_AFTER_HINT`]
/// (matching OpenAI, Anthropic, and Azure sub-second hints), falling back to RFC 9110
/// `Retry-After`. Duplicate headers of the same name are accepted only when all values
/// parse cleanly and agree; conflicting or malformed duplicates return `None` for that header.
pub fn retry_after_from_headers(headers: &HeaderMap) -> Option<Duration> {
    let ms = unique_header_duration(headers, "retry-after-ms", parse_retry_after_ms)
        .filter(|duration| *duration <= siumai_core::MAX_RETRY_AFTER_HINT);
    if ms.is_some() {
        return ms;
    }
    let now = SystemTime::now();
    unique_header_duration(headers, RETRY_AFTER.as_str(), |value| {
        parse_retry_after_at(value, now)
    })
    .filter(|duration| *duration <= siumai_core::MAX_RETRY_AFTER_HINT)
}

fn unique_header_duration(
    headers: &HeaderMap,
    name: &str,
    parse: impl Fn(&str) -> Option<Duration>,
) -> Option<Duration> {
    let mut resolved: Option<Duration> = None;
    for value in headers.get_all(name) {
        let parsed = parse(value.to_str().ok()?)?;
        match resolved {
            Some(existing) if existing != parsed => return None,
            Some(_) => {}
            None => resolved = Some(parsed),
        }
    }
    resolved
}

/// Extract unclamped server retry advice for transport retry decisions so unusually large
/// delays (e.g. > 24h) are declined by `RetryLimit::ServerDelayPolicy` instead of falling
/// back to local exponential backoff.
fn retry_after(headers: &HeaderMap) -> Option<Duration> {
    let ms = unique_header_duration(headers, "retry-after-ms", parse_retry_after_ms);
    if ms.is_some() {
        return ms;
    }
    let now = SystemTime::now();
    unique_header_duration(headers, RETRY_AFTER.as_str(), |value| {
        parse_retry_after_at(value, now)
    })
}

pub(crate) fn effective_deadline(
    explicit: Option<Instant>,
    default_timeout: Duration,
) -> Option<Instant> {
    let default = Instant::now().checked_add(default_timeout);
    match (explicit, default) {
        (Some(explicit), Some(default)) => Some(explicit.min(default)),
        (Some(explicit), None) => Some(explicit),
        (None, default) => default,
    }
}

fn request_build_error(error: RequestBuildError) -> Error {
    Error::new(ErrorKind::InvalidInput, "provider request plan is invalid").with_source(error)
}

fn endpoint_runtime_error(error: crate::EndpointError) -> Error {
    Error::new(
        ErrorKind::Configuration,
        "provider endpoint failed security validation",
    )
    .with_source(error)
}

pub(crate) fn transport_source_error(error: reqwest::Error) -> Error {
    let kind = if error.is_timeout() {
        ErrorKind::Timeout
    } else {
        ErrorKind::Transport
    };
    Error::new(kind, "provider transport request failed").with_source(error.without_url())
}

pub(crate) fn response_limit_error(
    status: StatusCode,
    headers: &HeaderMap,
    partial_body: Vec<u8>,
    _detail: &'static str,
) -> Error {
    let diagnostics = headers_diagnostics(headers)
        .with_status(status.as_u16())
        .with_body_truncated(true);
    let raw_headers = headers
        .iter()
        .filter_map(|(name, value)| {
            value
                .to_str()
                .ok()
                .map(|value| (name.to_string(), value.to_owned()))
        })
        .collect::<BTreeMap<_, _>>();
    Error::new(
        ErrorKind::ResponseLimit,
        "provider response exceeded a transport limit",
    )
    .with_diagnostics(diagnostics)
    .with_sensitive_response(SensitiveResponse::new(raw_headers, partial_body))
}

pub(crate) fn bounded_body_prefix(
    current: &[u8],
    overflow: Option<&[u8]>,
    configured_maximum: usize,
) -> Vec<u8> {
    let overflow_length = overflow.map_or(0, <[u8]>::len);
    let maximum = ERROR_BODY_CAPTURE_BYTES.min(configured_maximum);
    let mut prefix = Vec::with_capacity(maximum.min(current.len().saturating_add(overflow_length)));
    let current_bytes = current.len().min(maximum);
    prefix.extend_from_slice(&current[..current_bytes]);
    if let Some(overflow) = overflow {
        let remaining = maximum.saturating_sub(prefix.len());
        prefix.extend_from_slice(&overflow[..overflow.len().min(remaining)]);
    }
    prefix
}

#[cfg(test)]
mod retry_after_tests {
    use super::*;

    #[test]
    fn retry_after_accepts_seconds_and_http_dates() {
        assert_eq!(parse_retry_after(" 3 "), Some(Duration::from_secs(3)));
        assert_eq!(parse_retry_after(""), None);
        assert_eq!(parse_retry_after("not-a-date"), None);

        let mut headers = HeaderMap::new();
        headers.insert(RETRY_AFTER, HeaderValue::from_static("3"));
        assert_eq!(retry_after(&headers), Some(Duration::from_secs(3)));

        let future = SystemTime::now() + Duration::from_secs(30);
        let formatted = httpdate::fmt_http_date(future);
        headers.insert(RETRY_AFTER, HeaderValue::from_str(&formatted).unwrap());
        let parsed = retry_after(&headers).unwrap();
        assert!(parsed <= Duration::from_secs(30));
        assert!(parsed >= Duration::from_secs(28));
        assert!(parse_retry_after(&formatted).unwrap() >= Duration::from_secs(28));
    }

    #[test]
    fn response_header_debug_redacts_names_and_values() {
        let mut headers = HeaderMap::new();
        headers.insert(
            HeaderName::from_static("x-canary-header-name"),
            HeaderValue::from_static("canary-header-value"),
        );
        headers.insert(RETRY_AFTER, HeaderValue::from_static("3"));
        headers.insert(
            HeaderName::from_static("x-request-id"),
            HeaderValue::from_static("request-1"),
        );
        headers.insert(
            HeaderName::from_static("x-ratelimit-api-key"),
            HeaderValue::from_static("sentinel-secret"),
        );
        let headers = ResponseHeaders::checked(headers, &TransportLimits::default()).unwrap();
        assert!(!format!("{headers:?}").contains("canary"));
        let diagnostics = headers.diagnostics();
        assert_eq!(diagnostics.retry_after(), Some(Duration::from_secs(3)));
        assert_eq!(diagnostics.request_id(), Some("request-1"));
        assert!(!format!("{diagnostics:?}").contains("sentinel-secret"));
        assert!(
            !serde_json::to_string(&diagnostics)
                .unwrap()
                .contains("sentinel-secret")
        );
    }

    #[test]
    fn retry_after_ms_precedence_duplicates_vendor_request_ids_and_529() {
        assert_eq!(
            parse_retry_after_ms(" 250 "),
            Some(Duration::from_millis(250))
        );
        assert_eq!(parse_retry_after_ms(""), None);
        assert_eq!(parse_retry_after_ms("-5"), None);
        assert_eq!(parse_retry_after_ms("1.5"), None);
        assert_eq!(parse_retry_after_ms("+5"), None);

        // retry-after-ms takes precedence over integer-rounded Retry-After
        let mut headers = HeaderMap::new();
        headers.insert(RETRY_AFTER, HeaderValue::from_static("2"));
        headers.insert(
            HeaderName::from_static("retry-after-ms"),
            HeaderValue::from_static("1500"),
        );
        assert_eq!(
            retry_after_from_headers(&headers),
            Some(Duration::from_millis(1500))
        );

        // Conflicting retry-after-ms falls back to valid Retry-After
        headers.append(
            HeaderName::from_static("retry-after-ms"),
            HeaderValue::from_static("2500"),
        );
        assert_eq!(
            retry_after_from_headers(&headers),
            Some(Duration::from_secs(2))
        );

        // Identical duplicate Retry-After values succeed; conflicting ones clear
        let mut dup = HeaderMap::new();
        dup.append(RETRY_AFTER, HeaderValue::from_static("5"));
        dup.append(RETRY_AFTER, HeaderValue::from_static("5"));
        assert_eq!(retry_after_from_headers(&dup), Some(Duration::from_secs(5)));
        dup.append(RETRY_AFTER, HeaderValue::from_static("9"));
        assert_eq!(retry_after_from_headers(&dup), None);

        // Vendor request IDs flow into headers_diagnostics & response_limit_error
        let mut goog = HeaderMap::new();
        goog.insert(
            HeaderName::from_static("x-goog-request-id"),
            HeaderValue::from_static("goog-req-1"),
        );
        goog.insert(RETRY_AFTER, HeaderValue::from_static("4"));
        let limit_err = response_limit_error(StatusCode::TOO_MANY_REQUESTS, &goog, Vec::new(), "");
        assert_eq!(limit_err.request_id(), Some("goog-req-1"));
        assert_eq!(limit_err.retry_after(), Some(Duration::from_secs(4)));

        let mut aws = HeaderMap::new();
        aws.insert(
            HeaderName::from_static("x-amzn-requestid"),
            HeaderValue::from_static("aws-req-1"),
        );
        assert_eq!(headers_diagnostics(&aws).request_id(), Some("aws-req-1"));

        // HTTP 529 (overloaded) is retryable as ServerUnavailable
        assert_eq!(
            standard_retry_reason(StatusCode::from_u16(529).unwrap()),
            Some(RetryReason::ServerUnavailable)
        );
    }
}

#[cfg(test)]
mod call_control_tests {
    use super::*;

    #[tokio::test]
    async fn expired_deadline_wins_over_an_immediately_ready_future() {
        let error = run_controlled(async { 42_u8 }, &Cancellation::new(), Some(Instant::now()))
            .await
            .unwrap_err();

        assert_eq!(error.kind(), ErrorKind::Timeout);
    }

    #[tokio::test]
    async fn pre_cancelled_call_wins_when_deadline_is_also_expired() {
        let cancellation = Cancellation::new();
        cancellation.cancel();
        let error = run_controlled(async { 42_u8 }, &cancellation, Some(Instant::now()))
            .await
            .unwrap_err();

        assert_eq!(error.kind(), ErrorKind::Cancelled);
    }
}

#[cfg(test)]
mod trusted_connect_tls_tests {
    use super::*;
    use std::net::SocketAddr;

    use async_trait::async_trait;
    use base64::Engine as _;
    use http::header::AUTHORIZATION;
    use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
    use tokio::net::TcpListener;
    use tokio::sync::oneshot;
    use tokio_rustls::TlsAcceptor;
    use tokio_rustls::rustls::ServerConfig;
    use tokio_rustls::rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer};

    use crate::{
        CredentialPatch, EndpointError, HttpTransportRoute, ProxyBasicCredential, ProxyEndpoint,
        Resolver,
    };

    // Offline `.example.test` certificate fixtures; these are not credentials.
    const TEST_CA_DER: &str = "MIIBpzCCAU2gAwIBAgIUbTYlr1376Yr/+ZGcs/7LTVRAn9owCgYIKoZIzj0EAwIwITEfMB0GA1UEAwwWU2l1bWFpIE9mZmxpbmUgVGVzdCBDQTAeFw0yNjA4MTcwNTQ5MzZaFw0zNjA4MTQwNTQ5MzZaMCExHzAdBgNVBAMMFlNpdW1haSBPZmZsaW5lIFRlc3QgQ0EwWTATBgcqhkjOPQIBBggqhkjOPQMBBwNCAATS9UwJf41omyTuG43+oHO6FXHq3G1Msddvu66IHfd3+PDaPqSiY8XDX+Ey5d3EAgKWxzILQUfOPT0QCt9RacK6o2MwYTAdBgNVHQ4EFgQUEpo8dhQlLwIWZeaCSQlAUGUGuu0wHwYDVR0jBBgwFoAUEpo8dhQlLwIWZeaCSQlAUGUGuu0wDwYDVR0TAQH/BAUwAwEB/zAOBgNVHQ8BAf8EBAMCAQYwCgYIKoZIzj0EAwIDSAAwRQIhAO8iTQUm3hTksiBftChN8ziP91dYm3pH5iYJyqa4e5pOAiBbPFSbx5UM0wSdVkmEYs7+B2Dw7gZBCoB1OwphmBlrLg==";
    const PROXY_CERT_DER: &str = "MIIB1zCCAXygAwIBAgIUeauQEUJf7Pl280FQrQf3FSHAFGYwCgYIKoZIzj0EAwIwITEfMB0GA1UEAwwWU2l1bWFpIE9mZmxpbmUgVGVzdCBDQTAeFw0yNjA4MTcwNTQ5MzZaFw0zNjA4MTQwNTQ5MzZaMB0xGzAZBgNVBAMMEnByb3h5LmV4YW1wbGUudGVzdDBZMBMGByqGSM49AgEGCCqGSM49AwEHA0IABJOBb+14giMbsCKDztTFG65FCL39GGl9sIl8C/I8AkR5aqjzEB1U9XtFjTHUeabjyodO5JTv3ZB/MhF+EQV6K/WjgZUwgZIwHQYDVR0RBBYwFIIScHJveHkuZXhhbXBsZS50ZXN0MAwGA1UdEwEB/wQCMAAwDgYDVR0PAQH/BAQDAgeAMBMGA1UdJQQMMAoGCCsGAQUFBwMBMB0GA1UdDgQWBBRFpAwYyf389PxKkdIFuETkW59wIzAfBgNVHSMEGDAWgBQSmjx2FCUvAhZl5oJJCUBQZQa67TAKBggqhkjOPQQDAgNJADBGAiEArYfyumOCRVrLAJosZ9O0ecknTdbOe3aCRbcthT7s58sCIQDuq995l+HAm+PoJsx0DhVeKpjPDDkJLuxT8/eOXLEMcg==";
    const PROXY_KEY_DER: &str = "MIGHAgEAMBMGByqGSM49AgEGCCqGSM49AwEHBG0wawIBAQQgYlViovjr5cdWq8MDvDUlYGhAPFNKp5+ExoX0wpYHyCqhRANCAASTgW/teIIjG7Aig87UxRuuRQi9/RhpfbCJfAvyPAJEeWqo8xAdVPV7RY0x1Hmm48qHTuSU792QfzIRfhEFeiv1";
    const PROVIDER_CERT_DER: &str = "MIIB3TCCAYKgAwIBAgIUeauQEUJf7Pl280FQrQf3FSHAFGcwCgYIKoZIzj0EAwIwITEfMB0GA1UEAwwWU2l1bWFpIE9mZmxpbmUgVGVzdCBDQTAeFw0yNjA4MTcwNTQ5MzZaFw0zNjA4MTQwNTQ5MzZaMCAxHjAcBgNVBAMMFXByb3ZpZGVyLmV4YW1wbGUudGVzdDBZMBMGByqGSM49AgEGCCqGSM49AwEHA0IABNrtKG7bQ83W+iw+kj39Wuwp5mE01ezAJbR+9NZeCTvg2YYMSmXnXwDniIviSyJwK3dh8MfSbUIx2GEs81eobQWjgZgwgZUwIAYDVR0RBBkwF4IVcHJvdmlkZXIuZXhhbXBsZS50ZXN0MAwGA1UdEwEB/wQCMAAwDgYDVR0PAQH/BAQDAgeAMBMGA1UdJQQMMAoGCCsGAQUFBwMBMB0GA1UdDgQWBBQ2L3md9NSIZIaY4RUoxlP0eziwaTAfBgNVHSMEGDAWgBQSmjx2FCUvAhZl5oJJCUBQZQa67TAKBggqhkjOPQQDAgNJADBGAiEAiU7zCZp7WT9f1w2OJ6z84Cj4Lo3yASg0RbqGucZTzrkCIQC9Q+REa8I+UT2EVXZl5JobOhaFxYvDrZmyKGZxBEdtiQ==";
    const PROVIDER_KEY_DER: &str = "MIGHAgEAMBMGByqGSM49AgEGCCqGSM49AwEHBG0wawIBAQQgw91aPqnWKZ/kNPOkZC8uPc/RncGLJZDegIMETxlFlTihRANCAATa7Shu20PN1vosPpI9/VrsKeZhNNXswCW0fvTWXgk74NmGDEpl518A54iL4ksicCt3YfDH0m1CMdhhLPNXqG0F";

    struct FixtureResolver(SocketAddr);

    #[async_trait]
    impl Resolver for FixtureResolver {
        async fn resolve(&self, _host: &str, _port: u16) -> Result<Vec<SocketAddr>, EndpointError> {
            Ok(vec![self.0])
        }
    }

    struct ProviderBearerAuth;

    #[async_trait]
    impl AuthApplier for ProviderBearerAuth {
        async fn apply(
            &self,
            _context: AuthContext<'_>,
            _refresh: AuthRefresh,
        ) -> Result<CredentialPatch, Error> {
            CredentialPatch::new()
                .try_insert(
                    AUTHORIZATION,
                    HeaderValue::from_static("Bearer provider-secret"),
                )
                .and_then(|patch| patch.try_insert_query("key", "provider-query-secret"))
                .map_err(|_| {
                    Error::new(
                        ErrorKind::Authentication,
                        "provider credential construction failed",
                    )
                })
        }
    }

    #[tokio::test]
    async fn trusted_connect_preserves_nested_tls_and_credential_phases() {
        let (proxy_address, server) = spawn_nested_tls_proxy(b"ok").await;
        let proxy = ProxyEndpoint::local_explicit(format!(
            "https://proxy.example.test:{}",
            proxy_address.port()
        ))
        .unwrap();
        let route = HttpTransportRoute::trusted_connect(proxy)
            .with_basic_auth(ProxyBasicCredential::new("proxy-user", "proxy-secret").unwrap())
            .unwrap();
        let transport = test_transport(
            proxy_address,
            route,
            TransportLimits::default(),
            Arc::new(ProviderBearerAuth),
        );
        let response = tokio::time::timeout(
            Duration::from_secs(2),
            transport.execute(
                RequestPlan::new(Method::GET, crate::RequestTarget::new("models").unwrap()),
                CallOptions::default(),
            ),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(response.body(), &Bytes::from_static(b"ok"));

        let (connect, provider_request) = server.await.unwrap();
        assert!(connect.starts_with("CONNECT provider.example.test:443 HTTP/1.1\r\n"));
        assert_eq!(
            header(&connect, "proxy-authorization"),
            Some("Basic cHJveHktdXNlcjpwcm94eS1zZWNyZXQ=")
        );
        assert!(header(&connect, "authorization").is_none());
        assert!(!connect.contains("provider-query-secret"));

        assert!(
            provider_request.starts_with("GET /v1/models?key=provider-query-secret HTTP/1.1\r\n")
        );
        assert_eq!(
            header(&provider_request, "authorization"),
            Some("Bearer provider-secret")
        );
        assert!(header(&provider_request, "proxy-authorization").is_none());
    }

    #[tokio::test]
    async fn trusted_connect_preserves_provider_response_bounds() {
        let (proxy_address, server) = spawn_nested_tls_proxy(b"provider-response-secret").await;
        let proxy = ProxyEndpoint::local_explicit(format!(
            "https://proxy.example.test:{}",
            proxy_address.port()
        ))
        .unwrap();
        let route = HttpTransportRoute::trusted_connect(proxy);
        let transport = test_transport(
            proxy_address,
            route,
            TransportLimits {
                max_response_bytes: 4,
                ..TransportLimits::default()
            },
            Arc::new(NoAuth),
        );
        let error = transport
            .execute(
                RequestPlan::new(Method::GET, crate::RequestTarget::new("models").unwrap()),
                CallOptions::default(),
            )
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::ResponseLimit);
        for surface in [format!("{error:?}"), error.to_string()] {
            assert!(!surface.contains("provider-response-secret"));
            assert!(!surface.contains("provider.example.test"));
            assert!(!surface.contains("proxy.example.test"));
        }

        let (connect, provider_request) = server.await.unwrap();
        assert!(connect.starts_with("CONNECT provider.example.test:443 HTTP/1.1\r\n"));
        assert!(provider_request.starts_with("GET /v1/models HTTP/1.1\r\n"));
    }

    #[tokio::test]
    async fn trusted_connect_preserves_the_shared_admission_bound() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let proxy_address = listener.local_addr().unwrap();
        let (connect_sender, connect_receiver) = oneshot::channel();
        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let connect = read_http_head(&mut socket).await;
            let _ = connect_sender.send(connect);
            let mut byte = [0_u8; 1];
            while socket.read(&mut byte).await.unwrap_or(0) != 0 {}
        });
        let proxy = ProxyEndpoint::local_explicit(format!(
            "http://proxy.example.test:{}",
            proxy_address.port()
        ))
        .unwrap();
        let limits = TransportLimits {
            max_idle_connections_per_host: 1,
            max_in_flight_requests: 1,
            max_queued_requests: 1,
            ..TransportLimits::default()
        };
        let transport = ProviderTransport::builder(
            EndpointConfig::public_custom("https://provider.example.test/v1").unwrap(),
        )
        .with_resolver(Arc::new(FixtureResolver(proxy_address)))
        .with_http_transport_settings(
            ProviderHttpTransportSettings::default()
                .with_limits(limits)
                .unwrap()
                .with_route(HttpTransportRoute::trusted_connect(proxy))
                .unwrap(),
        )
        .build()
        .unwrap();

        let first_cancellation = Cancellation::new();
        let first = {
            let transport = transport.clone();
            let cancellation = first_cancellation.clone();
            tokio::spawn(async move {
                transport
                    .execute(
                        RequestPlan::new(Method::GET, crate::RequestTarget::new("first").unwrap()),
                        CallOptions::default().with_cancellation(cancellation),
                    )
                    .await
            })
        };
        let connect = tokio::time::timeout(Duration::from_secs(1), connect_receiver)
            .await
            .unwrap()
            .unwrap();
        assert!(connect.starts_with("CONNECT provider.example.test:443 HTTP/1.1\r\n"));

        let second_cancellation = Cancellation::new();
        let second = {
            let transport = transport.clone();
            let cancellation = second_cancellation.clone();
            tokio::spawn(async move {
                transport
                    .execute(
                        RequestPlan::new(Method::GET, crate::RequestTarget::new("second").unwrap()),
                        CallOptions::default().with_cancellation(cancellation),
                    )
                    .await
            })
        };
        tokio::time::timeout(Duration::from_secs(1), async {
            while transport.inner.admission.available_permits() != 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("the queued call must consume the only queue permit");

        let error = transport
            .execute(
                RequestPlan::new(Method::GET, crate::RequestTarget::new("third").unwrap()),
                CallOptions::default(),
            )
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Transport);
        assert_eq!(error.message(), "transport request queue is full");
        for surface in [format!("{error:?}"), error.to_string()] {
            assert!(!surface.contains("provider.example.test"));
            assert!(!surface.contains("proxy.example.test"));
        }

        second_cancellation.cancel();
        assert_eq!(
            second.await.unwrap().unwrap_err().kind(),
            ErrorKind::Cancelled
        );
        first_cancellation.cancel();
        assert_eq!(
            first.await.unwrap().unwrap_err().kind(),
            ErrorKind::Cancelled
        );
        tokio::time::timeout(Duration::from_secs(1), server)
            .await
            .unwrap()
            .unwrap();
    }

    async fn spawn_nested_tls_proxy(
        provider_body: &'static [u8],
    ) -> (SocketAddr, tokio::task::JoinHandle<(String, String)>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let proxy_address = listener.local_addr().unwrap();
        let proxy_acceptor = tls_acceptor(PROXY_CERT_DER, PROXY_KEY_DER);
        let provider_acceptor = tls_acceptor(PROVIDER_CERT_DER, PROVIDER_KEY_DER);
        let server = tokio::spawn(async move {
            let (socket, _) = listener.accept().await.unwrap();
            let mut proxy_tls = proxy_acceptor.accept(socket).await.unwrap();
            let connect = read_http_head(&mut proxy_tls).await;
            proxy_tls
                .write_all(b"HTTP/1.1 200 Connection Established\r\n\r\n")
                .await
                .unwrap();

            let mut provider_tls = provider_acceptor.accept(proxy_tls).await.unwrap();
            let provider_request = read_http_head(&mut provider_tls).await;
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                provider_body.len()
            );
            provider_tls.write_all(response.as_bytes()).await.unwrap();
            provider_tls.write_all(provider_body).await.unwrap();
            (connect, provider_request)
        });
        (proxy_address, server)
    }

    fn test_transport(
        proxy_address: SocketAddr,
        route: HttpTransportRoute,
        limits: TransportLimits,
        auth: Arc<dyn AuthApplier>,
    ) -> ProviderTransport {
        let settings = ProviderHttpTransportSettings::default()
            .with_limits(limits.clone())
            .unwrap()
            .with_route(route)
            .unwrap();
        let builder =
            guarded_client_builder(Duration::from_secs(2), Duration::from_secs(2), &limits)
                .tls_certs_only([reqwest::Certificate::from_der(&decode(TEST_CA_DER)).unwrap()]);
        let client = HttpRouteReqwestClient::build(
            settings.route(),
            builder,
            Some(&EndpointConfig::public_custom("https://provider.example.test/v1").unwrap()),
            Arc::new(FixtureResolver(proxy_address)),
        )
        .unwrap();
        ProviderTransport {
            inner: Arc::new(TransportInner {
                endpoint: EndpointConfig::public_custom("https://provider.example.test/v1")
                    .unwrap(),
                auth,
                retry_classifier: Arc::new(NoAdditionalRetryClassifier),
                http_transport_settings: settings,
                client,
                admission: Arc::new(Semaphore::new(
                    limits.max_in_flight_requests + limits.max_queued_requests,
                )),
                in_flight: Arc::new(Semaphore::new(limits.max_in_flight_requests)),
                buffered_response_bytes: Arc::new(AtomicUsize::new(0)),
            }),
        }
    }

    fn tls_acceptor(certificate: &str, private_key: &str) -> TlsAcceptor {
        let certificate = CertificateDer::from(decode(certificate));
        let private_key = PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(decode(private_key)));
        let config = ServerConfig::builder_with_provider(
            tokio_rustls::rustls::crypto::aws_lc_rs::default_provider().into(),
        )
        .with_safe_default_protocol_versions()
        .unwrap()
        .with_no_client_auth()
        .with_single_cert(vec![certificate], private_key)
        .unwrap();
        TlsAcceptor::from(Arc::new(config))
    }

    fn decode(value: &str) -> Vec<u8> {
        base64::engine::general_purpose::STANDARD
            .decode(value)
            .or_else(|_| base64::engine::general_purpose::STANDARD_NO_PAD.decode(value))
            .unwrap()
    }

    async fn read_http_head<S>(stream: &mut S) -> String
    where
        S: AsyncRead + AsyncWrite + Unpin,
    {
        let mut bytes = Vec::new();
        loop {
            if let Some(end) = bytes.windows(4).position(|window| window == b"\r\n\r\n") {
                return String::from_utf8(bytes[..end + 4].to_vec()).unwrap();
            }
            assert!(
                bytes.len() <= 16 * 1024,
                "fixture HTTP head exceeded its bound"
            );
            let mut chunk = [0_u8; 1024];
            let read = stream.read(&mut chunk).await.unwrap();
            assert!(read > 0, "fixture connection ended before the HTTP head");
            bytes.extend_from_slice(&chunk[..read]);
        }
    }

    fn header<'a>(head: &'a str, expected: &str) -> Option<&'a str> {
        head.lines().skip(1).find_map(|line| {
            let (name, value) = line.split_once(':')?;
            name.eq_ignore_ascii_case(expected).then(|| value.trim())
        })
    }

    #[tokio::test]
    async fn system_proxy_routes_through_configured_env_proxy() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let proxy_address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let head = read_http_head(&mut socket).await;
            let body = br#"{"ok":true}"#;
            let response = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            socket.write_all(response.as_bytes()).await.unwrap();
            socket.write_all(body).await.unwrap();
            head
        });

        let endpoint = EndpointConfig::local_explicit("http://localhost:19999/v1").unwrap();
        let limits = TransportLimits::default();
        let env = ProxyEnvSnapshot {
            http_proxy: Some(format!("http://{}", proxy_address)),
            https_proxy: None,
            all_proxy: None,
            no_proxy: None,
        };
        let client = HttpRouteReqwestClient::build_with_proxy_env(
            &HttpTransportRoute::SystemProxy,
            guarded_client_builder(Duration::from_secs(2), Duration::from_secs(2), &limits),
            Some(&endpoint),
            Arc::new(FixtureResolver(proxy_address)),
            &env,
        )
        .unwrap();

        let transport = ProviderTransport {
            inner: Arc::new(TransportInner {
                endpoint,
                auth: Arc::new(NoAuth),
                retry_classifier: Arc::new(NoAdditionalRetryClassifier),
                http_transport_settings: ProviderHttpTransportSettings::default(),
                client,
                admission: Arc::new(Semaphore::new(4)),
                in_flight: Arc::new(Semaphore::new(4)),
                buffered_response_bytes: Arc::new(AtomicUsize::new(0)),
            }),
        };

        let response = transport
            .execute(
                RequestPlan::new(Method::GET, crate::RequestTarget::new("models").unwrap()),
                CallOptions::default(),
            )
            .await
            .unwrap();
        assert_eq!(response.status, http::StatusCode::OK);
        let head = server.await.unwrap();
        assert!(
            head.starts_with("GET http://localhost:19999/v1/models HTTP/1.1\r\n"),
            "expected proxied absolute-form HTTP request, got: {head}"
        );
    }

    #[tokio::test]
    async fn system_proxy_enforces_public_custom_dns_guard_when_connecting_directly() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let loopback_address = listener.local_addr().unwrap();
        let endpoint = EndpointConfig::public_custom("https://provider.example.test/v1").unwrap();
        let limits = TransportLimits::default();

        // Both no-proxy env and NO_PROXY match must connect directly WITH GuardedDnsResolver.
        for env in [
            ProxyEnvSnapshot::default(),
            ProxyEnvSnapshot {
                https_proxy: Some("http://127.0.0.1:10809".to_string()),
                no_proxy: Some(".example.test".to_string()),
                ..ProxyEnvSnapshot::default()
            },
        ] {
            let client = HttpRouteReqwestClient::build_with_proxy_env(
                &HttpTransportRoute::SystemProxy,
                guarded_client_builder(Duration::from_secs(2), Duration::from_secs(2), &limits),
                Some(&endpoint),
                Arc::new(FixtureResolver(loopback_address)),
                &env,
            )
            .unwrap();
            assert!(
                client.network_endpoint.is_some(),
                "direct fallback must retain network_endpoint peer validation"
            );
            let transport = ProviderTransport {
                inner: Arc::new(TransportInner {
                    endpoint: endpoint.clone(),
                    auth: Arc::new(NoAuth),
                    retry_classifier: Arc::new(NoAdditionalRetryClassifier),
                    http_transport_settings: ProviderHttpTransportSettings::default(),
                    client,
                    admission: Arc::new(Semaphore::new(4)),
                    in_flight: Arc::new(Semaphore::new(4)),
                    buffered_response_bytes: Arc::new(AtomicUsize::new(0)),
                }),
            };
            let error = transport
                .execute(
                    RequestPlan::new(Method::GET, crate::RequestTarget::new("models").unwrap()),
                    CallOptions::default(),
                )
                .await
                .unwrap_err();
            assert_eq!(error.kind(), ErrorKind::Transport);
        }
    }

    #[tokio::test]
    async fn custom_client_conflicts_with_strict_direct_and_customizer_preserves_no_redirect() {
        let raw_client = reqwest::Client::new();

        // Both setter orders reject combining custom_client with Direct / strict_direct.
        assert_eq!(
            ProviderHttpTransportSettings::strict_direct()
                .with_trusted_client(crate::TrustedHttpClient::new(raw_client.clone()))
                .unwrap_err(),
            TransportConfigError::CustomClientConflictsWithDirectRoute
        );
        assert_eq!(
            ProviderHttpTransportSettings::default()
                .with_trusted_client(crate::TrustedHttpClient::new(raw_client.clone()))
                .unwrap()
                .with_route(HttpTransportRoute::Direct)
                .unwrap_err(),
            TransportConfigError::CustomClientConflictsWithDirectRoute
        );
        assert_eq!(
            ProviderHttpTransportSettings::strict_direct()
                .with_tls_config(crate::HttpClientTlsConfig::new())
                .unwrap()
                .with_trusted_client(crate::TrustedHttpClient::new(raw_client))
                .unwrap_err(),
            TransportConfigError::CustomClientConflictsWithTlsConfig
        );

        // HttpClientTlsConfig preserves Policy::none() and never follows redirects.
        let redirect_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let redirect_addr = redirect_listener.local_addr().unwrap();
        let sink_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let sink_addr = sink_listener.local_addr().unwrap();

        let redirect_server = tokio::spawn(async move {
            let (mut socket, _) = redirect_listener.accept().await.unwrap();
            let _ = read_http_head(&mut socket).await;
            let response = format!(
                "HTTP/1.1 302 Found\r\nLocation: http://{}/stolen\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                sink_addr
            );
            socket.write_all(response.as_bytes()).await.unwrap();
        });

        let settings = ProviderHttpTransportSettings::strict_direct()
            .with_tls_config(
                crate::HttpClientTlsConfig::new().with_pool_idle_timeout(Duration::from_secs(30)),
            )
            .unwrap();
        let endpoint =
            EndpointConfig::local_explicit(format!("http://127.0.0.1:{}/v1", redirect_addr.port()))
                .unwrap();
        let transport = ProviderTransport::builder(endpoint)
            .with_http_transport_settings(settings)
            .build()
            .unwrap();

        let response = transport
            .execute(
                RequestPlan::new(Method::GET, crate::RequestTarget::new("models").unwrap()),
                CallOptions::default(),
            )
            .await
            .unwrap();
        assert_eq!(response.status, http::StatusCode::FOUND);
        redirect_server.await.unwrap();
        assert!(
            tokio::time::timeout(Duration::from_millis(50), sink_listener.accept())
                .await
                .is_err(),
            "redirect target must never be contacted"
        );
    }

    #[test]
    fn public_or_loopback_recognizes_all_loopback_ips_and_rejects_spoofs() {
        use crate::{EndpointPolicy, LocalNetworkGrant};

        assert_eq!(
            EndpointConfig::public_or_loopback("http://127.0.0.2:11434/v1")
                .unwrap()
                .policy(),
            EndpointPolicy::LocalExplicit(LocalNetworkGrant::Loopback)
        );
        assert_eq!(
            EndpointConfig::public_or_loopback("http://[::1]:11434/v1")
                .unwrap()
                .policy(),
            EndpointPolicy::LocalExplicit(LocalNetworkGrant::Loopback)
        );
        assert_eq!(
            EndpointConfig::public_or_loopback("http://localhost:11434/v1")
                .unwrap()
                .policy(),
            EndpointPolicy::LocalExplicit(LocalNetworkGrant::Loopback)
        );
        assert_eq!(
            EndpointConfig::public_or_loopback("https://api.example.com/v1")
                .unwrap()
                .policy(),
            EndpointPolicy::PublicCustom
        );
        assert!(EndpointConfig::public_or_loopback("http://localhost.evil.test/v1").is_err());
        assert!(EndpointConfig::public_or_loopback("http://user:pass@127.0.0.1:11434/v1").is_err());
    }

    #[test]
    fn system_proxy_cgi_guard_and_ipv6_no_proxy_matching() {
        // In CGI environments (REQUEST_METHOD set), untrusted HTTP_PROXY is ignored for HTTP.
        let cgi_env = ProxyEnvSnapshot::from_lookup(true, |name| match name {
            "HTTP_PROXY" | "http_proxy" => Some("http://attacker.example:8080".to_string()),
            "HTTPS_PROXY" => Some("http://trusted-https-proxy:8080".to_string()),
            _ => None,
        });
        let http_target = reqwest::Url::parse("http://api.example.com/v1").unwrap();
        let https_target = reqwest::Url::parse("https://api.example.com/v1").unwrap();
        assert_eq!(cgi_env.resolve_proxy_for(&http_target), None);
        assert_eq!(
            cgi_env.resolve_proxy_for(&https_target),
            Some("http://trusted-https-proxy:8080")
        );

        let cgi_explicit = ProxyEnvSnapshot::from_lookup(true, |name| match name {
            "HTTP_PROXY" => Some("http://attacker.example:8080".to_string()),
            "CGI_HTTP_PROXY" => Some("http://deploy-proxy:8080".to_string()),
            _ => None,
        });
        assert_eq!(
            cgi_explicit.resolve_proxy_for(&http_target),
            Some("http://deploy-proxy:8080")
        );

        // NO_PROXY matches expanded IPv6 against compressed ::1 (with and without brackets/port).
        let ipv6_target = reqwest::Url::parse("http://[::1]:11434/v1").unwrap();
        for no_proxy in [
            "0:0:0:0:0:0:0:1",
            "[0:0:0:0:0:0:0:1]:11434",
            "::1",
            "[::1]:11434",
        ] {
            let env = ProxyEnvSnapshot {
                http_proxy: Some("http://127.0.0.1:10809".to_string()),
                no_proxy: Some(no_proxy.to_string()),
                ..ProxyEnvSnapshot::default()
            };
            assert_eq!(
                env.resolve_proxy_for(&ipv6_target),
                None,
                "expected NO_PROXY={no_proxy} to match {ipv6_target}"
            );
        }
        // Mismatched port in NO_PROXY does not match.
        let wrong_port = ProxyEnvSnapshot {
            http_proxy: Some("http://127.0.0.1:10809".to_string()),
            no_proxy: Some("[0:0:0:0:0:0:0:1]:9999".to_string()),
            ..ProxyEnvSnapshot::default()
        };
        assert_eq!(
            wrong_port.resolve_proxy_for(&ipv6_target),
            Some("http://127.0.0.1:10809")
        );
    }

    #[tokio::test]
    async fn aggregate_buffered_response_limit_blocks_concurrent_overflow_and_releases_on_cancel() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let (first_chunk_sent, first_chunk_ready) = oneshot::channel();
        let (release_first_tx, release_first_rx) = oneshot::channel::<()>();

        let server = tokio::spawn(async move {
            // Connection 1: send 80 bytes chunked and pause so bytes stay buffered in flight.
            let (mut s1, _) = listener.accept().await.unwrap();
            let _ = read_http_head(&mut s1).await;
            s1.write_all(
                b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n50\r\n",
            )
            .await
            .unwrap();
            s1.write_all(&[b'a'; 80]).await.unwrap();
            s1.write_all(b"\r\n").await.unwrap();
            let _ = first_chunk_sent.send(());

            // Connection 2: immediately send 50 bytes, exceeding aggregate cap (100 bytes).
            let (mut s2, _) = listener.accept().await.unwrap();
            let _ = read_http_head(&mut s2).await;
            s2.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 50\r\nConnection: close\r\n\r\n")
                .await
                .unwrap();
            let _ = s2.write_all(&[b'b'; 50]).await;

            let _ = release_first_rx.await;

            // Connection 3: after cancellation frees the 80 bytes, a 90-byte response succeeds.
            let (mut s3, _) = listener.accept().await.unwrap();
            let _ = read_http_head(&mut s3).await;
            s3.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 90\r\nConnection: close\r\n\r\n")
                .await
                .unwrap();
            s3.write_all(&[b'c'; 90]).await.unwrap();
        });

        let limits = TransportLimits {
            max_response_bytes: 100,
            max_total_buffered_response_bytes: 100,
            max_idle_connections_per_host: 4,
            max_in_flight_requests: 4,
            max_queued_requests: 4,
            ..TransportLimits::default()
        };
        let endpoint =
            EndpointConfig::local_explicit(format!("http://127.0.0.1:{}/v1", address.port()))
                .unwrap();
        let transport = ProviderTransport::builder(endpoint)
            .with_http_transport_settings(
                ProviderHttpTransportSettings::strict_direct()
                    .with_limits(limits)
                    .unwrap(),
            )
            .build()
            .unwrap();

        let first_cancel = Cancellation::new();
        let first_handle = tokio::spawn({
            let transport = transport.clone();
            let cancel = first_cancel.clone();
            async move {
                transport
                    .execute(
                        RequestPlan::new(Method::GET, crate::RequestTarget::new("one").unwrap()),
                        CallOptions::default().with_cancellation(cancel),
                    )
                    .await
            }
        });
        first_chunk_ready.await.unwrap();
        tokio::time::timeout(Duration::from_secs(1), async {
            while transport
                .inner
                .buffered_response_bytes
                .load(Ordering::Acquire)
                < 80
            {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("first call must reserve 80 buffered bytes");

        let second_error = transport
            .execute(
                RequestPlan::new(Method::GET, crate::RequestTarget::new("two").unwrap()),
                CallOptions::default(),
            )
            .await
            .unwrap_err();
        assert_eq!(second_error.kind(), ErrorKind::ResponseLimit);

        first_cancel.cancel();
        assert_eq!(
            first_handle.await.unwrap().unwrap_err().kind(),
            ErrorKind::Cancelled
        );
        assert_eq!(
            transport
                .inner
                .buffered_response_bytes
                .load(Ordering::Acquire),
            0
        );
        let _ = release_first_tx.send(());

        let third = transport
            .execute(
                RequestPlan::new(Method::GET, crate::RequestTarget::new("three").unwrap()),
                CallOptions::default(),
            )
            .await
            .unwrap();
        assert_eq!(third.body().len(), 90);
        assert_eq!(
            transport
                .inner
                .buffered_response_bytes
                .load(Ordering::Acquire),
            0
        );
        server.await.unwrap();
    }

    #[tokio::test]
    async fn transport_source_error_strips_query_credentials_from_error_chain() {
        use std::error::Error as StdError;

        struct QueryAuth;

        #[async_trait]
        impl AuthApplier for QueryAuth {
            async fn apply(
                &self,
                _context: AuthContext<'_>,
                _refresh: AuthRefresh,
            ) -> Result<CredentialPatch, Error> {
                CredentialPatch::new()
                    .try_insert_query("key", "query-secret-canary")
                    .map_err(request_build_error)
            }
        }

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut stream, _) = tokio::time::timeout(Duration::from_secs(2), listener.accept())
                .await
                .expect("local fixture accepted connection before timeout")
                .expect("accept succeeded");
            let mut buf = [0u8; 512];
            let read = tokio::time::timeout(
                Duration::from_secs(2),
                tokio::io::AsyncReadExt::read(&mut stream, &mut buf),
            )
            .await
            .expect("request head arrived before timeout")
            .expect("request head read succeeded");
            let request_head = String::from_utf8_lossy(&buf[..read]);
            assert!(
                request_head.contains("query-secret-canary"),
                "expected query credential on wire before closing socket"
            );
            drop(stream);
        });
        let transport = ProviderTransport::builder(
            EndpointConfig::local_explicit(format!("http://{address}")).unwrap(),
        )
        .with_auth(Arc::new(QueryAuth))
        .with_http_transport_settings(ProviderHttpTransportSettings::strict_direct())
        .build()
        .unwrap();
        let error = transport
            .execute(
                RequestPlan::new(Method::GET, crate::RequestTarget::new("v1/test").unwrap()),
                CallOptions::default().without_retry(),
            )
            .await
            .unwrap_err();
        server.await.unwrap();
        assert_eq!(error.kind(), ErrorKind::Transport);
        assert!(error.source().is_some());
        let rendered = format!("{error:?} {error}");
        assert!(!rendered.contains("query-secret-canary"));
        let mut cursor = error.source();
        while let Some(source) = cursor {
            let source_text = format!("{source:?} {source}");
            assert!(!source_text.contains("query-secret-canary"));
            cursor = source.source();
        }
        let sensitive = error.sensitive_source().unwrap().expose();
        assert!(!format!("{sensitive:?} {sensitive}").contains("query-secret-canary"));
        let mut sensitive_cursor = sensitive.source();
        while let Some(source) = sensitive_cursor {
            let source_text = format!("{source:?} {source}");
            assert!(!source_text.contains("query-secret-canary"));
            sensitive_cursor = source.source();
        }
    }
}
