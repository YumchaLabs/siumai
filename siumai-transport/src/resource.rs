//! Structurally unauthenticated resource downloads with per-hop validation.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::io::Read;
use std::sync::Arc;
use std::time::{Duration, Instant};

use base64::read::DecoderReader;
use bytes::{Bytes, BytesMut};
use futures_util::StreamExt;
use http::header::{CONTENT_LENGTH, CONTENT_TYPE, HeaderMap, LOCATION};
use reqwest::Url;
use sha2::{Digest, Sha256};
use siumai_core::{Cancellation, Error, ErrorKind, SensitiveResponse};
use thiserror::Error;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use crate::endpoint::{EndpointConfig, Resolver, SystemResolver};
use crate::transport::{
    ResponseHeaders, bounded_body_prefix, build_guarded_client, effective_deadline,
    response_limit_error, run_controlled, transport_source_error,
};
use crate::{
    EndpointError, EndpointPolicy, LocalNetworkGrant, TransportConfigError, TransportLimits,
};

const MAX_NETWORK_RESOURCE_URL_BYTES: usize = 16 * 1024;
const MAX_DATA_RESOURCE_URL_BYTES: usize = 256 * 1024 * 1024;
const DATA_URL_METADATA_BYTES: usize = 1024;
const DECODE_CHECK_BYTES: usize = 64 * 1024;
const ERROR_BODY_CAPTURE_BYTES: usize = 64 * 1024;
const DEFAULT_DOWNLOAD_TIMEOUT: Duration = Duration::from_secs(5 * 60);

fn is_data_url(value: &str) -> bool {
    value
        .get(.."data:".len())
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("data:"))
}

fn parses_as_data_url(value: &str) -> bool {
    if value.len() > MAX_NETWORK_RESOURCE_URL_BYTES {
        return is_data_url(value);
    }
    // The URL parser trims leading C0 controls and spaces and ignores tabs and newlines.
    let mut bytes = value
        .trim_start_matches(|ch| ch <= ' ')
        .bytes()
        .filter(|byte| !matches!(byte, b'\t' | b'\r' | b'\n'));
    b"data:".iter().all(|expected| {
        bytes
            .next()
            .is_some_and(|byte| byte.eq_ignore_ascii_case(expected))
    })
}

/// Invalid resource URL. Raw URLs are intentionally absent from diagnostics.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum ResourceUrlError {
    #[error("resource URL is invalid")]
    Invalid,
    #[error("resource URL scheme is not allowed")]
    SchemeNotAllowed,
    #[error("resource URL exceeds the hard input limit")]
    TooLong,
    #[error("resource URL failed endpoint security validation")]
    Endpoint,
}

/// Validated public/local network resource or bounded-at-read inline data URL.
#[derive(Clone)]
pub struct ResourceUrl {
    url: Url,
    policy: EndpointPolicy,
}

impl ResourceUrl {
    pub fn public(value: impl AsRef<str>) -> Result<Self, ResourceUrlError> {
        Self::new(value.as_ref(), EndpointPolicy::PublicCustom)
    }

    pub fn local_explicit(value: impl AsRef<str>) -> Result<Self, ResourceUrlError> {
        Self::new(
            value.as_ref(),
            EndpointPolicy::LocalExplicit(LocalNetworkGrant::Loopback),
        )
    }

    pub fn private_network_explicit(value: impl AsRef<str>) -> Result<Self, ResourceUrlError> {
        Self::new(
            value.as_ref(),
            EndpointPolicy::LocalExplicit(LocalNetworkGrant::PrivateNetwork),
        )
    }

    pub fn link_local_explicit(value: impl AsRef<str>) -> Result<Self, ResourceUrlError> {
        Self::new(
            value.as_ref(),
            EndpointPolicy::LocalExplicit(LocalNetworkGrant::LinkLocal),
        )
    }

    /// Construct a resource URL explicitly authorized for RFC 6598 shared address space.
    ///
    /// Redirects remain bound to the exact original origin. Cleartext HTTP is a
    /// caller-selected local-network risk; prefer HTTPS whenever the relay supports it.
    pub fn shared_address_space_explicit(value: impl AsRef<str>) -> Result<Self, ResourceUrlError> {
        Self::new(
            value.as_ref(),
            EndpointPolicy::LocalExplicit(LocalNetworkGrant::SharedAddressSpace),
        )
    }

    fn new(value: &str, policy: EndpointPolicy) -> Result<Self, ResourceUrlError> {
        if !matches!(
            &policy,
            EndpointPolicy::PublicCustom | EndpointPolicy::LocalExplicit(_)
        ) {
            return Err(ResourceUrlError::Endpoint);
        }
        let is_data = is_data_url(value);
        let maximum = if is_data {
            MAX_DATA_RESOURCE_URL_BYTES
        } else {
            MAX_NETWORK_RESOURCE_URL_BYTES
        };
        if value.len() > maximum {
            return Err(ResourceUrlError::TooLong);
        }
        if is_data && !value.is_ascii() {
            return Err(ResourceUrlError::Invalid);
        }
        let url = Url::parse(value).map_err(|_| ResourceUrlError::Invalid)?;
        if url.scheme() == "data" {
            if url.fragment().is_some() {
                return Err(ResourceUrlError::Invalid);
            }
            return Ok(Self { url, policy });
        }
        if !matches!(url.scheme(), "http" | "https")
            || matches!(
                policy,
                EndpointPolicy::Official(_) | EndpointPolicy::PublicCustom
            ) && url.scheme() != "https"
        {
            return Err(ResourceUrlError::SchemeNotAllowed);
        }
        EndpointConfig::new(value, policy.clone()).map_err(|_| ResourceUrlError::Endpoint)?;
        Ok(Self { url, policy })
    }

    pub fn scheme(&self) -> &str {
        self.url.scheme()
    }

    /// Explicit access for callers that must persist provenance. Avoid logging
    /// the result because network URLs may have signed query parameters.
    pub fn expose(&self) -> &Url {
        &self.url
    }
}

impl fmt::Debug for ResourceUrl {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ResourceUrl")
            .field("scheme", &self.url.scheme())
            .field("policy", &self.policy)
            .field("url", &"[REDACTED]")
            .finish()
    }
}

/// Cancellation, deadline, and byte limit for one resource fetch.
#[derive(Clone, Default)]
pub struct ResourceDownloadOptions {
    deadline: Option<Instant>,
    cancellation: Cancellation,
    max_bytes: Option<usize>,
}

impl ResourceDownloadOptions {
    pub fn with_deadline(mut self, deadline: Instant) -> Self {
        self.deadline = Some(deadline);
        self
    }

    pub fn with_cancellation(mut self, cancellation: Cancellation) -> Self {
        self.cancellation = cancellation;
        self
    }

    /// Lower the download byte limit for this call. Zero is treated as one byte.
    pub fn with_max_bytes(mut self, max_bytes: usize) -> Self {
        self.max_bytes = Some(max_bytes.max(1));
        self
    }

    /// Return the caller's byte ceiling, if set. The downloader's ceiling also applies.
    pub fn max_bytes(&self) -> Option<usize> {
        self.max_bytes
    }
}

impl fmt::Debug for ResourceDownloadOptions {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ResourceDownloadOptions")
            .field("deadline", &self.deadline)
            .field("cancellation", &self.cancellation)
            .field("max_bytes", &self.max_bytes)
            .finish()
    }
}

/// Bounded evidence describing where downloaded bytes came from.
#[derive(Clone)]
#[non_exhaustive]
pub enum ResourceProvenance {
    /// The final validated network URL after bounded redirects.
    Network(ResourceUrl),
    /// A data URL represented without retaining its encoded payload.
    Inline {
        sha256: [u8; 32],
        source_bytes: usize,
    },
}

impl ResourceProvenance {
    pub fn network_url(&self) -> Option<&ResourceUrl> {
        match self {
            Self::Network(url) => Some(url),
            Self::Inline { .. } => None,
        }
    }

    pub fn inline_sha256(&self) -> Option<&[u8; 32]> {
        match self {
            Self::Network(_) => None,
            Self::Inline { sha256, .. } => Some(sha256),
        }
    }

    pub fn source_bytes(&self) -> Option<usize> {
        match self {
            Self::Network(_) => None,
            Self::Inline { source_bytes, .. } => Some(*source_bytes),
        }
    }
}

impl fmt::Debug for ResourceProvenance {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Network(url) => formatter.debug_tuple("Network").field(url).finish(),
            Self::Inline { source_bytes, .. } => formatter
                .debug_struct("Inline")
                .field("sha256", &"[REDACTED]")
                .field("source_bytes", source_bytes)
                .finish(),
        }
    }
}

/// Downloaded bytes and media evidence. No URL or payload is printed by default.
pub struct DownloadedResource {
    data: Bytes,
    declared_media_type: Option<String>,
    detected_media_type: Option<String>,
    provenance: ResourceProvenance,
}

impl DownloadedResource {
    pub fn data(&self) -> &Bytes {
        &self.data
    }

    pub fn declared_media_type(&self) -> Option<&str> {
        self.declared_media_type.as_deref()
    }

    pub fn detected_media_type(&self) -> Option<&str> {
        self.detected_media_type.as_deref()
    }

    pub fn provenance(&self) -> &ResourceProvenance {
        &self.provenance
    }
}

impl fmt::Debug for DownloadedResource {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("DownloadedResource")
            .field("data_bytes", &self.data.len())
            .field("data", &"[REDACTED]")
            .field(
                "has_declared_media_type",
                &self.declared_media_type.is_some(),
            )
            .field("detected_media_type", &self.detected_media_type)
            .field("provenance", &self.provenance)
            .finish()
    }
}

/// Builder for a resource downloader. There is intentionally no auth or
/// external-client injection point.
pub struct ResourceDownloaderBuilder {
    resolver: Arc<dyn Resolver>,
    limits: TransportLimits,
    connect_timeout: Duration,
    read_timeout: Duration,
    download_timeout: Duration,
}

impl ResourceDownloaderBuilder {
    pub fn new() -> Self {
        Self {
            resolver: Arc::new(SystemResolver),
            limits: TransportLimits::default(),
            connect_timeout: Duration::from_secs(10),
            read_timeout: Duration::from_secs(30),
            download_timeout: DEFAULT_DOWNLOAD_TIMEOUT,
        }
    }

    pub fn with_resolver(mut self, resolver: Arc<dyn Resolver>) -> Self {
        self.resolver = resolver;
        self
    }

    pub fn with_limits(mut self, limits: TransportLimits) -> Self {
        self.limits = limits;
        self
    }

    pub fn with_connect_timeout(mut self, timeout: Duration) -> Self {
        self.connect_timeout = timeout;
        self
    }

    pub fn with_read_timeout(mut self, timeout: Duration) -> Self {
        self.read_timeout = timeout;
        self
    }

    pub fn with_download_timeout(mut self, timeout: Duration) -> Self {
        self.download_timeout = timeout;
        self
    }

    pub fn build(self) -> Result<ResourceDownloader, TransportConfigError> {
        self.limits.validate()?;
        for (name, timeout) in [
            ("connect_timeout", self.connect_timeout),
            ("read_timeout", self.read_timeout),
            ("download_timeout", self.download_timeout),
        ] {
            if timeout.is_zero() {
                return Err(TransportConfigError::ZeroTimeout { name });
            }
            if Instant::now().checked_add(timeout).is_none() {
                return Err(TransportConfigError::TimeoutTooLarge { name });
            }
        }
        let admission_capacity = self
            .limits
            .max_in_flight_requests
            .checked_add(self.limits.max_queued_requests)
            .ok_or(TransportConfigError::CapacityOverflow)?;
        Ok(ResourceDownloader {
            resolver: self.resolver,
            admission: Arc::new(Semaphore::new(admission_capacity)),
            in_flight: Arc::new(Semaphore::new(self.limits.max_in_flight_requests)),
            limits: self.limits,
            connect_timeout: self.connect_timeout,
            read_timeout: self.read_timeout,
            download_timeout: self.download_timeout,
        })
    }
}

impl Default for ResourceDownloaderBuilder {
    fn default() -> Self {
        Self::new()
    }
}

/// Separate, structurally unauthenticated network client for provider-returned resources.
#[derive(Clone)]
pub struct ResourceDownloader {
    resolver: Arc<dyn Resolver>,
    admission: Arc<Semaphore>,
    in_flight: Arc<Semaphore>,
    limits: TransportLimits,
    connect_timeout: Duration,
    read_timeout: Duration,
    download_timeout: Duration,
}

enum DownloadSource {
    Validated(ResourceUrl),
    Public(String),
}

fn parse_public_url(value: String) -> Result<ResourceUrl, Error> {
    ResourceUrl::public(value)
        .map_err(|error| Error::invalid_input("public resource URL is invalid").with_source(error))
}

impl ResourceDownloader {
    pub fn builder() -> ResourceDownloaderBuilder {
        ResourceDownloaderBuilder::new()
    }

    pub async fn download(
        &self,
        resource: ResourceUrl,
        options: ResourceDownloadOptions,
    ) -> Result<DownloadedResource, Error> {
        self.download_source(DownloadSource::Validated(resource), options)
            .await
    }

    /// Download a public HTTPS or inline data URL. Cancellation and deadline
    /// checks precede parsing. Inline URLs are parsed and decoded in admitted
    /// blocking work.
    pub async fn download_public_url(
        &self,
        raw_url: String,
        options: ResourceDownloadOptions,
    ) -> Result<DownloadedResource, Error> {
        self.download_source(DownloadSource::Public(raw_url), options)
            .await
    }

    async fn download_source(
        &self,
        source: DownloadSource,
        options: ResourceDownloadOptions,
    ) -> Result<DownloadedResource, Error> {
        let cancellation = options.cancellation.child();
        let deadline = Some(
            effective_deadline(options.deadline, self.download_timeout).ok_or_else(|| {
                Error::new(
                    ErrorKind::Configuration,
                    "resource download timeout cannot be represented on this platform",
                )
            })?,
        );
        ensure_download_active(&cancellation, deadline)?;
        let permits = self.acquire(&cancellation, deadline).await?;
        ensure_download_active(&cancellation, deadline)?;
        let maximum = self
            .limits
            .max_response_bytes
            .min(options.max_bytes().unwrap_or(usize::MAX));
        let source = match source {
            DownloadSource::Public(raw_url) if !parses_as_data_url(&raw_url) => {
                DownloadSource::Validated(parse_public_url(raw_url)?)
            }
            source => source,
        };
        match source {
            DownloadSource::Validated(resource) if resource.scheme() != "data" => {
                let _permits = permits;
                self.download_network(resource, &cancellation, deadline, maximum)
                    .await
            }
            inline => {
                DataDecodeTask::spawn(inline, maximum, permits, &cancellation, deadline)
                    .finish(&cancellation, deadline)
                    .await
            }
        }
    }

    async fn download_network(
        &self,
        mut current: ResourceUrl,
        cancellation: &Cancellation,
        deadline: Option<Instant>,
        maximum: usize,
    ) -> Result<DownloadedResource, Error> {
        let mut visited = HashSet::new();
        for redirect_count in 0..=self.limits.max_redirects {
            if !visited.insert(current.url.as_str().to_owned()) {
                return Err(Error::new(
                    ErrorKind::Transport,
                    "resource redirect loop detected",
                ));
            }
            let endpoint = EndpointConfig::new(current.url.as_str(), current.policy.clone())
                .map_err(endpoint_download_error)?;
            let client = build_guarded_client(
                &endpoint,
                self.resolver.clone(),
                self.connect_timeout,
                self.read_timeout,
                &self.limits,
            )
            .map_err(|error| {
                Error::new(
                    ErrorKind::Configuration,
                    "resource HTTP client construction failed",
                )
                .with_source(error)
            })?;
            let response = run_controlled(
                client.get(current.url.clone()).send(),
                cancellation,
                deadline,
            )
            .await?
            .map_err(transport_source_error)?;
            if let Some(remote) = response.remote_addr()
                && endpoint.validate_remote(remote).is_err()
            {
                return Err(Error::new(
                    ErrorKind::Transport,
                    "resource peer failed endpoint validation",
                ));
            }
            ResponseHeaders::validate(response.headers(), &self.limits).map_err(|detail| {
                response_limit_error(response.status(), response.headers(), Vec::new(), detail)
            })?;

            if response.status().is_redirection() {
                if redirect_count == self.limits.max_redirects {
                    return Err(Error::new(
                        ErrorKind::Transport,
                        "resource redirect limit exceeded",
                    ));
                }
                let location = response
                    .headers()
                    .get(LOCATION)
                    .and_then(|value| value.to_str().ok())
                    .ok_or_else(|| {
                        Error::new(
                            ErrorKind::Protocol,
                            "resource redirect has no valid location",
                        )
                    })?;
                let redirected = current.url.join(location).map_err(|_| {
                    Error::new(ErrorKind::Protocol, "resource redirect location is invalid")
                })?;
                current
                    .validate_redirect_target(&redirected)
                    .map_err(|error| {
                        Error::new(
                            ErrorKind::Transport,
                            "resource redirect target failed security validation",
                        )
                        .with_source(error)
                    })?;
                current = ResourceUrl::new(redirected.as_str(), current.policy.clone()).map_err(
                    |error| {
                        Error::new(
                            ErrorKind::Transport,
                            "resource redirect target failed security validation",
                        )
                        .with_source(error)
                    },
                )?;
                continue;
            }
            if !response.status().is_success() {
                let error =
                    resource_status_error(response, cancellation, deadline, maximum).await?;
                return Err(error);
            }
            return Self::read_success(response, current, cancellation, deadline, maximum).await;
        }
        Err(Error::new(
            ErrorKind::Internal,
            "resource redirect state became inconsistent",
        ))
    }

    async fn read_success(
        response: reqwest::Response,
        final_url: ResourceUrl,
        cancellation: &Cancellation,
        deadline: Option<Instant>,
        maximum: usize,
    ) -> Result<DownloadedResource, Error> {
        if let Some(length) = response
            .headers()
            .get(CONTENT_LENGTH)
            .and_then(|value| value.to_str().ok())
            .and_then(|value| value.parse::<u64>().ok())
            && length > maximum as u64
        {
            return Err(response_limit_error(
                response.status(),
                response.headers(),
                Vec::new(),
                "resource Content-Length exceeds the configured limit",
            ));
        }
        let declared_media_type = response
            .headers()
            .get(CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned);
        let status = response.status();
        let headers = response.headers().clone();
        let mut body = BytesMut::new();
        let mut stream = response.bytes_stream();
        while let Some(chunk) = run_controlled(stream.next(), cancellation, deadline).await? {
            let chunk = chunk.map_err(transport_source_error)?;
            if body.len().saturating_add(chunk.len()) > maximum {
                return Err(response_limit_error(
                    status,
                    &headers,
                    bounded_body_prefix(&body, Some(&chunk), maximum),
                    "resource body exceeds the configured limit",
                ));
            }
            body.extend_from_slice(&chunk);
        }
        let data = body.freeze();
        let detected_media_type = infer::get(&data).map(|kind| kind.mime_type().to_owned());
        Ok(DownloadedResource {
            data,
            declared_media_type,
            detected_media_type,
            provenance: ResourceProvenance::Network(final_url),
        })
    }

    async fn acquire(
        &self,
        cancellation: &Cancellation,
        deadline: Option<Instant>,
    ) -> Result<ResourcePermits, Error> {
        let admission = self
            .admission
            .clone()
            .try_acquire_owned()
            .map_err(|_| Error::new(ErrorKind::Transport, "resource download queue is full"))?;
        let in_flight = run_controlled(
            self.in_flight.clone().acquire_owned(),
            cancellation,
            deadline,
        )
        .await?
        .map_err(|_| Error::new(ErrorKind::Internal, "resource admission control is closed"))?;
        Ok(ResourcePermits {
            _admission: admission,
            _in_flight: in_flight,
        })
    }
}

impl ResourceUrl {
    fn validate_redirect_target(&self, redirected: &Url) -> Result<(), ResourceUrlError> {
        if !matches!(&self.policy, EndpointPolicy::LocalExplicit(_)) {
            return Ok(());
        }
        let current = crate::CredentialAudience::from_url(&self.url)
            .map_err(|_| ResourceUrlError::Endpoint)?;
        let next = crate::CredentialAudience::from_url(redirected)
            .map_err(|_| ResourceUrlError::Endpoint)?;
        if current != next {
            return Err(ResourceUrlError::Endpoint);
        }
        Ok(())
    }
}

impl fmt::Debug for ResourceDownloader {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ResourceDownloader")
            .field("limits", &self.limits)
            .field("connect_timeout", &self.connect_timeout)
            .field("read_timeout", &self.read_timeout)
            .field("download_timeout", &self.download_timeout)
            .field("authentication", &"disabled")
            .field("proxy", &"disabled")
            .finish()
    }
}

struct ResourcePermits {
    _admission: OwnedSemaphorePermit,
    _in_flight: OwnedSemaphorePermit,
}

struct DataDecodeTask {
    cancellation: Cancellation,
    task: Option<tokio::task::JoinHandle<Result<DownloadedResource, Error>>>,
}

impl DataDecodeTask {
    fn spawn(
        source: DownloadSource,
        maximum: usize,
        permits: ResourcePermits,
        parent_cancellation: &Cancellation,
        deadline: Option<Instant>,
    ) -> Self {
        let cancellation = parent_cancellation.child();
        let decode_cancellation = cancellation.clone();
        let task = tokio::task::spawn_blocking(move || {
            let _permits = permits;
            ensure_download_active(&decode_cancellation, deadline)?;
            let resource = match source {
                DownloadSource::Validated(resource) => resource,
                DownloadSource::Public(raw_url) => parse_public_url(raw_url)?,
            };
            decode_data_url_blocking(resource, maximum, &decode_cancellation, deadline)
        });
        Self {
            cancellation,
            task: Some(task),
        }
    }

    async fn finish(
        mut self,
        call_cancellation: &Cancellation,
        deadline: Option<Instant>,
    ) -> Result<DownloadedResource, Error> {
        let task = self.task.take().expect("decode task is consumed once");
        let joined = run_controlled(task, call_cancellation, deadline).await?;
        joined.map_err(|error| {
            Error::new(ErrorKind::Internal, "data URL decoder task failed").with_source(error)
        })?
    }
}

impl Drop for DataDecodeTask {
    fn drop(&mut self) {
        self.cancellation.cancel();
    }
}

async fn resource_status_error(
    response: reqwest::Response,
    cancellation: &Cancellation,
    deadline: Option<Instant>,
    configured_maximum: usize,
) -> Result<Error, Error> {
    let status = response.status();
    let headers = response.headers().clone();
    let mut body = BytesMut::new();
    let mut stream = response.bytes_stream();
    let capture_maximum = ERROR_BODY_CAPTURE_BYTES.min(configured_maximum);
    let mut body_truncated = false;
    while let Some(chunk) = run_controlled(stream.next(), cancellation, deadline).await? {
        let Ok(chunk) = chunk else {
            body_truncated = true;
            break;
        };
        if body.len().saturating_add(chunk.len()) > capture_maximum {
            let remaining = capture_maximum.saturating_sub(body.len());
            body.extend_from_slice(&chunk[..remaining.min(chunk.len())]);
            body_truncated = true;
            break;
        }
        body.extend_from_slice(&chunk);
    }
    let diagnostics = crate::transport::headers_diagnostics(&headers)
        .with_status(status.as_u16())
        .with_body_truncated(body_truncated);
    let kind = match status.as_u16() {
        401 => ErrorKind::Authentication,
        403 => ErrorKind::Authorization,
        408 | 504 => ErrorKind::Timeout,
        429 => ErrorKind::RateLimited,
        500 | 502 | 503 | 529 => ErrorKind::Unavailable,
        _ => ErrorKind::Provider,
    };
    Ok(Error::new(kind, "resource server returned an error")
        .with_diagnostics(diagnostics)
        .with_sensitive_response(SensitiveResponse::new(raw_headers(&headers), body.to_vec())))
}

fn endpoint_download_error(error: EndpointError) -> Error {
    Error::new(
        ErrorKind::Transport,
        "resource endpoint failed security validation",
    )
    .with_source(error)
}

fn decode_data_url_blocking(
    resource: ResourceUrl,
    maximum: usize,
    cancellation: &Cancellation,
    deadline: Option<Instant>,
) -> Result<DownloadedResource, Error> {
    ensure_download_active(cancellation, deadline)?;
    let source_bytes = resource.url.as_str().len();
    let value = resource.url.as_str();
    let value = value
        .strip_prefix("data:")
        .ok_or_else(|| Error::new(ErrorKind::InvalidInput, "data URL is invalid"))?;
    let separator = value
        .bytes()
        .take(DATA_URL_METADATA_BYTES + 1)
        .position(|byte| byte == b',')
        .ok_or_else(|| Error::invalid_input("data URL has invalid or oversized metadata"))?;
    let (metadata, payload) = (&value[..separator], &value[separator + 1..]);
    let mut parts = metadata.split(';');
    let declared_media_type = parts
        .next()
        .filter(|value| !value.is_empty())
        .map(str::to_owned);
    let is_base64 = parts.any(|value| value.eq_ignore_ascii_case("base64"));
    let data = if is_base64 {
        decode_base64_bounded(payload, maximum, cancellation, deadline)?
    } else {
        percent_decode_bounded(payload, maximum, cancellation, deadline)?.into_owned()
    };
    let data = Bytes::from(data);
    let mut hash = Sha256::new();
    for chunk in data.chunks(DECODE_CHECK_BYTES) {
        ensure_download_active(cancellation, deadline)?;
        hash.update(chunk);
    }
    let sha256 = hash.finalize().into();
    let detected_media_type = infer::get(&data).map(|kind| kind.mime_type().to_owned());
    ensure_download_active(cancellation, deadline)?;
    Ok(DownloadedResource {
        data,
        declared_media_type,
        detected_media_type,
        provenance: ResourceProvenance::Inline {
            sha256,
            source_bytes,
        },
    })
}

fn decode_base64_bounded(
    payload: &str,
    maximum: usize,
    cancellation: &Cancellation,
    deadline: Option<Instant>,
) -> Result<Vec<u8>, Error> {
    let maximum_encoded = maximum
        .saturating_add(2)
        .saturating_div(3)
        .saturating_mul(4);
    let encoded = percent_decode_bounded(payload, maximum_encoded, cancellation, deadline)?;

    let estimated = encoded
        .len()
        .saturating_div(4)
        .saturating_mul(3)
        .saturating_add(3)
        .min(maximum);
    let mut output = Vec::with_capacity(estimated);
    let mut decoder =
        DecoderReader::new(encoded.as_ref(), &base64::engine::general_purpose::STANDARD);
    let mut buffer = [0_u8; DECODE_CHECK_BYTES];
    loop {
        ensure_download_active(cancellation, deadline)?;
        let remaining_with_overflow_probe = maximum
            .saturating_sub(output.len())
            .saturating_add(1)
            .min(buffer.len());
        let count = decoder
            .read(&mut buffer[..remaining_with_overflow_probe])
            .map_err(|error| {
                Error::new(ErrorKind::InvalidInput, "data URL base64 is invalid").with_source(error)
            })?;
        if count == 0 {
            break;
        }
        if output.len().saturating_add(count) > maximum {
            return Err(data_url_limit_error());
        }
        output.extend_from_slice(&buffer[..count]);
    }
    Ok(output)
}

fn data_url_limit_error() -> Error {
    Error::new(
        ErrorKind::ResponseLimit,
        "data URL exceeds the configured resource limit",
    )
}

fn percent_decode_bounded<'a>(
    value: &'a str,
    maximum: usize,
    cancellation: &Cancellation,
    deadline: Option<Instant>,
) -> Result<Cow<'a, [u8]>, Error> {
    if value.len() > maximum.saturating_mul(3) {
        return Err(data_url_limit_error());
    }
    let bytes = value.as_bytes();
    let mut index = 0;
    for chunk in bytes.chunks(DECODE_CHECK_BYTES) {
        ensure_download_active(cancellation, deadline)?;
        if let Some(first_escape) = chunk.iter().position(|&byte| byte == b'%') {
            index += first_escape;
            break;
        }
        index += chunk.len();
        if index > maximum {
            return Err(data_url_limit_error());
        }
    }
    if index == bytes.len() {
        return Ok(Cow::Borrowed(bytes));
    }
    if index >= maximum {
        return Err(data_url_limit_error());
    }
    let mut output = Vec::with_capacity(bytes.len().min(maximum));
    output.extend_from_slice(&bytes[..index]);
    let mut bytes_since_control_check = 0;
    while index < bytes.len() {
        if bytes_since_control_check >= DECODE_CHECK_BYTES {
            ensure_download_active(cancellation, deadline)?;
            bytes_since_control_check = 0;
        }
        if output.len() >= maximum {
            return Err(data_url_limit_error());
        }
        if bytes[index] == b'%' {
            let high = bytes
                .get(index + 1)
                .copied()
                .and_then(hex_value)
                .ok_or_else(|| Error::new(ErrorKind::InvalidInput, "data URL escape is invalid"))?;
            let low = bytes
                .get(index + 2)
                .copied()
                .and_then(hex_value)
                .ok_or_else(|| Error::new(ErrorKind::InvalidInput, "data URL escape is invalid"))?;
            output.push((high << 4) | low);
            index += 3;
            bytes_since_control_check += 3;
        } else {
            output.push(bytes[index]);
            index += 1;
            bytes_since_control_check += 1;
        }
    }
    Ok(Cow::Owned(output))
}

fn ensure_download_active(
    cancellation: &Cancellation,
    deadline: Option<Instant>,
) -> Result<(), Error> {
    if cancellation.is_cancelled() {
        return Err(Error::cancelled("resource download was cancelled"));
    }
    if deadline.is_some_and(|deadline| Instant::now() >= deadline) {
        return Err(Error::new(
            ErrorKind::Timeout,
            "resource download deadline elapsed",
        ));
    }
    Ok(())
}

fn hex_value(value: u8) -> Option<u8> {
    match value {
        b'0'..=b'9' => Some(value - b'0'),
        b'a'..=b'f' => Some(value - b'a' + 10),
        b'A'..=b'F' => Some(value - b'A' + 10),
        _ => None,
    }
}

fn raw_headers(headers: &HeaderMap) -> BTreeMap<String, String> {
    headers
        .iter()
        .filter_map(|(name, value)| {
            value
                .to_str()
                .ok()
                .map(|value| (name.to_string(), value.to_owned()))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trusted_provider_configuration_cannot_become_a_resource_download_policy() {
        for url in ["http://127.0.0.1/file", "data:text/plain,hello"] {
            assert_eq!(
                ResourceUrl::new(url, EndpointPolicy::TrustedCustom).unwrap_err(),
                ResourceUrlError::Endpoint
            );
        }
        assert!(ResourceUrl::public("http://8.8.8.8/file").is_err());
        assert!(ResourceUrl::public("https://127.0.0.1/file").is_err());
    }

    #[test]
    fn resource_url_debug_redacts_signed_query_and_data() {
        for resource in [
            ResourceUrl::public("https://example.com/file?sig=canary-secret").unwrap(),
            ResourceUrl::public("data:text/plain,canary-secret").unwrap(),
        ] {
            assert!(!format!("{resource:?}").contains("canary-secret"));
        }
    }

    #[test]
    fn network_urls_have_a_small_hard_limit_without_restricting_data_urls() {
        let oversized_network = format!(
            "https://example.com/{}",
            "a".repeat(MAX_NETWORK_RESOURCE_URL_BYTES)
        );
        assert!(matches!(
            ResourceUrl::public(oversized_network),
            Err(ResourceUrlError::TooLong)
        ));

        let inline_payload = "a".repeat(MAX_NETWORK_RESOURCE_URL_BYTES);
        assert!(ResourceUrl::public(format!("data:text/plain,{inline_payload}")).is_ok());
    }

    #[test]
    fn local_resources_require_exact_same_origin_redirects() {
        let resource = ResourceUrl::shared_address_space_explicit(
            "https://100.64.0.10:8443/files/item?token=secret",
        )
        .unwrap();
        resource
            .validate_redirect_target(&Url::parse("https://100.64.0.10:8443/files/next").unwrap())
            .unwrap();

        for denied in [
            "https://100.64.0.11:8443/files/next",
            "https://100.64.0.10:9443/files/next",
            "http://100.64.0.10:8443/files/next",
        ] {
            assert_eq!(
                resource
                    .validate_redirect_target(&Url::parse(denied).unwrap())
                    .unwrap_err(),
                ResourceUrlError::Endpoint
            );
        }

        let private = ResourceUrl::private_network_explicit("http://10.0.0.1/files/item").unwrap();
        assert_eq!(
            private
                .validate_redirect_target(&Url::parse("http://10.0.0.2/files/next").unwrap())
                .unwrap_err(),
            ResourceUrlError::Endpoint
        );
    }

    #[tokio::test]
    async fn data_urls_are_bounded_before_or_during_decode() {
        let downloader = ResourceDownloader::builder()
            .with_limits(TransportLimits {
                max_response_bytes: 4,
                ..TransportLimits::default()
            })
            .build()
            .unwrap();
        let valid = downloader
            .download(
                ResourceUrl::public("data:text/plain,okay").unwrap(),
                ResourceDownloadOptions::default(),
            )
            .await
            .unwrap();
        assert_eq!(valid.data(), &Bytes::from_static(b"okay"));
        assert!(valid.provenance().network_url().is_none());
        assert_eq!(
            valid.provenance().inline_sha256(),
            Some(&Sha256::digest(b"okay").into())
        );
        assert_eq!(
            valid.provenance().source_bytes(),
            Some("data:text/plain,okay".len())
        );
        let error = downloader
            .download(
                ResourceUrl::public("data:text/plain;base64,Y2FuYXJ5").unwrap(),
                ResourceDownloadOptions::default(),
            )
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::ResponseLimit);

        let percent_error = downloader
            .download(
                ResourceUrl::public("data:text/plain,%41%41%41%41%41").unwrap(),
                ResourceDownloadOptions::default(),
            )
            .await
            .unwrap_err();
        assert_eq!(percent_error.kind(), ErrorKind::ResponseLimit);
    }

    #[tokio::test]
    async fn data_url_base64_decodes_percent_escapes_and_rejects_malformed_ones() {
        let downloader = ResourceDownloader::builder().build().unwrap();
        let downloaded = downloader
            .download(
                ResourceUrl::public("data:application/octet-stream;base64,%2B%2F8%3D").unwrap(),
                ResourceDownloadOptions::default(),
            )
            .await
            .unwrap();
        assert_eq!(downloaded.data().as_ref(), &[0xfb, 0xff]);

        let error = downloader
            .download(
                ResourceUrl::public("data:application/octet-stream;base64,%ZZ8%3D").unwrap(),
                ResourceDownloadOptions::default(),
            )
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
        assert!(!format!("{error:?}").contains("%ZZ"));
    }

    #[tokio::test]
    async fn per_call_byte_limit_bounds_raw_and_validated_inline_downloads() {
        let downloader = ResourceDownloader::builder()
            .with_limits(TransportLimits {
                max_response_bytes: 4,
                ..TransportLimits::default()
            })
            .build()
            .unwrap();
        let encoded = " \tDA\nTA:application/octet-stream;base64,%2B%2F8%3D";
        let options = ResourceDownloadOptions::default().with_max_bytes(2);
        assert_eq!(options.max_bytes(), Some(2));
        let resource = downloader
            .download_public_url(encoded.into(), options.clone())
            .await
            .unwrap();
        assert_eq!(resource.data().as_ref(), &[0xfb, 0xff]);

        let one_byte = options.clone().with_max_bytes(0);
        assert_eq!(one_byte.max_bytes(), Some(1));
        let error = downloader
            .download(ResourceUrl::public(encoded).unwrap(), one_byte)
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::ResponseLimit);
        let error = downloader
            .download_public_url("data:text/plain,%41%42%43".into(), options.clone())
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::ResponseLimit);
        let error = downloader
            .download_public_url("data:text/plain,12345".into(), options.with_max_bytes(100))
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::ResponseLimit);
    }

    #[tokio::test]
    async fn raw_download_checks_cancellation_and_deadline_before_parsing() {
        let downloader = ResourceDownloader::builder().build().unwrap();
        let malformed = "data:text/plain,x#invalid-fragment".to_owned();
        let cancellation = Cancellation::new();
        cancellation.cancel();
        for (options, kind) in [
            (
                ResourceDownloadOptions::default().with_cancellation(cancellation),
                ErrorKind::Cancelled,
            ),
            (
                ResourceDownloadOptions::default().with_deadline(Instant::now()),
                ErrorKind::Timeout,
            ),
            (ResourceDownloadOptions::default(), ErrorKind::InvalidInput),
        ] {
            let error = downloader
                .download_public_url(malformed.clone(), options)
                .await
                .unwrap_err();
            assert_eq!(error.kind(), kind);
        }
    }

    #[tokio::test]
    async fn data_url_debug_and_errors_do_not_expose_payload_canaries() {
        let downloader = ResourceDownloader::builder().build().unwrap();
        let downloaded = downloader
            .download(
                ResourceUrl::public("data:canary-media-type,canary-secret").unwrap(),
                ResourceDownloadOptions::default(),
            )
            .await
            .unwrap();
        let downloaded_debug = format!("{downloaded:?}");
        assert!(!downloaded_debug.contains("canary-secret"));
        assert!(!downloaded_debug.contains("canary-media-type"));

        let error = downloader
            .download(
                ResourceUrl::public("data:text/plain;base64,canary-secret").unwrap(),
                ResourceDownloadOptions::default(),
            )
            .await
            .unwrap_err();
        assert!(!format!("{error:?}").contains("canary-secret"));
        assert!(!error.to_string().contains("canary-secret"));
    }

    #[test]
    fn blocking_data_decode_observes_cancellation_and_deadline() {
        let cancelled = Cancellation::new();
        cancelled.cancel();
        let cancellation_error = decode_data_url_blocking(
            ResourceUrl::public("data:text/plain,canary-secret").unwrap(),
            64,
            &cancelled,
            None,
        )
        .unwrap_err();
        assert_eq!(cancellation_error.kind(), ErrorKind::Cancelled);

        let deadline_error = decode_data_url_blocking(
            ResourceUrl::public("data:text/plain,canary-secret").unwrap(),
            64,
            &Cancellation::new(),
            Some(Instant::now()),
        )
        .unwrap_err();
        assert_eq!(deadline_error.kind(), ErrorKind::Timeout);
    }

    #[tokio::test]
    async fn dropping_decode_task_cancels_its_blocking_work() {
        let cancellation = Cancellation::new();
        let observed = cancellation.clone();
        let (stopped_tx, stopped_rx) = tokio::sync::oneshot::channel();
        let task = tokio::task::spawn_blocking(move || -> Result<DownloadedResource, Error> {
            while !observed.is_cancelled() {
                std::thread::yield_now();
            }
            let _ = stopped_tx.send(());
            Err(Error::cancelled("test decoder stopped"))
        });
        let decode = DataDecodeTask {
            cancellation,
            task: Some(task),
        };

        drop(decode);

        tokio::time::timeout(Duration::from_secs(1), stopped_rx)
            .await
            .expect("blocking decoder must observe drop cancellation")
            .expect("blocking decoder must report completion");
    }

    #[test]
    fn downloader_rejects_unrepresentable_total_timeout() {
        let error = ResourceDownloader::builder()
            .with_download_timeout(Duration::MAX)
            .build()
            .unwrap_err();
        assert!(matches!(
            error,
            TransportConfigError::TimeoutTooLarge {
                name: "download_timeout"
            }
        ));
    }

    #[tokio::test]
    async fn data_urls_share_resource_queue_and_in_flight_limits() {
        let downloader = ResourceDownloader::builder()
            .with_limits(TransportLimits {
                max_idle_connections_per_host: 1,
                max_in_flight_requests: 1,
                max_queued_requests: 1,
                ..TransportLimits::default()
            })
            .build()
            .unwrap();
        let in_flight_blocker = downloader.in_flight.clone().acquire_owned().await.unwrap();

        let first_cancellation = Cancellation::new();
        let first_task = tokio::spawn({
            let downloader = downloader.clone();
            let cancellation = first_cancellation.clone();
            async move {
                downloader
                    .download_public_url(
                        "data:text/plain,first#invalid-fragment".to_owned(),
                        ResourceDownloadOptions::default().with_cancellation(cancellation),
                    )
                    .await
            }
        });
        wait_for_available_permits(&downloader.admission, 1).await;

        let second_cancellation = Cancellation::new();
        let second_task = tokio::spawn({
            let downloader = downloader.clone();
            let cancellation = second_cancellation.clone();
            async move {
                downloader
                    .download(
                        ResourceUrl::public("data:text/plain,second").unwrap(),
                        ResourceDownloadOptions::default().with_cancellation(cancellation),
                    )
                    .await
            }
        });
        wait_for_available_permits(&downloader.admission, 0).await;

        let queue_error = downloader
            .download_public_url(
                "data:text/plain,third#invalid-fragment".to_owned(),
                ResourceDownloadOptions::default(),
            )
            .await
            .unwrap_err();
        assert_eq!(queue_error.kind(), ErrorKind::Transport);

        first_cancellation.cancel();
        second_cancellation.cancel();
        assert_eq!(
            first_task.await.unwrap().unwrap_err().kind(),
            ErrorKind::Cancelled
        );
        assert_eq!(
            second_task.await.unwrap().unwrap_err().kind(),
            ErrorKind::Cancelled
        );
        drop(in_flight_blocker);
        assert_eq!(
            downloader.admission.available_permits(),
            downloader.limits.max_in_flight_requests + downloader.limits.max_queued_requests
        );
    }

    async fn wait_for_available_permits(semaphore: &Semaphore, expected: usize) {
        for _ in 0..1_000 {
            if semaphore.available_permits() == expected {
                return;
            }
            tokio::task::yield_now().await;
        }
        panic!("semaphore did not reach the expected permit count");
    }
}
