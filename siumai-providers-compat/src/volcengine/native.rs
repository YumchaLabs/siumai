//! Shared transport and bounded diagnostics for provider-owned ARK resources.

use std::fmt;
use std::sync::Arc;

use http::Method;
use serde::de::DeserializeOwned;
use siumai_core::{CallOptions, Error, ErrorKind, ProviderInstanceId, ResponseDiagnostics};
use siumai_transport::{ProviderTransport, ReplaySafety, RequestBody, RequestTarget};

use siumai_compat_core::http::openai::resource_error as openai_resource_error;
use siumai_compat_core::http::{decode_json, request_plan};
use siumai_compat_core::media::{accept_headers, capture_response, execute};

#[derive(Clone)]
pub(crate) struct ArkNativeRuntime {
    pub(crate) instance_id: ProviderInstanceId,
    transport: ProviderTransport,
}

impl ArkNativeRuntime {
    pub(crate) fn new(instance_id: ProviderInstanceId, transport: ProviderTransport) -> Self {
        Self {
            instance_id,
            transport,
        }
    }
}

impl fmt::Debug for ArkNativeRuntime {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ArkNativeRuntime")
            .field("transport", &"shared")
            .finish()
    }
}

pub(crate) type SharedArkNativeRuntime = Arc<ArkNativeRuntime>;

pub(crate) async fn execute_json<T: DeserializeOwned>(
    runtime: &ArkNativeRuntime,
    method: Method,
    target: RequestTarget,
    body: RequestBody,
    replay_safety: ReplaySafety,
    options: CallOptions,
) -> Result<T, Error> {
    let headers = accept_headers("application/json").map_err(|source| {
        Error::new(ErrorKind::Configuration, "ARK resource headers are invalid").with_source(source)
    })?;
    let plan = request_plan(
        method,
        target,
        headers,
        body,
        replay_safety,
        "ARK resource request is not replay-safe",
    )?;
    let response = execute(&runtime.transport, plan, options, |response| {
        openai_resource_error(response, "ARK resource request was rejected")
    })
    .await?;
    let (status, headers, body) = response.into_parts();
    decode_json(&body, "ARK resource response was not valid JSON").map_err(|error| {
        let sensitive = capture_response(&headers, &body);
        error
            .with_diagnostics(
                ResponseDiagnostics::default()
                    .with_status(status.as_u16())
                    .with_body_truncated(sensitive.was_truncated()),
            )
            .with_sensitive_response(sensitive)
    })
}

pub(crate) fn target(value: impl Into<String>) -> Result<RequestTarget, Error> {
    RequestTarget::new(value).map_err(|source| {
        Error::new(ErrorKind::InvalidInput, "ARK resource target is invalid").with_source(source)
    })
}
