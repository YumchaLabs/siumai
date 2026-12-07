use siumai_core::{Error, ModelId, ModelLookupError};
use siumai_transport::{
    EndpointConfig, EndpointError, OfficialOrigin, RequestBuildError, RequestTarget,
};
use thiserror::Error;

const GLOBAL_HOST: &str = "aiplatform.googleapis.com";
const MAX_PROJECT_BYTES: usize = 63;
const REGIONAL_HOST_SUFFIX: &str = "-aiplatform";
const MAX_LOCATION_BYTES: usize = 63 - REGIONAL_HOST_SUFFIX.len();
const MAX_MODEL_BYTES: usize = 256;

pub(super) fn standard_endpoint(
    project: &str,
    location: &str,
) -> Result<EndpointConfig, VertexGeminiEndpointError> {
    if !is_project_id(project) {
        return Err(VertexGeminiEndpointError::InvalidProject);
    }
    if !is_lowercase_label(location, MAX_LOCATION_BYTES) {
        return Err(VertexGeminiEndpointError::InvalidLocation);
    }
    let host = match location {
        "global" => GLOBAL_HOST.to_owned(),
        "eu" => "aiplatform.eu.rep.googleapis.com".to_owned(),
        "us" => "aiplatform.us.rep.googleapis.com".to_owned(),
        _ => format!("{location}{REGIONAL_HOST_SUFFIX}.googleapis.com"),
    };
    let origin = format!("https://{host}");
    let project = urlencoding::encode(project);
    let base = format!("{origin}/v1/projects/{project}/locations/{location}/publishers/google");
    Ok(EndpointConfig::official(
        base,
        OfficialOrigin::new(origin)?,
    )?)
}

pub(super) fn express_endpoint() -> Result<EndpointConfig, VertexGeminiEndpointError> {
    let origin = format!("https://{GLOBAL_HOST}");
    Ok(EndpointConfig::official(
        format!("{origin}/v1/publishers/google"),
        OfficialOrigin::new(origin)?,
    )?)
}

fn is_project_id(project: &str) -> bool {
    if project.len() > MAX_PROJECT_BYTES {
        return false;
    }
    match project.split_once(':') {
        Some((domain, id)) => {
            domain.contains('.')
                && domain.split('.').all(|label| is_lowercase_label(label, 63))
                && is_lowercase_label(id, MAX_PROJECT_BYTES)
        }
        None => is_lowercase_label(project, MAX_PROJECT_BYTES),
    }
}

fn is_lowercase_label(value: &str, max_bytes: usize) -> bool {
    let bytes = value.as_bytes();
    bytes.len() <= max_bytes
        && bytes.first().is_some_and(u8::is_ascii_alphanumeric)
        && bytes.last().is_some_and(u8::is_ascii_alphanumeric)
        && bytes
            .iter()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || *byte == b'-')
}

pub(super) fn validate_model_id(model: &ModelId) -> Result<(), ModelLookupError> {
    let value = model.as_str();
    if value.len() > MAX_MODEL_BYTES
        || matches!(value, "." | "..")
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'@'))
    {
        return Err(ModelLookupError::InvalidModelReference {
            source: Error::invalid_input(
                "Vertex Gemini model ID must be one safe, bounded path segment",
            ),
        });
    }
    Ok(())
}

pub(super) fn model_target(
    model: &ModelId,
    action: &'static str,
) -> Result<RequestTarget, RequestBuildError> {
    RequestTarget::new(format!("models/{}:{action}", model.as_str()))
}

/// Sanitized failure to construct a provider-owned Vertex publisher endpoint.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum VertexGeminiEndpointError {
    #[error("Google Cloud project must be a bounded project number, ID, or domain-scoped ID")]
    InvalidProject,
    #[error("Vertex location must form a bounded lowercase DNS label")]
    InvalidLocation,
    #[error("invalid Vertex Gemini endpoint: {0}")]
    Endpoint(#[from] EndpointError),
}
