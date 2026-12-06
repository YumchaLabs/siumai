use siumai_core::{Error, ModelId, ModelLookupError};
use siumai_transport::{EndpointConfig, OfficialOrigin, RequestBuildError, RequestTarget};

use crate::BedrockConfigError;

pub(crate) fn validate_region(region: &str) -> Result<(), BedrockConfigError> {
    let valid = region.len() <= 63
        && region.rsplit_once('-').is_some_and(|(prefix, number)| {
            let mut labels = prefix.split('-');
            labels.next().is_some_and(|label| {
                label.len() == 2 && label.bytes().all(|b| b.is_ascii_lowercase())
            }) && labels.clone().next().is_some()
                && labels
                    .all(|label| !label.is_empty() && label.bytes().all(|b| b.is_ascii_lowercase()))
                && !number.is_empty()
                && !number.starts_with('0')
                && number.bytes().all(|b| b.is_ascii_digit())
        });
    if !valid {
        return Err(BedrockConfigError::InvalidRegion);
    }
    Ok(())
}

pub(crate) fn official_endpoint(region: &str) -> Result<EndpointConfig, BedrockConfigError> {
    let suffix = if region.starts_with("cn-") {
        "amazonaws.com.cn"
    } else {
        "amazonaws.com"
    };
    let origin = format!("https://bedrock-runtime.{region}.{suffix}");
    Ok(EndpointConfig::official(
        &origin,
        OfficialOrigin::new(&origin)?,
    )?)
}

pub(crate) fn is_aws_bedrock_endpoint(endpoint: &EndpointConfig) -> bool {
    let host = endpoint.audience().host();
    endpoint.policy().official_origin().is_some()
        || [
            ".amazonaws.com",
            ".amazonaws.com.cn",
            ".api.aws",
            ".amazonaws.eu",
            ".api.amazonwebservices.eu",
            ".api.amazonwebservices.com.cn",
        ]
        .into_iter()
        .filter_map(|suffix| host.strip_suffix(suffix))
        .flat_map(|subdomain| subdomain.split('.'))
        .any(|label| {
            matches!(
                label,
                "bedrock"
                    | "bedrock-fips"
                    | "bedrock-runtime"
                    | "bedrock-runtime-fips"
                    | "bedrock-mantle"
            )
        })
}

pub(crate) fn validate_model(model: &ModelId) -> Result<(), ModelLookupError> {
    if matches!(model.as_str(), "." | "..") {
        return Err(ModelLookupError::InvalidModelReference {
            source: Error::invalid_input("Bedrock model ID must be an opaque path segment"),
        });
    }
    Ok(())
}

pub(crate) fn model_target(
    model: &ModelId,
    action: &'static str,
) -> Result<RequestTarget, RequestBuildError> {
    RequestTarget::new("model")?
        .with_opaque_path_segment(model.as_str())?
        .with_opaque_path_segment(action)
}
