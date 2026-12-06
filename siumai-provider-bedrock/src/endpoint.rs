use siumai_core::{Error, ModelId, ModelLookupError};
use siumai_transport::{EndpointConfig, OfficialOrigin, RequestBuildError, RequestTarget};

use crate::BedrockConfigError;

pub(crate) fn validate_region(region: &str) -> Result<(), BedrockConfigError> {
    let valid = region.len() <= 63
        && region.rsplit_once('-').is_some_and(|(prefix, number)| {
            let mut labels = prefix.split('-');
            labels.next().is_some_and(|label| {
                label == "eusc"
                    || (label.len() == 2 && label.bytes().all(|b| b.is_ascii_lowercase()))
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
    let suffix = match region {
        region if region.starts_with("cn-") => "amazonaws.com.cn",
        region if region.starts_with("eusc-") => "amazonaws.eu",
        region if region.starts_with("us-iso-") => "c2s.ic.gov",
        region if region.starts_with("us-isob-") => "sc2s.sgov.gov",
        region if region.starts_with("eu-isoe-") => "cloud.adc-e.uk",
        region if region.starts_with("us-isof-") => "csp.hci.ic.gov",
        _ => "amazonaws.com",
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
            ".c2s.ic.gov",
            ".sc2s.sgov.gov",
            ".cloud.adc-e.uk",
            ".csp.hci.ic.gov",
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

pub(crate) fn bedrock_arn(value: &str) -> Option<(&str, &str, &str)> {
    let mut fields = value.splitn(6, ':');
    if fields.next()? != "arn" {
        return None;
    }
    let partition = fields.next()?;
    if (partition != "aws" && !partition.starts_with("aws-")) || fields.next()? != "bedrock" {
        return None;
    }
    Some((fields.next()?, fields.next()?, fields.next()?))
}

pub(crate) fn is_managed_prompt(model: &str) -> bool {
    bedrock_arn(model).is_some_and(|(_, _, resource)| resource.starts_with("prompt/"))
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
