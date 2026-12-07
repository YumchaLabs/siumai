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
    regional_endpoint("bedrock-runtime", region)
}

pub(crate) fn official_rerank_endpoint(region: &str) -> Result<EndpointConfig, BedrockConfigError> {
    regional_endpoint("bedrock-agent-runtime", region)
}

fn regional_endpoint(service: &str, region: &str) -> Result<EndpointConfig, BedrockConfigError> {
    let suffix = match region {
        region if region.starts_with("cn-") => "amazonaws.com.cn",
        region if region.starts_with("eusc-") => "amazonaws.eu",
        region if region.starts_with("us-iso-") => "c2s.ic.gov",
        region if region.starts_with("us-isob-") => "sc2s.sgov.gov",
        region if region.starts_with("eu-isoe-") => "cloud.adc-e.uk",
        region if region.starts_with("us-isof-") => "csp.hci.ic.gov",
        _ => "amazonaws.com",
    };
    let origin = format!("https://{service}.{region}.{suffix}");
    Ok(EndpointConfig::official(
        &origin,
        OfficialOrigin::new(&origin)?,
    )?)
}

pub(crate) fn is_aws_bedrock_endpoint(endpoint: &EndpointConfig) -> bool {
    endpoint.policy().official_origin().is_some()
        || aws_endpoint_labels(endpoint).any(|label| {
            matches!(
                label,
                "bedrock"
                    | "bedrock-fips"
                    | "bedrock-runtime"
                    | "bedrock-runtime-fips"
                    | "bedrock-mantle"
                    | "bedrock-agent-runtime"
                    | "bedrock-agent-runtime-fips"
            )
        })
}

pub(crate) fn is_aws_rerank_endpoint(endpoint: &EndpointConfig) -> bool {
    aws_endpoint_labels(endpoint).any(|label| {
        matches!(
            label,
            "bedrock-agent-runtime" | "bedrock-agent-runtime-fips"
        )
    })
}

fn aws_endpoint_labels(endpoint: &EndpointConfig) -> impl Iterator<Item = &str> {
    let host = endpoint.audience().host();
    [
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
}

pub(crate) fn rerank_model_arn(
    model: &ModelId,
    region: Option<&str>,
) -> Result<String, ModelLookupError> {
    let invalid_arn = || ModelLookupError::InvalidModelReference {
        source: Error::invalid_input("Bedrock Rerank requires a model ID or a valid model ARN"),
    };
    let model = model.as_str();
    if model.starts_with("arn:") {
        let fields = model.splitn(6, ':').collect::<Vec<_>>();
        let [
            "arn",
            partition,
            "bedrock" | "sagemaker",
            region,
            account,
            resource,
        ] = fields[..]
        else {
            return Err(invalid_arn());
        };
        if !(partition == "aws" || partition.strip_prefix("aws-").is_some_and(valid_arn_label))
            || !valid_arn_label(region)
            || region.len() > 20
            || (!account.is_empty()
                && (account.len() != 12 || !account.bytes().all(|byte| byte.is_ascii_digit())))
            || !resource.split('/').all(valid_rerank_model_id)
        {
            return Err(invalid_arn());
        }
        return Ok(model.to_owned());
    }
    if !valid_rerank_model_id(model) {
        return Err(invalid_arn());
    }
    let region = region.ok_or_else(|| ModelLookupError::InvalidModelReference {
        source: Error::invalid_input("Bedrock Rerank requires a region to build a model ARN"),
    })?;
    let partition = match region {
        region if region.starts_with("cn-") => "aws-cn",
        region if region.starts_with("us-gov-") => "aws-us-gov",
        region if region.starts_with("eusc-") => "aws-eusc",
        region if region.starts_with("us-iso-") => "aws-iso",
        region if region.starts_with("us-isob-") => "aws-iso-b",
        region if region.starts_with("eu-isoe-") => "aws-iso-e",
        region if region.starts_with("us-isof-") => "aws-iso-f",
        _ => "aws",
    };
    let arn = format!("arn:{partition}:bedrock:{region}::foundation-model/{model}");
    if arn.len() > 2048 || region.len() > 20 {
        return Err(invalid_arn());
    }
    Ok(arn)
}

fn valid_arn_label(label: &str) -> bool {
    !label.is_empty()
        && label
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-')
}

fn valid_rerank_model_id(value: &str) -> bool {
    let mut segments = value.split(':');
    segments.next().is_some_and(|name| {
        (1..=126).contains(&name.len())
            && name.bytes().any(|byte| byte.is_ascii_alphanumeric())
            && name.bytes().all(|byte| {
                byte.is_ascii_lowercase() || byte.is_ascii_digit() || matches!(byte, b'-' | b'.')
            })
    }) && segments
        .by_ref()
        .take(2)
        .all(|segment| segment.len() <= 63 && valid_arn_label(segment))
        && segments.next().is_none()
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
