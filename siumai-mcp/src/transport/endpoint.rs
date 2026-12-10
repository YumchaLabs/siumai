use siumai_transport::{EndpointConfig, HttpTransportRoute};

use crate::{McpError, McpHttpEndpointPolicy};

pub(crate) fn validate_http_endpoint(
    endpoint: &str,
    policy: McpHttpEndpointPolicy,
) -> Result<(), McpError> {
    let parsed = url::Url::parse(endpoint).map_err(|_| McpError::InvalidEndpoint)?;
    if parsed.cannot_be_a_base() || parsed.host().is_none() {
        return Err(McpError::InvalidEndpoint);
    }
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(McpError::EndpointNotAllowed);
    }
    match parsed.scheme() {
        "https" => Ok(()),
        "http" if policy == McpHttpEndpointPolicy::AllowHttpLoopback => {
            let loopback = match parsed.host() {
                Some(url::Host::Ipv4(address)) => address.is_loopback(),
                Some(url::Host::Ipv6(address)) => address.is_loopback(),
                Some(url::Host::Domain(_)) | None => false,
            };
            if loopback {
                Ok(())
            } else {
                Err(McpError::EndpointNotAllowed)
            }
        }
        _ => Err(McpError::EndpointNotAllowed),
    }
}

pub(crate) fn validate_http_route(
    endpoint: &str,
    route: &HttpTransportRoute,
) -> Result<(), McpError> {
    if route.proxy().is_none() {
        return Ok(());
    }
    EndpointConfig::public_custom(endpoint)
        .map(|_| ())
        .map_err(|_| McpError::EndpointNotAllowed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{McpHttpConfig, ProxyEndpoint};

    #[test]
    fn http_endpoint_policy_requires_https_or_literal_loopback() {
        assert!(
            validate_http_endpoint("https://example.test/mcp", McpHttpEndpointPolicy::HttpsOnly)
                .is_ok()
        );
        for endpoint in [
            "http://example.test/mcp",
            "http://localhost:3000/mcp",
            "ftp://127.0.0.1/mcp",
            "https://user:secret@example.test/mcp",
        ] {
            assert!(
                validate_http_endpoint(endpoint, McpHttpEndpointPolicy::AllowHttpLoopback).is_err(),
                "{endpoint}"
            );
        }
        assert!(
            validate_http_endpoint(
                "http://[::1]:3000/mcp",
                McpHttpEndpointPolicy::AllowHttpLoopback
            )
            .is_ok()
        );
        let invalid = McpHttpConfig::new("https://user:secret@example.test/mcp");
        assert!(validate_http_endpoint(&invalid.url, invalid.endpoint_policy).is_err());
    }

    #[test]
    fn trusted_connect_requires_a_public_https_origin() {
        let route = HttpTransportRoute::trusted_connect(
            ProxyEndpoint::local_explicit("http://127.0.0.1:3128").unwrap(),
        );
        assert!(validate_http_route("https://example.test/mcp", &route).is_ok());
        assert!(validate_http_route("http://127.0.0.1:8080/mcp", &route).is_err());
        assert!(validate_http_route("https://127.0.0.1:8080/mcp", &route).is_err());
    }
}
