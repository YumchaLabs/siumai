//! Native buffered and streaming speech and transcription providers for Siumai.
//!
//! Enable `deepgram` or `elevenlabs` for the corresponding provider, `streaming` for
//! WebSocket/streaming audio support, or `all-audio` for everything.
#![deny(unsafe_code)]

#[cfg(feature = "deepgram")]
pub mod deepgram;
#[cfg(feature = "elevenlabs")]
pub mod elevenlabs;

#[cfg(all(
    feature = "streaming",
    any(feature = "deepgram", feature = "elevenlabs")
))]
pub(crate) fn build_websocket_transport(
    base_endpoint: &siumai_transport::EndpointConfig,
    auth: std::sync::Arc<dyn siumai_transport::AuthApplier>,
    limits: siumai_transport::TransportLimits,
    target: &str,
) -> Result<siumai_transport::WebSocketTransport, siumai_core::Error> {
    let target = siumai_transport::RequestTarget::new(target).map_err(|source| {
        siumai_core::Error::invalid_input("invalid WebSocket request target").with_source(source)
    })?;
    let mut url = base_endpoint.request_url(&target).map_err(|source| {
        siumai_core::Error::configuration("failed to build WebSocket endpoint URL")
            .with_source(source)
    })?;
    let ws_scheme = match url.scheme() {
        "https" => "wss",
        "http" => "ws",
        _ => {
            return Err(siumai_core::Error::configuration(
                "provider endpoint scheme cannot be upgraded to WebSocket",
            ));
        }
    };
    url.set_scheme(ws_scheme).map_err(|()| {
        siumai_core::Error::configuration("failed to switch endpoint scheme to WebSocket")
    })?;
    let ws_endpoint = siumai_transport::WebSocketEndpoint::new(
        url.as_str(),
        base_endpoint.policy(),
    )
    .map_err(|source| {
        siumai_core::Error::configuration("invalid WebSocket endpoint policy").with_source(source)
    })?;
    siumai_transport::WebSocketTransport::builder(ws_endpoint)
        .with_auth(auth)
        .with_limits(limits)
        .build()
        .map_err(|source| {
            siumai_core::Error::configuration("invalid WebSocket transport configuration")
                .with_source(source)
        })
}

#[cfg(all(test, feature = "deepgram"))]
fn request_target(target: impl Into<String>) -> impl wiremock::Match {
    let target = target.into();
    move |request: &wiremock::Request| {
        use url::Position::{AfterQuery, BeforePath};

        request.url[BeforePath..AfterQuery] == target
    }
}
