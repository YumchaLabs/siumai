//! Native buffered and streaming audio providers (Deepgram and ElevenLabs) for Siumai.
//!
//! `siumai-provider-audio` implements Siumai's buffered `SpeechModel` / `TranscriptionModel` and
//! real-time WebSocket `StreamingSpeechModel` / `StreamingTranscriptionModel` traits for dedicated
//! audio vendors, with feature flags keeping unused providers and WebSocket dependencies out of
//! your build.
//!
//! # Feature Flags
//!
//! - `deepgram` — enables the `deepgram` module (`DeepgramProvider`, `DeepgramTranscriptionModel`
//!   for Nova/Flux batch transcription, and `DeepgramSpeechModel` for Aura buffered TTS).
//! - `elevenlabs` — enables the `elevenlabs` module (`ElevenLabsProvider`, `ElevenLabsSpeechModel`
//!   for buffered TTS, and `ElevenLabsTranscriptionModel` for Scribe batch transcription).
//! - `streaming` — enables shared WebSocket audio transport mechanics.
//! - `deepgram-streaming` — enables `deepgram` + `streaming` (`DeepgramStreamingTranscriptionModel`
//!   and `DeepgramStreamingSpeechModel`).
//! - `elevenlabs-streaming` — enables `elevenlabs` + `streaming` (`ElevenLabsStreamingSpeechModel`
//!   and `ElevenLabsStreamingTranscriptionModel`).
//! - `all-audio` — enables both providers together with WebSocket streaming support.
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
