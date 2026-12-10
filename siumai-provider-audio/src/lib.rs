//! Native buffered speech and final-result transcription providers for Siumai.
//!
//! Enable `deepgram` or `elevenlabs` for the corresponding provider, or `all-audio` for both.
#![deny(unsafe_code)]

#[cfg(feature = "deepgram")]
pub mod deepgram;
#[cfg(feature = "elevenlabs")]
pub mod elevenlabs;

#[cfg(all(test, feature = "deepgram"))]
fn request_target(target: impl Into<String>) -> impl wiremock::Match {
    let target = target.into();
    move |request: &wiremock::Request| {
        use url::Position::{AfterQuery, BeforePath};

        request.url[BeforePath..AfterQuery] == target
    }
}
