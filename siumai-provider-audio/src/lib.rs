//! Native buffered speech and final-result transcription providers for Siumai.
//!
//! Enable `deepgram` or `elevenlabs` for the corresponding provider, or `all-audio` for both.
#![deny(unsafe_code)]

#[cfg(feature = "deepgram")]
pub mod deepgram;
#[cfg(feature = "elevenlabs")]
pub mod elevenlabs;
