//! Bounded transport framing. Provider protocol state machines live elsewhere.

mod jsonl;
mod sse;
#[cfg(feature = "websocket")]
mod websocket;

pub use jsonl::{JsonLinesDecoder, JsonLinesError};
pub use sse::{SseDecoder, SseEvent, SseFrameError};
#[cfg(feature = "websocket")]
pub use websocket::{WebSocketFrame, WebSocketFrameError, WebSocketFramer};
