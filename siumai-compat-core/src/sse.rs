//! Shared lifecycle handling for bounded SSE byte streams.

use futures_util::{Stream, StreamExt};
use siumai_core::{Error, ErrorKind};
use siumai_transport::TransportLimits;
use siumai_transport::framing::{SseDecoder, SseEvent, SseFrameError};

/// Reads framed SSE events from an established byte stream.
///
/// Each batch contains events dispatched by one input chunk. Provider codecs decide what the
/// events mean and when their protocol settles. EOF is clean only at an SSE frame boundary.
pub struct SseFrames<S> {
    source: Option<(S, SseDecoder)>,
    message: &'static str,
}

impl<S> SseFrames<S> {
    pub fn new(body: S, limits: &TransportLimits, message: &'static str) -> Self {
        Self {
            source: Some((body, SseDecoder::new(limits))),
            message,
        }
    }

    /// Read a batch, or return `None` at clean EOF. A transport or framing error ends the driver.
    pub async fn next_batch<B>(&mut self) -> Result<Option<Vec<SseEvent>>, Error>
    where
        S: Stream<Item = Result<B, Error>> + Unpin,
        B: AsRef<[u8]>,
    {
        let Some((body, framing)) = &mut self.source else {
            return Ok(None);
        };
        let result = match body.next().await {
            Some(Ok(chunk)) => framing
                .push(chunk.as_ref())
                .map_err(|source| frame_error(source, self.message)),
            Some(Err(error)) => Err(error),
            None => {
                self.finish()?;
                return Ok(None);
            }
        };
        if result.is_err() {
            self.source = None;
        }
        result.map(Some)
    }

    /// Return `true` when buffered bytes have not yet reached an SSE frame boundary.
    pub fn has_pending_event(&self) -> bool {
        self.source
            .as_ref()
            .is_some_and(|(_, framing)| framing.has_pending_event())
    }

    /// Release the byte stream and validate framing for all bytes already read.
    ///
    /// A codec can use this when settling on a terminal event at the end of a batch.
    pub fn finish(&mut self) -> Result<(), Error> {
        if let Some((_, framing)) = self.source.take() {
            framing
                .finish()
                .map_err(|source| frame_error(source, self.message))?;
        }
        Ok(())
    }
}

fn frame_error(source: SseFrameError, message: &'static str) -> Error {
    let kind = match source {
        SseFrameError::FrameTooLarge
        | SseFrameError::EventTooLarge
        | SseFrameError::TooManyEvents => ErrorKind::ResponseLimit,
        _ => ErrorKind::Protocol,
    };
    Error::new(kind, message).with_source(source)
}

#[cfg(test)]
mod tests {
    use futures_util::stream;

    use super::*;

    #[tokio::test]
    async fn complete_frames_are_dispatched_and_half_frames_fail_at_eof() {
        for ending in [b"".as_slice(), b"\n", b"\n\n"] {
            let chunks = [b"data: complete\n\nda".as_slice(), b"ta: last", ending];
            let body = stream::iter(chunks.into_iter().map(Ok));
            let mut frames =
                SseFrames::new(body, &TransportLimits::default(), "invalid SSE stream");
            let batch = frames.next_batch().await.unwrap().unwrap();
            assert_eq!(batch.len(), 1);
            assert_eq!(batch[0].data(), "complete");
            assert!(frames.next_batch().await.unwrap().unwrap().is_empty());
            let final_batch = frames.next_batch().await.unwrap().unwrap();
            if ending == b"\n\n" {
                assert_eq!(final_batch.len(), 1);
                assert_eq!(final_batch[0].data(), "last");
            } else {
                assert!(final_batch.is_empty());
                let error = frames.next_batch().await.unwrap_err();
                assert_eq!(error.kind(), ErrorKind::Protocol);
                assert_eq!(
                    error
                        .sensitive_source()
                        .and_then(|source| source.expose().downcast_ref::<SseFrameError>()),
                    Some(&SseFrameError::UnexpectedEof),
                );
            }
            assert!(frames.next_batch().await.unwrap().is_none());
        }
    }
}
