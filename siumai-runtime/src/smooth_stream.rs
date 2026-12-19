//! Presentation adapter for incrementally emitted text.

use std::future::{Future, pending};
use std::time::Duration;

use futures::{Stream, StreamExt};
use siumai_core::Error;

/// Boundaries used to divide streamed text into display chunks.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum SmoothChunking {
    /// Split on Unicode whitespace and emit CJK ideographs, kana, and punctuation individually.
    #[default]
    Word,
    /// Split after each newline, preserving the line ending.
    Line,
    /// Emit one Unicode scalar value per chunk.
    Char,
}

/// Chunking and optional pacing for [`smooth_text_stream`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SmoothStreamOptions {
    pub chunking: SmoothChunking,
    /// Time to wait before emitting each successful chunk.
    pub delay: Option<Duration>,
}

impl SmoothStreamOptions {
    /// Emit words with no delay.
    pub fn word() -> Self {
        Self::default()
    }

    /// Emit lines with no delay.
    pub fn line() -> Self {
        Self {
            chunking: SmoothChunking::Line,
            delay: None,
        }
    }

    /// Emit Unicode scalar values with no delay.
    pub fn char() -> Self {
        Self {
            chunking: SmoothChunking::Char,
            delay: None,
        }
    }

    /// Wait for `delay` before emitting each successful chunk.
    pub fn with_delay(mut self, delay: Duration) -> Self {
        self.delay = Some(delay);
        self
    }
}

const MAX_BUFFERED_BYTES: usize = 64 * 1024;

/// Rechunk a UTF-8 text stream while preserving all text and whitespace on success.
///
/// A partial chunk is emitted at EOF. The first upstream error is yielded immediately and
/// ends the adapter. Words or lines beyond 64 KiB are split at a UTF-8 boundary. A configured
/// delay uses the Tokio time driver.
pub fn smooth_text_stream<S>(
    stream: S,
    options: SmoothStreamOptions,
) -> impl Stream<Item = Result<String, Error>> + Send
where
    S: Stream<Item = Result<String, Error>> + Send,
{
    async_stream::try_stream! {
        let mut stream = std::pin::pin!(stream);
        let mut buffer = TextBuffer::default();
        let mut scanned = 0;
        while let Some(chunk) = stream.next().await {
            buffer.append(chunk?);
            while let Some(end) = buffer.chunk_end(options.chunking, &mut scanned, false) {
                wait_for_chunk(options.delay, pending()).await;
                scanned = 0;
                yield buffer.take_prefix(end);
            }
        }
        if let Some(tail) = buffer.take_remaining() {
            wait_for_chunk(options.delay, pending()).await;
            yield tail;
        }
    }
}

#[derive(Default)]
pub(crate) struct TextBuffer {
    text: String,
    start: usize,
}

impl TextBuffer {
    pub(crate) fn is_empty(&self) -> bool {
        self.start == self.text.len()
    }

    pub(crate) fn append(&mut self, delta: String) {
        if self.start == self.text.len() {
            self.text = delta;
        } else {
            self.text.drain(..self.start);
            self.text.push_str(&delta);
        }
        self.start = 0;
    }

    pub(crate) fn chunk_end(
        &self,
        chunking: SmoothChunking,
        scanned: &mut usize,
        eof: bool,
    ) -> Option<usize> {
        let pending = &self.text[self.start..];
        for (offset, ch) in pending[*scanned..].char_indices() {
            let start = *scanned + offset;
            let end = start + ch.len_utf8();
            let cjk = chunking == SmoothChunking::Word && is_cjk(ch);
            if start != 0 && (cjk || end > MAX_BUFFERED_BYTES) {
                return Some(start);
            }
            let complete = match chunking {
                SmoothChunking::Word => ch.is_whitespace() || cjk,
                SmoothChunking::Line => ch == '\n',
                SmoothChunking::Char => true,
            };
            if complete || end == MAX_BUFFERED_BYTES {
                return Some(end);
            }
        }
        *scanned = pending.len();
        (eof && !pending.is_empty()).then_some(pending.len())
    }

    pub(crate) fn take_prefix(&mut self, bytes: usize) -> String {
        let end = self.start + bytes;
        if self.start == 0 && end == self.text.len() {
            return std::mem::take(&mut self.text);
        }
        let chunk = self.text[self.start..end].to_owned();
        if end == self.text.len() {
            *self = Self::default();
        } else {
            self.start = end;
        }
        chunk
    }

    pub(crate) fn take_remaining(&mut self) -> Option<String> {
        let bytes = self.text.len() - self.start;
        (bytes > 0).then(|| self.take_prefix(bytes))
    }
}

pub(crate) async fn wait_for_chunk(
    delay: Option<Duration>,
    cancelled: impl Future<Output = ()>,
) -> bool {
    let pacing = async {
        if let Some(delay) = delay {
            tokio::time::sleep(delay).await;
        }
    };
    tokio::select! {
        biased;
        () = cancelled => false,
        () = pacing => true,
    }
}

fn is_cjk(ch: char) -> bool {
    matches!(ch,
        '\u{3000}'..='\u{30ff}' | '\u{31f0}'..='\u{31ff}' // CJK punctuation and kana
        | '\u{3400}'..='\u{4dbf}' | '\u{4e00}'..='\u{9fff}' | '\u{f900}'..='\u{faff}' // Han
        | '\u{ff01}'..='\u{ff0f}' | '\u{ff1a}'..='\u{ff20}' // Fullwidth punctuation
        | '\u{ff3b}'..='\u{ff40}' | '\u{ff5b}'..='\u{ff9f}' // Fullwidth punctuation and halfwidth kana
        | '\u{1b000}'..='\u{1b16f}' // Supplementary kana
        | '\u{20000}'..='\u{2fa1f}' | '\u{30000}'..='\u{323af}' // Supplementary Han
    )
}

#[cfg(test)]
mod tests {
    use futures::TryStreamExt;

    use super::*;

    fn chunks<'a>(items: &'a [&str]) -> impl Stream<Item = Result<String, Error>> + 'a {
        futures::stream::iter(items.iter().map(|text| Ok((*text).to_owned())))
    }

    fn collect(items: &[&str], options: SmoothStreamOptions) -> Vec<String> {
        futures::executor::block_on(smooth_text_stream(chunks(items), options).try_collect())
            .unwrap()
    }

    #[test]
    fn word_mode_preserves_whitespace_and_splits_cjk_text() {
        let text = collect(
            &["Hel", "lo\u{a0}wor", "ld", "中文。", "かな！", "  fini"],
            SmoothStreamOptions::default(),
        );
        assert_eq!(
            text,
            [
                "Hello\u{a0}",
                "world",
                "中",
                "文",
                "。",
                "か",
                "な",
                "！",
                " ",
                " ",
                "fini"
            ]
        );
    }

    #[test]
    fn line_and_char_modes_preserve_text_and_flush_at_eof() {
        assert_eq!(
            collect(
                &["first\r", "\nsecond\n", "", "last"],
                SmoothStreamOptions::line()
            ),
            ["first\r\n", "second\n", "last"],
        );
        assert_eq!(
            collect(&["一🙂", "", "e\u{301}"], SmoothStreamOptions::char()),
            ["一", "🙂", "e", "\u{301}"],
        );
        assert!(collect(&["", ""], SmoothStreamOptions::word()).is_empty());
    }

    #[test]
    fn long_lines_are_bounded_and_split_on_utf8_boundaries() {
        let line = "é".repeat(MAX_BUFFERED_BYTES / 2 - 1) + "🙂tail";
        let text = collect(&[&line], SmoothStreamOptions::line());
        assert_eq!(text.len(), 2);
        assert!(text.iter().all(|chunk| chunk.len() <= MAX_BUFFERED_BYTES));
        assert_eq!(text.concat(), line);
    }

    #[test]
    fn an_error_bypasses_pacing_and_ends_the_adapter() {
        let mut smoothed = Box::pin(smooth_text_stream(
            futures::stream::iter([
                Ok("unfinished".into()),
                Err(Error::unexpected_eof()),
                Ok("never yielded".into()),
            ]),
            SmoothStreamOptions::word().with_delay(Duration::from_secs(60)),
        ));
        futures::executor::block_on(async {
            let error = smoothed.next().await.unwrap().unwrap_err();
            assert_eq!(error.kind(), Error::unexpected_eof().kind());
            assert!(smoothed.next().await.is_none());
        });
    }

    #[tokio::test]
    async fn a_configured_delay_defers_successful_chunks() {
        let options = SmoothStreamOptions::char().with_delay(Duration::from_millis(20));
        let mut smoothed = Box::pin(smooth_text_stream(chunks(&["ab"]), options));
        for expected in ["a", "b"] {
            let mut next = Box::pin(smoothed.next());
            assert!(futures::poll!(next.as_mut()).is_pending());
            assert_eq!(next.await.unwrap().unwrap(), expected);
        }
        assert!(smoothed.next().await.is_none());
    }
}
