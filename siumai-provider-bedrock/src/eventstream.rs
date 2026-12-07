use std::collections::BTreeSet;

use bytes::{Buf, Bytes, BytesMut};
use siumai_core::Error;
use thiserror::Error as ThisError;

const PRELUDE_BYTES: usize = 12;
const FRAME_OVERHEAD: usize = PRELUDE_BYTES + 4;

pub(crate) struct Frame {
    bytes: Bytes,
    headers_end: usize,
}

impl Frame {
    pub(crate) fn split(
        &self,
        max_header_count: usize,
        max_header_value_bytes: usize,
    ) -> Result<(EventHeaders<'_>, &[u8]), FrameError> {
        let mut input = &self.bytes[PRELUDE_BYTES..self.headers_end];
        let mut names = BTreeSet::new();
        let mut headers = EventHeaders::default();
        while !input.is_empty() {
            if names.len() == max_header_count {
                return Err(FrameError::TooManyHeaders);
            }
            let length = usize::from(take_array::<1>(&mut input)?[0]);
            let name = utf8(take(&mut input, length)?)?;
            if name.is_empty() || !names.insert(name) {
                return Err(FrameError::InvalidHeader);
            }
            let before = input.len();
            let value = HeaderValue::decode(&mut input)?;
            let prefix_bytes = match value {
                HeaderValue::Bytes(_) | HeaderValue::String(_) => 3,
                _ => 1,
            };
            if before - input.len() - prefix_bytes > max_header_value_bytes {
                return Err(FrameError::HeaderValueTooLarge);
            }
            let target = match name {
                ":message-type" => &mut headers.message_type,
                ":event-type" => &mut headers.event_type,
                ":exception-type" => &mut headers.exception_type,
                ":error-code" => &mut headers.error_code,
                ":content-type" => &mut headers.content_type,
                _ => continue,
            };
            match value {
                HeaderValue::String(text) if !text.is_empty() => *target = Some(text),
                _ => return Err(FrameError::InvalidHeader),
            }
        }
        let payload = &self.bytes[self.headers_end..self.bytes.len() - 4];
        Ok((headers, payload))
    }
}

#[derive(Default)]
pub(crate) struct EventHeaders<'a> {
    pub(crate) message_type: Option<&'a str>,
    pub(crate) event_type: Option<&'a str>,
    pub(crate) exception_type: Option<&'a str>,
    pub(crate) error_code: Option<&'a str>,
    pub(crate) content_type: Option<&'a str>,
}

pub(crate) struct FrameDecoder {
    pending: BytesMut,
    prelude: Option<Prelude>,
    max_frame: usize,
}

impl FrameDecoder {
    pub(crate) fn new(max_frame: usize) -> Self {
        Self {
            pending: BytesMut::new(),
            prelude: None,
            max_frame,
        }
    }

    /// Consume as much of the current chunk as one frame requires.
    pub(crate) fn next(&mut self, chunk: &mut Bytes) -> Result<Option<Frame>, FrameError> {
        if self.pending.is_empty() && chunk.len() >= PRELUDE_BYTES {
            let prelude = Prelude::decode(chunk, self.max_frame)?;
            if chunk.len() >= prelude.total {
                return prelude.verify(chunk.split_to(prelude.total)).map(Some);
            }
            self.prelude = Some(prelude);
        }
        let prelude = match self.prelude {
            Some(prelude) => prelude,
            None => {
                fill(&mut self.pending, chunk, PRELUDE_BYTES);
                if self.pending.len() < PRELUDE_BYTES {
                    return Ok(None);
                }
                let prelude = Prelude::decode(&self.pending, self.max_frame)?;
                self.prelude = Some(prelude);
                prelude
            }
        };
        fill(&mut self.pending, chunk, prelude.total);
        if self.pending.len() < prelude.total {
            return Ok(None);
        }
        self.prelude = None;
        prelude.verify(self.pending.split().freeze()).map(Some)
    }

    pub(crate) fn finish(&self) -> Result<(), FrameError> {
        if !self.pending.is_empty() {
            return Err(FrameError::PartialFrame);
        }
        Ok(())
    }
}

fn fill(pending: &mut BytesMut, chunk: &mut Bytes, target: usize) {
    let take = (target - pending.len()).min(chunk.len());
    pending.extend_from_slice(&chunk[..take]);
    chunk.advance(take);
}

#[derive(Clone, Copy)]
struct Prelude {
    total: usize,
    headers: usize,
}

impl Prelude {
    fn decode(mut input: &[u8], maximum: usize) -> Result<Self, FrameError> {
        let prelude = take(&mut input, 8)?;
        let expected = u32::from_be_bytes(take_array(&mut input)?);
        if crc32(prelude) != expected {
            return Err(FrameError::PreludeChecksum);
        }
        let mut lengths = prelude;
        let total = u32::from_be_bytes(take_array(&mut lengths)?) as usize;
        let headers = u32::from_be_bytes(take_array(&mut lengths)?) as usize;
        if total < FRAME_OVERHEAD || headers > total - FRAME_OVERHEAD {
            return Err(FrameError::InvalidLength);
        }
        if total > maximum {
            return Err(FrameError::FrameTooLarge);
        }
        Ok(Self { total, headers })
    }

    fn verify(self, bytes: Bytes) -> Result<Frame, FrameError> {
        let (message, mut checksum) = bytes.split_at(self.total - 4);
        let expected = u32::from_be_bytes(take_array(&mut checksum)?);
        if crc32(message) != expected {
            return Err(FrameError::MessageChecksum);
        }
        Ok(Frame {
            bytes,
            headers_end: PRELUDE_BYTES + self.headers,
        })
    }
}

// Bedrock only uses the string pseudo-headers. Decode and validate the full
// EventStream vocabulary so extension headers can be consumed without guessing.
#[allow(
    dead_code,
    reason = "non-string extension values are structurally validated and discarded by Converse"
)]
enum HeaderValue<'a> {
    Bool(bool),
    Byte(i8),
    Short(i16),
    Integer(i32),
    Long(i64),
    Bytes(&'a [u8]),
    String(&'a str),
    Timestamp(i64),
    Uuid([u8; 16]),
}

impl<'a> HeaderValue<'a> {
    fn decode(input: &mut &'a [u8]) -> Result<Self, FrameError> {
        Ok(match take_array::<1>(input)?[0] {
            0 => Self::Bool(true),
            1 => Self::Bool(false),
            2 => Self::Byte(i8::from_be_bytes(take_array(input)?)),
            3 => Self::Short(i16::from_be_bytes(take_array(input)?)),
            4 => Self::Integer(i32::from_be_bytes(take_array(input)?)),
            5 => Self::Long(i64::from_be_bytes(take_array(input)?)),
            kind @ (6 | 7) => {
                let length = usize::from(u16::from_be_bytes(take_array(input)?));
                if !(1..=32767).contains(&length) {
                    return Err(FrameError::InvalidHeader);
                }
                let bytes = take(input, length)?;
                if kind == 6 {
                    Self::Bytes(bytes)
                } else {
                    Self::String(utf8(bytes)?)
                }
            }
            8 => Self::Timestamp(i64::from_be_bytes(take_array(input)?)),
            9 => Self::Uuid(take_array(input)?),
            _ => return Err(FrameError::InvalidHeader),
        })
    }
}

fn take<'a>(input: &mut &'a [u8], count: usize) -> Result<&'a [u8], FrameError> {
    let (value, rest) = input
        .split_at_checked(count)
        .ok_or(FrameError::InvalidHeader)?;
    *input = rest;
    Ok(value)
}

fn take_array<const N: usize>(input: &mut &[u8]) -> Result<[u8; N], FrameError> {
    take(input, N)?
        .try_into()
        .map_err(|_| FrameError::InvalidHeader)
}

fn utf8(input: &[u8]) -> Result<&str, FrameError> {
    std::str::from_utf8(input).map_err(|_| FrameError::InvalidHeader)
}

const CRC_TABLE: [u32; 256] = crc_table();

const fn crc_table() -> [u32; 256] {
    let mut table = [0; 256];
    let mut index = 0;
    while index < table.len() {
        let mut state = index as u32;
        let mut bit = 0;
        while bit < 8 {
            let polynomial = if state & 1 == 1 { 0xedb8_8320 } else { 0 };
            state = (state >> 1) ^ polynomial;
            bit += 1;
        }
        table[index] = state;
        index += 1;
    }
    table
}

fn crc32(bytes: &[u8]) -> u32 {
    !bytes.iter().fold(u32::MAX, |state, byte| {
        CRC_TABLE[usize::from(state as u8 ^ byte)] ^ (state >> 8)
    })
}

#[derive(Debug, ThisError, PartialEq, Eq)]
pub(crate) enum FrameError {
    #[error("EventStream prelude checksum mismatch")]
    PreludeChecksum,
    #[error("EventStream message checksum mismatch")]
    MessageChecksum,
    #[error("invalid EventStream frame or header length")]
    InvalidLength,
    #[error("EventStream frame exceeds its size limit")]
    FrameTooLarge,
    #[error("EventStream has too many headers")]
    TooManyHeaders,
    #[error("EventStream header value exceeds its size limit")]
    HeaderValueTooLarge,
    #[error("EventStream contains an invalid header")]
    InvalidHeader,
    #[error("EventStream ended with an incomplete frame")]
    PartialFrame,
}

impl From<FrameError> for Error {
    fn from(source: FrameError) -> Self {
        match source {
            FrameError::FrameTooLarge
            | FrameError::TooManyHeaders
            | FrameError::HeaderValueTooLarge => Self::new(
                siumai_core::ErrorKind::ResponseLimit,
                "Bedrock EventStream frame exceeds its limits",
            )
            .with_source(source),
            _ => Self::protocol_violation("invalid Bedrock EventStream frame").with_source(source),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(headers: &[u8], payload: &[u8]) -> Vec<u8> {
        let mut buffer = Vec::new();
        buffer.extend_from_slice(
            &((FRAME_OVERHEAD + headers.len() + payload.len()) as u32).to_be_bytes(),
        );
        buffer.extend_from_slice(&(headers.len() as u32).to_be_bytes());
        buffer.extend_from_slice(&crc32(&buffer).to_be_bytes());
        buffer.extend_from_slice(headers);
        buffer.extend_from_slice(payload);
        buffer.extend_from_slice(&crc32(&buffer).to_be_bytes());
        buffer
    }

    #[test]
    fn all_header_value_types_and_crc32_check_vector() {
        assert_eq!(crc32(b"123456789"), 0xcbf4_3926);
        let mut input = b"\0\x01\x02\xff\x03\xff\xfe\x04\xff\xff\xff\xfd\x05\x00\x00\x00\x00\x00\x00\x00\x04\x06\0\x02\xaa\xbb\x07\0\x03foo\x08\0\0\0\0\0\0\x01\0\x09abcdefghijklmnop".as_slice();
        assert!(matches!(
            HeaderValue::decode(&mut input),
            Ok(HeaderValue::Bool(true))
        ));
        assert!(matches!(
            HeaderValue::decode(&mut input),
            Ok(HeaderValue::Bool(false))
        ));
        assert!(matches!(
            HeaderValue::decode(&mut input),
            Ok(HeaderValue::Byte(-1))
        ));
        assert!(matches!(
            HeaderValue::decode(&mut input),
            Ok(HeaderValue::Short(-2))
        ));
        assert!(matches!(
            HeaderValue::decode(&mut input),
            Ok(HeaderValue::Integer(-3))
        ));
        assert!(matches!(
            HeaderValue::decode(&mut input),
            Ok(HeaderValue::Long(4))
        ));
        assert!(matches!(
            HeaderValue::decode(&mut input),
            Ok(HeaderValue::Bytes([0xaa, 0xbb]))
        ));
        assert!(matches!(
            HeaderValue::decode(&mut input),
            Ok(HeaderValue::String("foo"))
        ));
        assert!(matches!(
            HeaderValue::decode(&mut input),
            Ok(HeaderValue::Timestamp(256))
        ));
        assert!(
            matches!(HeaderValue::decode(&mut input), Ok(HeaderValue::Uuid(id)) if id == *b"abcdefghijklmnop")
        );
        assert!(input.is_empty());
    }

    #[test]
    fn handles_arbitrary_splits_and_consecutive_frames() {
        let wire = frame(b"\x0d:message-type\x07\0\x05event", b"{}");
        for split in 1..wire.len() {
            let mut decoder = FrameDecoder::new(1024);
            assert!(
                decoder
                    .next(&mut Bytes::copy_from_slice(&wire[..split]))
                    .unwrap()
                    .is_none()
            );
            let mut chunk = Bytes::from([&wire[split..], &wire].concat());
            for _ in 0..2 {
                let frame = decoder.next(&mut chunk).unwrap().unwrap();
                let (headers, body) = frame.split(128, 1024).unwrap();
                assert_eq!(headers.message_type, Some("event"));
                assert_eq!(body, b"{}");
            }
            assert!(chunk.is_empty());
            decoder.finish().unwrap();
        }
    }

    #[test]
    fn rejects_corruption_lengths_header_types_and_trailing_bytes() {
        let mut corrupted = frame(b"", b"body");
        corrupted[0] ^= 1;
        assert!(matches!(
            FrameDecoder::new(16).next(&mut corrupted.into()),
            Err(FrameError::PreludeChecksum)
        ));
        let mut corrupted = frame(b"", b"body");
        corrupted[PRELUDE_BYTES] ^= 1;
        assert!(matches!(
            FrameDecoder::new(16).next(&mut corrupted.clone().into()),
            Err(FrameError::FrameTooLarge)
        ));
        assert!(matches!(
            FrameDecoder::new(1024).next(&mut corrupted.into()),
            Err(FrameError::MessageChecksum)
        ));
        for (total, headers) in [(15_u32, 0_u32), (16, 1)] {
            let mut prelude = [total.to_be_bytes(), headers.to_be_bytes()].concat();
            prelude.extend_from_slice(&crc32(&prelude).to_be_bytes());
            assert!(matches!(
                FrameDecoder::new(1024).next(&mut prelude.into()),
                Err(FrameError::InvalidLength)
            ));
        }
        for invalid in [
            b"\x01a\x0a".as_slice(),
            b"\x01a\x07\0\x04too",
            b"\x01a\0\x01a\x01",
            b"\x0d:message-type\0",
        ] {
            let message = FrameDecoder::new(1024)
                .next(&mut frame(invalid, b"").into())
                .unwrap()
                .unwrap();
            assert!(matches!(
                message.split(128, 1024),
                Err(FrameError::InvalidHeader)
            ));
        }
        let headers = (0..65)
            .flat_map(|index| [2, b'a' + index / 26, b'a' + index % 26, 0])
            .collect::<Vec<_>>();
        let message = FrameDecoder::new(1024)
            .next(&mut frame(&headers, b"").into())
            .unwrap()
            .unwrap();
        assert!(message.split(65, 1024).is_ok());
        assert!(matches!(
            message.split(64, 1024),
            Err(FrameError::TooManyHeaders)
        ));
        let mut decoder = FrameDecoder::new(1024);
        assert!(
            decoder
                .next(&mut Bytes::from_static(b"partial"))
                .unwrap()
                .is_none()
        );
        assert_eq!(decoder.finish(), Err(FrameError::PartialFrame));
    }

    #[test]
    fn configured_limits_and_smithy_header_lengths_are_independent() {
        for kind in [6_u8, 7] {
            for length in [0_u16, 1, 32767, 32768] {
                let mut headers = vec![1, b'a', kind];
                headers.extend(length.to_be_bytes());
                headers.resize(5 + usize::from(length), b'x');
                let frame = FrameDecoder::new(64 * 1024)
                    .next(&mut frame(&headers, b"").into())
                    .unwrap()
                    .unwrap();
                if (1..=32767).contains(&length) {
                    frame.split(1, usize::from(length)).unwrap();
                    assert!(matches!(
                        frame.split(1, usize::from(length) - 1),
                        Err(FrameError::HeaderValueTooLarge)
                    ));
                } else {
                    assert!(matches!(
                        frame.split(1, 64 * 1024),
                        Err(FrameError::InvalidHeader)
                    ));
                }
            }
        }
        let large = frame(b"", &vec![b'x'; 16 * 1024 * 1024]);
        let frame = FrameDecoder::new(large.len())
            .next(&mut large.into())
            .unwrap()
            .unwrap();
        assert_eq!(frame.split(1, 1).unwrap().1.len(), 16 * 1024 * 1024);
    }
}
