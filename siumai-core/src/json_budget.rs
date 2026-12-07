use std::io::{self, Write};

use serde::Serialize;

pub(crate) fn encoded_size(value: &impl Serialize, maximum: usize) -> Option<usize> {
    let mut writer = BoundedWriter::new(io::sink(), maximum);
    serde_json::to_writer(&mut writer, value).ok()?;
    Some(maximum - writer.remaining)
}

pub(crate) struct BoundedWriter<W> {
    writer: W,
    remaining: usize,
}

impl<W> BoundedWriter<W> {
    pub(crate) fn new(writer: W, maximum: usize) -> Self {
        Self {
            writer,
            remaining: maximum,
        }
    }
}

impl<W: Write> Write for BoundedWriter<W> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        if bytes.len() > self.remaining {
            return Err(io::Error::other("JSON exceeded its byte limit"));
        }
        let written = self.writer.write(bytes)?;
        self.remaining -= written;
        Ok(written)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.writer.flush()
    }
}
