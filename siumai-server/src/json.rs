use std::io::{self, Write};

use serde::Serialize;

pub(crate) fn write_bounded_json(
    value: &(impl Serialize + ?Sized),
    output: impl Write,
    limit: usize,
) -> Result<(), serde_json::Error> {
    struct LimitedWriter<W> {
        output: W,
        remaining: usize,
    }

    impl<W: Write> Write for LimitedWriter<W> {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            if bytes.len() > self.remaining {
                return Err(io::Error::other("JSON exceeded its byte limit"));
            }
            let written = self.output.write(bytes)?;
            self.remaining -= written;
            Ok(written)
        }

        fn flush(&mut self) -> io::Result<()> {
            self.output.flush()
        }
    }

    serde_json::to_writer(
        LimitedWriter {
            output,
            remaining: limit,
        },
        value,
    )
}
