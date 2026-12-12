use super::media::uncompressed_wav_size;

pub(super) fn audio_duration(mime: &str, bytes: &[u8]) -> Option<(u64, u32)> {
    match mime {
        "audio/wav" | "audio/wave" | "audio/x-wav" => {
            let (size, rate) = uncompressed_wav_size(bytes)?;
            Some((size as u64, rate.try_into().ok()?))
        }
        _ => m4a_duration(bytes),
    }
}

fn m4a_duration(bytes: &[u8]) -> Option<(u64, u32)> {
    let mut movie = None;
    let mut has_media_data = false;
    for (kind, body) in boxes(bytes) {
        match kind {
            b"moov" => movie = Some(body),
            b"mdat" => has_media_data |= !body.is_empty(),
            _ => {}
        }
    }
    if !has_media_data {
        return None;
    }
    boxes(movie?)
        .filter(|(kind, _)| *kind == b"trak")
        .find_map(|(_, track)| {
            let (_, media) = boxes(track).find(|(kind, _)| *kind == b"mdia")?;
            let mut audio = false;
            let mut timing = None;
            for (kind, body) in boxes(media) {
                match kind {
                    b"hdlr" => audio = body.get(8..12) == Some(b"soun"),
                    b"mdhd" => timing = media_header_duration(body),
                    _ => {}
                }
            }
            if audio { timing } else { None }
        })
}

fn media_header_duration(body: &[u8]) -> Option<(u64, u32)> {
    let (duration, timescale) = match *body.first()? {
        0 => {
            let duration = u32::from_be_bytes(body.get(16..20)?.try_into().ok()?);
            if duration == u32::MAX {
                return None;
            }
            (
                u64::from(duration),
                u32::from_be_bytes(body.get(12..16)?.try_into().ok()?),
            )
        }
        1 => (
            u64::from_be_bytes(body.get(24..32)?.try_into().ok()?),
            u32::from_be_bytes(body.get(20..24)?.try_into().ok()?),
        ),
        _ => return None,
    };
    (duration != u64::MAX && timescale > 0).then_some((duration, timescale))
}

fn boxes(mut bytes: &[u8]) -> impl Iterator<Item = (&[u8; 4], &[u8])> {
    std::iter::from_fn(move || {
        let size = u32::from_be_bytes(bytes.get(..4)?.try_into().ok()?);
        let kind = bytes.get(4..8)?.try_into().ok()?;
        let (size, header) = match size {
            0 => (bytes.len(), 8),
            1 => (
                usize::try_from(u64::from_be_bytes(bytes.get(8..16)?.try_into().ok()?)).ok()?,
                16,
            ),
            size => (size as usize, 8),
        };
        let body = bytes.get(header..size)?;
        bytes = bytes.get(size..)?;
        Some((kind, body))
    })
}
