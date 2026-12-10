use siumai_core::Error;

use crate::image::PNG_SIGNATURE;

/// Reverse the mask polarity through PNG's palette lookup. Grayscale and indexed
/// PNG share the same scanline layout at depths 1, 2, 4 and 8, including interlaced
/// images. Converting to indexed color keeps the compressed scanlines intact.
pub(crate) fn to_bedrock_mask(input: &[u8]) -> Result<Vec<u8>, Error> {
    let input = input.strip_prefix(PNG_SIGNATURE).ok_or_else(invalid_png)?;
    let (kind, header, _, mut remaining) = chunk(input)?;
    let (b"IHDR", &[_, _, _, _, _, _, _, _, depth, color, 0, 0, 0 | 1]) = (kind, header) else {
        return Err(invalid_png());
    };
    let width = u32::from_be_bytes([header[0], header[1], header[2], header[3]]);
    let height = u32::from_be_bytes([header[4], header[5], header[6], header[7]]);
    if width == 0 || height == 0 || width > 0x7fff_ffff || height > 0x7fff_ffff {
        return Err(invalid_png());
    }
    if !matches!(depth, 1 | 2 | 4 | 8) || !matches!(color, 0 | 3) {
        return Err(Error::invalid_input(
            "Bedrock edit masks require grayscale or binary indexed PNG at 1, 2, 4, or 8 bits",
        ));
    }

    let mut output = Vec::with_capacity(input.len() + 800);
    output.extend_from_slice(PNG_SIGNATURE);
    let mut header = header.to_vec();
    header[9] = 3;
    write_chunk(&mut output, b"IHDR", &header);

    let entries = 1usize << depth;
    let mut wrote_palette = color == 0;
    if wrote_palette {
        let palette: Vec<_> = (0..entries)
            .rev()
            .flat_map(|index| [(index * 255 / (entries - 1)) as u8; 3])
            .collect();
        write_chunk(&mut output, b"PLTE", &palette);
    }
    let mut wrote_image = false;
    while !remaining.is_empty() {
        let (kind, data, raw, rest) = chunk(remaining)?;
        remaining = rest;
        match kind {
            b"PLTE" if color == 0 && !wrote_image => {}
            b"PLTE"
                if !wrote_palette
                    && !data.is_empty()
                    && data.len() <= entries * 3
                    && data.len().is_multiple_of(3) =>
            {
                if !data
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .all(|rgb| *rgb == [0; 3] || *rgb == [255; 3])
                {
                    return Err(Error::invalid_input(
                        "Bedrock indexed masks require a black-and-white palette",
                    ));
                }
                let inverted: Vec<_> = data.iter().map(|sample| 255 - sample).collect();
                write_chunk(&mut output, b"PLTE", &inverted);
                wrote_palette = true;
            }
            b"IDAT" if wrote_palette => {
                output.extend_from_slice(raw);
                wrote_image |= !data.is_empty();
            }
            b"IEND" if wrote_image && data.is_empty() && rest.is_empty() => {
                output.extend_from_slice(raw);
                return Ok(output);
            }
            b"tRNS" | b"acTL" => {
                return Err(Error::invalid_input(
                    "Bedrock edit masks require an opaque, static PNG",
                ));
            }
            _ if kind[0].is_ascii_lowercase() => {}
            _ => return Err(invalid_png()),
        }
    }
    Err(invalid_png())
}

type PngChunk<'a> = (&'a [u8; 4], &'a [u8], &'a [u8], &'a [u8]);

fn chunk(input: &[u8]) -> Result<PngChunk<'_>, Error> {
    let (length, rest) = input.split_first_chunk::<4>().ok_or_else(invalid_png)?;
    let length = u32::from_be_bytes(*length);
    if length > 0x7fff_ffff {
        return Err(invalid_png());
    }
    let (kind, rest) = rest.split_first_chunk::<4>().ok_or_else(invalid_png)?;
    if !kind.iter().all(u8::is_ascii_alphabetic) {
        return Err(invalid_png());
    }
    let (data, rest) = rest
        .split_at_checked(length as usize)
        .ok_or_else(invalid_png)?;
    let (checksum, remaining) = rest.split_first_chunk::<4>().ok_or_else(invalid_png)?;
    if u32::from_be_bytes(*checksum) != crc32(kind, data) {
        return Err(invalid_png());
    }
    Ok((
        kind,
        data,
        &input[..input.len() - remaining.len()],
        remaining,
    ))
}

fn write_chunk(output: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    output.extend_from_slice(&(data.len() as u32).to_be_bytes());
    output.extend_from_slice(kind);
    output.extend_from_slice(data);
    output.extend_from_slice(&crc32(kind, data).to_be_bytes());
}

fn crc32(kind: &[u8; 4], data: &[u8]) -> u32 {
    // PNG uses the reflected IEEE CRC-32 of the chunk type and data.
    let mut crc = u32::MAX;
    for &byte in kind.iter().chain(data) {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xedb8_8320 * (crc & 1));
        }
    }
    !crc
}

fn invalid_png() -> Error {
    Error::invalid_input("Bedrock image edit mask is not a valid PNG")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn valid_grayscale_png() -> Vec<u8> {
        let mut png = Vec::from(PNG_SIGNATURE);
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&1u32.to_be_bytes());
        ihdr.extend_from_slice(&1u32.to_be_bytes());
        ihdr.extend_from_slice(&[8, 0, 0, 0, 0]);
        write_chunk(&mut png, b"IHDR", &ihdr);
        write_chunk(
            &mut png,
            b"IDAT",
            &[0x78, 0x9c, 0x63, 0x00, 0x00, 0x00, 0x02, 0x00, 0x01],
        );
        write_chunk(&mut png, b"IEND", &[]);
        png
    }

    #[test]
    fn rejects_corrupted_crc_non_ascii_chunk_type_and_31bit_overflow() {
        let valid = valid_grayscale_png();
        assert!(to_bedrock_mask(&valid).is_ok());

        // Flip a CRC bit in the IEND chunk.
        let mut bad_crc = valid.clone();
        *bad_crc.last_mut().unwrap() ^= 1;
        assert!(to_bedrock_mask(&bad_crc).is_err());

        // 31-bit width overflow (>= 2^31) in IHDR.
        let mut huge_dim = Vec::from(PNG_SIGNATURE);
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&0x8000_0000u32.to_be_bytes());
        ihdr.extend_from_slice(&1u32.to_be_bytes());
        ihdr.extend_from_slice(&[8, 0, 0, 0, 0]);
        write_chunk(&mut huge_dim, b"IHDR", &ihdr);
        write_chunk(&mut huge_dim, b"IDAT", &[0]);
        write_chunk(&mut huge_dim, b"IEND", &[]);
        assert!(to_bedrock_mask(&huge_dim).is_err());

        // Non-ASCII chunk type must be rejected even with a valid CRC.
        let mut bad_type = Vec::from(PNG_SIGNATURE);
        write_chunk(&mut bad_type, b"IHDR", &valid[16..29]);
        write_chunk(&mut bad_type, b"t3st", &[]);
        write_chunk(&mut bad_type, b"IDAT", &[0]);
        write_chunk(&mut bad_type, b"IEND", &[]);
        assert!(to_bedrock_mask(&bad_type).is_err());
    }
}
