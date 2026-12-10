use siumai_core::Error;

use crate::image::PNG_SIGNATURE;

const MAX_DECOMPRESSED_MASK_BYTES: usize = 64 * 1024 * 1024;

#[derive(Clone, Copy, PartialEq, Eq)]
enum IdatPhase {
    Before,
    In,
    After,
}

/// Reverse the mask polarity through PNG's palette lookup. Grayscale and indexed
/// PNG share the same scanline layout at depths 1, 2, 4 and 8, including interlaced
/// images. Converting to indexed color keeps the compressed scanlines intact.
pub(crate) fn to_bedrock_mask(input: &[u8]) -> Result<Vec<u8>, Error> {
    let input = input.strip_prefix(PNG_SIGNATURE).ok_or_else(invalid_png)?;
    let (kind, header, _, mut remaining) = chunk(input)?;
    let (
        b"IHDR",
        &[
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            depth,
            color,
            0,
            0,
            interlace @ (0 | 1),
        ],
    ) = (kind, header)
    else {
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
    let expected_raw_bytes = expected_scanline_bytes(width, height, depth, interlace)
        .filter(|&size| size <= MAX_DECOMPRESSED_MASK_BYTES)
        .ok_or_else(invalid_png)?;

    let mut output = Vec::with_capacity(input.len() + 800);
    output.extend_from_slice(PNG_SIGNATURE);
    let mut header = header.to_vec();
    header[9] = 3;
    write_chunk(&mut output, b"IHDR", &header);

    let entries = 1usize << depth;
    let mut palette_entries: Option<usize> = (color == 0).then_some(entries);
    if color == 0 {
        let palette: Vec<_> = (0..entries)
            .rev()
            .flat_map(|index| [(index * 255 / (entries - 1)) as u8; 3])
            .collect();
        write_chunk(&mut output, b"PLTE", &palette);
    }
    let mut idat_phase = IdatPhase::Before;
    let mut idat_stream = Vec::new();
    while !remaining.is_empty() {
        let (kind, data, raw, rest) = chunk(remaining)?;
        remaining = rest;
        match kind {
            // PNG forbids PLTE chunks in grayscale (color type 0), duplicate PLTE, or PLTE after IDAT.
            b"PLTE"
                if color == 3
                    && palette_entries.is_none()
                    && idat_phase == IdatPhase::Before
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
                palette_entries = Some(data.len() / 3);
            }
            b"IDAT" if palette_entries.is_some() && idat_phase != IdatPhase::After => {
                idat_phase = IdatPhase::In;
                output.extend_from_slice(raw);
                idat_stream.extend_from_slice(data);
            }
            b"IEND"
                if idat_phase != IdatPhase::Before
                    && !idat_stream.is_empty()
                    && data.is_empty()
                    && rest.is_empty() =>
            {
                validate_pixel_stream(
                    &idat_stream,
                    width,
                    height,
                    depth,
                    interlace,
                    expected_raw_bytes,
                )?;
                output.extend_from_slice(raw);
                return Ok(output);
            }
            b"tRNS" | b"acTL" => {
                return Err(Error::invalid_input(
                    "Bedrock edit masks require an opaque, static PNG",
                ));
            }
            _ if kind[0].is_ascii_lowercase() => {
                if idat_phase == IdatPhase::In {
                    idat_phase = IdatPhase::After;
                }
            }
            _ => return Err(invalid_png()),
        }
    }
    Err(invalid_png())
}

fn scanline_bytes(width: u32, depth: u8) -> Option<usize> {
    let bits = usize::try_from(width)
        .ok()?
        .checked_mul(usize::from(depth))?;
    let payload = bits.checked_add(7)? / 8;
    payload.checked_add(1)
}

fn expected_scanline_bytes(width: u32, height: u32, depth: u8, interlace: u8) -> Option<usize> {
    if interlace == 0 {
        let row = scanline_bytes(width, depth)?;
        return row.checked_mul(usize::try_from(height).ok()?);
    }
    const PASSES: [(u32, u32, u32, u32); 7] = [
        (0, 0, 8, 8),
        (4, 0, 8, 8),
        (0, 4, 4, 8),
        (2, 0, 4, 4),
        (0, 2, 2, 4),
        (1, 0, 2, 2),
        (0, 1, 1, 2),
    ];
    let mut total = 0usize;
    for (x0, y0, dx, dy) in PASSES {
        if width <= x0 || height <= y0 {
            continue;
        }
        let pass_w = (width - 1 - x0) / dx + 1;
        let pass_h = (height - 1 - y0) / dy + 1;
        let row = scanline_bytes(pass_w, depth)?;
        let pass_bytes = row.checked_mul(usize::try_from(pass_h).ok()?)?;
        total = total.checked_add(pass_bytes)?;
    }
    Some(total)
}

fn validate_pixel_stream(
    idat: &[u8],
    width: u32,
    height: u32,
    depth: u8,
    interlace: u8,
    expected_raw_bytes: usize,
) -> Result<(), Error> {
    let decompressed =
        miniz_oxide::inflate::decompress_to_vec_zlib_with_limit(idat, expected_raw_bytes)
            .map_err(|_| invalid_png())?;
    if decompressed.len() != expected_raw_bytes {
        return Err(invalid_png());
    }
    if interlace == 0 {
        let row = scanline_bytes(width, depth).ok_or_else(invalid_png)?;
        for line in decompressed.chunks_exact(row) {
            if line[0] > 4 {
                return Err(invalid_png());
            }
        }
    } else {
        const PASSES: [(u32, u32, u32, u32); 7] = [
            (0, 0, 8, 8),
            (4, 0, 8, 8),
            (0, 4, 4, 8),
            (2, 0, 4, 4),
            (0, 2, 2, 4),
            (1, 0, 2, 2),
            (0, 1, 1, 2),
        ];
        let mut cursor = 0usize;
        for (x0, y0, dx, dy) in PASSES {
            if width <= x0 || height <= y0 {
                continue;
            }
            let pass_w = (width - 1 - x0) / dx + 1;
            let pass_h = (height - 1 - y0) / dy + 1;
            let row = scanline_bytes(pass_w, depth).ok_or_else(invalid_png)?;
            let pass_bytes = row * (pass_h as usize);
            for line in decompressed[cursor..cursor + pass_bytes].chunks_exact(row) {
                if line[0] > 4 {
                    return Err(invalid_png());
                }
            }
            cursor += pass_bytes;
        }
    }
    Ok(())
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
            &[0x78, 0x9c, 0x63, 0x60, 0x00, 0x00, 0x00, 0x02, 0x00, 0x01],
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

        // Grayscale PNG with PLTE chunk is forbidden by the PNG spec.
        let mut gray_plte = Vec::from(PNG_SIGNATURE);
        write_chunk(&mut gray_plte, b"IHDR", &valid[16..29]);
        write_chunk(&mut gray_plte, b"PLTE", &[0, 0, 0, 255, 255, 255]);
        write_chunk(
            &mut gray_plte,
            b"IDAT",
            &[0x78, 0x9c, 0x63, 0x60, 0x00, 0x00, 0x00, 0x02, 0x00, 0x01],
        );
        write_chunk(&mut gray_plte, b"IEND", &[]);
        assert!(to_bedrock_mask(&gray_plte).is_err());

        // Non-contiguous IDAT chunks separated by an ancillary chunk must be rejected.
        let mut split_idat = Vec::from(PNG_SIGNATURE);
        write_chunk(&mut split_idat, b"IHDR", &valid[16..29]);
        write_chunk(&mut split_idat, b"IDAT", &[0x78, 0x9c, 0x63, 0x60, 0x00]);
        write_chunk(&mut split_idat, b"tEXt", b"k\0v");
        write_chunk(&mut split_idat, b"IDAT", &[0x00, 0x00, 0x02, 0x00, 0x01]);
        write_chunk(&mut split_idat, b"IEND", &[]);
        assert!(to_bedrock_mask(&split_idat).is_err());

        // Corrupted / non-decompressable IDAT payload must be rejected even with valid CRC.
        let mut bad_zlib = Vec::from(PNG_SIGNATURE);
        write_chunk(&mut bad_zlib, b"IHDR", &valid[16..29]);
        write_chunk(&mut bad_zlib, b"IDAT", &[0x00, 0x01, 0x02, 0x03]);
        write_chunk(&mut bad_zlib, b"IEND", &[]);
        assert!(to_bedrock_mask(&bad_zlib).is_err());
    }
}
