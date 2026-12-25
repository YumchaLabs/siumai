use std::collections::BTreeSet;

use base64::{Engine, engine::general_purpose::STANDARD};
use serde_json::{Value, json};
use siumai_core::{Error, MediaData, MediaPart};

use crate::BedrockS3SourceAnnotation;

const MAX_IMAGE_BYTES: usize = 3_932_160;
const MAX_DOCUMENT_BYTES: usize = 4_718_592;
const MAX_VIDEO_BYTES: usize = 25 * 1024 * 1024;
const MAX_IMAGE_EDGE: u32 = 8000;
const MAX_S3_URI_BYTES: usize = 1024;

/// Tracks document block names across one Bedrock Converse request so repeated
/// or unnamed attachments are deterministically deduplicated (`document`, `document-2`, ...).
#[derive(Default)]
pub(super) struct DocumentNameRegistry {
    used: BTreeSet<String>,
}

impl DocumentNameRegistry {
    pub(super) fn next_name(&mut self, raw_name: Option<&str>) -> String {
        let base = document_name(raw_name.unwrap_or_default());
        if self.used.insert(base.clone()) {
            return base;
        }
        let mut suffix: usize = 2;
        loop {
            let suffix_text = format!("-{suffix}");
            let max_prefix = 200_usize.saturating_sub(suffix_text.len());
            let prefix = base[..base.len().min(max_prefix)].trim_end();
            let candidate = if prefix.is_empty() {
                format!("document{suffix_text}")
            } else {
                format!("{prefix}{suffix_text}")
            };
            if self.used.insert(candidate.clone()) {
                return candidate;
            }
            suffix = suffix.saturating_add(1);
        }
    }
}

pub(super) struct InlineMedia<'a> {
    bytes: &'a [u8],
    key: &'static str,
}

impl InlineMedia<'_> {
    pub(super) fn encoded_len(&self) -> usize {
        // The decoded media size was already checked against its Bedrock limit.
        self.bytes.len().div_ceil(3) * 4
    }

    pub(super) fn encode(self, block: &mut Value) {
        block[self.key]["source"]["bytes"] = Value::String(STANDARD.encode(self.bytes));
    }
}

pub(super) fn image_format(mime: &str) -> Option<&'static str> {
    Some(match mime {
        "image/png" => "png",
        "image/jpeg" => "jpeg",
        "image/gif" => "gif",
        "image/webp" => "webp",
        _ => return None,
    })
}

pub(super) fn video_format(mime: &str) -> Option<&'static str> {
    Some(match mime {
        "video/x-matroska" => "mkv",
        "video/quicktime" => "mov",
        "video/mp4" => "mp4",
        "video/webm" => "webm",
        "video/x-flv" => "flv",
        "video/mpeg" => "mpeg",
        "video/mpg" => "mpg",
        "video/wmv" | "video/x-ms-wmv" => "wmv",
        "video/3gpp" => "three_gp",
        _ => return None,
    })
}

pub(super) fn plan_image<'a>(
    media: &'a MediaPart,
    s3_annotation: Option<&BedrockS3SourceAnnotation>,
) -> Result<(Value, Option<InlineMedia<'a>>), Error> {
    let format = image_format(&media.media_type)
        .ok_or_else(|| Error::unsupported("unsupported Bedrock image media type"))?;
    match &media.data {
        MediaData::Bytes(bytes) => {
            reject_s3_annotation_for_bytes(s3_annotation)?;
            let bytes = validate_inline_bytes(bytes, MAX_IMAGE_BYTES)?;
            validate_dimensions(format, bytes)?;
            Ok((
                json!({"image": {"format": format, "source": {"bytes": ""}}}),
                Some(InlineMedia {
                    bytes,
                    key: "image",
                }),
            ))
        }
        MediaData::Url(url) => {
            let s3 = s3_location(url, s3_annotation)?;
            Ok((
                json!({"image": {"format": format, "source": {"s3Location": s3}}}),
                None,
            ))
        }
        _ => Err(Error::unsupported("unsupported Bedrock image media source")),
    }
}

pub(super) fn plan_video<'a>(
    media: &'a MediaPart,
    s3_annotation: Option<&BedrockS3SourceAnnotation>,
) -> Result<(Value, Option<InlineMedia<'a>>), Error> {
    let format = video_format(&media.media_type)
        .ok_or_else(|| Error::unsupported("unsupported Bedrock video media type"))?;
    match &media.data {
        MediaData::Bytes(bytes) => {
            reject_s3_annotation_for_bytes(s3_annotation)?;
            let bytes = validate_inline_bytes(bytes, MAX_VIDEO_BYTES)?;
            Ok((
                json!({"video": {"format": format, "source": {"bytes": ""}}}),
                Some(InlineMedia {
                    bytes,
                    key: "video",
                }),
            ))
        }
        MediaData::Url(url) => {
            let s3 = s3_location(url, s3_annotation)?;
            Ok((
                json!({"video": {"format": format, "source": {"s3Location": s3}}}),
                None,
            ))
        }
        _ => Err(Error::unsupported("unsupported Bedrock video media source")),
    }
}

pub(super) fn plan_document<'a>(
    media: &'a MediaPart,
    citations: bool,
    s3_annotation: Option<&BedrockS3SourceAnnotation>,
    names: &mut DocumentNameRegistry,
) -> Result<(Value, Option<InlineMedia<'a>>), Error> {
    let format = match media.media_type.as_str() {
        "application/pdf" => "pdf",
        "text/csv" => "csv",
        "application/msword" => "doc",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document" => "docx",
        "application/vnd.ms-excel" => "xls",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet" => "xlsx",
        "text/html" => "html",
        "text/plain" => "txt",
        "text/markdown" => "md",
        _ => {
            return Err(Error::unsupported(
                "unsupported Bedrock document media type",
            ));
        }
    };
    let name = names.next_name(media.name.as_deref());
    let mut block = json!({"document": {"format": format, "name": name}});
    if citations {
        block["document"]["citations"] = json!({"enabled": true});
    }
    match &media.data {
        MediaData::Bytes(bytes) => {
            reject_s3_annotation_for_bytes(s3_annotation)?;
            let bytes = validate_inline_bytes(bytes, MAX_DOCUMENT_BYTES)?;
            if citations && format == "txt" {
                let text = std::str::from_utf8(bytes).map_err(|source| {
                    Error::invalid_input("Bedrock cited plain text must be UTF-8")
                        .with_source(source)
                })?;
                // Include escaped text in the normal JSON size check.
                block["document"]["source"] = json!({"text": text});
                return Ok((block, None));
            }
            block["document"]["source"] = json!({"bytes": ""});
            Ok((
                block,
                Some(InlineMedia {
                    bytes,
                    key: "document",
                }),
            ))
        }
        MediaData::Url(url) => {
            let s3 = s3_location(url, s3_annotation)?;
            block["document"]["source"] = json!({"s3Location": s3});
            Ok((block, None))
        }
        _ => Err(Error::unsupported(
            "unsupported Bedrock document media source",
        )),
    }
}

pub(super) fn validate_encoded_image(image: &Value) -> Result<(), Error> {
    let invalid = || Error::invalid_input("invalid Bedrock tool result image");
    let image = image
        .as_object()
        .filter(|image| image.len() == 2)
        .ok_or_else(invalid)?;
    let format = image
        .get("format")
        .and_then(Value::as_str)
        .ok_or_else(invalid)?;
    let encoded = image
        .get("source")
        .and_then(Value::as_object)
        .filter(|source| source.len() == 1)
        .and_then(|source| source.get("bytes")?.as_str())
        .ok_or_else(invalid)?;
    if encoded.len() > MAX_IMAGE_BYTES.div_ceil(3) * 4 {
        return Err(invalid());
    }
    let bytes = STANDARD
        .decode(encoded)
        .map_err(|source| invalid().with_source(source))?;
    if bytes.len() > MAX_IMAGE_BYTES {
        return Err(invalid());
    }
    validate_dimensions(format, &bytes)
}

fn reject_s3_annotation_for_bytes(
    s3_annotation: Option<&BedrockS3SourceAnnotation>,
) -> Result<(), Error> {
    if s3_annotation.is_some() {
        return Err(Error::invalid_input(
            "Bedrock S3 source annotations require an s3:// media URL",
        ));
    }
    Ok(())
}

fn validate_inline_bytes(bytes: &[u8], maximum: usize) -> Result<&[u8], Error> {
    if bytes.is_empty() || bytes.len() > maximum {
        return Err(Error::invalid_input(
            "Bedrock inline media exceeds its size constraints",
        ));
    }
    Ok(bytes)
}

fn s3_location(
    uri: &str,
    s3_annotation: Option<&BedrockS3SourceAnnotation>,
) -> Result<Value, Error> {
    let Some(rest) = uri
        .strip_prefix("s3://")
        .or_else(|| uri.strip_prefix("S3://"))
    else {
        return Err(Error::unsupported(
            "Bedrock media URL input only supports s3:// URIs",
        ));
    };
    if uri.len() > MAX_S3_URI_BYTES || uri.chars().any(|ch| ch.is_control() || ch.is_whitespace()) {
        return Err(Error::invalid_input("invalid Bedrock s3:// media URI"));
    }
    let Some((bucket, key)) = rest.split_once('/') else {
        return Err(Error::invalid_input(
            "Bedrock s3:// media URI must include both bucket and object key",
        ));
    };
    let valid_bucket = (3..=63).contains(&bucket.len())
        && bucket
            .as_bytes()
            .first()
            .is_some_and(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit())
        && bucket
            .as_bytes()
            .last()
            .is_some_and(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit())
        && bucket.bytes().all(|byte| {
            byte.is_ascii_lowercase() || byte.is_ascii_digit() || matches!(byte, b'.' | b'-')
        });
    if !valid_bucket || key.is_empty() {
        return Err(Error::invalid_input(
            "Bedrock s3:// media URI has an invalid bucket name or empty key",
        ));
    }
    let normalized_uri = format!("s3://{rest}");
    let mut location = json!({"uri": normalized_uri});
    if let Some(owner) = s3_annotation.and_then(BedrockS3SourceAnnotation::bucket_owner) {
        if owner.len() != 12 || !owner.bytes().all(|byte| byte.is_ascii_digit()) {
            return Err(Error::invalid_input(
                "Bedrock S3 bucket_owner must be a 12-digit AWS account ID",
            ));
        }
        location["bucketOwner"] = json!(owner);
    }
    Ok(location)
}

fn validate_dimensions(format: &str, bytes: &[u8]) -> Result<(), Error> {
    let dimensions = match format {
        "png" => png_dimensions(bytes),
        "jpeg" => jpeg_dimensions(bytes),
        "gif" => gif_dimensions(bytes),
        "webp" => webp_dimensions(bytes),
        _ => None,
    };
    let (width, height) = dimensions.ok_or_else(|| {
        Error::invalid_input("Bedrock image requires a valid header for its declared format")
    })?;
    if !(1..=MAX_IMAGE_EDGE).contains(&width) || !(1..=MAX_IMAGE_EDGE).contains(&height) {
        return Err(Error::invalid_input(
            "Bedrock image dimensions must be within 1 to 8000 pixels",
        ));
    }
    Ok(())
}

fn png_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    let header = bytes.strip_prefix(b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR")?;
    Some((
        u32::from_be_bytes(header.get(..4)?.try_into().ok()?),
        u32::from_be_bytes(header.get(4..8)?.try_into().ok()?),
    ))
}

fn gif_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    let header = bytes
        .strip_prefix(b"GIF87a")
        .or_else(|| bytes.strip_prefix(b"GIF89a"))?;
    Some((
        u16::from_le_bytes(header.get(..2)?.try_into().ok()?).into(),
        u16::from_le_bytes(header.get(2..4)?.try_into().ok()?).into(),
    ))
}

fn jpeg_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    let mut input = bytes.strip_prefix(&[0xff, 0xd8])?;
    // Walk length-delimited segments before the first scan. The image byte cap
    // bounds the work even when metadata precedes the frame header.
    while let Some(markers) = input.strip_prefix(&[0xff]) {
        let offset = markers.iter().position(|&byte| byte != 0xff)?;
        let (&marker, rest) = markers.get(offset..)?.split_first()?;
        if matches!(marker, 0x00 | 0xd8..=0xda) {
            return None;
        }
        if matches!(marker, 0x01 | 0xd0..=0xd7) {
            input = rest;
            continue;
        }
        let size = usize::from(u16::from_be_bytes(rest.get(..2)?.try_into().ok()?));
        if size < 2 {
            return None;
        }
        let (segment, remaining) = rest.split_at_checked(size)?;
        if matches!(marker, 0xc0..=0xc3 | 0xc5..=0xc7 | 0xc9..=0xcb | 0xcd..=0xcf) {
            let height = u16::from_be_bytes(segment.get(3..5)?.try_into().ok()?);
            let width = u16::from_be_bytes(segment.get(5..7)?.try_into().ok()?);
            return Some((width.into(), height.into()));
        }
        input = remaining;
    }
    None
}

fn webp_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    if !bytes.starts_with(b"RIFF") || bytes.get(8..12)? != b"WEBP" {
        return None;
    }
    let size = u32::from_le_bytes(bytes.get(16..20)?.try_into().ok()?) as usize;
    let chunk = bytes.get(20..)?.get(..size)?;
    match bytes.get(12..16)? {
        b"VP8X" => {
            let dimension = |offset| {
                let [a, b, c] = *chunk.get(offset..offset + 3)? else {
                    return None;
                };
                Some(1 + u32::from_le_bytes([a, b, c, 0]))
            };
            Some((dimension(4)?, dimension(7)?))
        }
        b"VP8 " if chunk.get(3..6)? == [0x9d, 0x01, 0x2a] => {
            let width = u16::from_le_bytes(chunk.get(6..8)?.try_into().ok()?) & 0x3fff;
            let height = u16::from_le_bytes(chunk.get(8..10)?.try_into().ok()?) & 0x3fff;
            Some((width.into(), height.into()))
        }
        b"VP8L" if chunk.first() == Some(&0x2f) => {
            let packed = u32::from_le_bytes(chunk.get(1..5)?.try_into().ok()?);
            Some(((packed & 0x3fff) + 1, ((packed >> 14) & 0x3fff) + 1))
        }
        _ => None,
    }
}

fn document_name(name: &str) -> String {
    let mut output = String::new();
    let mut space = false;
    let basename = name.rsplit(['/', '\\']).next().unwrap_or_default();
    for character in basename.chars() {
        if character.is_ascii_alphanumeric() || matches!(character, '-' | '(' | ')' | '[' | ']') {
            if space {
                output.push(' ');
            }
            output.push(character);
            if output.len() >= 200 {
                break;
            }
            space = false;
        } else if !output.is_empty() {
            space = true;
        }
    }
    output.truncate(200);
    if output.is_empty() {
        "document".to_owned()
    } else {
        output.trim_end().to_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_dimensions_from_each_supported_image_header() {
        for width in [8000_u16, 8001] {
            let png = [
                b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR".as_slice(),
                &u32::from(width).to_be_bytes(),
                &32_u32.to_be_bytes(),
            ]
            .concat();
            let jpeg = [
                b"\xff\xd8\xff\xe1\x00\x04ab\xff\xc2\x00\x08\x08\x00\x20".as_slice(),
                &width.to_be_bytes(),
                b"\x01",
            ]
            .concat();
            let gif = [
                b"GIF89a".as_slice(),
                &width.to_le_bytes(),
                &32_u16.to_le_bytes(),
            ]
            .concat();
            let webp = [
                b"RIFF\x16\0\0\0WEBPVP8X\x0a\0\0\0\0\0\0\0".as_slice(),
                &(width - 1).to_le_bytes(),
                b"\0\x1f\0\0",
            ]
            .concat();
            for (format, bytes) in [("png", png), ("jpeg", jpeg), ("gif", gif), ("webp", webp)] {
                assert_eq!(
                    validate_dimensions(format, &bytes).is_ok(),
                    width == 8000,
                    "{format}"
                );
                assert!(validate_dimensions(format, &bytes[..6]).is_err());
            }
        }
    }
}
