use base64::{Engine as _, engine::general_purpose::STANDARD};
use serde_json::{Value, json};
use siumai_core::{
    ContentPart, Error, ErrorKind, MediaData, MediaPart, MessageRole, ProviderScope,
};

use super::content::{
    ResponsesAudioFormat, ResponsesFileReference, ResponsesMediaIntent, ResponsesVideoReference,
};

const MAX_AUDIO_URL_BYTES: usize = 50 * 1024 * 1024;
pub(super) const MAX_DECODED_AUDIO_BYTES: usize = 64 * 1024 * 1024;
const MAX_AUDIO_SECONDS: usize = 20 * 60;

/// Media kinds accepted by one Responses-compatible wire dialect.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResponsesMediaDialect {
    image_input: bool,
    video_input: bool,
    file_input: bool,
    audio_input: bool,
}

impl ResponsesMediaDialect {
    /// Baseline Responses behavior. Dialects with direct audio support opt in explicitly.
    pub const fn native() -> Self {
        Self {
            image_input: true,
            video_input: false,
            file_input: true,
            audio_input: false,
        }
    }

    pub const fn with_image_input(mut self, enabled: bool) -> Self {
        self.image_input = enabled;
        self
    }

    pub const fn with_video_input(mut self, enabled: bool) -> Self {
        self.video_input = enabled;
        self
    }

    pub const fn with_file_input(mut self, enabled: bool) -> Self {
        self.file_input = enabled;
        self
    }

    /// Allow `input_audio` and use it automatically for audio media in user messages.
    pub const fn with_audio_input(mut self, enabled: bool) -> Self {
        self.audio_input = enabled;
        self
    }
}

impl Default for ResponsesMediaDialect {
    fn default() -> Self {
        Self::native()
    }
}

pub(super) struct RequestMediaEncoder {
    dialect: ResponsesMediaDialect,
    known_decoded_audio_bytes: usize,
}

impl RequestMediaEncoder {
    pub(super) fn new(dialect: ResponsesMediaDialect) -> Self {
        Self {
            dialect,
            known_decoded_audio_bytes: 0,
        }
    }

    pub(super) fn encode(
        &mut self,
        part: &ContentPart,
        intent: Option<&ResponsesMediaIntent>,
        role: MessageRole,
        scope: &ProviderScope,
        maximum_bytes: Option<usize>,
    ) -> Result<Option<Value>, Error> {
        let block = match intent {
            Some(ResponsesMediaIntent::Audio { file, format }) => {
                if !self.dialect.audio_input {
                    return Err(Error::unsupported(
                        "this Responses dialect does not support direct audio input",
                    ));
                }
                self.encode_audio(part, role, scope, file.as_ref(), *format, maximum_bytes)?
            }
            Some(ResponsesMediaIntent::File(file)) => {
                require_user_media(role)?;
                if let Some(file) = file {
                    if !self.dialect.file_input {
                        return Err(Error::unsupported(
                            "this Responses dialect does not support generic file input",
                        ));
                    }
                    json!({"type": "input_file", "file_id": file_id(part, file, scope)?})
                } else {
                    encode_media(media_part(part)?, self.dialect, true, maximum_bytes)?
                }
            }
            Some(ResponsesMediaIntent::Video(reference)) => {
                require_user_media(role)?;
                require_reference_anchor(part)?;
                match reference {
                    ResponsesVideoReference::Server(file) => json!({
                        "type": "input_video_reference", "execution": "server", "file_id": file.file_id_for(scope)?,
                    }),
                    ResponsesVideoReference::Client(id) => json!({
                        "type": "input_video_reference", "execution": "client", "video_id": id.as_str(),
                    }),
                }
            }
            None => match part {
                ContentPart::Media(media)
                    if self.dialect.audio_input && is_audio(&media.media_type) =>
                {
                    self.encode_audio(part, role, scope, None, None, maximum_bytes)?
                }
                ContentPart::Media(media) => {
                    encode_media(media, self.dialect, false, maximum_bytes)?
                }
                _ => return Ok(None),
            },
        };
        Ok(Some(block))
    }

    pub(super) fn encode_tool_output_media(
        &self,
        media: &MediaPart,
        maximum_bytes: Option<usize>,
    ) -> Result<Value, Error> {
        encode_media(media, self.dialect, false, maximum_bytes)
    }

    fn encode_audio(
        &mut self,
        part: &ContentPart,
        role: MessageRole,
        scope: &ProviderScope,
        file: Option<&ResponsesFileReference>,
        format: Option<ResponsesAudioFormat>,
        maximum_bytes: Option<usize>,
    ) -> Result<Value, Error> {
        require_user_media(role)?;
        if let Some(format) = format {
            format.validate()?;
        }
        let mut block = if let Some(file) = file {
            json!({"type": "input_audio", "file_id": file_id(part, file, scope)?})
        } else {
            let url = self.inline_audio(media_part(part)?, format, maximum_bytes)?;
            let mut block = json!({"type": "input_audio"});
            block["audio_url"] = Value::String(url);
            block
        };
        if let Some(format) = format {
            block["format"] = json!(format);
        }
        Ok(block)
    }

    fn inline_audio(
        &mut self,
        media: &MediaPart,
        format: Option<ResponsesAudioFormat>,
        maximum_bytes: Option<usize>,
    ) -> Result<String, Error> {
        let media_type = audio_media_type(&media.media_type)?;
        if format.is_some_and(|format| format.media_type() != media_type) {
            return Err(Error::invalid_input(
                "OpenAI Responses audio MIME type conflicts with format",
            ));
        }
        if media_type == "audio/pcm" && format.is_none() {
            return Err(Error::invalid_input(
                "OpenAI Responses raw PCM requires format.sample_rate",
            ));
        }
        let prefix = format!("data:{media_type};base64,");
        match &media.data {
            MediaData::Bytes(bytes) => {
                let encoded = base64::encoded_len(bytes.len(), true).ok_or_else(audio_url_limit)?;
                let length = prefix.len().saturating_add(encoded);
                check_audio_url_size(length)?;
                check_request_media_size(length, maximum_bytes)?;
                self.observe_audio_bytes(bytes, media_type, format)?;
                let mut url = prefix;
                STANDARD.encode_string(bytes, &mut url);
                Ok(url)
            }
            MediaData::Url(url) => {
                check_audio_url_size(url.len())?;
                check_request_media_size(url.len(), maximum_bytes)?;
                let (header, payload) = url
                    .strip_prefix("data:")
                    .and_then(|value| value.split_once(";base64,"))
                    .ok_or_else(|| {
                        Error::invalid_input("OpenAI Responses audio requires a base64 data URL")
                    })?;
                if audio_media_type(header)? != media_type {
                    return Err(Error::invalid_input(
                        "OpenAI Responses audio data URL conflicts with the media MIME type",
                    ));
                }
                let bytes = STANDARD.decode(payload).map_err(|_| {
                    Error::invalid_input("OpenAI Responses audio data URL contains invalid base64")
                })?;
                self.observe_audio_bytes(&bytes, media_type, format)?;
                Ok(url.clone())
            }
            _ => Err(Error::unsupported(
                "OpenAI Responses does not support this audio input source",
            )),
        }
    }

    fn observe_audio_bytes(
        &mut self,
        bytes: &[u8],
        media_type: &str,
        format: Option<ResponsesAudioFormat>,
    ) -> Result<(), Error> {
        if bytes.is_empty() {
            return Err(Error::invalid_input(
                "OpenAI Responses audio must contain non-empty bytes",
            ));
        }
        let known_audio = match format {
            Some(ResponsesAudioFormat::Pcm { sample_rate }) => {
                if !bytes.len().is_multiple_of(2) {
                    return Err(Error::invalid_input(
                        "OpenAI Responses raw PCM requires complete 16-bit samples",
                    ));
                }
                Some((bytes.len(), sample_rate as usize * 2))
            }
            _ if media_type == "audio/wav" => {
                uncompressed_wav(bytes).map(|wav| (wav.data_bytes, wav.bytes_per_second))
            }
            _ => None,
        };
        if let Some((decoded_bytes, bytes_per_second)) = known_audio {
            if decoded_bytes == 0 {
                return Err(Error::invalid_input(
                    "OpenAI Responses audio must contain non-empty samples",
                ));
            }
            if decoded_bytes > bytes_per_second.saturating_mul(MAX_AUDIO_SECONDS) {
                return Err(Error::invalid_input(
                    "OpenAI Responses audio clips must be at most 20 minutes",
                ));
            }
            self.charge_decoded_audio(decoded_bytes)?;
        }
        Ok(())
    }

    pub(super) fn charge_decoded_audio(&mut self, bytes: usize) -> Result<(), Error> {
        let total = self.known_decoded_audio_bytes.saturating_add(bytes);
        if total > MAX_DECODED_AUDIO_BYTES {
            return Err(Error::invalid_input(
                "OpenAI Responses requests allow at most 64 MiB of decoded audio",
            ));
        }
        self.known_decoded_audio_bytes = total;
        Ok(())
    }
}

fn require_user_media(role: MessageRole) -> Result<(), Error> {
    if role == MessageRole::User {
        Ok(())
    } else {
        Err(Error::invalid_input(
            "OpenAI Responses native input media requires a user message",
        ))
    }
}

fn file_id<'a>(
    part: &ContentPart,
    file: &'a ResponsesFileReference,
    scope: &ProviderScope,
) -> Result<&'a str, Error> {
    require_reference_anchor(part)?;
    file.file_id_for(scope)
}

fn require_reference_anchor(part: &ContentPart) -> Result<(), Error> {
    if !matches!(part, ContentPart::Text { text } if text.is_empty()) {
        return Err(Error::invalid_input(
            "OpenAI Responses media references require an empty text content anchor",
        ));
    }
    Ok(())
}

fn media_part(part: &ContentPart) -> Result<&MediaPart, Error> {
    match part {
        ContentPart::Media(media) => Ok(media),
        _ => Err(Error::invalid_input(
            "OpenAI Responses inline media intent requires a media content part",
        )),
    }
}

fn is_audio(media_type: &str) -> bool {
    media_type
        .split_once('/')
        .is_some_and(|(kind, _)| kind.eq_ignore_ascii_case("audio"))
}

fn audio_media_type(value: &str) -> Result<&'static str, Error> {
    [
        "audio/wav",
        "audio/mpeg",
        "audio/mp4",
        "audio/webm",
        "audio/ogg",
        "audio/pcm",
    ]
    .into_iter()
    .find(|media_type| value.eq_ignore_ascii_case(media_type))
    .ok_or_else(|| Error::unsupported("OpenAI Responses audio input has an unsupported MIME type"))
}

fn check_audio_url_size(length: usize) -> Result<(), Error> {
    if length > MAX_AUDIO_URL_BYTES {
        Err(audio_url_limit())
    } else {
        Ok(())
    }
}

fn audio_url_limit() -> Error {
    Error::invalid_input(
        "OpenAI Responses audio data URLs must be at most 50 MiB including the prefix",
    )
}

pub(super) struct UncompressedWav {
    pub(super) data_bytes: usize,
    pub(super) bytes_per_second: usize,
    pub(super) sample_frames: u64,
    pub(super) sample_rate: u32,
}

pub(super) fn uncompressed_wav(bytes: &[u8]) -> Option<UncompressedWav> {
    if bytes.get(..4)? != b"RIFF" || bytes.get(8..12)? != b"WAVE" {
        return None;
    }
    let mut chunks = bytes.get(12..)?;
    let mut format = None;
    let mut data_size = None;
    while let Some(header) = chunks.get(..8) {
        let length = u32::from_le_bytes(header[4..8].try_into().ok()?) as usize;
        let data = chunks.get(8..)?.get(..length)?;
        match &header[..4] {
            b"fmt " => format = Some(uncompressed_wav_format(data)?),
            b"data" => data_size = Some(length),
            _ => {}
        }
        if let (Some(data_bytes), Some((sample_rate, block_align, byte_rate))) = (data_size, format)
        {
            let block_align = usize::from(block_align);
            return data_bytes
                .is_multiple_of(block_align)
                .then_some(UncompressedWav {
                    data_bytes,
                    bytes_per_second: byte_rate as usize,
                    sample_frames: (data_bytes / block_align) as u64,
                    sample_rate,
                });
        }
        chunks = chunks.get(8..)?.get(length.checked_add(length % 2)?..)?;
    }
    None
}

fn uncompressed_wav_format(format: &[u8]) -> Option<(u32, u16, u32)> {
    format.get(..16)?;
    match format.get(..2)? {
        [1 | 3, 0] => {}
        [0xfe, 0xff] => {
            let extension_size = u16::from_le_bytes(format.get(16..18)?.try_into().ok()?);
            if extension_size < 22
                || format.len() < 18 + usize::from(extension_size)
                || !matches!(format.get(24..28)?, [1 | 3, 0, 0, 0])
                || format.get(28..40)? != b"\x00\x00\x10\x00\x80\x00\x00\xaa\x00\x38\x9b\x71"
            {
                return None;
            }
        }
        _ => return None,
    }
    let sample_rate = u32::from_le_bytes(format.get(4..8)?.try_into().ok()?);
    let byte_rate = u32::from_le_bytes(format.get(8..12)?.try_into().ok()?);
    let block_align = u16::from_le_bytes(format.get(12..14)?.try_into().ok()?);
    (byte_rate != 0 && sample_rate.checked_mul(u32::from(block_align)) == Some(byte_rate))
        .then_some((sample_rate, block_align, byte_rate))
}

fn encode_media(
    media: &MediaPart,
    dialect: ResponsesMediaDialect,
    force_file: bool,
    maximum_bytes: Option<usize>,
) -> Result<Value, Error> {
    if !dialect.video_input
        && (media
            .media_type
            .split_once('/')
            .is_some_and(|(kind, _)| kind.eq_ignore_ascii_case("video"))
            || matches!(&media.data, MediaData::Url(url) if url.get(..11).is_some_and(|prefix| prefix.eq_ignore_ascii_case("data:video/"))))
    {
        return Err(Error::unsupported(
            "OpenAI Responses requires a video_read tool and a typed video reference, not inline video or a video URL",
        ));
    }
    let is_image = !force_file && media.media_type.starts_with("image/");
    let is_video = !force_file && media.media_type.starts_with("video/");
    if maximum_bytes.is_some() {
        let length = match &media.data {
            MediaData::Bytes(bytes) => base64::encoded_len(bytes.len(), true)
                .unwrap_or(usize::MAX)
                .saturating_add("data:;base64,".len())
                .saturating_add(media.media_type.len()),
            MediaData::Url(url) => url.len(),
            _ => 0,
        };
        check_request_media_size(length, maximum_bytes)?;
    }
    match (&media.data, is_image, is_video) {
        (_, true, _) if !dialect.image_input => Err(Error::new(
            ErrorKind::Unsupported,
            "this Responses dialect does not support image input",
        )),
        (_, _, true) if !dialect.video_input => Err(Error::new(
            ErrorKind::Unsupported,
            "this Responses dialect does not support video input",
        )),
        (_, false, false) if !dialect.file_input => Err(Error::new(
            ErrorKind::Unsupported,
            "this Responses dialect does not support generic file input",
        )),
        (MediaData::Url(url), true, _) => Ok(json!({
            "type": "input_image",
            "image_url": url,
        })),
        (MediaData::Url(url), _, true) => Ok(json!({
            "type": "input_video",
            "video_url": url,
        })),
        (MediaData::Url(url), false, false) => Ok(json!({
            "type": "input_file",
            "file_url": url,
        })),
        (MediaData::Bytes(bytes), true, _) => {
            let encoded = STANDARD.encode(bytes.as_ref());
            Ok(json!({
                "type": "input_image",
                "image_url": format!("data:{};base64,{encoded}", media.media_type),
            }))
        }
        (MediaData::Bytes(bytes), _, true) => {
            let encoded = STANDARD.encode(bytes.as_ref());
            Ok(json!({
                "type": "input_video",
                "video_url": format!("data:{};base64,{encoded}", media.media_type),
            }))
        }
        (MediaData::Bytes(bytes), false, false) => {
            let encoded = STANDARD.encode(bytes.as_ref());
            Ok(json!({
                "type": "input_file",
                "filename": media.name.as_deref().unwrap_or("input"),
                "file_data": format!("data:{};base64,{encoded}", media.media_type),
            }))
        }
        _ => Err(Error::new(
            ErrorKind::Unsupported,
            "OpenAI Responses does not support this media source",
        )),
    }
}

fn check_request_media_size(length: usize, maximum_bytes: Option<usize>) -> Result<(), Error> {
    if maximum_bytes.is_some_and(|maximum| length > maximum) {
        return Err(Error::invalid_input(
            "OpenAI native Responses media exceeds the remaining request byte limit",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inline_limit_includes_the_prefix_and_base64_padding() {
        let length = MAX_AUDIO_URL_BYTES / 4 * 3;
        let media = MediaPart::bytes("audio/wav", vec![0; length]);
        let mut encoder = RequestMediaEncoder::new(ResponsesMediaDialect::native());
        assert!(
            encoder
                .inline_audio(&media, None, None)
                .unwrap_err()
                .message()
                .contains("50 MiB")
        );
        assert!(check_audio_url_size(MAX_AUDIO_URL_BYTES).is_ok());
        assert!(check_audio_url_size(MAX_AUDIO_URL_BYTES + 1).is_err());
    }

    #[test]
    fn pcm_checks_exact_clip_duration_and_cumulative_decoded_size() {
        let format = Some(ResponsesAudioFormat::Pcm { sample_rate: 8_000 });
        let length = 8_000 * 2 * MAX_AUDIO_SECONDS;
        let bytes = vec![0; length + 2];
        let mut encoder = RequestMediaEncoder::new(ResponsesMediaDialect::native());
        assert!(
            encoder
                .observe_audio_bytes(&bytes, "audio/pcm", format)
                .unwrap_err()
                .message()
                .contains("20 minutes")
        );
        for _ in 0..3 {
            encoder
                .observe_audio_bytes(&bytes[..length], "audio/pcm", format)
                .unwrap();
        }
        let remaining = MAX_DECODED_AUDIO_BYTES - 3 * length;
        encoder
            .observe_audio_bytes(&bytes[..remaining], "audio/pcm", format)
            .unwrap();
        assert!(
            encoder
                .observe_audio_bytes(&bytes[..2], "audio/pcm", format)
                .unwrap_err()
                .message()
                .contains("64 MiB")
        );
    }

    #[test]
    fn uncompressed_wave_accounts_for_sample_data_and_byte_rate() {
        let data_size = 2402_u32;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&(36 + data_size).to_le_bytes());
        bytes.extend_from_slice(
            b"WAVEfmt \x10\0\0\0\x01\0\x01\0\x01\0\0\0\x02\0\0\0\x02\0\x10\0data",
        );
        bytes.extend_from_slice(&data_size.to_le_bytes());
        bytes.resize(44 + data_size as usize, 0);

        let mut encoder = RequestMediaEncoder::new(ResponsesMediaDialect::native());
        let wav = uncompressed_wav(&bytes).unwrap();
        assert_eq!((wav.data_bytes, wav.bytes_per_second), (2402, 2));
        assert!(
            encoder
                .observe_audio_bytes(&bytes, "audio/wav", None)
                .unwrap_err()
                .message()
                .contains("20 minutes")
        );
    }
}
