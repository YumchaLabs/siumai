# GPT-6.3 Astra on OpenAI

The `openai-api` profile lists `gpt-6.3-astra` as active for generation and streaming on Responses
and Chat Completions. Both modes accept fixed reasoning efforts `low`, `medium`, `high`, `xhigh`,
and `max`. Fast mode is supported. Pro and Ultrafast are unavailable on this model. OpenAI also
documents direct audio, `video_read`, and Persistent Reasoning for Responses. Siumai exposes
direct audio on the stable `openai` feature. `video_read` and Persistent Reasoning are upstream
capabilities recorded by `OpenAiProfile::language_capabilities`.
[Model card](https://developers.openai.com/api/docs/models/gpt-6.3-astra) ·
[Migration guide](https://developers.openai.com/api/docs/guides/latest-model/gpt-6.3-astra)

## Direct audio input

Choose `siumai::openai::models::GPT_6_3_ASTRA` with `OpenAiProvider::responses` and add audio media
to a user message. Supported MIME types are `audio/wav`, `audio/mpeg`, `audio/mp4`, `audio/webm`,
`audio/ogg`, and `audio/pcm`. A media part can hold bytes or a base64 data URL. Raw PCM requires
the actual sample rate (8,000–48,000 Hz) and mono signed 16-bit little-endian samples.
[OpenAI audio understanding](https://developers.openai.com/api/docs/guides/audio-understanding)

```rust
use siumai::core::{ContentPart, MediaPart, Message, MessagePart, MessageRole};
use siumai::openai::prompt_cache::{OpenAiContentOptions, OpenAiPromptCacheTtl};
use siumai::openai::responses::{
    OpenAiAudioInputFormat, OpenAiAudioInputOptions, OpenAiResponsesContentOptions,
    OpenAiResponsesMediaIntent,
};

fn audio_message(pcm: Vec<u8>) -> Result<Message, siumai::core::ProviderAnnotationError> {
    let audio = OpenAiAudioInputOptions::inline()
        .with_format(OpenAiAudioInputFormat::Pcm { sample_rate: 16_000 });
    let options = OpenAiResponsesContentOptions::new()
        .with_media(OpenAiResponsesMediaIntent::Audio(audio))
        .with_cache_ttl(OpenAiPromptCacheTtl::ThirtyMinutes);
    let recording = MessagePart::new(ContentPart::Media(MediaPart::bytes("audio/pcm", pcm)))
        .with_provider_annotation(&OpenAiContentOptions::prompt_cache_breakpoint())?
        .with_provider_annotation(&options)?;
    Ok(Message::new(MessageRole::User, [recording, MessagePart::text("Describe the recording.")]))
}
```

For a file you already uploaded, configure the provider's replay domain with a caller scope for
your account or project. Bind the ID with `provider.files().reference(id)` and annotate an empty
`MessagePart::text("")` with `OpenAiAudioInputOptions::from_file(reference)` inside the `Audio`
intent. The request sends only `file_id` as its source. Set the format when the file contains raw
PCM. The reference can be replayed by another model handle in the same configured Responses scope.
[Responses API](https://developers.openai.com/api/reference/resources/responses/methods/create)

For explicit prompt caching, set request `prompt_cache_options.mode` to `explicit`. A per-node TTL
override can be `30m` or `12h`. A breakpoint marked with `OpenAiContentOptions` inherits the request
TTL when no override is present. To continue statelessly, keep the original user messages and
their annotations before appending the assistant history and the next turn.
[OpenAI prompt caching](https://developers.openai.com/api/docs/guides/prompt-caching)

Inline data URLs have a 50 MiB limit including the prefix and base64 payload. The encoder checks
the 20-minute clip limit and the 64 MiB request-wide decoded budget for raw PCM and uncompressed
WAV where sample size and rate are available. OpenAI measures compressed audio, hosted files, and
server-side history against those limits. The configured transport's request-body limit also
applies.
[Audio formats and limits](https://developers.openai.com/api/docs/guides/audio-understanding#formats-and-limits)

`OpenAiResponsesMediaIntent::File(None)` forces `input_file` for a media part. The default
Responses encoder and configured models without direct audio support continue to use generic
file input for audio. The portable gateway request decoder rejects native audio, video references,
and persistent reasoning because they require native request handling.

An OpenAI overload reported as `server_is_overloaded` or `service_unavailable_error` maps to
`ErrorKind::Unavailable`. HTTP errors retain status and any valid `Retry-After` hint. An
established Responses stream reports one failed terminal.
[OpenAI error codes](https://developers.openai.com/api/docs/guides/error-codes)

The model, Responses wire shapes, and error behavior were checked on 2026-12-12. The Vercel AI
SDK checkout at `2c6308e7` served as a secondary comparison for model capabilities, audio metadata,
and replay.
