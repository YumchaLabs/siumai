# GPT-6.3 Astra on OpenAI

The `openai-api` profile lists `gpt-6.3-astra` as active for generation and streaming on Responses
and Chat Completions. Both modes accept fixed reasoning efforts `low`, `medium`, `high`, `xhigh`,
and `max`. Fast mode is supported. Pro and Ultrafast are unavailable on this model. Direct audio,
video understanding, and native HTTP continuation are available through the stable `openai`
feature. Persistent Reasoning is a Responses beta under `openai::experimental::responses`.
[Model card](https://developers.openai.com/api/docs/models/gpt-6.3-astra) ·
[Migration guide](https://developers.openai.com/api/docs/guides/latest-model/gpt-6.3-astra)

OpenAI documents healthcare variants such as `gpt-6.3-astra-healthcare`. Pass that exact string
to `OpenAiProvider::responses` as an open model ID. Verify eligibility and supported controls for
the variant with OpenAI independently. Model acquisition is local, and these IDs use the
protocol baseline until a dated capability advisory covers them.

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
the 20-minute clip limit for raw PCM and uncompressed WAV (including extensible PCM and IEEE
float). Known decoded audio counts toward the same 64 MiB request budget across direct audio and
inline video results. OpenAI measures compressed audio, hosted files, and server-side history.
The configured transport's request-body limit also applies.
[Audio formats and limits](https://developers.openai.com/api/docs/guides/audio-understanding#formats-and-limits)

`OpenAiResponsesMediaIntent::File(None)` forces `input_file` for a media part. The default
Responses encoder and configured models without direct audio support continue to use generic
file input for unannotated audio.

## Video understanding

Add one `OpenAiVideoReadTool` and put an `OpenAiVideoReference` in the user message. OpenAI
does not take inline video bytes or remote video URLs on this path.
[OpenAI video understanding](https://developers.openai.com/api/docs/guides/tools-video-understanding)

- **Server** uses an uploaded Files API ID. Configure a caller scope for your account or project,
  bind the ID with `provider.files().reference(id)`, and use `OpenAiVideoReference::Server`.
  OpenAI reads metadata, frames, and audio. Hosted reads require
  unrestricted processing and cannot be combined with tools that require client handling or
  `multi_agent.enabled: true`. The original Files upload lasts until deletion or expiry; it is
  separate from the copy OpenAI uses while processing.
- **Client** uses `OpenAiVideoReference::Client` with an `OpenAiVideoId` (1–64 UTF-8 bytes).
  Your app resolves the ID, reads the requested media, and answers the typed calls. Use
  `generate_native` or `stream_native` to receive the calls, then `generate_native_input` or
  `stream_native_input` to submit their outputs.
- Match execution modes on the tool and every reference. Siumai rejects `conversation` and input
  token counting with `video_read`. Background video requires `store: false`,
  inline input history, and omission of `previous_response_id`. Poll with `responses_resource()`.

```rust
use siumai::core::{CallOptions, LanguageRequest, Message, MessagePart, MessageRole};
use siumai::openai::models::GPT_6_3_ASTRA;
use siumai::openai::responses::{
    OpenAiResponsesOptions, OpenAiVideoReadTool, OpenAiVideoReference,
};
use siumai::openai::OpenAiProvider;

async fn read_uploaded_video(
    provider: &OpenAiProvider,
    file_id: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let model = provider.responses(GPT_6_3_ASTRA)?;
    let video = OpenAiVideoReference::server(provider.files().reference(file_id)?).into_part()?;
    let input = LanguageRequest::new(vec![Message::new(
        MessageRole::User,
        [video, MessagePart::text("What happens at the end?")],
    )]);
    let tools = OpenAiResponsesOptions::default().with_tool(OpenAiVideoReadTool::server().into());
    let options = CallOptions::default().with_provider_options_for(&model, &tools)?;
    let response = model.generate_native_input(input, options).await?;
    for item in response.video_items() {
        let _ = item.execution();
    }
    Ok(())
}
```

`video_items()` exposes typed metadata and read calls and outputs. A native stream frame's
`video_item()` returns the completed item from a `done` event. Inspect
`terminal_video_items()` for the final order, including items recovered from the terminal snapshot.

For client reads, construct `OpenAiClientVideoOutput::metadata` or `::read` from the matching
typed call. Structured metadata includes the original frame rate (`source_fps`). Return requested
frames as inline JPEG or PNG data URLs with strictly increasing timestamps inside the half-open
read interval. Return requested audio as one inline WAV or M4A clip starting at the requested
time, at least 12.5 ms long and ending within the requested interval (rounded up to a sample
or media timescale tick). You can omit audio for a silent source when returning frames. If you
can't fulfill a call, return a short `OpenAiVideoResult::Diagnostic` without local paths or private
decoder errors. `OpenAiResponsesContentOptions::with_video` supports a cache breakpoint on the
reference. Use `OpenAiVideoMedia::with_prompt_cache_breakpoint` to mark the whole read result and
optionally override the TTL. Preserve hosted audio, media URLs, and `compression` during replay.

## Native HTTP continuation

Continue with the same model and tools. The original request's `LanguageRequest` can be converted
to `OpenAiResponsesInput` without losing message, media, or cache annotations. Submit that input
with `generate_native_input`, `stream_native_input`, or `create_background_input`. Get an immutable
output batch from a native result or a reconciled terminal frame with `.output_batch()`, or fetch
one with `responses_resource().retrieve_output_batch(...)`. A retrieved batch uses the model ID
from the resource. Generated batches use the requested model, which may be an alias. Replay
requires a matching provider scope and replay domain. Without an explicit caller scope, batches
can only be reused on the configured provider instance that obtained them.

- For **stored** continuation, start with `OpenAiResponsesInput::from_previous_response(batch)`. This sets
  `previous_response_id` and uses the batch to check call identity and order, without uploading its
  contents. Append the new client video results with `.with_video_output(result)` and function
  or custom tool results as `Message::tool_result`. When there are no pending calls, append the
  next user turn with `.with_message(message)`.
- For **stateless** continuation, set `store: false` and include `OpenAiResponseInclude::ReasoningEncryptedContent`
  from the first request. Keep the previous input, append `.with_output(batch)`, then append the
  new results or messages in order. Resubmit that history without `previous_response_id`. Batches
  preserve output item IDs, call IDs, message `phase`, encrypted reasoning, clock items, and
  media. Inline submission requires the media URLs from the original read result. A stored
  continuation uses the response ID even when the response omitted those URLs. Keep the original
  source available for subsequent reads.

The SDK bounds native request input to 96 MiB per item and 128 MiB per request (16,384 input
items), subject to the configured transport request-body limit (64 MiB by default). OpenAI also
limits each image to 50 MiB before base64 encoding, each audio data URL to 50 MiB on the wire,
aggregate inline media to less than 512 MiB, and decoded audio to 64 MiB. The service checks decoded
audio limits that require decoding compressed media or inspecting stored history or hosted files.
The portable opaque item limit remains 1 MiB. If a hosted video result exceeds it, the portable
call reports `ErrorKind::ResponseLimit`. If the response omits media URLs needed for inline replay,
portable projection reports `ErrorKind::Unsupported` rather than exposing an orphaned call. In
both cases the native response and terminal frame remain available for stored continuation.
[Responses API](https://developers.openai.com/api/reference/resources/responses/methods/create)

## Persistent Reasoning (beta)

Set `experimental::responses::OpenAiPersistentReasoning` as a typed call option and add
`OpenAiResponsesTool::Clock`. Do not set a fixed reasoning effort. After merging request options,
Siumai rejects non-null effort, a missing or suppressed clock, a forced non-clock tool choice,
Conversations, `truncation`, and enabled `multi_agent`. A raw `reasoning: null` opts out; a raw
`reasoning` object preserves the typed option unless it explicitly sets `experimental`. The
portable gateway request decoder rejects `reasoning.experimental`.
[OpenAI Persistent Reasoning](https://developers.openai.com/api/docs/guides/persistent-reasoning)

```rust
use siumai::core::CallOptions;
use siumai::openai::experimental::responses::{
    OpenAiPersistentReasoning, OpenAiPersistentReasoningDeadline,
};
use siumai::openai::responses::{OpenAiResponsesModel, OpenAiResponsesOptions, OpenAiResponsesTool};

fn persistent_options(model: &OpenAiResponsesModel) -> Result<CallOptions, siumai::core::ProviderOptionError> {
    CallOptions::default()
        .with_provider_options_for(model, &OpenAiResponsesOptions::default().with_tool(OpenAiResponsesTool::Clock))?
        .with_provider_options_for(model, &OpenAiPersistentReasoning::new(OpenAiPersistentReasoningDeadline::HOURS_24))
}
```

The native `reasoning_deadline` item carries the actual UTC cutoff. `current_time_reminder`,
`clock_call`, and `clock_call_output` record the hosted clock activity. Repeat the original
reasoning settings and tools on continuation. With Persistent Reasoning enabled, append
`.with_reasoning_renewal()` once after the stored or inline prior turn and its pending tool results.
This sends `configuration_update` in the same input array.
`reasoning_deadline_exceeded` is an incomplete outcome, available as
`LanguageIncompleteReason::Other("reasoning_deadline_exceeded")`. For long work, use background
mode to poll for a terminal result independently of the HTTP timeout.

## Evidence and errors

The portable gateway request decoder rejects native audio, video references, and persistent
reasoning because they require native request handling.

An OpenAI overload reported as `server_is_overloaded` or `service_unavailable_error` maps to
`ErrorKind::Unavailable`. HTTP errors retain status and any valid `Retry-After` hint. An
established Responses stream reports one failed terminal.
[OpenAI error codes](https://developers.openai.com/api/docs/guides/error-codes)

The model, Responses wire shapes, and error behavior were checked against OpenAI's documentation
on 2026-12-12. The Vercel AI SDK checkout at `2c6308e7` served as a secondary comparison for
media and replay. Validation uses deterministic offline HTTP and SSE fixtures.
