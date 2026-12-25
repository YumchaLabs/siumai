# Deepgram and ElevenLabs Audio Providers for Siumai

`siumai-provider-audio` implements native buffered and real-time streaming speech synthesis (TTS)
and speech-to-text transcription (STT) for **Deepgram** and **ElevenLabs** over Siumai's HTTP and
WebSocket transports.

In the [`siumai`](https://crates.io/crates/siumai) facade, enable `deepgram`,
`deepgram-streaming`, `elevenlabs`, or `elevenlabs-streaming` for curated namespaces and lazy
selectors (`deepgram::speech`, `deepgram::transcription`, `elevenlabs::speech`,
`elevenlabs::transcription`).

## Cargo features

The default feature set is empty. Enable only the providers and streaming surfaces you use:

| Feature | Capabilities |
| --- | --- |
| `deepgram` | Buffered prerecorded transcription (`POST /v1/listen`) and Aura REST speech (`POST /v1/speak`). |
| `deepgram-streaming` | Enables `deepgram` + `streaming`: `StreamingTranscriptionModel` (Live `/v1/listen`, Flux `/v2/listen`) and `StreamingSpeechModel` (Aura WebSocket `/v1/speak`). |
| `elevenlabs` | Buffered single-voice speech (`POST /v1/text-to-speech/{voice_id}`) and batch transcription (`POST /v1/speech-to-text`). |
| `elevenlabs-streaming` | Enables `elevenlabs` + `streaming`: `StreamingSpeechModel` (WebSocket `stream-input` & HTTP `/stream`) and `StreamingTranscriptionModel` (Scribe Realtime WebSocket `/v1/speech-to-text/realtime`). |
| `streaming` | Shared WebSocket audio streaming support (enabled automatically by `*-streaming` and `all-audio`). |
| `all-audio` | Enables `deepgram`, `elevenlabs`, and `streaming`. |

```toml
[dependencies]
siumai-provider-audio = { version = "0.13.0", features = ["deepgram-streaming", "elevenlabs-streaming"] }
siumai-core = "0.13.0"
```

## Deepgram

`DeepgramProvider::from_env()` reads `DEEPGRAM_API_KEY`. Explicit configuration uses
`DeepgramProvider::builder(DeepgramCredential::api_key(key))` with optional `with_endpoint(...)`,
`with_http_transport_settings(...)`, and `with_default_options(DeepgramTranscriptionOptions)`.

```rust,no_run
use siumai_core::{CallOptions, SpeechModel, SpeechRequest};
use siumai_provider_audio::deepgram::{DeepgramProvider, models};

async fn speak_deepgram() -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let provider = DeepgramProvider::from_env()?;
    let tts = provider.speech(models::AURA_2_THALIA_EN)?;
    let response = tts
        .synthesize(SpeechRequest::new("Hello from Deepgram Aura.")?, CallOptions::default())
        .await?;
    Ok(response.audio.to_vec())
}
```

- **Buffered**: `provider.transcription(model)` (`DeepgramTranscriptionModel`, e.g. `models::NOVA_3`)
  supports audio intelligence, diarization (`DeepgramDiarizeModel`), summarization, redaction,
  entities, paragraphs, and speaker metadata through `DeepgramTranscriptionOptions`.
  `provider.speech(model)` (`DeepgramSpeechModel`, e.g. `models::AURA_2_THALIA_EN`) uses
  `DeepgramSpeechOptions`.
- **Streaming (`deepgram-streaming`)**:
  - `provider.streaming_transcription(model)` (`DeepgramStreamingTranscriptionModel`) implements
    `StreamingTranscriptionModel`. Nova/general models route to Live WebSockets (`/v1/listen`),
    while Flux models (`models::realtime::FLUX`, `FLUX_GENERAL_EN`, `FLUX_GENERAL_MULTI`) route
    automatically to Flux WebSockets (`/v2/listen`, with `language_hint` on `flux-general-multi`).
  - `provider.streaming_speech(model)` (`DeepgramStreamingSpeechModel`) implements
    `StreamingSpeechModel` over Aura WebSocket TTS (`/v1/speak`).

## ElevenLabs

`ElevenLabsProvider::from_env()` reads `ELEVENLABS_API_KEY`. Explicit configuration uses
`ElevenLabsProvider::builder(ElevenLabsProfile::official()?, ElevenLabsCredential::api_key(key))`
with optional `with_default_voice(...)`, `with_default_options(ElevenLabsSpeechOptions)`,
`with_default_transcription_options(ElevenLabsTranscriptionOptions)`, `with_speech_limits(...)`,
and `with_http_transport_settings(...)`.

```rust,no_run
use siumai_core::{CallOptions, SpeechModel, SpeechRequest};
use siumai_provider_audio::elevenlabs::{ElevenLabsProvider, configured::models};

async fn speak_elevenlabs() -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let provider = ElevenLabsProvider::from_env()?;
    let tts = provider.speech(models::ELEVEN_V4)?;
    let response = tts
        .synthesize(SpeechRequest::new("Hello from ElevenLabs.")?, CallOptions::default())
        .await?;
    Ok(response.audio.to_vec())
}
```

- **Buffered**: `provider.speech(model)` (`ElevenLabsSpeechModel`, e.g. `ELEVEN_V4`, `ELEVEN_V3`,
  `ELEVEN_MULTILINGUAL_V2`, `ELEVEN_FLASH_V2_5`) supports voice settings (`ElevenLabsVoiceSettings`),
  pronunciation dictionaries, text normalization, and per-model character budgets.
  `provider.transcription(model)` (`ElevenLabsTranscriptionModel`, e.g. `SCRIBE_V2`,
  `SCRIBE_V2_MEDICAL`, `SCRIBE_V3`) returns `character_cost`, `transcription_id`, and word
  `logprob` provider metadata and rejects realtime-only IDs (`SCRIBE_V2_REALTIME`, `SCRIBE_V3_LIVE`).
- **Streaming (`elevenlabs-streaming`)**:
  - `provider.streaming_speech(model)` (`ElevenLabsStreamingSpeechModel`) implements
    `StreamingSpeechModel` over ElevenLabs WebSocket `stream-input`
    (`/v1/text-to-speech/{voice_id}/stream-input`) and also exposes `stream_speech_http(...)` for
    HTTP chunked streaming (`POST /v1/text-to-speech/{voice_id}/stream`).
  - `provider.streaming_transcription(model)` (`ElevenLabsStreamingTranscriptionModel`) implements
    `StreamingTranscriptionModel` over Scribe Realtime WebSockets (`/v1/speech-to-text/realtime`)
    for `SCRIBE_V2_REALTIME`, `SCRIBE_V3_LIVE`, and open future realtime IDs (rejecting batch-only
    Scribe IDs locally).
