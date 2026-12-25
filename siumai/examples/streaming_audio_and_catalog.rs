//! Construct Deepgram and ElevenLabs streaming audio handles locally without network I/O,
//! and run offline `probe_connection` / `list_models` against a `RemoteModelCatalog`.
//!
//! `cargo run -p siumai --example streaming_audio_and_catalog --no-default-features --features deepgram-streaming,elevenlabs-streaming`

#![deny(unsafe_code)]

use std::sync::Arc;
use std::time::Duration;

use siumai::deepgram::{DeepgramCredential, DeepgramProvider, DeepgramProviderBuilder};
use siumai::elevenlabs::{
    ElevenLabsCredential, ElevenLabsProfile, ElevenLabsProvider, ElevenLabsProviderBuilder,
};
use siumai::prelude::*;
use siumai::testing::MockModelCatalog;
use siumai::{
    AudioChunkStream, ModelId, ModelListPage, ProviderId, SpeechRequest, StreamingSpeechModel,
    StreamingTranscriptionModel, StreamingTranscriptionRequest,
};

fn describe_streaming_speech(model: &dyn StreamingSpeechModel) {
    let descriptor = model.descriptor();
    println!(
        "  StreamingSpeechModel: provider={} model={} protocol={:?}",
        descriptor.provider(),
        descriptor.model(),
        descriptor.protocol()
    );
}

fn describe_streaming_transcription(model: &dyn StreamingTranscriptionModel) {
    let descriptor = model.descriptor();
    println!(
        "  StreamingTranscriptionModel: provider={} model={} protocol={:?}",
        descriptor.provider(),
        descriptor.model(),
        descriptor.protocol()
    );
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 1. Construct Deepgram and ElevenLabs streaming audio hubs locally (network-free!).
    let deepgram = Siumai::builder()
        .custom_provider(
            DeepgramProvider::builder(DeepgramCredential::api_key("offline-deepgram-key")),
            DeepgramProviderBuilder::build,
        )
        .build()?;
    let elevenlabs = Siumai::builder()
        .custom_provider(
            ElevenLabsProvider::builder(
                ElevenLabsProfile::official()?,
                ElevenLabsCredential::api_key("offline-elevenlabs-key"),
            ),
            ElevenLabsProviderBuilder::build,
        )
        .build()?;

    let dg_live_stt = deepgram.streaming_transcription(deepgram::models::NOVA_3)?;
    let dg_flux_stt = deepgram.streaming_transcription("flux-general-en")?;
    let dg_aura_tts = deepgram.streaming_speech(deepgram::models::AURA_2_THALIA_EN)?;

    let el_ws_tts = elevenlabs.streaming_speech(elevenlabs::models::ELEVEN_FLASH_V2_5)?;
    let el_scribe_stt =
        elevenlabs.streaming_transcription(elevenlabs::models::SCRIBE_V2_REALTIME)?;

    println!("Bound portable streaming audio models (no network I/O performed):");
    describe_streaming_transcription(&dg_live_stt);
    describe_streaming_transcription(&dg_flux_stt);
    describe_streaming_speech(&dg_aura_tts);
    describe_streaming_speech(&el_ws_tts);
    describe_streaming_transcription(&el_scribe_stt);

    // Prepare portable streaming requests and bounded audio chunks locally.
    let _speech_req = SpeechRequest::new("Welcome to Siumai streaming audio.")?
        .with_voice("alloy")?
        .with_format("pcm")?;
    let _stt_req = StreamingTranscriptionRequest::new("audio/pcm")?
        .with_sample_rate_hz(16_000)?
        .with_language("en")?
        .with_interim_results(true);
    let _audio_chunks = AudioChunkStream::from_bytes(vec![0_u8; 640], 160)?;

    // 2. Run explicit non-billable connection probing and paginated catalog listing offline.
    let probe_mock = MockModelCatalog::new()
        .with_provider_id(ProviderId::new("openai")?)
        .with_page(
            ModelListPage::new(vec![
                RemoteModelInfo::new(ModelId::new("gpt-6.3-astra")?).with_owned_by("openai"),
            ])
            .with_has_more(true),
        );
    let catalog: Arc<dyn RemoteModelCatalog> = Siumai::from_provider(probe_mock).into_catalog();

    let probe = probe_connection(&catalog)
        .timeout(Duration::from_secs(5))
        .without_retry()
        .await?;
    println!(
        "Connection probe: provider={} sample={:?} has_more={}",
        probe.provider_id, probe.sample_model_id, probe.has_more
    );

    let list_mock = MockModelCatalog::new()
        .with_provider_id(ProviderId::new("openai")?)
        .with_page(
            ModelListPage::new(vec![
                RemoteModelInfo::new(ModelId::new("gpt-6.3-astra")?),
                RemoteModelInfo::new(ModelId::new("gpt-6.2-sol")?),
            ])
            .with_next_cursor("page-2"),
        )
        .with_page(ModelListPage::new(vec![RemoteModelInfo::new(
            ModelId::new("gpt-image-2.6-sunburst")?,
        )]));
    let hub = Siumai::from_provider(list_mock);

    let models = list_models(&hub)
        .timeout(Duration::from_secs(5))
        .without_retry()
        .await?;
    let ids: Vec<&str> = models.iter().map(|entry| entry.id.as_str()).collect();
    assert_eq!(
        ids,
        vec!["gpt-6.3-astra", "gpt-6.2-sol", "gpt-image-2.6-sunburst"]
    );
    println!("Discovered {} model(s): {}", ids.len(), ids.join(", "));

    Ok(())
}
