//! Generate an image and speech, transcribe the speech, and rerank documents.
//!
//! Set `OPENAI_API_KEY` and `COHERE_API_KEY`, then run
//! `cargo run -p siumai --no-default-features --features openai,cohere --example all_modalities`.

#![deny(unsafe_code)]

use siumai::openai::audio::{speech, transcription};
use siumai::prelude::*;
use siumai::{ImageSize, MediaPart};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let image = generate_image(openai::image(openai::images::GPT_IMAGE_2_6_SUNBURST))
        .prompt("A lighthouse on a rocky coast at dusk")
        .size(ImageSize::new(1024, 1024)?)
        .await?;
    println!("Generated {} image(s)", image.images.len());

    let speech = generate_speech(openai::speech(speech::TTS_1_1106))
        .text("The lighthouse guided ships safely to shore.")
        .voice("alloy")
        .format("mp3")
        .await?;

    let transcript = transcribe(openai::transcription(transcription::GPT_TRANSCRIBE))
        .audio(MediaPart::bytes(speech.media_type, speech.audio))
        .language("en")
        .await?;
    println!("{}", transcript.text);

    let ranked = rerank(cohere::rerank(cohere::models::rerank::RERANK_V5_FAST))
        .query(transcript.text)
        .documents([
            "A guide to coastal lighthouses",
            "How to grow tomatoes indoors",
        ])
        .top_n(1)
        .await?;
    for result in ranked.results {
        println!("Document {} scored {:.3}", result.index(), result.score());
    }

    Ok(())
}
