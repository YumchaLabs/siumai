//! Generate an image and speech, transcribe the speech, and rerank documents.
//!
//! Set `OPENAI_API_KEY` and `COHERE_API_KEY`, then run
//! `cargo run -p siumai --no-default-features --features openai,cohere --example all_modalities`.

#![deny(unsafe_code)]

use siumai::prelude::*;
use siumai::{ImageSize, MediaPart};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let image = generate_image(openai::image(openai::images::GPT_IMAGE_2))
        .prompt("A lighthouse on a rocky coast at dusk")
        .size(ImageSize::new(1024, 1024)?)
        .await?;
    println!("Generated {} image(s)", image.images.len());

    let speech = generate_speech(openai::speech("gpt-4o-mini-tts"))
        .text("The lighthouse guided ships safely to shore.")
        .voice("alloy")
        .format("mp3")
        .await?;

    let transcript = transcribe(openai::transcription("gpt-4o-transcribe"))
        .audio(MediaPart::bytes(speech.media_type, speech.audio))
        .language("en")
        .await?;
    println!("{}", transcript.text);

    let ranked = rerank(cohere::rerank("rerank-v3.5"))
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
