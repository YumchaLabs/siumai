//! Multimodal vision/PDF prompts plus ergonomic embeddings and cosine similarity.
//!
//! Run with: `OPENAI_API_KEY=... cargo run --example multimodal_and_embeddings --features openai,runtime`

#![deny(unsafe_code)]

use siumai::prelude::*;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 1. Send text + image URL + inline PDF bytes in one multimodal user message.
    let multimodal_message = Message::user_parts([
        ContentPart::text("Compare this diagram against the attached spec."),
        ContentPart::image_url("image/png", "https://example.com/architecture.png"),
        ContentPart::pdf_bytes(b"%PDF-1.4\n% demo bytes".as_slice()),
    ])?;

    let vision_reply = generate_text(openai("gpt-5"))
        .messages([multimodal_message])
        .await?
        .into_completed()?;
    println!("Vision reply: {}", vision_reply.text());

    // 2. Embed texts with one line and compare semantic similarity.
    let rust_vec = embed_text(
        openai::embedding("text-embedding-3-small"),
        "Rust async SDK",
    )
    .dimensions(256)
    .await?;
    let batch = embed_many(
        openai::embedding("text-embedding-3-small"),
        ["Tokio HTTP client", "Banana bread recipe"],
    )
    .dimensions(256)
    .await?;

    for (label, candidate) in ["Tokio HTTP client", "Banana bread recipe"]
        .into_iter()
        .zip(batch.embeddings.iter())
    {
        let score = cosine_similarity(&rust_vec.embedding, candidate).unwrap_or_default();
        println!("Similarity to '{label}': {score:.4}");
    }

    Ok(())
}
