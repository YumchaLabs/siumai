//! Zero-ceremony text generation and streaming using lazy provider selectors.
//!
//! Run with: `OPENAI_API_KEY=... cargo run --example quickstart --features openai`

#![deny(unsafe_code)]

use futures::StreamExt;
use siumai::ReasoningEffort;
use siumai::prelude::*;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // 1. Single-shot generation using a process-shared provider pool.
    let result = generate_text(openai(openai::models::GPT_6_2_SOL))
        .system("You are a concise Rust tutor.")
        .prompt("Explain Pin<Box<T>> in two sentences.")
        .reasoning(ReasoningEffort::Low)
        .await?
        .into_completed()?;

    println!("Answer:\n{}\n", result.text());
    println!("Usage: {:?}\n", result.total_usage());

    // 2. Live single-reader streaming with automatic drop-cancellation.
    let mut stream = stream_text(openai(openai::models::GPT_6_2_SOL))
        .prompt("Write a three-line haiku about fearless concurrency.")
        .await?;

    {
        let mut text = Box::pin(stream.text_stream());
        while let Some(delta) = text.next().await {
            print!("{}", delta?);
        }
    }
    println!();

    let result = stream.finish().await?.into_completed()?;
    println!("Finish reason: {:?}", result.finish_reason());
    Ok(())
}
