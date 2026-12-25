//! Switch between OpenAI, Anthropic, and Google Gemini with identical call code.
//!
//! Run with: `cargo check -p siumai --example provider_switching --no-default-features --features openai,anthropic,google,runtime`

#![deny(unsafe_code)]

use siumai::ReasoningEffort;
use siumai::prelude::*;
use siumai::runtime::ModelSource;

async fn summarize(model: impl ModelSource, topic: &str) -> Result<String, Error> {
    let result = generate_text(model)
        .system("Answer in one crisp sentence.")
        .prompt(format!("What makes {topic} interesting?"))
        .reasoning(ReasoningEffort::Low)
        .await?;
    Ok(result.into_completed()?.into_output())
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    for (label, model) in [
        ("openai", openai(openai::models::GPT_6_2_SOL)),
        ("anthropic", anthropic(anthropic::models::CLAUDE_SONNET_5_5)),
        ("google", google(google::models::GEMINI_4_CARBON)),
    ] {
        match summarize(model, "WebAssembly").await {
            Ok(text) => println!("[{label}] {text}"),
            Err(err) => println!("[{label}] skipped ({err})"),
        }
    }
    Ok(())
}
