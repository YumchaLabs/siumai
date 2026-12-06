//! Switch between OpenAI, Anthropic, and Google Gemini with identical call code.
//!
//! Run with: `cargo check --example provider_switching --features openai,anthropic,google`

use siumai::prelude::*;

async fn summarize(model: ModelSelector, topic: &str) -> Result<String, Error> {
    let result = generate_text(model)
        .system("Answer in one crisp sentence.")
        .prompt(format!("What makes {topic} interesting?"))
        .reasoning(ReasoningEffort::Low)
        .await?;
    Ok(result.text)
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    for (label, model) in [
        ("openai", openai("gpt-5")),
        ("anthropic", anthropic("claude-sonnet-4-6")),
        ("google", google("gemini-3.5-flash")),
    ] {
        match summarize(model, "WebAssembly").await {
            Ok(text) => println!("[{label}] {text}"),
            Err(err) => println!("[{label}] skipped ({err})"),
        }
    }
    Ok(())
}
