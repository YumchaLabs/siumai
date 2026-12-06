//! Local Ollama inference in one line with zero API key or endpoint ceremony.
//!
//! Run with: `cargo run --example ollama_local --features ollama`

use siumai::prelude::*;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Connects to http://127.0.0.1:11434/v1 by default (or OLLAMA_HOST / OLLAMA_BASE_URL).
    let res =
        generate_text(ollama("llama3.3").with_middleware(ExtractReasoningMiddleware::think()))
            .prompt("List three reasons systems engineers like Rust.")
            .await?;

    if let Some(thinking) = res.reasoning() {
        println!("[thinking]\n{thinking}\n");
    }
    println!("{}", res.text());
    Ok(())
}
