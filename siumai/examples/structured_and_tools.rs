//! Combining `#[tool]`, `Agent`, and strict `Output::object::<T>()` in one loop.
//!
//! Run with: `OPENAI_API_KEY=... cargo run --example structured_and_tools --features openai,macros`

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use siumai::prelude::*;

/// Look up the current weather for a city.
#[siumai::tool(read_only)]
async fn get_weather(city: String) -> Result<serde_json::Value, String> {
    Ok(serde_json::json!({
        "city": city,
        "temp_c": 22,
        "condition": "clear"
    }))
}

#[derive(Debug, Deserialize, Serialize, JsonSchema)]
struct TravelAdvice {
    city: String,
    temp_c: i32,
    packing_list: Vec<String>,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let agent = Agent::builder(openai("gpt-5"))
        .instructions("Check the weather tool before making packing recommendations.")
        .tool(get_weather)
        .max_steps(5)
        .build()?;

    let advice = agent
        .generate("What should I pack for Tokyo today?")
        .output(Output::object::<TravelAdvice>().repair_once())
        .await?;

    println!("{:#?}", advice.output);
    Ok(())
}
