//! Combine a callable tool, an agent, and typed structured output.
//!
//! Run with `OPENAI_API_KEY=... cargo run -p siumai --example structured_and_tools --no-default-features --features openai,runtime,json-schema,macros`.

#![deny(unsafe_code)]

use schemars::JsonSchema;
use serde::Deserialize;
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

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct TravelAdvice {
    city: String,
    temp_c: i32,
    packing_list: Vec<String>,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let agent = Agent::builder(openai(openai::models::GPT_6_2_SOL))
        .instructions("Check the weather tool before making packing recommendations.")
        .tool(get_weather_tool())
        .max_steps(5)
        .output(Output::object::<TravelAdvice>().repair_once())
        .build()?;

    let advice = agent
        .generate("What should I pack for Tokyo today?")
        .await?
        .into_completed()?
        .into_output();

    println!(
        "{} ({}°C)\nPack: {}",
        advice.city,
        advice.temp_c,
        advice.packing_list.join(", ")
    );
    Ok(())
}
