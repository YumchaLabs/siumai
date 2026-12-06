use serde::Serialize;
use serde_json::json;
use siumai_macros::tool;
use siumai_runtime::tool::{ApprovalPolicy, ToolConcurrency, ToolEffect, ToolSet};
use siumai_runtime::{IntoTool, ToolContext};

#[derive(Debug, Serialize)]
struct WeatherReport {
    city: String,
    temp_c: i32,
}

/// Fetch the current weather for a city.
#[tool(read_only)]
async fn get_weather(city: String) -> Result<WeatherReport, String> {
    if city.is_empty() {
        return Err("city must not be empty".into());
    }
    Ok(WeatherReport { city, temp_c: 23 })
}

#[tool(name = "echo_with_ctx", description = "Echo input with call id")]
async fn echo(message: String, ctx: ToolContext) -> serde_json::Value {
    json!({
        "call_id": ctx.call_id(),
        "tool": ctx.tool_name(),
        "message": message,
    })
}

/// Simple health check tool.
#[tool]
async fn ping() -> String {
    "pong".into()
}

#[test]
fn macro_tools_preserve_metadata_and_accept_both_bare_and_called_forms() {
    let binding_bare = get_weather.into_tool().expect("bare fn converts");
    let binding_called = get_weather().into_tool().expect("called fn converts");
    assert_eq!(binding_bare.name(), "get_weather");
    assert_eq!(binding_called.name(), "get_weather");
    assert_eq!(
        binding_bare.spec().description(),
        Some("Fetch the current weather for a city.")
    );
    assert_eq!(binding_bare.effect(), ToolEffect::ReadOnly);
    assert!(matches!(
        binding_bare.concurrency(),
        ToolConcurrency::SafeParallel { .. }
    ));
    assert_eq!(binding_bare.approval_policy(), ApprovalPolicy::NotRequired);

    let echo_binding = echo.into_tool().expect("echo converts");
    assert_eq!(echo_binding.name(), "echo_with_ctx");
    assert_eq!(
        echo_binding.spec().description(),
        Some("Echo input with call id")
    );
    assert_eq!(echo_binding.effect(), ToolEffect::SideEffecting);

    let ping_binding = ping.into_tool().expect("ping converts");
    assert_eq!(ping_binding.name(), "ping");
    assert_eq!(
        ping_binding.spec().description(),
        Some("Simple health check tool.")
    );

    let set = ToolSet::from_bindings([binding_bare, echo_binding, ping_binding])
        .expect("unique tool names");
    assert_eq!(set.len(), 3);
}
