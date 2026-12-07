use std::future::{Future, ready};
use std::pin::Pin;

use serde::Serialize;
use serde_json::{Value, json};
use siumai_macros::tool;
use siumai_runtime::__private::siumai_core::{
    CallOptions, ContentPart, Error, ErrorKind, LanguageCallError, LanguageCompletionReason,
    LanguageModel, LanguageRequest, LanguageResponse, LanguageStream, Model, ModelDescriptor,
    ModelFamily, ModelId, ProviderId, ToolCall, ToolOutcome, Usage,
};
use siumai_runtime::tool::{ApprovalPolicy, ToolConcurrency, ToolEffect, ToolSet};
use siumai_runtime::{IntoTool, Tool, ToolContext, ToolOutput, generate_text};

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

type LookupResult = Result<String, String>;

#[tool]
async fn lookup() -> LookupResult {
    Err("private lookup diagnostic".into())
}

#[tool]
async fn recover() -> ToolOutput {
    ToolOutput::recoverable_error("choose a supported city")
}

struct SingleResponseModel {
    descriptor: ModelDescriptor,
    response: LanguageResponse,
}

impl Model for SingleResponseModel {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }
}

type ModelFuture<'a, T, E> = Pin<Box<dyn Future<Output = Result<T, E>> + Send + 'a>>;

impl LanguageModel for SingleResponseModel {
    fn generate<'a, 'async_trait>(
        &'a self,
        _request: LanguageRequest,
        _options: CallOptions,
    ) -> ModelFuture<'async_trait, LanguageResponse, LanguageCallError>
    where
        'a: 'async_trait,
        Self: 'async_trait,
    {
        Box::pin(ready(Ok(self.response.clone())))
    }

    fn stream<'a, 'async_trait>(
        &'a self,
        _request: LanguageRequest,
        _options: CallOptions,
    ) -> ModelFuture<'async_trait, LanguageStream, Error>
    where
        'a: 'async_trait,
        Self: 'async_trait,
    {
        Box::pin(ready(Err(Error::new(
            ErrorKind::Internal,
            "unexpected stream",
        ))))
    }
}

async fn invoke(tool: Tool, arguments: Value) -> ToolOutcome {
    let call = ToolCall::local("call-1", tool.as_binding().unwrap().name(), arguments).unwrap();
    let model = SingleResponseModel {
        descriptor: ModelDescriptor::new(
            ProviderId::new("test-provider").unwrap(),
            ModelId::new("test-model").unwrap(),
            ModelFamily::Language,
        ),
        response: LanguageResponse::completed(
            vec![ContentPart::ToolCall(call)],
            LanguageCompletionReason::ToolCalls,
            Usage::default(),
        )
        .unwrap(),
    };
    let result = generate_text(model)
        .prompt("Call the tool")
        .tool(tool)
        .max_steps(1)
        .await
        .unwrap();
    let results = result.tool_results();
    assert_eq!(results.len(), 1);
    results[0].outcome.clone()
}

#[tokio::test]
async fn macro_maps_an_aliased_result_error_to_an_execution_failure() {
    assert_eq!(
        invoke(lookup(), json!({})).await,
        ToolOutcome::ExecutionFailed {
            message: "tool execution failed".into(),
            retryable: false,
            details: None,
        }
    );
}

#[tokio::test]
async fn macro_accepts_plain_values_results_and_explicit_outputs() {
    assert_eq!(
        invoke(ping(), json!({})).await,
        ToolOutcome::Success {
            value: json!("pong"),
        }
    );
    assert_eq!(
        invoke(get_weather(), json!({"city": "Oslo"})).await,
        ToolOutcome::Success {
            value: json!({"city": "Oslo", "temp_c": 23}),
        }
    );
    assert_eq!(
        invoke(recover(), json!({})).await,
        ToolOutcome::ExecutionFailed {
            message: "choose a supported city".into(),
            retryable: false,
            details: None,
        }
    );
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
