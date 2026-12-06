use std::future::{Future, ready};
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use serde_json::{Value, json};
use siumai_macros::tool;
use siumai_runtime::__private::siumai_core::{
    CallOptions, ContentPart, Error, LanguageCallError, LanguageCompletionReason, LanguageModel,
    LanguageRequest, LanguageResponse, LanguageStream, Model, ModelDescriptor, ModelFamily,
    ModelId, ProviderId, ToolCall, ToolOutcome, Usage,
};
use siumai_runtime::{IntoTool, Tool, ToolContext, generate_text};

#[tool]
async fn next_number(#[state] counter: Arc<AtomicUsize>) -> usize {
    counter.fetch_add(1, Ordering::Relaxed)
}

#[tool]
async fn tenant_lookup(
    #[state] counter: Arc<AtomicUsize>,
    user_id: String,
    ctx: ToolContext,
    #[state] mut tenant: String,
) -> Result<String, String> {
    tenant.push(':');
    let count = counter.fetch_add(1, Ordering::Relaxed);
    Ok(format!("{tenant}{user_id}:{count}:{}", ctx.call_id()))
}

#[tool]
fn double(value: u32) -> u32 {
    value * 2
}

#[tool]
fn call_id(ctx: ToolContext) -> String {
    ctx.call_id().to_owned()
}

#[tool]
fn add_offset(value: u32, #[state] offset: u32) -> u32 {
    value + offset
}

#[tool]
fn prefix_call_id(#[state] __args: String, ctx: ToolContext, #[state] __ctx: String) -> String {
    format!("{__args}{}{__ctx}", ctx.call_id())
}

struct ToolCallModel {
    descriptor: ModelDescriptor,
    response: LanguageResponse,
}

impl Model for ToolCallModel {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }
}

type ModelFuture<'a, T, E> = Pin<Box<dyn Future<Output = Result<T, E>> + Send + 'a>>;

impl LanguageModel for ToolCallModel {
    fn generate<'a, 'async_trait>(
        &'a self,
        _: LanguageRequest,
        _: CallOptions,
    ) -> ModelFuture<'async_trait, LanguageResponse, LanguageCallError>
    where
        'a: 'async_trait,
        Self: 'async_trait,
    {
        Box::pin(ready(Ok(self.response.clone())))
    }

    fn stream<'a, 'async_trait>(
        &'a self,
        _: LanguageRequest,
        _: CallOptions,
    ) -> ModelFuture<'async_trait, LanguageStream, Error>
    where
        'a: 'async_trait,
        Self: 'async_trait,
    {
        unreachable!("this fixture uses non-streaming generation")
    }
}

async fn invoke(tool: impl IntoTool, arguments: impl IntoIterator<Item = Value>) -> Vec<Value> {
    let binding = tool.into_tool().unwrap();
    let calls = arguments.into_iter().enumerate().map(|(index, arguments)| {
        ContentPart::ToolCall(
            ToolCall::local(format!("call-{index}"), binding.name(), arguments).unwrap(),
        )
    });
    let model = ToolCallModel {
        descriptor: ModelDescriptor::new(
            ProviderId::new("test-provider").unwrap(),
            ModelId::new("test-model").unwrap(),
            ModelFamily::Language,
        ),
        response: LanguageResponse::completed(
            calls.collect(),
            LanguageCompletionReason::ToolCalls,
            Usage::default(),
        )
        .unwrap(),
    };
    generate_text(model)
        .prompt("Call the tool")
        .tool(binding)
        .max_steps(1)
        .await
        .unwrap()
        .tool_results()
        .into_iter()
        .map(|result| match &result.outcome {
            ToolOutcome::Success { value } => value.clone(),
            other => panic!("expected tool success, got {other:?}"),
        })
        .collect()
}

fn assert_schema_fields(tool: &Tool, expected: &[&str]) {
    let schema = tool.as_binding().unwrap().spec().input_schema();
    let fields = schema["properties"]
        .as_object()
        .into_iter()
        .flat_map(|properties| properties.keys().map(String::as_str))
        .collect::<Vec<_>>();
    assert_eq!(fields, expected);
    if !expected.is_empty() {
        assert_eq!(schema["required"], json!(expected));
    }
}

#[tokio::test]
async fn state_is_reused_across_calls_and_excluded_from_input() {
    let counter = Arc::new(AtomicUsize::new(0));
    let single = next_number(Arc::clone(&counter));
    assert_schema_fields(&single, &[]);
    assert_eq!(invoke(single.clone(), [json!({}), json!({})]).await, [0, 1]);
    assert_eq!(invoke(single, [json!({})]).await, [2]);

    let multiple = tenant_lookup(Arc::clone(&counter), "tenant".into());
    assert_schema_fields(&multiple, &["user_id"]);
    assert_eq!(
        invoke(multiple, [json!({"user_id": "a"}), json!({"user_id": "b"})]).await,
        ["tenant:a:3:call-0", "tenant:b:4:call-1"]
    );
    assert_eq!(counter.load(Ordering::Relaxed), 5);
}

#[tokio::test]
async fn synchronous_tools_support_plain_arguments_context_and_state() {
    assert_eq!(invoke(double, [json!({"value": 2})]).await, [4]);
    assert_eq!(invoke(double(), [json!({"value": 3})]).await, [6]);
    assert_eq!(invoke(call_id, [json!({})]).await, ["call-0"]);

    let offset = add_offset(10);
    assert_schema_fields(&offset, &["value"]);
    assert_eq!(invoke(offset, [json!({"value": 2})]).await, [12]);

    let prefix = prefix_call_id("before:".into(), ":after".into());
    assert_schema_fields(&prefix, &[]);
    assert_eq!(
        invoke(prefix, [json!({}), json!({})]).await,
        ["before:call-0:after", "before:call-1:after"]
    );
}
