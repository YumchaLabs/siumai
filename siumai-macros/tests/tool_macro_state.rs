use std::future::{Future, poll_fn, ready};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::task::Poll;
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use siumai_macros::tool;
use siumai_runtime::__private::siumai_core::{
    CallOptions, Cancellation, ContentPart, Error, ErrorKind, LanguageCallError,
    LanguageCompletionReason, LanguageModel, LanguageRequest, LanguageResponse, LanguageStream,
    Model, ModelDescriptor, ModelFamily, ModelId, ProviderId, ToolCall, ToolOutcome, Usage,
};
use siumai_runtime::tool::{ToolExecutionError, ToolSet};
use siumai_runtime::{
    Agent, IndeterminateEffect, IntoTool, RunBudget, RunTimeouts, Runtime, Tool, ToolContext,
    generate_text,
};
use tokio::sync::Notify;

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

#[tool(blocking, revision = "lookup-v2")]
fn blocking_add(#[state] offset: u32, value: u32) -> Result<u32, String> {
    Ok(value + offset)
}

// Expose the same macro support paths as the facade.
mod facade_fixture {
    pub use siumai_runtime::{Tool, ToolContext};

    pub mod __private {
        pub use siumai_runtime::__private::{IntoToolResult, ToolReturn, schemars, serde};
    }
}

#[tool(blocking, crate = "crate::facade_fixture")]
fn queued_write(#[state] executions: Arc<AtomicUsize>) {
    executions.fetch_add(1, Ordering::SeqCst);
}

struct BlockingState {
    driver_thread: std::thread::ThreadId,
    entered: Notify,
    finished: Notify,
    release: Mutex<mpsc::Receiver<()>>,
    cancelled: AtomicBool,
}

#[tool(blocking)]
fn blocking_write(#[state] state: Arc<BlockingState>, ctx: ToolContext) {
    assert_ne!(std::thread::current().id(), state.driver_thread);
    state.entered.notify_one();
    state
        .release
        .lock()
        .unwrap()
        .recv_timeout(Duration::from_secs(5))
        .unwrap();
    state
        .cancelled
        .store(ctx.cancellation().is_cancelled(), Ordering::SeqCst);
    state.finished.notify_one();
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
    let model = tool_call_model(binding.name(), arguments);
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

fn tool_call_model(name: &str, arguments: impl IntoIterator<Item = Value>) -> ToolCallModel {
    let calls = arguments.into_iter().enumerate().map(|(index, arguments)| {
        ContentPart::ToolCall(ToolCall::local(format!("call-{index}"), name, arguments).unwrap())
    });
    ToolCallModel {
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
    }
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

#[tokio::test]
async fn blocking_tools_return_typed_results_and_version_injected_state() {
    let old = blocking_add(10);
    assert_schema_fields(&old, &["value"]);
    assert_eq!(old.as_binding().unwrap().revision(), "lookup-v2");
    assert_eq!(invoke(old.clone(), [json!({"value": 2})]).await, [12]);
    let replacement = blocking_add(20).with_revision("lookup-v3");
    assert_eq!(
        invoke(replacement.clone(), [json!({"value": 2})]).await,
        [22]
    );
    let old_identity = old.as_binding().unwrap().identity();
    let binding = replacement.try_into_binding().unwrap();
    assert_ne!(old_identity, binding.identity());
    let call = ToolCall::local("frozen", binding.name(), json!({"value": 2})).unwrap();
    let error = ToolSet::from_bindings([binding])
        .unwrap()
        .resolve_frozen(call, old_identity)
        .unwrap_err();
    assert!(matches!(
        error,
        ToolExecutionError::BindingIdentityMismatch { .. }
    ));
}

#[test]
fn a_queued_blocking_tool_does_not_start_after_the_deadline() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_time()
        .max_blocking_threads(1)
        .build()
        .unwrap();
    runtime.block_on(async {
        let watchdog = Duration::from_secs(5);
        let (started, waiting) = tokio::sync::oneshot::channel();
        let (release, gate) = mpsc::channel();
        let blocker = tokio::task::spawn_blocking(move || {
            started.send(()).unwrap();
            gate.recv_timeout(watchdog).unwrap();
        });
        tokio::time::timeout(watchdog, waiting)
            .await
            .unwrap()
            .unwrap();

        let executions = Arc::new(AtomicUsize::new(0));
        let tool = queued_write(executions.clone());
        let model = tool_call_model("queued_write", [json!({})]);
        let deadline = Instant::now() + Duration::from_millis(200);
        let mut call = Box::pin(
            generate_text(model)
                .prompt("write")
                .tool(tool)
                .call_options(CallOptions::default().with_deadline(deadline))
                .send(),
        );
        let queued = poll_fn(|cx| Poll::Ready(call.as_mut().poll(cx))).await;
        assert!(queued.is_pending());

        // Leave the call unpolled while the only blocking worker finishes and drains its queue.
        tokio::time::sleep_until(deadline.into()).await;
        release.send(()).unwrap();
        blocker.await.unwrap();
        tokio::task::spawn_blocking(|| {}).await.unwrap();
        let error = tokio::time::timeout(watchdog, call)
            .await
            .unwrap()
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Timeout);
        assert!(IndeterminateEffect::from_error(&error).is_none());
        assert_eq!(executions.load(Ordering::SeqCst), 0);
    });
}

#[tokio::test]
async fn blocking_state_observes_timeout_and_cancellation_after_dispatch() {
    let watchdog = Duration::from_secs(3);
    for cancel in [false, true] {
        let (release, receiver) = mpsc::channel();
        let state = Arc::new(BlockingState {
            driver_thread: std::thread::current().id(),
            entered: Notify::new(),
            finished: Notify::new(),
            release: Mutex::new(receiver),
            cancelled: AtomicBool::new(false),
        });
        let binding = blocking_write(state.clone()).try_into_binding().unwrap();
        let identity = binding.identity().clone();
        let model = tool_call_model(binding.name(), [json!({})]);
        let tool_timeout = if cancel {
            Duration::from_secs(5)
        } else {
            Duration::from_millis(150)
        };
        let timeouts = RunTimeouts::new(
            Duration::from_secs(5),
            watchdog,
            watchdog,
            watchdog,
            tool_timeout,
        )
        .unwrap();
        let runtime = Runtime::builder()
            .with_run_budget(RunBudget::builder().timeouts(timeouts).build().unwrap())
            .build();
        let agent = Agent::from_tool_loop(
            runtime.tool_loop(Arc::new(model), ToolSet::from_bindings([binding]).unwrap()),
        );
        let cancellation = Cancellation::new();
        let call = tokio::spawn(
            agent
                .generate("write")
                .cancellation(cancellation.clone())
                .send(),
        );
        tokio::time::timeout(watchdog, state.entered.notified())
            .await
            .unwrap();
        if cancel {
            cancellation.cancel();
        }
        let error = tokio::time::timeout(watchdog, call)
            .await
            .unwrap()
            .unwrap()
            .unwrap_err();
        let effect = IndeterminateEffect::from_error(&error).unwrap();
        assert_eq!(effect.call_id, "call-0");
        assert_eq!(effect.binding_fingerprint, identity.fingerprint);
        let reason = if cancel {
            "tool execution was cancelled after dispatch"
        } else {
            "tool execution timed out after dispatch"
        };
        assert_eq!(effect.reason, reason);

        release.send(()).unwrap();
        tokio::time::timeout(watchdog, state.finished.notified())
            .await
            .unwrap();
        assert!(state.cancelled.load(Ordering::SeqCst));
    }
}
