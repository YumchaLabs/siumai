use std::collections::{BTreeMap, HashMap};
use std::future::IntoFuture as _;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use futures::StreamExt;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use siumai_core::stream::established_stream;
use siumai_core::testing::MockLanguageModel;
use siumai_core::{
    CallOptions, Citation, ContentPart, Error, ErrorKind, LanguageCompletionReason, LanguageModel,
    LanguageRequest, LanguageResponse, LanguageStream, LanguageStreamEvent, MediaPart, Message,
    Model, ModelDescriptor, ModelFamily, ModelId, ProtocolId, ProviderId, ReplayDomain,
    ReplayDomainId, StreamTerminal, ToolCall, ToolOutcome, ToolResultPart, Usage,
    wrap_shared_language_model,
};
use siumai_runtime::tool::ToolSet;
use siumai_runtime::{
    AddToolInputExamplesMiddleware, Agent, BudgetError, BudgetKind, Conversation,
    HistoryProjectionError, InvalidArgumentsPolicy, Output, ProjectionLossReason, ProjectionPolicy,
    RunBudget, RunOutcome, RunStopReason, Tool, ToolCallRepairContext, ToolCallRepairFailureKind,
    ToolOutcomePolicy, ToolOutput, generate_text, history::project_history,
    history::validate_messages, stream_text, strip_markdown_code_fences,
};
use tokio::sync::mpsc;
use tracing::span::{Attributes, Id, Record};
use tracing::{Event, Metadata, Subscriber};

#[derive(Debug, Deserialize, JsonSchema)]
struct LookupArgs {
    city: String,
    #[serde(default)]
    #[allow(dead_code)]
    unit: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
struct Item {
    id: u32,
    name: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
struct Profile {
    name: String,
    age: u32,
}

fn message_text(message: &Message) -> String {
    message
        .content()
        .iter()
        .filter_map(|part| match part.content() {
            ContentPart::Text { text } => Some(text.as_str()),
            _ => None,
        })
        .collect::<String>()
}

#[tokio::test]
async fn tool_binding_forwards_strict_examples_and_callers_to_wire_and_middleware_appends_examples()
{
    let tool = Tool::typed(
        "get_weather",
        "Fetch current weather for a city.",
        |args: LookupArgs| async move {
            Ok::<_, Error>(ToolOutput::text(format!("sunny in {}", args.city)))
        },
    )
    .with_strict(true)
    .with_input_examples([
        json!({"city": "Oslo", "unit": "celsius"}),
        json!({"city": "Tokyo"}),
    ])
    .with_allowed_callers(["direct", "code_execution"]);

    // Verify native ToolSpec wire forwarding directly on LanguageRequest.
    let direct_model = MockLanguageModel::new().with_text("ok");
    let _ = generate_text(direct_model.clone())
        .prompt("weather")
        .tool(tool.clone())
        .await
        .unwrap();
    let wire_spec = &direct_model.last_request().unwrap().tools[0];
    assert_eq!(wire_spec.strict(), Some(true));
    assert_eq!(
        wire_spec.input_examples(),
        &[
            json!({"city": "Oslo", "unit": "celsius"}),
            json!({"city": "Tokyo"}),
        ]
    );
    assert_eq!(wire_spec.allowed_callers(), &["direct", "code_execution"]);

    // Verify AddToolInputExamplesMiddleware renders bounded examples into description,
    // strips wire `input_examples` by default, and preserves strict/allowed_callers.
    let raw_model = MockLanguageModel::new().with_text("ok");
    let wrapped = wrap_shared_language_model(Arc::new(raw_model.clone()) as Arc<dyn LanguageModel>)
        .layer(
            AddToolInputExamplesMiddleware::new()
                .with_prefix("Examples:")
                .with_max_examples(1)
                .with_max_bytes_per_tool(256),
        );
    let _ = generate_text(wrapped)
        .prompt("weather")
        .tool(tool.clone())
        .await
        .unwrap();
    let mw_spec = &raw_model.last_request().unwrap().tools[0];
    assert_eq!(mw_spec.strict(), Some(true));
    assert_eq!(mw_spec.allowed_callers(), &["direct", "code_execution"]);
    assert!(mw_spec.input_examples().is_empty());
    let description = mw_spec.description().expect("description must be set");
    assert!(description.contains("Fetch current weather for a city."));
    assert!(description.contains("Examples:"));
    assert!(description.contains("\"Oslo\""));
    assert!(!description.contains("\"Tokyo\""));

    // Verify `with_remove(false)` preserves wire `input_examples`.
    let keep_model = MockLanguageModel::new().with_text("ok");
    let keep_wrapped =
        wrap_shared_language_model(Arc::new(keep_model.clone()) as Arc<dyn LanguageModel>)
            .layer(AddToolInputExamplesMiddleware::new().with_remove(false));
    let _ = generate_text(keep_wrapped)
        .prompt("weather")
        .tool(tool)
        .await
        .unwrap();
    let kept_spec = &keep_model.last_request().unwrap().tools[0];
    assert_eq!(kept_spec.input_examples().len(), 2);
    assert!(kept_spec.description().unwrap().contains("Input Examples:"));
}

#[tokio::test]
async fn invalid_tool_arguments_recover_by_default_without_leaking_secrets_and_fatal_opt_out_works()
{
    let executions = Arc::new(AtomicUsize::new(0));
    let seen = Arc::clone(&executions);
    let tool = Tool::typed("get_weather", "Fetch weather", move |args: LookupArgs| {
        let seen = Arc::clone(&seen);
        async move {
            seen.fetch_add(1, Ordering::SeqCst);
            Ok::<_, Error>(ToolOutput::text(format!("weather:{}", args.city)))
        }
    })
    .read_only();

    // Turn 1 passes invalid arguments containing a secret string value; default policy returns a
    // sanitized ExecutionFailed outcome so Turn 2 self-corrects and succeeds.
    let model = MockLanguageModel::new()
        .with_tool_call_id(
            "call-bad-1",
            "get_weather",
            json!({"city": 123, "secret_field": "TOP_SECRET_CANARY_VALUE"}),
        )
        .with_tool_call_id("call-good-2", "get_weather", json!({"city": "Oslo"}))
        .with_text("Oslo is sunny");

    let completed = generate_text(model.clone())
        .prompt("Check Oslo weather")
        .tool(tool.clone())
        .await
        .unwrap()
        .into_completed()
        .unwrap();

    assert_eq!(completed.text, "Oslo is sunny");
    assert_eq!(executions.load(Ordering::SeqCst), 1);
    assert_eq!(completed.steps().len(), 3);
    match &completed.steps()[0].tool_results()[0].outcome {
        ToolOutcome::ExecutionFailed {
            message,
            retryable,
            details,
        } => {
            assert!(!*retryable);
            assert!(details.is_none());
            assert!(
                !message.contains("TOP_SECRET_CANARY_VALUE"),
                "sanitized argument error must never echo secret values: {message}"
            );
            assert!(
                message.contains("/city") && message.contains("type"),
                "sanitized error should retain structural schema/type cue: {message}"
            );
        }
        other => panic!("expected recoverable ExecutionFailed, got {other:?}"),
    }
    assert_eq!(
        completed.steps()[1].tool_results()[0].outcome,
        ToolOutcome::Success {
            value: json!("weather:Oslo")
        }
    );

    // Explicit Fatal opt-out preserves fatal failure on Turn 1.
    let fatal_model =
        MockLanguageModel::new().with_tool_call_id("call-bad-1", "get_weather", json!({"city": 1}));
    let err = generate_text(fatal_model)
        .prompt("Check weather")
        .tool(tool)
        .tool_outcome_policy(
            ToolOutcomePolicy::default().with_invalid_arguments(InvalidArgumentsPolicy::Fatal),
        )
        .await
        .unwrap_err();
    assert_eq!(err.kind(), ErrorKind::Tool);
}

#[tokio::test]
async fn repair_tool_call_hook_fixes_unknown_tool_and_invalid_args_and_preserves_history_integrity()
{
    let tool = Tool::typed(
        "get_weather",
        "Fetch weather",
        |args: LookupArgs| async move {
            Ok::<_, Error>(ToolOutput::text(format!("clear:{}", args.city)))
        },
    )
    .read_only();

    let observed_kinds = Arc::new(Mutex::new(Vec::new()));
    let observed_for_hook = Arc::clone(&observed_kinds);

    let agent = Agent::builder(
        MockLanguageModel::new()
            // Step 1: unknown tool name -> hook renames to `get_weather`.
            .with_tool_call_id("call-rename", "get_wether", json!({"city": "Bergen"}))
            // Step 2: invalid argument shape -> hook fixes field name from `location` to `city`.
            .with_tool_call_id("call-fix-args", "get_weather", json!({"location": "Oslo"}))
            // Step 3: unfixable invalid args -> hook returns None -> falls back to recoverable error.
            .with_tool_call_id("call-fallback", "get_weather", json!({"bogus": true}))
            .with_text("All done"),
    )
    .tool(tool)
    .repair_tool_call(move |ctx: ToolCallRepairContext| {
        let observed = Arc::clone(&observed_for_hook);
        async move {
            assert!(
                !format!("{ctx:?}").contains("Bergen"),
                "repair context Debug must redact raw arguments"
            );
            observed.lock().unwrap().push(ctx.failure_kind);
            match ctx.failure_kind {
                ToolCallRepairFailureKind::UnknownTool
                    if ctx.call.name() == "get_wether"
                        && ctx
                            .available_tools
                            .iter()
                            .any(|spec| spec.name() == "get_weather") =>
                {
                    ToolCall::local(
                        ctx.call.id().to_owned(),
                        "get_weather",
                        ctx.call.arguments().clone(),
                    )
                    .ok()
                }
                ToolCallRepairFailureKind::InvalidArguments => ctx
                    .call
                    .arguments()
                    .get("location")
                    .and_then(Value::as_str)
                    .and_then(|city| {
                        ToolCall::local(
                            ctx.call.id().to_owned(),
                            ctx.call.name().to_owned(),
                            json!({"city": city}),
                        )
                        .ok()
                    }),
                _ => None,
            }
        }
    })
    .build()
    .unwrap();

    let mut conversation = Conversation::new();
    let completed = conversation
        .send_with_agent(&agent, "Check Bergen and Oslo")
        .await
        .unwrap();

    assert_eq!(completed.text, "All done");
    assert_eq!(
        *observed_kinds.lock().unwrap(),
        vec![
            ToolCallRepairFailureKind::UnknownTool,
            ToolCallRepairFailureKind::InvalidArguments,
            ToolCallRepairFailureKind::InvalidArguments,
        ]
    );
    assert_eq!(
        completed.steps()[0].tool_results()[0].outcome,
        ToolOutcome::Success {
            value: json!("clear:Bergen")
        }
    );
    assert_eq!(
        completed.steps()[1].tool_results()[0].outcome,
        ToolOutcome::Success {
            value: json!("clear:Oslo")
        }
    );
    assert!(matches!(
        completed.steps()[2].tool_results()[0].outcome,
        ToolOutcome::ExecutionFailed { .. }
    ));
    // Rewritten assistant tool calls in history must remain valid for Conversation commits.
    validate_messages(conversation.messages()).expect("conversation messages must remain valid");
}

#[test]
fn cross_provider_bare_reasoning_is_stripped_in_best_effort_and_configurable_for_preservation() {
    let source = ModelDescriptor::new(
        ProviderId::new("openai").unwrap(),
        ModelId::new("gpt-5").unwrap(),
        ModelFamily::Language,
    )
    .with_protocol(ProtocolId::new("openai-responses").unwrap())
    .with_replay_domain(ReplayDomain::official(
        ReplayDomainId::new("openai-prod").unwrap(),
    ));

    let same_domain = ModelDescriptor::new(
        ProviderId::new("openai").unwrap(),
        ModelId::new("gpt-5-mini").unwrap(),
        ModelFamily::Language,
    )
    .with_protocol(ProtocolId::new("openai-responses").unwrap())
    .with_replay_domain(ReplayDomain::official(
        ReplayDomainId::new("openai-prod").unwrap(),
    ));

    let foreign = ModelDescriptor::new(
        ProviderId::new("anthropic").unwrap(),
        ModelId::new("claude-sonnet-4-6").unwrap(),
        ModelFamily::Language,
    )
    .with_protocol(ProtocolId::new("anthropic-messages").unwrap())
    .with_replay_domain(ReplayDomain::official(
        ReplayDomainId::new("anthropic-prod").unwrap(),
    ));

    let request = LanguageRequest::new(vec![
        Message::user("Explain"),
        Message::assistant_parts([
            ContentPart::Reasoning {
                text: "internal chain of thought".to_owned(),
            },
            ContentPart::text("Final answer"),
        ])
        .unwrap(),
    ]);

    // Same replay domain preserves reasoning with zero losses.
    let same = project_history(
        request.clone(),
        &source,
        &same_domain,
        ProjectionPolicy::Strict,
    )
    .unwrap();
    assert!(same.losses().is_empty());
    assert!(
        same.request().messages[1]
            .content()
            .iter()
            .any(|part| matches!(part.content(), ContentPart::Reasoning { .. }))
    );

    // Cross-provider Strict rejects bare reasoning with ForeignReasoning.
    let err: HistoryProjectionError =
        project_history(request.clone(), &source, &foreign, ProjectionPolicy::Strict).unwrap_err();
    assert_eq!(err.losses().len(), 1);
    assert_eq!(
        err.losses()[0].reason,
        ProjectionLossReason::ForeignReasoning
    );

    // Cross-provider BestEffort strips bare reasoning and records ForeignReasoning loss.
    let best_effort = project_history(
        request.clone(),
        &source,
        &foreign,
        ProjectionPolicy::BestEffort,
    )
    .unwrap();
    assert_eq!(best_effort.losses().len(), 1);
    assert_eq!(
        best_effort.losses()[0].reason,
        ProjectionLossReason::ForeignReasoning
    );
    assert!(
        best_effort.request().messages[1]
            .content()
            .iter()
            .all(|part| !matches!(part.content(), ContentPart::Reasoning { .. }))
    );
    assert_eq!(
        message_text(&best_effort.request().messages[1]),
        "Final answer"
    );

    // BestEffortPreserveReasoning preserves bare reasoning across providers.
    let preserved = project_history(
        request,
        &source,
        &foreign,
        ProjectionPolicy::BestEffortPreserveReasoning,
    )
    .unwrap();
    assert!(preserved.losses().is_empty());
    assert!(
        preserved.request().messages[1]
            .content()
            .iter()
            .any(|part| matches!(part.content(), ContentPart::Reasoning { .. }))
    );
}

#[derive(Debug, Clone)]
struct RecordedSpan {
    id: u64,
    name: String,
    parent: Option<u64>,
    fields: HashMap<String, String>,
}

struct FieldRecorder<'a>(&'a mut HashMap<String, String>);

impl tracing::field::Visit for FieldRecorder<'_> {
    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
        self.0.insert(field.name().to_owned(), format!("{value:?}"));
    }

    fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
        self.0.insert(field.name().to_owned(), value.to_owned());
    }

    fn record_u64(&mut self, field: &tracing::field::Field, value: u64) {
        self.0.insert(field.name().to_owned(), value.to_string());
    }

    fn record_bool(&mut self, field: &tracing::field::Field, value: bool) {
        self.0.insert(field.name().to_owned(), value.to_string());
    }
}

struct SpanCollector {
    next_id: AtomicU64,
    spans: Arc<Mutex<Vec<RecordedSpan>>>,
    stack: Mutex<Vec<u64>>,
}

impl SpanCollector {
    fn new() -> (Self, Arc<Mutex<Vec<RecordedSpan>>>) {
        let spans = Arc::new(Mutex::new(Vec::new()));
        (
            Self {
                next_id: AtomicU64::new(1),
                spans: Arc::clone(&spans),
                stack: Mutex::new(Vec::new()),
            },
            spans,
        )
    }
}

impl Subscriber for SpanCollector {
    fn enabled(&self, _metadata: &Metadata<'_>) -> bool {
        true
    }

    fn new_span(&self, span: &Attributes<'_>) -> Id {
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let parent = if let Some(explicit) = span.parent() {
            Some(explicit.into_u64())
        } else if span.is_contextual() {
            self.stack.lock().unwrap().last().copied()
        } else {
            None
        };
        let mut fields = HashMap::new();
        span.record(&mut FieldRecorder(&mut fields));
        self.spans.lock().unwrap().push(RecordedSpan {
            id,
            name: span.metadata().name().to_owned(),
            parent,
            fields,
        });
        Id::from_u64(id)
    }

    fn record(&self, span: &Id, values: &Record<'_>) {
        let mut spans = self.spans.lock().unwrap();
        if let Some(entry) = spans.iter_mut().find(|entry| entry.id == span.into_u64()) {
            values.record(&mut FieldRecorder(&mut entry.fields));
        }
    }

    fn record_follows_from(&self, _span: &Id, _follows: &Id) {}

    fn event(&self, _event: &Event<'_>) {}

    fn enter(&self, span: &Id) {
        self.stack.lock().unwrap().push(span.into_u64());
    }

    fn exit(&self, span: &Id) {
        let mut stack = self.stack.lock().unwrap();
        if let Some(pos) = stack.iter().rposition(|id| *id == span.into_u64()) {
            stack.remove(pos);
        }
    }
}

#[tokio::test]
async fn tracing_spans_connect_parent_step_tool_and_delegated_agent_without_leaking_secrets() {
    use tracing::Instrument as _;

    let (collector, spans) = SpanCollector::new();
    let dispatch = tracing::Dispatch::new(collector);

    let child_model = MockLanguageModel::new().with_text("SECRET_CHILD_OUTPUT");
    let child_agent = Agent::new(child_model);
    let delegate_tool = child_agent
        .as_tool("ask_child", "Delegate to child agent")
        .read_only();

    let parent_model = MockLanguageModel::new()
        .with_tool_call_id(
            "call-del-1",
            "ask_child",
            json!({"prompt": "SECRET_CHILD_PROMPT"}),
        )
        .with_text("SECRET_FINAL_OUTPUT");

    let dispatch_clone = dispatch.clone();
    let handle = std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        tracing::dispatcher::with_default(&dispatch_clone, || {
            rt.block_on(async {
                let root = tracing::info_span!("test.root");
                generate_text(parent_model)
                    .prompt("SECRET_USER_PROMPT")
                    .tool(delegate_tool)
                    .into_future()
                    .instrument(root)
                    .await
                    .unwrap()
                    .into_completed()
                    .unwrap()
            })
        })
    });
    let completed = handle.join().unwrap();
    assert_eq!(completed.text, "SECRET_FINAL_OUTPUT");

    let recorded = spans.lock().unwrap();
    let run_spans: Vec<&RecordedSpan> = recorded
        .iter()
        .filter(|span| span.name == "siumai.agent.run")
        .collect();
    let step_spans: Vec<&RecordedSpan> = recorded
        .iter()
        .filter(|span| span.name == "siumai.agent.step")
        .collect();
    let tool_spans: Vec<&RecordedSpan> = recorded
        .iter()
        .filter(|span| span.name == "siumai.agent.tool")
        .collect();

    assert_eq!(run_spans.len(), 2, "parent + delegated child run spans");
    assert!(step_spans.len() >= 3, "parent 2 steps + child 1 step");
    assert_eq!(tool_spans.len(), 1, "one tool span for ask_child");

    let parent_run = run_spans[0];
    let tool_span = tool_spans[0];
    let child_run = run_spans[1];

    // Verify hierarchy: parent_run -> step -> tool_span -> child_run.
    let tool_parent = tool_span.parent.expect("tool span must have parent step");
    assert!(
        step_spans
            .iter()
            .any(|step| step.id == tool_parent && step.parent == Some(parent_run.id)),
        "tool span must be nested inside parent run's step span"
    );
    assert_eq!(
        child_run.parent,
        Some(tool_span.id),
        "delegated child run span must be a child of the parent's tool span"
    );

    // Verify safe structural fields and zero secret leakage across every recorded span.
    assert_eq!(
        tool_span.fields.get("tool.name").map(String::as_str),
        Some("ask_child")
    );
    assert_eq!(
        tool_span
            .fields
            .get("tool.call_id_present")
            .map(String::as_str),
        Some("true")
    );
    assert_eq!(
        tool_span.fields.get("status").map(String::as_str),
        Some("success")
    );
    assert_eq!(
        parent_run.fields.get("status").map(String::as_str),
        Some("completed")
    );
    for span in recorded.iter() {
        let serialized = format!("{:?}", span.fields);
        assert!(!serialized.contains("SECRET_USER_PROMPT"));
        assert!(!serialized.contains("SECRET_CHILD_PROMPT"));
        assert!(!serialized.contains("SECRET_CHILD_OUTPUT"));
        assert!(!serialized.contains("SECRET_FINAL_OUTPUT"));
    }
}

#[tokio::test]
async fn multimodal_tool_output_parts_flow_through_runtime_and_budget_accounting() {
    let png_bytes = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    let expected_bytes = png_bytes.clone();
    let tool = Tool::dynamic_unvalidated(
        "render_chart",
        "Render chart image",
        json!({"type": "object"}),
        move |_, _| {
            let bytes = expected_bytes.clone();
            async move {
                Ok(ToolOutput::parts(vec![
                    ToolResultPart::text("Chart rendered"),
                    ToolResultPart::media(MediaPart::bytes("image/png", bytes)),
                    ToolResultPart::json(json!({"series": 2})),
                ]))
            }
        },
    )
    .read_only();

    let model = MockLanguageModel::new()
        .with_tool_call_id("call-chart", "render_chart", json!({}))
        .with_text("Looks great");
    let completed = generate_text(model.clone())
        .prompt("Render chart")
        .tool(tool.clone())
        .await
        .unwrap()
        .into_completed()
        .unwrap();

    assert_eq!(completed.text, "Looks great");
    match &completed.steps()[0].tool_results()[0].outcome {
        ToolOutcome::Parts { parts } => {
            assert_eq!(parts.len(), 3);
            assert!(matches!(&parts[0], ToolResultPart::Text { text } if text == "Chart rendered"));
            assert!(matches!(
                &parts[1],
                ToolResultPart::Media(media) if media.media_type == "image/png"
            ));
            assert!(
                matches!(&parts[2], ToolResultPart::Json { value } if *value == json!({"series": 2}))
            );
        }
        other => panic!("expected ToolOutcome::Parts, got {other:?}"),
    }

    // Budget accounting enforces max_result_bytes on ToolOutcome::Parts.
    let tight_model =
        MockLanguageModel::new().with_tool_call_id("call-chart", "render_chart", json!({}));
    let outcome = generate_text(tight_model)
        .prompt("Render chart")
        .tool(tool)
        .budget(RunBudget::builder().max_result_bytes(8, 8).build().unwrap())
        .await
        .unwrap();
    let RunOutcome::Stopped(stopped) = outcome else {
        panic!("oversized ToolOutcome::Parts must stop on result byte budget");
    };
    assert!(matches!(
        stopped.reason,
        RunStopReason::Budget(BudgetError::Exceeded {
            kind: BudgetKind::ResultBytesPerCall,
            actual,
            maximum: 8,
        }) if actual > 8
    ));
}

struct GatedChunkModel {
    descriptor: ModelDescriptor,
    require_object_root: bool,
    chunks: Mutex<Option<mpsc::UnboundedReceiver<String>>>,
}

impl Model for GatedChunkModel {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }
}

#[async_trait]
impl LanguageModel for GatedChunkModel {
    fn structured_output_schema_rules(&self) -> siumai_core::StructuredOutputSchemaRules {
        siumai_core::StructuredOutputSchemaRules {
            require_object_root: self.require_object_root,
            ..Default::default()
        }
    }

    async fn generate(
        &self,
        _request: LanguageRequest,
        _options: CallOptions,
    ) -> Result<LanguageResponse, Error> {
        unreachable!("incremental element_stream test uses stream")
    }

    async fn stream(
        &self,
        _request: LanguageRequest,
        options: CallOptions,
    ) -> Result<LanguageStream, Error> {
        let mut rx = self
            .chunks
            .lock()
            .unwrap()
            .take()
            .expect("single streamed step");
        Ok(established_stream(
            options.cancellation().clone(),
            move |_| {
                async_stream::stream! {
                    let mut full = String::new();
                    while let Some(delta) = rx.recv().await {
                        full.push_str(&delta);
                        yield Ok(LanguageStreamEvent::TextDelta {
                            id: "text-0".to_owned(),
                            delta,
                        });
                    }
                    let response = LanguageResponse::completed(
                        vec![ContentPart::text(full)],
                        LanguageCompletionReason::Stop,
                        Usage::default(),
                    )
                    .unwrap();
                    yield Ok(LanguageStreamEvent::Terminal(StreamTerminal::Completed {
                        response: Box::new(response),
                    }));
                }
            },
        ))
    }
}

#[tokio::test]
async fn element_stream_emits_array_elements_incrementally_before_stream_completion() {
    for (require_object_root, prefix, suffix) in
        [(false, "[", "]"), (true, "{\"elements\":[", "]}")]
    {
        let (tx, rx) = mpsc::unbounded_channel::<String>();
        let model = GatedChunkModel {
            descriptor: ModelDescriptor::new(
                ProviderId::new("mock").unwrap(),
                ModelId::new("incremental-array").unwrap(),
                ModelFamily::Language,
            ),
            require_object_root,
            chunks: Mutex::new(Some(rx)),
        };

        let mut run_stream = stream_text(model)
            .prompt("List items")
            .output(Output::array::<Item>())
            .await
            .unwrap();

        // Send only the first element and keep the stream open!
        tx.send(format!("{prefix}{{\"id\":1,\"name\":\"alpha\"}}"))
            .unwrap();

        {
            let elements = run_stream.element_stream();
            tokio::pin!(elements);
            // Element 1 MUST arrive while the model stream is still open waiting for chunk 2!
            let first = tokio::time::timeout(Duration::from_secs(2), elements.next())
                .await
                .expect("element 1 must be emitted incrementally before final response")
                .expect("stream yielded element 1")
                .expect("element 1 decoded cleanly");
            assert_eq!(
                first,
                Item {
                    id: 1,
                    name: "alpha".to_owned()
                }
            );

            // Now send element 2 across two chunks, still keeping stream open.
            tx.send(",{\"id\":2,".to_owned()).unwrap();
            tx.send("\"name\":\"beta\"}".to_owned()).unwrap();

            let second = tokio::time::timeout(Duration::from_secs(2), elements.next())
                .await
                .expect("element 2 must be emitted incrementally before final response")
                .expect("stream yielded element 2")
                .expect("element 2 decoded cleanly");
            assert_eq!(
                second,
                Item {
                    id: 2,
                    name: "beta".to_owned()
                }
            );

            // Close the JSON container and finish the stream; no duplicate elements may be emitted.
            tx.send(suffix.to_owned()).unwrap();
            drop(tx);
            assert!(elements.next().await.is_none());
        }

        let completed = run_stream.finish().await.unwrap().into_completed().unwrap();
        assert_eq!(
            completed.output,
            vec![
                Item {
                    id: 1,
                    name: "alpha".to_owned()
                },
                Item {
                    id: 2,
                    name: "beta".to_owned()
                },
            ]
        );
    }
}

#[tokio::test]
async fn output_with_repair_text_and_sanitized_schema_error_paths_in_repair_instruction() {
    // 1. Deterministic local `with_repair_text` strips markdown fences in a single model step.
    let fenced_model =
        MockLanguageModel::new().with_text("```json\n{\"name\": \"Ada\", \"age\": 36}\n```");
    let completed = generate_text(fenced_model.clone())
        .prompt("Return Ada's profile")
        .output(Output::object::<Profile>().with_repair_text(strip_markdown_code_fences))
        .await
        .unwrap()
        .into_completed()
        .unwrap();
    assert_eq!(
        completed.output,
        Profile {
            name: "Ada".to_owned(),
            age: 36,
        }
    );
    assert_eq!(
        fenced_model.call_count(),
        1,
        "local repair_text avoids an extra LLM repair step"
    );

    // 2. LLM repair instruction includes sanitized JSON Pointer violation path (`/age`) and
    // NEVER leaks the rejected raw secret string value into the repair instruction message.
    let repair_model = MockLanguageModel::new()
        .with_text("{\"name\": \"Ada\", \"age\": \"SECRET_INVALID_AGE_CANARY\"}")
        .with_text("{\"name\": \"Ada\", \"age\": 36}");
    let repaired = generate_text(repair_model.clone())
        .prompt("Return Ada's profile")
        .output(Output::object::<Profile>().repair_once())
        .await
        .unwrap()
        .into_completed()
        .unwrap();
    assert_eq!(repaired.output.age, 36);
    assert_eq!(repair_model.call_count(), 2);

    let repair_request = &repair_model.recorded_requests()[1];
    let repair_prompt = message_text(
        repair_request
            .messages
            .last()
            .expect("repair instruction user message"),
    );
    assert!(
        repair_prompt.contains("/age"),
        "repair instruction must include sanitized schema pointer: {repair_prompt}"
    );
    assert!(
        !repair_prompt.contains("SECRET_INVALID_AGE_CANARY"),
        "repair instruction must never echo raw input value: {repair_prompt}"
    );
}

#[tokio::test]
async fn raw_provider_options_and_run_result_ergonomic_helpers_work() {
    let citation = |id: &str, title: &str, url: &str| Citation {
        source_id: id.to_owned(),
        title: Some(title.to_owned()),
        url: Some(url.to_owned()),
        start: None,
        end: None,
        provider: BTreeMap::new(),
    };

    let model = MockLanguageModel::new().with_response(
        LanguageResponse::completed(
            vec![
                ContentPart::Reasoning {
                    text: "step 1 ".to_owned(),
                },
                ContentPart::Reasoning {
                    text: "step 2".to_owned(),
                },
                ContentPart::text("Final answer"),
                ContentPart::Citation(citation("src-1", "Spec", "https://example.com/spec")),
            ],
            LanguageCompletionReason::Stop,
            Usage::default(),
        )
        .unwrap(),
    );

    // Non-object raw provider option fails locally before calling the model.
    let bad = generate_text(model.clone())
        .prompt("Hello")
        .with_raw_provider_option(json!("not-an-object"))
        .await
        .unwrap_err();
    assert_eq!(bad.kind(), ErrorKind::InvalidInput);
    assert_eq!(model.call_count(), 0);

    // Object raw provider option reaches CallOptions for the target provider, and RunResult
    // exposes ergonomic `.reasoning_text()`, `.citations()`, and `.tool_calls()`.
    let tool = Tool::dynamic_unvalidated(
        "echo",
        "Echo",
        json!({"type": "object"}),
        |v, _| async move { Ok(ToolOutput::value(v)) },
    )
    .read_only();
    let multi_step_model = MockLanguageModel::new()
        .with_tool_call_id("call-echo-1", "echo", json!({"k": "v"}))
        .with_response(
            LanguageResponse::completed(
                vec![
                    ContentPart::Reasoning {
                        text: "think ".to_owned(),
                    },
                    ContentPart::Reasoning {
                        text: "more".to_owned(),
                    },
                    ContentPart::text("Done"),
                    ContentPart::Citation(citation("src-2", "Doc", "https://example.com/doc")),
                ],
                LanguageCompletionReason::Stop,
                Usage::default(),
            )
            .unwrap(),
        );

    let completed = generate_text(multi_step_model.clone())
        .prompt("Run echo")
        .tool_set(ToolSet::from_bindings([tool.try_into_binding().unwrap()]).unwrap())
        .with_raw_provider_option(json!({"reasoning_effort": "high", "custom_flag": true}))
        .await
        .unwrap()
        .into_completed()
        .unwrap();

    assert_eq!(completed.reasoning_text().as_deref(), Some("think more"));
    assert_eq!(completed.citations().len(), 1);
    assert_eq!(completed.citations()[0].title.as_deref(), Some("Doc"));
    assert_eq!(completed.tool_calls().len(), 1);
    assert_eq!(completed.tool_calls()[0].id(), "call-echo-1");
    assert_eq!(completed.tool_calls()[0].name(), "echo");

    let recorded_options = multi_step_model.recorded_options();
    let last_options = recorded_options.last().expect("recorded CallOptions");
    let selection = last_options
        .provider_options_for(&multi_step_model)
        .expect("raw provider options must be attached for target provider");
    let raw = selection
        .raw_override()
        .expect("raw override must be selected");
    assert_eq!(
        Value::Object(raw.value().clone()),
        json!({"reasoning_effort": "high", "custom_flag": true})
    );
}
