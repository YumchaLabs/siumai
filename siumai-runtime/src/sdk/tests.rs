use std::collections::VecDeque;
use std::num::NonZeroUsize;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use siumai_core::stream::established_stream;
use siumai_core::{
    ErrorContext, ErrorDetail, LanguageCallError, LanguageCompletionReason,
    LanguageIncompleteReason, Model, ModelDescriptor, ModelFamily, ModelId, PartialLanguageOutput,
    PartialLanguageOutputPart, ProtocolId, ProviderId, ProviderProvenance, ProviderScope,
    ReplayDomain, ReplayDomainId, ResourceKind, ResponseDiagnostics, ToolSpec, UsageValue,
};
use tokio::sync::Notify;

use super::*;
use crate::tool::{ApprovalDecisionFuture, ApprovalPolicyFingerprint, ToolArgumentError};
use crate::{Tool, ToolOutput};

mod composition;

struct ScriptedStep {
    response: LanguageResponse,
    chunks: Vec<String>,
    usage: Vec<UsageUpdate>,
}

impl From<LanguageResponse> for ScriptedStep {
    fn from(response: LanguageResponse) -> Self {
        Self {
            response,
            chunks: Vec::new(),
            usage: Vec::new(),
        }
    }
}

struct MockLanguageModel {
    descriptor: ModelDescriptor,
    steps: Mutex<VecDeque<ScriptedStep>>,
    recorded: Mutex<Vec<(LanguageRequest, CallOptions)>>,
}

impl MockLanguageModel {
    fn new(provider: &str, steps: Vec<ScriptedStep>) -> Self {
        Self {
            descriptor: ModelDescriptor::new(
                ProviderId::new(provider).unwrap(),
                ModelId::new("mock-model").unwrap(),
                ModelFamily::Language,
            ),
            steps: Mutex::new(steps.into()),
            recorded: Mutex::new(Vec::new()),
        }
    }

    fn recorded_requests(&self) -> Vec<LanguageRequest> {
        self.recorded
            .lock()
            .unwrap()
            .iter()
            .map(|(request, _)| request.clone())
            .collect()
    }

    fn options(&self, index: usize) -> CallOptions {
        self.recorded.lock().unwrap()[index].1.clone()
    }
}

impl Model for MockLanguageModel {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }
}

#[async_trait]
impl LanguageModel for MockLanguageModel {
    fn supports_tool_suppression(&self) -> bool {
        true
    }

    async fn generate(
        &self,
        request: LanguageRequest,
        options: CallOptions,
    ) -> Result<LanguageResponse, LanguageCallError> {
        self.recorded.lock().unwrap().push((request, options));
        let step = self
            .steps
            .lock()
            .unwrap()
            .pop_front()
            .expect("scripted step available");
        Ok(step.response)
    }

    async fn stream(
        &self,
        request: LanguageRequest,
        options: CallOptions,
    ) -> Result<LanguageStream, Error> {
        let child = options.cancellation().child();
        self.recorded.lock().unwrap().push((request, options));
        let step = self
            .steps
            .lock()
            .unwrap()
            .pop_front()
            .expect("scripted step available");
        Ok(established_stream(child, move |_| {
            stream! {
                if !step.chunks.is_empty() {
                    yield Ok(LanguageStreamEvent::TextStart { id: "t1".into() });
                    for chunk in step.chunks {
                        yield Ok(LanguageStreamEvent::TextDelta { id: "t1".into(), delta: chunk });
                    }
                    yield Ok(LanguageStreamEvent::TextEnd { id: "t1".into() });
                }
                for update in step.usage {
                    yield Ok(LanguageStreamEvent::Usage(update));
                }
                yield Ok(LanguageStreamEvent::Terminal(StreamTerminal::Completed {
                    response: Box::new(step.response),
                }));
            }
        }))
    }
}

fn text_response(text: &str, input: u64, output: u64) -> LanguageResponse {
    LanguageResponse::completed(
        vec![ContentPart::Text {
            text: text.to_string(),
        }],
        LanguageCompletionReason::Stop,
        Usage::default()
            .with_input_tokens(Some(input))
            .with_output_tokens(Some(output))
            .with_total_tokens(Some(input + output)),
    )
    .unwrap()
}

fn tool_call_response(calls: Vec<ToolCall>) -> LanguageResponse {
    LanguageResponse::completed(
        calls.into_iter().map(ContentPart::ToolCall).collect(),
        LanguageCompletionReason::ToolCalls,
        Usage::default()
            .with_input_tokens(Some(10))
            .with_output_tokens(Some(5))
            .with_total_tokens(Some(15)),
    )
    .unwrap()
}

#[derive(Debug, Deserialize, Serialize, JsonSchema, PartialEq)]
struct CityArg {
    city: String,
}

fn local_call(id: &str, name: &str) -> ToolCall {
    ToolCall::new(id, name, json!({"city": "Tokyo"}), ExecutionOwner::Local).unwrap()
}

fn counting_tool(name: &str, executions: &Arc<AtomicUsize>) -> Tool {
    let executions = Arc::clone(executions);
    Tool::typed(name, "Record an execution", move |_: CityArg| {
        let executions = Arc::clone(&executions);
        async move {
            executions.fetch_add(1, Ordering::SeqCst);
            Ok::<_, std::convert::Infallible>("executed")
        }
    })
}

async fn run_text<O: Send + 'static>(
    call: GenerateTextCall<O>,
    streaming: bool,
) -> Result<GenerateTextResult<O>, Error> {
    if streaming {
        StreamTextCall { cfg: call.cfg }.await?.finish().await
    } else {
        call.await
    }
}

#[tokio::test]
async fn disabled_tools_reject_the_batch_in_generate_and_stream() {
    for streaming in [false, true] {
        for disable_all in [false, true] {
            let executions = Arc::new(AtomicUsize::new(0));
            let approvals = Arc::new(TestApprovals::new(false));
            let model = Arc::new(MockLanguageModel::new(
                "test",
                vec![
                    tool_call_response(vec![
                        local_call("first", "active_write"),
                        local_call("second", "inactive_write"),
                    ])
                    .into(),
                ],
            ));
            let error = run_text(
                generate_text(Arc::clone(&model))
                    .prompt("update entries")
                    .tool(counting_tool("active_write", &executions).needs_approval())
                    .tool(counting_tool("inactive_write", &executions))
                    .approval_decider(approvals.clone())
                    .max_steps(1)
                    .prepare_step(move |_| {
                        if disable_all {
                            PrepareStepResult::new().with_tool_choice(ToolChoice::None)
                        } else {
                            PrepareStepResult::new().with_active_tools(["active_write"])
                        }
                    }),
                streaming,
            )
            .await
            .expect_err("inactive local calls reject the entire batch");
            assert_eq!(error.kind(), ErrorKind::Tool);
            assert_eq!(executions.load(Ordering::SeqCst), 0);
            assert_eq!(approvals.calls.load(Ordering::SeqCst), 0);
            assert_eq!(
                model.recorded_requests()[0].tools.len(),
                usize::from(!disable_all)
            );
        }
    }
}

#[tokio::test]
async fn batch_validates_all_arguments_once_before_approval() {
    for streaming in [false, true] {
        for invalid in [false, true] {
            let approvals = Arc::new(TestApprovals::new(false));
            let validations = Arc::new(AtomicUsize::new(0));
            let executions = Arc::new(AtomicUsize::new(0));
            let write = Tool::dynamic_with_validator(
                "write",
                "Record an execution",
                json!({"type": "object"}),
                {
                    let approvals = Arc::clone(&approvals);
                    let validations = Arc::clone(&validations);
                    move |args| {
                        assert_eq!(approvals.calls.load(Ordering::SeqCst), 0);
                        validations.fetch_add(1, Ordering::SeqCst);
                        if args.get("city").is_some() {
                            Ok(())
                        } else {
                            Err(ToolArgumentError::new("city is required"))
                        }
                    }
                },
                {
                    let executions = Arc::clone(&executions);
                    move |_, _| {
                        let executions = Arc::clone(&executions);
                        async move {
                            executions.fetch_add(1, Ordering::SeqCst);
                            Ok(ToolOutput::text("written"))
                        }
                    }
                },
            )
            .needs_approval();
            let second_args = if invalid {
                json!({})
            } else {
                json!({"city": "Tokyo"})
            };
            let response = tool_call_response(vec![
                local_call("first", "write"),
                ToolCall::local("second", "write", second_args).unwrap(),
            ]);
            let result = run_text(
                generate_text(MockLanguageModel::new("test", vec![response.into()]))
                    .prompt("update entries")
                    .tool(write)
                    .approval_decider(approvals.clone())
                    .max_steps(1),
                streaming,
            )
            .await;

            assert_eq!(validations.load(Ordering::SeqCst), 2);
            if invalid {
                assert_eq!(result.unwrap_err().kind(), ErrorKind::Tool);
                assert_eq!(approvals.calls.load(Ordering::SeqCst), 0);
                assert_eq!(executions.load(Ordering::SeqCst), 0);
            } else {
                assert_eq!(result.unwrap().tool_results().len(), 2);
                assert_eq!(approvals.calls.load(Ordering::SeqCst), 2);
                assert_eq!(executions.load(Ordering::SeqCst), 2);
            }
        }
    }
}

#[tokio::test]
async fn duplicate_call_ids_prevent_dispatch_even_after_a_valid_write() {
    for streaming in [false, true] {
        let executions = Arc::new(AtomicUsize::new(0));
        let model = MockLanguageModel::new(
            "test",
            vec![
                tool_call_response(vec![
                    local_call("first", "write"),
                    local_call("duplicate", "write"),
                    local_call("duplicate", "write"),
                ])
                .into(),
            ],
        );
        let error = run_text(
            generate_text(model)
                .prompt("update entries")
                .tool(counting_tool("write", &executions))
                .max_steps(1),
            streaming,
        )
        .await
        .expect_err("duplicate local tool IDs are rejected");
        assert_eq!(error.kind(), ErrorKind::Tool);
        assert_eq!(executions.load(Ordering::SeqCst), 0);
    }
}

#[tokio::test]
async fn incomplete_responses_record_calls_without_dispatching_them() {
    for streaming in [false, true] {
        for reason in [
            LanguageIncompleteReason::MaxOutputTokens,
            LanguageIncompleteReason::ContentFilter,
        ] {
            let response = LanguageResponse::incomplete(
                vec![ContentPart::ToolCall(local_call("call", "write"))],
                reason.clone(),
                Usage::default(),
            )
            .unwrap();
            let model = MockLanguageModel::new("test", vec![response.into()]);
            let executions = Arc::new(AtomicUsize::new(0));
            let result = run_text(
                generate_text(model)
                    .prompt("update entries")
                    .tool(counting_tool("write", &executions))
                    .max_steps(1),
                streaming,
            )
            .await
            .unwrap();
            assert_eq!(
                result.finish_reason(),
                &LanguageTermination::Incomplete(reason)
            );
            assert_eq!(result.steps().len(), 1);
            assert_eq!(result.tool_calls().len(), 1);
            assert!(result.tool_results().is_empty());
            assert_eq!(executions.load(Ordering::SeqCst), 0);
        }
    }
}

#[tokio::test]
async fn refusal_is_not_repaired_or_decoded_as_json() {
    for streaming in [false, true] {
        for text in ["not json", "{}"] {
            let response = LanguageResponse::completed(
                vec![
                    ContentPart::Text { text: text.into() },
                    ContentPart::Refusal {
                        reason: Some("refused".into()),
                    },
                ],
                LanguageCompletionReason::Stop,
                Usage::default(),
            )
            .unwrap();
            let model = Arc::new(MockLanguageModel::new("test", vec![response.into()]));
            let error = run_text(
                generate_text(Arc::clone(&model))
                    .prompt("answer with JSON")
                    .output(Output::json().repair_once()),
                streaming,
            )
            .await
            .expect_err("refusal takes precedence over text");
            assert_eq!(error.kind(), ErrorKind::StructuredOutput);
            assert!(error.message().contains("refused"));
            assert_eq!(model.recorded_requests().len(), 1);
        }
    }
}

#[derive(Debug, Deserialize, Serialize, JsonSchema, PartialEq)]
struct WeatherSummary {
    city: String,
    temp_c: i32,
    #[serde(default)]
    note: Option<String>,
}

#[tokio::test]
async fn generate_text_combines_tools_and_structured_output_with_tool_free_repair() {
    let call_count = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&call_count);

    let weather_tool = Tool::typed(
        "get_weather",
        "Fetch weather for a city",
        move |args: CityArg| {
            let counter = Arc::clone(&counter);
            async move {
                counter.fetch_add(1, Ordering::SeqCst);
                Ok::<_, std::convert::Infallible>(json!({
                    "city": args.city,
                    "temp_c": 24
                }))
            }
        },
    )
    .read_only();

    let model = Arc::new(MockLanguageModel::new(
        "openai",
        vec![
            ScriptedStep {
                response: tool_call_response(vec![
                    ToolCall::new(
                        "c1",
                        "get_weather",
                        json!({"city": "Tokyo"}),
                        ExecutionOwner::Local,
                    )
                    .unwrap(),
                ]),
                chunks: vec![],
                usage: vec![],
            },
            ScriptedStep {
                response: text_response("not json at all", 12, 4),
                chunks: vec![],
                usage: vec![],
            },
            ScriptedStep {
                response: text_response(r#"{"city":"Tokyo","temp_c":24,"note":null}"#, 15, 8),
                chunks: vec![],
                usage: vec![],
            },
        ],
    ));

    let finishes = Arc::new(AtomicUsize::new(0));
    let result = generate_text(Arc::clone(&model))
        .system("You are a weather assistant.")
        .prompt("Summarize weather in Tokyo")
        .tool(weather_tool)
        .on_finish({
            let finishes = Arc::clone(&finishes);
            move |event| {
                assert_eq!(event.steps.len(), 3);
                assert_eq!(event.total_usage.total_tokens_opt(), Some(54));
                assert_eq!(event.text, r#"{"city":"Tokyo","temp_c":24,"note":null}"#);
                assert!(event.was_repaired);
                finishes.fetch_add(1, Ordering::Relaxed);
            }
        })
        .output(Output::object::<WeatherSummary>().repair_once())
        .await
        .expect("tool loop + repair succeeds");

    assert!(result.was_repaired());
    assert_eq!(
        result.output,
        WeatherSummary {
            city: "Tokyo".into(),
            temp_c: 24,
            note: None,
        }
    );
    assert_eq!(call_count.load(Ordering::SeqCst), 1);
    assert_eq!(finishes.load(Ordering::Relaxed), 1);

    let recorded = model.recorded_requests();
    assert_eq!(recorded.len(), 3);
    assert_eq!(recorded[0].tools.len(), 1);
    assert_eq!(recorded[2].tool_choice, None);
    assert!(model.options(2).tools_disabled());
    assert!(!model.options(1).tools_disabled());
    assert!(
        recorded[2].tools.is_empty(),
        "repair step must clear executable tools"
    );
    assert_eq!(result.total_usage.total_tokens, UsageValue::Known(54));
}

#[tokio::test]
async fn stream_array_yields_incremental_elements_and_finishes_strictly() {
    let model = Arc::new(MockLanguageModel::new(
        "openai",
        vec![ScriptedStep {
            response: text_response(
                r#"{"elements":[{"city":"Tokyo","temp_c":24,"note":null},{"city":"Osaka","temp_c":26,"note":"sunny"}]}"#,
                10,
                20,
            ),
            chunks: vec![
                r#"{"elements":[{"city":"Tok"#.into(),
                r#"yo","temp_c":24,"note":null},{"city":"Osa"#.into(),
                r#"ka","temp_c":26,"note":"sunny"}]}"#.into(),
            ],
            usage: Vec::new(),
        }],
    ));

    let mut stream = stream_text(Arc::clone(&model))
        .prompt("List two cities")
        .output(Output::array::<WeatherSummary>())
        .await
        .expect("stream establishes");

    let mut streamed_items = Vec::new();
    {
        let mut elements = Box::pin(stream.element_stream());
        while let Some(item) = elements.next().await {
            streamed_items.push(item.expect("valid element"));
        }
    }
    assert_eq!(streamed_items.len(), 2);
    assert_eq!(streamed_items[0].city, "Tokyo");
    assert_eq!(streamed_items[1].city, "Osaka");

    let final_res = stream.finish().await.expect("strict finish succeeds");
    assert_eq!(final_res.output, streamed_items);
}

#[tokio::test]
async fn generate_text_is_send_and_spawnable() {
    let model = MockLanguageModel::new(
        "anthropic",
        vec![ScriptedStep {
            response: text_response("hello rust", 3, 2),
            chunks: vec!["hello ".into(), "rust".into()],
            usage: Vec::new(),
        }],
    );
    let handle = tokio::spawn(generate_text(model).prompt("hi").send());
    let res = handle.await.unwrap().unwrap();
    assert_eq!(res.text(), "hello rust");
}

struct DefaultSuppressionModel(Arc<MockLanguageModel>);

impl Model for DefaultSuppressionModel {
    fn descriptor(&self) -> &ModelDescriptor {
        self.0.descriptor()
    }
}

#[async_trait]
impl LanguageModel for DefaultSuppressionModel {
    async fn generate(
        &self,
        request: LanguageRequest,
        options: CallOptions,
    ) -> Result<LanguageResponse, LanguageCallError> {
        self.0.generate(request, options).await
    }

    async fn stream(
        &self,
        request: LanguageRequest,
        options: CallOptions,
    ) -> Result<LanguageStream, Error> {
        self.0.stream(request, options).await
    }
}

#[tokio::test]
async fn final_step_options_require_support_from_the_selected_model() {
    for streaming in [false, true] {
        let unsupported = Arc::new(MockLanguageModel::new(
            "test",
            vec![text_response("unexpected call", 1, 1).into()],
        ));
        let options = CallOptions::default().with_tools_disabled(true);
        let direct = generate_text(DefaultSuppressionModel(Arc::clone(&unsupported)))
            .prompt("no tools")
            .call_options(options.clone());
        assert_eq!(
            run_text(direct, streaming).await.unwrap_err().kind(),
            ErrorKind::Unsupported
        );
        assert!(unsupported.recorded_requests().is_empty());

        let initial = Arc::new(MockLanguageModel::new("test", Vec::new()));
        let replacement = Arc::clone(&unsupported);
        let replaced = generate_text(Arc::clone(&initial))
            .prompt("no tools")
            .prepare_step(move |_| {
                PrepareStepResult::new()
                    .with_model(DefaultSuppressionModel(Arc::clone(&replacement)))
                    .with_call_options(options.clone())
            });
        assert_eq!(
            run_text(replaced, streaming).await.unwrap_err().kind(),
            ErrorKind::Unsupported
        );
        assert!(initial.recorded_requests().is_empty());
        assert!(unsupported.recorded_requests().is_empty());
    }
}

#[tokio::test]
async fn runtime_and_tool_loop_reject_unsupported_tool_suppression() {
    let model = Arc::new(MockLanguageModel::new(
        "test",
        vec![text_response("unexpected call", 1, 1).into()],
    ));
    let unsupported = Arc::new(DefaultSuppressionModel(Arc::clone(&model)));
    let options = CallOptions::default().with_tools_disabled(true);
    let request = LanguageRequest::new(vec![Message::user("no tools")]);
    let direct = crate::Runtime::default()
        .generate(
            unsupported.as_ref(),
            request.clone(),
            crate::StepOptions::default(),
            options.clone(),
        )
        .await
        .unwrap_err();
    assert_eq!(direct.kind(), ErrorKind::Unsupported);

    let loop_error = ToolLoop::new(unsupported, ToolSet::default())
        .stream(request, options)
        .await
        .unwrap_err();
    assert_eq!(loop_error.kind(), ErrorKind::Unsupported);
    assert!(model.recorded_requests().is_empty());
}

#[tokio::test]
async fn automatic_repair_requires_tool_suppression_support() {
    for streaming in [false, true] {
        let model = Arc::new(MockLanguageModel::new(
            "test",
            vec![text_response("invalid", 1, 1).into()],
        ));
        let unsupported = DefaultSuppressionModel(Arc::clone(&model));
        assert!(!unsupported.supports_tool_suppression());
        let error = run_text(
            generate_text(unsupported)
                .prompt("JSON please")
                .output(Output::json().repair_once()),
            streaming,
        )
        .await
        .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Unsupported);
        assert_eq!(model.recorded_requests().len(), 1);
    }
}

#[tokio::test]
async fn prepare_step_rejects_opaque_history_from_another_replay_domain() {
    for streaming in [false, true] {
        let model_in_domain = |domain| {
            let mut model = MockLanguageModel::new("test", Vec::new());
            model.descriptor = model
                .descriptor
                .with_protocol(ProtocolId::new("test.protocol").unwrap())
                .with_replay_domain(ReplayDomain::custom(ReplayDomainId::new(domain).unwrap()));
            model
        };
        let mut first = model_in_domain("domain-a");
        let provenance = ProviderProvenance::from_scope(
            first.descriptor.scope(),
            first.descriptor.model().clone(),
        )
        .unwrap();
        let native =
            OpaqueProviderItem::new(provenance, "reasoning.encrypted", json!({"id": "opaque"}))
                .unwrap();
        first.steps.get_mut().unwrap().push_back(
            LanguageResponse::completed(
                vec![
                    ContentPart::ProviderOpaque(native),
                    ContentPart::ToolCall(local_call("lookup", "lookup")),
                ],
                LanguageCompletionReason::ToolCalls,
                Usage::default(),
            )
            .unwrap()
            .into(),
        );
        let first = Arc::new(first);
        let mut next = model_in_domain("domain-b");
        next.steps
            .get_mut()
            .unwrap()
            .push_back(text_response("unexpected call", 1, 1).into());
        let next = Arc::new(next);
        let replacement = Arc::clone(&next);

        let error = run_text(
            generate_text(Arc::clone(&first))
                .prompt("look up a value")
                .tool(counting_tool("lookup", &Arc::new(AtomicUsize::new(0))))
                .prepare_step(move |step| {
                    if step.step_index == 1 {
                        PrepareStepResult::new().with_model(Arc::clone(&replacement))
                    } else {
                        PrepareStepResult::new()
                    }
                }),
            streaming,
        )
        .await
        .unwrap_err();

        let projection = error
            .sensitive_source()
            .unwrap()
            .expose()
            .downcast_ref::<crate::HistoryProjectionError>()
            .unwrap();
        assert_eq!(projection.policy(), crate::ProjectionPolicy::Strict);
        assert_eq!(projection.scope(), crate::ProjectionScope::PortableOnly);
        assert_eq!(
            projection.losses()[0].reason,
            crate::ProjectionLossReason::ForeignProviderOpaque
        );
        assert_eq!(first.recorded_requests().len(), 1);
        assert!(next.recorded_requests().is_empty());
    }
}

#[tokio::test]
async fn repair_uses_the_submitted_final_step_history_and_model() {
    const SENTINEL: &str = "private message discarded before the final step";
    for streaming in [false, true] {
        let first = Arc::new(MockLanguageModel::new(
            "openai",
            vec![tool_call_response(vec![local_call("c1", "write")]).into()],
        ));
        let final_model = Arc::new(MockLanguageModel::new(
            "google",
            vec![
                text_response("invalid final JSON", 3, 2).into(),
                text_response(r#"{"repaired":true}"#, 4, 2).into(),
            ],
        ));
        let replacement = Arc::clone(&final_model);
        let deadline = Instant::now() + Duration::from_secs(5);
        let finished_steps = Arc::new(Mutex::new(Vec::new()));
        let result = run_text(
            generate_text(Arc::clone(&first))
                .system("Original instructions")
                .prompt(SENTINEL)
                .tool(counting_tool("write", &Arc::new(AtomicUsize::new(0))))
                .call_options(CallOptions::default().with_deadline(deadline))
                .prepare_step(move |context| {
                    if context.step_index == 1 {
                        PrepareStepResult::new()
                            .with_model(Arc::clone(&replacement))
                            .with_messages(vec![Message::user("redacted input")])
                            .with_system("Replacement instructions")
                    } else {
                        PrepareStepResult::new()
                    }
                })
                .on_step_finish({
                    let finished_steps = finished_steps.clone();
                    move |record| finished_steps.lock().unwrap().push(record.clone())
                })
                .output(Output::json().repair_once()),
            streaming,
        )
        .await
        .unwrap();
        assert!(result.was_repaired());
        assert_eq!(*finished_steps.lock().unwrap(), result.steps());
        assert_eq!(first.recorded_requests().len(), 1);
        let requests = final_model.recorded_requests();
        assert_eq!(requests.len(), 2);
        assert_eq!(requests[1].messages.len(), requests[0].messages.len() + 2);
        assert_eq!(requests[1].messages[..2], requests[0].messages);
        assert_eq!(
            requests[1].messages[0],
            Message::system("Replacement instructions")
        );
        assert_eq!(
            requests[1].messages[2],
            Message::text(MessageRole::Assistant, "invalid final JSON")
        );
        assert_eq!(requests[1].messages[3], Message::user(REPAIR_INSTRUCTION));
        assert!(
            !serde_json::to_string(&requests[1])
                .unwrap()
                .contains(SENTINEL)
        );
        assert!(final_model.options(1).tools_disabled());
        assert_eq!(final_model.options(1).deadline(), Some(deadline));
    }
}

#[tokio::test]
async fn json_output_rejects_non_objects_and_can_repair_them() {
    for streaming in [false, true] {
        for invalid in ["42", "[1]"] {
            let model = MockLanguageModel::new("test", vec![text_response(invalid, 1, 1).into()]);
            let error = run_text(
                generate_text(model)
                    .prompt("JSON please")
                    .output(Output::json()),
                streaming,
            )
            .await
            .unwrap_err();
            assert_eq!(error.kind(), ErrorKind::StructuredOutput);

            let model = MockLanguageModel::new(
                "test",
                vec![
                    text_response(invalid, 1, 1).into(),
                    text_response(r#"{"value":42}"#, 1, 1).into(),
                ],
            );
            let result = run_text(
                generate_text(model)
                    .prompt("JSON please")
                    .output(Output::json().repair_once()),
                streaming,
            )
            .await
            .unwrap();
            assert_eq!(result.output(), &json!({"value": 42}));
            assert!(result.was_repaired());
        }
    }
}

#[tokio::test]
async fn sequential_writes_are_barriers_for_later_parallel_reads() {
    for streaming in [false, true] {
        let written = Arc::new(AtomicBool::new(false));
        let write = Tool::typed("write", "Record a write", {
            let written = Arc::clone(&written);
            move |_: CityArg| {
                let written = Arc::clone(&written);
                async move {
                    tokio::task::yield_now().await;
                    written.store(true, Ordering::SeqCst);
                    Ok::<_, String>("written")
                }
            }
        });
        let read = Tool::typed("read", "Read committed value", move |_: CityArg| {
            let written = Arc::clone(&written);
            async move { Ok::<_, String>(written.load(Ordering::SeqCst)) }
        })
        .read_only();
        let model = MockLanguageModel::new(
            "test",
            vec![
                tool_call_response(vec![
                    local_call("first", "write"),
                    local_call("second", "read"),
                ])
                .into(),
            ],
        );
        let result = run_text(
            generate_text(model)
                .prompt("write then read")
                .tool(write)
                .tool(read)
                .max_steps(1),
            streaming,
        )
        .await
        .unwrap();
        assert_eq!(
            result.tool_results()[1].outcome,
            ToolOutcome::Success { value: json!(true) }
        );
    }
}

#[tokio::test]
async fn parallel_dispatch_respects_the_binding_limit() {
    for streaming in [false, true] {
        let active = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let read = Tool::typed("read", "Read a value", {
            let peak = Arc::clone(&peak);
            move |_: CityArg| {
                let active = Arc::clone(&active);
                let peak = Arc::clone(&peak);
                async move {
                    let count = active.fetch_add(1, Ordering::SeqCst) + 1;
                    peak.fetch_max(count, Ordering::SeqCst);
                    tokio::task::yield_now().await;
                    active.fetch_sub(1, Ordering::SeqCst);
                    Ok::<_, String>("read")
                }
            }
        })
        .read_only()
        .parallel_safe_limit(NonZeroUsize::new(1).unwrap());
        let model = MockLanguageModel::new(
            "test",
            vec![
                tool_call_response(vec![
                    local_call("one", "read"),
                    local_call("two", "read"),
                    local_call("three", "read"),
                ])
                .into(),
            ],
        );
        let result = run_text(
            generate_text(model)
                .prompt("read three entries")
                .tool(read)
                .max_steps(1),
            streaming,
        )
        .await
        .unwrap();
        assert_eq!(result.tool_results().len(), 3);
        assert_eq!(peak.load(Ordering::SeqCst), 1);
    }
}

struct TestApprovals {
    fingerprint: ApprovalPolicyFingerprint,
    calls: AtomicUsize,
    hang: bool,
    entered: Notify,
}

impl TestApprovals {
    fn new(hang: bool) -> Self {
        Self {
            fingerprint: ApprovalPolicyFingerprint::new("sdk-test-approval.v1").unwrap(),
            calls: AtomicUsize::new(0),
            hang,
            entered: Notify::new(),
        }
    }
}

impl ApprovalDecider for TestApprovals {
    fn decide<'a>(&'a self, _: &'a ApprovalRequest) -> ApprovalDecisionFuture<'a> {
        Box::pin(async {
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.entered.notify_one();
            if self.hang {
                pending().await
            } else {
                Ok(ApprovalDecision::Approve)
            }
        })
    }

    fn fingerprint(&self) -> &ApprovalPolicyFingerprint {
        &self.fingerprint
    }
}

async fn watchdog<F: Future>(operation: F) -> F::Output {
    tokio::time::timeout(Duration::from_secs(5), operation)
        .await
        .expect("operation must settle")
}

#[tokio::test]
async fn parent_deadline_aborts_a_hung_tool_with_replacement_call_options() {
    for streaming in [false, true] {
        let entered = Arc::new(AtomicBool::new(false));
        let hung = Tool::typed("hang", "Wait indefinitely", {
            let entered = Arc::clone(&entered);
            move |_: CityArg| {
                let entered = Arc::clone(&entered);
                async move {
                    entered.store(true, Ordering::SeqCst);
                    pending::<Result<String, String>>().await
                }
            }
        });
        let fingerprint = hung.as_binding().unwrap().identity().fingerprint.clone();
        let model = Arc::new(MockLanguageModel::new(
            "test",
            vec![tool_call_response(vec![local_call("call", "hang")]).into()],
        ));
        let parent = Instant::now() + Duration::from_millis(150);
        let error = watchdog(run_text(
            generate_text(Arc::clone(&model))
                .prompt("wait")
                .tool(hung)
                .call_options(CallOptions::default().with_deadline(parent))
                .prepare_step(|_| {
                    PrepareStepResult::new().with_call_options(
                        CallOptions::default()
                            .with_timeout(Duration::from_secs(30))
                            .unwrap(),
                    )
                }),
            streaming,
        ))
        .await
        .unwrap_err();
        assert_indeterminate_effect(
            &error,
            "call",
            &fingerprint,
            "tool execution timed out after dispatch",
        );
        assert!(entered.load(Ordering::SeqCst));
        assert_eq!(model.options(0).deadline(), Some(parent));
        assert_eq!(model.options(0).timeout(), None);
    }
}

#[tokio::test]
async fn cancellation_after_entering_a_tool_handler_preserves_effect_certainty() {
    for streaming in [false, true] {
        for read_only in [false, true] {
            let entered = Arc::new(Notify::new());
            let tool = Tool::typed("hang", "Wait indefinitely", {
                let entered = Arc::clone(&entered);
                move |_: CityArg| {
                    let entered = Arc::clone(&entered);
                    async move {
                        entered.notify_one();
                        pending::<Result<String, String>>().await
                    }
                }
            });
            let tool = if read_only { tool.read_only() } else { tool };
            let fingerprint = tool.as_binding().unwrap().identity().fingerprint.clone();
            let model = MockLanguageModel::new(
                "test",
                vec![tool_call_response(vec![local_call("call", "hang")]).into()],
            );
            let parent = Cancellation::new();
            let call = generate_text(model)
                .prompt("wait")
                .tool(tool)
                .cancellation(parent.clone());
            let task = tokio::spawn(async move {
                if streaming {
                    let mut stream = StreamTextCall { cfg: call.cfg }.await.unwrap();
                    let observed = {
                        let mut parts = Box::pin(stream.full_stream());
                        loop {
                            if let StreamPart::Error(error) = parts.next().await.unwrap() {
                                break error;
                            }
                        }
                    };
                    let finished = stream.finish().await.unwrap_err();
                    vec![observed, finished]
                } else {
                    vec![call.await.unwrap_err()]
                }
            });
            watchdog(entered.notified()).await;
            parent.cancel();

            for error in watchdog(task).await.unwrap() {
                if read_only {
                    assert_eq!(error.kind(), ErrorKind::Cancelled);
                    assert!(IndeterminateEffect::from_error(&error).is_none());
                } else {
                    assert_indeterminate_effect(
                        &error,
                        "call",
                        &fingerprint,
                        "tool execution was cancelled after dispatch",
                    );
                }
            }
        }
    }
}

fn assert_indeterminate_effect(error: &Error, call_id: &str, fingerprint: &str, reason: &str) {
    assert_eq!(error.kind(), ErrorKind::Tool);
    let effect = IndeterminateEffect::from_error(error).unwrap();
    assert_eq!(effect.call_id, call_id);
    assert_eq!(effect.binding_fingerprint, fingerprint);
    assert_eq!(effect.reason, reason);
}

#[tokio::test]
async fn interrupting_an_authorized_tool_before_dispatch_has_no_indeterminate_effect() {
    for cancelled in [false, true] {
        let executions = Arc::new(AtomicUsize::new(0));
        let tool = counting_tool("write", &executions)
            .try_into_binding()
            .unwrap();
        let tools = ToolSet::from_bindings([tool]).unwrap();
        let permit = tools
            .resolve(local_call("call", "write"))
            .unwrap()
            .into_validated()
            .unwrap()
            .authorize_not_required()
            .unwrap();
        let options = CallOptions::default();
        let (options, expected) = if cancelled {
            options.cancellation().cancel();
            (options, ErrorKind::Cancelled)
        } else {
            (options.with_deadline(Instant::now()), ErrorKind::Timeout)
        };
        let error = dispatch_authorized(
            &StepControl::new(&options, None).unwrap(),
            None,
            permit,
            false,
            &Delegation::root(1, 0),
        )
        .await
        .unwrap_err();
        assert_eq!(error.kind(), expected);
        assert!(IndeterminateEffect::from_error(&error).is_none());
        assert_eq!(executions.load(Ordering::SeqCst), 0);
    }
}

#[tokio::test]
async fn timeout_and_parent_cancellation_abort_hung_approval() {
    for streaming in [false, true] {
        for cancel in [false, true] {
            let approvals = Arc::new(TestApprovals::new(true));
            let executions = Arc::new(AtomicUsize::new(0));
            let model = Arc::new(MockLanguageModel::new(
                "test",
                vec![tool_call_response(vec![local_call("call", "write")]).into()],
            ));
            let parent = Cancellation::new();
            let timeout = if cancel {
                Duration::from_secs(30)
            } else {
                Duration::from_millis(150)
            };
            let call = generate_text(Arc::clone(&model))
                .prompt("write")
                .tool(counting_tool("write", &executions).needs_approval())
                .approval_decider(approvals.clone())
                .cancellation(parent.clone())
                .timeout(timeout)
                .prepare_step(|_| {
                    PrepareStepResult::new().with_call_options(CallOptions::default())
                });
            let task = tokio::spawn(run_text(call, streaming));
            watchdog(approvals.entered.notified()).await;
            if cancel {
                parent.cancel();
            }
            let error = watchdog(task).await.unwrap().unwrap_err();
            assert_eq!(
                error.kind(),
                if cancel {
                    ErrorKind::Cancelled
                } else {
                    ErrorKind::Timeout
                }
            );
            assert_eq!(approvals.calls.load(Ordering::SeqCst), 1);
            assert_eq!(executions.load(Ordering::SeqCst), 0);
            assert!(model.options(0).cancellation().is_cancelled());
            assert!(error.sensitive_source().is_none());
        }
    }
}

struct UnserializableToolOutput;

impl Serialize for UnserializableToolOutput {
    fn serialize<S>(&self, _: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        Err(serde::ser::Error::custom("SECRET_SERIALIZE_DETAIL"))
    }
}

#[tokio::test]
async fn typed_tool_serialization_failure_is_sanitized_in_model_history() {
    let tool = Tool::typed_with_context(
        "read",
        "Read an entry",
        |_: CityArg, _: crate::ToolContext| async {
            Ok::<_, std::convert::Infallible>(UnserializableToolOutput)
        },
    )
    .read_only();
    let model = Arc::new(MockLanguageModel::new(
        "test",
        vec![
            tool_call_response(vec![local_call("call", "read")]).into(),
            text_response("done", 1, 1).into(),
        ],
    ));
    let tools = ToolSet::from_bindings([tool.try_into_binding().unwrap()]).unwrap();
    let terminal = ToolLoop::new(model.clone(), tools)
        .with_outcome_policy(
            ToolOutcomePolicy::default().with_execution_failed(ToolOutcomeAction::Continue),
        )
        .run(
            LanguageRequest::new(vec![Message::user("read an entry")]),
            CallOptions::default(),
        )
        .await
        .unwrap();
    assert!(matches!(terminal, crate::RunTerminal::Completed { .. }));
    let history = serde_json::to_string(&model.recorded_requests()[1].messages).unwrap();
    assert!(history.contains("tool output serialization failed"));
    assert!(!history.contains("SECRET_SERIALIZE_DETAIL"));
}

#[tokio::test]
async fn typed_tool_serialization_error_retains_only_explicit_sensitive_detail() {
    let tool = Tool::typed("write", "Write an entry", |_: CityArg| async {
        Ok::<_, std::convert::Infallible>(UnserializableToolOutput)
    });
    let fingerprint = tool.as_binding().unwrap().identity().fingerprint.clone();
    let model = MockLanguageModel::new(
        "test",
        vec![tool_call_response(vec![local_call("call", "write")]).into()],
    );
    let error = generate_text(model)
        .prompt("write an entry")
        .tool(tool)
        .await
        .unwrap_err();
    assert_indeterminate_effect(
        &error,
        "call",
        &fingerprint,
        "tool effect is indeterminate after executor failure",
    );
    let source = error
        .sensitive_source()
        .unwrap()
        .expose()
        .source()
        .unwrap()
        .downcast_ref::<crate::tool::ToolExecutionError>()
        .unwrap();
    assert_eq!(source.effect_certainty(), EffectCertainty::Indeterminate);
    assert_eq!(source.to_string(), "tool output serialization failed");
    assert!(!format!("{source:?}").contains("SECRET_SERIALIZE_DETAIL"));
    let crate::tool::ToolExecutionError::OutputSerializationFailed(source) = source else {
        panic!("expected a typed serialization failure");
    };
    assert_eq!(source.expose().to_string(), "SECRET_SERIALIZE_DETAIL");
}

#[tokio::test]
async fn typed_tool_errors_are_private_unless_the_handler_returns_a_public_hint() {
    const SECRET: &str = "postgres://secret:pass@db/internal";
    const HINT: &str = "city must be non-empty";
    for streaming in [false, true] {
        let private = Tool::typed("private", "Read an entry", |_: CityArg| async {
            Err::<String, _>(SECRET)
        });
        let explicit = Tool::typed("explicit", "Read a city", |_: CityArg| async {
            Ok::<_, String>(ToolOutput::recoverable_error(HINT))
        });
        let model = Arc::new(MockLanguageModel::new(
            "test",
            vec![
                tool_call_response(vec![
                    local_call("first", "private"),
                    local_call("second", "explicit"),
                ])
                .into(),
                text_response("done", 1, 1).into(),
            ],
        ));
        run_text(
            generate_text(Arc::clone(&model))
                .prompt("read entries")
                .tool(private)
                .tool(explicit),
            streaming,
        )
        .await
        .unwrap();
        let history = serde_json::to_string(&model.recorded_requests()[1].messages).unwrap();
        assert!(!history.contains(SECRET));
        assert!(history.contains("tool execution failed"));
        assert!(history.contains(HINT));
    }
}

#[test]
fn generated_result_and_stream_part_debug_redact_cached_output() {
    const SECRET: &str = "sensitive reasoning, prompt and model output";
    let result = GenerateTextResult {
        text: SECRET.into(),
        output: json!({"answer": SECRET}),
        reasoning: Some(SECRET.into()),
        steps: Vec::new(),
        response: text_response(SECRET, 1, 1),
        messages: vec![Message::user(SECRET)],
        total_usage: Usage::default(),
        finish_reason: LanguageTermination::Completed(LanguageCompletionReason::Other(
            SECRET.into(),
        )),
        was_repaired: false,
    };
    assert!(!format!("{result:?}").contains(SECRET));
    let event = FinishEvent {
        text: result.text(),
        reasoning: result.reasoning(),
        steps: result.steps(),
        total_usage: result.total_usage(),
        finish_reason: result.finish_reason(),
        was_repaired: result.was_repaired(),
    };
    assert!(!format!("{event:?}").contains(SECRET));

    let step = StepRecord::new(
        0,
        ModelTarget::new(
            ProviderId::new("test").unwrap(),
            ModelId::new("test-model").unwrap(),
        ),
        text_response(SECRET, 1, 1),
        Vec::new(),
    );
    let parts = [
        StreamPart::TextDelta {
            id: SECRET.into(),
            delta: SECRET.into(),
        },
        StreamPart::ReasoningDelta {
            id: SECRET.into(),
            delta: SECRET.into(),
        },
        StreamPart::ToolInputDelta {
            id: SECRET.into(),
            delta: SECRET.into(),
        },
        StreamPart::Refusal {
            reason: Some(SECRET.into()),
        },
        StreamPart::ToolResult(ToolResult {
            call_id: SECRET.into(),
            name: SECRET.into(),
            outcome: ToolOutcome::Success {
                value: json!(SECRET),
            },
        }),
        StreamPart::StepFinish {
            step_index: 0,
            record: Box::new(step),
        },
        StreamPart::Error(Error::new(ErrorKind::Provider, SECRET)),
    ];
    for part in parts {
        assert!(!format!("{part:?}").contains(SECRET));
    }
}

struct StreamFixture {
    descriptor: ModelDescriptor,
    source: Mutex<Option<LanguageStream>>,
}

impl StreamFixture {
    fn new(source: LanguageStream) -> Self {
        Self {
            descriptor: ModelDescriptor::new(
                ProviderId::new("test").unwrap(),
                ModelId::new("mock").unwrap(),
                ModelFamily::Language,
            ),
            source: Mutex::new(Some(source)),
        }
    }
}

impl Model for StreamFixture {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }
}

#[async_trait]
impl LanguageModel for StreamFixture {
    async fn generate(
        &self,
        _: LanguageRequest,
        _: CallOptions,
    ) -> Result<LanguageResponse, LanguageCallError> {
        panic!("fixture supports streaming only")
    }

    async fn stream(&self, _: LanguageRequest, _: CallOptions) -> Result<LanguageStream, Error> {
        Ok(self
            .source
            .lock()
            .unwrap()
            .take()
            .expect("one scripted stream"))
    }
}

struct PendingHandshake {
    descriptor: ModelDescriptor,
    cancellation: Mutex<Option<Cancellation>>,
}

impl PendingHandshake {
    async fn wait<T>(&self, options: CallOptions) -> T {
        *self.cancellation.lock().unwrap() = Some(options.cancellation().clone());
        pending().await
    }
}

impl Model for PendingHandshake {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }
}

#[async_trait]
impl LanguageModel for PendingHandshake {
    async fn generate(
        &self,
        _: LanguageRequest,
        options: CallOptions,
    ) -> Result<LanguageResponse, LanguageCallError> {
        self.wait(options).await
    }

    async fn stream(
        &self,
        _: LanguageRequest,
        options: CallOptions,
    ) -> Result<LanguageStream, Error> {
        self.wait(options).await
    }
}

#[tokio::test]
async fn dropping_a_pending_model_handshake_cancels_the_child() {
    for streaming in [false, true] {
        let model = Arc::new(PendingHandshake {
            descriptor: MockLanguageModel::new("test", Vec::new()).descriptor,
            cancellation: Mutex::new(None),
        });
        let parent = Cancellation::new();
        let mut call = Box::pin(async {
            if streaming {
                stream_text(Arc::clone(&model))
                    .prompt("wait")
                    .cancellation(parent.clone())
                    .await
                    .unwrap();
            } else {
                generate_text(Arc::clone(&model))
                    .prompt("wait")
                    .cancellation(parent.clone())
                    .await
                    .unwrap();
            }
        });
        assert!(futures::poll!(call.as_mut()).is_pending());
        let child = model.cancellation.lock().unwrap().clone().unwrap();
        assert!(!child.is_cancelled());
        drop(call);
        assert!(child.is_cancelled());
        assert!(!parent.is_cancelled());
    }
}

struct DropMarker(Arc<AtomicBool>);

impl Drop for DropMarker {
    fn drop(&mut self) {
        self.0.store(true, Ordering::SeqCst);
    }
}

#[tokio::test]
async fn stream_failure_releases_the_provider_and_survives_full_stream_consumption() {
    #[derive(Debug, thiserror::Error)]
    #[error("private provider failure")]
    struct ProviderFailure(#[source] std::io::Error);

    let dropped = Arc::new(AtomicBool::new(false));
    let marker = DropMarker(Arc::clone(&dropped));
    let context = ErrorContext {
        provider: Some(ProviderId::new("test").unwrap()),
        ..ErrorContext::default()
    };
    let detail = ErrorDetail::PartialResult {
        resource: ResourceKind::EmbeddingInputs,
        expected: 2,
        actual: 1,
    };
    let diagnostics = ResponseDiagnostics::default()
        .with_status(503)
        .with_request_id(PublicDiagnosticText::new("provider-request").unwrap());
    let partial = PartialLanguageOutput::new(
        vec![PartialLanguageOutputPart::Text {
            text: "partial answer".into(),
        }],
        Usage::default().with_output_tokens(2),
    )
    .unwrap();
    let error = Error::new(ErrorKind::Unavailable, "provider unavailable")
        .with_context(context.clone())
        .with_detail(detail.clone())
        .with_diagnostics(diagnostics.clone())
        .with_sensitive_response(siumai_core::SensitiveResponse::new(
            BTreeMap::new(),
            b"private response".to_vec(),
        ))
        .with_source(ProviderFailure(std::io::Error::other(
            "private nested cause",
        )));
    let provider_partial = partial.clone();
    let source = established_stream(Cancellation::new(), |_| {
        stream! {
            let _marker = marker;
            yield Ok(LanguageStreamEvent::TextDelta { id: "text".into(), delta: "partial answer".into() });
            yield Ok(LanguageStreamEvent::Terminal(StreamTerminal::Failed { error, partial: Some(provider_partial) }));
        }
    });
    let errors_observed = Arc::new(AtomicUsize::new(0));
    let mut stream = stream_text(StreamFixture::new(source))
        .prompt("hello")
        .on_chunk({
            let errors_observed = Arc::clone(&errors_observed);
            move |part| {
                if matches!(part, StreamPart::Error(_)) {
                    errors_observed.fetch_add(1, Ordering::Relaxed);
                }
            }
        })
        .on_finish(|_| panic!("a failed stream must not call on_finish"))
        .await
        .unwrap();
    let observed_error = {
        let mut events = Box::pin(stream.full_stream());
        loop {
            if let StreamPart::Error(error) = events.next().await.expect("terminal failure") {
                assert!(dropped.load(Ordering::SeqCst));
                break error;
            }
        }
    };
    let finish_error = stream.finish().await.unwrap_err();
    assert_eq!(errors_observed.load(Ordering::Relaxed), 1);
    for error in [observed_error, finish_error] {
        assert_eq!(error.kind(), ErrorKind::Unavailable);
        assert_eq!(error.message(), "provider unavailable");
        assert_eq!(error.context(), &context);
        assert_eq!(error.detail(), Some(&detail));
        assert_eq!(error.diagnostics(), Some(&diagnostics));
        assert_eq!(error.partial(), Some(&partial));
        assert!(std::error::Error::source(&error).is_some());
        let source = error.sensitive_source().unwrap().expose();
        let original = source
            .source()
            .and_then(|source| source.downcast_ref::<Error>())
            .unwrap_or(&error);
        let cause = original.sensitive_source().unwrap().expose();
        assert!(cause.is::<ProviderFailure>());
        assert_eq!(cause.source().unwrap().to_string(), "private nested cause");
        assert_eq!(
            original.sensitive_response().unwrap().expose().1,
            b"private response"
        );
    }
}

#[derive(Deserialize)]
struct OversizedSchema<const DEEP: bool>;

impl<const DEEP: bool> JsonSchema for OversizedSchema<DEEP> {
    fn schema_name() -> std::borrow::Cow<'static, str> {
        "Oversized".into()
    }

    fn json_schema(_: &mut schemars::SchemaGenerator) -> schemars::Schema {
        let example = if DEEP {
            (0..20_000).fold(Value::Null, |nested, _| Value::Array(vec![nested]))
        } else {
            Value::Array(vec![Value::Null; 17_000])
        };
        // If compilation gets there first, the invalid type reports a different error.
        schemars::Schema::try_from(Value::Object(serde_json::Map::from_iter([
            ("type".to_owned(), Value::Bool(false)),
            ("example".to_owned(), example),
        ])))
        .unwrap()
    }
}

#[tokio::test]
async fn oversized_output_schemas_fail_the_deferred_budget_check_before_compilation() {
    async fn rejects<T: Send + 'static>(
        output: OutputMode<T>,
        expected: crate::SchemaDialectError,
    ) {
        assert!(
            output.config_error.is_some(),
            "construction must record the budget failure"
        );
        assert!(output.validator.is_none());
        let model = Arc::new(MockLanguageModel::new("test", Vec::new()));
        let error = generate_text(Arc::clone(&model))
            .prompt("structured output")
            .output(output)
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::InvalidInput);
        assert_eq!(
            error.sensitive_source().unwrap().expose().to_string(),
            expected.to_string()
        );
        assert!(model.recorded_requests().is_empty());
    }

    use crate::SchemaDialectError::{MaxDepthExceeded, MaxNodesExceeded};
    rejects(Output::object::<OversizedSchema<true>>(), MaxDepthExceeded).await;
    rejects(Output::object::<OversizedSchema<false>>(), MaxNodesExceeded).await;
    rejects(Output::array::<OversizedSchema<true>>(), MaxDepthExceeded).await;
    rejects(
        Output::choice((0..17_000).map(|index| index.to_string())),
        MaxNodesExceeded,
    )
    .await;
}

#[tokio::test]
async fn parent_cancellation_keeps_partial_output_when_the_model_ignores_the_token() {
    let cancellation = Cancellation::new();
    let source = established_stream(Cancellation::new(), |_| {
        stream! {
            yield Ok(LanguageStreamEvent::TextDelta { id: "text".into(), delta: "partial answer".into() });
            pending::<()>().await;
        }
    });
    let mut stream = stream_text(StreamFixture::new(source))
        .prompt("hello")
        .cancellation(cancellation.clone())
        .prepare_step(|_| PrepareStepResult::new().with_call_options(CallOptions::default()))
        .await
        .unwrap();
    {
        let mut text = Box::pin(stream.text_stream());
        assert_eq!(text.next().await.unwrap().unwrap(), "partial answer");
        cancellation.cancel();
        let error = watchdog(text.next()).await.unwrap().unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Cancelled);
    }
    let error = stream.finish().await.unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Cancelled);
    assert!(matches!(
        error.partial().unwrap().content(),
        [PartialLanguageOutputPart::Text { text }] if text == "partial answer"
    ));
}

#[tokio::test]
async fn full_stream_preserves_refusal_deferred_and_opaque_events() {
    let scope = ProviderScope::new(ProviderId::new("openai").unwrap())
        .with_protocol(ProtocolId::new("openai-responses").unwrap())
        .with_replay_domain(ReplayDomain::official(
            ReplayDomainId::new("openai-public").unwrap(),
        ));
    let provenance = ProviderProvenance::from_scope(&scope, ModelId::new("mock").unwrap()).unwrap();
    let deferred = OpaqueProviderItem::new(
        provenance.clone(),
        "tool.pending",
        json!({"payload": "private deferred state"}),
    )
    .unwrap();
    let opaque = OpaqueProviderItem::new(
        provenance,
        "reasoning.encrypted",
        json!({"payload": "private opaque state"}),
    )
    .unwrap();
    let events = vec![
        LanguageStreamEvent::Refusal {
            reason: Some("refusal text".into()),
        },
        LanguageStreamEvent::ProviderDeferred {
            id: "deferred-id".into(),
            state: deferred.clone(),
        },
        LanguageStreamEvent::ProviderOpaque(opaque.clone()),
        LanguageStreamEvent::Terminal(StreamTerminal::Completed {
            response: Box::new(text_response("done", 1, 1)),
        }),
    ];
    let source = established_stream(Cancellation::new(), |_| {
        futures::stream::iter(events.into_iter().map(Ok))
    });
    let mut stream = stream_text(StreamFixture::new(source))
        .prompt("hello")
        .await
        .unwrap();
    let parts = stream.full_stream().collect::<Vec<_>>().await;
    assert!(matches!(parts.as_slice(), [
        StreamPart::StepStart { .. }, StreamPart::Refusal { reason: Some(reason) },
        StreamPart::ProviderDeferred { id, state }, StreamPart::ProviderOpaque(item), StreamPart::StepFinish { .. },
    ] if reason == "refusal text" && id == "deferred-id" && state == &deferred && item == &opaque));
    let debug = format!("{parts:?}");
    for sensitive in [
        "refusal text",
        "deferred-id",
        "private deferred state",
        "private opaque state",
    ] {
        assert!(!debug.contains(sensitive));
    }
    stream.finish().await.unwrap();
}

#[derive(Debug, Deserialize, JsonSchema, PartialEq, Eq)]
struct DefaultedItem {
    id: u32,
    #[serde(default)]
    name: String,
}

fn array_step(provider: &str, tool_call: bool) -> ScriptedStep {
    let json = if provider == "openai" {
        r#"{"elements":[{"id":1,"name":null},{"id":2,"name":"name"}]}"#
    } else {
        r#"[{"id":1},{"id":2,"name":"name"}]"#
    };
    let mut parts = vec![ContentPart::Text { text: json.into() }];
    let reason = if tool_call {
        parts.push(ContentPart::ToolCall(local_call("lookup", "lookup")));
        LanguageCompletionReason::ToolCalls
    } else {
        LanguageCompletionReason::Stop
    };
    ScriptedStep {
        response: LanguageResponse::completed(parts, reason, Usage::default()).unwrap(),
        chunks: json.chars().map(String::from).collect(),
        usage: Vec::new(),
    }
}

async fn switching_array_stream(first: &str, second: &str) -> StreamText<Vec<DefaultedItem>> {
    let next = Arc::new(MockLanguageModel::new(
        second,
        vec![array_step(second, false)],
    ));
    stream_text(MockLanguageModel::new(first, vec![array_step(first, true)]))
        .prompt("list items")
        .tool(counting_tool("lookup", &Arc::new(AtomicUsize::new(0))))
        .prepare_step(move |ctx| {
            if ctx.step_index == 1 {
                PrepareStepResult::new().with_model(Arc::clone(&next))
            } else {
                PrepareStepResult::new()
            }
        })
        .output(Output::array::<DefaultedItem>())
        .await
        .unwrap()
}

#[tokio::test]
async fn stream_elements_use_the_new_wire_dialect_in_both_switch_directions() {
    for (first, second) in [("openai", "gemini"), ("gemini", "openai")] {
        let mut stream = switching_array_stream(first, second).await;
        let elements = stream
            .element_stream()
            .collect::<Vec<_>>()
            .await
            .into_iter()
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        assert_eq!(
            elements.iter().map(|item| item.id).collect::<Vec<_>>(),
            [1, 2, 1, 2]
        );
        assert_eq!(elements[0].name, "");
        assert_eq!(elements[2].name, "");
        assert_eq!(stream.finish().await.unwrap().output(), &elements[2..]);
    }
}

#[tokio::test]
async fn partial_output_stream_resets_deduplication_at_each_step() {
    let payload = "[]";
    let step = |tool_call| {
        let mut script = array_step("gemini", tool_call);
        let mut content = vec![ContentPart::Text {
            text: payload.into(),
        }];
        if tool_call {
            content.push(ContentPart::ToolCall(local_call("lookup", "lookup")));
        }
        let reason = match script.response.termination() {
            LanguageTermination::Completed(reason) => reason.clone(),
            _ => unreachable!(),
        };
        script.response = LanguageResponse::completed(content, reason, Usage::default()).unwrap();
        script.chunks = vec![payload.into()];
        script
    };
    let mut stream = stream_text(MockLanguageModel::new(
        "gemini",
        vec![step(true), step(false)],
    ))
    .prompt("list items")
    .tool(counting_tool("lookup", &Arc::new(AtomicUsize::new(0))))
    .output(Output::array::<DefaultedItem>())
    .await
    .unwrap();
    let previews = stream
        .partial_output_stream()
        .collect::<Vec<_>>()
        .await
        .into_iter()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
    assert_eq!(previews, [json!([]), json!([])]);
    assert!(stream.finish().await.unwrap().output().is_empty());
}

#[tokio::test]
async fn array_element_stream_emits_a_response_limit_error() {
    let model = MockLanguageModel::new(
        "gemini",
        vec![ScriptedStep {
            response: text_response("[1]", 1, 1),
            chunks: vec!["[1]".into(), " ".repeat(DEFAULT_MAX_PARTIAL_JSON_BYTES)],
            usage: Vec::new(),
        }],
    );
    let mut stream = stream_text(model)
        .prompt("array")
        .output(Output::array::<u32>())
        .await
        .unwrap();
    let mut elements = Box::pin(stream.element_stream());
    assert_eq!(elements.next().await.unwrap().unwrap(), 1);
    assert_eq!(
        elements.next().await.unwrap().unwrap_err().kind(),
        ErrorKind::ResponseLimit
    );
    assert!(elements.next().await.is_none());
}

#[tokio::test]
async fn request_input_merges_generation_and_preserves_visible_specs() {
    let generation = GenerationConfig::default()
        .with_temperature(0.1)
        .with_top_p(0.7)
        .with_stop_sequences(["STOP"])
        .with_seed(9)
        .with_reasoning(ReasoningEffort::Low)
        .with_max_output_tokens(180);
    let spec = ToolSpec::new("external_lookup", None, json!({"type": "object"})).unwrap();
    let output = StructuredOutputSpec {
        name: "request_output".into(),
        description: None,
        schema: json!({ "type": "object" }),
        strict: false,
    };
    let request = LanguageRequest::new(vec![Message::user("question")])
        .with_generation(generation)
        .with_tools([spec.clone()])
        .with_tool_choice(ToolChoice::Named {
            name: spec.name().to_owned(),
        })
        .with_structured_output(output.clone());
    for streaming in [false, true] {
        let model = Arc::new(MockLanguageModel::new(
            "test",
            vec![text_response("done", 1, 1).into()],
        ));
        run_text(
            generate_text(Arc::clone(&model))
                .temperature(0.25)
                .input(request.clone())
                .seed(42)
                .tool(counting_tool(
                    "local_lookup",
                    &Arc::new(AtomicUsize::new(0)),
                )),
            streaming,
        )
        .await
        .unwrap();
        let submitted = &model.recorded_requests()[0];
        assert_eq!(
            submitted.generation,
            request
                .generation
                .clone()
                .with_temperature(0.25)
                .with_seed(42)
        );
        assert_eq!(submitted.tool_choice, request.tool_choice);
        assert_eq!(submitted.structured_output, Some(output.clone()));
        assert_eq!(
            submitted.tools,
            [
                spec.clone(),
                counting_tool("local_lookup", &Arc::new(AtomicUsize::new(0)))
                    .as_binding()
                    .unwrap()
                    .spec()
                    .clone()
            ]
        );
    }
}

#[tokio::test]
async fn request_input_explicit_overrides_can_clear_stop_sequences_and_replace_tool_choice() {
    let request = LanguageRequest::new(vec![Message::user("question")])
        .with_stop_sequences(["STOP"])
        .with_tool_choice(ToolChoice::Auto);
    let model = Arc::new(MockLanguageModel::new(
        "test",
        vec![text_response("done", 1, 1).into()],
    ));
    generate_text(Arc::clone(&model))
        .stop_sequences(Vec::<String>::new())
        .tool_choice(ToolChoice::None)
        .input(request)
        .await
        .unwrap();
    let submitted = &model.recorded_requests()[0];
    assert!(submitted.generation.stop_sequences.is_empty());
    assert_eq!(submitted.tool_choice, Some(ToolChoice::None));
}

#[tokio::test]
async fn request_input_conflicts_fail_before_submission() {
    for streaming in [false, true] {
        let model = Arc::new(MockLanguageModel::new("test", Vec::new()));
        let request = LanguageRequest::new(vec![Message::user("question")])
            .with_tools([ToolSpec::new("lookup", None, json!({"type": "object"})).unwrap()]);
        let error = run_text(
            generate_text(Arc::clone(&model))
                .input(request)
                .tool(counting_tool("lookup", &Arc::new(AtomicUsize::new(0)))),
            streaming,
        )
        .await
        .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Configuration);
        let request = LanguageRequest::new(vec![Message::user("question")]).with_structured_output(
            StructuredOutputSpec {
                name: "output".into(),
                description: None,
                schema: json!({ "type": "object" }),
                strict: false,
            },
        );
        let error = run_text(
            generate_text(Arc::clone(&model))
                .input(request)
                .output(Output::json()),
            streaming,
        )
        .await
        .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Configuration);
        assert!(model.recorded_requests().is_empty());
    }
}

#[tokio::test]
async fn multi_step_usage_keeps_unknown_and_overflowed_dimensions_unknown() {
    for streaming in [false, true] {
        let first = LanguageResponse::completed(
            vec![ContentPart::ToolCall(local_call("first", "lookup"))],
            LanguageCompletionReason::ToolCalls,
            Usage::default()
                .with_input_tokens(5)
                .with_output_tokens(u64::MAX),
        )
        .unwrap();
        let second = LanguageResponse::completed(
            vec![ContentPart::ToolCall(local_call("second", "lookup"))],
            LanguageCompletionReason::ToolCalls,
            Usage::default().with_output_tokens(1),
        )
        .unwrap();
        let third = text_response("done", 1, 1);
        let model = MockLanguageModel::new("test", vec![first.into(), second.into(), third.into()]);
        let result = run_text(
            generate_text(model)
                .prompt("look up values")
                .tool(counting_tool("lookup", &Arc::new(AtomicUsize::new(0)))),
            streaming,
        )
        .await
        .unwrap();
        assert_eq!(result.steps().len(), 3);
        assert_eq!(result.total_usage().input_tokens, UsageValue::Unknown);
        assert_eq!(result.total_usage().output_tokens, UsageValue::Unknown);
    }
}

#[tokio::test]
async fn stream_usage_reconciles_deltas_and_terminal_snapshot() {
    let terminal = LanguageResponse::completed(
        vec![ContentPart::Text {
            text: "done".into(),
        }],
        LanguageCompletionReason::Stop,
        Usage::default().with_input_tokens(4).with_total_tokens(7),
    )
    .unwrap();
    let model = MockLanguageModel::new(
        "test",
        vec![ScriptedStep {
            response: terminal,
            chunks: Vec::new(),
            usage: vec![
                UsageUpdate::snapshot(
                    Usage::default()
                        .with_input_tokens(4)
                        .with_output_tokens(1)
                        .with_total_tokens(5),
                ),
                UsageUpdate::delta(Usage::default().with_output_tokens(2).with_total_tokens(2)),
            ],
        }],
    );
    let result = stream_text(model)
        .prompt("count tokens")
        .await
        .unwrap()
        .finish()
        .await
        .unwrap();
    assert_eq!(result.total_usage().input_tokens, UsageValue::Known(4));
    assert_eq!(result.total_usage().output_tokens, UsageValue::Known(3));
    assert_eq!(result.total_usage().total_tokens, UsageValue::Known(7));
}

#[tokio::test]
async fn streaming_hooks_follow_the_cursor_across_views_and_finish() {
    const OUTPUT: &str = r#"{"city":"Tokyo","temp_c":24}"#;
    let response = LanguageResponse::completed(
        vec![
            ContentPart::Reasoning {
                text: "check weather".into(),
            },
            ContentPart::Text {
                text: OUTPUT.into(),
            },
        ],
        LanguageCompletionReason::Stop,
        Usage::default().with_total_tokens(7),
    )
    .unwrap();
    let model = MockLanguageModel::new(
        "test",
        vec![ScriptedStep {
            response,
            chunks: vec![" ".into(), OUTPUT.into()],
            usage: vec![UsageUpdate::snapshot(Usage::default().with_total_tokens(7))],
        }],
    );
    let observed = Arc::new(Mutex::new(Vec::new()));
    let mut active = stream_text(model)
        .prompt("report the weather")
        .on_chunk({
            let observed = Arc::clone(&observed);
            move |part| {
                let label = match part {
                    StreamPart::StepStart { .. } => "step start",
                    StreamPart::TextStart { .. } => "text start",
                    StreamPart::TextDelta { delta, .. } if delta == " " => "first delta",
                    StreamPart::TextDelta { delta, .. } if delta == OUTPUT => "second delta",
                    StreamPart::TextEnd { .. } => "text end",
                    StreamPart::Usage(_) => "usage",
                    StreamPart::StepFinish { .. } => "step finish",
                    other => panic!("unexpected part {other:?}"),
                };
                observed.lock().unwrap().push(label);
            }
        })
        .on_finish({
            let observed = Arc::clone(&observed);
            move |event| {
                assert_eq!(event.text, OUTPUT);
                assert_eq!(event.reasoning, Some("check weather"));
                assert_eq!(event.steps.len(), 1);
                assert_eq!(event.total_usage.total_tokens_opt(), Some(7));
                assert_eq!(
                    event.finish_reason,
                    &LanguageTermination::Completed(LanguageCompletionReason::Stop)
                );
                assert!(!event.was_repaired);
                observed.lock().unwrap().push("finish");
            }
        })
        .output(Output::object::<WeatherSummary>())
        .await
        .unwrap();

    assert!(observed.lock().unwrap().is_empty());
    assert_eq!(
        Box::pin(active.text_stream())
            .next()
            .await
            .unwrap()
            .unwrap(),
        " "
    );
    let preview = Box::pin(active.partial_output_stream())
        .next()
        .await
        .unwrap()
        .unwrap();
    assert_eq!(preview["city"], "Tokyo");
    assert!(matches!(
        Box::pin(active.full_stream()).next().await,
        Some(StreamPart::TextEnd { .. })
    ));
    assert_eq!(
        *observed.lock().unwrap(),
        [
            "step start",
            "text start",
            "first delta",
            "second delta",
            "text end"
        ]
    );
    let result = active.finish().await.unwrap();
    assert_eq!(result.output().temp_c, 24);
    assert_eq!(
        *observed.lock().unwrap(),
        [
            "step start",
            "text start",
            "first delta",
            "second delta",
            "text end",
            "usage",
            "step finish",
            "finish"
        ],
    );
}

#[tokio::test]
async fn finish_hook_is_skipped_when_final_output_fails_validation() {
    for streaming in [false, true] {
        let model = MockLanguageModel::new("test", vec![text_response("not JSON", 1, 1).into()]);
        let error = run_text(
            generate_text(model)
                .prompt("output the weather")
                .on_finish(|_| panic!("invalid output must not call on_finish"))
                .output(Output::object::<WeatherSummary>()),
            streaming,
        )
        .await
        .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::StructuredOutput);
    }
}

#[tokio::test]
async fn smooth_view_paces_text_without_changing_the_result_or_chunk_observer() {
    use futures::TryStreamExt;

    let model = MockLanguageModel::new(
        "test",
        vec![ScriptedStep {
            response: text_response("hello 中文", 1, 1),
            chunks: vec!["hel".into(), "lo 中".into(), "文".into()],
            usage: Vec::new(),
        }],
    );
    let deltas = Arc::new(Mutex::new(Vec::new()));
    let mut active = stream_text(model)
        .prompt("greet")
        .on_chunk({
            let deltas = Arc::clone(&deltas);
            move |part| {
                if let StreamPart::TextDelta { delta, .. } = part {
                    deltas.lock().unwrap().push(delta.clone());
                }
            }
        })
        .await
        .unwrap();
    let smoothed: Vec<_> = active
        .smooth_text_stream(SmoothStreamOptions::word())
        .try_collect()
        .await
        .unwrap();
    assert_eq!(smoothed, ["hello ", "中", "文"]);
    assert_eq!(active.finish().await.unwrap().text(), "hello 中文");
    assert_eq!(*deltas.lock().unwrap(), ["hel", "lo 中", "文"]);
}

#[tokio::test]
async fn smooth_view_stops_immediately_when_cancelled_during_pacing() {
    for step_cancellation in [false, true] {
        let model = MockLanguageModel::new(
            "test",
            vec![ScriptedStep {
                response: text_response("ab", 1, 1),
                chunks: vec!["ab".into()],
                usage: vec![],
            }],
        );
        let cancellation = Cancellation::new();
        let call = stream_text(model).prompt("go");
        let mut active = if step_cancellation {
            call.prepare_step({
                let cancellation = cancellation.clone();
                move |_| {
                    PrepareStepResult::new().with_call_options(
                        CallOptions::default().with_cancellation(cancellation.clone()),
                    )
                }
            })
        } else {
            call.cancellation(cancellation.clone())
        }
        .await
        .unwrap();
        let mut smooth =
            Box::pin(active.smooth_text_stream(
                SmoothStreamOptions::char().with_delay(Duration::from_secs(60)),
            ));
        let mut next = Box::pin(smooth.next());
        assert!(futures::poll!(next.as_mut()).is_pending());
        cancellation.cancel();
        assert!(watchdog(next).await.is_none());
        drop(smooth);
        assert_eq!(
            active.finish().await.unwrap_err().kind(),
            ErrorKind::Cancelled
        );
    }
}

#[tokio::test]
async fn early_drop_of_smooth_views_preserves_unemitted_text() {
    use futures::TryStreamExt;

    let model = MockLanguageModel::new(
        "test",
        vec![ScriptedStep {
            response: text_response("hi 世界\nnext", 1, 1),
            chunks: vec!["hi 世界".into(), "\nnext".into()],
            usage: vec![],
        }],
    );
    let mut active = stream_text(model).prompt("go").await.unwrap();
    {
        let mut smooth = Box::pin(active.smooth_text_stream(SmoothStreamOptions::word()));
        assert_eq!(smooth.next().await.unwrap().unwrap(), "hi ");
    }
    {
        let mut smooth =
            Box::pin(active.smooth_text_stream(
                SmoothStreamOptions::line().with_delay(Duration::from_secs(60)),
            ));
        let mut next = Box::pin(smooth.next());
        assert!(futures::poll!(next.as_mut()).is_pending());
    }
    let remaining: Vec<_> = active.text_stream().try_collect().await.unwrap();
    assert_eq!(remaining.concat(), "世界\nnext");
    assert_eq!(active.finish().await.unwrap().text(), "hi 世界\nnext");
}

#[test]
fn stop_conditions_compose_and_keep_a_finite_cap() {
    let mut step = StepSummary {
        step_index: 1,
        steps_completed: 2,
        tool_calls: vec!["lookup".into()],
        has_tool_calls: true,
        finish_reason: LanguageTermination::Completed(LanguageCompletionReason::ToolCalls),
    };
    let condition = StopWhen::all([
        StopWhen::step_count(2),
        StopWhen::any([StopWhen::no_tool_calls(), StopWhen::token_budget(30)]),
    ]);
    assert!(!condition.should_stop(&step, 29));
    assert!(condition.should_stop(&step, 30));
    step.has_tool_calls = false;
    step.tool_calls.clear();
    assert!(condition.should_stop(&step, 29));
    assert_eq!(condition.hard_step_cap(), 2);
    assert_eq!(
        StopWhen::all([StopWhen::step_count(3), StopWhen::step_count(5)]).hard_step_cap(),
        3
    );
    assert_eq!(
        StopWhen::all([StopWhen::token_budget(1000), StopWhen::no_tool_calls()]).hard_step_cap(),
        20
    );
    assert_eq!(StopWhen::all([]).hard_step_cap(), 1);
    assert!(StopWhen::all([]).should_stop(&step, 0));
    assert!(!StopWhen::any([]).should_stop(&step, 0));
}

#[tokio::test]
async fn token_budget_counts_reported_totals_across_steps_with_unknown_usage() {
    for streaming in [false, true] {
        let first = tool_call_response(vec![local_call("first", "lookup")]);
        let step_with_unknown = |id| {
            LanguageResponse::completed(
                vec![ContentPart::ToolCall(local_call(id, "lookup"))],
                LanguageCompletionReason::ToolCalls,
                Usage::default(),
            )
            .unwrap()
        };
        let third = if streaming {
            ScriptedStep {
                response: step_with_unknown("third"),
                chunks: Vec::new(),
                usage: vec![UsageUpdate::snapshot(
                    Usage::default().with_total_tokens(15),
                )],
            }
        } else {
            tool_call_response(vec![local_call("third", "lookup")]).into()
        };
        let model = MockLanguageModel::new(
            "test",
            vec![first.into(), step_with_unknown("second").into(), third],
        );
        let result = run_text(
            generate_text(model)
                .prompt("look up values")
                .tool(counting_tool("lookup", &Arc::new(AtomicUsize::new(0))))
                .stop_when(StopWhen::all([
                    StopWhen::custom(|step| step.steps_completed >= 2),
                    StopWhen::token_budget(30),
                ])),
            streaming,
        )
        .await
        .unwrap();
        assert_eq!(result.tool_results().len(), 3);
        assert_eq!(result.total_usage().total_tokens, UsageValue::Unknown);
    }
}
