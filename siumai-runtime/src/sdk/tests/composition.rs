use siumai_core::ProviderOptionBindingRequirement;

use super::*;
use crate::{Agent, Conversation, RunTerminal, ToolContext};

#[derive(Serialize)]
struct TestProviderOption {
    label: &'static str,
}

impl TypedProviderOptions for TestProviderOption {
    const NAMESPACE: &'static str = "test";
    const MODEL_FAMILY: ModelFamily = ModelFamily::Language;

    fn binding_requirement(&self) -> ProviderOptionBindingRequirement {
        ProviderOptionBindingRequirement::Reusable
    }
}

#[tokio::test]
async fn agent_defaults_reach_both_ergonomic_call_paths() {
    for streaming in [false, true] {
        let summary = r#"{"city":"Tokyo","temp_c":24}"#;
        let model = Arc::new(MockLanguageModel::new(
            "test",
            vec![
                tool_call_response(vec![local_call("lookup-1", "lookup")]).into(),
                text_response(summary, 1, 1).into(),
            ],
        ));
        let executions = Arc::new(AtomicUsize::new(0));
        let approvals = Arc::new(TestApprovals::new(false));
        let steps = Arc::new(Mutex::new(Vec::new()));
        let finishes = Arc::new(AtomicUsize::new(0));
        let choice = ToolChoice::Named {
            name: "lookup".into(),
        };
        let agent = Agent::builder(Arc::clone(&model))
            .instructions("Private instructions")
            .tool(counting_tool("lookup", &executions).needs_approval())
            .tool_choice(choice.clone())
            .approval_decider(approvals.clone())
            .with_provider_option(&TestProviderOption {
                label: "private option value",
            })
            .on_step_finish({
                let steps = Arc::clone(&steps);
                move |step| steps.lock().unwrap().push(step.index())
            })
            .on_finish({
                let finishes = Arc::clone(&finishes);
                move |event| {
                    assert_eq!(event.text, summary);
                    assert_eq!(event.steps.len(), 2);
                    finishes.fetch_add(1, Ordering::Relaxed);
                }
            })
            .build()
            .unwrap();

        let result = if streaming {
            agent
                .stream_text("report the weather")
                .output(Output::object::<WeatherSummary>())
                .await
                .unwrap()
                .finish()
                .await
                .unwrap()
        } else {
            let request = LanguageRequest::new(vec![Message::user("report the weather")])
                .with_tool_choice(ToolChoice::Auto);
            agent
                .generate(request)
                .output(Output::object::<WeatherSummary>())
                .await
                .unwrap()
        };
        assert_eq!(result.output().city, "Tokyo");
        assert_eq!(*steps.lock().unwrap(), [0, 1]);
        assert_eq!(finishes.load(Ordering::Relaxed), 1);
        assert_eq!(executions.load(Ordering::SeqCst), 1);
        assert_eq!(approvals.calls.load(Ordering::SeqCst), 1);
        let expected_choice = if streaming { choice } else { ToolChoice::Auto };
        for (index, request) in model.recorded_requests().iter().enumerate() {
            assert_eq!(request.tool_choice.as_ref(), Some(&expected_choice));
            let options = model.options(index);
            let selected = options.provider_options_for(model.as_ref()).unwrap();
            assert_eq!(
                selected.typed().next().unwrap().value()["label"],
                "private option value"
            );
        }
        let debug = format!("{agent:?}");
        assert!(!debug.contains("Private instructions"));
        assert!(!debug.contains("private option value"));
    }
}

struct UnserializableOption(&'static str);

impl TypedProviderOptions for UnserializableOption {
    const NAMESPACE: &'static str = "test";
    const MODEL_FAMILY: ModelFamily = ModelFamily::Language;
}

impl Serialize for UnserializableOption {
    fn serialize<S>(&self, _: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        Err(serde::ser::Error::custom(self.0))
    }
}

#[test]
fn agent_build_reports_the_first_provider_option_error_before_resolving_the_model() {
    let model = LazyModel::new(|| panic!("invalid options must fail before model resolution"));
    let error = Agent::builder(model)
        .with_provider_option(&UnserializableOption("first private diagnostic"))
        .with_provider_option(&UnserializableOption("second private diagnostic"))
        .build()
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidInput);
    assert_eq!(error.message(), "invalid provider option");
    assert!(!format!("{error:?}").contains("private diagnostic"));
    let source = error.sensitive_source().unwrap().expose().to_string();
    assert!(source.contains("first private diagnostic"));
}

fn delegation_model(arguments: Value) -> MockLanguageModel {
    let call = ToolCall::local("delegate-1", "delegate", arguments).unwrap();
    MockLanguageModel::new("test", vec![tool_call_response(vec![call]).into()])
}

#[tokio::test]
async fn agent_tool_validates_a_prompt_and_delegates_with_normal_tool_modifiers() {
    let model = Arc::new(MockLanguageModel::new(
        "test",
        vec![text_response("nested answer", 1, 1).into()],
    ));
    let child = Agent::builder(Arc::clone(&model))
        .instructions("Answer independently")
        .build()
        .unwrap();
    let approvals = Arc::new(TestApprovals::new(false));
    let delegate = child
        .as_tool("delegate", "Ask another agent")
        .read_only()
        .parallel_safe()
        .needs_approval();
    let binding = delegate.as_binding().unwrap();
    assert_eq!(binding.effect(), ToolEffect::ReadOnly);
    assert!(matches!(
        binding.concurrency(),
        ToolConcurrency::SafeParallel { .. }
    ));
    let schema = binding.spec().input_schema();
    assert_eq!(schema["properties"], json!({"prompt": {"type": "string"}}));
    assert_eq!(schema["required"], json!(["prompt"]));
    assert_eq!(schema["additionalProperties"], false);

    for invalid in [
        json!({}),
        json!({"prompt": 42}),
        json!({"prompt": "ok", "extra": true}),
    ] {
        let error = generate_text(delegation_model(invalid))
            .prompt("delegate")
            .tool(delegate.clone())
            .approval_decider(approvals.clone())
            .await
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Tool);
    }
    assert!(model.recorded_requests().is_empty());
    assert_eq!(approvals.calls.load(Ordering::SeqCst), 0);

    let result = generate_text(delegation_model(json!({"prompt": "child question"})))
        .prompt("delegate")
        .tool(delegate)
        .approval_decider(approvals.clone())
        .max_steps(1)
        .await
        .unwrap();
    assert_eq!(
        result.tool_results()[0].outcome,
        ToolOutcome::Success {
            value: json!("nested answer")
        }
    );
    assert_eq!(approvals.calls.load(Ordering::SeqCst), 1);
    assert_eq!(
        model.recorded_requests()[0].messages,
        [
            Message::system("Answer independently"),
            Message::user("child question")
        ]
    );
}

struct FailingModel(ModelDescriptor);

impl FailingModel {
    fn new() -> Self {
        Self(MockLanguageModel::new("test", Vec::new()).descriptor)
    }
}

impl Model for FailingModel {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.0
    }
}

#[async_trait]
impl LanguageModel for FailingModel {
    async fn generate(
        &self,
        _: LanguageRequest,
        _: CallOptions,
    ) -> Result<LanguageResponse, LanguageCallError> {
        Err(Error::new(ErrorKind::Provider, "private model diagnostic").into())
    }

    async fn stream(&self, _: LanguageRequest, _: CallOptions) -> Result<LanguageStream, Error> {
        Err(Error::new(ErrorKind::Provider, "private model diagnostic"))
    }
}

#[tokio::test]
async fn agent_tool_masks_child_model_failures() {
    let child = Agent::new(FailingModel::new());
    let result = generate_text(delegation_model(json!({"prompt": "question"})))
        .prompt("delegate")
        .tool(child.as_tool("delegate", "Ask another agent"))
        .max_steps(1)
        .await
        .unwrap();
    assert_eq!(
        result.tool_results()[0].outcome,
        ToolOutcome::ExecutionFailed {
            message: "tool execution failed".into(),
            retryable: false,
            details: None,
        }
    );
}

#[tokio::test]
async fn dispatch_passes_parent_cancellation_to_sub_agents_in_every_execution_path() {
    for path in ["generate", "stream_text", "run"] {
        let model = Arc::new(PendingHandshake {
            descriptor: MockLanguageModel::new("test", Vec::new()).descriptor,
            cancellation: Mutex::new(None),
        });
        let agent = Agent::builder(delegation_model(json!({"prompt": "wait"})))
            .tool(
                Agent::new(model.clone())
                    .as_tool("delegate", "Wait for another agent")
                    .read_only(),
            )
            .build()
            .unwrap();
        let cancellation = Cancellation::new();
        let mut call = Box::pin(async {
            match path {
                "generate" => {
                    let error = agent
                        .generate("delegate")
                        .cancellation(cancellation.clone())
                        .await
                        .unwrap_err();
                    assert_eq!(error.kind(), ErrorKind::Cancelled);
                }
                "stream_text" => {
                    let error = agent
                        .stream_text("delegate")
                        .cancellation(cancellation.clone())
                        .await
                        .unwrap()
                        .finish()
                        .await
                        .unwrap_err();
                    assert_eq!(error.kind(), ErrorKind::Cancelled);
                }
                _ => {
                    let terminal = agent
                        .run_with(
                            "delegate",
                            CallOptions::default().with_cancellation(cancellation.clone()),
                        )
                        .await
                        .unwrap();
                    assert!(matches!(terminal, RunTerminal::Cancelled { .. }));
                }
            }
        });
        assert!(futures::poll!(call.as_mut()).is_pending());
        let child = model.cancellation.lock().unwrap().clone().unwrap();
        assert!(!child.is_cancelled());
        cancellation.cancel();
        // Observe propagation before the outer driver has a chance to drop the child future.
        assert!(child.is_cancelled());
        watchdog(call).await;
    }
}

#[tokio::test]
async fn tool_cancellation_is_scoped_to_one_invocation() {
    let captured = Arc::new(Mutex::new(None));
    let tool = Tool::typed_with_context("lookup", "check cancellation", {
        let captured = Arc::clone(&captured);
        move |_: CityArg, ctx: ToolContext| {
            let captured = Arc::clone(&captured);
            async move {
                assert!(!ctx.cancellation().is_cancelled());
                ctx.cancellation().cancel();
                *captured.lock().unwrap() = Some(ctx.cancellation().clone());
                Ok::<_, std::convert::Infallible>("done")
            }
        }
    });
    let model = MockLanguageModel::new(
        "test",
        vec![
            tool_call_response(vec![
                local_call("first", "lookup"),
                local_call("second", "lookup"),
            ])
            .into(),
            text_response("done", 1, 1).into(),
        ],
    );
    let parent = Cancellation::new();
    let result = generate_text(model)
        .prompt("look up values")
        .tool(tool)
        .cancellation(parent.clone())
        .await
        .unwrap();
    assert_eq!(result.tool_results().len(), 2);
    assert_eq!(result.text(), "done");
    assert!(!parent.is_cancelled());
    assert!(captured.lock().unwrap().as_ref().unwrap().is_cancelled());
}

#[tokio::test]
async fn conversation_keeps_multimodal_and_tool_turns_without_copying_agent_instructions() {
    let model = Arc::new(MockLanguageModel::new(
        "test",
        vec![
            tool_call_response(vec![local_call("first", "lookup")]).into(),
            text_response("tool answer", 1, 1).into(),
            text_response("image answer", 1, 1).into(),
            text_response("direct answer", 1, 1).into(),
        ],
    ));
    let system = Message::system("shared instructions");
    let developer = Message::developer("agent-only instructions");
    let agent = Agent::builder(Arc::clone(&model))
        .tool(counting_tool("lookup", &Arc::new(AtomicUsize::new(0))))
        .build()
        .unwrap()
        .with_instruction_messages([system.clone(), developer.clone()])
        .unwrap();
    let mut conversation = Conversation::with_system("shared instructions");
    let first = conversation
        .send_with_agent(&agent, "look up a value")
        .await
        .unwrap();
    assert_eq!(first.text(), "tool answer");
    assert_eq!(conversation.messages(), &first.messages()[2..]);
    assert_eq!(conversation.len(), 5);
    assert_eq!(conversation.messages()[3].role(), MessageRole::Tool);

    let image = Message::user_parts([
        ContentPart::text("What is in this image?"),
        ContentPart::image_url("image/png", "https://example.test/item.png"),
    ])
    .unwrap();
    let second = conversation
        .send_message_with_agent(&agent, image.clone())
        .await
        .unwrap();
    assert_eq!(second.text(), "image answer");
    assert_eq!(conversation.messages(), &second.messages()[2..]);
    assert_eq!(conversation.messages()[5], image);
    assert_eq!(
        model.recorded_requests()[2].messages[..2],
        [system.clone(), developer]
    );
    assert_eq!(
        model.recorded_requests()[2].messages[2..],
        conversation.messages()[..6]
    );

    let direct = conversation
        .send(Arc::clone(&model), "one more question")
        .await
        .unwrap();
    assert_eq!(direct.text(), "direct answer");
    assert_eq!(conversation.messages(), direct.messages());
    assert_eq!(model.recorded_requests()[3].messages[0], system);
    assert_eq!(model.recorded_requests()[3].messages.len(), 8);
}

#[tokio::test]
async fn conversation_history_is_atomic_even_if_a_turn_fails_after_a_tool_runs() {
    let executions = Arc::new(AtomicUsize::new(0));
    let agent = Agent::builder(MockLanguageModel::new(
        "test",
        vec![tool_call_response(vec![local_call("first", "lookup")]).into()],
    ))
    .tool(counting_tool("lookup", &executions))
    .prepare_step(|step| {
        if step.step_index == 1 {
            PrepareStepResult::new().with_model(FailingModel::new())
        } else {
            PrepareStepResult::new()
        }
    })
    .build()
    .unwrap();

    let mut conversation = Conversation::from_messages(vec![
        Message::user("previous question"),
        Message::assistant("previous answer"),
    ]);
    let original = conversation.to_json().unwrap();
    let error = conversation
        .send_with_agent(&agent, "run a tool")
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Provider);
    assert_eq!(executions.load(Ordering::SeqCst), 1);
    assert_eq!(conversation.to_json().unwrap(), original);
    assert!(
        conversation
            .send(FailingModel::new(), "plain question")
            .await
            .is_err()
    );
    assert_eq!(conversation.to_json().unwrap(), original);
}

#[test]
fn conversation_round_trips_and_truncates_with_redacted_debug() {
    let mut conversation = Conversation::new();
    assert!(conversation.is_empty());
    conversation.push(Message::system("private system message"));
    conversation.push(Message::developer("private developer message"));
    conversation.push_user("previous question");
    conversation.push_assistant("previous answer");
    conversation.push_user("recent question");
    conversation.push_assistant("recent answer");
    let debug = format!("{conversation:?}");
    assert_eq!(debug, "Conversation { message_count: 6 }");

    let json = conversation.to_json().unwrap();
    assert_eq!(
        Conversation::from_json(&json).unwrap().into_messages(),
        conversation.messages()
    );
    assert!(Conversation::from_json("{").is_err());
    let original = conversation.clone().into_messages();
    conversation.truncate(4);
    assert_eq!(conversation.messages()[..2], original[..2]);
    assert_eq!(conversation.messages()[2..], original[4..]);
    conversation.truncate(1);
    assert_eq!(conversation.messages(), &original[..1]);
    conversation.truncate(0);
    assert!(conversation.is_empty());
    conversation.push_user("new question");
    conversation.clear();
    assert!(conversation.is_empty());
}
