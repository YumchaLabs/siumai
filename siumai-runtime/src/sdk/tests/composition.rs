use siumai_core::ProviderOptionBindingRequirement;

use super::*;
use crate::{
    Agent, Conversation, ConversationError, RunTerminal, Runtime, StepModelContext, ToolContext,
};

#[derive(Serialize)]
struct TestProviderOption {
    label: &'static str,
}

#[derive(Serialize)]
struct ConfiguredOption<'a> {
    label: &'a str,
}

impl TypedProviderOptions for ConfiguredOption<'_> {
    const NAMESPACE: &'static str = "test";
    const MODEL_FAMILY: ModelFamily = ModelFamily::Language;
}

impl TypedProviderOptions for TestProviderOption {
    const NAMESPACE: &'static str = "test";
    const MODEL_FAMILY: ModelFamily = ModelFamily::Language;

    fn binding_requirement(&self) -> ProviderOptionBindingRequirement {
        ProviderOptionBindingRequirement::Reusable
    }
}

#[tokio::test]
async fn agent_binds_borrowed_provider_options_to_the_resolved_instance() {
    let model = Arc::new(MockLanguageModel::new(
        "test",
        vec![text_response("done", 1, 1).into()],
    ));
    let builder = {
        let label = String::from("private option");
        Agent::builder(model.clone()).with_provider_option(&ConfiguredOption { label: &label })
    };
    let agent = builder.build().unwrap();
    agent.generate("go").await.unwrap();
    let options = model.options(0);
    let selection = options.provider_options_for(model.as_ref()).unwrap();
    let option = selection.typed().next().unwrap();
    assert!(option.is_instance_sensitive());
    assert_eq!(option.value()["label"], "private option");
    let other_instance = MockLanguageModel::new("test", vec![]);
    assert!(options.provider_options_for(&other_instance).is_err());

    let error = Agent::builder(MockLanguageModel::new("other", vec![]))
        .with_provider_option(&ConfiguredOption { label: "secret" })
        .build()
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::InvalidInput);
    assert!(!format!("{error:?}").contains("secret"));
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

fn delegate_once(tool: Tool) -> GenerateTextCall {
    generate_text(delegation_model(json!({"prompt": "child question"})))
        .prompt("delegate")
        .tool(tool)
        .stop_when(StopWhen::has_tool_call("delegate"))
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
        json!(["hello"]),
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

    let result = delegate_once(delegate)
        .approval_decider(approvals.clone())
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

struct FailingModel {
    descriptor: ModelDescriptor,
    error: fn() -> Error,
}

impl FailingModel {
    fn new() -> Self {
        Self::with_error(|| Error::new(ErrorKind::Provider, "private model diagnostic"))
    }

    fn with_error(error: fn() -> Error) -> Self {
        Self {
            descriptor: MockLanguageModel::new("test", Vec::new()).descriptor,
            error,
        }
    }
}

impl Model for FailingModel {
    fn descriptor(&self) -> &ModelDescriptor {
        &self.descriptor
    }
}

#[async_trait]
impl LanguageModel for FailingModel {
    async fn generate(
        &self,
        _: LanguageRequest,
        _: CallOptions,
    ) -> Result<LanguageResponse, LanguageCallError> {
        Err((self.error)().into())
    }

    async fn stream(&self, _: LanguageRequest, _: CallOptions) -> Result<LanguageStream, Error> {
        Err((self.error)())
    }
}

#[tokio::test]
async fn agent_tool_masks_child_model_failures() {
    let child = Agent::new(FailingModel::new());
    let result = delegate_once(child.as_tool("delegate", "Ask another agent"))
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
async fn delegation_only_accepts_a_clean_final_answer() {
    let stop = |content| {
        LanguageResponse::completed(content, LanguageCompletionReason::Stop, Usage::default())
            .unwrap()
    };
    let partial = || ContentPart::text("private unfinished answer");
    let calls = || tool_call_response(vec![local_call("child-call", "lookup")]);
    let no_tools = |response: LanguageResponse| {
        Agent::new(MockLanguageModel::new("test", vec![response.into()]))
    };
    let exhausted = Agent::builder(MockLanguageModel::new("test", vec![calls().into()]))
        .max_steps(1)
        .tool(counting_tool("lookup", &Arc::new(AtomicUsize::new(0))))
        .build()
        .unwrap();
    let fails = Tool::typed("lookup", "", |_: CityArg| async {
        Ok::<_, std::convert::Infallible>(ToolOutput::recoverable_error("private child failure"))
    });
    let failing = Agent::builder(MockLanguageModel::new("test", vec![calls().into()]))
        .tool(fails.clone())
        .build()
        .unwrap();
    let denied = Agent::builder(MockLanguageModel::new("test", vec![calls().into()]))
        .tool(fails.needs_approval())
        .approval_decider(Arc::new(DenyDelegation(
            ApprovalPolicyFingerprint::new("deny-child.v1").unwrap(),
        )))
        .build()
        .unwrap();
    let truncated = LanguageResponse::incomplete(
        vec![partial()],
        LanguageIncompleteReason::MaxOutputTokens,
        Usage::default(),
    )
    .unwrap();
    let refusal = stop(vec![
        partial(),
        ContentPart::Refusal {
            reason: Some("private refusal".into()),
        },
    ]);
    let unresolved = stop(vec![
        partial(),
        ContentPart::ToolCall(local_call("child-call", "lookup")),
    ]);
    let provider_failure = stop(vec![
        partial(),
        ContentPart::ToolResult(ToolResult {
            call_id: "provider-call".into(),
            name: "lookup".into(),
            outcome: ToolOutcome::ExecutionFailed {
                message: "private provider tool failure".into(),
                retryable: false,
                details: None,
            },
        }),
    ]);
    let deferred_model = ModelDescriptor::new(
        ProviderId::new("test").unwrap(),
        ModelId::new("test-model").unwrap(),
        ModelFamily::Language,
    )
    .with_protocol(ProtocolId::new("test.protocol").unwrap())
    .with_replay_domain(ReplayDomain::custom(
        ReplayDomainId::new("test-domain").unwrap(),
    ));
    let opaque = OpaqueProviderItem::new(
        ProviderProvenance::from_scope(deferred_model.scope(), deferred_model.model().clone())
            .unwrap(),
        "provider.pending",
        json!({"status": "pending"}),
    )
    .unwrap();
    let provider_pending = stop(vec![partial(), ContentPart::ProviderOpaque(opaque)]);
    for child in [
        exhausted,
        failing,
        denied,
        no_tools(truncated),
        no_tools(refusal),
        no_tools(unresolved),
        no_tools(provider_failure),
        no_tools(provider_pending),
    ] {
        let result = delegate_once(child.as_tool("delegate", "")).await.unwrap();
        assert_eq!(
            result.tool_results()[0].outcome,
            ToolOutcome::ExecutionFailed {
                message: "delegated agent did not complete cleanly".into(),
                retryable: false,
                details: None,
            }
        );
    }
}

struct DenyDelegation(ApprovalPolicyFingerprint);

impl ApprovalDecider for DenyDelegation {
    fn decide<'a>(&'a self, _: &'a ApprovalRequest) -> ApprovalDecisionFuture<'a> {
        Box::pin(async { Ok(ApprovalDecision::deny("private denial reason").unwrap()) })
    }

    fn fingerprint(&self) -> &ApprovalPolicyFingerprint {
        &self.0
    }
}

#[tokio::test]
async fn delegation_propagates_indeterminate_child_effects_through_every_parent_path() {
    for path in ["generate", "stream_text", "run"] {
        let write = Tool::typed("write", "", |_: CityArg| {
            pending::<Result<String, std::convert::Infallible>>()
        });
        let fingerprint = write.as_binding().unwrap().identity().fingerprint.clone();
        let timeouts = RunTimeouts::new(
            Duration::from_secs(5),
            Duration::from_secs(5),
            Duration::from_secs(5),
            Duration::from_secs(5),
            Duration::from_millis(50),
        )
        .unwrap();
        let runtime = Runtime::builder()
            .with_run_budget(RunBudget::builder().timeouts(timeouts).build().unwrap())
            .build();
        let child = Agent::from_tool_loop(runtime.tool_loop(
            Arc::new(MockLanguageModel::new(
                "test",
                vec![tool_call_response(vec![local_call("child-write", "write")]).into()],
            )),
            ToolSet::from_bindings([write.try_into_binding().unwrap()]).unwrap(),
        ));
        let parent = Agent::builder(delegation_model(json!({"prompt": "go"})))
            .tool(child.as_tool("delegate", ""))
            .build()
            .unwrap();
        let effect = match path {
            "generate" => {
                let error = watchdog(parent.generate("go").send()).await.unwrap_err();
                assert_eq!(
                    error.message(),
                    "delegated agent reported an indeterminate tool effect"
                );
                assert!(matches!(
                    error.sensitive_source().unwrap().expose().downcast_ref(),
                    Some(ToolExecutionError::IndeterminateDelegation { .. })
                ));
                IndeterminateEffect::from_error(&error).unwrap().clone()
            }
            "stream_text" => {
                let mut stream = parent.stream_text("go").await.unwrap();
                let parts: Vec<_> = watchdog(stream.full_stream().collect()).await;
                assert!(
                    matches!(parts.last(), Some(StreamPart::Error(error)) if IndeterminateEffect::from_error(error).is_some())
                );
                let error = stream.finish().await.unwrap_err();
                IndeterminateEffect::from_error(&error).unwrap().clone()
            }
            _ => match watchdog(parent.run("go")).await.unwrap() {
                RunTerminal::Indeterminate { effect, .. } => effect,
                terminal => panic!("expected indeterminate child effect, got {terminal:?}"),
            },
        };
        assert_eq!(effect.call_id, "child-write");
        assert_eq!(effect.binding_fingerprint, fingerprint);
        assert_eq!(effect.reason, "tool execution timed out after dispatch");
    }
}

#[tokio::test]
async fn parent_cancellation_retains_the_active_child_tool_identity() {
    for explicit_run in [false, true] {
        let entered = Arc::new(Notify::new());
        let write = Tool::typed("write", "", {
            let entered = entered.clone();
            move |_: CityArg| {
                let entered = entered.clone();
                async move {
                    entered.notify_one();
                    pending::<Result<String, std::convert::Infallible>>().await
                }
            }
        });
        let fingerprint = write.as_binding().unwrap().identity().fingerprint.clone();
        let child = Agent::builder(MockLanguageModel::new(
            "test",
            vec![tool_call_response(vec![local_call("active-child-write", "write")]).into()],
        ))
        .tool(write)
        .build()
        .unwrap();
        let parent = Agent::builder(delegation_model(json!({"prompt": "go"})))
            .tool(child.as_tool("delegate", ""))
            .build()
            .unwrap();
        let cancellation = Cancellation::new();
        let mut run = Box::pin(async {
            if explicit_run {
                let terminal = parent
                    .run_with(
                        "go",
                        CallOptions::default().with_cancellation(cancellation.clone()),
                    )
                    .await
                    .unwrap();
                let RunTerminal::Indeterminate { effect, .. } = terminal else {
                    panic!("expected an indeterminate effect, got {terminal:?}");
                };
                effect
            } else {
                let error = parent
                    .generate("go")
                    .cancellation(cancellation.clone())
                    .await
                    .unwrap_err();
                IndeterminateEffect::from_error(&error).unwrap().clone()
            }
        });
        tokio::select! {
            () = watchdog(entered.notified()) => {},
            _ = &mut run => panic!("the child write must be in progress"),
        }
        cancellation.cancel();
        let effect = watchdog(run).await;
        assert_eq!(effect.call_id, "active-child-write");
        assert_eq!(effect.binding_fingerprint, fingerprint);
        assert_eq!(effect.reason, "tool execution was cancelled after dispatch");
    }
}

#[tokio::test]
async fn delegation_preserves_a_child_write_when_its_result_exceeds_the_budget() {
    let executions = Arc::new(AtomicUsize::new(0));
    let write = counting_tool("write", &executions)
        .try_into_binding()
        .unwrap();
    let fingerprint = write.identity().fingerprint.clone();
    let runtime = Runtime::builder()
        .with_run_budget(RunBudget::builder().max_result_bytes(1, 1).build().unwrap())
        .build();
    let child = Agent::from_tool_loop(runtime.tool_loop(
        Arc::new(MockLanguageModel::new(
            "test",
            vec![tool_call_response(vec![local_call("child-write", "write")]).into()],
        )),
        ToolSet::from_bindings([write]).unwrap(),
    ));
    let error = delegate_once(child.as_tool("delegate", ""))
        .await
        .unwrap_err();
    let effect = IndeterminateEffect::from_error(&error).unwrap();
    assert_eq!(effect.call_id, "child-write");
    assert_eq!(effect.binding_fingerprint, fingerprint);
    assert_eq!(effect.reason, "tool result exceeded budget");
    assert_eq!(executions.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn delegation_keeps_untrusted_child_error_sources_out_of_the_result() {
    let child = Agent::new(FailingModel::with_error(|| {
        Error::new(ErrorKind::Provider, "private model diagnostic").with_source(
            IndeterminateEffect {
                call_id: "private synthetic call".into(),
                binding_fingerprint: "private synthetic fingerprint".into(),
                reason: "private synthetic reason".into(),
            },
        )
    }));
    let result = delegate_once(child.as_tool("delegate", "")).await.unwrap();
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
async fn delegate_preserves_uncertainty_reported_by_a_child_executor() {
    let write = Tool::dynamic_unvalidated(
        "write",
        "",
        json!({"type": "object"}),
        |_, ctx| async move {
            Err(ToolExecutionError::executor_failed(
                ctx.tool_name(),
                "private write failure",
                false,
                EffectCertainty::Indeterminate,
            ))
        },
    );
    let fingerprint = write.as_binding().unwrap().identity().fingerprint.clone();
    let child = Agent::builder(MockLanguageModel::new(
        "test",
        vec![tool_call_response(vec![local_call("child-write", "write")]).into()],
    ))
    .tool(write)
    .build()
    .unwrap();
    let error = delegate_once(child.as_tool("delegate", ""))
        .await
        .unwrap_err();
    let effect = IndeterminateEffect::from_error(&error).unwrap();
    assert_eq!(effect.call_id, "child-write");
    assert_eq!(effect.binding_fingerprint, fingerprint);
    assert!(!format!("{error:?}").contains("private write failure"));
}

#[test]
fn incompatible_agents_fail_during_tool_registration() {
    let plain = || Agent::new(MockLanguageModel::new("test", vec![]));
    for child in [
        plain().with_projection_policy(ProjectionPolicy::BestEffort),
        plain().with_model_selector(|_: StepModelContext<'_>| panic!("selector must not run")),
    ] {
        let delegate = child.as_tool("delegate", "").needs_approval();
        assert_eq!(
            delegate.as_binding().unwrap_err().kind(),
            ErrorKind::Unsupported
        );
        let error = Agent::builder(MockLanguageModel::new("test", vec![]))
            .tool(delegate)
            .build()
            .unwrap_err();
        assert_eq!(error.kind(), ErrorKind::Unsupported);
        assert_eq!(
            error.message(),
            "agent is incompatible with tool delegation"
        );
    }
}

#[tokio::test]
async fn parallel_delegates_share_the_parent_step_budget() {
    let child_model = Arc::new(MockLanguageModel::new(
        "test",
        vec![
            text_response("first", 1, 1).into(),
            text_response("second", 1, 1).into(),
        ],
    ));
    let child = Agent::new(child_model.clone());
    let calls =
        ["one", "two"].map(|id| ToolCall::local(id, "delegate", json!({"prompt": "go"})).unwrap());
    let model = MockLanguageModel::new("test", vec![tool_call_response(calls.into()).into()]);
    let result = generate_text(model)
        .prompt("go")
        .tool(child.as_tool("delegate", "").read_only())
        .stop_when(StopWhen::any([
            StopWhen::step_count(2),
            StopWhen::has_tool_call("delegate"),
        ]))
        .await
        .unwrap();
    let results = result.tool_results();
    assert_eq!(results.len(), 2);
    assert_eq!(
        results
            .iter()
            .filter(|result| matches!(result.outcome, ToolOutcome::Success { .. }))
            .count(),
        1
    );
    assert!(results.iter().any(|result| matches!(&result.outcome, ToolOutcome::ExecutionFailed { message, .. } if message == "delegated agent exceeded its run budget")));
    assert_eq!(child_model.recorded_requests().len(), 1);
}

#[tokio::test]
async fn structured_repair_charges_the_same_step_budget_as_delegation() {
    let child = Agent::new(MockLanguageModel::new(
        "test",
        vec![text_response("child answer", 1, 1).into()],
    ));
    let delegate = ToolCall::local("delegate", "delegate", json!({"prompt": "go"})).unwrap();
    let model = Arc::new(MockLanguageModel::new(
        "test",
        vec![
            tool_call_response(vec![delegate]).into(),
            text_response("invalid JSON", 1, 1).into(),
            text_response("{}", 1, 1).into(),
        ],
    ));
    let error = generate_text(model.clone())
        .prompt("go")
        .max_steps(2)
        .tool(child.as_tool("delegate", ""))
        .output(Output::json().repair_once())
        .await
        .unwrap_err();
    assert_eq!(error.kind(), ErrorKind::LimitExceeded);
    assert_eq!(model.recorded_requests().len(), 2);
}

#[tokio::test]
async fn delegation_enforces_depth_and_intermediate_agent_caps() {
    for (delegates, tight_cap, expected) in [
        (9, false, "agent delegation depth limit reached"),
        (2, true, "delegated agent exceeded its run budget"),
    ] {
        let leaf = Arc::new(MockLanguageModel::new(
            "test",
            vec![text_response("leaf", 1, 1).into()],
        ));
        let mut agent = Agent::new(leaf.clone());
        let observed = Arc::new(Mutex::new(Vec::new()));
        for level in 0..delegates {
            let max_steps = if tight_cap && level == 0 { 1 } else { 20 };
            agent = Agent::builder(delegation_model(json!({"prompt": "go"})))
                .stop_when(StopWhen::any([
                    StopWhen::step_count(max_steps),
                    StopWhen::has_tool_call("delegate"),
                ]))
                .tool(agent.as_tool("delegate", ""))
                .on_step_finish({
                    let observed = observed.clone();
                    move |step| {
                        observed
                            .lock()
                            .unwrap()
                            .extend_from_slice(step.tool_results())
                    }
                })
                .build()
                .unwrap();
        }
        agent.generate("go").await.unwrap();
        assert!(leaf.recorded_requests().is_empty());
        let observed = observed.lock().unwrap();
        assert_eq!(observed.len(), delegates);
        assert!(
            matches!(&observed[0].outcome, ToolOutcome::ExecutionFailed { message, .. } if message == expected)
        );
    }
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

#[test]
fn conversation_serialization_requires_explicit_opt_in_for_media_urls() {
    let private_url = "https://example.test/private?signature=secret-value";
    let conversation = Conversation::from_messages(vec![
        Message::user_parts([ContentPart::image_url("image/png", private_url)]).unwrap(),
    ]);
    assert!(matches!(
        conversation.to_json(),
        Err(ConversationError::MediaUrls)
    ));
    let error = serde_json::to_value(&conversation).unwrap_err();
    for diagnostic in [
        error.to_string(),
        format!("{error:?}"),
        format!("{conversation:?}"),
    ] {
        assert!(!diagnostic.contains("secret-value"));
    }
    let opted_in = conversation.to_json_allowing_media_urls().unwrap();
    assert!(opted_in.contains(private_url));
    let imported = Conversation::from_json(&opted_in).unwrap();
    assert!(matches!(
        imported.to_json(),
        Err(ConversationError::MediaUrls)
    ));
}

#[tokio::test]
async fn conversation_projects_opaque_history_for_the_actual_destination() {
    fn model_in_domain(model_id: &str, domain: &str) -> MockLanguageModel {
        let mut model = MockLanguageModel::new("test", vec![]);
        model.descriptor = ModelDescriptor::new(
            ProviderId::new("test").unwrap(),
            ModelId::new(model_id).unwrap(),
            ModelFamily::Language,
        )
        .with_protocol(ProtocolId::new("test.protocol").unwrap())
        .with_replay_domain(ReplayDomain::custom(ReplayDomainId::new(domain).unwrap()));
        model
    }
    let mut source = model_in_domain("source-model", "source-domain");
    let provenance = ProviderProvenance::from_scope(
        source.descriptor.scope(),
        source.descriptor.model().clone(),
    )
    .unwrap();
    let opaque = OpaqueProviderItem::new(
        provenance,
        "reasoning.encrypted",
        json!({"id": "private-opaque"}),
    )
    .unwrap();
    source.steps.get_mut().unwrap().push_back(
        LanguageResponse::completed(
            vec![
                ContentPart::text("first"),
                ContentPart::ProviderOpaque(opaque),
            ],
            LanguageCompletionReason::Stop,
            Usage::default(),
        )
        .unwrap()
        .into(),
    );
    let source = Arc::new(source);
    let mut conversation = Conversation::new();
    conversation.send(source.clone(), "first").await.unwrap();
    let snapshot = conversation.to_json().unwrap();
    assert!(!snapshot.contains("\"source\":"));

    let foreign = Arc::new(model_in_domain("foreign-model", "foreign-domain"));
    let foreign_agent = Agent::new(foreign.clone());
    let swapped = Agent::builder(source.clone())
        .prepare_step({
            let foreign = foreign.clone();
            move |_| PrepareStepResult::new().with_model(foreign.clone())
        })
        .build()
        .unwrap();
    for error in [
        conversation
            .send(foreign.clone(), "next")
            .await
            .unwrap_err(),
        conversation
            .send_with_agent(&foreign_agent, "next")
            .await
            .unwrap_err(),
        conversation
            .send_message_with_agent(&swapped, Message::user("next"))
            .await
            .unwrap_err(),
    ] {
        let projection = error
            .sensitive_source()
            .unwrap()
            .expose()
            .downcast_ref::<crate::HistoryProjectionError>()
            .unwrap();
        assert_eq!(projection.policy(), ProjectionPolicy::Strict);
        assert_eq!(
            projection.losses()[0].reason,
            crate::ProjectionLossReason::ForeignProviderOpaque
        );
        assert!(!format!("{error:?}").contains("private-opaque"));
    }
    assert!(foreign.recorded_requests().is_empty());
    assert_eq!(conversation.to_json().unwrap(), snapshot);

    let mut imported = Conversation::from_json(&snapshot).unwrap();
    let error = imported.send(source.clone(), "next").await.unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Unsupported);
    assert_eq!(source.recorded_requests().len(), 1);

    let mut appended = conversation.clone();
    appended.push(
        Message::assistant_parts([ContentPart::ProviderOpaque(
            OpaqueProviderItem::new(
                ProviderProvenance::from_scope(
                    foreign.descriptor.scope(),
                    foreign.descriptor.model().clone(),
                )
                .unwrap(),
                "reasoning.encrypted",
                json!({"id": "foreign-opaque"}),
            )
            .unwrap(),
        )])
        .unwrap(),
    );
    let error = appended.send(source.clone(), "next").await.unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Unsupported);
    assert_eq!(source.recorded_requests().len(), 1);

    let mut same_domain = model_in_domain("new-model", "source-domain");
    same_domain
        .steps
        .get_mut()
        .unwrap()
        .push_back(text_response("next", 1, 1).into());
    let same_domain = Arc::new(same_domain);
    conversation
        .send(same_domain.clone(), "next")
        .await
        .unwrap();
    assert!(
        same_domain.recorded_requests()[0]
            .messages
            .iter()
            .flat_map(Message::content)
            .any(|part| matches!(part.content(), ContentPart::ProviderOpaque(_)))
    );
}

#[test]
fn conversation_truncation_keeps_parallel_tool_messages_as_one_group() {
    let result = |id: &str| {
        Message::tool_result(ToolResult {
            call_id: id.into(),
            name: "lookup".into(),
            outcome: ToolOutcome::Success { value: json!(42) },
        })
    };
    let history = vec![
        Message::system("system"),
        Message::developer("developer"),
        Message::user("question"),
        Message::new(
            MessageRole::Assistant,
            [
                ContentPart::ToolCall(local_call("one", "lookup")),
                ContentPart::ToolCall(local_call("two", "lookup")),
            ],
        ),
        result("one"),
        result("two"),
        Message::assistant("answer"),
    ];
    for truncate in [Conversation::truncate, Conversation::truncate_keep_system] {
        for cap in [4, 5] {
            let mut conversation = Conversation::from_messages(history.clone());
            truncate(&mut conversation, cap);
            assert_eq!(
                conversation.messages(),
                [&history[..2], &history[6..]].concat()
            );
        }
        let mut conversation = Conversation::from_messages(history.clone());
        truncate(&mut conversation, 6);
        assert_eq!(
            conversation.messages(),
            [&history[..2], &history[3..]].concat()
        );
    }
}

#[test]
fn conversation_import_checks_limits_and_redacts_parse_diagnostics() {
    let invalid = r#"{"messages":[{"role":"private-message-role","content":[]}]}"#;
    let error = Conversation::from_json(invalid).unwrap_err();
    assert!(
        matches!(error, ConversationError::Json { kind: serde_json::error::Category::Data, line: 1, column } if column > 0)
    );
    assert!(!error.to_string().contains("private-message-role"));
    assert!(!format!("{error:?}").contains("private-message-role"));
    assert!(matches!(
        Conversation::from_json_with_limits(invalid, invalid.len() - 1, 8),
        Err(ConversationError::JsonTooLarge { .. })
    ));
    assert!(matches!(
        Conversation::from_json_with_limits(invalid, invalid.len(), 0),
        Err(ConversationError::TooManyMessages { maximum: 0 })
    ));
    let snapshot =
        Conversation::from_messages(vec![Message::user("first"), Message::assistant("second")])
            .to_json()
            .unwrap();
    assert_eq!(
        Conversation::from_json_with_limits(&snapshot, snapshot.len(), 2)
            .unwrap()
            .len(),
        2
    );
    assert!(matches!(
        Conversation::from_json_with_limits(&snapshot, snapshot.len(), 1),
        Err(ConversationError::TooManyMessages { maximum: 1 })
    ));
    let oversized = " ".repeat(4 * 1024 * 1024 + 1);
    assert!(matches!(
        Conversation::from_json(&oversized),
        Err(ConversationError::JsonTooLarge { maximum: 4_194_304 })
    ));
    let too_many_messages = Conversation::from_messages(vec![Message::user("x"); 2_049])
        .to_json()
        .unwrap();
    assert!(matches!(
        Conversation::from_json(&too_many_messages),
        Err(ConversationError::TooManyMessages { maximum: 2_048 })
    ));
}
