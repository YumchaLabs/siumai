//! Step preparation and ordered candidate selection.

use std::collections::HashSet;
use std::sync::Arc;
use std::time::Instant;

use futures::future::BoxFuture;
use serde_json::Value;
use siumai_core::fallback::failover_interrupted;
use siumai_core::{
    CallOptions, Error, ErrorKind, FallbackEvent, FallbackPlan, LanguageModel, LanguageRequest,
    Message, PartialLanguageOutput, ProviderOptionPatch, RouteId, ToolChoice,
};
use tracing::Instrument;

use crate::call::{validate_request, validate_tool_suppression};
use crate::history::project_history_from;
use crate::sdk::{merge_generation, validate_instructions};
use crate::step_options::invalid_provider_option;
use crate::tool::{ToolSet, prepare_visible_tool_catalog};
use crate::{
    ModelTransitionOutcome, ModelTransitionRecord, PrepareStepContext, PrepareStepResult,
    ProjectionScope, RunEvent, RunTimeoutKind, StepOptions, StepStartEvent,
};

use super::model_step::{InFlightStep, invoke};
use super::{
    Halt, RepairDefaults, RunEngine, RunMode, WaitResult, checked_deadline, classify_deadline,
    wait_for,
};

const MAX_FALLBACK_DEPTH: usize = 16;

pub(super) enum CandidateHalt {
    Halt(Halt),
    RouteViolation(Error),
}

impl From<CandidateHalt> for Halt {
    fn from(halt: CandidateHalt) -> Self {
        match halt {
            CandidateHalt::Halt(halt) => halt,
            CandidateHalt::RouteViolation(error) => error.into(),
        }
    }
}

impl From<Halt> for CandidateHalt {
    fn from(halt: Halt) -> Self {
        Self::Halt(halt)
    }
}

fn first_leaf_candidate(mut model: Arc<dyn LanguageModel>) -> Arc<dyn LanguageModel> {
    for _ in 0..MAX_FALLBACK_DEPTH {
        let next = model
            .fallback_plan()
            .filter(|plan| !plan.candidates().is_empty())
            .map(|plan| Arc::clone(&plan.candidates()[0]));
        let Some(next) = next else {
            break;
        };
        model = next;
    }
    model
}

struct PreparedStep {
    index: u32,
    request: LanguageRequest,
    tools: ToolSet,
    instructions: Vec<Message>,
    primary: Arc<dyn LanguageModel>,
    step_options: StepOptions,
    provider_options: Vec<ProviderOptionPatch>,
    raw_provider_options: Vec<Value>,
    inherited_options: Option<CallOptions>,
    suppressed: bool,
    is_repair: bool,
    replaced_messages: bool,
    deadline: Instant,
    step_span: tracing::Span,
}

impl<T> RunEngine<T> {
    pub(super) async fn begin_step(&mut self) -> Result<InFlightStep, Halt> {
        self.check_active()?;
        self.report
            .budget
            .check_before_model_step(&self.config.budget)?;
        let index = self.report.budget.model_steps();
        let mut budget = self.report.budget.clone();
        budget.charge_model_step(&self.config.budget)?;

        let overrides = self.prepare_overrides(index).await?;
        let model = overrides
            .model
            .clone()
            .unwrap_or_else(|| self.step_model().clone());
        let plan = model
            .fallback_plan()
            .filter(|plan| !plan.candidates().is_empty());
        let primary = first_leaf_candidate(Arc::clone(&model));
        let step_span = tracing::info_span!(
            "siumai.agent.step",
            step = index,
            is_repair = self.repair.is_some(),
            provider = %primary.provider_id(),
            model = %primary.model_id(),
            status = tracing::field::Empty,
        );
        let step = self.prepare_step(index, overrides, Arc::clone(&primary), step_span.clone())?;
        let options = step.inherited_options.as_ref().unwrap_or(&self.options);
        if plan.is_some() && (step.is_repair || options.tools_disabled()) {
            validate_fallback_tool_suppression(model.as_ref(), 0, &mut HashSet::new())?;
        }
        if let Some(repair) = &self.repair {
            self.events
                .emit(RunEvent::RepairStarted {
                    attempt: index,
                    failure: repair.prompt.initial_failure().kind(),
                })
                .await;
        }
        let event = StepStartEvent {
            index,
            descriptor: primary.descriptor().clone(),
            route: primary.route_id().cloned(),
            is_repair: step.is_repair,
        };
        if let Some(hook) = &self.config.callbacks.step_start {
            hook(&event);
        }
        self.events
            .emit(RunEvent::StepStarted {
                index,
                descriptor: event.descriptor,
                route: event.route,
                is_repair: event.is_repair,
            })
            .await;

        let flight_result = async {
            if let Some(plan) = plan {
                self.try_candidates(&step, plan, 0, false, false).await
            } else {
                self.ensure_allowed_route(model.route_id())
                    .map_err(Halt::from)?;
                self.attempt_candidate(&step, &model, 0, None, false).await
            }
            .map_err(Halt::from)
        }
        .instrument(step_span.clone())
        .await;
        let mut flight = match flight_result {
            Ok(flight) => flight,
            Err(halt) => {
                step_span.record(
                    "status",
                    match &halt {
                        Halt::Stop(_) => "stopped",
                        Halt::Failed(_) => "failed",
                    },
                );
                return Err(halt);
            }
        };
        if let Some(mut transition) = flight.pending_transition.take() {
            transition.outcome = ModelTransitionOutcome::Applied;
            self.record_transition(transition).await;
        }
        Ok(flight)
    }

    fn step_model(&self) -> &Arc<dyn LanguageModel> {
        self.repair
            .as_ref()
            .map_or(&self.model, |repair| &repair.defaults.model)
    }

    fn step_instructions(&self) -> &[Message] {
        self.repair
            .as_ref()
            .map_or(&self.config.instructions, |repair| {
                &repair.defaults.instructions
            })
    }

    async fn prepare_overrides(&self, index: u32) -> Result<PrepareStepResult, Halt> {
        let Some(hook) = &self.config.prepare_step else {
            return Ok(PrepareStepResult::default());
        };
        let context = PrepareStepContext {
            step_index: index,
            messages: self.report.messages.clone(),
            instructions: self.step_instructions().to_vec(),
            steps: self.report.steps.clone(),
            model_descriptor: self.step_model().descriptor().clone(),
            route: self.step_model().route_id().cloned(),
            is_repair: self.repair.is_some(),
            cancellation: self.cancellation.clone(),
        };
        match wait_for(
            hook(context),
            &self.cancellation,
            self.deadline,
            RunTimeoutKind::Total,
        )
        .await
        {
            WaitResult::Ready(value) => value.map_err(Halt::from),
            WaitResult::TimedOut(kind) => Err(Halt::timeout(kind, None)),
            WaitResult::Cancelled => Err(Halt::cancelled()),
        }
    }

    fn prepare_step(
        &self,
        index: u32,
        overrides: PrepareStepResult,
        primary: Arc<dyn LanguageModel>,
        step_span: tracing::Span,
    ) -> Result<PreparedStep, Error> {
        let is_repair = self.repair.is_some();
        let instructions = overrides
            .instructions
            .unwrap_or_else(|| self.step_instructions().to_vec());
        validate_instructions(&instructions)?;
        let replaced_messages = overrides.messages.is_some();
        let messages = overrides
            .messages
            .unwrap_or_else(|| self.report.messages.clone());
        let mut generation = self
            .repair
            .as_ref()
            .map_or(&self.request.generation, |repair| {
                &repair.defaults.generation
            })
            .clone();
        if let Some(overrides) = overrides.generation {
            merge_generation(&mut generation, overrides);
        }
        let mut choice = overrides
            .tool_choice
            .or_else(|| self.request.tool_choice.clone());
        let suppressed =
            is_repair || self.options.tools_disabled() || choice == Some(ToolChoice::None);
        let (tools, specs) = if suppressed {
            choice = Some(ToolChoice::None);
            (ToolSet::default(), Vec::new())
        } else {
            self.active_tools(overrides.active_tools)?
        };
        let mut request = LanguageRequest::new(messages)
            .with_generation(generation)
            .with_tools(specs);
        request.tool_choice = choice;
        validate_request(&request)?;

        let inherited_options = self
            .repair
            .as_ref()
            .filter(|_| overrides.model.is_none() && overrides.provider_options.is_none())
            .map(|repair| repair.defaults.options.clone());
        let (provider_options, raw_provider_options) =
            if inherited_options.is_some() || overrides.provider_options.is_some() {
                (Vec::new(), Vec::new())
            } else {
                let typed = self
                    .config
                    .provider_options
                    .iter()
                    .map(|option| option.patch(primary.as_ref()))
                    .collect::<Result<_, _>>()?;
                (typed, self.config.raw_provider_options.clone())
            };
        let step_options = overrides
            .provider_options
            .unwrap_or_else(|| self.config.step_options.clone());
        let deadline = checked_deadline(Instant::now(), self.config.budget.timeouts().model_step())
            .map_or(self.deadline, |deadline| deadline.min(self.deadline));
        Ok(PreparedStep {
            index,
            request,
            tools,
            instructions,
            primary,
            step_options,
            provider_options,
            raw_provider_options,
            inherited_options,
            suppressed,
            is_repair,
            replaced_messages,
            deadline,
            step_span,
        })
    }

    fn active_tools(
        &self,
        names: Option<Vec<String>>,
    ) -> Result<(ToolSet, Vec<siumai_core::ToolSpec>), Error> {
        let names = if let Some(visibility) = &self.visibility {
            Some(visibility.restrict(names))
        } else {
            names
        };
        let allowed = |name: &str| {
            names
                .as_ref()
                .is_none_or(|names| names.iter().any(|item| item == name))
        };
        let tools = if names.is_some() {
            ToolSet::from_bindings(
                self.tools
                    .bindings()
                    .filter(|binding| allowed(binding.name()))
                    .cloned(),
            )
            .map_err(|error| {
                Error::invalid_input("invalid active tool catalog").with_source(error)
            })?
        } else {
            self.tools.clone()
        };
        let specs = self
            .request
            .tools
            .iter()
            .filter(|spec| allowed(spec.name()))
            .cloned()
            .collect();
        let visible = prepare_visible_tool_catalog(specs, &tools).map_err(|error| {
            Error::invalid_input("invalid visible tool catalog").with_source(error)
        })?;
        Ok((tools, visible.specs().to_vec()))
    }

    async fn attempt_candidate(
        &mut self,
        step: &PreparedStep,
        candidate: &Arc<dyn LanguageModel>,
        attempt: usize,
        fallback_options: Option<(FallbackPlan<'_>, bool)>,
        record_all: bool,
    ) -> Result<InFlightStep, CandidateHalt> {
        self.check_active()?;
        // A failed candidate can settle partial usage before a fallback attempt.
        if self.report.budget.model_steps() > step.index {
            self.report
                .budget
                .check_before_model_step(&self.config.budget)
                .map_err(Halt::from)?;
        }
        let mut transition = ModelTransitionRecord {
            step: step.index,
            attempt,
            source: self.report.history_source.clone(),
            target: candidate.descriptor().clone(),
            route: candidate.route_id().cloned(),
            policy: self.config.projection_policy,
            scope: ProjectionScope::PortableOnly,
            outcome: ModelTransitionOutcome::Rejected,
            losses: Vec::new(),
        };
        let projected = project_history_from(
            step.request.clone(),
            self.report.history_source.as_ref(),
            candidate.descriptor(),
            self.config.projection_policy,
        );
        let (mut request, scope, losses) = match projected {
            Ok(projected) => projected.into_parts(),
            Err(error) => {
                transition.scope = error.scope();
                transition.losses = error.losses().to_vec();
                self.record_transition(transition).await;
                return Err(Halt::from(
                    Error::unsupported("history is incompatible with the selected model")
                        .with_source(error),
                )
                .into());
            }
        };
        transition.scope = scope;
        transition.losses = losses;
        let transcript = request.messages.clone();
        request
            .messages
            .splice(..0, step.instructions.iter().cloned());
        if let Some(repair) = &self.repair {
            repair.prompt.append_messages(&mut request.messages);
        }
        let prepared =
            self.prepare_candidate(step, candidate.as_ref(), fallback_options, &mut request);
        let (options, wire) = match prepared {
            Ok(prepared) => prepared,
            Err(error) => {
                self.record_transition(transition).await;
                return Err(Halt::from(error).into());
            }
        };
        if self.report.budget.model_steps() == step.index {
            self.delegation.budget.charge_step().map_err(Halt::from)?;
            self.report
                .budget
                .charge_model_step(&self.config.budget)
                .map_err(Halt::from)?;
        }
        let repair_defaults = (wire.is_some()
            && !step.is_repair
            && self.output.repair_policy() == crate::RepairPolicy::OneAttempt)
            .then(|| RepairDefaults {
                model: candidate.clone(),
                instructions: step.instructions.clone(),
                generation: request.generation.clone(),
                options: options.clone(),
            });
        let result = invoke(
            self.mode,
            candidate.as_ref(),
            request,
            options,
            self.deadline,
            step.deadline,
        )
        .await;
        if let Ok(call) = &result {
            (transition.target, transition.route) = call.execution_identity(candidate.as_ref());
            self.ensure_allowed_route(transition.route.as_ref())?;
        }
        let pending_transition = (record_all
            || transition.source.as_ref() != Some(&transition.target)
            || !transition.losses.is_empty())
        .then_some(transition);
        let call = match result {
            Ok(call) => call,
            Err(halt) => {
                return Err(self
                    .fail_candidate(step.index, pending_transition, halt)
                    .await);
            }
        };
        Ok(InFlightStep {
            call,
            pending_transition,
            wire,
            transcript,
            tools: step.tools.clone(),
            index: step.index,
            suppressed: step.suppressed,
            is_repair: step.is_repair,
            replaced_messages: step.replaced_messages,
            repair_defaults,
            step_span: step.step_span.clone(),
        })
    }

    async fn probe_candidate(
        &mut self,
        flight: InFlightStep,
    ) -> Result<InFlightStep, CandidateHalt> {
        match flight.call.probe_stream(self.stream_timing()).await {
            Ok(call) => Ok(InFlightStep { call, ..flight }),
            Err(halt) => Err(self
                .fail_candidate(flight.index, flight.pending_transition, halt)
                .await),
        }
    }

    async fn fail_candidate(
        &mut self,
        index: u32,
        transition: Option<ModelTransitionRecord>,
        halt: Halt,
    ) -> CandidateHalt {
        if let Some(mut transition) = transition {
            transition.outcome = ModelTransitionOutcome::Failed(halt.kind());
            self.record_transition(transition).await;
        }
        if let Halt::Failed(error) = &halt
            && !error.is_pre_output_stream_failure()
        {
            let usage = error
                .partial()
                .map(PartialLanguageOutput::usage)
                .cloned()
                .unwrap_or_default();
            if let Err(limit) = self.record_usage(&usage) {
                return limit.into();
            }
            self.events
                .emit(RunEvent::Usage { step: index, usage })
                .await;
        }
        halt.into()
    }

    fn prepare_candidate(
        &self,
        step: &PreparedStep,
        candidate: &dyn LanguageModel,
        fallback_options: Option<(FallbackPlan<'_>, bool)>,
        request: &mut LanguageRequest,
    ) -> Result<(CallOptions, Option<crate::PreparedWireSchema>), Error> {
        let options = if let Some(options) = &step.inherited_options {
            options.clone()
        } else {
            let mut options = step
                .step_options
                .apply(candidate, self.options.clone())?
                .prepend_provider_options(step.provider_options.iter().cloned())
                .map_err(invalid_provider_option)?;
            for raw in &step.raw_provider_options {
                options = options
                    .with_raw_provider_options_for(step.primary.as_ref(), raw.clone())
                    .map_err(invalid_provider_option)?;
            }
            options
        };
        let tools_disabled = step.is_repair || options.tools_disabled();
        let options = options.with_tools_disabled(tools_disabled);
        validate_tool_suppression(candidate, &options)?;
        let options = if let Some((plan, strip_mismatched)) = fallback_options {
            plan.options_for_candidate(candidate, options, strip_mismatched)?
        } else {
            options
                .provider_options_for(candidate)
                .map_err(invalid_provider_option)?;
            options
        };
        let wire = self
            .output
            .prepare_wire(request, candidate.structured_output_schema_rules())?;
        validate_request(request)?;
        Ok((options, wire))
    }

    async fn record_transition(&mut self, transition: ModelTransitionRecord) {
        self.events
            .emit(RunEvent::ModelTransition {
                transition: Box::new(transition.clone()),
            })
            .await;
        self.report.model_transitions.push(transition);
    }
}

impl<T> RunEngine<T> {
    pub(super) fn ensure_allowed_route(
        &self,
        route: Option<&RouteId>,
    ) -> Result<(), CandidateHalt> {
        if let Some(allowed) = &self.config.allowed_route
            && route.is_some_and(|actual| actual != allowed)
        {
            return Err(CandidateHalt::RouteViolation(Error::new(
                ErrorKind::Configuration,
                "candidate model route does not match the authorized route",
            )));
        }
        Ok(())
    }

    fn try_candidates<'a>(
        &'a mut self,
        step: &'a PreparedStep,
        plan: FallbackPlan<'a>,
        depth: usize,
        record_all_outer: bool,
        strip_mismatched_outer: bool,
    ) -> BoxFuture<'a, Result<InFlightStep, CandidateHalt>> {
        Box::pin(async move {
            if depth >= MAX_FALLBACK_DEPTH {
                return Err(CandidateHalt::Halt(
                    Error::invalid_input("model fallback plan exceeds maximum nesting depth")
                        .into(),
                ));
            }
            let candidates = plan.candidates();
            let total_candidates = candidates.len();
            if total_candidates > siumai_core::fallback::MAX_FALLBACK_CANDIDATES {
                return Err(CandidateHalt::Halt(
                    Error::invalid_input("model fallback plan exceeds the candidate limit").into(),
                ));
            }
            let probe_stream = matches!(self.mode, RunMode::Stream)
                && plan.fail_over_on_pre_output_stream_errors();
            let record_all = record_all_outer || total_candidates > 1;
            for (attempt, candidate) in candidates.iter().enumerate() {
                let strip_mismatched = strip_mismatched_outer
                    || (attempt > 0 && plan.strip_mismatched_provider_options());
                let (result, already_probed) = if let Some(nested_plan) = candidate
                    .fallback_plan()
                    .filter(|nested| !nested.candidates().is_empty())
                {
                    let nested = self
                        .try_candidates(step, nested_plan, depth + 1, record_all, strip_mismatched)
                        .await;
                    (nested, nested_plan.fail_over_on_pre_output_stream_errors())
                } else {
                    self.ensure_allowed_route(candidate.route_id())?;
                    let leaf = self
                        .attempt_candidate(
                            step,
                            candidate,
                            attempt,
                            Some((plan, strip_mismatched)),
                            record_all,
                        )
                        .await;
                    (leaf, false)
                };
                let attempt_result = match result {
                    Ok(flight) if probe_stream && !already_probed => {
                        self.probe_candidate(flight).await
                    }
                    result => result,
                };
                self.events.check_startup_budget()?;
                let halt = match attempt_result {
                    Ok(prepared) => {
                        if plan.observer().is_some() {
                            plan.observe(FallbackEvent::Succeeded {
                                attempt,
                                total_candidates,
                                provider: candidate.provider_id().clone(),
                                model: candidate.model_id().clone(),
                                failed_attempts: attempt,
                            });
                        }
                        return Ok(prepared);
                    }
                    Err(CandidateHalt::RouteViolation(error)) => {
                        return Err(CandidateHalt::RouteViolation(error));
                    }
                    Err(CandidateHalt::Halt(halt)) => halt,
                };
                let next = candidates.get(attempt + 1);
                let halt = match (halt, next) {
                    (Halt::Failed(mut error), Some(next)) if plan.allows_failover(&error) => {
                        if plan.observer().is_some() {
                            plan.observe(FallbackEvent::AttemptFailed {
                                attempt,
                                total_candidates,
                                provider: candidate.provider_id().clone(),
                                model: candidate.model_id().clone(),
                                next_provider: next.provider_id().clone(),
                                next_model: next.model_id().clone(),
                                error_kind: error.kind(),
                            });
                        }
                        let (deadline, kind) = classify_deadline(
                            self.deadline,
                            Some(step.deadline),
                            RunTimeoutKind::ModelStep,
                        );
                        if self.cancellation.is_cancelled() {
                            failover_interrupted(
                                Error::cancelled("run was cancelled before fallback"),
                                error,
                            )
                            .into()
                        } else if Instant::now() >= deadline {
                            Halt::timeout(kind, error.take_partial())
                        } else {
                            continue;
                        }
                    }
                    (halt, _) => halt,
                };
                if plan.observer().is_some() {
                    plan.observe(FallbackEvent::Exhausted {
                        attempts: attempt + 1,
                        total_candidates,
                        last_provider: candidate.provider_id().clone(),
                        last_model: candidate.model_id().clone(),
                        last_error_kind: halt.kind(),
                    });
                }
                return Err(CandidateHalt::Halt(halt));
            }
            Err(CandidateHalt::Halt(
                Error::new(
                    ErrorKind::Internal,
                    "model fallback plan contained no candidates",
                )
                .into(),
            ))
        })
    }
}

fn validate_fallback_tool_suppression(
    model: &dyn LanguageModel,
    depth: usize,
    visited: &mut HashSet<(*const (), usize)>,
) -> Result<(), Error> {
    if !visited.insert((std::ptr::from_ref(model).cast::<()>(), depth)) {
        return Ok(());
    }
    if let Some(plan) = model
        .fallback_plan()
        .filter(|plan| !plan.candidates().is_empty())
    {
        if depth >= MAX_FALLBACK_DEPTH {
            return Err(Error::invalid_input(
                "model fallback plan exceeds maximum nesting depth",
            ));
        }
        if plan.candidates().len() > siumai_core::fallback::MAX_FALLBACK_CANDIDATES {
            return Err(Error::invalid_input(
                "model fallback plan exceeds the candidate limit",
            ));
        }
        for candidate in plan.candidates() {
            validate_fallback_tool_suppression(candidate.as_ref(), depth + 1, visited)?;
        }
        Ok(())
    } else {
        validate_tool_suppression(model, &CallOptions::default().with_tools_disabled(true))
    }
}
