//! Step preparation and ordered candidate selection.

use std::collections::HashSet;
use std::sync::Arc;
use std::time::Instant;

use futures::future::BoxFuture;
use siumai_core::fallback::failover_interrupted;
use siumai_core::{
    CallOptions, Error, ErrorKind, FallbackEvent, FallbackPlan, LanguageModel, LanguageRequest,
    Message, PartialLanguageOutput, ProviderOptionPatch, RouteId, ToolChoice,
};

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
use super::{Halt, RepairDefaults, RunEngine, RunMode, WaitResult, checked_deadline, wait_for};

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

fn first_leaf_candidate(mut model: &dyn LanguageModel) -> &dyn LanguageModel {
    for _ in 0..MAX_FALLBACK_DEPTH {
        let Some(plan) = model
            .fallback_plan()
            .filter(|plan| !plan.candidates().is_empty())
        else {
            break;
        };
        model = plan.candidates()[0].as_ref();
    }
    model
}

struct PreparedStep {
    index: u32,
    request: LanguageRequest,
    tools: ToolSet,
    instructions: Vec<Message>,
    step_options: StepOptions,
    provider_options: Vec<ProviderOptionPatch>,
    inherited_options: Option<CallOptions>,
    suppressed: bool,
    is_repair: bool,
    deadline: Instant,
}

impl<T> RunEngine<T> {
    pub(super) async fn begin_step(&mut self) -> Result<InFlightStep, Halt> {
        self.check_active()?;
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
        let primary = first_leaf_candidate(model.as_ref());
        let step = self.prepare_step(index, overrides, primary)?;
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

        if let Some(plan) = plan {
            self.try_candidates(&step, plan, 0, false, false)
                .await
                .map_err(Halt::from)
        } else {
            self.ensure_allowed_route(model.route_id())
                .map_err(Halt::from)?;
            self.attempt_candidate(&step, &model, 0, None, false)
                .await
                .map_err(Halt::from)
        }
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
        primary: &dyn LanguageModel,
    ) -> Result<PreparedStep, Error> {
        let is_repair = self.repair.is_some();
        let instructions = overrides
            .instructions
            .unwrap_or_else(|| self.step_instructions().to_vec());
        validate_instructions(&instructions)?;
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
        let provider_options =
            if inherited_options.is_some() || overrides.provider_options.is_some() {
                Vec::new()
            } else {
                self.config
                    .provider_options
                    .iter()
                    .map(|option| option.patch(primary))
                    .collect::<Result<_, _>>()?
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
            step_options,
            provider_options,
            inherited_options,
            suppressed,
            is_repair,
            deadline,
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
        let mut transition = ModelTransitionRecord {
            step: step.index,
            attempt,
            source: self.history_source.clone(),
            target: candidate.descriptor().clone(),
            route: candidate.route_id().cloned(),
            policy: self.config.projection_policy,
            scope: ProjectionScope::PortableOnly,
            outcome: ModelTransitionOutcome::Rejected,
            losses: Vec::new(),
        };
        let projected = project_history_from(
            step.request.clone(),
            self.history_source.as_ref(),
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
        let probe_stream = matches!(self.mode, RunMode::Stream)
            && fallback_options
                .is_some_and(|(plan, _)| plan.fail_over_on_pre_output_stream_errors());
        let result = match result {
            Ok(call) if probe_stream => {
                self.ensure_allowed_route(call.actual_route())?;
                call.probe_stream(self.stream_timing()).await
            }
            result => result,
        };
        transition.outcome = match &result {
            Ok(call) => {
                (transition.target, transition.route) = call.execution_identity(candidate.as_ref());
                self.ensure_allowed_route(transition.route.as_ref())?;
                ModelTransitionOutcome::Applied
            }
            Err(halt) => ModelTransitionOutcome::Failed(halt.kind()),
        };
        if record_all
            || transition.source.as_ref() != Some(&transition.target)
            || !transition.losses.is_empty()
        {
            self.record_transition(transition).await;
        }
        if let Err(Halt::Failed(error)) = &result
            && !error.is_pre_output_stream_failure()
        {
            let usage = error
                .partial()
                .map(PartialLanguageOutput::usage)
                .cloned()
                .unwrap_or_default();
            self.record_usage(&usage)?;
            self.events
                .emit(RunEvent::Usage {
                    step: step.index,
                    usage,
                })
                .await;
        }
        result
            .map_err(CandidateHalt::from)
            .map(|call| InFlightStep {
                call,
                wire,
                transcript,
                tools: step.tools.clone(),
                index: step.index,
                suppressed: step.suppressed,
                is_repair: step.is_repair,
                repair_defaults,
            })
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
            step.step_options
                .apply(candidate, self.options.clone())?
                .prepend_provider_options(step.provider_options.iter().cloned())
                .map_err(invalid_provider_option)?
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
                let attempt_result = if let Some(nested_plan) = candidate
                    .fallback_plan()
                    .filter(|nested| !nested.candidates().is_empty())
                {
                    let nested = self
                        .try_candidates(step, nested_plan, depth + 1, record_all, strip_mismatched)
                        .await;
                    match nested {
                        Ok(prepared)
                            if probe_stream
                                && !nested_plan.fail_over_on_pre_output_stream_errors() =>
                        {
                            prepared
                                .probe_stream(self.stream_timing())
                                .await
                                .map_err(CandidateHalt::from)
                        }
                        nested => nested,
                    }
                } else {
                    self.ensure_allowed_route(candidate.route_id())?;
                    self.attempt_candidate(
                        step,
                        candidate,
                        attempt,
                        Some((plan, strip_mismatched)),
                        record_all,
                    )
                    .await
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
                    (Halt::Failed(error), Some(next)) if plan.allows_failover(&error) => {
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
                        if self.cancellation.is_cancelled() {
                            failover_interrupted(
                                Error::cancelled("run was cancelled before fallback"),
                                error,
                            )
                            .into()
                        } else if Instant::now() >= step.deadline {
                            if error.is_pre_output_stream_failure() {
                                failover_interrupted(
                                    Error::new(
                                        ErrorKind::Timeout,
                                        "run deadline elapsed before fallback",
                                    ),
                                    error,
                                )
                                .into()
                            } else {
                                let kind = if step.deadline == self.deadline {
                                    RunTimeoutKind::Total
                                } else {
                                    RunTimeoutKind::ModelStep
                                };
                                Halt::timeout(kind, error.partial().cloned())
                            }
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
