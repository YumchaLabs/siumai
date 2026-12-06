use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Instant;

use siumai_core::Cancellation;

use super::{ToolEffect, ToolExecutionRequest};
use crate::IndeterminateEffect;
use crate::budget::DelegationBudget;

/// Run limits and the invocation waiting for this run's result, if it is delegated.
#[derive(Clone)]
pub(crate) struct Delegation {
    pub(crate) budget: DelegationBudget,
    caller: Option<ToolDispatch>,
}

impl Delegation {
    pub(crate) fn root(max_steps: u32, steps_used: u32) -> Self {
        Self {
            budget: DelegationBudget::root(max_steps, steps_used),
            caller: None,
        }
    }

    pub(crate) fn child(&self, max_steps: u32, caller: &ToolDispatch) -> Option<Self> {
        Some(Self {
            budget: self.budget.child(max_steps)?,
            caller: Some(caller.clone()),
        })
    }

    pub(crate) fn deadline(&self) -> Option<Instant> {
        self.caller.as_ref().and_then(ToolDispatch::deadline)
    }

    pub(crate) fn start_attempt(
        &self,
        request: &ToolExecutionRequest,
        deadline: Option<Instant>,
        override_cancellation: Option<Cancellation>,
    ) -> ToolDispatch {
        let mut overrides = self
            .caller
            .as_ref()
            .map_or_else(Vec::new, |caller| caller.0.overrides.clone());
        overrides.extend(override_cancellation);
        let effect = (request.effect() == ToolEffect::SideEffecting).then(|| {
            (
                request.call_id().to_owned(),
                request.binding_identity().fingerprint.clone(),
            )
        });
        let dispatch = ToolDispatch(Arc::new(Dispatch {
            deadline,
            overrides,
            effect,
            progress: Mutex::default(),
        }));
        if let Some(caller) = &self.caller {
            caller.progress().children.push(dispatch.clone());
        }
        dispatch
    }

    pub(crate) fn finish_attempt(&self, dispatch: &ToolDispatch) {
        if let Some(caller) = &self.caller {
            caller
                .progress()
                .children
                .retain(|child| !Arc::ptr_eq(&child.0, &dispatch.0));
        }
    }
}

#[derive(Clone)]
pub(crate) struct ToolDispatch(Arc<Dispatch>);

struct Dispatch {
    deadline: Option<Instant>,
    overrides: Vec<Cancellation>,
    effect: Option<(String, String)>,
    progress: Mutex<Progress>,
}

#[derive(Default)]
struct Progress {
    state: DispatchState,
    children: Vec<ToolDispatch>,
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum DispatchState {
    #[default]
    Waiting,
    Started,
    Interrupted,
}

impl ToolDispatch {
    fn progress(&self) -> MutexGuard<'_, Progress> {
        self.0
            .progress
            .lock()
            .unwrap_or_else(|error| error.into_inner())
    }

    pub(crate) fn deadline(&self) -> Option<Instant> {
        self.0.deadline
    }

    pub(crate) fn started(&self) {
        self.progress().state = DispatchState::Started;
    }

    // The blocking body acquires dispatch ownership only after a worker starts it.
    pub(crate) fn defer_to_worker(&self) {
        self.progress().state = DispatchState::Waiting;
    }

    pub(crate) fn start_worker(&self, cancellation: &Cancellation) -> bool {
        let mut progress = self.progress();
        if progress.state != DispatchState::Waiting
            || cancellation.is_cancelled()
            || self.0.overrides.iter().any(Cancellation::is_cancelled)
            || self
                .deadline()
                .is_some_and(|deadline| Instant::now() >= deadline)
        {
            return false;
        }
        progress.state = DispatchState::Started;
        true
    }

    pub(crate) fn was_started(&self) -> bool {
        self.progress().state == DispatchState::Started
    }

    pub(crate) fn interrupt(&self, reason: &'static str) -> Option<IndeterminateEffect> {
        let (started, children) = {
            let mut progress = self.progress();
            let started = progress.state == DispatchState::Started;
            progress.state = DispatchState::Interrupted;
            (started, std::mem::take(&mut progress.children))
        };
        // A parent may stop waiting before an active child can return its own error.
        let mut evidence = None;
        for child in children {
            evidence = child.interrupt(reason).or(evidence);
        }
        evidence.or_else(|| if started { self.effect(reason) } else { None })
    }

    pub(crate) fn effect(&self, reason: &'static str) -> Option<IndeterminateEffect> {
        let (call_id, binding_fingerprint) = self.0.effect.as_ref()?;
        Some(IndeterminateEffect {
            call_id: call_id.clone(),
            binding_fingerprint: binding_fingerprint.clone(),
            reason: reason.to_owned(),
        })
    }
}
