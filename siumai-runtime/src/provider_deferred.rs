//! Runtime-owned provider-deferred continuation state.
//!
//! Provider-deferred observations are staged during a model call and committed
//! only when an authoritative completed terminal arrives.

use std::collections::BTreeSet;
use std::fmt;

use serde::{Deserialize, Deserializer, Serialize};
use siumai_core::{OpaqueProviderItem, ProviderScope};
use thiserror::Error;

use crate::ModelTarget;

const MAX_CORRELATION_ID_BYTES: usize = 1_024;

#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct ProviderDeferredKey {
    scope: ProviderScope,
    correlation_id: String,
}

impl ProviderDeferredKey {
    fn new(scope: ProviderScope, correlation_id: String) -> Self {
        Self {
            scope,
            correlation_id,
        }
    }

    fn from_observation(observation: &ProviderDeferredObservation) -> Self {
        Self::new(
            observation.item.provenance().scope().clone(),
            observation.correlation_id.clone(),
        )
    }
}

/// One provider-deferred observation retained in a run report.
#[derive(Clone, PartialEq, Serialize)]
pub struct ProviderDeferredObservation {
    correlation_id: String,
    item: OpaqueProviderItem,
    resolved: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ProviderDeferredObservationWire {
    correlation_id: String,
    item: OpaqueProviderItem,
    resolved: bool,
}

impl<'de> Deserialize<'de> for ProviderDeferredObservation {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let wire = ProviderDeferredObservationWire::deserialize(deserializer)?;
        validate_correlation_id(&wire.correlation_id).map_err(serde::de::Error::custom)?;
        Ok(Self {
            correlation_id: wire.correlation_id,
            item: wire.item,
            resolved: wire.resolved,
        })
    }
}

impl ProviderDeferredObservation {
    fn new(correlation_id: String, item: OpaqueProviderItem, resolved: bool) -> Self {
        Self {
            correlation_id,
            item,
            resolved,
        }
    }

    pub fn correlation_id(&self) -> &str {
        &self.correlation_id
    }

    pub fn item(&self) -> &OpaqueProviderItem {
        &self.item
    }

    pub const fn is_resolved(&self) -> bool {
        self.resolved
    }

    fn key(&self) -> ProviderDeferredKey {
        ProviderDeferredKey::from_observation(self)
    }
}

impl fmt::Debug for ProviderDeferredObservation {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ProviderDeferredObservation")
            .field("scope", self.item.provenance().scope())
            .field("resolved", &self.resolved)
            .finish_non_exhaustive()
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub(crate) enum ProviderDeferredError {
    #[error("provider-deferred correlation id is empty, untrimmed, or exceeds limit")]
    InvalidCorrelationId,
    #[error("provider-deferred observation scope does not match active model scope")]
    ScopeMismatch,
    #[error("provider-deferred ledger contains duplicate correlation key")]
    DuplicateKey,
    #[error("provider-deferred key cannot be reopened after resolution")]
    ResolvedKeyReopened,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub(crate) struct ProviderDeferredLedger {
    observations: Vec<ProviderDeferredObservation>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ProviderDeferredLedgerWire {
    observations: Vec<ProviderDeferredObservation>,
}

impl<'de> Deserialize<'de> for ProviderDeferredLedger {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let wire = ProviderDeferredLedgerWire::deserialize(deserializer)?;
        let ledger = Self {
            observations: wire.observations,
        };
        ledger.validate().map_err(serde::de::Error::custom)?;
        Ok(ledger)
    }
}

impl ProviderDeferredLedger {
    pub(crate) fn observations(&self) -> &[ProviderDeferredObservation] {
        &self.observations
    }

    pub(crate) fn begin_step(&self, step: u32, target: &ModelTarget) -> ProviderDeferredStep {
        ProviderDeferredStep {
            step,
            target_scope: target.scope().clone(),
            operations: Vec::new(),
            error: None,
        }
    }

    pub(crate) fn pending_count(&self, scope: &ProviderScope) -> usize {
        self.observations
            .iter()
            .filter(|obs| !obs.resolved && obs.item.provenance().scope() == scope)
            .count()
    }

    fn validate(&self) -> Result<(), ProviderDeferredError> {
        let mut keys = BTreeSet::new();
        for observation in &self.observations {
            validate_correlation_id(&observation.correlation_id)?;
            if !keys.insert(observation.key()) {
                return Err(ProviderDeferredError::DuplicateKey);
            }
        }
        Ok(())
    }

    fn apply_observation(
        &mut self,
        correlation_id: String,
        item: OpaqueProviderItem,
    ) -> Result<(), ProviderDeferredError> {
        let key =
            ProviderDeferredKey::new(item.provenance().scope().clone(), correlation_id.clone());
        if let Some(existing) = self
            .observations
            .iter_mut()
            .find(|observation| observation.key() == key)
        {
            if existing.resolved {
                return Err(ProviderDeferredError::ResolvedKeyReopened);
            }
            existing.item = item;
        } else {
            self.observations.push(ProviderDeferredObservation::new(
                correlation_id,
                item,
                false,
            ));
        }
        Ok(())
    }

    fn resolve(&mut self, key: &ProviderDeferredKey) {
        if let Some(observation) = self
            .observations
            .iter_mut()
            .find(|observation| observation.key() == *key)
        {
            observation.resolved = true;
        }
    }
}

enum ProviderDeferredOperation {
    Observe {
        correlation_id: String,
        item: OpaqueProviderItem,
    },
    Resolve(ProviderDeferredKey),
}

/// Call-local provider-deferred staging area.
pub(crate) struct ProviderDeferredStep {
    step: u32,
    target_scope: ProviderScope,
    operations: Vec<ProviderDeferredOperation>,
    error: Option<ProviderDeferredError>,
}

impl ProviderDeferredStep {
    pub(crate) fn observe(&mut self, correlation_id: &str, item: &OpaqueProviderItem) {
        if self.error.is_some() {
            return;
        }
        if let Err(error) = validate_correlation_id(correlation_id) {
            self.error = Some(error);
            return;
        }
        if item.provenance().scope() != &self.target_scope {
            self.error = Some(ProviderDeferredError::ScopeMismatch);
            return;
        }

        self.operations.push(ProviderDeferredOperation::Observe {
            correlation_id: correlation_id.to_string(),
            item: item.clone(),
        });
    }

    pub(crate) fn resolve_provider_result(&mut self, correlation_id: &str) {
        if self.error.is_some() {
            return;
        }
        if let Err(error) = validate_correlation_id(correlation_id) {
            self.error = Some(error);
            return;
        }
        self.operations.push(ProviderDeferredOperation::Resolve(
            ProviderDeferredKey::new(self.target_scope.clone(), correlation_id.to_string()),
        ));
    }

    pub(crate) fn finish_completed(
        self,
        base: &ProviderDeferredLedger,
    ) -> Result<ProviderDeferredCommit, ProviderDeferredError> {
        if let Some(error) = self.error {
            return Err(error);
        }
        let mut ledger = base.clone();
        for operation in self.operations {
            match operation {
                ProviderDeferredOperation::Observe {
                    correlation_id,
                    item,
                } => ledger.apply_observation(correlation_id, item)?,
                ProviderDeferredOperation::Resolve(key) => ledger.resolve(&key),
            }
        }
        ledger.validate()?;
        let pending_count = ledger.pending_count(&self.target_scope);
        Ok(ProviderDeferredCommit {
            ledger,
            step: self.step,
            target_scope: self.target_scope,
            pending_count,
        })
    }
}

#[derive(Debug)]
pub(crate) struct ProviderDeferredCommit {
    ledger: ProviderDeferredLedger,
    step: u32,
    target_scope: ProviderScope,
    pending_count: usize,
}

impl ProviderDeferredCommit {
    pub(crate) fn into_parts(self) -> (ProviderDeferredLedger, u32, ProviderScope, usize) {
        (
            self.ledger,
            self.step,
            self.target_scope,
            self.pending_count,
        )
    }
}

fn validate_correlation_id(value: &str) -> Result<(), ProviderDeferredError> {
    if value.is_empty()
        || value.len() > MAX_CORRELATION_ID_BYTES
        || value.trim() != value
        || value.chars().any(char::is_control)
    {
        return Err(ProviderDeferredError::InvalidCorrelationId);
    }
    Ok(())
}
