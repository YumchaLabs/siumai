//! Runtime-owned provider-deferred continuation state.
//!
//! Provider-deferred observations are staged during a model call and committed
//! only when an authoritative completed terminal arrives.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use serde::{Deserialize, Deserializer, Serialize};
use siumai_core::{
    DEFAULT_OPAQUE_COLLECTION_BYTE_LIMIT, ModelDescriptor, OpaqueProviderItem, ProviderScope,
};
use thiserror::Error;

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
    #[error("provider-deferred staging exceeds the {maximum}-byte limit")]
    StagingTooLarge { maximum: usize },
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

    pub(crate) fn begin_step(&self, step: u32, target: &ModelDescriptor) -> ProviderDeferredStep {
        ProviderDeferredStep {
            step,
            target_scope: target.scope().clone(),
            changes: BTreeMap::new(),
            staged_bytes: 0,
            observed_count: 0,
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
}

#[derive(Default)]
struct StagedChange {
    observation: Option<(usize, OpaqueProviderItem)>,
    resolve_before_observation: bool,
    resolve_after_observation: bool,
}

/// Call-local provider-deferred staging area.
pub(crate) struct ProviderDeferredStep {
    step: u32,
    target_scope: ProviderScope,
    changes: BTreeMap<String, StagedChange>,
    staged_bytes: usize,
    observed_count: usize,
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

        let existing = self.changes.get(correlation_id);
        if existing.is_some_and(|change| change.resolve_after_observation) {
            self.error = Some(ProviderDeferredError::ResolvedKeyReopened);
            return;
        }
        let (added, replaced) = match existing {
            Some(change) => (
                0,
                change
                    .observation
                    .as_ref()
                    .map_or(0, |(_, item)| item.encoded_json_bytes()),
            ),
            None => (staged_key_bytes(correlation_id), 0),
        };
        if !self.update_staged_bytes(added + item.encoded_json_bytes(), replaced) {
            return;
        }
        if let Some(change) = self.changes.get_mut(correlation_id) {
            if let Some((_, previous)) = &mut change.observation {
                previous.clone_from(item);
                return;
            }
            change.observation = Some((self.observed_count, item.clone()));
        } else {
            self.changes.insert(
                correlation_id.to_string(),
                StagedChange {
                    observation: Some((self.observed_count, item.clone())),
                    ..StagedChange::default()
                },
            );
        }
        self.observed_count += 1;
    }

    pub(crate) fn resolve_provider_result(&mut self, correlation_id: &str) {
        if self.error.is_some() {
            return;
        }
        if let Err(error) = validate_correlation_id(correlation_id) {
            self.error = Some(error);
            return;
        }
        if let Some(change) = self.changes.get_mut(correlation_id) {
            if change.observation.is_some() {
                change.resolve_after_observation = true;
            } else {
                change.resolve_before_observation = true;
            }
        } else if self.update_staged_bytes(staged_key_bytes(correlation_id), 0) {
            self.changes.insert(
                correlation_id.to_string(),
                StagedChange {
                    resolve_before_observation: true,
                    ..StagedChange::default()
                },
            );
        }
    }

    fn update_staged_bytes(&mut self, added: usize, replaced: usize) -> bool {
        let next = (self.staged_bytes - replaced).saturating_add(added);
        if next > DEFAULT_OPAQUE_COLLECTION_BYTE_LIMIT {
            self.error = Some(ProviderDeferredError::StagingTooLarge {
                maximum: DEFAULT_OPAQUE_COLLECTION_BYTE_LIMIT,
            });
            return false;
        }
        self.staged_bytes = next;
        true
    }

    pub(crate) fn finish_completed(
        self,
        base: &ProviderDeferredLedger,
    ) -> Result<ProviderDeferredCommit, ProviderDeferredError> {
        if let Some(error) = self.error {
            return Err(error);
        }
        let mut ledger = base.clone();
        let mut changes: Vec<_> = self.changes.into_iter().collect();
        changes.sort_unstable_by_key(|(_, change)| {
            change.observation.as_ref().map(|(order, _)| *order)
        });
        let positions: BTreeMap<_, _> = base
            .observations
            .iter()
            .enumerate()
            .filter_map(|(index, observation)| {
                (observation.item.provenance().scope() == &self.target_scope)
                    .then_some((observation.correlation_id(), index))
            })
            .collect();
        for (correlation_id, change) in changes {
            if let Some(&index) = positions.get(correlation_id.as_str()) {
                let existing = &mut ledger.observations[index];
                existing.resolved |= change.resolve_before_observation;
                if let Some((_, item)) = change.observation {
                    if existing.resolved {
                        return Err(ProviderDeferredError::ResolvedKeyReopened);
                    }
                    existing.item = item;
                    existing.resolved = change.resolve_after_observation;
                }
            } else if let Some((_, item)) = change.observation {
                ledger.observations.push(ProviderDeferredObservation::new(
                    correlation_id,
                    item,
                    change.resolve_after_observation,
                ));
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

fn staged_key_bytes(correlation_id: &str) -> usize {
    size_of::<(String, StagedChange)>() + correlation_id.len()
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

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};
    use siumai_core::{
        ModelFamily, ModelId, ProtocolId, ProviderId, ProviderProvenance, ReplayDomain,
        ReplayDomainId,
    };

    use super::*;

    fn descriptor() -> ModelDescriptor {
        ModelDescriptor::new(
            ProviderId::new("deferred-test").unwrap(),
            ModelId::new("test-model").unwrap(),
            ModelFamily::Language,
        )
        .with_protocol(ProtocolId::new("deferred-test").unwrap())
        .with_replay_domain(ReplayDomain::custom(
            ReplayDomainId::new("deferred-test").unwrap(),
        ))
    }

    fn item(descriptor: &ModelDescriptor, data: Value) -> OpaqueProviderItem {
        OpaqueProviderItem::new(
            ProviderProvenance::from_scope(descriptor.scope(), descriptor.model().clone()).unwrap(),
            "provider.deferred",
            data,
        )
        .unwrap()
    }

    #[test]
    fn deferred_updates_coalesce_in_place_and_preserve_first_observation_order() {
        let target = descriptor();
        let base = ProviderDeferredLedger::default();
        let mut step = base.begin_step(1, &target);
        let initial = item(&target, json!({"status": "queued"}));
        let latest = item(&target, json!({"status": "ready", "level": 2}));
        step.resolve_provider_result("z");
        step.observe("z", &initial);
        step.observe("a", &initial);
        for _ in 0..100 {
            step.observe("z", &latest);
        }
        step.resolve_provider_result("a");

        assert_eq!(step.changes.len(), 2);
        assert_eq!(
            step.staged_bytes,
            staged_key_bytes("z")
                + latest.encoded_json_bytes()
                + staged_key_bytes("a")
                + initial.encoded_json_bytes()
        );
        let (ledger, _, _, pending) = step.finish_completed(&base).unwrap().into_parts();
        assert_eq!(pending, 1);
        let observations = ledger.observations();
        assert_eq!(observations[0].correlation_id(), "z");
        assert_eq!(observations[0].item(), &latest);
        assert!(!observations[0].is_resolved());
        assert_eq!(observations[1].correlation_id(), "a");
        assert!(observations[1].is_resolved());
    }

    #[test]
    fn deferred_updates_cannot_reopen_resolved_correlations() {
        let target = descriptor();
        let item = item(&target, json!({"status": "queued"}));
        let base = ProviderDeferredLedger::default();
        let mut step = base.begin_step(1, &target);
        step.observe("call", &item);
        step.resolve_provider_result("call");
        step.observe("call", &item);
        assert_eq!(
            step.finish_completed(&base).unwrap_err(),
            ProviderDeferredError::ResolvedKeyReopened
        );

        let mut first = base.begin_step(1, &target);
        first.observe("call", &item);
        let (base, _, _, _) = first.finish_completed(&base).unwrap().into_parts();
        let mut next = base.begin_step(2, &target);
        next.resolve_provider_result("call");
        next.observe("call", &item);
        assert_eq!(
            next.finish_completed(&base).unwrap_err(),
            ProviderDeferredError::ResolvedKeyReopened
        );
    }

    #[test]
    fn deferred_staging_uses_one_aggregate_byte_cap() {
        let target = descriptor();
        let item = item(&target, json!({"payload": "x".repeat(900 * 1024)}));
        let base = ProviderDeferredLedger::default();
        let mut step = base.begin_step(1, &target);
        let available_entries = DEFAULT_OPAQUE_COLLECTION_BYTE_LIMIT
            / (staged_key_bytes("000") + item.encoded_json_bytes());

        for index in 0..available_entries {
            step.observe(&format!("{index:03}"), &item);
        }
        assert!(step.error.is_none());
        step.observe("000", &item);
        assert!(step.error.is_none());
        step.observe("new", &item);
        assert_eq!(
            step.finish_completed(&base).unwrap_err(),
            ProviderDeferredError::StagingTooLarge {
                maximum: DEFAULT_OPAQUE_COLLECTION_BYTE_LIMIT,
            }
        );
    }
}
