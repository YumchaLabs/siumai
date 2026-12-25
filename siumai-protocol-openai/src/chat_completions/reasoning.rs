use serde_json::{Map, Value};
use siumai_core::{
    DEFAULT_OPAQUE_ITEM_LIMIT, Error, ErrorKind, ModelId, OpaqueProviderItem, ProviderItemRelation,
    ProviderProvenance, ProviderScope,
};

/// Opaque kind used for structured Chat Completions reasoning history.
pub const REASONING_DETAILS_OPAQUE_KIND: &str = "chat.message.reasoning_details";

/// Opaque kind used for Chat Completions `tool_calls[].extra_content` preservation.
pub const TOOL_CALL_EXTRA_CONTENT_OPAQUE_KIND: &str = "chat.tool_call.extra_content";

const MAX_REASONING_DETAILS: usize = 64;
const MAX_REASONING_DETAILS_BYTES: usize = DEFAULT_OPAQUE_ITEM_LIMIT;

/// One bounded structured-reasoning snapshot.
#[derive(Clone)]
pub(crate) struct ReasoningDetailsSnapshot {
    value: Value,
}

impl ReasoningDetailsSnapshot {
    pub(crate) fn response(value: &Value) -> Result<Self, Error> {
        Self::parse(
            value,
            ErrorKind::Protocol,
            "Chat Completions reasoning_details had an invalid response shape",
        )
    }

    pub(crate) fn history(value: &Value) -> Result<Self, Error> {
        Self::parse(
            value,
            ErrorKind::InvalidInput,
            "Chat Completions reasoning_details history had an invalid shape",
        )
    }

    fn parse(value: &Value, kind: ErrorKind, message: &'static str) -> Result<Self, Error> {
        let array = value.as_array().ok_or_else(|| Error::new(kind, message))?;
        if array.len() > MAX_REASONING_DETAILS {
            return Err(Error::new(kind, message));
        }
        if array.iter().any(|detail| !detail.is_object()) {
            return Err(Error::new(kind, message));
        }

        let encoded_bytes = serde_json::to_vec(value)
            .map_err(|source| Error::new(kind, message).with_source(source))?
            .len();
        if encoded_bytes > MAX_REASONING_DETAILS_BYTES {
            return Err(Error::new(kind, message));
        }

        Ok(Self {
            value: value.clone(),
        })
    }

    pub(crate) fn into_opaque(
        self,
        scope: &ProviderScope,
        model: &ModelId,
    ) -> Result<OpaqueProviderItem, Error> {
        OpaqueProviderItem::with_limit(
            provenance(scope, model)?,
            REASONING_DETAILS_OPAQUE_KIND,
            self.value,
            MAX_REASONING_DETAILS_BYTES,
        )
        .map_err(|source| {
            Error::new(
                ErrorKind::ResponseLimit,
                "Chat Completions reasoning_details exceeded its preservation limit",
            )
            .with_source(source)
        })
    }
}

/// Incremental accumulator for streamed `reasoning_details` arrays.
///
/// Appends incremental `text`/`summary`/`data` deltas without dropping repeated tokens,
/// handles cumulative snapshots for formats known to emit full prefixes (such as
/// `MiniMax-response-v1`), keys entries by explicit `index` or `id`, and enforces
/// [`DEFAULT_OPAQUE_ITEM_LIMIT`].
#[derive(Clone, Default)]
pub(crate) struct ReasoningDetailsAccumulator {
    items: Vec<Map<String, Value>>,
    estimated_bytes: usize,
}

impl ReasoningDetailsAccumulator {
    pub(crate) fn push(&mut self, value: &Value) -> Result<(), Error> {
        let array = value.as_array().ok_or_else(|| {
            Error::new(
                ErrorKind::Protocol,
                "Chat Completions reasoning_details had an invalid response shape",
            )
        })?;
        let mut next = self.items.clone();
        let mut added_bytes = 0usize;
        for detail in array {
            let incoming = detail.as_object().ok_or_else(|| {
                Error::new(
                    ErrorKind::Protocol,
                    "Chat Completions reasoning_details had an invalid response shape",
                )
            })?;
            added_bytes = added_bytes.saturating_add(estimate_map_bytes(incoming));
            if let Some(position) = find_matching_detail(&next, incoming) {
                merge_detail(&mut next[position], incoming);
            } else {
                if next.len() >= MAX_REASONING_DETAILS {
                    return Err(Error::new(
                        ErrorKind::ResponseLimit,
                        "Chat Completions reasoning_details exceeded its item count limit",
                    ));
                }
                next.push(incoming.clone());
            }
        }
        let next_estimated = self.estimated_bytes.saturating_add(added_bytes);
        if next_estimated > MAX_REASONING_DETAILS_BYTES {
            let encoded_bytes = serde_json::to_vec(&next)
                .map_err(|source| {
                    Error::new(
                        ErrorKind::Protocol,
                        "Chat Completions reasoning_details had an invalid response shape",
                    )
                    .with_source(source)
                })?
                .len();
            if encoded_bytes > MAX_REASONING_DETAILS_BYTES {
                return Err(Error::new(
                    ErrorKind::ResponseLimit,
                    "Chat Completions reasoning_details exceeded its preservation limit",
                ));
            }
            self.estimated_bytes = encoded_bytes;
        } else {
            self.estimated_bytes = next_estimated;
        }
        self.items = next;
        Ok(())
    }

    pub(crate) fn into_opaque(
        self,
        scope: &ProviderScope,
        model: &ModelId,
    ) -> Result<OpaqueProviderItem, Error> {
        let value = Value::Array(self.items.into_iter().map(Value::Object).collect());
        ReasoningDetailsSnapshot::response(&value)?.into_opaque(scope, model)
    }
}

fn estimate_map_bytes(map: &Map<String, Value>) -> usize {
    let mut total = 2usize;
    for (key, value) in map {
        total = total.saturating_add(key.len() + 4 + estimate_value_bytes(value));
    }
    total
}

fn estimate_value_bytes(value: &Value) -> usize {
    match value {
        Value::Null => 4,
        Value::Bool(_) => 5,
        Value::Number(_) => 16,
        Value::String(s) => s.len().saturating_add(2),
        Value::Array(items) => items.iter().fold(2usize, |acc, item| {
            acc.saturating_add(estimate_value_bytes(item) + 1)
        }),
        Value::Object(map) => estimate_map_bytes(map),
    }
}

fn detail_key(detail: &Map<String, Value>) -> (Option<i64>, Option<&str>, Option<&str>) {
    let index = detail.get("index").and_then(Value::as_i64);
    let id = detail
        .get("id")
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty());
    let kind = detail
        .get("type")
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty());
    (index, id, kind)
}

fn find_matching_detail(
    existing: &[Map<String, Value>],
    incoming: &Map<String, Value>,
) -> Option<usize> {
    let (in_index, in_id, in_kind) = detail_key(incoming);
    // Require an explicit index or id to merge deltas; bare type-only blocks
    // (e.g. multiple encrypted reasoning blocks) must remain separate entries.
    if in_index.is_none() && in_id.is_none() {
        return None;
    }
    if let Some(pos) = existing
        .iter()
        .position(|item| detail_key(item) == (in_index, in_id, in_kind))
    {
        return Some(pos);
    }
    if in_index.is_some() {
        return existing.iter().position(|item| {
            let (ex_index, ex_id, ex_kind) = detail_key(item);
            ex_index == in_index
                && (ex_id.is_none() || in_id.is_none() || ex_id == in_id)
                && (in_kind.is_none() || ex_kind.is_none() || ex_kind == in_kind)
        });
    }
    if in_id.is_some() {
        return existing.iter().position(|item| {
            let (_, ex_id, ex_kind) = detail_key(item);
            ex_id == in_id && (in_kind.is_none() || ex_kind.is_none() || ex_kind == in_kind)
        });
    }
    None
}

fn is_cumulative_reasoning_format(
    target: &Map<String, Value>,
    incoming: &Map<String, Value>,
) -> bool {
    let format = incoming
        .get("format")
        .or_else(|| target.get("format"))
        .and_then(Value::as_str);
    format.is_some_and(|value| value.eq_ignore_ascii_case("minimax-response-v1"))
}

fn merge_detail(target: &mut Map<String, Value>, incoming: &Map<String, Value>) {
    let cumulative = is_cumulative_reasoning_format(target, incoming);
    for (key, value) in incoming {
        if value.is_null() {
            continue;
        }
        if matches!(key.as_str(), "text" | "summary" | "data")
            && let (Some(Value::String(existing)), Some(delta)) =
                (target.get_mut(key), value.as_str())
        {
            if delta.is_empty() {
                continue;
            }
            if cumulative {
                if delta == existing.as_str() {
                    continue;
                }
                if !existing.is_empty() && delta.starts_with(existing.as_str()) {
                    *existing = delta.to_owned();
                } else {
                    existing.push_str(delta);
                }
            } else {
                existing.push_str(delta);
            }
            continue;
        }
        target.insert(key.clone(), value.clone());
    }
}

pub(crate) fn preserve_reasoning_details(
    scope: &ProviderScope,
    model: &ModelId,
    value: &Value,
) -> Result<OpaqueProviderItem, Error> {
    ReasoningDetailsSnapshot::response(value)?.into_opaque(scope, model)
}

pub(crate) fn replay_reasoning_details(
    scope: &ProviderScope,
    model: &ModelId,
    item: &OpaqueProviderItem,
) -> Result<Value, Error> {
    if item.kind() != REASONING_DETAILS_OPAQUE_KIND
        || !provenance_matches(item.provenance(), scope, model)
    {
        return Err(Error::new(
            ErrorKind::Unsupported,
            "provider-native Chat Completions history cannot be replayed in this scope",
        ));
    }
    ReasoningDetailsSnapshot::history(item.data())?;
    Ok(item.data().clone())
}

pub(crate) fn preserve_tool_call_extra_content(
    scope: &ProviderScope,
    model: &ModelId,
    call_id: &str,
    value: Value,
) -> Result<OpaqueProviderItem, Error> {
    let relation = ProviderItemRelation::call(call_id).map_err(|source| {
        Error::new(
            ErrorKind::Protocol,
            "Chat Completions tool call extra_content relation was invalid",
        )
        .with_source(source)
    })?;
    OpaqueProviderItem::builder(
        provenance(scope, model)?,
        TOOL_CALL_EXTRA_CONTENT_OPAQUE_KIND,
        value,
    )
    .relation(relation)
    .maximum_bytes(DEFAULT_OPAQUE_ITEM_LIMIT)
    .build()
    .map_err(|source| {
        Error::new(
            ErrorKind::ResponseLimit,
            "Chat Completions tool call extra_content exceeded its preservation limit",
        )
        .with_source(source)
    })
}

pub(crate) fn merge_tool_call_extra_content(
    slot: &mut Option<Value>,
    incoming: Option<Value>,
) -> Result<(), Error> {
    let Some(incoming) = incoming.filter(|value| !value.is_null()) else {
        return Ok(());
    };
    let mut candidate = slot.clone();
    match (&mut candidate, incoming) {
        (Some(Value::Object(existing)), Value::Object(delta)) => {
            merge_json_object(existing, delta);
        }
        (target, value) => {
            *target = Some(value);
        }
    }
    if let Some(ref merged) = candidate {
        let encoded_bytes = serde_json::to_vec(merged)
            .map_err(|source| {
                Error::new(
                    ErrorKind::Protocol,
                    "Chat Completions tool call extra_content was invalid JSON",
                )
                .with_source(source)
            })?
            .len();
        if encoded_bytes > DEFAULT_OPAQUE_ITEM_LIMIT {
            return Err(Error::new(
                ErrorKind::ResponseLimit,
                "Chat Completions tool call extra_content exceeded its preservation limit",
            ));
        }
    }
    *slot = candidate;
    Ok(())
}

fn merge_json_object(target: &mut Map<String, Value>, incoming: Map<String, Value>) {
    for (key, value) in incoming {
        if value.is_null() {
            continue;
        }
        match (target.get_mut(&key), value) {
            (Some(Value::Object(existing)), Value::Object(nested)) => {
                merge_json_object(existing, nested);
            }
            (_, value) => {
                target.insert(key, value);
            }
        }
    }
}

pub(crate) fn replay_tool_call_extra_content(
    scope: &ProviderScope,
    model: &ModelId,
    item: &OpaqueProviderItem,
) -> Result<Option<(String, Value)>, Error> {
    if item.kind() != TOOL_CALL_EXTRA_CONTENT_OPAQUE_KIND {
        return Ok(None);
    }
    if !provenance_matches(item.provenance(), scope, model) {
        return Ok(None);
    }
    let call_id = item
        .relations()
        .iter()
        .find(|relation| relation.kind() == "call")
        .map(|relation| relation.target_id().to_owned())
        .ok_or_else(|| {
            Error::new(
                ErrorKind::InvalidInput,
                "Chat Completions tool_call extra_content item omitted its call relation",
            )
        })?;
    Ok(Some((call_id, item.data().clone())))
}

fn provenance(scope: &ProviderScope, model: &ModelId) -> Result<ProviderProvenance, Error> {
    ProviderProvenance::from_scope(scope, model.clone()).map_err(|source| {
        Error::new(
            ErrorKind::InvalidInput,
            "Chat Completions replay requires an explicit provider replay domain",
        )
        .with_source(source)
    })
}

fn provenance_matches(
    provenance: &ProviderProvenance,
    scope: &ProviderScope,
    model: &ModelId,
) -> bool {
    provenance.matches_replay_target(scope) && provenance.model() == model
}
