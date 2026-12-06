//! Two-stage JSON Schema contract: local validation schema vs provider wire dialect.
//!
//! Callers define structured outputs with ordinary Rust types (`#[derive(JsonSchema)]`).
//! The runtime keeps the original schema for strict local validation and applies a
//! provider-specific [`SchemaDialect`] transformation only to the wire schema sent to
//! the remote API.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;

use schemars::JsonSchema;
use serde_json::{Map, Value, json};
use siumai_core::{ModelDescriptor, ProviderId};
use thiserror::Error;

const MAX_SCHEMA_DEPTH: usize = 64;
const MAX_SCHEMA_NODES: usize = 16_384;

/// Generate a JSON Schema Draft 2020-12 document for a Rust type.
pub fn schema_for<T: JsonSchema + ?Sized>() -> Value {
    schemars::generate::SchemaSettings::draft2020_12()
        .into_generator()
        .into_root_schema_for::<T>()
        .to_value()
}

/// Wire schema dialect expected by a model provider's structured-output endpoint.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum SchemaDialect {
    /// OpenAI strict structured outputs (`additionalProperties: false`, every property
    /// listed in `required` with optional properties made nullable, non-object roots wrapped).
    OpenAiStrict,
    /// Anthropic native structured outputs (rejects open dynamic maps instead of silently
    /// closing them, sets `additionalProperties: false` on closed objects, wraps non-object roots).
    Anthropic,
    /// Google Gemini JSON Schema (`const` lowered to single-element `enum`).
    Gemini,
    /// Pass the standard JSON Schema through with only top-level `$schema` stripped.
    #[default]
    Generic,
}

impl SchemaDialect {
    /// Infer the wire dialect from the configured model protocol, API mode, and provider.
    pub fn for_model(descriptor: &ModelDescriptor) -> Self {
        let provider_dialect = Self::for_provider(descriptor.provider());
        match descriptor.protocol() {
            Some("anthropic-messages") => Self::Anthropic,
            Some("gemini-generate-content" | "gemini-interactions") => Self::Gemini,
            Some(
                "openai" | "openai.responses" | "openai-chat-completions" | "openai-responses",
            ) if provider_dialect == Self::OpenAiStrict => Self::OpenAiStrict,
            _ => match descriptor.api_mode() {
                Some("messages") => Self::Anthropic,
                Some("generate-content" | "interactions") => Self::Gemini,
                _ => provider_dialect,
            },
        }
    }

    /// Infer the default wire dialect from a canonical provider identifier.
    pub fn for_provider(provider: &ProviderId) -> Self {
        match provider.as_str() {
            "openai" | "azure-openai" => Self::OpenAiStrict,
            "anthropic" | "google-vertex-anthropic" => Self::Anthropic,
            "gemini" | "google" | "google-vertex" => Self::Gemini,
            _ => Self::Generic,
        }
    }

    /// Transform a local JSON Schema into the provider wire schema.
    ///
    /// When the dialect requires a top-level object schema and `raw_schema` describes a
    /// non-object (such as an array or enum choice), the schema is wrapped under
    /// `wrapper_key` (defaulting to `"result"`). Document-local `$ref` pointers follow
    /// relocated schemas, while root `$defs` and `definitions` stay at the document root.
    pub fn prepare(
        self,
        raw_schema: &Value,
        wrapper_key: Option<&'static str>,
    ) -> Result<PreparedWireSchema, SchemaDialectError> {
        if !raw_schema.is_object() {
            return Err(SchemaDialectError::RootMustBeObject);
        }
        validate_schema_budget(raw_schema)?;

        let mut schema = raw_schema.clone();
        if let Some(map) = schema.as_object_mut() {
            map.remove("$schema");
        }

        let (mut schema, unwrap_key) = match self {
            Self::OpenAiStrict | Self::Anthropic => maybe_wrap_non_object_root(schema, wrapper_key),
            Self::Gemini | Self::Generic => (schema, None),
        };

        let wrapper_pointer = unwrap_key.map(|key| property_pointer("", key));
        let mut lowering = OpenAiLowering::default();
        match self {
            Self::OpenAiStrict => {
                visit_document_refs(&mut schema, true, &mut |reference| {
                    if let Some(pointer) = document_pointer(reference) {
                        lowering.reference_targets.insert(relocated_pointer(
                            &pointer,
                            wrapper_pointer.as_deref(),
                            &lowering.moves,
                        ));
                    }
                });
                normalize_openai_strict(&mut schema, "$", "", "", Some(raw_schema), &mut lowering)?;
            }
            Self::Anthropic => normalize_anthropic(&mut schema, "$")?,
            Self::Gemini => normalize_gemini(&mut schema),
            Self::Generic => {}
        }

        if wrapper_pointer.is_some() || !lowering.moves.is_empty() {
            visit_document_refs(&mut schema, true, &mut |reference| {
                if let Some(pointer) = document_pointer(reference) {
                    let relocated =
                        relocated_pointer(&pointer, wrapper_pointer.as_deref(), &lowering.moves);
                    if relocated != pointer {
                        *reference = pointer_reference(&relocated);
                    }
                }
            });
        }

        Ok(PreparedWireSchema {
            schema,
            unwrap_key,
            synthesized_nulls: lowering.synthesized_nulls,
            synthesized_required: lowering.synthesized_required,
        })
    }
}

/// A provider's wire schema and the information needed to restore local output values.
#[derive(Debug, Clone, PartialEq)]
pub struct PreparedWireSchema {
    schema: Value,
    unwrap_key: Option<&'static str>,
    synthesized_nulls: HashSet<String>,
    synthesized_required: HashSet<String>,
}

impl PreparedWireSchema {
    /// Return the transformed wire JSON Schema.
    pub fn schema(&self) -> &Value {
        &self.schema
    }

    /// Consume this value and return the wire JSON Schema.
    pub fn into_schema(self) -> Value {
        self.schema
    }

    /// Return the synthetic wrapper property name if a non-object root was wrapped.
    pub const fn unwrap_key(&self) -> Option<&'static str> {
        self.unwrap_key
    }

    /// Undo the wrapper and restore omitted properties represented by synthetic nulls.
    pub fn unwrap_value(&self, value: Value) -> Result<Value, SchemaDialectError> {
        self.unwrap(value, false)
    }

    /// Best-effort unwrap for streaming partial JSON previews.
    pub fn unwrap_partial(&self, value: Value) -> Option<Value> {
        self.unwrap(value, true).ok()
    }

    fn unwrap(&self, value: Value, partial: bool) -> Result<Value, SchemaDialectError> {
        let mut value = match (self.unwrap_key, value) {
            (None, value) => value,
            (Some(key), Value::Object(mut map)) => map
                .remove(key)
                .ok_or(SchemaDialectError::MissingWrapperField { key })?,
            (Some(key), _) => return Err(SchemaDialectError::MissingWrapperField { key }),
        };
        self.restore(None, &mut value, partial);
        Ok(value)
    }

    /// Restore a completed element at its zero-based index in the unwrapped array.
    pub(crate) fn restore_array_element(&self, index: usize, value: &mut Value) {
        self.restore(Some(index), value, false);
    }

    fn restore(&self, index: Option<usize>, value: &mut Value, partial: bool) {
        if self.synthesized_nulls.is_empty() {
            return;
        }

        let pointer = self
            .unwrap_key
            .map(|key| property_pointer("", key))
            .unwrap_or_default();
        let Some(schema) = self.schema.pointer(&pointer) else {
            return;
        };
        let root = vec![RestoreLocation {
            schema,
            pointer: Cow::Owned(pointer),
            document_scope: true,
        }];
        let locations = match index {
            Some(index) => array_item_locations(
                &self.applicable_schemas(root, "array", None, partial),
                index,
            ),
            None => root,
        };

        let mut pending = vec![(value, locations)];
        while let Some((value, locations)) = pending.pop() {
            match value {
                Value::Array(items) => {
                    let locations = self.applicable_schemas(locations, "array", None, partial);
                    for (index, item) in items.iter_mut().enumerate() {
                        if item.is_object() || item.is_array() {
                            let children = array_item_locations(&locations, index);
                            if !children.is_empty() {
                                pending.push((item, children));
                            }
                        }
                    }
                }
                Value::Object(object) => {
                    let locations =
                        self.applicable_schemas(locations, "object", Some(object), partial);
                    object.retain(|name, member| {
                        !member.is_null()
                            || !locations.iter().any(|location| {
                                let pointer = property_pointer(&location.pointer, name);
                                self.synthesized_nulls.contains(&pointer)
                            })
                    });
                    for (name, member) in object.iter_mut() {
                        if member.is_object() || member.is_array() {
                            let children: Vec<_> = locations
                                .iter()
                                .filter_map(|location| {
                                    let schema = location.schema.get("properties")?.get(name)?;
                                    let pointer = property_pointer(&location.pointer, name);
                                    Some(location.child(schema, pointer))
                                })
                                .collect();
                            if !children.is_empty() {
                                pending.push((member, children));
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    fn applicable_schemas<'a>(
        &'a self,
        mut pending: Vec<RestoreLocation<'a>>,
        instance_type: &str,
        object: Option<&Map<String, Value>>,
        partial: bool,
    ) -> Vec<RestoreLocation<'a>> {
        // Follow references and applicators at the same instance location once, even for cycles.
        let mut visited = HashSet::new();
        let mut locations = Vec::new();
        while let Some(location) = pending.pop() {
            let Some(map) = location.schema.as_object() else {
                continue;
            };
            if !visited.insert(std::ptr::from_ref(location.schema)) {
                continue;
            }
            if let Some(referenced) = location.referenced(&self.schema) {
                pending.push(referenced);
            }
            if let Some(variants) = map.get("allOf").and_then(Value::as_array) {
                pending.extend(variants.iter().enumerate().map(|(i, branch)| {
                    location.child(branch, format!("{}/allOf/{i}", location.pointer))
                }));
            }
            if let Some(variants) = map.get("anyOf").and_then(Value::as_array) {
                // An ambiguous branch can carry an intentional null at the same instance path.
                let mut candidates = variants
                    .iter()
                    .enumerate()
                    .map(|(i, branch)| {
                        location.child(branch, format!("{}/anyOf/{i}", location.pointer))
                    })
                    .filter(|branch| self.branch_may_match(branch, instance_type, object, partial));
                if let Some(branch) = candidates.next()
                    && candidates.next().is_none()
                {
                    pending.push(branch);
                }
            }
            if ["properties", "items", "prefixItems"]
                .iter()
                .any(|key| map.contains_key(*key))
            {
                locations.push(location);
            }
        }
        locations
    }

    fn branch_may_match<'a>(
        &'a self,
        branch: &RestoreLocation<'a>,
        instance_type: &str,
        object: Option<&Map<String, Value>>,
        partial: bool,
    ) -> bool {
        let mut location = branch.clone();
        let mut visited = HashSet::new();
        for _ in 0..=MAX_SCHEMA_DEPTH {
            if !visited.insert(std::ptr::from_ref(location.schema)) {
                break;
            }
            let Some(map) = location.schema.as_object() else {
                return location.schema.as_bool() != Some(false);
            };
            if !permits_type(map, instance_type)
                || object.is_some_and(|object| {
                    !permits_object_members(map, object)
                        || (!partial && self.misses_required_member(&location, map, object))
                })
            {
                return false;
            }
            let Some(referenced) = location.referenced(&self.schema) else {
                break;
            };
            location = referenced;
        }
        // An unresolved branch remains possible, so it cannot justify removing a null.
        true
    }

    fn misses_required_member(
        &self,
        location: &RestoreLocation<'_>,
        schema: &Map<String, Value>,
        object: &Map<String, Value>,
    ) -> bool {
        schema
            .get("required")
            .and_then(Value::as_array)
            .is_some_and(|required| {
                required.iter().filter_map(Value::as_str).any(|name| {
                    !object.contains_key(name)
                        && !self
                            .synthesized_required
                            .contains(&property_pointer(&location.pointer, name))
                })
            })
    }
}

#[derive(Clone)]
struct RestoreLocation<'a> {
    schema: &'a Value,
    pointer: Cow<'a, str>,
    document_scope: bool,
}

impl<'a> RestoreLocation<'a> {
    fn child(&self, schema: &'a Value, pointer: String) -> Self {
        Self {
            schema,
            pointer: Cow::Owned(pointer),
            document_scope: self.document_scope && schema.get("$id").is_none(),
        }
    }

    fn referenced(&self, root: &'a Value) -> Option<Self> {
        if !self.document_scope {
            return None;
        }
        let pointer = document_pointer(self.schema.get("$ref")?.as_str()?)?;
        let schema = document_target(root, &pointer)?;
        Some(Self {
            schema,
            pointer,
            document_scope: true,
        })
    }
}

fn array_item_locations<'a>(
    locations: &[RestoreLocation<'a>],
    index: usize,
) -> Vec<RestoreLocation<'a>> {
    locations
        .iter()
        .filter_map(|location| {
            if let Some(item) = location
                .schema
                .get("prefixItems")
                .and_then(|items| items.get(index))
            {
                return Some(
                    location.child(item, format!("{}/prefixItems/{index}", location.pointer)),
                );
            }
            let item = location.schema.get("items")?;
            Some(location.child(item, format!("{}/items", location.pointer)))
        })
        .collect()
}

/// Failure while lowering a JSON Schema to a provider wire dialect or unwrapping wire output.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum SchemaDialectError {
    #[error("structured-output schema must be a JSON object")]
    RootMustBeObject,
    #[error("schema nesting exceeded maximum supported depth ({MAX_SCHEMA_DEPTH})")]
    MaxDepthExceeded,
    #[error("schema exceeded maximum supported node count ({MAX_SCHEMA_NODES})")]
    MaxNodesExceeded,
    #[error(
        "schema at `{path}` uses an open dynamic map (`additionalProperties`), which is not representable in `{dialect}` strict mode; use a list of key-value structs or SchemaDialect::Generic"
    )]
    UnsupportedOpenMap { dialect: &'static str, path: String },
    #[error("wire structured output is missing expected wrapper field `{key}`")]
    MissingWrapperField { key: &'static str },
}

pub(crate) fn validate_schema_budget(raw_schema: &Value) -> Result<(), SchemaDialectError> {
    let mut pending = vec![(raw_schema, 0)];
    let mut nodes = 1;
    while let Some((value, depth)) = pending.pop() {
        if depth > MAX_SCHEMA_DEPTH {
            return Err(SchemaDialectError::MaxDepthExceeded);
        }
        let child_count = match value {
            Value::Array(items) => items.len(),
            Value::Object(map) => map.len(),
            _ => 0,
        };
        if child_count > MAX_SCHEMA_NODES - nodes {
            return Err(SchemaDialectError::MaxNodesExceeded);
        }
        nodes += child_count;
        match value {
            Value::Array(items) => pending.extend(items.iter().map(|item| (item, depth + 1))),
            Value::Object(map) => pending.extend(map.values().map(|item| (item, depth + 1))),
            _ => {}
        }
    }
    Ok(())
}

fn is_object_root(schema: &Value) -> bool {
    let Some(map) = schema.as_object() else {
        return false;
    };
    if let Some(ty) = map.get("type")
        && ty.as_str() == Some("object")
    {
        return true;
    }
    map.contains_key("properties") && !map.contains_key("items")
}

fn maybe_wrap_non_object_root(
    mut schema: Value,
    wrapper_key: Option<&'static str>,
) -> (Value, Option<&'static str>) {
    if is_object_root(&schema) {
        return (schema, None);
    }

    let key = wrapper_key.unwrap_or("result");
    let mut root = Map::new();
    root.insert("type".to_string(), json!("object"));
    root.insert("required".to_string(), json!([key]));
    root.insert("additionalProperties".to_string(), Value::Bool(false));
    if let Some(map) = schema.as_object_mut() {
        for keyword in ["$id", "$defs", "definitions"] {
            if let Some(value) = map.shift_remove(keyword) {
                root.insert(keyword.to_owned(), value);
            }
        }
    }
    let props = Map::from_iter([(key.to_owned(), schema)]);
    root.insert("properties".to_string(), Value::Object(props));

    (Value::Object(root), Some(key))
}

fn pointer_token(key: &str) -> String {
    key.replace('~', "~0").replace('/', "~1")
}

fn property_pointer(parent: &str, key: &str) -> String {
    format!("{parent}/properties/{}", pointer_token(key))
}

fn document_pointer(reference: &str) -> Option<Cow<'_, str>> {
    let fragment = reference.strip_prefix('#')?;
    let pointer = if fragment.contains('%') {
        let mut bytes = fragment.bytes();
        let mut decoded = Vec::with_capacity(fragment.len());
        while let Some(byte) = bytes.next() {
            if byte == b'%' {
                let high = char::from(bytes.next()?).to_digit(16)?;
                let low = char::from(bytes.next()?).to_digit(16)?;
                decoded.push((high * 16 + low) as u8);
            } else {
                decoded.push(byte);
            }
        }
        Cow::Owned(String::from_utf8(decoded).ok()?)
    } else {
        Cow::Borrowed(fragment)
    };
    (pointer.is_empty() || pointer.starts_with('/')).then_some(pointer)
}

fn document_target<'a>(root: &'a Value, pointer: &str) -> Option<&'a Value> {
    let mut target = root;
    let mut segments = pointer
        .match_indices('/')
        .map(|(index, _)| index)
        .peekable();
    while let Some(start) = segments.next() {
        let end = segments.peek().copied().unwrap_or(pointer.len());
        target = target.pointer(&pointer[start..end])?;
        if target.get("$id").and_then(Value::as_str).is_some() {
            return None;
        }
    }
    Some(target)
}

fn pointer_reference(pointer: &str) -> String {
    let mut reference = String::from("#");
    for byte in pointer.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_' | b'~' | b'/' | b'$') {
            reference.push(char::from(byte));
        } else {
            let _ = write!(reference, "%{byte:02X}");
        }
    }
    reference
}

fn relocated_pointer(
    pointer: &str,
    wrapper: Option<&str>,
    moves: &HashMap<String, SchemaMove>,
) -> String {
    let mut segments = pointer.split('/').skip(1).peekable();
    let mut relocated = match segments.peek().copied() {
        Some("$defs" | "definitions") => String::new(),
        _ => wrapper.unwrap_or_default().to_owned(),
    };
    for segment in segments {
        if matches!(moves.get(&relocated), Some(SchemaMove::NullableBranch)) {
            relocated.push_str("/anyOf/0");
        }
        let segment =
            if segment == "oneOf" && matches!(moves.get(&relocated), Some(SchemaMove::OneOf)) {
                "anyOf"
            } else {
                segment
            };
        relocated.push('/');
        relocated.push_str(segment);
    }
    if matches!(moves.get(&relocated), Some(SchemaMove::NullableBranch)) {
        relocated.push_str("/anyOf/0");
    }
    relocated
}

fn visit_document_refs(node: &mut Value, document_root: bool, visit: &mut impl FnMut(&mut String)) {
    let Some(map) = node.as_object_mut() else {
        return;
    };
    // A nested resource has its own document-relative references.
    if !document_root && map.contains_key("$id") {
        return;
    }
    if let Some(Value::String(reference)) = map.get_mut("$ref") {
        visit(reference);
    }

    // Traverse schema keywords so `$ref` inside instance literals remains ordinary data.
    for key in [
        "properties",
        "patternProperties",
        "dependentSchemas",
        "$defs",
        "definitions",
        "dependencies",
    ] {
        if let Some(Value::Object(children)) = map.get_mut(key) {
            for child in children.values_mut() {
                visit_document_refs(child, false, visit);
            }
        }
    }
    for key in [
        "items",
        "prefixItems",
        "anyOf",
        "oneOf",
        "allOf",
        "additionalProperties",
        "unevaluatedProperties",
        "propertyNames",
        "contains",
        "additionalItems",
        "unevaluatedItems",
        "not",
        "if",
        "then",
        "else",
        "contentSchema",
    ] {
        match map.get_mut(key) {
            Some(Value::Array(children)) => {
                for child in children {
                    visit_document_refs(child, false, visit);
                }
            }
            Some(child) => visit_document_refs(child, false, visit),
            None => {}
        }
    }
}

fn has_open_additional_properties(map: &Map<String, Value>) -> bool {
    matches!(
        map.get("additionalProperties"),
        Some(Value::Bool(true)) | Some(Value::Object(_))
    )
}

fn is_object_node(map: &Map<String, Value>) -> bool {
    let type_is_object = match map.get("type") {
        Some(Value::String(s)) => s == "object",
        Some(Value::Array(arr)) => arr.iter().any(|v| v.as_str() == Some("object")),
        _ => false,
    };
    type_is_object || map.contains_key("properties") || map.contains_key("additionalProperties")
}

#[derive(Default)]
struct OpenAiLowering {
    synthesized_nulls: HashSet<String>,
    synthesized_required: HashSet<String>,
    moves: HashMap<String, SchemaMove>,
    // Paths after root wrapping, before oneOf and optional-property lowering.
    reference_targets: HashSet<String>,
    reference_nullability: HashMap<String, Option<bool>>,
}

enum SchemaMove {
    OneOf,
    NullableBranch,
}

fn normalize_openai_strict(
    node: &mut Value,
    path: &str,
    pointer: &str,
    original_pointer: &str,
    reference_root: Option<&Value>,
    lowering: &mut OpenAiLowering,
) -> Result<(), SchemaDialectError> {
    let Some(map) = node.as_object_mut() else {
        return Ok(());
    };
    let reference_root = if !pointer.is_empty() && map.contains_key("$id") {
        None
    } else {
        reference_root
    };

    map.remove("$schema");

    let lowered_one_of = if let Some(one_of) = map.remove("oneOf")
        && let serde_json::map::Entry::Vacant(entry) = map.entry("anyOf")
    {
        lowering.moves.insert(pointer.to_owned(), SchemaMove::OneOf);
        entry.insert(one_of);
        true
    } else {
        false
    };

    if is_object_node(map) {
        if has_open_additional_properties(map) {
            return Err(SchemaDialectError::UnsupportedOpenMap {
                dialect: "openai-strict",
                path: path.to_string(),
            });
        }
        map.insert("additionalProperties".to_string(), Value::Bool(false));

        let existing_required: HashSet<String> = map
            .get("required")
            .and_then(Value::as_array)
            .map(|items| {
                items
                    .iter()
                    .filter_map(Value::as_str)
                    .map(ToOwned::to_owned)
                    .collect()
            })
            .unwrap_or_default();

        if let Some(Value::Object(props)) = map.get_mut("properties") {
            let mut all_keys = Vec::with_capacity(props.len());
            for (prop_name, prop_schema) in props.iter_mut() {
                all_keys.push(Value::String(prop_name.clone()));
                let child_path = format!("{path}.properties.{prop_name}");
                let child_pointer = property_pointer(pointer, prop_name);
                let original_child = property_pointer(original_pointer, prop_name);
                let optional = !existing_required.contains(prop_name);
                if optional {
                    lowering.synthesized_required.insert(child_pointer.clone());
                }
                if optional
                    && allows_null(
                        prop_schema,
                        reference_root,
                        &mut lowering.reference_nullability,
                        0,
                    ) == Some(false)
                {
                    lowering.synthesized_nulls.insert(child_pointer.clone());
                    if lowering.reference_targets.contains(&original_child)
                        || !extend_nullable_type(prop_schema)
                    {
                        lowering
                            .moves
                            .insert(child_pointer.clone(), SchemaMove::NullableBranch);
                        let mut original = prop_schema.take();
                        normalize_openai_strict(
                            &mut original,
                            &child_path,
                            &format!("{child_pointer}/anyOf/0"),
                            &original_child,
                            reference_root,
                            lowering,
                        )?;
                        let variants = Value::Array(vec![original, json!({ "type": "null" })]);
                        *prop_schema =
                            Value::Object(Map::from_iter([("anyOf".to_owned(), variants)]));
                        continue;
                    }
                }
                normalize_openai_strict(
                    prop_schema,
                    &child_path,
                    &child_pointer,
                    &original_child,
                    reference_root,
                    lowering,
                )?;
            }
            map.insert("required".to_string(), Value::Array(all_keys));
        } else if !map.contains_key("properties") {
            map.insert("properties".to_string(), Value::Object(Map::new()));
            map.insert("required".to_string(), Value::Array(Vec::new()));
        }
    }

    recurse_schema_children(map, path, |child, child_path, suffix| {
        let original_child = match suffix.strip_prefix("/anyOf/").filter(|_| lowered_one_of) {
            Some(index) => format!("{original_pointer}/oneOf/{index}"),
            None => format!("{original_pointer}{suffix}"),
        };
        normalize_openai_strict(
            child,
            child_path,
            &format!("{pointer}{suffix}"),
            &original_child,
            reference_root,
            lowering,
        )
    })
}

fn normalize_anthropic(node: &mut Value, path: &str) -> Result<(), SchemaDialectError> {
    let Some(map) = node.as_object_mut() else {
        return Ok(());
    };

    map.remove("$schema");

    if is_object_node(map) {
        if has_open_additional_properties(map) {
            return Err(SchemaDialectError::UnsupportedOpenMap {
                dialect: "anthropic",
                path: path.to_string(),
            });
        }
        map.insert("additionalProperties".to_string(), Value::Bool(false));
    }

    if let Some(Value::Object(props)) = map.get_mut("properties") {
        for (prop_name, prop_schema) in props.iter_mut() {
            let child_path = format!("{path}.properties.{prop_name}");
            normalize_anthropic(prop_schema, &child_path)?;
        }
    }

    recurse_schema_children(map, path, |child, child_path, _| {
        normalize_anthropic(child, child_path)
    })
}

fn normalize_gemini(node: &mut Value) {
    let Some(map) = node.as_object_mut() else {
        return;
    };

    map.remove("$schema");

    if let Some(const_val) = map.remove("const") {
        map.insert("enum".to_string(), Value::Array(vec![const_val]));
    }

    if let Some(Value::Object(props)) = map.get_mut("properties") {
        for prop_schema in props.values_mut() {
            normalize_gemini(prop_schema);
        }
    }
    if let Some(additional) = map.get_mut("additionalProperties") {
        normalize_gemini(additional);
    }

    if let Some(child) = map.get_mut("items") {
        normalize_gemini(child);
    }
    for key in ["prefixItems", "anyOf", "oneOf", "allOf"] {
        if let Some(Value::Array(items)) = map.get_mut(key) {
            for item in items {
                normalize_gemini(item);
            }
        }
    }
    for key in ["$defs", "definitions"] {
        if let Some(Value::Object(defs)) = map.get_mut(key) {
            for def in defs.values_mut() {
                normalize_gemini(def);
            }
        }
    }
}

fn recurse_schema_children(
    map: &mut Map<String, Value>,
    path: &str,
    mut visitor: impl FnMut(&mut Value, &str, &str) -> Result<(), SchemaDialectError>,
) -> Result<(), SchemaDialectError> {
    if let Some(items) = map.get_mut("items") {
        let child_path = format!("{path}.items");
        visitor(items, &child_path, "/items")?;
    }
    for key in ["prefixItems", "anyOf", "oneOf", "allOf"] {
        if let Some(Value::Array(items)) = map.get_mut(key) {
            for (index, item) in items.iter_mut().enumerate() {
                let child_path = format!("{path}.{key}[{index}]");
                visitor(item, &child_path, &format!("/{key}/{index}"))?;
            }
        }
    }
    for key in ["$defs", "definitions"] {
        if let Some(Value::Object(defs)) = map.get_mut(key) {
            for (def_name, def_schema) in defs.iter_mut() {
                let child_path = format!("{path}.{key}.{def_name}");
                visitor(
                    def_schema,
                    &child_path,
                    &format!("/{key}/{}", pointer_token(def_name)),
                )?;
            }
        }
    }
    Ok(())
}

fn permits_type(schema: &Map<String, Value>, instance_type: &str) -> bool {
    match schema.get("type") {
        Some(Value::String(name)) => name == instance_type,
        Some(Value::Array(types)) => types
            .iter()
            .any(|name| name.as_str() == Some(instance_type)),
        _ => true,
    }
}

fn permits_object_members(schema: &Map<String, Value>, object: &Map<String, Value>) -> bool {
    let properties = schema.get("properties").and_then(Value::as_object);
    let closed = schema.get("additionalProperties") == Some(&Value::Bool(false))
        && schema
            .get("patternProperties")
            .and_then(Value::as_object)
            .is_none_or(Map::is_empty);

    // Missing keys in streaming previews cannot rule out a branch.
    object.iter().all(|(name, value)| {
        let Some(property) = properties.and_then(|properties| properties.get(name)) else {
            return !closed;
        };
        property
            .get("const")
            .is_none_or(|literal| literals_may_match(literal, value))
            && property
                .get("enum")
                .and_then(Value::as_array)
                .is_none_or(|literals| {
                    literals
                        .iter()
                        .any(|literal| literals_may_match(literal, value))
                })
    })
}

fn literals_may_match(literal: &Value, value: &Value) -> bool {
    match (literal, value) {
        (Value::Number(literal), Value::Number(value)) => literal
            .as_f64()
            .zip(value.as_f64())
            .is_none_or(|(literal, value)| literal == value),
        (Value::Object(_), Value::Object(_)) | (Value::Array(_), Value::Array(_)) => true,
        _ => literal == value,
    }
}

fn allows_null(
    schema: &Value,
    reference_root: Option<&Value>,
    references: &mut HashMap<String, Option<bool>>,
    depth: usize,
) -> Option<bool> {
    if depth > MAX_SCHEMA_DEPTH {
        return None;
    }
    let Some(map) = schema.as_object() else {
        return schema.as_bool();
    };
    if !permits_type(map, "null")
        || map
            .get("enum")
            .and_then(Value::as_array)
            .is_some_and(|values| !values.iter().any(Value::is_null))
        || map.get("const").is_some_and(|value| !value.is_null())
    {
        return Some(false);
    }

    let reference_root =
        reference_root.filter(|root| !map.contains_key("$id") || std::ptr::eq(*root, schema));
    let mut result = Some(true);
    if let Some(reference) = map.get("$ref").and_then(Value::as_str) {
        result = reference_root.and_then(|root| {
            let pointer = document_pointer(reference)?;
            if let Some(result) = references.get(pointer.as_ref()) {
                return *result;
            }
            let target = document_target(root, &pointer)?;
            let pointer = pointer.into_owned();
            references.insert(pointer.clone(), None);
            let result = allows_null(target, Some(root), references, depth + 1);
            references.insert(pointer, result);
            result
        });
        if result == Some(false) {
            return result;
        }
    }

    let mut evaluate = |child| allows_null(child, reference_root, references, depth + 1);
    for key in ["allOf", "anyOf", "oneOf"] {
        let Some(variants) = map.get(key).and_then(Value::as_array) else {
            continue;
        };
        let mut accepts = 0;
        let mut unresolved = 0;
        for branch in variants {
            match evaluate(branch) {
                Some(true) => accepts += 1,
                None => unresolved += 1,
                Some(false) => {}
            }
        }
        let (min, max) = match key {
            "allOf" => (variants.len(), variants.len()),
            "oneOf" => (1, 1),
            _ => (1, variants.len()),
        };
        if accepts > max || accepts + unresolved < min {
            return Some(false);
        }
        if accepts < min || accepts + unresolved > max {
            result = None;
        }
    }
    if let Some(negated) = map.get("not") {
        match evaluate(negated) {
            Some(true) => return Some(false),
            None => result = None,
            Some(false) => {}
        }
    }
    if let Some(condition) = map.get("if") {
        let condition = evaluate(condition);
        let mut branch = |key| map.get(key).map_or(Some(true), &mut evaluate);
        let branch_result = match condition {
            Some(true) => branch("then"),
            Some(false) => branch("else"),
            None => {
                let then = branch("then");
                let otherwise = branch("else");
                if then == otherwise { then } else { None }
            }
        };
        if branch_result != Some(true) {
            return branch_result;
        }
    }
    result
}

fn extend_nullable_type(schema: &mut Value) -> bool {
    let Some(map) = schema.as_object_mut() else {
        return false;
    };
    // References and anchors need the original type. Other assertions can constrain null.
    if [
        "$ref",
        "$anchor",
        "$dynamicAnchor",
        "enum",
        "const",
        "anyOf",
        "oneOf",
        "allOf",
        "not",
        "if",
    ]
    .iter()
    .any(|key| map.contains_key(*key))
    {
        return false;
    }
    match map.get_mut("type") {
        Some(ty @ Value::String(_)) => {
            *ty = Value::Array(vec![ty.take(), json!("null")]);
            true
        }
        Some(Value::Array(types)) => {
            types.push(json!("null"));
            true
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use schemars::JsonSchema;
    use serde::Deserialize;
    use siumai_core::{ApiModeId, ModelFamily, ModelId, PlatformId, ProtocolId};

    use super::*;

    #[allow(dead_code)]
    #[derive(Debug, Deserialize, JsonSchema)]
    struct NestedItem {
        title: String,
        #[serde(default)]
        note: Option<String>,
    }

    #[allow(dead_code)]
    #[derive(Debug, Deserialize, JsonSchema)]
    struct Recipe {
        name: String,
        servings: u32,
        #[serde(default)]
        notes: Option<String>,
        items: Vec<NestedItem>,
    }

    #[allow(dead_code)]
    #[derive(Debug, Deserialize, JsonSchema)]
    struct OpenBag {
        labels: HashMap<String, String>,
    }

    #[derive(Debug, Deserialize, JsonSchema, PartialEq)]
    struct DefaultedField {
        #[serde(default)]
        name: String,
        nickname: Option<String>,
    }

    #[test]
    fn model_dialect_uses_protocol_then_api_mode_then_provider() {
        let model = |provider| {
            ModelDescriptor::new(
                ProviderId::new(provider).unwrap(),
                ModelId::new("test").unwrap(),
                ModelFamily::Language,
            )
        };
        let vertex_claude = model("google")
            .with_platform(PlatformId::new("vertex-ai").unwrap())
            .with_api_mode(ApiModeId::new("messages").unwrap());
        assert_eq!(
            SchemaDialect::for_model(&vertex_claude),
            SchemaDialect::Anthropic
        );

        let vertex_claude =
            vertex_claude.with_protocol(ProtocolId::new("anthropic-messages").unwrap());
        assert_eq!(
            SchemaDialect::for_provider(vertex_claude.provider()),
            SchemaDialect::Gemini
        );
        assert_eq!(
            SchemaDialect::for_model(&vertex_claude),
            SchemaDialect::Anthropic
        );
        assert_eq!(
            SchemaDialect::for_model(
                &vertex_claude.with_api_mode(ApiModeId::new("generate-content").unwrap())
            ),
            SchemaDialect::Anthropic
        );

        let compatibility_model =
            model("custom").with_protocol(ProtocolId::new("openai.responses").unwrap());
        assert_eq!(
            SchemaDialect::for_model(&compatibility_model),
            SchemaDialect::Generic
        );
        assert_eq!(
            SchemaDialect::for_model(&model("openai")),
            SchemaDialect::OpenAiStrict
        );

        let gemini =
            model("custom").with_protocol(ProtocolId::new("gemini-generate-content").unwrap());
        assert_eq!(SchemaDialect::for_model(&gemini), SchemaDialect::Gemini);
    }

    #[test]
    fn synthesized_null_restores_a_serde_default_and_keeps_explicit_null() {
        let raw = schema_for::<DefaultedField>();
        let prepared = SchemaDialect::OpenAiStrict.prepare(&raw, None).unwrap();
        assert_eq!(
            prepared.schema()["properties"]["name"]["type"],
            json!(["string", "null"])
        );
        assert_eq!(
            prepared.schema()["properties"]["nickname"],
            raw["properties"]["nickname"]
        );

        let restored = prepared
            .unwrap_value(json!({ "name": null, "nickname": null }))
            .unwrap();
        assert_eq!(restored, json!({ "nickname": null }));
        #[cfg(feature = "json-schema")]
        crate::validate_json(&raw, &restored).unwrap();
        assert_eq!(
            serde_json::from_value::<DefaultedField>(restored).unwrap(),
            DefaultedField {
                name: String::new(),
                nickname: None
            }
        );
    }

    #[test]
    fn nullable_lowering_preserves_enum_const_and_ref_constraints() {
        let raw = json!({
            "type": "object",
            "properties": {
                "color": { "type": "string", "enum": ["blue", "green"] },
                "kind": { "type": "string", "const": "cloud" },
                "label": { "type": "string", "$ref": "#/$defs/text" },
                "nullable_enum": { "enum": [null, "blue"] },
                "nullable_const": { "const": null },
                "nullable_ref": { "$ref": "#/$defs/nullable" },
                "required_nullable": { "type": ["string", "null"] }
            },
            "required": ["required_nullable"],
            "$defs": {
                "text": { "type": "string" },
                "nullable": { "allOf": [{ "$ref": "#/$defs/maybe_text" }] },
                "maybe_text": { "anyOf": [{ "type": "null" }, { "type": "string" }] }
            }
        });
        let prepared = SchemaDialect::OpenAiStrict.prepare(&raw, None).unwrap();
        let wire = prepared.schema();
        for field in ["color", "kind", "label"] {
            assert_eq!(
                wire["properties"][field]["anyOf"],
                json!([raw["properties"][field], { "type": "null" }])
            );
        }
        for field in [
            "nullable_enum",
            "nullable_const",
            "nullable_ref",
            "required_nullable",
        ] {
            assert_eq!(wire["properties"][field], raw["properties"][field]);
        }

        let wire_value = json!({
            "color": null, "kind": null, "label": null,
            "nullable_enum": null, "nullable_const": null, "nullable_ref": null,
            "required_nullable": null
        });
        #[cfg(feature = "json-schema")]
        crate::validate_json(wire, &wire_value).unwrap();
        let restored = prepared.unwrap_value(wire_value).unwrap();
        assert_eq!(
            restored,
            json!({
                "nullable_enum": null, "nullable_const": null, "nullable_ref": null,
                "required_nullable": null
            })
        );
        #[cfg(feature = "json-schema")]
        crate::validate_json(&raw, &restored).unwrap();
    }

    #[test]
    fn nullable_property_keeps_its_non_null_schema_for_references() {
        let raw = json!({
            "type": "object",
            "properties": {
                "a": { "type": "string" },
                "b": { "$ref": "#/properties/a" }
            },
            "required": ["b"]
        });
        let prepared = SchemaDialect::OpenAiStrict.prepare(&raw, None).unwrap();
        let wire = prepared.schema();
        assert_eq!(
            wire["properties"]["a"]["anyOf"][1],
            json!({ "type": "null" })
        );
        let reference = wire["properties"]["b"]["$ref"].as_str().unwrap();
        assert_eq!(
            wire.pointer(&document_pointer(reference).unwrap()),
            Some(&raw["properties"]["a"])
        );

        #[cfg(feature = "json-schema")]
        {
            let validator = crate::JsonSchemaValidator::new(wire).unwrap();
            validator
                .validate(&json!({ "a": null, "b": "value" }))
                .unwrap();
            assert!(
                validator
                    .validate(&json!({ "a": "value", "b": null }))
                    .is_err()
            );
        }
        assert_eq!(
            prepared
                .unwrap_value(json!({ "a": null, "b": "value" }))
                .unwrap(),
            json!({ "b": "value" })
        );
    }

    #[test]
    fn restores_nested_references_for_full_partial_and_indexed_array_output() {
        let raw = json!({
            "type": "array",
            "prefixItems": [
                { "$ref": "#/$defs/entry~1~0" },
                { "type": "object", "properties": { "lab/el~": { "type": ["string", "null"] } } }
            ],
            "items": { "$ref": "#/$defs/entry~1~0" },
            "$defs": {
                "entry/~": {
                    "type": "object",
                    "properties": {
                        "lab/el~": { "type": "string" },
                        "rows": { "anyOf": [
                            { "type": "null" },
                            { "type": "array", "items": {
                                "type": "array", "items": { "$ref": "#/$defs/entry~1~0" }
                            } }
                        ] }
                    }
                }
            }
        });
        let prepared = SchemaDialect::OpenAiStrict
            .prepare(&raw, Some("array/~"))
            .unwrap();
        let wire_value = json!({
            "array/~": [
                { "lab/el~": null, "rows": [[{ "lab/el~": null, "rows": null }]] },
                { "lab/el~": null },
                { "lab/el~": "keep", "rows": null }
            ]
        });
        let expected = json!([
            { "rows": [[{ "rows": null }]] },
            { "lab/el~": null },
            { "lab/el~": "keep", "rows": null }
        ]);

        assert_eq!(
            prepared.unwrap_partial(wire_value.clone()),
            Some(expected.clone())
        );
        let mut elements = wire_value["array/~"].as_array().unwrap().clone();
        for (index, element) in elements.iter_mut().enumerate() {
            prepared.restore_array_element(index, element);
        }
        assert_eq!(Value::Array(elements), expected);
        assert_eq!(prepared.unwrap_value(wire_value).unwrap(), expected);
    }

    #[test]
    fn ambiguous_object_alternatives_preserve_a_potentially_explicit_null() {
        let raw = json!({
            "type": "object",
            "properties": { "item": { "anyOf": [
                { "type": "object", "properties": { "note": { "type": "string" } } },
                { "type": "object", "properties": { "note": { "type": ["string", "null"] } } }
            ] } }
        });
        let prepared = SchemaDialect::OpenAiStrict.prepare(&raw, None).unwrap();
        let value = json!({ "item": { "note": null } });
        assert_eq!(prepared.unwrap_value(value.clone()).unwrap(), value);
    }

    #[test]
    fn restores_internally_tagged_variants_with_const_or_enum_discriminators() {
        #[derive(Debug, Deserialize, JsonSchema, PartialEq)]
        #[serde(tag = "kind", rename_all = "snake_case")]
        enum Entry {
            Defaulted {
                #[serde(default)]
                note: String,
            },
            Nullable {
                note: Option<String>,
            },
        }

        let const_schema = schema_for::<Entry>();
        let mut enum_schema = const_schema.clone();
        for variant in enum_schema["oneOf"].as_array_mut().unwrap() {
            let tag = variant["properties"]["kind"].as_object_mut().unwrap();
            let literal = tag.remove("const").unwrap();
            tag.insert("enum".to_owned(), json!([literal]));
        }

        for raw in [const_schema, enum_schema] {
            let prepared = SchemaDialect::OpenAiStrict.prepare(&raw, None).unwrap();
            let restored = prepared
                .unwrap_value(json!({ "result": { "kind": "defaulted", "note": null } }))
                .unwrap();
            assert_eq!(restored, json!({ "kind": "defaulted" }));
            assert_eq!(
                serde_json::from_value::<Entry>(restored).unwrap(),
                Entry::Defaulted {
                    note: String::new()
                }
            );
            assert_eq!(
                prepared
                    .unwrap_value(json!({ "result": { "kind": "nullable", "note": null } }))
                    .unwrap(),
                json!({ "kind": "nullable", "note": null })
            );
            assert_eq!(
                prepared.unwrap_partial(json!({ "result": { "note": null } })),
                Some(json!({ "note": null }))
            );
        }
    }

    #[test]
    fn restores_tagged_variants_referenced_by_any_of() {
        #[derive(Debug, Deserialize, PartialEq)]
        #[serde(tag = "kind")]
        enum Entry {
            A {
                #[serde(default)]
                note: String,
            },
            B {
                note: Option<String>,
            },
        }

        let raw = json!({
            "type": "array",
            "items": { "anyOf": [{ "$ref": "#/$defs/Alias" }, { "$ref": "#/$defs/B" }] },
            "$defs": {
                "Alias": { "$ref": "#/$defs/A" },
                "A": {
                    "type": "object",
                    "properties": { "kind": { "const": "A" }, "note": { "type": "string" }, "extra": { "type": ["string", "null"] } },
                    "required": ["kind"]
                },
                "B": {
                    "type": "object",
                    "properties": { "kind": { "const": "B" }, "note": { "type": ["string", "null"] } },
                    "required": ["kind", "note"]
                }
            }
        });
        let prepared = SchemaDialect::OpenAiStrict
            .prepare(&raw, Some("elements"))
            .unwrap();
        let mut element = json!({ "kind": "A", "note": null });
        let wire = json!({ "elements": [element.clone(), { "kind": "B", "note": null }] });
        let expected = json!([{ "kind": "A" }, { "kind": "B", "note": null }]);

        assert_eq!(prepared.unwrap_value(wire.clone()).unwrap(), expected);
        assert_eq!(prepared.unwrap_partial(wire), Some(expected));
        prepared.restore_array_element(0, &mut element);
        assert_eq!(
            serde_json::from_value::<Entry>(element).unwrap(),
            Entry::A {
                note: String::new()
            }
        );
    }

    #[test]
    fn cyclic_references_keep_any_of_restoration_conservative() {
        let raw = json!({
            "type": "object",
            "properties": { "item": { "anyOf": [
                { "$ref": "#/$defs/cycle" },
                { "type": "object", "properties": { "note": { "type": "string" } } }
            ] } },
            "$defs": { "cycle": { "$ref": "#/$defs/cycle" } }
        });
        let prepared = SchemaDialect::OpenAiStrict.prepare(&raw, None).unwrap();
        let value = json!({ "item": { "note": null } });
        assert_eq!(prepared.unwrap_value(value.clone()).unwrap(), value);
    }

    #[test]
    fn restores_externally_tagged_array_elements_using_closed_object_keys() {
        #[derive(Debug, Deserialize, JsonSchema, PartialEq)]
        #[serde(rename_all = "snake_case")]
        enum Entry {
            Defaulted {
                #[serde(default)]
                note: String,
            },
            Nullable {
                note: Option<String>,
            },
        }

        let raw = schema_for::<Vec<Entry>>();
        let prepared = SchemaDialect::OpenAiStrict.prepare(&raw, None).unwrap();
        let mut element = json!({ "defaulted": { "note": null } });
        prepared.restore_array_element(0, &mut element);
        assert_eq!(element, json!({ "defaulted": {} }));
        assert_eq!(
            serde_json::from_value::<Entry>(element).unwrap(),
            Entry::Defaulted {
                note: String::new()
            }
        );

        let mut element = json!({ "nullable": { "note": null } });
        prepared.restore_array_element(1, &mut element);
        assert_eq!(element, json!({ "nullable": { "note": null } }));
    }

    #[test]
    fn wrapping_relocates_local_references_in_the_root_and_hoisted_definitions() {
        let raw = json!({
            "$id": "urn:test:root",
            "type": "array",
            "prefixItems": [
                { "$ref": "#" },
                { "$ref": "#/prefixItems/2" },
                { "type": "string" },
                { "$ref": "#/%24defs/plain" },
                { "$ref": "#/definitions/legacy" },
                { "$ref": "#named" }
            ],
            "$defs": {
                "plain": { "type": "string", "$anchor": "named" },
                "back": { "$ref": "#" },
                "document": { "$id": "urn:test:embedded", "$ref": "#" },
                "literal": { "const": { "$ref": "#" } }
            },
            "definitions": { "legacy": { "$ref": "#/prefixItems/2" } }
        });
        for dialect in [SchemaDialect::OpenAiStrict, SchemaDialect::Anthropic] {
            let prepared = dialect.prepare(&raw, Some("outer/~#%")).unwrap();
            let wire = prepared.schema();
            let original = &wire["properties"]["outer/~#%"];
            let prefix = "#/properties/outer~1~0%23%25";
            let moved_item = json!(format!("{prefix}/prefixItems/2"));
            assert_eq!(original["prefixItems"][0]["$ref"], prefix);
            assert_eq!(original["prefixItems"][1]["$ref"], moved_item);
            assert_eq!(original["prefixItems"][3]["$ref"], "#/%24defs/plain");
            assert_eq!(original["prefixItems"][4]["$ref"], "#/definitions/legacy");
            assert_eq!(original["prefixItems"][5]["$ref"], "#named");
            assert_eq!(wire["$defs"]["back"]["$ref"], prefix);
            assert_eq!(wire["definitions"]["legacy"]["$ref"], moved_item);
            assert_eq!(wire["$defs"]["document"]["$ref"], "#");
            assert_eq!(wire["$defs"]["literal"]["const"]["$ref"], "#");
            assert_eq!(wire["$id"], "urn:test:root");
            assert_eq!(
                wire.pointer(&document_pointer(prefix).unwrap()),
                Some(original)
            );
        }
    }

    #[test]
    fn references_follow_one_of_and_nullable_branches_changed_by_lowering() {
        let raw = json!({
            "oneOf": [
                { "type": "object", "properties": {
                    "group": { "type": "object", "properties": { "name/~": { "type": "string" } } }
                } },
                { "$ref": "#/oneOf/0/properties/group" },
                { "$ref": "#/oneOf/0/properties/group/properties/name~1~0" }
            ]
        });
        let prepared = SchemaDialect::OpenAiStrict.prepare(&raw, None).unwrap();
        let wire = prepared.schema();
        let group = "/properties/result/anyOf/0/properties/group/anyOf/0";
        let target = format!("{group}/properties/name~1~0/anyOf/0");
        assert_eq!(
            wire["properties"]["result"]["anyOf"][1]["$ref"],
            json!(format!("#{group}"))
        );
        assert_eq!(
            wire["properties"]["result"]["anyOf"][2]["$ref"],
            json!(format!("#{target}"))
        );
        assert_eq!(
            wire.pointer(&target),
            Some(&raw["oneOf"][0]["properties"]["group"]["properties"]["name/~"])
        );
    }

    #[test]
    fn schema_budget_counts_all_json_values_for_every_dialect() {
        fn nested_example(depth: usize) -> Value {
            let mut nested = Value::Null;
            for i in 1..depth {
                nested = if i % 2 == 0 {
                    Value::Object(Map::from_iter([("data".to_owned(), nested)]))
                } else {
                    Value::Array(vec![nested])
                };
            }
            Value::Object(Map::from_iter([("example".to_owned(), nested)]))
        }

        let at_depth_limit = nested_example(MAX_SCHEMA_DEPTH);
        let too_deep = nested_example(MAX_SCHEMA_DEPTH + 1);
        let at_node_limit = json!({ "examples": vec![Value::Null; MAX_SCHEMA_NODES - 2] });
        let too_wide = json!({ "examples": vec![Value::Null; MAX_SCHEMA_NODES - 1] });
        for dialect in [
            SchemaDialect::OpenAiStrict,
            SchemaDialect::Anthropic,
            SchemaDialect::Gemini,
            SchemaDialect::Generic,
        ] {
            assert!(dialect.prepare(&at_depth_limit, None).is_ok());
            assert!(dialect.prepare(&at_node_limit, None).is_ok());
            assert_eq!(
                dialect.prepare(&too_deep, None),
                Err(SchemaDialectError::MaxDepthExceeded)
            );
            assert_eq!(
                dialect.prepare(&too_wide, None),
                Err(SchemaDialectError::MaxNodesExceeded)
            );
        }
    }

    #[test]
    fn openai_strict_closes_objects_marks_all_required_and_preserves_defs() {
        let raw = schema_for::<Recipe>();
        let prepared = SchemaDialect::OpenAiStrict
            .prepare(&raw, None)
            .expect("recipe schema transforms cleanly");
        assert_eq!(prepared.unwrap_key(), None);

        let wire = prepared.schema();
        assert_eq!(wire["additionalProperties"], json!(false));
        let required = wire["required"].as_array().expect("required array");
        assert_eq!(required.len(), 4);
        assert!(wire.get("$schema").is_none());

        // Optional `notes` field must allow null.
        let notes = &wire["properties"]["notes"];
        let notes_nullable = notes["type"]
            .as_array()
            .is_some_and(|arr| arr.iter().any(|v| v == "null"))
            || notes["anyOf"]
                .as_array()
                .is_some_and(|arr| arr.iter().any(|v| v["type"] == "null"));
        assert!(notes_nullable, "optional field should be nullable: {notes}");

        // Nested `$defs` item must also have `additionalProperties: false`.
        if let Some(defs) = wire.get("$defs").and_then(Value::as_object) {
            for def in defs.values() {
                assert_eq!(def["additionalProperties"], json!(false));
            }
        }
    }

    #[test]
    fn openai_strict_wraps_top_level_array_and_keeps_defs_at_root() {
        let raw = schema_for::<Vec<NestedItem>>();
        let prepared = SchemaDialect::OpenAiStrict
            .prepare(&raw, Some("elements"))
            .expect("array schema wraps cleanly");
        assert_eq!(prepared.unwrap_key(), Some("elements"));

        let wire = prepared.schema();
        assert_eq!(wire["type"], json!("object"));
        assert_eq!(wire["required"], json!(["elements"]));
        assert_eq!(wire["additionalProperties"], json!(false));
        assert!(
            wire["properties"]["elements"].get("$defs").is_none(),
            "$defs must be hoisted to wrapper root"
        );
        if raw.get("$defs").is_some() {
            assert!(wire.get("$defs").is_some());
        }

        let unwrapped = prepared
            .unwrap_value(json!({ "elements": [{ "title": "a", "note": null }] }))
            .expect("unwrap succeeds");
        assert!(unwrapped.is_array());
    }

    #[test]
    fn anthropic_rejects_open_dynamic_map_instead_of_silently_closing() {
        let raw = schema_for::<OpenBag>();
        let err = SchemaDialect::Anthropic
            .prepare(&raw, None)
            .expect_err("open HashMap must be rejected by Anthropic dialect");
        assert!(matches!(
            err,
            SchemaDialectError::UnsupportedOpenMap {
                dialect: "anthropic",
                ..
            }
        ));
    }

    #[test]
    fn openai_strict_rejects_open_dynamic_map() {
        let raw = schema_for::<OpenBag>();
        let err = SchemaDialect::OpenAiStrict
            .prepare(&raw, None)
            .expect_err("open HashMap must be rejected by OpenAI strict dialect");
        assert!(matches!(
            err,
            SchemaDialectError::UnsupportedOpenMap {
                dialect: "openai-strict",
                ..
            }
        ));
    }

    #[test]
    fn gemini_lowers_const_to_single_element_enum() {
        let raw = json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "properties": {
                "kind": { "const": "weather" }
            }
        });
        let prepared = SchemaDialect::Gemini
            .prepare(&raw, None)
            .expect("gemini transform succeeds");
        let wire = prepared.schema();
        assert!(wire.get("$schema").is_none());
        assert!(wire["properties"]["kind"].get("const").is_none());
        assert_eq!(wire["properties"]["kind"]["enum"], json!(["weather"]));
    }
}
