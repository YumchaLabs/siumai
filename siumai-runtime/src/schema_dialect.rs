//! Reversible lowering from local JSON Schema to model-declared wire constraints.
//!
//! Callers define structured outputs with ordinary Rust types (`#[derive(JsonSchema)]`).
//! The runtime keeps the original schema for local validation and applies
//! [`StructuredOutputSchemaRules`] to the schema sent to the remote API.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;

use schemars::JsonSchema;
use serde_json::{Map, Value, json};
use siumai_core::StructuredOutputSchemaRules;
use thiserror::Error;

const MAX_SCHEMA_DEPTH: usize = 64;
const MAX_SCHEMA_NODES: usize = 16_384;
const DEFINITION_KEYWORDS: [&str; 2] = ["$defs", "definitions"];

/// Generate a JSON Schema Draft 2020-12 document for a Rust type.
pub fn schema_for<T: JsonSchema + ?Sized>() -> Value {
    schemars::generate::SchemaSettings::draft2020_12()
        .into_generator()
        .into_root_schema_for::<T>()
        .to_value()
}

/// A wire schema and the information needed to restore local output values.
#[derive(Debug, Clone, PartialEq)]
pub struct PreparedWireSchema {
    schema: Value,
    unwrap_key: Option<&'static str>,
    synthesized_nulls: HashSet<String>,
    synthesized_required: HashSet<String>,
}

impl PreparedWireSchema {
    /// Lower a local JSON Schema according to the supplied wire rules.
    ///
    /// Accepts object and boolean schemas. When the rules require an object root, a
    /// non-object schema is wrapped under `wrapper_key`, which defaults to `"result"`.
    /// Document-local `$ref` pointers follow relocated schemas, including definitions
    /// hoisted to the document root.
    pub fn prepare(
        rules: StructuredOutputSchemaRules,
        raw_schema: &Value,
        wrapper_key: Option<&'static str>,
    ) -> Result<Self, SchemaDialectError> {
        if !raw_schema.is_object() && !raw_schema.is_boolean() {
            return Err(SchemaDialectError::RootMustBeObject);
        }
        validate_schema_budget(raw_schema)?;

        let mut schema = raw_schema.clone();
        if let Some(map) = schema.as_object_mut() {
            map.remove("$schema");
        }

        let definition_moves = if rules.hoist_defs {
            hoist_definitions(&mut schema)
        } else {
            HashMap::new()
        };
        let (mut schema, unwrap_key) = if rules.require_object_root {
            maybe_wrap_non_object_root(schema, wrapper_key, rules.hoist_defs)
        } else {
            (schema, None)
        };

        let wrapper_pointer = unwrap_key.map(|key| property_pointer("", key));
        let pointer_before_lowering = |pointer: &str| {
            relocate_definitions_and_root(
                pointer,
                wrapper_pointer.as_deref(),
                rules.hoist_defs,
                &definition_moves,
            )
        };
        let mut lowering = SchemaLowering {
            rules,
            ..SchemaLowering::default()
        };
        if rules.all_properties_required_nullable {
            visit_document_refs(&mut schema, true, &mut |reference| {
                if let Some(pointer) = document_pointer(reference) {
                    lowering
                        .reference_targets
                        .insert(pointer_before_lowering(&pointer));
                }
            });
        }
        if rules != StructuredOutputSchemaRules::generic() {
            lower_schema(&mut schema, "$", "", "", Some(raw_schema), &mut lowering)?;
        }

        if wrapper_pointer.is_some() || !definition_moves.is_empty() || !lowering.moves.is_empty() {
            visit_document_refs(&mut schema, true, &mut |reference| {
                if let Some(pointer) = document_pointer(reference) {
                    let relocated =
                        relocated_pointer(&pointer_before_lowering(&pointer), &lowering.moves);
                    if relocated != pointer {
                        *reference = pointer_reference(&relocated);
                    }
                }
            });
        }

        Ok(Self {
            schema,
            unwrap_key,
            synthesized_nulls: lowering.synthesized_nulls,
            synthesized_required: lowering.synthesized_required,
        })
    }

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
    #[cfg(test)]
    fn restore_array_element(&self, index: usize, value: &mut Value) {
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
                                .filter_map(|location| location.object_member(name))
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
            for keyword in ["anyOf", "oneOf"] {
                let Some(variants) = map.get(keyword).and_then(Value::as_array) else {
                    continue;
                };
                // An ambiguous branch can carry an intentional null at the same instance path.
                let mut candidates = variants
                    .iter()
                    .enumerate()
                    .map(|(i, branch)| {
                        location.child(branch, format!("{}/{keyword}/{i}", location.pointer))
                    })
                    .filter(|branch| self.branch_may_match(branch, instance_type, object, partial));
                if let Some(branch) = candidates.next()
                    && candidates.next().is_none()
                {
                    pending.push(branch);
                }
            }
            if ["properties", "additionalProperties", "items", "prefixItems"]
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

    fn object_member(&self, name: &str) -> Option<Self> {
        if let Some(schema) = self
            .schema
            .get("properties")
            .and_then(|props| props.get(name))
        {
            return Some(self.child(schema, property_pointer(&self.pointer, name)));
        }
        // A matching pattern can take precedence over the additional property schema.
        if self
            .schema
            .get("patternProperties")
            .and_then(Value::as_object)
            .is_some_and(|patterns| !patterns.is_empty())
        {
            return None;
        }
        let schema = self.schema.get("additionalProperties")?;
        Some(self.child(schema, format!("{}/additionalProperties", self.pointer)))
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

/// Failure while lowering a JSON Schema or unwrapping wire output.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum SchemaDialectError {
    #[error("structured-output schema must be a JSON object or boolean")]
    RootMustBeObject,
    #[error("schema nesting exceeded maximum supported depth ({MAX_SCHEMA_DEPTH})")]
    MaxDepthExceeded,
    #[error("schema exceeded maximum supported node count ({MAX_SCHEMA_NODES})")]
    MaxNodesExceeded,
    #[error(
        "schema at `{path}` uses an open dynamic map (`additionalProperties`) prohibited by `{dialect}`. Use a list of key-value structs or allow open maps."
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
    match map.get("type") {
        Some(Value::String(ty)) => ty == "object",
        Some(Value::Array(types)) => types.len() == 1 && types[0] == "object",
        Some(_) => false,
        None => map.contains_key("properties") && !map.contains_key("items"),
    }
}

fn maybe_wrap_non_object_root(
    mut schema: Value,
    wrapper_key: Option<&'static str>,
    hoist_defs: bool,
) -> (Value, Option<&'static str>) {
    if is_object_root(&schema) {
        return (schema, None);
    }

    let key = wrapper_key.unwrap_or("result");
    let mut root = Map::new();
    root.insert("type".to_string(), json!("object"));
    root.insert("required".to_string(), json!([key]));
    if let Some(map) = schema.as_object_mut() {
        if let Some(id) = map.shift_remove("$id") {
            root.insert("$id".to_owned(), id);
        }
        if hoist_defs {
            for keyword in DEFINITION_KEYWORDS {
                if let Some(value) = map.shift_remove(keyword) {
                    root.insert(keyword.to_owned(), value);
                }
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

fn relocate_definitions_and_root(
    pointer: &str,
    wrapper: Option<&str>,
    hoist_defs: bool,
    definition_moves: &HashMap<String, String>,
) -> String {
    if !definition_moves.is_empty() {
        let mut ancestor = pointer;
        loop {
            if let Some(destination) = definition_moves.get(ancestor) {
                return format!("{destination}{}", &pointer[ancestor.len()..]);
            }
            let Some((parent, _)) = ancestor.rsplit_once('/') else {
                break;
            };
            ancestor = parent;
        }
    }
    let in_root_definitions = pointer
        .split('/')
        .nth(1)
        .is_some_and(|keyword| DEFINITION_KEYWORDS.contains(&keyword));
    match wrapper {
        Some(wrapper) if !hoist_defs || !in_root_definitions => format!("{wrapper}{pointer}"),
        _ => pointer.to_owned(),
    }
}

fn relocated_pointer(pointer: &str, moves: &HashMap<String, SchemaMove>) -> String {
    let mut relocated = String::new();
    for segment in pointer.split('/').skip(1) {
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
    visit_subschemas(map, |child, _| visit_document_refs(child, false, visit));
}

// Instance literals can contain keys that look like schema keywords.
fn visit_subschemas(map: &mut Map<String, Value>, mut visit: impl FnMut(&mut Value, &str)) {
    for key in [
        "properties",
        "patternProperties",
        "dependentSchemas",
        "dependencies",
    ]
    .into_iter()
    .chain(DEFINITION_KEYWORDS)
    {
        if let Some(Value::Object(children)) = map.get_mut(key) {
            for (name, child) in children {
                visit(child, &format!("/{key}/{}", pointer_token(name)));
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
                for (index, child) in children.iter_mut().enumerate() {
                    visit(child, &format!("/{key}/{index}"));
                }
            }
            Some(child) => visit(child, &format!("/{key}")),
            None => {}
        }
    }
}

fn hoist_definitions(schema: &mut Value) -> HashMap<String, String> {
    let Some(root) = schema.as_object() else {
        return HashMap::new();
    };
    let mut hoisting = DefinitionHoisting {
        reserved_names: DEFINITION_KEYWORDS.map(|keyword| match root.get(keyword) {
            Some(Value::Object(defs)) => Some(defs.keys().cloned().collect()),
            Some(_) => None,
            None => Some(HashSet::new()),
        }),
        ..DefinitionHoisting::default()
    };
    hoisting.collect(schema, "");
    if let Some(root) = schema.as_object_mut() {
        for (keyword, definitions) in DEFINITION_KEYWORDS.into_iter().zip(hoisting.definitions) {
            if !definitions.is_empty()
                && let Value::Object(destination) = root
                    .entry(keyword)
                    .or_insert_with(|| Value::Object(Map::new()))
            {
                destination.extend(definitions);
            }
        }
    }
    hoisting.paths
}

#[derive(Default)]
struct DefinitionHoisting {
    reserved_names: [Option<HashSet<String>>; DEFINITION_KEYWORDS.len()],
    definitions: [Map<String, Value>; DEFINITION_KEYWORDS.len()],
    paths: HashMap<String, String>,
    next_suffix: usize,
}

impl DefinitionHoisting {
    fn collect(&mut self, node: &mut Value, pointer: &str) {
        let Some(map) = node.as_object_mut() else {
            return;
        };
        if !pointer.is_empty() && map.contains_key("$id") {
            return;
        }
        // Visit children first so moves are recorded using their original document paths.
        visit_subschemas(map, |child, suffix| {
            self.collect(child, &format!("{pointer}{suffix}"));
        });
        if pointer.is_empty() {
            return;
        }

        for (index, keyword) in DEFINITION_KEYWORDS.into_iter().enumerate() {
            let Some(names) = &mut self.reserved_names[index] else {
                continue;
            };
            if let Some(Value::Object(definitions)) = map.get_mut(keyword) {
                let definitions = std::mem::take(definitions);
                map.shift_remove(keyword);
                for (name, definition) in definitions {
                    let mut destination = name.clone();
                    while !names.insert(destination.clone()) {
                        self.next_suffix += 1;
                        destination = format!("{name}_{}", self.next_suffix);
                    }
                    self.paths.insert(
                        format!("{pointer}/{keyword}/{}", pointer_token(&name)),
                        format!("/{keyword}/{}", pointer_token(&destination)),
                    );
                    self.definitions[index].insert(destination, definition);
                }
            }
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
struct SchemaLowering {
    rules: StructuredOutputSchemaRules,
    synthesized_nulls: HashSet<String>,
    synthesized_required: HashSet<String>,
    moves: HashMap<String, SchemaMove>,
    // Paths after definition hoisting and root wrapping, before schema lowering.
    reference_targets: HashSet<String>,
    reference_nullability: HashMap<String, Option<bool>>,
}

enum SchemaMove {
    OneOf,
    NullableBranch,
}

fn lower_schema(
    node: &mut Value,
    path: &str,
    pointer: &str,
    source_pointer: &str,
    reference_root: Option<&Value>,
    lowering: &mut SchemaLowering,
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

    let rules = lowering.rules;
    if rules.lower_const_to_enum
        && let Some(constant) = map.remove("const")
    {
        map.insert("enum".to_owned(), Value::Array(vec![constant]));
    }

    // Required nullable properties can make previously exclusive branches overlap.
    let lowered_one_of = if rules.all_properties_required_nullable
        && !map.contains_key("anyOf")
        && let Some(one_of) = map.remove("oneOf")
    {
        lowering.moves.insert(pointer.to_owned(), SchemaMove::OneOf);
        map.insert("anyOf".to_owned(), one_of);
        true
    } else {
        false
    };

    let object = is_object_node(map);
    let require_all = object && rules.all_properties_required_nullable;
    if object {
        if rules.reject_open_maps && has_open_additional_properties(map) {
            return Err(SchemaDialectError::UnsupportedOpenMap {
                dialect: "reject_open_maps",
                path: path.to_string(),
            });
        }
        if rules.close_objects {
            map.insert("additionalProperties".to_owned(), Value::Bool(false));
        }
        if require_all && !map.contains_key("properties") {
            map.insert("properties".to_owned(), Value::Object(Map::new()));
        }
    }

    let mut existing_required = HashSet::new();
    if require_all && let Some(props) = map.get("properties").and_then(Value::as_object) {
        existing_required.extend(
            map.get("required")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .map(ToOwned::to_owned),
        );
        let keys = props.keys().cloned().map(Value::String);
        let other_required = map
            .get("required")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter(|name| name.as_str().is_some_and(|name| !props.contains_key(name)))
            .cloned();
        map.insert(
            "required".to_owned(),
            Value::Array(keys.chain(other_required).collect()),
        );
    }
    if let Some(Value::Object(props)) = map.get_mut("properties") {
        for (prop_name, prop_schema) in props {
            let child_path = format!("{path}.properties.{prop_name}");
            let child_pointer = property_pointer(pointer, prop_name);
            let source_child = property_pointer(source_pointer, prop_name);
            let optional = require_all && !existing_required.contains(prop_name);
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
                if lowering.reference_targets.contains(&source_child)
                    || !extend_nullable_type(prop_schema)
                {
                    lowering
                        .moves
                        .insert(child_pointer.clone(), SchemaMove::NullableBranch);
                    let mut original = prop_schema.take();
                    lower_schema(
                        &mut original,
                        &child_path,
                        &format!("{child_pointer}/anyOf/0"),
                        &source_child,
                        reference_root,
                        lowering,
                    )?;
                    let variants = Value::Array(vec![original, json!({ "type": "null" })]);
                    *prop_schema = Value::Object(Map::from_iter([("anyOf".to_owned(), variants)]));
                    continue;
                }
            }
            lower_schema(
                prop_schema,
                &child_path,
                &child_pointer,
                &source_child,
                reference_root,
                lowering,
            )?;
        }
    }
    recurse_schema_children(map, path, |child, child_path, suffix| {
        let source_child = match suffix.strip_prefix("/anyOf/").filter(|_| lowered_one_of) {
            Some(index) => format!("{source_pointer}/oneOf/{index}"),
            None => format!("{source_pointer}{suffix}"),
        };
        lower_schema(
            child,
            child_path,
            &format!("{pointer}{suffix}"),
            &source_child,
            reference_root,
            lowering,
        )
    })
}

fn recurse_schema_children(
    map: &mut Map<String, Value>,
    path: &str,
    mut visitor: impl FnMut(&mut Value, &str, &str) -> Result<(), SchemaDialectError>,
) -> Result<(), SchemaDialectError> {
    for key in ["items", "additionalProperties"] {
        if let Some(child) = map.get_mut(key) {
            visitor(child, &format!("{path}.{key}"), &format!("/{key}"))?;
        }
    }
    for key in ["prefixItems", "anyOf", "oneOf", "allOf"] {
        if let Some(Value::Array(items)) = map.get_mut(key) {
            for (index, item) in items.iter_mut().enumerate() {
                let child_path = format!("{path}.{key}[{index}]");
                visitor(item, &child_path, &format!("/{key}/{index}"))?;
            }
        }
    }
    for key in DEFINITION_KEYWORDS {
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
    fn synthesized_null_restores_a_serde_default_and_keeps_explicit_null() {
        let raw = schema_for::<DefaultedField>();
        let prepared =
            PreparedWireSchema::prepare(StructuredOutputSchemaRules::strict_object(), &raw, None)
                .unwrap();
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
        let prepared =
            PreparedWireSchema::prepare(StructuredOutputSchemaRules::strict_object(), &raw, None)
                .unwrap();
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
        let prepared =
            PreparedWireSchema::prepare(StructuredOutputSchemaRules::strict_object(), &raw, None)
                .unwrap();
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
        let prepared = PreparedWireSchema::prepare(
            StructuredOutputSchemaRules::strict_object(),
            &raw,
            Some("array/~"),
        )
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
        let prepared =
            PreparedWireSchema::prepare(StructuredOutputSchemaRules::strict_object(), &raw, None)
                .unwrap();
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
            let prepared = PreparedWireSchema::prepare(
                StructuredOutputSchemaRules::strict_object(),
                &raw,
                None,
            )
            .unwrap();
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
        let prepared = PreparedWireSchema::prepare(
            StructuredOutputSchemaRules::strict_object(),
            &raw,
            Some("elements"),
        )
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
        let prepared =
            PreparedWireSchema::prepare(StructuredOutputSchemaRules::strict_object(), &raw, None)
                .unwrap();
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
        let prepared =
            PreparedWireSchema::prepare(StructuredOutputSchemaRules::strict_object(), &raw, None)
                .unwrap();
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
    fn wrapping_relocates_local_references_with_and_without_hoisting() {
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
        for rules in [
            StructuredOutputSchemaRules::strict_object(),
            StructuredOutputSchemaRules::closed_object(),
        ] {
            let prepared = PreparedWireSchema::prepare(rules, &raw, Some("outer/~#%")).unwrap();
            let wire = prepared.schema();
            let original = &wire["properties"]["outer/~#%"];
            let prefix = "#/properties/outer~1~0%23%25";
            let moved_item = json!(format!("{prefix}/prefixItems/2"));
            assert_eq!(original["prefixItems"][0]["$ref"], prefix);
            assert_eq!(original["prefixItems"][1]["$ref"], moved_item);
            let definitions = if rules.hoist_defs {
                assert_eq!(original["prefixItems"][3]["$ref"], "#/%24defs/plain");
                assert_eq!(original["prefixItems"][4]["$ref"], "#/definitions/legacy");
                wire
            } else {
                assert_eq!(
                    original["prefixItems"][3]["$ref"],
                    format!("{prefix}/$defs/plain")
                );
                assert_eq!(
                    original["prefixItems"][4]["$ref"],
                    format!("{prefix}/definitions/legacy")
                );
                original
            };
            assert_eq!(original["prefixItems"][5]["$ref"], "#named");
            assert_eq!(definitions["$defs"]["back"]["$ref"], prefix);
            assert_eq!(definitions["definitions"]["legacy"]["$ref"], moved_item);
            assert_eq!(definitions["$defs"]["document"]["$ref"], "#");
            assert_eq!(definitions["$defs"]["literal"]["const"]["$ref"], "#");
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
        let prepared =
            PreparedWireSchema::prepare(StructuredOutputSchemaRules::strict_object(), &raw, None)
                .unwrap();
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
    fn schema_budget_counts_all_json_values_for_each_rule_preset() {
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
        for rules in [
            StructuredOutputSchemaRules::strict_object(),
            StructuredOutputSchemaRules::closed_object(),
            StructuredOutputSchemaRules::const_as_enum(),
            StructuredOutputSchemaRules::generic(),
        ] {
            assert!(PreparedWireSchema::prepare(rules, &at_depth_limit, None).is_ok());
            assert!(PreparedWireSchema::prepare(rules, &at_node_limit, None).is_ok());
            assert_eq!(
                PreparedWireSchema::prepare(rules, &too_deep, None),
                Err(SchemaDialectError::MaxDepthExceeded)
            );
            assert_eq!(
                PreparedWireSchema::prepare(rules, &too_wide, None),
                Err(SchemaDialectError::MaxNodesExceeded)
            );
        }
    }

    #[test]
    fn strict_object_closes_objects_marks_all_required_and_preserves_defs() {
        let raw = schema_for::<Recipe>();
        let prepared =
            PreparedWireSchema::prepare(StructuredOutputSchemaRules::strict_object(), &raw, None)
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
    fn strict_object_wraps_top_level_array_and_keeps_defs_at_root() {
        let raw = schema_for::<Vec<NestedItem>>();
        let prepared = PreparedWireSchema::prepare(
            StructuredOutputSchemaRules::strict_object(),
            &raw,
            Some("elements"),
        )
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
    fn rejects_open_maps_independently_of_closing_objects() {
        let raw = schema_for::<OpenBag>();
        for rules in [
            StructuredOutputSchemaRules::closed_object(),
            StructuredOutputSchemaRules::strict_object(),
            StructuredOutputSchemaRules {
                reject_open_maps: true,
                ..StructuredOutputSchemaRules::generic()
            },
        ] {
            assert_eq!(
                PreparedWireSchema::prepare(rules, &raw, None),
                Err(SchemaDialectError::UnsupportedOpenMap {
                    dialect: "reject_open_maps",
                    path: "$.properties.labels".to_owned(),
                })
            );
        }

        let rules = StructuredOutputSchemaRules {
            close_objects: true,
            ..StructuredOutputSchemaRules::generic()
        };
        let prepared = PreparedWireSchema::prepare(rules, &raw, None).unwrap();
        assert_eq!(
            prepared.schema()["properties"]["labels"]["additionalProperties"],
            false
        );
        assert_eq!(prepared.schema()["required"], raw["required"]);
    }

    #[test]
    fn nullable_required_properties_are_restored_inside_open_maps() {
        let raw = json!({
            "type": "object",
            "additionalProperties": {
                "type": "object",
                "properties": {"name": {"type": "string"}}
            }
        });
        let rules = StructuredOutputSchemaRules {
            all_properties_required_nullable: true,
            ..StructuredOutputSchemaRules::generic()
        };
        let prepared = PreparedWireSchema::prepare(rules, &raw, None).unwrap();
        assert_eq!(
            prepared.schema()["additionalProperties"]["required"],
            json!(["name"])
        );
        let value = json!({"entry": {"name": null}});
        #[cfg(feature = "json-schema")]
        crate::validate_json(prepared.schema(), &value).unwrap();
        assert_eq!(prepared.unwrap_value(value).unwrap(), json!({"entry": {}}));
    }

    #[test]
    fn boolean_schemas_preserve_their_meaning_when_wrapped_or_passed_through() {
        for raw in [Value::Bool(true), Value::Bool(false)] {
            let generic =
                PreparedWireSchema::prepare(StructuredOutputSchemaRules::generic(), &raw, None)
                    .unwrap();
            assert_eq!(generic.unwrap_key(), None);
            assert_eq!(generic.into_schema(), raw);

            let wrapped = PreparedWireSchema::prepare(
                StructuredOutputSchemaRules::strict_object(),
                &raw,
                None,
            )
            .unwrap();
            assert_eq!(wrapped.unwrap_key(), Some("result"));
            assert_eq!(wrapped.schema()["properties"]["result"], raw);
            assert_eq!(
                wrapped.unwrap_partial(json!({"result": []})),
                Some(json!([]))
            );
            assert_eq!(
                wrapped.unwrap_value(json!({})),
                Err(SchemaDialectError::MissingWrapperField { key: "result" })
            );
        }
        assert_eq!(
            PreparedWireSchema::prepare(StructuredOutputSchemaRules::generic(), &json!([]), None),
            Err(SchemaDialectError::RootMustBeObject)
        );
    }

    #[test]
    fn wire_rules_compose_independently() {
        let raw = json!({
            "type": "array",
            "$defs": { "tag": { "type": "number" } },
            "items": {
                "type": "object",
                "$defs": { "tag": { "const": "item" } },
                "properties": {
                    "tag": { "$ref": "#/items/$defs/tag" },
                    "name": { "type": "string" },
                    "note": { "type": ["string", "null"] }
                },
                "required": ["tag"]
            }
        });

        for flags in 0..64 {
            let rules = StructuredOutputSchemaRules {
                require_object_root: flags & 1 != 0,
                close_objects: flags & 2 != 0,
                all_properties_required_nullable: flags & 4 != 0,
                hoist_defs: flags & 8 != 0,
                reject_open_maps: flags & 16 != 0,
                lower_const_to_enum: flags & 32 != 0,
            };
            let prepared = PreparedWireSchema::prepare(rules, &raw, Some("rows")).unwrap();
            let wire = prepared.schema();
            let array = if rules.require_object_root {
                assert_eq!(prepared.unwrap_key(), Some("rows"));
                assert_eq!(wire["required"], json!(["rows"]));
                assert_eq!(
                    wire.get("additionalProperties"),
                    rules.close_objects.then_some(&Value::Bool(false))
                );
                &wire["properties"]["rows"]
            } else {
                assert_eq!(prepared.unwrap_key(), None);
                wire
            };
            assert_eq!(array["type"], "array");
            let item = &array["items"];
            assert_eq!(
                item.get("additionalProperties"),
                rules.close_objects.then_some(&Value::Bool(false))
            );
            assert_eq!(item.get("$defs").is_none(), rules.hoist_defs);
            if rules.hoist_defs {
                assert_eq!(wire["$defs"]["tag"]["type"], "number");
            }
            let reference = item["properties"]["tag"]["$ref"].as_str().unwrap();
            let tag = wire.pointer(&document_pointer(reference).unwrap()).unwrap();
            let expected_tag = if rules.lower_const_to_enum {
                json!({"enum": ["item"]})
            } else {
                json!({"const": "item"})
            };
            assert_eq!(*tag, expected_tag);

            let mut value = json!([{"tag": "item", "note": null}]);
            let expected = value.clone();
            if rules.all_properties_required_nullable {
                assert_eq!(item["required"], json!(["tag", "name", "note"]));
                assert_eq!(
                    item["properties"]["name"]["type"],
                    json!(["string", "null"])
                );
                value[0]["name"] = Value::Null;
            } else {
                assert_eq!(item["required"], json!(["tag"]));
                assert_eq!(item["properties"]["name"]["type"], "string");
            }
            if rules.require_object_root {
                value = json!({"rows": value});
            }
            #[cfg(feature = "json-schema")]
            crate::validate_json(wire, &value).unwrap();
            assert_eq!(prepared.unwrap_value(value).unwrap(), expected);
        }
    }

    #[test]
    fn lowers_const_to_single_element_enum() {
        let raw = json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "properties": {
                "kind": { "const": "weather" }
            }
        });
        let prepared =
            PreparedWireSchema::prepare(StructuredOutputSchemaRules::const_as_enum(), &raw, None)
                .expect("const lowering succeeds");
        let wire = prepared.schema();
        assert!(wire.get("$schema").is_none());
        assert!(wire["properties"]["kind"].get("const").is_none());
        assert_eq!(wire["properties"]["kind"]["enum"], json!(["weather"]));
    }
}
