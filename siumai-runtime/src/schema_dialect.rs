//! Two-stage JSON Schema contract: local validation schema vs provider wire dialect.
//!
//! Callers define structured outputs with ordinary Rust types (`#[derive(JsonSchema)]`).
//! The runtime keeps the original schema for strict local validation and applies a
//! provider-specific [`SchemaDialect`] transformation only to the wire schema sent to
//! the remote API.

use schemars::JsonSchema;
use serde_json::{Map, Value, json};
use siumai_core::ProviderId;
use thiserror::Error;

const MAX_SCHEMA_DEPTH: usize = 64;

/// Generate a JSON Schema Draft 2020-12 document for a Rust type.
pub fn schema_for<T: JsonSchema + ?Sized>() -> Value {
    schemars::generate::SchemaSettings::draft2020_12()
        .into_generator()
        .root_schema_for::<T>()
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
    /// `wrapper_key` (defaulting to `"result"`) while keeping root `$defs`/`definitions`
    /// at the document root so internal `$ref` pointers stay valid.
    pub fn prepare(
        self,
        raw_schema: &Value,
        wrapper_key: Option<&'static str>,
    ) -> Result<PreparedWireSchema, SchemaDialectError> {
        if !raw_schema.is_object() {
            return Err(SchemaDialectError::RootMustBeObject);
        }

        let mut schema = raw_schema.clone();
        if let Some(map) = schema.as_object_mut() {
            map.remove("$schema");
        }

        let unwrap_key = match self {
            Self::OpenAiStrict => {
                let (wrapped, key) = maybe_wrap_non_object_root(schema, wrapper_key);
                schema = wrapped;
                normalize_openai_strict(&mut schema, "$", 0)?;
                key
            }
            Self::Anthropic => {
                let (wrapped, key) = maybe_wrap_non_object_root(schema, wrapper_key);
                schema = wrapped;
                normalize_anthropic(&mut schema, "$", 0)?;
                key
            }
            Self::Gemini => {
                normalize_gemini(&mut schema, 0)?;
                None
            }
            Self::Generic => None,
        };

        Ok(PreparedWireSchema { schema, unwrap_key })
    }
}

/// Wire schema ready to send to a provider plus optional wrapper unwrapping instructions.
#[derive(Debug, Clone, PartialEq)]
pub struct PreparedWireSchema {
    schema: Value,
    unwrap_key: Option<&'static str>,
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

    /// Unwrap a provider response JSON value back to the caller's original schema shape.
    pub fn unwrap_value(&self, value: Value) -> Result<Value, SchemaDialectError> {
        let Some(key) = self.unwrap_key else {
            return Ok(value);
        };
        let Value::Object(mut map) = value else {
            return Err(SchemaDialectError::MissingWrapperField { key });
        };
        map.remove(key)
            .ok_or(SchemaDialectError::MissingWrapperField { key })
    }

    /// Best-effort unwrap for streaming partial JSON previews.
    pub fn unwrap_partial(&self, value: Value) -> Option<Value> {
        let Some(key) = self.unwrap_key else {
            return Some(value);
        };
        match value {
            Value::Object(mut map) => map.remove(key),
            _ => None,
        }
    }
}

/// Failure while lowering a JSON Schema to a provider wire dialect or unwrapping wire output.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum SchemaDialectError {
    #[error("structured-output schema must be a JSON object")]
    RootMustBeObject,
    #[error("schema nesting exceeded maximum supported depth ({MAX_SCHEMA_DEPTH})")]
    MaxDepthExceeded,
    #[error(
        "schema at `{path}` uses an open dynamic map (`additionalProperties`), which is not representable in `{dialect}` strict mode; use a list of key-value structs or SchemaDialect::Generic"
    )]
    UnsupportedOpenMap { dialect: &'static str, path: String },
    #[error("wire structured output is missing expected wrapper field `{key}`")]
    MissingWrapperField { key: &'static str },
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
    let mut defs = None;
    let mut definitions = None;
    if let Some(map) = schema.as_object_mut() {
        defs = map.remove("$defs");
        definitions = map.remove("definitions");
    }

    let mut props = Map::new();
    props.insert(key.to_string(), schema);

    let mut root = Map::new();
    root.insert("type".to_string(), json!("object"));
    root.insert("properties".to_string(), Value::Object(props));
    root.insert("required".to_string(), json!([key]));
    root.insert("additionalProperties".to_string(), Value::Bool(false));
    if let Some(d) = defs {
        root.insert("$defs".to_string(), d);
    }
    if let Some(d) = definitions {
        root.insert("definitions".to_string(), d);
    }

    (Value::Object(root), Some(key))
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

fn normalize_openai_strict(
    node: &mut Value,
    path: &str,
    depth: usize,
) -> Result<(), SchemaDialectError> {
    if depth > MAX_SCHEMA_DEPTH {
        return Err(SchemaDialectError::MaxDepthExceeded);
    }
    let Some(map) = node.as_object_mut() else {
        return Ok(());
    };

    map.remove("$schema");

    if let Some(one_of) = map.remove("oneOf") {
        map.entry("anyOf".to_string()).or_insert(one_of);
    }

    if is_object_node(map) {
        if has_open_additional_properties(map) {
            return Err(SchemaDialectError::UnsupportedOpenMap {
                dialect: "openai-strict",
                path: path.to_string(),
            });
        }
        map.insert("additionalProperties".to_string(), Value::Bool(false));

        let existing_required: Vec<String> = map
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
                normalize_openai_strict(prop_schema, &child_path, depth + 1)?;
                if !existing_required.iter().any(|req| req == prop_name) {
                    make_nullable(prop_schema);
                }
            }
            map.insert("required".to_string(), Value::Array(all_keys));
        } else if !map.contains_key("properties") {
            map.insert("properties".to_string(), Value::Object(Map::new()));
            map.insert("required".to_string(), Value::Array(Vec::new()));
        }
    }

    recurse_schema_children(map, path, depth, normalize_openai_strict)
}

fn normalize_anthropic(
    node: &mut Value,
    path: &str,
    depth: usize,
) -> Result<(), SchemaDialectError> {
    if depth > MAX_SCHEMA_DEPTH {
        return Err(SchemaDialectError::MaxDepthExceeded);
    }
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
            normalize_anthropic(prop_schema, &child_path, depth + 1)?;
        }
    }

    recurse_schema_children(map, path, depth, normalize_anthropic)
}

fn normalize_gemini(node: &mut Value, depth: usize) -> Result<(), SchemaDialectError> {
    if depth > MAX_SCHEMA_DEPTH {
        return Err(SchemaDialectError::MaxDepthExceeded);
    }
    let Some(map) = node.as_object_mut() else {
        return Ok(());
    };

    map.remove("$schema");

    if let Some(const_val) = map.remove("const") {
        map.insert("enum".to_string(), Value::Array(vec![const_val]));
    }

    if let Some(Value::Object(props)) = map.get_mut("properties") {
        for prop_schema in props.values_mut() {
            normalize_gemini(prop_schema, depth + 1)?;
        }
    }
    if let Some(additional) = map.get_mut("additionalProperties") {
        normalize_gemini(additional, depth + 1)?;
    }

    if let Some(child) = map.get_mut("items") {
        normalize_gemini(child, depth + 1)?;
    }
    for key in ["prefixItems", "anyOf", "oneOf", "allOf"] {
        if let Some(Value::Array(items)) = map.get_mut(key) {
            for item in items {
                normalize_gemini(item, depth + 1)?;
            }
        }
    }
    for key in ["$defs", "definitions"] {
        if let Some(Value::Object(defs)) = map.get_mut(key) {
            for def in defs.values_mut() {
                normalize_gemini(def, depth + 1)?;
            }
        }
    }
    Ok(())
}

fn recurse_schema_children(
    map: &mut Map<String, Value>,
    path: &str,
    depth: usize,
    visitor: fn(&mut Value, &str, usize) -> Result<(), SchemaDialectError>,
) -> Result<(), SchemaDialectError> {
    if let Some(items) = map.get_mut("items") {
        let child_path = format!("{path}.items");
        visitor(items, &child_path, depth + 1)?;
    }
    for key in ["prefixItems", "anyOf", "oneOf", "allOf"] {
        if let Some(Value::Array(items)) = map.get_mut(key) {
            for (index, item) in items.iter_mut().enumerate() {
                let child_path = format!("{path}.{key}[{index}]");
                visitor(item, &child_path, depth + 1)?;
            }
        }
    }
    for key in ["$defs", "definitions"] {
        if let Some(Value::Object(defs)) = map.get_mut(key) {
            for (def_name, def_schema) in defs.iter_mut() {
                let child_path = format!("{path}.{key}.{def_name}");
                visitor(def_schema, &child_path, depth + 1)?;
            }
        }
    }
    Ok(())
}

fn make_nullable(schema: &mut Value) {
    let Some(map) = schema.as_object_mut() else {
        return;
    };

    if let Some(ty) = map.get_mut("type") {
        match ty {
            Value::String(s) if s != "null" => {
                let existing = s.clone();
                *ty = json!([existing, "null"]);
                return;
            }
            Value::Array(arr) => {
                if !arr.iter().any(|v| v.as_str() == Some("null")) {
                    arr.push(Value::String("null".to_string()));
                }
                return;
            }
            _ => return,
        }
    }

    if let Some(Value::Array(variants)) = map.get_mut("anyOf") {
        let already_null = variants.iter().any(|v| {
            v.as_object()
                .and_then(|obj| obj.get("type"))
                .and_then(Value::as_str)
                == Some("null")
        });
        if !already_null {
            variants.push(json!({ "type": "null" }));
        }
        return;
    }

    if map.contains_key("$ref") || map.contains_key("enum") {
        let original = std::mem::replace(schema, Value::Null);
        *schema = json!({
            "anyOf": [
                original,
                { "type": "null" }
            ]
        });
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
