use jsonschema::Draft;
use serde_json::Value;
use siumai_runtime::tool::ToolArgumentError;

use crate::limits::fits_json;

const MAX_JSON_DEPTH: usize = 32;
const MAX_JSON_NODES: usize = 4096;

pub(crate) fn compile(schema: &Value) -> Result<jsonschema::Validator, &'static str> {
    let mut nodes = MAX_JSON_NODES;
    let mut expanded_nodes = MAX_JSON_NODES;
    check_structure(schema, 0, &mut nodes)?;
    check_references(schema, schema, Draft::default(), 0, &mut expanded_nodes)?;
    jsonschema::options()
        .with_retriever(OfflineSchemas)
        .with_pattern_options(
            jsonschema::PatternOptions::fancy_regex()
                .backtrack_limit(10_000)
                .size_limit(128 * 1024)
                .dfa_size_limit(128 * 1024),
        )
        .build(schema)
        .map_err(|_| "invalid or unsupported MCP tool input schema")
}

pub(crate) fn validate(
    validator: &jsonschema::Validator,
    arguments: &Value,
    maximum_bytes: usize,
) -> Result<(), ToolArgumentError> {
    if !arguments.is_object() {
        return Err(ToolArgumentError::new(
            "MCP tool arguments must be a JSON object",
        ));
    }
    let mut remaining = MAX_JSON_NODES;
    if check_structure(arguments, 0, &mut remaining).is_err()
        || !fits_json(arguments, maximum_bytes)
    {
        return Err(ToolArgumentError::new(
            "MCP tool arguments exceeded the local validation limits",
        ));
    }
    if !validator.is_valid(arguments) {
        return Err(ToolArgumentError::new(
            "MCP tool arguments do not satisfy the discovered input schema",
        ));
    }
    Ok(())
}

fn check_structure(value: &Value, depth: usize, remaining: &mut usize) -> Result<(), &'static str> {
    charge_node(depth, remaining)?;
    let check_child = |child: &Value| check_structure(child, depth + 1, remaining);
    match value {
        Value::Object(object) => object.values().try_for_each(check_child),
        Value::Array(children) => children.iter().try_for_each(check_child),
        _ => Ok(()),
    }
}

fn check_references(
    schema: &Value,
    root: &Value,
    draft: Draft,
    depth: usize,
    remaining: &mut usize,
) -> Result<(), &'static str> {
    charge_node(depth, remaining)?;
    let draft = draft.detect(schema);
    if schema.get("$dynamicRef").is_some()
        || schema.get("$recursiveRef").is_some()
        || (depth != 0 && schema.get(draft.id_keyword()).is_some())
    {
        return Err(
            "MCP input schema contains an unsupported reference or embedded schema resource",
        );
    }
    if let Some(reference) = schema.get("$ref").and_then(Value::as_str) {
        let pointer = reference
            .strip_prefix('#')
            .filter(|pointer| pointer.starts_with('/') && !pointer.contains('%'));
        let target = pointer
            .and_then(|pointer| root.pointer(pointer))
            .ok_or("MCP input schema references must be local JSON pointers")?;
        check_references(target, root, draft, depth + 1, remaining)?;
    }
    for child in draft.subresources_of(schema) {
        check_references(child, root, draft, depth + 1, remaining)?;
    }
    Ok(())
}

fn charge_node(depth: usize, remaining: &mut usize) -> Result<(), &'static str> {
    if depth > MAX_JSON_DEPTH || *remaining == 0 {
        return Err("MCP JSON value exceeded the local depth or node limit");
    }
    *remaining -= 1;
    Ok(())
}

struct OfflineSchemas;

impl jsonschema::Retrieve for OfflineSchemas {
    fn retrieve(
        &self,
        _uri: &jsonschema::Uri<String>,
    ) -> Result<Value, Box<dyn std::error::Error + Send + Sync>> {
        Err(
            std::io::Error::other("external JSON Schema retrieval is disabled for MCP tools")
                .into(),
        )
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn validates_local_references_and_rejects_external_and_cyclic_references() {
        let schema = json!({
            "type": "object",
            "properties": {"key": {"$ref": "#/$defs/key"}},
            "$defs": {"key": {"type": "string", "minLength": 1}}
        });
        let validator = compile(&schema).unwrap();
        assert!(validate(&validator, &json!({"key": "rust"}), 256).is_ok());
        assert!(validate(&validator, &json!({"key": 42}), 256).is_err());
        assert!(compile(&json!({"$ref": "https://schema.example.test/data"})).is_err());
        assert!(
            compile(&json!({"$ref": "#/$defs/loop", "$defs": {"loop": {"$ref": "#/$defs/loop"}}}))
                .is_err()
        );
    }

    #[test]
    fn bounds_schema_and_argument_complexity() {
        let mut deep = json!({});
        for _ in 0..MAX_JSON_DEPTH {
            deep = json!({"properties": {"nested": deep}});
        }
        assert!(compile(&deep).is_err());
        assert!(compile(&json!({"enum": vec![0; MAX_JSON_NODES]})).is_err());
        let validator = compile(&json!({"type": "object"})).unwrap();
        assert!(validate(&validator, &json!({"key": "large"}), 10).is_err());
        assert!(validate(&validator, &deep, usize::MAX).is_err());
    }

    #[test]
    fn literal_schema_keywords_in_instance_data_are_preserved() {
        let arguments = json!({"record": {"$ref": "literal value", "$id": "record"}});
        let schema =
            json!({"type": "object", "properties": {"record": {"const": arguments["record"]}}});
        assert!(validate(&compile(&schema).unwrap(), &arguments, 256).is_ok());
    }
}
