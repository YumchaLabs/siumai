use std::collections::HashSet;

use serde_json::Value;
use siumai_core::Error;

/// Check the documented Bedrock Draft 2020-12 restrictions at schema nodes.
pub(super) fn validate(root: &Value) -> Result<(), Error> {
    SchemaCheck {
        root,
        active: HashSet::new(),
        visited: HashSet::new(),
        optional_properties: 0,
        union_properties: 0,
    }
    .visit(root, 0)
}

struct SchemaCheck<'a> {
    root: &'a Value,
    active: HashSet<*const Value>,
    visited: HashSet<*const Value>,
    optional_properties: usize,
    union_properties: usize,
}

impl SchemaCheck<'_> {
    fn visit(&mut self, schema: &Value, depth: usize) -> Result<(), Error> {
        if depth > 128 {
            return Err(Error::invalid_input(
                "Bedrock structured output schema is too deeply nested",
            ));
        }
        let Some(fields) = schema.as_object() else {
            return Ok(());
        };
        let id = std::ptr::from_ref(schema);
        if self.visited.contains(&id) {
            return Ok(());
        }
        if !self.active.insert(id) {
            return Err(Error::invalid_input(
                "Bedrock structured output does not support recursive schemas",
            ));
        }
        let object_type = fields.get("type").is_some_and(|kind| {
            kind.as_str() == Some("object")
                || kind
                    .as_array()
                    .is_some_and(|types| types.iter().any(|kind| kind.as_str() == Some("object")))
        });
        if (object_type
            || fields.contains_key("properties")
            || fields.contains_key("additionalProperties"))
            && fields.get("additionalProperties").and_then(Value::as_bool) != Some(false)
        {
            return Err(Error::invalid_input(
                "Bedrock structured output object schemas require additionalProperties: false",
            ));
        }
        if let Some(properties) = fields.get("properties").and_then(Value::as_object) {
            let required: HashSet<_> = fields
                .get("required")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .collect();
            self.optional_properties += properties
                .keys()
                .filter(|name| !required.contains(name.as_str()))
                .count();
            self.union_properties += properties
                .values()
                .filter(|property| {
                    property.get("type").is_some_and(Value::is_array)
                        || property.get("anyOf").is_some()
                })
                .count();
            if self.optional_properties > 12 || self.union_properties > 16 {
                return Err(Error::invalid_input(
                    "Bedrock structured output allows up to 12 optional and 16 union-typed properties",
                ));
            }
        }
        if fields.keys().any(|key| {
            matches!(
                key.as_str(),
                "minimum"
                    | "maximum"
                    | "exclusiveMinimum"
                    | "exclusiveMaximum"
                    | "multipleOf"
                    | "minLength"
                    | "maxLength"
            )
        }) {
            return Err(Error::invalid_input(
                "Bedrock structured output does not support numeric bounds, multipleOf, or string length constraints",
            ));
        }
        if fields
            .get("minItems")
            .is_some_and(|value| !matches!(value.as_f64(), Some(0.0 | 1.0)))
        {
            return Err(Error::invalid_input(
                "Bedrock structured output minItems must be 0 or 1",
            ));
        }
        if fields
            .get("enum")
            .and_then(Value::as_array)
            .is_some_and(|values| {
                values
                    .iter()
                    .any(|value| value.is_object() || value.is_array())
            })
        {
            return Err(Error::invalid_input(
                "Bedrock structured output enum values must be JSON scalars",
            ));
        }
        if let Some(reference) = fields.get("$ref").and_then(Value::as_str) {
            let fragment = reference.strip_prefix('#').ok_or_else(|| {
                Error::invalid_input("Bedrock structured output requires internal $ref references")
            })?;
            let pointer = urlencoding::decode(fragment).map_err(|source| {
                Error::invalid_input("invalid Bedrock structured output $ref").with_source(source)
            })?;
            if (pointer.is_empty() || pointer.starts_with('/'))
                && let Some(target) = self.root.pointer(&pointer)
            {
                self.visit(target, depth + 1)?;
            }
        }
        if fields
            .get("pattern")
            .and_then(Value::as_str)
            .is_some_and(unsupported_pattern)
        {
            return Err(Error::invalid_input(
                "Bedrock structured output patterns cannot use lookaround or backreferences",
            ));
        }
        for (field, child) in fields {
            match field.as_str() {
                "properties" | "patternProperties" | "dependentSchemas" => {
                    if let Some(children) = child.as_object() {
                        for child in children.values() {
                            self.visit(child, depth + 1)?;
                        }
                    }
                }
                "allOf" | "anyOf" | "oneOf" | "prefixItems" => {
                    if let Some(children) = child.as_array() {
                        for child in children {
                            self.visit(child, depth + 1)?;
                        }
                    }
                }
                "items"
                | "contains"
                | "not"
                | "if"
                | "then"
                | "else"
                | "propertyNames"
                | "unevaluatedItems"
                | "unevaluatedProperties" => self.visit(child, depth + 1)?,
                _ => {}
            }
        }
        self.active.remove(&id);
        self.visited.insert(id);
        for field in ["$defs", "definitions"] {
            if let Some(definitions) = fields.get(field).and_then(Value::as_object) {
                for child in definitions.values() {
                    self.visit(child, depth + 1)?;
                }
            }
        }
        Ok(())
    }
}

fn unsupported_pattern(pattern: &str) -> bool {
    let mut in_class = false;
    let mut bytes = pattern.as_bytes();
    while let Some((&byte, rest)) = bytes.split_first() {
        bytes = rest;
        match byte {
            b'\\' => {
                let Some((&escaped, rest)) = bytes.split_first() else {
                    break;
                };
                bytes = rest;
                if !in_class
                    && (matches!(escaped, b'1'..=b'9')
                        || (escaped == b'k' && rest.starts_with(b"<")))
                {
                    return true;
                }
            }
            b'[' => in_class = true,
            b']' => in_class = false,
            b'(' if !in_class
                && [b"?=".as_slice(), b"?!", b"?<=", b"?<!"]
                    .iter()
                    .any(|prefix| bytes.starts_with(prefix)) =>
            {
                return true;
            }
            _ => {}
        }
    }
    false
}
