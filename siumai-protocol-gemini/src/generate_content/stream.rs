use serde::Serialize;
use serde_json::{Map, Value, json};
use siumai_core::{
    ContentPart, DecoderLifecycle, Error, ErrorKind, LanguageResponse, LanguageStreamDecoder,
    LanguageStreamEvent, ModelId, PartialLanguageOutput, ProviderScope, PublicDiagnosticText,
    ResponseDiagnostics, StreamTerminal, UsageUpdate,
};

use crate::partial_output;

use super::language::{
    MAX_RESPONSE_BODY_BYTES, UsageMetadataWire, compatible_text_part, encoded_json_size,
    is_code_part, merge_response_text, project_response_part, project_response_value,
    valid_bounded_text,
};

pub(super) const MAX_STREAM_FRAME_BYTES: usize = 16 * 1024 * 1024;
const MAX_STREAM_PARTS: usize = 256;
const MAX_STREAM_METADATA_BYTES: usize = 1024 * 1024;
const MAX_STREAM_ID_BYTES: usize = 4 * 1024;

/// EOF-settled decoder for stable v1 Generate Content SSE data frames.
pub struct GenerateContentStreamDecoder {
    scope: ProviderScope,
    requested_model: ModelId,
    lifecycle: DecoderLifecycle,
    diagnostics: ResponseDiagnostics,
    response_id: Option<String>,
    response_model: Option<ModelId>,
    model_status: Option<Value>,
    prompt_feedback: Option<Value>,
    usage_metadata: Option<Map<String, Value>>,
    candidate_metadata: Map<String, Value>,
    candidate_metadata_bytes: usize,
    grounding: Option<GroundingMetadata>,
    parts: Vec<Value>,
    part_bytes: usize,
    finish_reason: Option<String>,
    prompt_blocked: bool,
    candidate_seen: bool,
    started: bool,
    open_text: Option<OpenText>,
}

impl std::fmt::Debug for GenerateContentStreamDecoder {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("GenerateContentStreamDecoder")
            .field("terminal_seen", &self.lifecycle.terminal_seen())
            .field("finish_seen", &self.lifecycle.finish_seen())
            .field("has_response_id", &self.response_id.is_some())
            .field("parts", &self.parts.len())
            .field("has_finish_reason", &self.finish_reason.is_some())
            .field("prompt_blocked", &self.prompt_blocked)
            .finish()
    }
}

impl GenerateContentStreamDecoder {
    pub fn new(scope: ProviderScope, requested_model: ModelId) -> Self {
        Self {
            scope,
            requested_model,
            lifecycle: DecoderLifecycle::default(),
            diagnostics: ResponseDiagnostics::default(),
            response_id: None,
            response_model: None,
            model_status: None,
            prompt_feedback: None,
            usage_metadata: None,
            candidate_metadata: Map::new(),
            candidate_metadata_bytes: 2,
            grounding: None,
            parts: Vec::new(),
            part_bytes: 0,
            finish_reason: None,
            prompt_blocked: false,
            candidate_seen: false,
            started: false,
            open_text: None,
        }
    }

    fn decode_frame(&mut self, frame: &str) -> Result<Vec<LanguageStreamEvent>, Error> {
        if frame.len() > MAX_STREAM_FRAME_BYTES {
            return Err(Error::new(
                ErrorKind::ResponseLimit,
                "Gemini Generate Content SSE frame exceeded the protocol limit",
            ));
        }
        let trimmed = frame.trim();
        if trimmed.is_empty() {
            return Ok(Vec::new());
        }
        if trimmed == "[DONE]" {
            if self.finish_reason.is_some() || self.prompt_blocked {
                return Ok(Vec::new());
            }
            return Err(Error::protocol_violation(
                "stable Gemini Generate Content does not define a DONE sentinel",
            ));
        }
        let value = serde_json::from_str::<Value>(trimmed).map_err(|source| {
            Error::new(
                ErrorKind::Protocol,
                "provider returned malformed Gemini Generate Content SSE JSON",
            )
            .with_source(source)
        })?;
        if value.get("error").is_some_and(|error| !error.is_null()) {
            let error = self.in_band_error(&value);
            let partial = self.partial_output();
            let terminal = if error.kind() == ErrorKind::Cancelled {
                StreamTerminal::Cancelled {
                    reason: error.message().to_string(),
                    partial,
                }
            } else {
                StreamTerminal::Failed { error, partial }
            };
            return Ok(vec![LanguageStreamEvent::Terminal(terminal)]);
        }
        let object = value.as_object().ok_or_else(|| {
            Error::protocol_violation("Gemini Generate Content SSE frame was not an object")
        })?;

        self.update_identity(object)?;
        let mut events = Vec::new();
        if !self.started {
            self.started = true;
            events.push(LanguageStreamEvent::Started {
                id: self.response_id.clone(),
                model: Some(
                    self.response_model
                        .clone()
                        .unwrap_or_else(|| self.requested_model.clone()),
                ),
            });
        }

        if let Some(model_status) = object.get("modelStatus").filter(|value| !value.is_null()) {
            ensure_value_limit(model_status, MAX_STREAM_METADATA_BYTES)?;
            self.model_status = Some(model_status.clone());
        }
        if let Some(prompt_feedback) = object
            .get("promptFeedback")
            .filter(|value| !value.is_null())
        {
            self.record_prompt_feedback(prompt_feedback, &mut events)?;
        }
        if let Some(candidates) = object.get("candidates").filter(|value| !value.is_null()) {
            self.record_candidates(candidates, &mut events)?;
        }
        if let Some(usage_metadata) = object.get("usageMetadata").filter(|value| !value.is_null()) {
            let incoming = usage_metadata.as_object().ok_or_else(|| {
                Error::protocol_violation(
                    "Gemini Generate Content streamed malformed usage metadata",
                )
            })?;
            let mut merged = self.usage_metadata.clone().unwrap_or_default();
            for (key, value) in incoming {
                if !value.is_null() {
                    merged.insert(key.clone(), value.clone());
                }
            }
            ensure_value_limit(&merged, MAX_STREAM_METADATA_BYTES)?;
            let wire = serde_json::from_value::<UsageMetadataWire>(Value::Object(merged.clone()))
                .map_err(|source| {
                Error::protocol_violation(
                    "Gemini Generate Content streamed malformed usage metadata",
                )
                .with_source(source)
            })?;
            let usage = super::language::decode_usage(Some(wire))?;
            self.usage_metadata = Some(merged);
            events.push(LanguageStreamEvent::Usage(UsageUpdate::snapshot(usage)));
        }
        Ok(events)
    }

    fn update_identity(&mut self, object: &Map<String, Value>) -> Result<(), Error> {
        if self.response_id.is_none()
            && let Some(response_id) = object
                .get("responseId")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|value| !value.is_empty())
        {
            if !valid_bounded_text(response_id, MAX_STREAM_ID_BYTES) {
                return Err(Error::protocol_violation(
                    "Gemini Generate Content stream returned an invalid response ID",
                ));
            }
            self.response_id = Some(response_id.to_string());
        }
        if self.response_model.is_none()
            && let Some(model) = object
                .get("modelVersion")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|value| !value.is_empty())
        {
            let model = ModelId::new(model).map_err(|source| {
                Error::protocol_violation(
                    "Gemini Generate Content stream returned an invalid model ID",
                )
                .with_source(source)
            })?;
            self.response_model = Some(model);
        }
        Ok(())
    }

    fn record_prompt_feedback(
        &mut self,
        prompt_feedback: &Value,
        events: &mut Vec<LanguageStreamEvent>,
    ) -> Result<(), Error> {
        ensure_value_limit(prompt_feedback, MAX_STREAM_METADATA_BYTES)?;
        let block_reason = prompt_feedback.get("blockReason").and_then(Value::as_str);
        if block_reason.is_some_and(|reason| !valid_bounded_text(reason, 128)) {
            return Err(Error::protocol_violation(
                "Gemini streamed an invalid prompt block reason",
            ));
        }
        self.prompt_feedback = Some(prompt_feedback.clone());
        if block_reason.is_some_and(|reason| reason != "BLOCK_REASON_UNSPECIFIED") {
            if self.candidate_seen || self.finish_reason.is_some() {
                return Err(Error::protocol_violation(
                    "Gemini stream combined prompt blocking with a response candidate",
                ));
            }
            self.close_open_text(events);
            self.prompt_blocked = true;
        }
        Ok(())
    }

    fn record_candidates(
        &mut self,
        candidates: &Value,
        events: &mut Vec<LanguageStreamEvent>,
    ) -> Result<(), Error> {
        let candidates = candidates.as_array().ok_or_else(|| {
            Error::protocol_violation("Gemini streamed candidates were not an array")
        })?;
        if candidates.len() > 1 {
            return Err(Error::new(
                ErrorKind::Unsupported,
                "portable Gemini Generate Content streams support exactly one candidate",
            ));
        }
        let Some(candidate) = candidates.first() else {
            return Ok(());
        };
        if self.prompt_blocked {
            return Err(Error::protocol_violation(
                "Gemini stream emitted a candidate after prompt blocking",
            ));
        }
        let candidate = candidate.as_object().ok_or_else(|| {
            Error::protocol_violation("Gemini streamed candidate was not an object")
        })?;
        if candidate.get("index").and_then(Value::as_u64).unwrap_or(0) != 0 {
            return Err(Error::protocol_violation(
                "Gemini portable stream candidate had a non-zero index",
            ));
        }
        self.candidate_seen = true;

        if let Some(content) = candidate.get("content").filter(|value| !value.is_null()) {
            let content = content.as_object().ok_or_else(|| {
                Error::protocol_violation("Gemini streamed candidate content was not an object")
            })?;
            if content
                .get("role")
                .and_then(Value::as_str)
                .is_some_and(|role| role != "model")
            {
                return Err(Error::protocol_violation(
                    "Gemini streamed candidate used an invalid content role",
                ));
            }
            let parts = match content.get("parts") {
                None | Some(Value::Null) => &[][..],
                Some(Value::Array(parts)) => parts.as_slice(),
                Some(_) => {
                    return Err(Error::protocol_violation(
                        "Gemini streamed candidate content parts were not an array",
                    ));
                }
            };
            if self.finish_reason.is_some() && !parts.is_empty() {
                return Err(Error::protocol_violation(
                    "Gemini stream emitted content after its finish reason",
                ));
            }
            for part in parts {
                self.record_part(part.clone(), events)?;
            }
        }

        let mut metadata_updated = false;
        for (key, value) in candidate {
            if matches!(key.as_str(), "content" | "finishReason" | "index") {
                continue;
            }
            if key == "groundingMetadata" {
                if !value.is_null() {
                    let fields = value.as_object().ok_or_else(|| {
                        Error::protocol_violation(
                            "Gemini streamed grounding metadata was not an object",
                        )
                    })?;
                    self.grounding
                        .get_or_insert_with(GroundingMetadata::new)
                        .record(fields)?;
                }
                continue;
            }
            self.candidate_metadata.insert(key.clone(), value.clone());
            metadata_updated = true;
        }
        if metadata_updated {
            self.candidate_metadata_bytes = encoded_len(&self.candidate_metadata)?;
        }
        let grounding_bytes = self.grounding.as_ref().map_or(0, |grounding| {
            grounding.encoded_bytes
                + r#""groundingMetadata":"#.len()
                + usize::from(!self.candidate_metadata.is_empty())
        });
        ensure_size_limit(
            self.candidate_metadata_bytes + grounding_bytes,
            MAX_STREAM_METADATA_BYTES,
        )?;
        if let Some(reason) = candidate.get("finishReason").and_then(Value::as_str) {
            if !valid_bounded_text(reason, 128) {
                return Err(Error::protocol_violation(
                    "Gemini streamed an invalid finish reason",
                ));
            }
            if reason == "FINISH_REASON_UNSPECIFIED" {
                return Ok(());
            }
            match &self.finish_reason {
                Some(existing) if existing != reason => {
                    return Err(Error::protocol_violation(
                        "Gemini stream changed its finish reason",
                    ));
                }
                Some(_) => {}
                None => {
                    self.finish_reason = Some(reason.to_string());
                    self.close_open_text(events);
                }
            }
        }
        Ok(())
    }

    fn record_part(
        &mut self,
        part: Value,
        events: &mut Vec<LanguageStreamEvent>,
    ) -> Result<(), Error> {
        let bytes = encoded_len(&part)?;
        ensure_size_limit(bytes, MAX_STREAM_METADATA_BYTES)?;
        ensure_size_limit(self.part_bytes + bytes, MAX_RESPONSE_BODY_BYTES)?;
        self.part_bytes += bytes;
        let code_part = is_code_part(&part);
        let text = part.get("text").and_then(Value::as_str).map(str::to_string);
        let reasoning = super::language::response_thought(&part)?;
        if text.as_deref() == Some("") && compatible_text_part(&part) {
            return Ok(());
        }

        if let Some(text) = text
            && !code_part
        {
            let companion = !compatible_text_part(&part);
            let part_index = self.append_part(part)?;
            let kind = if reasoning {
                TextKind::Reasoning
            } else {
                TextKind::Text
            };
            if text.is_empty() {
                self.close_open_text(events);
            } else {
                self.open_text(kind, part_index, events);
            }
            if companion {
                let mut projected = Vec::new();
                project_response_part(
                    &self.parts[part_index],
                    &self.scope,
                    &self.requested_model,
                    self.response_id.as_deref(),
                    0,
                    part_index,
                    &mut projected,
                    &mut Vec::new(),
                )?;
                // Forward the native part before its portable delta so SSE can emit it atomically.
                events.extend(projected.into_iter().filter_map(|part| match part {
                    ContentPart::ProviderOpaque(item) => {
                        Some(LanguageStreamEvent::ProviderOpaque(item))
                    }
                    _ => None,
                }));
            }
            if !text.is_empty() {
                let id = self
                    .open_text
                    .as_ref()
                    .ok_or_else(|| {
                        Error::new(
                            ErrorKind::Internal,
                            "Gemini stream text state was not initialized",
                        )
                    })?
                    .id
                    .clone();
                events.push(match kind {
                    TextKind::Text => LanguageStreamEvent::TextDelta { id, delta: text },
                    TextKind::Reasoning => LanguageStreamEvent::ReasoningDelta { id, delta: text },
                });
            }
            return Ok(());
        }

        self.close_open_text(events);
        if self.parts.len() >= MAX_STREAM_PARTS {
            return Err(Error::new(
                ErrorKind::ResponseLimit,
                "Gemini Generate Content stream exceeded the part limit",
            ));
        }
        let part_index = self.parts.len();
        self.parts.push(part.clone());

        let mut projected = Vec::new();
        let mut warnings = Vec::new();
        project_response_part(
            &part,
            &self.scope,
            &self.requested_model,
            self.response_id.as_deref(),
            0,
            part_index,
            &mut projected,
            &mut warnings,
        )?;
        if part.get("functionCall").is_some() && !code_part {
            if let Some(call) = projected.into_iter().find_map(|part| match part {
                ContentPart::ToolCall(call) => Some(call),
                _ => None,
            }) {
                events.push(LanguageStreamEvent::ToolCall(call));
            }
        } else if (code_part
            || (part.get("inlineData").is_none() && part.get("fileData").is_none()))
            && let Some(item) = projected.into_iter().find_map(|part| match part {
                ContentPart::ProviderOpaque(item) => Some(item),
                _ => None,
            })
        {
            events.push(LanguageStreamEvent::ProviderOpaque(item));
        }
        Ok(())
    }

    fn append_part(&mut self, part: Value) -> Result<usize, Error> {
        if let Some(previous) = self.parts.last_mut()
            && merge_response_text(previous, &part)
        {
            return Ok(self.parts.len() - 1);
        }
        if self.parts.len() >= MAX_STREAM_PARTS {
            return Err(Error::new(
                ErrorKind::ResponseLimit,
                "Gemini Generate Content stream exceeded the part limit",
            ));
        }
        let index = self.parts.len();
        self.parts.push(part);
        Ok(index)
    }

    fn open_text(
        &mut self,
        kind: TextKind,
        part_index: usize,
        events: &mut Vec<LanguageStreamEvent>,
    ) {
        if self
            .open_text
            .as_ref()
            .is_some_and(|open| open.kind == kind && open.part_index == part_index)
        {
            return;
        }
        self.close_open_text(events);
        let id = match kind {
            TextKind::Text => format!("gemini-text-0-{part_index}"),
            TextKind::Reasoning => format!("gemini-reasoning-0-{part_index}"),
        };
        events.push(match kind {
            TextKind::Text => LanguageStreamEvent::TextStart { id: id.clone() },
            TextKind::Reasoning => LanguageStreamEvent::ReasoningStart { id: id.clone() },
        });
        self.open_text = Some(OpenText {
            id,
            kind,
            part_index,
        });
    }

    fn close_open_text(&mut self, events: &mut Vec<LanguageStreamEvent>) {
        let Some(open) = self.open_text.take() else {
            return;
        };
        events.push(match open.kind {
            TextKind::Text => LanguageStreamEvent::TextEnd { id: open.id },
            TextKind::Reasoning => LanguageStreamEvent::ReasoningEnd { id: open.id },
        });
    }

    fn terminal_response(&self) -> Result<Result<LanguageResponse, Error>, Error> {
        let mut root = Map::new();
        if let Some(response_id) = &self.response_id {
            root.insert("responseId".to_string(), Value::String(response_id.clone()));
        }
        if let Some(model) = &self.response_model {
            root.insert(
                "modelVersion".to_string(),
                Value::String(model.as_str().to_string()),
            );
        }
        if let Some(model_status) = &self.model_status {
            root.insert("modelStatus".to_string(), model_status.clone());
        }
        if let Some(prompt_feedback) = &self.prompt_feedback {
            root.insert("promptFeedback".to_string(), prompt_feedback.clone());
        }
        if let Some(usage_metadata) = &self.usage_metadata {
            root.insert(
                "usageMetadata".to_string(),
                Value::Object(usage_metadata.clone()),
            );
        }

        if let Some(finish_reason) = &self.finish_reason {
            let mut candidate = self.candidate_metadata.clone();
            if let Some(grounding) = &self.grounding {
                candidate.insert(
                    "groundingMetadata".to_string(),
                    Value::Object(grounding.fields.clone()),
                );
            }
            candidate.insert("index".to_string(), Value::from(0));
            candidate.insert("content".to_string(), json!({"role": "model"}));
            candidate.insert(
                "finishReason".to_string(),
                Value::String(finish_reason.clone()),
            );
            root.insert(
                "candidates".to_string(),
                Value::Array(vec![Value::Object(candidate)]),
            );
        }
        project_response_value(
            &Value::Object(root),
            &self.scope,
            &self.requested_model,
            Some(&self.parts),
        )
    }

    fn partial_output(&self) -> Option<PartialLanguageOutput> {
        let model = self
            .response_model
            .as_ref()
            .unwrap_or(&self.requested_model);
        let mut content = Vec::new();
        let mut warnings = Vec::new();
        for (part_index, part) in self.parts.iter().enumerate() {
            project_response_part(
                part,
                &self.scope,
                model,
                self.response_id.as_deref(),
                0,
                part_index,
                &mut content,
                &mut warnings,
            )
            .ok()?;
        }
        let usage = self
            .usage_metadata
            .clone()
            .map(Value::Object)
            .map(serde_json::from_value::<UsageMetadataWire>)
            .transpose()
            .ok()
            .flatten()
            .and_then(|wire| super::language::decode_usage(Some(wire)).ok())
            .unwrap_or_default();
        partial_output(&content, &usage)
    }

    fn in_band_error(&self, value: &Value) -> Error {
        let status = value
            .get("error")
            .and_then(|error| error.get("status"))
            .and_then(Value::as_str)
            .filter(|status| valid_bounded_text(status, 128));
        let kind = match status {
            Some("INVALID_ARGUMENT" | "NOT_FOUND" | "FAILED_PRECONDITION") => {
                ErrorKind::InvalidInput
            }
            Some("UNAUTHENTICATED") => ErrorKind::Authentication,
            Some("PERMISSION_DENIED") => ErrorKind::Authorization,
            Some("RESOURCE_EXHAUSTED") => ErrorKind::RateLimited,
            Some("DEADLINE_EXCEEDED") => ErrorKind::Timeout,
            Some("UNAVAILABLE") => ErrorKind::Unavailable,
            Some("CANCELLED") => ErrorKind::Cancelled,
            _ => ErrorKind::Provider,
        };
        let mut diagnostics = self.diagnostics.clone();
        if let Some(status) = status.and_then(|status| PublicDiagnosticText::new(status).ok()) {
            diagnostics = diagnostics.with_provider_code(status);
        }
        diagnostics = crate::error::decode_rpc_error_value(value).merge_retry_after(diagnostics);
        let message = match kind {
            ErrorKind::InvalidInput => "Gemini rejected the streaming request",
            ErrorKind::Authentication => "Gemini authentication failed during streaming",
            ErrorKind::Authorization => "Gemini authorization failed during streaming",
            ErrorKind::RateLimited => "Gemini rate limited the streaming request",
            ErrorKind::Timeout => "Gemini streaming request timed out",
            ErrorKind::Unavailable => "Gemini was unavailable during streaming",
            ErrorKind::Cancelled => "Gemini cancelled the streaming request",
            _ => "Gemini Generate Content streaming failed",
        };
        Error::new(kind, message).with_diagnostics(diagnostics)
    }
}

impl LanguageStreamDecoder for GenerateContentStreamDecoder {
    type ProtocolFrame = str;

    fn set_response_diagnostics(&mut self, diagnostics: ResponseDiagnostics) {
        self.diagnostics = diagnostics;
    }

    fn decode(&mut self, frame: &str) -> Result<Vec<LanguageStreamEvent>, Error> {
        self.lifecycle.ensure_decode_allowed()?;
        let events = self.decode_frame(frame)?;
        self.lifecycle.record(&events)?;
        Ok(events)
    }

    fn finish(&mut self) -> Result<Vec<LanguageStreamEvent>, Error> {
        if self.lifecycle.begin_finish()? {
            return Ok(Vec::new());
        }
        if self.finish_reason.is_none() && !self.prompt_blocked {
            return Err(Error::unexpected_eof());
        }
        let response = self.terminal_response()?;
        let mut events = Vec::new();
        if let Ok(response) = &response {
            events.extend(response.content().iter().filter_map(|part| match part {
                ContentPart::Citation(citation) => {
                    Some(LanguageStreamEvent::Citation(citation.clone()))
                }
                _ => None,
            }));
        }
        events.push(LanguageStreamEvent::Terminal(terminal_event(response)));
        self.lifecycle.record(&events)?;
        Ok(events)
    }

    fn terminal_seen(&self) -> bool {
        self.lifecycle.terminal_seen()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TextKind {
    Text,
    Reasoning,
}

#[derive(Debug)]
struct OpenText {
    id: String,
    kind: TextKind,
    part_index: usize,
}

struct GroundingMetadata {
    fields: Map<String, Value>,
    encoded_bytes: usize,
}

impl GroundingMetadata {
    fn new() -> Self {
        Self {
            fields: Map::new(),
            encoded_bytes: 2,
        }
    }

    fn record(&mut self, fields: &Map<String, Value>) -> Result<(), Error> {
        for (key, value) in fields {
            if matches!(key.as_str(), "groundingChunks" | "groundingSupports") {
                if value.is_null() {
                    continue;
                }
                let delta = value.as_array().ok_or_else(|| {
                    Error::protocol_violation(
                        "Gemini streamed grounding chunks and supports must be arrays",
                    )
                })?;
                if let Some(Value::Array(previous)) = self.fields.get_mut(key) {
                    if !delta.is_empty() {
                        // Add the new elements without re-encoding accumulated chunks.
                        let added_bytes =
                            encoded_len(value)? - 2 + usize::from(!previous.is_empty());
                        let total = self.encoded_bytes + added_bytes;
                        ensure_size_limit(total, MAX_STREAM_METADATA_BYTES)?;
                        previous.extend(delta.iter().cloned());
                        self.encoded_bytes = total;
                    }
                    continue;
                }
            }
            let total = self.encoded_bytes + encoded_len(value)?;
            let total = match self.fields.get(key) {
                Some(previous) => total - encoded_len(previous)?,
                None => total + encoded_len(key)? + 1 + usize::from(!self.fields.is_empty()),
            };
            ensure_size_limit(total, MAX_STREAM_METADATA_BYTES)?;
            self.fields.insert(key.clone(), value.clone());
            self.encoded_bytes = total;
        }
        Ok(())
    }
}

fn terminal_event(response: Result<LanguageResponse, Error>) -> StreamTerminal {
    match response {
        Ok(response) => StreamTerminal::Completed {
            response: Box::new(response),
        },
        Err(mut error) if error.kind() == ErrorKind::Cancelled => {
            let partial = error.take_partial();
            StreamTerminal::Cancelled {
                reason: error.message().to_string(),
                partial,
            }
        }
        Err(mut error) => {
            let partial = error.take_partial();
            StreamTerminal::Failed { error, partial }
        }
    }
}

fn ensure_value_limit(value: &impl Serialize, maximum: usize) -> Result<(), Error> {
    ensure_size_limit(encoded_len(value)?, maximum)
}

fn encoded_len(value: &impl Serialize) -> Result<usize, Error> {
    encoded_json_size(value).map_err(|source| {
        Error::new(
            ErrorKind::Internal,
            "Gemini stream value could not be measured",
        )
        .with_source(source)
    })
}

fn ensure_size_limit(length: usize, maximum: usize) -> Result<(), Error> {
    if length > maximum {
        Err(Error::new(
            ErrorKind::ResponseLimit,
            "Gemini Generate Content stream value exceeded the protocol limit",
        ))
    } else {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use siumai_core::{
        ApiModeId, LanguageCompletionReason, LanguageIncompleteReason, LanguageTermination,
        PlatformId, ProtocolId, ProviderId, ReplayDomain, ReplayDomainId, UsageValue,
    };

    fn decoder() -> GenerateContentStreamDecoder {
        let scope = ProviderScope::new(ProviderId::new("google").unwrap())
            .with_platform(PlatformId::new("gemini-api").unwrap())
            .with_protocol(ProtocolId::new("gemini-generate-content").unwrap())
            .with_api_mode(ApiModeId::new("generate-content").unwrap())
            .with_replay_domain(ReplayDomain::official(
                ReplayDomainId::new("google-gemini-api").unwrap(),
            ));
        GenerateContentStreamDecoder::new(scope, ModelId::new("gemini-3.6-flash").unwrap())
    }

    #[test]
    fn malformed_thought_cannot_merge_into_a_preceding_text_part() {
        for flag in [json!("true"), json!(null), json!(1)] {
            let frame = json!({"candidates":[{"content":{"role":"model","parts":[{"text":"ok"},{"text":"","thought":flag}]},"finishReason":"STOP"}]});
            let mut decoder = decoder();
            let error =
                project_response_value(&frame, &decoder.scope, &decoder.requested_model, None)
                    .unwrap_err();
            assert_eq!(error.kind(), ErrorKind::Protocol);
            assert_eq!(
                decoder.decode(&frame.to_string()).unwrap_err().kind(),
                ErrorKind::Protocol
            );
        }
    }

    #[test]
    fn empty_parts_only_retain_native_metadata() {
        let signed = json!({"text":"","thought":true,"thoughtSignature":"c2ln"});
        let frame = json!({"candidates":[{"content":{"role":"model","parts":[{"text":""},{"text":"","thought":true},signed]},"finishReason":"STOP"}]});
        let mut decoder = decoder();
        let buffered =
            project_response_value(&frame, &decoder.scope, &decoder.requested_model, None)
                .unwrap()
                .unwrap();
        let events = decoder.decode(&frame.to_string()).unwrap();
        assert!(!events.iter().any(|e| matches!(
            e,
            LanguageStreamEvent::ReasoningStart { .. }
                | LanguageStreamEvent::ReasoningDelta { .. }
                | LanguageStreamEvent::TextStart { .. }
                | LanguageStreamEvent::TextDelta { .. }
        )));
        assert!(events.iter().any(
            |e| matches!(e,LanguageStreamEvent::ProviderOpaque(item) if item.data()==&signed)
        ));
        let terminal = decoder.finish().unwrap();
        let [LanguageStreamEvent::Terminal(StreamTerminal::Completed { response })] =
            terminal.as_slice()
        else {
            panic!("missing terminal")
        };
        for result in [&buffered, response.as_ref()] {
            assert!(
                matches!(result.content(), [ContentPart::ProviderOpaque(item)] if item.data()==&signed)
            );
        }
    }

    #[test]
    fn finish_reason_waits_for_trailing_usage_and_eof() {
        let mut decoder = decoder();
        let frames = [
            json!({
                "responseId": "response-1",
                "modelVersion": "gemini-3.6-flash",
                "candidates": [{
                    "index": 0,
                    "content": {"role": "model", "parts": [{"text": "hello "}]}
                }]
            }),
            json!({
                "responseId": "response-1",
                "candidates": [{
                    "index": 0,
                    "content": {"role": "model", "parts": [
                        {"text": "world"},
                        {"functionCall": {"name": "lookup", "args": {"key": "x"}}}
                    ]},
                    "finishReason": "STOP"
                }]
            }),
            json!({
                "responseId": "response-1",
                "usageMetadata": {
                    "promptTokenCount": 4,
                    "candidatesTokenCount": 2,
                    "totalTokenCount": 6
                }
            }),
        ];

        let mut events = Vec::new();
        for frame in frames {
            events.extend(decoder.decode(&frame.to_string()).unwrap());
        }
        assert_eq!(
            events
                .iter()
                .filter(|event| event.terminal().is_some())
                .count(),
            0
        );
        let terminal_events = decoder.finish().unwrap();
        assert_eq!(terminal_events.len(), 1);
        let LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }) =
            &terminal_events[0]
        else {
            panic!("expected completed terminal");
        };
        assert_eq!(
            response.termination(),
            &LanguageTermination::Completed(LanguageCompletionReason::ToolCalls)
        );
        assert_eq!(response.usage().total_tokens, UsageValue::Known(6));
        assert!(
            response.content().iter().any(|part| {
                matches!(part, ContentPart::Text { text } if text == "hello world")
            })
        );
        let streamed_call = events.iter().find_map(|event| match event {
            LanguageStreamEvent::ToolCall(call) => Some(call),
            _ => None,
        });
        assert_eq!(
            streamed_call.map(|call| call.id()),
            Some("gemini-call:10:response-1:0:1")
        );
        assert_eq!(
            streamed_call.map(|call| call.arguments()),
            Some(&json!({"key": "x"}))
        );
        assert!(response.content().iter().any(|part| {
            matches!(part, ContentPart::ToolCall(call) if call.id() == "gemini-call:10:response-1:0:1")
        }));
        assert!(matches!(decoder.finish(), Err(error) if error.kind() == ErrorKind::Protocol));
    }

    #[test]
    fn stream_and_direct_preserve_code_parts_and_grounding() {
        use super::super::decode_language_response;

        let mut decoder = decoder();
        let code = json!({"executableCode": {"language": "PYTHON", "code": "print(2 + 2)"}, "thoughtSignature": "c2ln"});
        let result = json!({"codeExecutionResult": {"outcome": "OUTCOME_OK", "output": "4\n"}});
        let signed_uri = "https://example.test?token=secret-canary";
        let web = json!({"web": {"uri": signed_uri, "title": "Example"}});
        let maps = json!({"maps": {"uri": "https://maps.example.test/place", "title": "Cafe", "placeId": "places/example"}});
        let duplicate_web = json!({"web": {"uri": signed_uri}});
        let first_support = json!({"groundingChunkIndices": [1]});
        let second_support = json!({"groundingChunkIndices": [0, 2]});
        let grounding = json!({
            "groundingChunks": [web, maps, duplicate_web],
            "groundingSupports": [first_support, second_support],
        });
        let usage = json!({"totalTokenCount": 12});
        let frames = [
            json!({"candidates": [{"content": {"role": "model", "parts": [code]}, "groundingMetadata": {"groundingChunks": [web], "groundingSupports": [first_support]}}]}),
            json!({"candidates": [{"content": {"role": "model", "parts": [result, {"text": "4"}]}, "finishReason": "STOP", "groundingMetadata": {"groundingChunks": [maps, duplicate_web], "groundingSupports": [second_support]}}]}),
            json!({"usageMetadata": usage}),
        ];
        let events: Vec<_> = frames
            .iter()
            .flat_map(|frame| decoder.decode(&frame.to_string()).unwrap())
            .collect();
        let native = events
            .iter()
            .filter_map(|event| match event {
                LanguageStreamEvent::ProviderOpaque(item) => Some(item),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(native.len(), 2);
        assert_eq!(native[0].data(), &code);
        assert_eq!(native[1].data(), &result);
        for item in native {
            assert_eq!(item.provenance().scope(), &decoder.scope);
            assert_eq!(item.provenance().model(), &decoder.requested_model);
        }
        assert!(events.iter().all(|event| event.terminal().is_none()));

        let settled = decoder.finish().unwrap();
        let [
            LanguageStreamEvent::Citation(citation),
            LanguageStreamEvent::Citation(map_citation),
            LanguageStreamEvent::Terminal(StreamTerminal::Completed { response }),
        ] = settled.as_slice()
        else {
            panic!("expected two deduplicated citations and one terminal");
        };
        assert_eq!(citation.title.as_deref(), Some("Example"));
        assert_eq!(citation.url(), Some(signed_uri));
        assert_eq!(citation.source_id, "gemini-grounding-web-0");
        assert_eq!(map_citation.url(), Some("https://maps.example.test/place"));
        assert_eq!(map_citation.title.as_deref(), Some("Cafe"));
        assert_eq!(map_citation.source_id, "gemini-grounding-maps-1");
        assert_eq!(
            response.provider_metadata()["google.generate_content.candidate"]["groundingMetadata"],
            grounding
        );
        assert!(!format!("{settled:?}").contains("?token=secret-canary"));
        assert_eq!(response.output_text().as_deref(), Some("4"));
        assert_eq!(response.usage().total_tokens, UsageValue::Known(12));
        assert!(response.warnings().is_empty());
        let direct_body = json!({"candidates": [{"index": 0, "content": {"role": "model", "parts": [code, result, {"text": "4"}]}, "finishReason": "STOP", "groundingMetadata": grounding}], "usageMetadata": usage});
        let direct = decode_language_response(
            direct_body.to_string().as_bytes(),
            &decoder.scope,
            &decoder.requested_model,
        )
        .unwrap();
        assert_eq!(response.as_ref(), direct.portable().unwrap());
    }

    #[test]
    fn stream_bounds_grounding_metadata_across_frames() {
        let large = "x".repeat(MAX_STREAM_METADATA_BYTES / 2);
        for grounding in [
            [json!({"firstField": large}), json!({"secondField": large})],
            [
                json!({"groundingChunks": [{"web": {"title": large}}]}),
                json!({"groundingChunks": [{"maps": {"title": large}}]}),
            ],
        ] {
            let mut decoder = decoder();
            let [first, second] = grounding.map(|metadata| {
                json!({"candidates": [{"groundingMetadata": metadata}]}).to_string()
            });
            decoder.decode(&first).unwrap();
            assert_eq!(
                decoder.decode(&second).unwrap_err().kind(),
                ErrorKind::ResponseLimit
            );
        }
    }

    #[test]
    fn stream_validates_grounding_citation_indices_against_all_chunks_at_eof() {
        for invalid_index in [json!(-1), json!(2), json!("1")] {
            let mut decoder = decoder();
            let frames = [
                json!({"candidates": [{"groundingMetadata": {"groundingChunks": [{"web": {"uri": "https://first.test"}}]}}]}),
                json!({"candidates": [{"finishReason": "STOP", "groundingMetadata": {
                    "groundingChunks": [{"web": {"uri": "https://second.test"}}],
                    "groundingSupports": [{"groundingChunkIndices": [0, invalid_index]}],
                }}]}),
            ];
            for frame in frames {
                decoder.decode(&frame.to_string()).unwrap();
            }
            assert_eq!(
                decoder.finish().unwrap_err().kind(),
                ErrorKind::ProtocolViolation
            );
        }
    }

    #[test]
    fn clean_eof_without_finish_reason_is_unexpected_eof() {
        let mut decoder = decoder();
        decoder
            .decode(
                &json!({
                    "responseId": "response-2",
                    "candidates": [{
                        "index": 0,
                        "content": {"role": "model", "parts": [{"text": "partial"}]}
                    }]
                })
                .to_string(),
            )
            .unwrap();

        assert!(matches!(
            decoder.finish(),
            Err(error) if error.kind() == ErrorKind::UnexpectedEof
        ));
    }

    #[test]
    fn stream_tolerates_omitted_or_null_candidate_content_parts() {
        let mut decoder = decoder();
        decoder
            .decode(
                &json!({
                    "responseId": "response-empty-parts",
                    "candidates": [{
                        "index": 0,
                        "content": {"role": "model"}
                    }]
                })
                .to_string(),
            )
            .unwrap();
        decoder
            .decode(
                &json!({
                    "responseId": "response-empty-parts",
                    "candidates": [{
                        "index": 0,
                        "content": {"role": "model", "parts": null}
                    }]
                })
                .to_string(),
            )
            .unwrap();
        decoder
            .decode(
                &json!({
                    "responseId": "response-empty-parts",
                    "candidates": [{
                        "index": 0,
                        "content": {"role": "model", "parts": [{"text": "ok"}]},
                        "finishReason": "STOP"
                    }]
                })
                .to_string(),
            )
            .unwrap();
        let events = decoder.finish().unwrap();
        let Some(StreamTerminal::Completed { response }) =
            events.last().and_then(LanguageStreamEvent::terminal)
        else {
            panic!("expected completed response");
        };
        assert_eq!(response.output_text().as_deref(), Some("ok"));
    }

    #[test]
    fn stream_ignores_null_error_empty_keepalives_and_null_optional_fields() {
        let mut decoder = decoder();
        assert!(decoder.decode("").unwrap().is_empty());
        assert!(decoder.decode("   \t\r\n  ").unwrap().is_empty());
        decoder
            .decode(
                &json!({
                    "error": null,
                    "modelStatus": null,
                    "promptFeedback": null,
                    "candidates": null,
                    "usageMetadata": null
                })
                .to_string(),
            )
            .unwrap();
        decoder
            .decode(
                &json!({
                    "error": null,
                    "candidates": [{
                        "index": 0,
                        "content": null
                    }]
                })
                .to_string(),
            )
            .unwrap();
        decoder
            .decode(
                &json!({
                    "error": null,
                    "candidates": [{
                        "index": 0,
                        "content": {"role": "model", "parts": [{"text": "hello"}]},
                        "finishReason": "STOP"
                    }]
                })
                .to_string(),
            )
            .unwrap();
        let events = decoder.finish().unwrap();
        let Some(StreamTerminal::Completed { response }) =
            events.last().and_then(LanguageStreamEvent::terminal)
        else {
            panic!("expected completed response");
        };
        assert_eq!(response.output_text().as_deref(), Some("hello"));
    }

    #[test]
    fn stream_merges_partial_usage_metadata_across_frames_and_shares_with_partial_and_terminal() {
        let mut decoder = decoder();
        let first_events = decoder
            .decode(
                &json!({
                    "candidates": [{
                        "index": 0,
                        "content": {"role": "model", "parts": [{"text": "hi"}]}
                    }],
                    "usageMetadata": {
                        "promptTokenCount": 10,
                        "cachedContentTokenCount": 0,
                        "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 10}]
                    }
                })
                .to_string(),
            )
            .unwrap();
        let first_usage = first_events
            .iter()
            .find_map(|event| match event {
                LanguageStreamEvent::Usage(update) => Some(update.usage()),
                _ => None,
            })
            .expect("first usage event");
        assert_eq!(first_usage.input_tokens, UsageValue::Known(10));
        assert_eq!(first_usage.cache_read_tokens, UsageValue::Known(0));
        assert_eq!(first_usage.output_tokens, UsageValue::Unknown);

        let second_events = decoder
            .decode(
                &json!({
                    "candidates": [{
                        "index": 0,
                        "content": {"role": "model", "parts": [{"text": "!"}]},
                        "finishReason": "STOP"
                    }],
                    "usageMetadata": {
                        "promptTokenCount": null,
                        "candidatesTokenCount": 4,
                        "totalTokenCount": 14,
                        "promptTokensDetails": [{"modality": "TEXT", "tokenCount": 10}, {"modality": "AUDIO", "tokenCount": 2}]
                    }
                })
                .to_string(),
            )
            .unwrap();
        let second_usage = second_events
            .iter()
            .find_map(|event| match event {
                LanguageStreamEvent::Usage(update) => Some(update.usage()),
                _ => None,
            })
            .expect("second usage event");
        assert_eq!(second_usage.input_tokens, UsageValue::Known(10));
        assert_eq!(second_usage.cache_read_tokens, UsageValue::Known(0));
        assert_eq!(second_usage.output_tokens, UsageValue::Known(4));
        assert_eq!(second_usage.total_tokens, UsageValue::Known(14));
        assert_eq!(second_usage.audio_input_tokens, UsageValue::Known(2));

        let partial = decoder.partial_output().expect("partial output");
        assert_eq!(partial.usage().input_tokens, UsageValue::Known(10));
        assert_eq!(partial.usage().cache_read_tokens, UsageValue::Known(0));
        assert_eq!(partial.usage().output_tokens, UsageValue::Known(4));
        assert_eq!(partial.usage().total_tokens, UsageValue::Known(14));

        let settled = decoder.finish().unwrap();
        let Some(StreamTerminal::Completed { response }) =
            settled.last().and_then(LanguageStreamEvent::terminal)
        else {
            panic!("expected completed response");
        };
        assert_eq!(response.usage().input_tokens, UsageValue::Known(10));
        assert_eq!(response.usage().cache_read_tokens, UsageValue::Known(0));
        assert_eq!(response.usage().output_tokens, UsageValue::Known(4));
        assert_eq!(response.usage().total_tokens, UsageValue::Known(14));
        assert_eq!(response.usage().audio_input_tokens, UsageValue::Known(2));
    }

    #[test]
    fn stream_trims_and_preserves_first_established_response_id_and_model_version() {
        let mut decoder = decoder();
        decoder
            .decode(
                &json!({
                    "responseId": "   ",
                    "modelVersion": "",
                    "candidates": [{
                        "index": 0,
                        "content": {"role": "model", "parts": [{"text": "a"}]}
                    }]
                })
                .to_string(),
            )
            .unwrap();
        decoder
            .decode(
                &json!({
                    "responseId": " resp-first ",
                    "modelVersion": " gemini-3.6-flash-001 ",
                    "candidates": [{
                        "index": 0,
                        "content": {"role": "model", "parts": [{"text": "b"}]}
                    }]
                })
                .to_string(),
            )
            .unwrap();
        decoder
            .decode(
                &json!({
                    "responseId": "resp-drifted",
                    "modelVersion": "gemini-3.6-flash-002",
                    "candidates": [{
                        "index": 0,
                        "content": {"role": "model", "parts": [{"text": "c"}]},
                        "finishReason": "STOP"
                    }]
                })
                .to_string(),
            )
            .unwrap();
        let events = decoder.finish().unwrap();
        let Some(StreamTerminal::Completed { response }) =
            events.last().and_then(LanguageStreamEvent::terminal)
        else {
            panic!("expected completed response");
        };
        assert_eq!(response.id(), Some("resp-first"));
        assert_eq!(
            response.model().map(ModelId::as_str),
            Some("gemini-3.6-flash-001")
        );
        assert_eq!(response.output_text().as_deref(), Some("abc"));
    }

    #[test]
    fn stream_tolerates_done_sentinel_only_after_finish_reason_or_prompt_block() {
        let mut early = decoder();
        early
            .decode(
                &json!({
                    "candidates": [{
                        "index": 0,
                        "content": {"role": "model", "parts": [{"text": "partial"}]}
                    }]
                })
                .to_string(),
            )
            .unwrap();
        assert_eq!(
            early.decode("[DONE]").unwrap_err().kind(),
            ErrorKind::ProtocolViolation
        );

        let mut after_finish = decoder();
        after_finish
            .decode(
                &json!({
                    "candidates": [{
                        "index": 0,
                        "content": {"role": "model", "parts": [{"text": "done"}]},
                        "finishReason": "STOP"
                    }]
                })
                .to_string(),
            )
            .unwrap();
        assert!(after_finish.decode("[DONE]").unwrap().is_empty());
        let events = after_finish.finish().unwrap();
        assert!(matches!(
            events.last().and_then(LanguageStreamEvent::terminal),
            Some(StreamTerminal::Completed { response }) if response.output_text().as_deref() == Some("done")
        ));

        let mut after_block = decoder();
        after_block
            .decode(
                &json!({
                    "promptFeedback": {"blockReason": "SAFETY"}
                })
                .to_string(),
            )
            .unwrap();
        assert!(after_block.decode("[DONE]").unwrap().is_empty());
        let events = after_block.finish().unwrap();
        assert!(matches!(
            events.last().and_then(LanguageStreamEvent::terminal),
            Some(StreamTerminal::Completed { response })
                if response.termination()
                    == &LanguageTermination::Incomplete(LanguageIncompleteReason::ContentFilter)
                    && response.content() == [ContentPart::Refusal { reason: None }]
        ));
    }
}
