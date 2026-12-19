use std::collections::BTreeMap;
use std::fmt;

use siumai_core::{Citation, ContentPart, LanguageStreamEvent};

const MAX_PARTS: usize = 256;
const MAX_BYTES: usize = 8 * 1024 * 1024;
const MAX_ID_BYTES: usize = 512;

/// Events consumed from a suspended step before its continuation was resumed.
///
/// Retains up to 256 non-text parts (8 MiB of display data) and 256 tool IDs.
/// Citation provider metadata is omitted. Use [`Self::is_truncated`] before
/// reconstructing a display that requires complete progress.
#[derive(Clone, Default)]
pub struct ResumedStepProgress {
    pub(super) index: u32,
    pub(super) text_bytes: usize,
    parts: Vec<ContentPart>,
    calls: Vec<String>,
    results: Vec<String>,
    reasoning: BTreeMap<String, usize>,
    bytes: usize,
    truncated: bool,
}

impl fmt::Debug for ResumedStepProgress {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ResumedStepProgress")
            .field("step", &self.index)
            .field("text_bytes", &self.text_bytes)
            .field("parts", &self.parts.len())
            .field("calls", &self.calls.len())
            .field("truncated", &self.truncated)
            .finish_non_exhaustive()
    }
}

impl ResumedStepProgress {
    pub(super) fn resumed(progress: Option<&Self>) -> Self {
        progress.cloned().unwrap_or_default()
    }

    pub(crate) fn new(index: u32) -> Self {
        Self {
            index,
            ..Self::default()
        }
    }

    pub fn step_index(&self) -> u32 {
        self.index
    }

    pub fn emitted_text_bytes(&self) -> usize {
        self.text_bytes
    }

    pub fn emitted_non_text_parts(&self) -> &[ContentPart] {
        &self.parts
    }

    pub fn emitted_tool_calls(&self) -> &[String] {
        &self.calls
    }

    /// Completed local results whose corresponding inputs were already available.
    pub fn emitted_tool_results(&self) -> &[String] {
        &self.results
    }

    pub fn is_truncated(&self) -> bool {
        self.truncated
    }

    pub(super) fn call(&mut self, id: &str) {
        if self.calls.iter().any(|seen| seen == id) {
            return;
        }
        if id.len() > MAX_ID_BYTES || self.calls.len() == MAX_PARTS {
            self.truncated = true;
        } else {
            self.calls.push(id.to_owned());
        }
    }

    pub(super) fn result(&mut self, id: &str) {
        if self.results.iter().any(|seen| seen == id) {
            return;
        }
        if id.len() > MAX_ID_BYTES || self.results.len() == MAX_PARTS {
            self.truncated = true;
        } else {
            self.results.push(id.to_owned());
        }
    }

    fn reserve(&mut self, bytes: usize) -> bool {
        if bytes > MAX_BYTES - self.bytes {
            self.truncated = true;
            return false;
        }
        self.bytes += bytes;
        true
    }

    fn reserve_part(&mut self, bytes: usize) -> bool {
        if self.parts.len() == MAX_PARTS {
            self.truncated = true;
            return false;
        }
        self.reserve(bytes)
    }

    pub(super) fn model(&mut self, event: &LanguageStreamEvent) {
        if self.truncated {
            return;
        }
        match event {
            LanguageStreamEvent::ReasoningStart { id } => {
                if id.len() > MAX_ID_BYTES || !self.reserve_part(0) {
                    self.truncated = true;
                    return;
                }
                self.reasoning.insert(id.clone(), self.parts.len());
                self.parts.push(ContentPart::Reasoning {
                    text: String::new(),
                });
            }
            LanguageStreamEvent::ReasoningDelta { id, delta } => {
                if let Some(&index) = self.reasoning.get(id)
                    && self.reserve(delta.len())
                    && let ContentPart::Reasoning { text } = &mut self.parts[index]
                {
                    text.push_str(delta);
                }
            }
            LanguageStreamEvent::ReasoningEnd { id } => {
                self.reasoning.remove(id);
            }
            LanguageStreamEvent::Refusal { reason } => {
                if self.reserve_part(reason.as_ref().map_or(0, String::len)) {
                    self.parts.push(ContentPart::Refusal {
                        reason: reason.clone(),
                    });
                }
            }
            LanguageStreamEvent::Citation(citation) => {
                let bytes = citation.source_id.len()
                    + citation.url.as_ref().map_or(0, String::len)
                    + citation.title.as_ref().map_or(0, String::len);
                if self.reserve_part(bytes) {
                    self.parts.push(ContentPart::Citation(Citation {
                        source_id: citation.source_id.clone(),
                        title: citation.title.clone(),
                        url: citation.url.clone(),
                        start: citation.start,
                        end: citation.end,
                        provider: BTreeMap::new(),
                    }));
                }
            }
            _ => {}
        }
    }
}
