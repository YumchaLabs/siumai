use siumai_core::{Error, ErrorKind};

const DEFAULT_RESPONSES_TURN_EVENT_BYTES_LIMIT: usize = 64 * 1024 * 1024;
const DEFAULT_RESPONSES_TURN_OUTPUT_ITEM_LIMIT: usize = 16_384;

#[derive(Debug)]
pub(super) struct ResponsesTurnBudget {
    pub(super) event_bytes: usize,
    maximum_event_bytes: usize,
    maximum_output_items: usize,
}

impl Default for ResponsesTurnBudget {
    fn default() -> Self {
        Self {
            event_bytes: 0,
            maximum_event_bytes: DEFAULT_RESPONSES_TURN_EVENT_BYTES_LIMIT,
            maximum_output_items: DEFAULT_RESPONSES_TURN_OUTPUT_ITEM_LIMIT,
        }
    }
}

impl ResponsesTurnBudget {
    pub(super) fn observe_event(&mut self, bytes: usize) -> Result<(), Error> {
        let total = self.event_bytes.checked_add(bytes).ok_or_else(|| {
            turn_response_limit("OpenAI Responses turn event bytes exceeded the protocol limit")
        })?;
        if total > self.maximum_event_bytes {
            return Err(turn_response_limit(
                "OpenAI Responses turn event bytes exceeded the protocol limit",
            ));
        }
        self.event_bytes = total;
        Ok(())
    }

    pub(super) fn ensure_output_items(&self, count: usize) -> Result<(), Error> {
        if count > self.maximum_output_items {
            return Err(turn_response_limit(
                "OpenAI Responses turn output-item count exceeded the protocol limit",
            ));
        }
        Ok(())
    }
}

fn turn_response_limit(message: &'static str) -> Error {
    Error::new(ErrorKind::ResponseLimit, message)
}

#[cfg(test)]
mod turn_budget_tests {
    use super::*;

    #[test]
    fn aggregate_event_bytes_and_output_items_are_bounded() {
        let mut budget = ResponsesTurnBudget {
            event_bytes: 0,
            maximum_event_bytes: 8,
            maximum_output_items: 2,
        };

        budget.observe_event(3).unwrap();
        budget.observe_event(5).unwrap();
        assert_eq!(
            budget.observe_event(1).unwrap_err().kind(),
            ErrorKind::ResponseLimit
        );
        budget.ensure_output_items(2).unwrap();
        assert_eq!(
            budget.ensure_output_items(3).unwrap_err().kind(),
            ErrorKind::ResponseLimit
        );
    }
}
