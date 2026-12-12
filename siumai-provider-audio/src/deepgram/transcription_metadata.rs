//! Optional metadata for Deepgram's prerecorded `/v1/listen` response.
//!
//! Wire fields verified on 2026-12-12 against the [Deepgram OpenAPI spec] and
//! [Audio Intelligence guide].
//!
//! [Deepgram OpenAPI spec]: https://github.com/deepgram/deepgram-api-specs/blob/main/openapi.yml
//! [Audio Intelligence guide]: https://github.com/deepgram/skills/blob/main/skills/audio-intelligence/SKILL.md

use serde_json::{Map, Value};

pub(super) fn decode(raw: &Value) -> Option<Value> {
    let results = &raw["results"];
    let alternative = &results["channels"][0]["alternatives"][0];
    object([
        ("summary", summary(&results["summary"])),
        (
            "topics",
            classifications(&results["topics"], "topics", "topic"),
        ),
        (
            "intents",
            classifications(&results["intents"], "intents", "intent"),
        ),
        ("sentiments", sentiments(&results["sentiments"])),
        ("entities", items(&alternative["entities"], entity)),
        ("paragraphs", paragraphs(&alternative["paragraphs"])),
        ("speaker_labels", speaker_labels(&alternative["words"])),
        ("usage", usage(&raw["metadata"])),
    ])
}

fn summary(wire: &Value) -> Option<Value> {
    object([
        ("short", text(&wire["short"])),
        ("result", text(&wire["result"])),
    ])
}

fn classifications(wire: &Value, items_key: &str, label_key: &str) -> Option<Value> {
    let segments = items(&wire["segments"], |segment| {
        let (start_word, end_word) = span(segment, "start_word", "end_word")?;
        let segment_text = text(&segment["text"])?;
        let matches = items(&segment[items_key], |item| {
            object([
                (label_key, Some(text(&item[label_key])?)),
                (
                    "confidence_score",
                    Some(confidence(&item["confidence_score"])?),
                ),
            ])
        })?;
        object([
            ("text", Some(segment_text)),
            ("start_word", Some(start_word)),
            ("end_word", Some(end_word)),
            (items_key, Some(matches)),
        ])
    });
    object([("segments", segments)])
}

fn sentiments(wire: &Value) -> Option<Value> {
    let segments = items(&wire["segments"], |segment| {
        let (start_word, end_word) = span(segment, "start_word", "end_word")?;
        let (sentiment, score) = sentiment_score(segment)?;
        object([
            ("text", Some(text(&segment["text"])?)),
            ("start_word", Some(start_word)),
            ("end_word", Some(end_word)),
            ("sentiment", Some(sentiment)),
            ("sentiment_score", Some(score)),
        ])
    });
    let average = sentiment_score(&wire["average"]).and_then(|(sentiment, score)| {
        object([
            ("sentiment", Some(sentiment)),
            ("sentiment_score", Some(score)),
        ])
    });
    object([("segments", segments), ("average", average)])
}

fn sentiment_score(wire: &Value) -> Option<(Value, Value)> {
    let score = &wire["sentiment_score"];
    if !(-1.0..=1.0).contains(&score.as_f64()?) {
        return None;
    }
    Some((text(&wire["sentiment"])?, score.clone()))
}

fn entity(wire: &Value) -> Option<Value> {
    let (start_word, end_word) = span(wire, "start_word", "end_word")?;
    object([
        ("label", Some(text(&wire["label"])?)),
        ("value", Some(text(&wire["value"])?)),
        ("raw_value", text(&wire["raw_value"])),
        ("confidence", confidence(&wire["confidence"])),
        ("start_word", Some(start_word)),
        ("end_word", Some(end_word)),
    ])
}

fn paragraphs(wire: &Value) -> Option<Value> {
    let paragraphs = items(&wire["paragraphs"], |paragraph| {
        let (start, end) = span(paragraph, "start", "end")?;
        let sentences = items(&paragraph["sentences"], |sentence| {
            let (start, end) = span(sentence, "start", "end")?;
            object([
                ("text", Some(text(&sentence["text"])?)),
                ("start", Some(start)),
                ("end", Some(end)),
            ])
        });
        object([
            ("start", Some(start)),
            ("end", Some(end)),
            ("speaker", unsigned(&paragraph["speaker"])),
            ("num_words", unsigned(&paragraph["num_words"])),
            ("sentences", sentences),
        ])
    });
    object([
        ("transcript", text(&wire["transcript"])),
        ("paragraphs", paragraphs),
    ])
}

fn speaker_labels(words: &Value) -> Option<Value> {
    let labels = words
        .as_array()?
        .iter()
        .enumerate()
        .filter_map(|(index, word)| {
            object([
                ("segment_index", Some(Value::from(index))),
                ("speaker", Some(unsigned(&word["speaker"])?)),
                (
                    "speaker_confidence",
                    confidence(&word["speaker_confidence"]),
                ),
            ])
        })
        .collect::<Vec<_>>();
    (!labels.is_empty()).then_some(Value::Array(labels))
}

fn usage(wire: &Value) -> Option<Value> {
    object([
        ("summary", feature_usage(&wire["summary_info"])),
        ("topics", feature_usage(&wire["topics_info"])),
        ("intents", feature_usage(&wire["intents_info"])),
        ("sentiment", feature_usage(&wire["sentiment_info"])),
    ])
}

fn feature_usage(wire: &Value) -> Option<Value> {
    object([
        ("model_uuid", text(&wire["model_uuid"])),
        ("input_tokens", unsigned(&wire["input_tokens"])),
        ("output_tokens", unsigned(&wire["output_tokens"])),
    ])
}

fn span(wire: &Value, start_key: &str, end_key: &str) -> Option<(Value, Value)> {
    let start = &wire[start_key];
    let end = &wire[end_key];
    let start_value = start.as_f64()?;
    (start_value >= 0.0 && start_value <= end.as_f64()?).then(|| (start.clone(), end.clone()))
}

fn text(wire: &Value) -> Option<Value> {
    (!wire.as_str()?.trim().is_empty()).then(|| wire.clone())
}

fn unsigned(wire: &Value) -> Option<Value> {
    wire.as_u64().map(Value::from)
}

fn confidence(wire: &Value) -> Option<Value> {
    (0.0..=1.0).contains(&wire.as_f64()?).then(|| wire.clone())
}

fn object<'a>(fields: impl IntoIterator<Item = (&'a str, Option<Value>)>) -> Option<Value> {
    let fields = fields
        .into_iter()
        .filter_map(|(key, value)| Some((key.to_owned(), value?)))
        .collect::<Map<_, _>>();
    (!fields.is_empty()).then_some(Value::Object(fields))
}

fn items(wire: &Value, decode: impl FnMut(&Value) -> Option<Value>) -> Option<Value> {
    let items = wire
        .as_array()?
        .iter()
        .filter_map(decode)
        .collect::<Vec<_>>();
    (!items.is_empty()).then_some(Value::Array(items))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::decode;

    #[test]
    fn empty_features_leave_no_metadata() {
        assert_eq!(decode(&json!({"results": {}})), None);
        let wire = json!({
            "metadata": {"summary_info": {}, "topics_info": null},
            "results": {
                "summary": {"short": " ", "result": null},
                "topics": {"segments": [{
                    "text": "hi", "start_word": 0, "end_word": 1, "topics": []
                }]},
                "intents": {"segments": []},
                "sentiments": {"segments": [], "average": {}},
                "channels": [{"alternatives": [{
                    "entities": [],
                    "paragraphs": {"transcript": "", "paragraphs": []},
                    "words": [{"speaker": null, "speaker_confidence": 0.5}]
                }]}]
            }
        });
        assert_eq!(decode(&wire), None);
    }

    #[test]
    fn malformed_optional_data_does_not_hide_valid_siblings() {
        let wire = json!({
            "metadata": {
                "summary_info": {"model_uuid": "summary-model", "input_tokens": -1, "output_tokens": 0},
                "topics_info": {"input_tokens": 2.5, "output_tokens": "2"},
                "sentiment_info": {"input_tokens": 3}
            },
            "results": {
                "summary": {"short": {}, "result": "failure"},
                "topics": {"segments": [null, {
                    "text": "hi", "start_word": 0, "end_word": 1,
                    "topics": ["greeting", {"topic": "Greetings", "confidence_score": 0.75}]
                }]},
                "intents": false,
                "sentiments": {"segments": [{}], "average": {"sentiment": "neutral", "sentiment_score": 0}},
                "channels": [{"alternatives": [{
                    "entities": [
                        {"label": "CARDINAL", "value": "23", "start_word": 0, "end_word": 2,
                         "raw_value": 23, "confidence": "unknown"},
                        {"label": "NAME", "value": "Ada", "start_word": 1}
                    ],
                    "paragraphs": {"paragraphs": [{"start": 0, "end": 1, "sentences": []}]},
                    "words": [{}, {"speaker": "unknown"}, {"speaker": 0, "speaker_confidence": null}]
                }]}]
            }
        });
        assert_eq!(
            decode(&wire),
            Some(json!({
                "summary": {"result": "failure"},
                "topics": {"segments": [{
                    "text": "hi", "start_word": 0, "end_word": 1,
                    "topics": [{"topic": "Greetings", "confidence_score": 0.75}]
                }]},
                "sentiments": {"average": {"sentiment": "neutral", "sentiment_score": 0}},
                "entities": [{"label": "CARDINAL", "value": "23", "start_word": 0, "end_word": 2}],
                "paragraphs": {"paragraphs": [{"start": 0, "end": 1}]},
                "speaker_labels": [{"segment_index": 2, "speaker": 0}],
                "usage": {
                    "summary": {"model_uuid": "summary-model", "output_tokens": 0},
                    "sentiment": {"input_tokens": 3}
                }
            }))
        );
    }

    #[test]
    fn sentiment_segments_survive_an_invalid_average() {
        let segment = json!({
            "text": "oh no", "start_word": 0.0, "end_word": 1.0,
            "sentiment": "negative", "sentiment_score": -0.8
        });
        let wire = json!({"results": {"sentiments": {
            "average": {"sentiment": "negative", "sentiment_score": -2},
            "segments": [segment]
        }}});
        assert_eq!(
            decode(&wire),
            Some(json!({"sentiments": {"segments": [segment]}}))
        );
    }
}
