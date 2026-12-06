use serde_json::{Value, json};
use wiremock::ResponseTemplate;

pub const STREAM_MIME: &str = "application/vnd.amazon.eventstream";

pub fn text_stream(text: &str, reason: &str) -> Vec<u8> {
    [
        event("messageStart", json!({"role":"assistant"})),
        event(
            "contentBlockDelta",
            json!({"contentBlockIndex":0,"delta":{"text":text}}),
        ),
        event("contentBlockStop", json!({"contentBlockIndex":0})),
        event("messageStop", json!({"stopReason":reason})),
        event(
            "metadata",
            json!({"usage":{"inputTokens":4,"outputTokens":2},"metrics":{"latencyMs":12}}),
        ),
    ]
    .concat()
}

pub fn stream_response(body: Vec<u8>) -> ResponseTemplate {
    ResponseTemplate::new(200).set_body_raw(body, STREAM_MIME)
}

pub fn event(kind: &str, value: Value) -> Vec<u8> {
    frame(
        &[
            (":message-type", "event"),
            (":event-type", kind),
            (":content-type", "application/json"),
        ],
        value,
    )
}

pub fn frame(headers: &[(&str, &str)], value: Value) -> Vec<u8> {
    let mut encoded = Vec::new();
    for (name, value) in headers {
        encoded.push(u8::try_from(name.len()).unwrap());
        encoded.extend_from_slice(name.as_bytes());
        encoded.push(7);
        encoded.extend_from_slice(&u16::try_from(value.len()).unwrap().to_be_bytes());
        encoded.extend_from_slice(value.as_bytes());
    }
    let body = serde_json::to_vec(&value).unwrap();
    let mut wire = Vec::new();
    wire.extend_from_slice(
        &u32::try_from(16 + encoded.len() + body.len())
            .unwrap()
            .to_be_bytes(),
    );
    wire.extend_from_slice(&u32::try_from(encoded.len()).unwrap().to_be_bytes());
    wire.extend_from_slice(&crc(&wire).to_be_bytes());
    wire.extend(encoded);
    wire.extend(body);
    wire.extend_from_slice(&crc(&wire).to_be_bytes());
    wire
}

fn crc(input: &[u8]) -> u32 {
    let mut state = u32::MAX;
    for byte in input {
        state ^= u32::from(*byte);
        for _ in 0..8 {
            state = if state & 1 == 1 {
                (state >> 1) ^ 0xedb8_8320
            } else {
                state >> 1
            };
        }
    }
    !state
}
