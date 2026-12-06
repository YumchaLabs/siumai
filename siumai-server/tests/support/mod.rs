use futures::stream;
use serde_json::{Value, json};
use siumai_core::stream::established_stream;
use siumai_core::{
    Cancellation, LanguageResponse, LanguageStream, LanguageStreamEvent, ModelId,
    OpaqueProviderItem, ProtocolId, ProviderId, ProviderProvenance, ProviderScope, ReplayDomain,
    ReplayDomainId, StreamTerminal,
};

pub fn source(
    events: impl IntoIterator<Item = LanguageStreamEvent, IntoIter: Send + 'static>,
) -> LanguageStream {
    established_stream(Cancellation::new(), |_| {
        stream::iter(events.into_iter().map(Ok))
    })
}

pub fn complete(response: LanguageResponse) -> LanguageStreamEvent {
    LanguageStreamEvent::Terminal(StreamTerminal::Completed {
        response: Box::new(response),
    })
}

pub fn opaque(provider: &str, protocol: &str, kind: &str) -> OpaqueProviderItem {
    let scope = ProviderScope::new(ProviderId::new(provider).unwrap())
        .with_protocol(ProtocolId::new(protocol).unwrap())
        .with_replay_domain(ReplayDomain::official(
            ReplayDomainId::new("fixture").unwrap(),
        ));
    let provenance =
        ProviderProvenance::from_scope(&scope, ModelId::new("upstream-model").unwrap()).unwrap();
    OpaqueProviderItem::new(provenance, kind, json!({"data": "PRIVATE_REPLAY"})).unwrap()
}

pub fn decode_frame(frame: &[u8]) -> Value {
    let frame = std::str::from_utf8(frame)
        .unwrap()
        .strip_suffix("\n\n")
        .unwrap();
    if let Some(named) = frame.strip_prefix("event: ") {
        let (name, data) = named.split_once("\ndata: ").unwrap();
        let value: Value = serde_json::from_str(data).unwrap();
        assert_eq!(value["type"], name);
        value
    } else {
        serde_json::from_str(frame.strip_prefix("data: ").unwrap()).unwrap()
    }
}
