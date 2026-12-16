//! Shared transport and bounded decoding for compatible model catalogs.

use std::fmt;

use http::{Method, header::ACCEPT};
use serde::de::{IgnoredAny, MapAccess, SeqAccess, Visitor, value::MapAccessDeserializer};
use serde::{Deserialize, Deserializer};
use serde_json::Value;
use siumai_core::{
    CallOptions, DEFAULT_MODEL_LIST_MAX_MODELS, Error, ErrorKind, ModelId, ModelListPage,
    ProviderId, RemoteModelInfo,
};
use siumai_transport::{
    ProviderTransport, ReplaySafety, RequestBody, RequestHeaders, RequestTarget, TransportResponse,
};

use crate::http::{accept_header, request_plan};

const MAX_PAGE_BYTES: usize = 8 * 1024 * 1024;
const MAX_ARCHITECTURE_BYTES: usize = 1024;

pub(crate) async fn fetch_page(
    provider: &ProviderId,
    transport: &ProviderTransport,
    target: &str,
    headers: RequestHeaders,
    options: CallOptions,
    rejected: fn(TransportResponse, &'static str) -> Error,
    decode: impl FnOnce(&[u8]) -> Result<ModelListPage, Error>,
) -> Result<ModelListPage, Error> {
    let context = |error: Error| {
        if error.context().provider.is_some() {
            return error;
        }
        let mut ctx = error.context().clone();
        ctx.provider = Some(provider.clone());
        error.with_context(ctx)
    };
    if options.has_provider_options() {
        return Err(context(Error::invalid_input(
            "model catalog operations do not accept model provider options",
        )));
    }
    let invalid =
        |source| Error::invalid_input("invalid model catalog request").with_source(source);
    let plan = request_plan(
        Method::GET,
        RequestTarget::new(target).map_err(invalid)?,
        headers
            .try_insert(ACCEPT, accept_header(false))
            .map_err(invalid)?,
        RequestBody::Empty,
        ReplaySafety::SemanticallyIdempotent,
        "invalid model catalog request plan",
    )?;
    let response = transport.execute(plan, options).await.map_err(context)?;
    if !response.status().is_success() {
        return Err(context(rejected(
            response,
            "provider rejected the model catalog request",
        )));
    }
    decode(response.body()).map_err(context)
}

pub(crate) fn decode<T: serde::de::DeserializeOwned>(body: &[u8]) -> Result<T, Error> {
    // The transport also enforces the caller's decompressed response limit.
    if body.len() > MAX_PAGE_BYTES {
        return Err(Error::new(
            ErrorKind::ResponseLimit,
            "model catalog page exceeds 8 MiB",
        ));
    }
    serde_json::from_slice(body).map_err(|source| {
        Error::protocol_violation("invalid model catalog response").with_source(source)
    })
}

pub(crate) struct Models(Vec<RemoteModelInfo>);

impl Models {
    pub(crate) fn into_page(
        mut self,
        limit: Option<u32>,
        server_has_more: bool,
    ) -> Result<ModelListPage, Error> {
        let count = self.0.len();
        if count > DEFAULT_MODEL_LIST_MAX_MODELS {
            return Err(Error::new(
                ErrorKind::ResponseLimit,
                "too many models in catalog page",
            ));
        }
        if let Some(limit) = limit {
            self.0.truncate(limit as usize);
        }
        let truncated = self.0.len() < count;
        Ok(ModelListPage::new(self.0).with_has_more(server_has_more || truncated))
    }
}

impl<'de> Deserialize<'de> for Models {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ModelVisitor;

        impl<'de> Visitor<'de> for ModelVisitor {
            type Value = Models;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("an array of models")
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Models, A::Error> {
                // Keep at most one extra entry to distinguish overflow from an exact fit.
                let mut models = Vec::new();
                while let Some(ModelObject(model)) = seq.next_element()? {
                    models.push(model);
                    if models.len() > DEFAULT_MODEL_LIST_MAX_MODELS {
                        while seq.next_element::<IgnoredAny>()?.is_some() {}
                        break;
                    }
                }
                Ok(Models(models))
            }
        }
        deserializer.deserialize_seq(ModelVisitor)
    }
}

// Serde's derived struct decoder also accepts positional arrays. Catalog
// entries must be JSON objects, even when the outer response is a bare array.
struct ModelObject(RemoteModelInfo);

impl<'de> Deserialize<'de> for ModelObject {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ObjectVisitor;

        impl<'de> Visitor<'de> for ObjectVisitor {
            type Value = ModelObject;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a model object")
            }

            fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<ModelObject, A::Error> {
                let model = WireModel::deserialize(MapAccessDeserializer::new(map))?;
                Ok(ModelObject(model.into_info()))
            }
        }
        deserializer.deserialize_map(ObjectVisitor)
    }
}

// ModelId's Deserialize implementation validates through ModelId::new. Unknown
// fields (including large descriptions and pricing tables) are skipped by serde.
#[derive(Deserialize)]
struct WireModel {
    id: ModelId,
    name: Option<String>,
    display_name: Option<String>,
    owned_by: Option<String>,
    created: Option<Value>,
    created_at: Option<Value>,
    context_length: Option<Value>,
    architecture: Option<Value>,
}

impl WireModel {
    fn into_info(self) -> RemoteModelInfo {
        let mut info = RemoteModelInfo::new(self.id);
        info.display_name = self.display_name.or(self.name);
        info.owned_by = self.owned_by;
        for (key, value) in [("created_at", self.created_at), ("created", self.created)] {
            if let Some(value) = value {
                info.created_at = value.as_i64().or_else(|| timestamp(value.as_str()?));
                if info.created_at.is_some() {
                    if value.is_string() {
                        info.provider.insert(key.into(), value);
                    }
                    break;
                }
            }
        }
        if let Some(length) = self.context_length.and_then(|v| v.as_u64()) {
            info.provider.insert("context_length".into(), length.into());
        }
        if let Some(architecture) = self.architecture
            && serde_json::to_writer(&mut [0; MAX_ARCHITECTURE_BYTES][..], &architecture).is_ok()
        {
            info.provider.insert("architecture".into(), architecture);
        }
        info
    }
}

#[cfg(feature = "support")]
fn timestamp(value: &str) -> Option<i64> {
    value
        .parse::<jiff::Timestamp>()
        .ok()
        .map(|ts| ts.as_second())
}

// Standalone engine features do not enable the optional jiff dependency. Parse
// the RFC 3339 subset used on the wire, including fractions and numeric offsets.
#[cfg(not(feature = "support"))]
use standalone_timestamp as timestamp;

#[cfg(any(test, not(feature = "support")))]
fn standalone_timestamp(value: &str) -> Option<i64> {
    fn digits(s: &str) -> Option<i64> {
        s.bytes()
            .all(|b| b.is_ascii_digit())
            .then(|| s.parse().ok())?
    }
    let (datetime, suffix) = value.split_at_checked(19)?;
    let bytes = datetime.as_bytes();
    if !datetime.is_ascii()
        || bytes[4] != b'-'
        || bytes[7] != b'-'
        || !matches!(bytes[10], b'T' | b't')
        || bytes[13] != b':'
        || bytes[16] != b':'
    {
        return None;
    }
    let year = digits(&datetime[..4])?;
    let month = digits(&datetime[5..7])?;
    let day = digits(&datetime[8..10])?;
    let hour = digits(&datetime[11..13])?;
    let minute = digits(&datetime[14..16])?;
    let second = digits(&datetime[17..])?;
    let leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
    let february = if leap { 29 } else { 28 };
    let days = [31, february, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
    let index = usize::try_from(month - 1).ok()?;
    if day == 0 || day > *days.get(index)? || hour > 23 || minute > 59 || second > 60 {
        return None;
    }
    let zone = if let Some(fraction) = suffix.strip_prefix('.') {
        let end = fraction.find(|c: char| !c.is_ascii_digit())?;
        if end == 0 || end > 9 {
            return None;
        }
        &fraction[end..]
    } else {
        suffix
    };
    let offset = match zone.as_bytes() {
        b"Z" | b"z" => 0,
        [sign @ (b'+' | b'-'), _, _, b':', _, _] => {
            let h = digits(&zone[1..3])?;
            let m = digits(&zone[4..])?;
            if h > 23 || m > 59 {
                return None;
            }
            (h * 60 + m) * if *sign == b'-' { -1 } else { 1 }
        }
        _ => return None,
    };
    // Count Gregorian leap days through the preceding year, relative to 1970.
    let leaps = |y: i64| y.div_euclid(4) - y.div_euclid(100) + y.div_euclid(400);
    let days_since_epoch = 365 * (year - 1970) + leaps(year - 1) - leaps(1969)
        + days[..index].iter().sum::<i64>()
        + day
        - 1;
    let seconds = ((days_since_epoch * 24 + hour) * 60 + minute - offset) * 60 + second.min(59);
    // Jiff truncates fractional seconds toward zero before the epoch as well.
    let fraction = &suffix[..suffix.len() - zone.len()];
    Some(seconds + i64::from(seconds < 0 && fraction.bytes().any(|b| matches!(b, b'1'..=b'9'))))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn catalog_timestamps_match_jiff_for_utc_offsets_and_leap_years() {
        for value in [
            "1970-01-01T00:00:00Z",
            "1969-12-31T23:59:59.5Z",
            "2000-02-29T12:30:00.999999999-03:30",
            "2024-03-01T00:30:00+05:45",
            "2025-12-31T12:30:59Z",
            "1900-02-29T12:00:00Z",
            "2023-01-01T00:00:00+ab:cd",
            "invalid",
        ] {
            let expected = value.parse::<jiff::Timestamp>().ok().map(|t| t.as_second());
            assert_eq!(standalone_timestamp(value), expected, "{value}");
        }
    }
}
