use std::fmt::Write as _;

use chrono::{DateTime, Utc};
use http::header::{AUTHORIZATION, CONTENT_TYPE, HeaderName, HeaderValue};
use secrecy::ExposeSecret;
use sha2::{Digest, Sha256};
use siumai_transport::{AuthContext, CredentialPatch};
use url::Url;
use urlencoding::{decode_binary, encode, encode_binary};

use crate::{BedrockCredentialError, BedrockSigV4Credentials};

const ALGORITHM: &str = "AWS4-HMAC-SHA256";
const SERVICE: &str = "bedrock";
const PAYLOAD_HASH: HeaderName = HeaderName::from_static("x-amz-content-sha256");
const DATE: HeaderName = HeaderName::from_static("x-amz-date");
const SESSION_TOKEN: HeaderName = HeaderName::from_static("x-amz-security-token");

pub(crate) fn sign(
    context: &AuthContext<'_>,
    region: &str,
    credentials: &BedrockSigV4Credentials,
    now: DateTime<Utc>,
) -> Result<CredentialPatch, BedrockCredentialError> {
    let content_type = context
        .headers()
        .get(CONTENT_TYPE)
        .map(HeaderValue::to_str)
        .transpose()
        .map_err(|_| BedrockCredentialError::InvalidSigningRequest)?;
    SigningRequest {
        method: context.method().as_str(),
        url: context.expose_url(),
        content_type,
        body: context.body(),
    }
    .sign(region, credentials, now)?
    .into_patch()
}

struct SigningRequest<'a> {
    method: &'a str,
    url: &'a Url,
    content_type: Option<&'a str>,
    body: &'a [u8],
}

struct Signature<'a> {
    payload_hash: String,
    timestamp: String,
    authorization: String,
    session_token: Option<&'a str>,
}

impl SigningRequest<'_> {
    fn sign<'a>(
        &self,
        region: &str,
        credentials: &'a BedrockSigV4Credentials,
        now: DateTime<Utc>,
    ) -> Result<Signature<'a>, BedrockCredentialError> {
        let date = now.format("%Y%m%d").to_string();
        let timestamp = now.format("%Y%m%dT%H%M%SZ").to_string();
        let scope = format!("{date}/{region}/{SERVICE}/aws4_request");
        let hash = sha256_hex(self.body);
        let host = canonical_host(self.url)?;
        let mut headers = Vec::with_capacity(5);
        if let Some(value) = self.content_type {
            headers.push((
                "content-type",
                value.split_ascii_whitespace().collect::<Vec<_>>().join(" "),
            ));
        }
        headers.extend([
            ("host", host),
            ("x-amz-content-sha256", hash.clone()),
            ("x-amz-date", timestamp.clone()),
        ]);
        let token = credentials
            .session_token
            .as_ref()
            .map(ExposeSecret::expose_secret);
        if let Some(token) = token {
            headers.push(("x-amz-security-token", token.to_owned()));
        }
        let signed_headers = headers
            .iter()
            .map(|(name, _)| *name)
            .collect::<Vec<_>>()
            .join(";");
        let mut canonical = format!(
            "{}\n{}\n{}\n",
            self.method,
            canonical_uri(self.url),
            canonical_query(self.url)
        );
        for (name, value) in headers {
            let _ = writeln!(canonical, "{name}:{value}");
        }
        let _ = write!(canonical, "\n{signed_headers}\n{hash}");
        let signature = request_signature(
            credentials.secret_access_key.expose_secret(),
            &date,
            region,
            &scope,
            &timestamp,
            &canonical,
        );
        let access_key = credentials.access_key_id.expose_secret();
        let authorization = format!(
            "{ALGORITHM} Credential={access_key}/{scope}, SignedHeaders={signed_headers}, Signature={signature}"
        );
        Ok(Signature {
            payload_hash: hash,
            timestamp,
            authorization,
            session_token: token,
        })
    }
}

impl Signature<'_> {
    fn into_patch(self) -> Result<CredentialPatch, BedrockCredentialError> {
        let mut patch = CredentialPatch::new()
            .try_insert(PAYLOAD_HASH, header(&self.payload_hash)?)?
            .try_insert(DATE, header(&self.timestamp)?)?
            .try_insert(AUTHORIZATION, header(&self.authorization)?)?;
        if let Some(token) = self.session_token {
            patch = patch.try_insert(SESSION_TOKEN, header(token)?)?;
        }
        Ok(patch)
    }
}

fn header(value: &str) -> Result<HeaderValue, BedrockCredentialError> {
    HeaderValue::from_str(value).map_err(|_| BedrockCredentialError::InvalidSigningRequest)
}

fn canonical_host(url: &Url) -> Result<String, BedrockCredentialError> {
    let host = url
        .host_str()
        .ok_or(BedrockCredentialError::InvalidSigningRequest)?;
    // Url::port omits the scheme's default port. IPv6 host_str includes brackets.
    Ok(match url.port() {
        Some(port) => format!("{host}:{port}"),
        None => host.to_owned(),
    })
}

fn canonical_uri(url: &Url) -> String {
    let path = url.path();
    let mut uri = String::new();
    // The URL already normalizes dot segments. Preserve encoded data within
    // each segment and URI-encode it again for the non-S3 canonical request.
    for segment in path.split('/').filter(|segment| !segment.is_empty()) {
        uri.push('/');
        uri.push_str(&encode(segment));
    }
    if uri.is_empty() || path.ends_with('/') {
        uri.push('/');
    }
    uri
}

fn canonical_query(url: &Url) -> String {
    fn encode_component(value: &str) -> String {
        encode_binary(&decode_binary(value.as_bytes())).into_owned()
    }
    let mut pairs = url
        .query()
        .unwrap_or_default()
        .split('&')
        .filter(|pair| !pair.is_empty())
        .map(|pair| {
            let (name, value) = pair.split_once('=').unwrap_or((pair, ""));
            (encode_component(name), encode_component(value))
        })
        .collect::<Vec<_>>();
    pairs.sort_unstable();
    pairs
        .into_iter()
        .map(|(key, value)| format!("{key}={value}"))
        .collect::<Vec<_>>()
        .join("&")
}

fn request_signature(
    secret: &str,
    date: &str,
    region: &str,
    scope: &str,
    timestamp: &str,
    canonical: &str,
) -> String {
    let string_to_sign = format!(
        "{ALGORITHM}\n{timestamp}\n{scope}\n{}",
        sha256_hex(canonical.as_bytes())
    );
    let date_key = hmac_sha256(format!("AWS4{secret}").as_bytes(), date.as_bytes());
    let region_key = hmac_sha256(&date_key, region.as_bytes());
    let service_key = hmac_sha256(&region_key, SERVICE.as_bytes());
    let signing_key = hmac_sha256(&service_key, b"aws4_request");
    lower_hex(&hmac_sha256(&signing_key, string_to_sign.as_bytes()))
}

fn hmac_sha256(key: &[u8], message: &[u8]) -> [u8; 32] {
    let hashed;
    let key = if key.len() > 64 {
        hashed = Sha256::digest(key);
        hashed.as_slice()
    } else {
        key
    };
    let mut inner_pad = [0x36; 64];
    let mut outer_pad = [0x5c; 64];
    for (index, byte) in key.iter().enumerate() {
        inner_pad[index] ^= byte;
        outer_pad[index] ^= byte;
    }
    let inner = Sha256::new()
        .chain_update(inner_pad)
        .chain_update(message)
        .finalize();
    Sha256::new()
        .chain_update(outer_pad)
        .chain_update(inner)
        .finalize()
        .into()
}

fn sha256_hex(input: &[u8]) -> String {
    lower_hex(&Sha256::digest(input))
}

fn lower_hex(input: &[u8]) -> String {
    let mut hex = String::with_capacity(input.len() * 2);
    for byte in input {
        let _ = write!(hex, "{byte:02x}");
    }
    hex
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rfc_4231_hmac_sha256_vectors() {
        assert_eq!(
            lower_hex(&hmac_sha256(&[0x0b; 20], b"Hi There")),
            "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7"
        );
        assert_eq!(
            lower_hex(&hmac_sha256(
                &[0xaa; 131],
                b"Test Using Larger Than Block-Size Key - Hash Key First"
            )),
            "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54"
        );
    }

    #[test]
    fn bedrock_arn_sigv4_golden_vector() {
        // The expected bytes were independently derived with Python's hashlib and hmac.
        let url = Url::parse("https://bedrock.example:8443/model/arn%3Aaws%3Abedrock%3Aus-east-1%3A123456789012%3Ainference-profile%2Fvendor.future%3A0/converse?z=last&a=first&empty&a=%2B").unwrap();
        let keys = BedrockSigV4Credentials::new("FIXTUREACCESS", "fixture-secret")
            .unwrap()
            .with_session_token("fixture-session-token")
            .unwrap();
        let now = DateTime::parse_from_rfc3339("2026-11-07T01:02:03Z")
            .unwrap()
            .to_utc();
        let signed = SigningRequest {
            method: "POST",
            url: &url,
            content_type: Some("application/json"),
            body: br#"{"messages":[{"role":"user","content":[{"text":"fixture prompt"}]}]}"#,
        }
        .sign("us-east-1", &keys, now)
        .unwrap();
        assert_eq!(
            signed.payload_hash,
            "2d75929c39dd3248557b4a80fed439feaf8973b36d2f5cef342bdc5dc51cc0c3"
        );
        assert_eq!(signed.timestamp, "20261107T010203Z");
        assert_eq!(signed.session_token, Some("fixture-session-token"));
        assert_eq!(
            signed.authorization,
            concat!(
                "AWS4-HMAC-SHA256 Credential=FIXTUREACCESS/20261107/us-east-1/bedrock/aws4_request, ",
                "SignedHeaders=content-type;host;x-amz-content-sha256;x-amz-date;x-amz-security-token, ",
                "Signature=e9843c0c4502282ea1c10b3be6eb9e4bc7cba50601384cc72cf9f1d3f0b358f4"
            )
        );
    }

    #[test]
    fn canonical_host_path_and_query() {
        let url = Url::parse("https://example.com:8443/model/arn%3Aaws%3Abedrock%3A%3Ainference-profile%2Fdemo%3A0/converse?z=last&a=%2B&a=first&empty").unwrap();
        assert_eq!(canonical_host(&url).unwrap(), "example.com:8443");
        assert_eq!(
            canonical_uri(&url),
            "/model/arn%253Aaws%253Abedrock%253A%253Ainference-profile%252Fdemo%253A0/converse"
        );
        assert_eq!(canonical_query(&url), "a=%2B&a=first&empty=&z=last");
        assert_eq!(
            canonical_host(&Url::parse("https://[::1]:443/").unwrap()).unwrap(),
            "[::1]"
        );
    }

    #[test]
    fn agent_runtime_rerank_sigv4_vector() {
        let url =
            Url::parse("https://bedrock-agent-runtime.us-east-1.amazonaws.com/rerank").unwrap();
        let credentials = BedrockSigV4Credentials::new("FIXTUREACCESS", "fixture-secret").unwrap();
        let now = DateTime::parse_from_rfc3339("2026-12-07T01:02:03Z")
            .unwrap()
            .to_utc();
        let signed = SigningRequest {
            method: "POST",
            url: &url,
            content_type: Some("application/json"),
            body: concat!(
                r#"{"queries":[{"type":"TEXT","textQuery":{"text":"fixture query"}}],"#,
                r#""rerankingConfiguration":{"type":"BEDROCK_RERANKING_MODEL","bedrockRerankingConfiguration":{"modelConfiguration":{"modelArn":"arn:aws:bedrock:us-east-1::foundation-model/amazon.rerank-v1:0"},"numberOfResults":1}},"#,
                r#""sources":[{"type":"INLINE","inlineDocumentSource":{"type":"TEXT","textDocument":{"text":"fixture source"}}}]}"#,
            ).as_bytes(),
        }.sign("us-east-1", &credentials, now).unwrap();
        assert_eq!(
            signed.payload_hash,
            "5a538bb149f6039a60e48b5b53c75fc4056c95498032b27f2c47f9169ba8896e"
        );
        assert_eq!(
            signed.authorization,
            concat!(
                "AWS4-HMAC-SHA256 Credential=FIXTUREACCESS/20261207/us-east-1/bedrock/aws4_request, ",
                "SignedHeaders=content-type;host;x-amz-content-sha256;x-amz-date, ",
                "Signature=e6104cbfb8d3af416670755a51ecd4fb63f989d64e86473d1665486301f3de4b",
            )
        );
    }
}
