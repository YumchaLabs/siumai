use std::net::Ipv6Addr;

const MAX_JSON_DEPTH: usize = 64;

pub(crate) fn within_json_depth(body: &[u8]) -> bool {
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escaped = false;
    for &byte in body {
        if in_string {
            if escaped {
                escaped = false;
            } else if byte == b'\\' {
                escaped = true;
            } else if byte == b'"' {
                in_string = false;
            }
            continue;
        }
        match byte {
            b'"' => in_string = true,
            b'{' | b'[' => {
                depth += 1;
                if depth > MAX_JSON_DEPTH {
                    return false;
                }
            }
            b'}' | b']' => depth = depth.saturating_sub(1),
            _ => {}
        }
    }
    true
}

pub(crate) fn is_http_url(value: &str) -> bool {
    if value
        .chars()
        .any(|ch| ch.is_control() || ch.is_whitespace())
    {
        return false;
    }
    let Some((scheme, rest)) = value.split_once("://") else {
        return false;
    };
    if !scheme.eq_ignore_ascii_case("http") && !scheme.eq_ignore_ascii_case("https") {
        return false;
    }

    let (authority, suffix) = rest.split_at(rest.find(['/', '?', '#']).unwrap_or(rest.len()));
    let (path_and_query, fragment) = suffix.split_once('#').unwrap_or((suffix, ""));
    let (path, query) = path_and_query
        .split_once('?')
        .unwrap_or((path_and_query, ""));
    valid_authority(authority)
        && valid_url_component(path, ":@/")
        && valid_url_component(query, ":@/?")
        && valid_url_component(fragment, ":@/?")
}

fn valid_authority(authority: &str) -> bool {
    let host_and_port = match authority.split_once('@') {
        Some((userinfo, host)) if valid_url_component(userinfo, ":") => host,
        Some(_) => return false,
        None => authority,
    };
    let (valid_host, port) = if let Some(literal) = host_and_port.strip_prefix('[') {
        let Some((address, port)) = literal.split_once(']') else {
            return false;
        };
        (address.parse::<Ipv6Addr>().is_ok(), port)
    } else {
        let (host, port) =
            host_and_port.split_at(host_and_port.find(':').unwrap_or(host_and_port.len()));
        (!host.is_empty() && valid_url_component(host, ""), port)
    };
    valid_host
        && (port.is_empty()
            || port.strip_prefix(':').is_some_and(|port| {
                port.is_empty()
                    || (port.bytes().all(|byte| byte.is_ascii_digit())
                        && port.parse::<u16>().is_ok())
            }))
}

fn valid_url_component(value: &str, extra: &str) -> bool {
    // RFC 3986 unreserved characters, sub-delimiters, and percent escapes.
    let mut chars = value.chars();
    while let Some(ch) = chars.next() {
        if ch == '%' {
            if !matches!((chars.next(), chars.next()), (Some(a), Some(b)) if a.is_ascii_hexdigit() && b.is_ascii_hexdigit())
            {
                return false;
            }
        } else if ch.is_ascii()
            && !ch.is_ascii_alphanumeric()
            && !"-._~!$&'()*+,;=".contains(ch)
            && !extra.contains(ch)
        {
            return false;
        }
    }
    true
}
