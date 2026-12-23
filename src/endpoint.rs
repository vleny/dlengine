//! Endpoint descriptor validation and discovery path resolution (inference-protocol §1.2).

use serde_json::Value;

pub const ENDPOINT_VERSION: u64 = 1;
pub const PROTO_PACKAGE: &str = "dl.engine.v1";

#[derive(Debug, Clone)]
pub struct EndpointErr {
    pub code: &'static str,
    pub field_path: &'static str,
    pub message: String,
}

impl EndpointErr {
    fn new(code: &'static str, field: &'static str, msg: impl Into<String>) -> Self {
        Self { code, field_path: field, message: msg.into() }
    }
}

pub type EResult<T> = Result<T, EndpointErr>;

#[derive(Debug, Clone, PartialEq)]
pub enum EndpointTransport {
    Tcp { host: String, port: u16, tls_enabled: bool, server_name: Option<String>, ca_cert_path: Option<String> },
    Unix { socket_path: String },
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Platform {
    Posix,
    Windows,
}

impl Platform {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "posix" => Some(Platform::Posix),
            "windows" => Some(Platform::Windows),
            _ => None,
        }
    }
}

fn is_abs_posix(p: &str) -> bool {
    p.starts_with('/')
}

fn is_abs_windows(p: &str) -> bool {
    let b = p.as_bytes();
    if b.len() >= 3 && b[0].is_ascii_alphabetic() && b[1] == b':' && (b[2] == b'\\' || b[2] == b'/') {
        return true;
    }
    // UNC path \\server\share
    if b.len() >= 3 && (b[0] == b'\\' || b[0] == b'/') && (b[1] == b'\\' || b[1] == b'/') && b[2] != b'\\' && b[2] != b'/' {
        return true;
    }
    false
}

/// Validate an endpoint descriptor JSON value per the platform rules.
pub fn validate_descriptor(desc: &Value, platform: Platform) -> EResult<EndpointTransport> {
    let obj = desc
        .as_object()
        .ok_or_else(|| EndpointErr::new("ENDPOINT_INVALID", "endpoint_version", "descriptor must be an object"))?;

    // endpoint_version: required number, integer for supported check
    let ver = match obj.get("endpoint_version") {
        None => return Err(EndpointErr::new("ENDPOINT_INVALID", "endpoint_version", "endpoint_version is required")),
        Some(v) => v,
    };
    let ver_num = match ver.as_f64() {
        Some(n) if n.is_finite() => n,
        _ => return Err(EndpointErr::new("ENDPOINT_INVALID", "endpoint_version", "endpoint_version must be a number")),
    };
    if ver_num != ENDPOINT_VERSION as f64 {
        return Err(EndpointErr::new("ENDPOINT_VERSION_UNSUPPORTED", "endpoint_version", format!("unsupported endpoint_version {ver_num}")));
    }

    // proto_package
    let pp = match obj.get("proto_package") {
        None => return Err(EndpointErr::new("ENDPOINT_INVALID", "proto_package", "proto_package is required")),
        Some(Value::String(s)) => s,
        Some(_) => return Err(EndpointErr::new("ENDPOINT_INVALID", "proto_package", "proto_package must be a string")),
    };
    if pp.is_empty() {
        return Err(EndpointErr::new("ENDPOINT_INVALID", "proto_package", "proto_package must be non-empty"));
    }
    if pp != PROTO_PACKAGE {
        return Err(EndpointErr::new("ENDPOINT_PROTO_MISMATCH", "proto_package", format!("unsupported proto_package `{pp}`")));
    }

    // transport
    let transport = match obj.get("transport") {
        None => return Err(EndpointErr::new("ENDPOINT_INVALID", "transport", "transport is required")),
        Some(Value::String(s)) => s.as_str(),
        Some(_) => return Err(EndpointErr::new("ENDPOINT_INVALID", "transport", "transport must be a string")),
    };
    match transport {
        "tcp" => {}
        "unix" => {
            if platform == Platform::Windows {
                return Err(EndpointErr::new("ENDPOINT_INVALID", "transport", "unix transport is not supported on windows"));
            }
            if obj.contains_key("tls") {
                return Err(EndpointErr::new("ENDPOINT_TLS_INVALID", "tls", "tls is not allowed with unix transport"));
            }
        }
        _ => return Err(EndpointErr::new("ENDPOINT_INVALID", "transport", format!("unknown transport `{transport}`"))),
    }

    // address
    let address = match obj.get("address") {
        None => return Err(EndpointErr::new("ENDPOINT_ADDRESS_INVALID", "address", "address is required")),
        Some(Value::String(s)) => s.as_str(),
        Some(_) => return Err(EndpointErr::new("ENDPOINT_ADDRESS_INVALID", "address", "address must be a string")),
    };
    if address.is_empty() {
        return Err(EndpointErr::new("ENDPOINT_ADDRESS_INVALID", "address", "address must be non-empty"));
    }

    if transport == "unix" {
        if !is_abs_posix(address) {
            return Err(EndpointErr::new("ENDPOINT_ADDRESS_INVALID", "address", "unix socket path must be absolute"));
        }
        return Ok(EndpointTransport::Unix { socket_path: address.to_string() });
    }

    // tcp: host:port with host exactly 127.0.0.1 or [::1]
    let (host, port_str) = if let Some(rest) = address.strip_prefix('[') {
        let (h, tail) = rest
            .split_once(']')
            .ok_or_else(|| EndpointErr::new("ENDPOINT_ADDRESS_INVALID", "address", "invalid bracketed IPv6 address"))?;
        let port = tail
            .strip_prefix(':')
            .ok_or_else(|| EndpointErr::new("ENDPOINT_ADDRESS_INVALID", "address", "missing port"))?;
        (h, port)
    } else {
        if address.contains('[') || address.contains(']') {
            return Err(EndpointErr::new("ENDPOINT_ADDRESS_INVALID", "address", "malformed address"));
        }
        let (h, p) = address
            .rsplit_once(':')
            .ok_or_else(|| EndpointErr::new("ENDPOINT_ADDRESS_INVALID", "address", "missing port"))?;
        // Reject unbracketed IPv6 / multiple colons.
        if h.contains(':') {
            return Err(EndpointErr::new("ENDPOINT_ADDRESS_INVALID", "address", "IPv6 address must be bracketed"));
        }
        (h, p)
    };
    if port_str.is_empty() || !port_str.bytes().all(|b| b.is_ascii_digit()) {
        return Err(EndpointErr::new("ENDPOINT_ADDRESS_INVALID", "address", "port must be numeric"));
    }
    let port: u32 = port_str
        .parse()
        .map_err(|_| EndpointErr::new("ENDPOINT_ADDRESS_INVALID", "address", "port out of range"))?;
    if port == 0 || port > 65535 {
        return Err(EndpointErr::new("ENDPOINT_ADDRESS_INVALID", "address", "port must be in 1..65535"));
    }
    let host_ok = host == "127.0.0.1" || host == "::1";
    if !host_ok {
        return Err(EndpointErr::new("ENDPOINT_ADDRESS_INVALID", "address", "tcp host must be loopback 127.0.0.1 or ::1"));
    }

    // tls (optional)
    let mut tls_enabled = false;
    let mut server_name = None;
    let mut ca_cert_path = None;
    if let Some(tls) = obj.get("tls") {
        let tobj = tls
            .as_object()
            .ok_or_else(|| EndpointErr::new("ENDPOINT_TLS_INVALID", "tls", "tls must be an object"))?;
        let enabled = match tobj.get("enabled") {
            None => return Err(EndpointErr::new("ENDPOINT_TLS_INVALID", "tls.enabled", "tls.enabled is required")),
            Some(Value::Bool(b)) => *b,
            Some(_) => return Err(EndpointErr::new("ENDPOINT_TLS_INVALID", "tls.enabled", "tls.enabled must be a boolean")),
        };
        if enabled {
            tls_enabled = true;
            // server_name optional; if present must be non-empty string
            if let Some(sn) = tobj.get("server_name") {
                match sn {
                    Value::String(s) if !s.is_empty() => server_name = Some(s.clone()),
                    _ => return Err(EndpointErr::new("ENDPOINT_TLS_INVALID", "tls.server_name", "tls.server_name must be a non-empty string")),
                }
            }
            // ca_cert_path optional; if present must be absolute path string
            if let Some(ca) = tobj.get("ca_cert_path") {
                match ca {
                    Value::String(s) if is_abs_posix(s) => ca_cert_path = Some(s.clone()),
                    _ => return Err(EndpointErr::new("ENDPOINT_TLS_INVALID", "tls.ca_cert_path", "tls.ca_cert_path must be an absolute path")),
                }
            }
        }
        // When enabled == false, server_name and ca_cert_path are ignored entirely.
    }

    Ok(EndpointTransport::Tcp { host: host.to_string(), port: port as u16, tls_enabled, server_name, ca_cert_path })
}

/// Resolve the endpoint descriptor path. Priority: deployment config > VLENY_ENDPOINT_PATH > default.
pub fn resolve_path(platform: Platform, uid: u32, env: &std::collections::BTreeMap<String, String>) -> EResult<String> {
    let get = |k: &str| env.get(k).map(|s| s.as_str()).filter(|s| !s.is_empty());
    let abs = |p: &str| match platform {
        Platform::Posix => is_abs_posix(p),
        Platform::Windows => is_abs_windows(p),
    };
    if let Some(p) = get("DEPLOY_CONFIG_PATH") {
        if !abs(p) {
            return Err(EndpointErr::new("ENDPOINT_PATH_INVALID", "path", "deployment config path must be absolute"));
        }
        return Ok(p.to_string());
    }
    if let Some(p) = get("VLENY_ENDPOINT_PATH") {
        if !abs(p) {
            return Err(EndpointErr::new("ENDPOINT_PATH_INVALID", "path", "VLENY_ENDPOINT_PATH must be absolute"));
        }
        return Ok(p.to_string());
    }
    match platform {
        Platform::Posix => {
            if let Some(xdg) = get("XDG_RUNTIME_DIR") {
                if !is_abs_posix(xdg) {
                    return Err(EndpointErr::new("ENDPOINT_PATH_INVALID", "path", "XDG_RUNTIME_DIR must be absolute"));
                }
                return Ok(format!("{}/vleny/engine-endpoint.json", xdg.trim_end_matches('/')));
            }
            Ok(format!("/tmp/vleny-{uid}/engine-endpoint.json"))
        }
        Platform::Windows => {
            let lad = get("LOCALAPPDATA")
                .ok_or_else(|| EndpointErr::new("ENDPOINT_PATH_INVALID", "path", "LOCALAPPDATA is not set"))?;
            if !is_abs_windows(lad) {
                return Err(EndpointErr::new("ENDPOINT_PATH_INVALID", "path", "LOCALAPPDATA must be absolute"));
            }
            let trimmed = lad.trim_end_matches(|c| c == '\\' || c == '/');
            Ok(format!("{trimmed}\\vleny\\engine-endpoint.json"))
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct FileStat {
    pub is_regular: bool,
    pub is_symlink: bool,
    pub is_dir: bool,
    pub mode: u32,
    pub owner_uid: u32,
    pub parent_is_real_dir: bool,
    pub parent_owner_uid: u32,
    pub parent_mode: u32,
}

/// Validate the endpoint descriptor file/parent directory stat.
pub fn validate_file_stat(platform: Platform, expected_uid: u32, st: &FileStat) -> EResult<()> {
    if !st.is_regular || st.is_symlink || st.is_dir {
        return Err(EndpointErr::new("ENDPOINT_PERMISSION_INVALID", "file", "descriptor must be a regular non-symlink file"));
    }
    match platform {
        Platform::Windows => {
            // Mode/owner checks are not meaningful on Windows; symlink/type checks already applied.
            Ok(())
        }
        Platform::Posix => {
            if st.owner_uid != expected_uid {
                return Err(EndpointErr::new("ENDPOINT_PERMISSION_INVALID", "file", "descriptor owner mismatch"));
            }
            if st.mode & 0o777 != 0o600 {
                return Err(EndpointErr::new("ENDPOINT_PERMISSION_INVALID", "file", "descriptor mode must be 0600"));
            }
            if !st.parent_is_real_dir {
                return Err(EndpointErr::new("ENDPOINT_PERMISSION_INVALID", "parent", "parent must be a real directory"));
            }
            if st.parent_owner_uid != expected_uid {
                return Err(EndpointErr::new("ENDPOINT_PERMISSION_INVALID", "parent", "parent owner mismatch"));
            }
            if st.parent_mode & 0o777 != 0o700 {
                return Err(EndpointErr::new("ENDPOINT_PERMISSION_INVALID", "parent", "parent mode must be 0700"));
            }
            Ok(())
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct CaCertStat {
    pub is_regular: bool,
    pub is_symlink: bool,
    pub mode: u32,
    pub owner_uid: u32,
}

/// Validate the TLS ca_cert_path stat.
pub fn validate_ca_cert_stat(platform: Platform, ca_cert_path: &str, expected_uid: u32, st: &CaCertStat) -> EResult<()> {
    let abs = match platform {
        Platform::Posix => is_abs_posix(ca_cert_path),
        Platform::Windows => is_abs_windows(ca_cert_path),
    };
    if !abs {
        return Err(EndpointErr::new("ENDPOINT_TLS_INVALID", "tls.ca_cert_path", "ca_cert_path must be absolute"));
    }
    if !st.is_regular || st.is_symlink {
        return Err(EndpointErr::new("ENDPOINT_TLS_INVALID", "tls.ca_cert_path", "ca_cert_path must be a regular non-symlink file"));
    }
    if platform == Platform::Posix {
        if st.owner_uid != expected_uid {
            return Err(EndpointErr::new("ENDPOINT_TLS_INVALID", "tls.ca_cert_path", "ca_cert_path owner mismatch"));
        }
        if st.mode & 0o022 != 0 {
            return Err(EndpointErr::new("ENDPOINT_TLS_INVALID", "tls.ca_cert_path", "ca_cert_path must not be group/other writable"));
        }
    }
    Ok(())
}
