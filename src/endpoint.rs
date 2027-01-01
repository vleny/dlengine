//! Endpoint descriptor, path resolution and permission validation (inference-protocol §1.2).
//!
//! All functions are pure: platform behaviour (POSIX / Windows) is selected by `Platform`
//! rather than the host OS, and filesystem state is passed in as plain data.

use serde_json::Value;
use std::collections::BTreeMap;

pub const ENDPOINT_VERSION: u32 = 1;
pub const PROTO_PACKAGE: &str = "dl.engine.v1";
/// Major version fixed by [`PROTO_PACKAGE`] (`dl.engine.v1`).
pub const PROTO_PACKAGE_MAJOR: u32 = 1;

/// Protocol version `"<major>.<minor>"` (inference-protocol §2.7).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct ProtocolVersion {
    pub major: u32,
    pub minor: u32,
}

impl ProtocolVersion {
    /// Parse the §2.7 grammar: two decimal segments `0` or `[1-9][0-9]{0,8}`, separated by `.`.
    pub fn parse(s: &str) -> Option<Self> {
        let (major, minor) = s.split_once('.')?;
        if minor.contains('.') {
            return None;
        }
        Some(Self { major: parse_version_segment(major)?, minor: parse_version_segment(minor)? })
    }
}

impl std::fmt::Display for ProtocolVersion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}.{}", self.major, self.minor)
    }
}

fn parse_version_segment(segment: &str) -> Option<u32> {
    let bytes = segment.as_bytes();
    if bytes.is_empty() || bytes.len() > 9 || !bytes.iter().all(|b| b.is_ascii_digit()) {
        return None;
    }
    if bytes.len() > 1 && bytes[0] == b'0' {
        return None;
    }
    segment.parse::<u32>().ok()
}

/// Current engine protocol version range `["1.0", "1.0"]` (inference-protocol §2.7, §9).
pub const MIN_PROTOCOL_VERSION: ProtocolVersion = ProtocolVersion { major: 1, minor: 0 };
pub const MAX_PROTOCOL_VERSION: ProtocolVersion = ProtocolVersion { major: 1, minor: 0 };

/// Closed protocol version range `[min, max]`; both ends share the same major version.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProtocolRange {
    pub min: ProtocolVersion,
    pub max: ProtocolVersion,
}

impl ProtocolRange {
    pub fn parse(min: &str, max: &str) -> Option<Self> {
        let min = ProtocolVersion::parse(min)?;
        let max = ProtocolVersion::parse(max)?;
        if min.major != max.major || min > max {
            return None;
        }
        Some(Self { min, max })
    }

    /// Compatible iff both ranges share a major version and have a non-empty intersection.
    pub fn intersects(&self, other: &Self) -> bool {
        if self.min.major != other.min.major {
            return false;
        }
        let low = if self.min > other.min { self.min } else { other.min };
        let high = if self.max < other.max { self.max } else { other.max };
        low <= high
    }
}

/// Compile-time protocol version range of this runtime (`[MIN_PROTOCOL_VERSION, MAX_PROTOCOL_VERSION]`).
pub const RUNTIME_PROTOCOL_RANGE: ProtocolRange =
    ProtocolRange { min: MIN_PROTOCOL_VERSION, max: MAX_PROTOCOL_VERSION };

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Platform {
    Posix,
    Windows,
}

/// Conformance error code + field path (inference-protocol §1.2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EndpointError {
    pub code: &'static str,
    pub field_path: &'static str,
    pub message: String,
}

impl EndpointError {
    fn new(code: &'static str, field_path: &'static str, message: impl Into<String>) -> Self {
        Self { code, field_path, message: message.into() }
    }
}

impl std::fmt::Display for EndpointError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

impl std::error::Error for EndpointError {}

/// Validated endpoint descriptor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ValidatedDescriptor {
    Tcp {
        host: String,
        port: u16,
        tls_enabled: bool,
        server_name: Option<String>,
        ca_cert_path: Option<String>,
    },
    Unix {
        socket_path: String,
    },
}

/// One Windows DACL entry: principal name and granted rights (`read` / `write`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DaclEntry {
    pub principal: String,
    pub rights: Vec<String>,
}

/// Descriptor file / parent directory metadata used by `validate_file_stat`.
/// POSIX uses the `*_uid` / `mode` fields; Windows uses `is_reparse_point`, `owner` and the
/// `dacl` arrays (with `parent_*` counterparts for the parent directory).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FileStat {
    pub is_regular: bool,
    pub is_symlink: bool,
    pub is_dir: bool,
    pub mode: Option<u32>,
    pub owner_uid: Option<u64>,
    pub parent_is_real_dir: Option<bool>,
    pub parent_owner_uid: Option<u64>,
    pub parent_mode: Option<u32>,
    pub is_reparse_point: bool,
    pub owner: Option<String>,
    pub dacl: Option<Vec<DaclEntry>>,
    pub parent_owner: Option<String>,
    pub parent_dacl: Option<Vec<DaclEntry>>,
}

/// CA certificate file metadata used by `validate_ca_cert_stat`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CaCertStat {
    pub is_regular: bool,
    pub is_symlink: bool,
    pub mode: Option<u32>,
    pub owner_uid: Option<u64>,
}

fn is_absolute_path(platform: Platform, path: &str) -> bool {
    match platform {
        Platform::Posix => path.starts_with('/'),
        Platform::Windows => {
            let b = path.as_bytes();
            if b.len() >= 3 && b[0].is_ascii_alphabetic() && b[1] == b':' && (b[2] == b'\\' || b[2] == b'/') {
                return true;
            }
            path.starts_with("\\\\") || path.starts_with("//")
        }
    }
}

/// Parse a loopback TCP address: `127.0.0.1:port` or `[::1]:port`, port in `1..=65535`.
fn parse_loopback_address(addr: &str) -> Option<(String, u16)> {
    let (host, port_str) = if let Some(rest) = addr.strip_prefix('[') {
        let end = rest.find(']')?;
        let host = &rest[..end];
        let port = rest[end + 1..].strip_prefix(':')?;
        if host != "::1" {
            return None;
        }
        (host, port)
    } else {
        let (host, port) = addr.split_once(':')?;
        if port.contains(':') || host != "127.0.0.1" {
            return None;
        }
        (host, port)
    };
    if port_str.is_empty() || !port_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let port: u16 = port_str.parse().ok()?;
    if port == 0 {
        return None;
    }
    Some((host.to_string(), port))
}

fn descriptor_protocol_version(
    obj: &serde_json::Map<String, Value>,
    key: &'static str,
) -> Result<ProtocolVersion, EndpointError> {
    let Some(Value::String(s)) = obj.get(key) else {
        return Err(EndpointError::new(
            "ENDPOINT_INVALID",
            key,
            format!("{key} must be a string"),
        ));
    };
    let Some(version) = ProtocolVersion::parse(s) else {
        return Err(EndpointError::new(
            "ENDPOINT_INVALID",
            key,
            format!("{key} `{s}` is not a valid \"<major>.<minor>\" version"),
        ));
    };
    if version.major != PROTO_PACKAGE_MAJOR {
        return Err(EndpointError::new(
            "ENDPOINT_INVALID",
            key,
            format!("{key} major version must match proto package `{PROTO_PACKAGE}`"),
        ));
    }
    Ok(version)
}

/// Validate a descriptor JSON object against the runtime's protocol version range (unknown
/// fields are ignored).
pub fn validate_descriptor(
    descriptor: &Value,
    platform: Platform,
) -> Result<ValidatedDescriptor, EndpointError> {
    validate_descriptor_with_caller_range(descriptor, platform, RUNTIME_PROTOCOL_RANGE)
}

/// Validate a descriptor JSON object against an explicit caller protocol version range
/// (unknown fields are ignored).
pub fn validate_descriptor_with_caller_range(
    descriptor: &Value,
    platform: Platform,
    caller_protocol_range: ProtocolRange,
) -> Result<ValidatedDescriptor, EndpointError> {
    let obj = descriptor.as_object().ok_or_else(|| {
        EndpointError::new("ENDPOINT_INVALID", "endpoint_version", "descriptor must be a JSON object")
    })?;

    match obj.get("endpoint_version") {
        Some(Value::Number(n)) => {
            if n.as_f64() != Some(ENDPOINT_VERSION as f64) {
                return Err(EndpointError::new(
                    "ENDPOINT_VERSION_UNSUPPORTED",
                    "endpoint_version",
                    format!("unsupported endpoint_version {n}"),
                ));
            }
        }
        _ => {
            return Err(EndpointError::new(
                "ENDPOINT_INVALID",
                "endpoint_version",
                "endpoint_version must be a number",
            ))
        }
    }

    match obj.get("proto_package") {
        Some(Value::String(s)) => {
            if s != PROTO_PACKAGE {
                return Err(EndpointError::new(
                    "ENDPOINT_PROTO_MISMATCH",
                    "proto_package",
                    format!("unsupported proto_package `{s}`"),
                ));
            }
        }
        _ => {
            return Err(EndpointError::new(
                "ENDPOINT_INVALID",
                "proto_package",
                "proto_package must be a string",
            ))
        }
    }

    let transport = match obj.get("transport") {
        Some(Value::String(s)) if s == "tcp" || s == "unix" => s.as_str(),
        _ => {
            return Err(EndpointError::new(
                "ENDPOINT_INVALID",
                "transport",
                "transport must be \"tcp\" or \"unix\"",
            ))
        }
    };
    if transport == "unix" && platform == Platform::Windows {
        return Err(EndpointError::new(
            "ENDPOINT_INVALID",
            "transport",
            "unix transport is not supported on Windows",
        ));
    }

    let min_protocol_version = descriptor_protocol_version(obj, "min_protocol_version")?;
    let max_protocol_version = descriptor_protocol_version(obj, "max_protocol_version")?;
    if min_protocol_version > max_protocol_version {
        return Err(EndpointError::new(
            "ENDPOINT_INVALID",
            "max_protocol_version",
            "min_protocol_version must not exceed max_protocol_version",
        ));
    }
    let engine_range = ProtocolRange { min: min_protocol_version, max: max_protocol_version };
    if !engine_range.intersects(&caller_protocol_range) {
        return Err(EndpointError::new(
            "ENDPOINT_PROTOCOL_VERSION_UNSUPPORTED",
            "protocol_version",
            format!(
                "engine protocol range [{}, {}] does not intersect caller range [{}, {}]",
                engine_range.min,
                engine_range.max,
                caller_protocol_range.min,
                caller_protocol_range.max
            ),
        ));
    }

    let address = match obj.get("address") {
        Some(Value::String(s)) => s.as_str(),
        _ => {
            return Err(EndpointError::new(
                "ENDPOINT_ADDRESS_INVALID",
                "address",
                "address must be a string",
            ))
        }
    };

    if transport == "unix" {
        if !is_absolute_path(platform, address) {
            return Err(EndpointError::new(
                "ENDPOINT_ADDRESS_INVALID",
                "address",
                "unix address must be an absolute socket path",
            ));
        }
        if obj.contains_key("tls") {
            return Err(EndpointError::new(
                "ENDPOINT_TLS_INVALID",
                "tls",
                "tls is not allowed with unix transport",
            ));
        }
        return Ok(ValidatedDescriptor::Unix { socket_path: address.to_string() });
    }

    let (host, port) = parse_loopback_address(address).ok_or_else(|| {
        EndpointError::new(
            "ENDPOINT_ADDRESS_INVALID",
            "address",
            "tcp address must be a loopback literal host:port",
        )
    })?;

    let mut tls_enabled = false;
    let mut server_name = None;
    let mut ca_cert_path = None;
    if let Some(tls) = obj.get("tls") {
        let tls_obj = tls.as_object().ok_or_else(|| {
            EndpointError::new("ENDPOINT_TLS_INVALID", "tls", "tls must be an object")
        })?;
        let enabled = match tls_obj.get("enabled") {
            Some(Value::Bool(b)) => *b,
            _ => {
                return Err(EndpointError::new(
                    "ENDPOINT_TLS_INVALID",
                    "tls.enabled",
                    "tls.enabled must be a boolean",
                ))
            }
        };
        if enabled {
            if let Some(sn) = tls_obj.get("server_name") {
                match sn {
                    Value::String(s) => server_name = Some(s.clone()),
                    _ => {
                        return Err(EndpointError::new(
                            "ENDPOINT_TLS_INVALID",
                            "tls.server_name",
                            "tls.server_name must be a string",
                        ))
                    }
                }
            }
            if let Some(ca) = tls_obj.get("ca_cert_path") {
                match ca {
                    Value::String(s) if is_absolute_path(platform, s) => ca_cert_path = Some(s.clone()),
                    _ => {
                        return Err(EndpointError::new(
                            "ENDPOINT_TLS_INVALID",
                            "tls.ca_cert_path",
                            "tls.ca_cert_path must be an absolute path",
                        ))
                    }
                }
            }
            tls_enabled = true;
        }
    }

    Ok(ValidatedDescriptor::Tcp { host, port, tls_enabled, server_name, ca_cert_path })
}

fn path_error(message: impl Into<String>) -> EndpointError {
    EndpointError::new("ENDPOINT_PATH_INVALID", "path", message)
}

/// Resolve the endpoint descriptor path from deployment config / environment / defaults.
/// Priority: `DEPLOY_CONFIG_PATH` > `VLENY_ENDPOINT_PATH` > platform default.
pub fn resolve_path(
    platform: Platform,
    env: &BTreeMap<String, String>,
    uid: Option<u32>,
) -> Result<String, EndpointError> {
    for key in ["DEPLOY_CONFIG_PATH", "VLENY_ENDPOINT_PATH"] {
        if let Some(value) = env.get(key) {
            if !is_absolute_path(platform, value) {
                return Err(path_error(format!("{key} must be an absolute path")));
            }
            return Ok(value.clone());
        }
    }
    match platform {
        Platform::Posix => {
            if let Some(xdg) = env.get("XDG_RUNTIME_DIR").filter(|v| !v.is_empty()) {
                if !is_absolute_path(platform, xdg) {
                    return Err(path_error("XDG_RUNTIME_DIR must be an absolute path"));
                }
                return Ok(format!("{}/vleny/engine-endpoint.json", xdg.trim_end_matches('/')));
            }
            let uid = uid.ok_or_else(|| path_error("uid is required for the POSIX default path"))?;
            Ok(format!("/tmp/vleny-{uid}/engine-endpoint.json"))
        }
        Platform::Windows => {
            let local = env
                .get("LOCALAPPDATA")
                .filter(|v| !v.is_empty())
                .ok_or_else(|| path_error("LOCALAPPDATA is not set"))?;
            if !is_absolute_path(platform, local) {
                return Err(path_error("LOCALAPPDATA must be an absolute path"));
            }
            let base = local.trim_end_matches(['\\', '/']);
            Ok(format!("{base}\\vleny\\engine-endpoint.json"))
        }
    }
}

/// Current host platform for runtime path resolution.
pub fn host_platform() -> Platform {
    if cfg!(windows) {
        Platform::Windows
    } else {
        Platform::Posix
    }
}

/// Resolve the endpoint descriptor path from the process environment for the host platform.
/// Errors use the CLI form `ENDPOINT_PATH_INVALID(<value>): ...` expected by the server and
/// `status` commands; `doctor` formats `EndpointError` itself.
pub fn resolve_endpoint_path() -> Result<std::path::PathBuf, String> {
    use std::path::PathBuf;
    fn absolute(p: PathBuf) -> Result<PathBuf, String> {
        if !p.is_absolute() {
            return Err(format!(
                "ENDPOINT_PATH_INVALID({}): endpoint path must be absolute",
                p.display()
            ));
        }
        Ok(p)
    }
    if let Ok(p) = std::env::var("DEPLOY_CONFIG_PATH") {
        return absolute(PathBuf::from(p));
    }
    if let Ok(p) = std::env::var("VLENY_ENDPOINT_PATH") {
        return absolute(PathBuf::from(p));
    }
    #[cfg(windows)]
    {
        let lad = std::env::var("LOCALAPPDATA").map_err(|_| {
            "ENDPOINT_PATH_INVALID(path): LOCALAPPDATA is not set".to_string()
        })?;
        let base = PathBuf::from(lad);
        if !base.is_absolute() {
            return Err(format!(
                "ENDPOINT_PATH_INVALID({}): LOCALAPPDATA must be absolute",
                base.display()
            ));
        }
        return Ok(base.join("vleny").join("engine-endpoint.json"));
    }
    #[cfg(unix)]
    {
        if let Ok(xdg) = std::env::var("XDG_RUNTIME_DIR") {
            if !xdg.is_empty() {
                let base = PathBuf::from(xdg);
                if !base.is_absolute() {
                    return Err(format!(
                        "ENDPOINT_PATH_INVALID({}): XDG_RUNTIME_DIR must be absolute",
                        base.display()
                    ));
                }
                return Ok(base.join("vleny").join("engine-endpoint.json"));
            }
        }
        return Ok(PathBuf::from(format!(
            "/tmp/vleny-{}/engine-endpoint.json",
            unsafe { libc::getuid() }
        )));
    }
    #[allow(unreachable_code)]
    absolute(std::env::temp_dir().join("vleny").join("engine-endpoint.json"))
}

fn windows_dacl_ok(dacl: Option<&[DaclEntry]>, expected_user: &str) -> bool {
    let Some(entries) = dacl else { return false };
    let allowed = |principal: &str| {
        principal == expected_user || principal == "SYSTEM" || principal == "Administrators"
    };
    for entry in entries {
        let mut grants_access = false;
        for right in &entry.rights {
            if right != "read" && right != "write" {
                return false;
            }
            grants_access = true;
        }
        if grants_access && !allowed(&entry.principal) {
            return false;
        }
    }
    true
}

/// Validate descriptor file and parent directory permissions.
/// POSIX: regular non-symlink file, owner == expected_uid, mode 0600; real parent directory,
/// owner == expected_uid, mode 0700. Windows: regular file (not a symlink or other reparse
/// point), owner == expected_user, DACL only grants the expected user plus SYSTEM /
/// Administrators; parent must be a real directory with the same owner and DACL rules.
pub fn validate_file_stat(
    platform: Platform,
    expected_uid: u64,
    expected_user: &str,
    stat: &FileStat,
) -> Result<(), EndpointError> {
    let file_err = |message: &str| EndpointError::new("ENDPOINT_PERMISSION_INVALID", "file", message);
    let parent_err =
        |message: &str| EndpointError::new("ENDPOINT_PERMISSION_INVALID", "parent", message);
    if !stat.is_regular || stat.is_symlink {
        return Err(file_err("descriptor must be a regular file (not a symlink)"));
    }
    match platform {
        Platform::Windows => {
            if stat.is_reparse_point {
                return Err(file_err("descriptor must not be a reparse point"));
            }
            if stat.owner.as_deref() != Some(expected_user) {
                return Err(file_err("descriptor file owner does not match expected user"));
            }
            if !windows_dacl_ok(stat.dacl.as_deref(), expected_user) {
                return Err(file_err("descriptor file DACL grants access to other principals"));
            }
            if stat.parent_is_real_dir != Some(true) {
                return Err(parent_err("parent must be a real directory (not a symlink or reparse point)"));
            }
            if stat.parent_owner.as_deref() != Some(expected_user) {
                return Err(parent_err("parent directory owner does not match expected user"));
            }
            if !windows_dacl_ok(stat.parent_dacl.as_deref(), expected_user) {
                return Err(parent_err("parent directory DACL grants access to other principals"));
            }
            Ok(())
        }
        Platform::Posix => {
            if stat.is_dir {
                return Err(file_err("descriptor must be a regular file (not a directory)"));
            }
            if stat.mode != Some(0o600) {
                return Err(file_err("descriptor file mode must be 0600"));
            }
            if stat.owner_uid != Some(expected_uid) {
                return Err(file_err("descriptor file owner does not match expected uid"));
            }
            if stat.parent_is_real_dir != Some(true) {
                return Err(parent_err("parent must be a real directory (not a symlink)"));
            }
            if stat.parent_mode != Some(0o700) {
                return Err(parent_err("parent directory mode must be 0700"));
            }
            if stat.parent_owner_uid != Some(expected_uid) {
                return Err(parent_err("parent directory owner does not match expected uid"));
            }
            Ok(())
        }
    }
}

fn ca_cert_err(message: &str) -> EndpointError {
    EndpointError::new("ENDPOINT_TLS_INVALID", "ca_cert_path", message)
}

/// Validate a CA certificate path and file state (independent of descriptor `tls` object).
pub fn validate_ca_cert_stat(
    platform: Platform,
    ca_cert_path: &str,
    expected_uid: u64,
    stat: &CaCertStat,
) -> Result<(), EndpointError> {
    if !is_absolute_path(platform, ca_cert_path) {
        return Err(ca_cert_err("ca_cert_path must be an absolute path"));
    }
    if !stat.is_regular || stat.is_symlink {
        return Err(ca_cert_err("ca_cert_path must be a regular file (not a symlink)"));
    }
    let mode_ok = |mode: u32| mode & 0o022 == 0;
    match platform {
        Platform::Posix => {
            let mode = stat.mode.ok_or_else(|| ca_cert_err("ca_cert_path mode is missing"))?;
            if !mode_ok(mode) {
                return Err(ca_cert_err("ca_cert_path must not be writable by group or others"));
            }
            if stat.owner_uid != Some(expected_uid) {
                return Err(ca_cert_err("ca_cert_path owner does not match expected uid"));
            }
            Ok(())
        }
        Platform::Windows => {
            if stat.mode.is_some_and(|m| !mode_ok(m)) {
                return Err(ca_cert_err("ca_cert_path must not be writable by group or others"));
            }
            if stat.owner_uid.is_some_and(|o| o != expected_uid) {
                return Err(ca_cert_err("ca_cert_path owner does not match expected uid"));
            }
            Ok(())
        }
    }
}
