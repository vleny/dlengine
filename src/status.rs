//! `dlengine status`: read the endpoint descriptor, query the running engine's
//! `GetSystemInfo` and print a human-readable or JSON summary.

use crate::endpoint::{self, Platform, ValidatedDescriptor};
use crate::manifest::Precision;
use crate::pb;
use clap::Args;
use serde::Serialize;
use std::path::{Path, PathBuf};
use std::time::Duration;

const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);

#[derive(Args, Debug, Clone)]
pub struct StatusArgs {
    /// Absolute path of the endpoint descriptor to query (defaults to the same resolution as
    /// the server: DEPLOY_CONFIG_PATH > VLENY_ENDPOINT_PATH > platform default).
    #[arg(long, value_name = "PATH")]
    pub endpoint: Option<PathBuf>,
    /// Output structured JSON instead of text.
    #[arg(long)]
    pub json: bool,
}

/// Resolve the endpoint descriptor path: `DEPLOY_CONFIG_PATH` > `VLENY_ENDPOINT_PATH` > platform
/// default. Every source must yield an absolute path; errors carry `ENDPOINT_PATH_INVALID(path)`.
pub fn resolve_endpoint_path() -> Result<PathBuf, String> {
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

/// Host platform selector for descriptor validation.
fn host_platform() -> Platform {
    if cfg!(windows) {
        Platform::Windows
    } else {
        Platform::Posix
    }
}

/// Validate a descriptor JSON value and return the plaintext TCP `http://host:port` URL.
/// TLS and unix transports are rejected because `status` only speaks plaintext TCP.
pub fn tcp_url_from_descriptor(descriptor: &serde_json::Value) -> Result<String, String> {
    match endpoint::validate_descriptor(descriptor, host_platform()) {
        Ok(ValidatedDescriptor::Tcp { host, port, tls_enabled: false, .. }) => {
            if host.contains(':') {
                Ok(format!("http://[{host}]:{port}"))
            } else {
                Ok(format!("http://{host}:{port}"))
            }
        }
        Ok(ValidatedDescriptor::Tcp { tls_enabled: true, .. }) => {
            Err("ENDPOINT_TLS_INVALID: endpoint requires TLS, which `dlengine status` does not support".to_string())
        }
        Ok(ValidatedDescriptor::Unix { .. }) => {
            Err("ENDPOINT_TRANSPORT_UNSUPPORTED: unix transport is not supported by `dlengine status`".to_string())
        }
        Err(e) => Err(e.to_string()),
    }
}

/// Read and validate the endpoint descriptor file, returning the plaintext TCP URL.
pub fn endpoint_url(path: &Path) -> Result<String, String> {
    let txt = match std::fs::read_to_string(path) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Err(format!(
                "engine is not running: endpoint descriptor `{}` does not exist",
                path.display()
            ))
        }
        Err(e) => return Err(format!("cannot read endpoint descriptor `{}`: {e}", path.display())),
    };
    let v: serde_json::Value = serde_json::from_str(&txt)
        .map_err(|e| format!("ENDPOINT_INVALID: endpoint descriptor `{}` is not valid JSON: {e}", path.display()))?;
    tcp_url_from_descriptor(&v)
}

/// Readable state name for a `ModelState` proto value.
pub fn state_name(state: i32) -> &'static str {
    match pb::ModelState::try_from(state).unwrap_or(pb::ModelState::Unspecified) {
        pb::ModelState::Loading => "loading",
        pb::ModelState::Warming => "warming",
        pb::ModelState::Ready => "ready",
        pb::ModelState::Idle => "idle",
        pb::ModelState::Error => "error",
        pb::ModelState::Unspecified => "unknown",
    }
}

/// Readable task name for a `TaskType` proto value.
pub fn task_name(task_type: i32) -> &'static str {
    match pb::TaskType::try_from(task_type).unwrap_or(pb::TaskType::Unspecified) {
        pb::TaskType::Classification => "classification",
        pb::TaskType::Detection => "detection",
        pb::TaskType::Segmentation => "segmentation",
        pb::TaskType::Obb => "obb",
        pb::TaskType::Pose => "pose",
        pb::TaskType::Unspecified => "unknown",
    }
}

/// Readable failure reason name for a `ModelFailureReason` proto value.
pub fn failure_reason_name(reason: i32) -> &'static str {
    match pb::ModelFailureReason::try_from(reason).unwrap_or(pb::ModelFailureReason::Unspecified) {
        pb::ModelFailureReason::Package => "package",
        pb::ModelFailureReason::Backend => "backend",
        pb::ModelFailureReason::Unspecified => "unknown",
    }
}

#[derive(Serialize)]
struct StatusModel {
    model_id: String,
    state: String,
    task_type: String,
    family: String,
    sha256: String,
    profile_version: String,
    precision: String,
    vram_bytes: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    last_error: Option<StatusFailure>,
}

#[derive(Serialize)]
struct StatusFailure {
    reason: String,
    message: String,
}

#[derive(Serialize)]
struct StatusOutput {
    engine_version: String,
    protocol_version: String,
    min_protocol_version: String,
    max_protocol_version: String,
    backend: String,
    device: String,
    vram_total_bytes: u64,
    vram_used_bytes: u64,
    supported_precisions: Vec<String>,
    models: Vec<StatusModel>,
}

fn status_output(info: &pb::GetSystemInfoResponse) -> StatusOutput {
    StatusOutput {
        engine_version: info.engine_version.clone(),
        protocol_version: info.protocol_version.clone(),
        min_protocol_version: info.min_protocol_version.clone(),
        max_protocol_version: info.max_protocol_version.clone(),
        backend: info.backend.clone(),
        device: info.device.clone(),
        vram_total_bytes: info.vram_total_bytes,
        vram_used_bytes: info.vram_used_bytes,
        supported_precisions: info
            .supported_precisions
            .iter()
            .map(|&p| Precision::proto_name(p).to_string())
            .collect(),
        models: info
            .models
            .iter()
            .map(|m| StatusModel {
                model_id: m.model_id.clone(),
                state: state_name(m.state).to_string(),
                task_type: task_name(m.task_type).to_string(),
                family: m.family.clone(),
                sha256: m.sha256.clone(),
                profile_version: m.profile_version.clone(),
                precision: Precision::proto_name(m.precision).to_string(),
                vram_bytes: m.vram_bytes,
                last_error: m.last_error.as_ref().map(|e| StatusFailure {
                    reason: failure_reason_name(e.reason).to_string(),
                    message: e.message.clone(),
                }),
            })
            .collect(),
    }
}

fn render_json(out: &StatusOutput) -> Result<String, String> {
    serde_json::to_string_pretty(out).map_err(|e| format!("cannot serialize JSON output: {e}"))
}

fn render_text(out: &StatusOutput) -> String {
    let mut s = String::new();
    s.push_str(&format!(
        "engine: version={} protocol={} protocol_range={}..{} backend={} device={} vram_used={} vram_total={} \
         supported_precisions={}\n",
        out.engine_version,
        out.protocol_version,
        out.min_protocol_version,
        out.max_protocol_version,
        out.backend,
        out.device,
        out.vram_used_bytes,
        out.vram_total_bytes,
        out.supported_precisions.join(",")
    ));
    if out.models.is_empty() {
        s.push_str("models: (none)\n");
    } else {
        s.push_str(&format!("models ({}):\n", out.models.len()));
        for m in &out.models {
            s.push_str(&format!(
                "  {}: state={} task={} family={} profile_version={} precision={} sha256={} vram_bytes={}\n",
                m.model_id,
                m.state,
                m.task_type,
                m.family,
                m.profile_version,
                m.precision,
                m.sha256,
                m.vram_bytes
            ));
            if let Some(e) = &m.last_error {
                s.push_str(&format!("    last_error: reason={} message={}\n", e.reason, e.message));
            }
        }
    }
    s
}

fn write_stdout(s: &str) -> Result<(), String> {
    use std::io::Write;
    let stdout = std::io::stdout();
    let mut lock = stdout.lock();
    lock.write_all(s.as_bytes())
        .and_then(|()| lock.flush())
        .map_err(|e| format!("cannot write output: {e}"))
}

async fn fetch_status(url: String) -> Result<pb::GetSystemInfoResponse, String> {
    let endpoint = tonic::transport::Endpoint::from_shared(url.clone())
        .map_err(|e| format!("invalid engine endpoint `{url}`: {e}"))?
        .connect_timeout(CONNECT_TIMEOUT)
        .timeout(CONNECT_TIMEOUT);
    let channel = endpoint
        .connect()
        .await
        .map_err(|e| format!("engine is not running or not reachable at {url}: {e}"))?;
    let mut client = pb::inference_service_client::InferenceServiceClient::new(channel);
    client
        .get_system_info(pb::GetSystemInfoRequest {})
        .await
        .map(|r| r.into_inner())
        .map_err(|e| format!("GetSystemInfo failed: {}: {}", e.code(), e.message()))
}

/// Resolve the descriptor path from `--endpoint` or the server's path rules. Failures here are
/// argument/path validation errors (exit 2, same as the server).
fn resolve_status_path(args: &StatusArgs) -> Result<PathBuf, String> {
    match &args.endpoint {
        Some(p) => {
            if !p.is_absolute() {
                return Err(format!(
                    "ENDPOINT_PATH_INVALID({}): endpoint path must be absolute",
                    p.display()
                ));
            }
            Ok(p.clone())
        }
        None => resolve_endpoint_path(),
    }
}

fn run_inner(path: &Path, json: bool) -> Result<String, String> {
    let url = endpoint_url(path)?;
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| format!("cannot start async runtime: {e}"))?;
    let info = rt.block_on(fetch_status(url))?;
    let out = status_output(&info);
    if json {
        Ok(format!("{}\n", render_json(&out)?))
    } else {
        Ok(render_text(&out))
    }
}

/// Run the `status` subcommand and return the process exit code: 2 for invalid endpoint path
/// arguments, 1 for runtime failures (descriptor missing/invalid, connection, RPC, output).
pub fn run_status(args: &StatusArgs) -> i32 {
    let path = match resolve_status_path(args) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("dlengine: {e}");
            return 2;
        }
    };
    match run_inner(&path, args.json) {
        Ok(s) => match write_stdout(&s) {
            Ok(()) => 0,
            Err(e) => {
                eprintln!("dlengine: {e}");
                1
            }
        },
        Err(e) => {
            eprintln!("dlengine: {e}");
            1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn state_names_cover_all_values() {
        assert_eq!(state_name(pb::ModelState::Loading as i32), "loading");
        assert_eq!(state_name(pb::ModelState::Warming as i32), "warming");
        assert_eq!(state_name(pb::ModelState::Ready as i32), "ready");
        assert_eq!(state_name(pb::ModelState::Idle as i32), "idle");
        assert_eq!(state_name(pb::ModelState::Error as i32), "error");
        assert_eq!(state_name(99), "unknown");
        assert_eq!(task_name(pb::TaskType::Obb as i32), "obb");
        assert_eq!(task_name(99), "unknown");
        assert_eq!(failure_reason_name(pb::ModelFailureReason::Backend as i32), "backend");
    }

    #[test]
    fn tcp_descriptor_builds_plaintext_url() {
        let v4 = serde_json::json!({
            "endpoint_version": 1, "proto_package": "dl.engine.v1",
            "min_protocol_version": "1.0", "max_protocol_version": "1.0",
            "transport": "tcp", "address": "127.0.0.1:50051", "tls": {"enabled": false}
        });
        assert_eq!(tcp_url_from_descriptor(&v4).unwrap(), "http://127.0.0.1:50051");
        let v6 = serde_json::json!({
            "endpoint_version": 1, "proto_package": "dl.engine.v1",
            "min_protocol_version": "1.0", "max_protocol_version": "1.0",
            "transport": "tcp", "address": "[::1]:50052", "tls": {"enabled": false}
        });
        assert_eq!(tcp_url_from_descriptor(&v6).unwrap(), "http://[::1]:50052");
    }

    #[test]
    fn tls_and_unix_descriptors_are_rejected() {
        let tls = serde_json::json!({
            "endpoint_version": 1, "proto_package": "dl.engine.v1",
            "min_protocol_version": "1.0", "max_protocol_version": "1.0",
            "transport": "tcp", "address": "127.0.0.1:50051", "tls": {"enabled": true}
        });
        let err = tcp_url_from_descriptor(&tls).unwrap_err();
        assert!(err.contains("TLS"), "{err}");
        let unix = serde_json::json!({
            "endpoint_version": 1, "proto_package": "dl.engine.v1",
            "min_protocol_version": "1.0", "max_protocol_version": "1.0",
            "transport": "unix", "address": "/tmp/engine.sock"
        });
        let err = tcp_url_from_descriptor(&unix).unwrap_err();
        assert!(err.contains("unix"), "{err}");
    }

    #[test]
    fn relative_endpoint_path_is_a_usage_error() {
        let args = StatusArgs { endpoint: Some(PathBuf::from("relative/engine-endpoint.json")), json: false };
        let err = resolve_status_path(&args).unwrap_err();
        assert!(err.contains("ENDPOINT_PATH_INVALID"), "{err}");
    }

    #[test]
    fn json_output_serializes_models_and_errors() {
        let info = pb::GetSystemInfoResponse {
            engine_version: "0.1.0".into(),
            backend: "ort-cuda".into(),
            device: "cuda:0".into(),
            vram_total_bytes: 8 << 30,
            vram_used_bytes: 1 << 30,
            protocol_version: "1.0".into(),
            min_protocol_version: "1.0".into(),
            max_protocol_version: "1.0".into(),
            models: vec![
                pb::ModelStatus {
                    model_id: "m1".into(),
                    sha256: "abc".into(),
                    family: "yolov8".into(),
                    task_type: pb::TaskType::Detection as i32,
                    vram_bytes: 100,
                    state: pb::ModelState::Ready as i32,
                    profile_version: "1.0".into(),
                    precision: pb::Precision::Float32 as i32,
                    last_error: None,
                },
                pb::ModelStatus {
                    model_id: "m2".into(),
                    sha256: "def".into(),
                    family: "yolov8".into(),
                    task_type: pb::TaskType::Pose as i32,
                    vram_bytes: 0,
                    state: pb::ModelState::Error as i32,
                    profile_version: "1.0".into(),
                    precision: pb::Precision::Float16 as i32,
                    last_error: Some(pb::ModelFailure {
                        reason: pb::ModelFailureReason::Backend as i32,
                        message: "boom".into(),
                    }),
                },
            ],
            supported_image_formats: vec![],
            supported_profiles: vec![],
            min_onnx_opset: 1,
            max_onnx_opset: 21,
            supported_precisions: vec![pb::Precision::Float32 as i32, pb::Precision::Float16 as i32],
            limits: None,
        };
        let out = status_output(&info);
        let json = render_json(&out).unwrap();
        let v: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(v["engine_version"], "0.1.0");
        assert_eq!(v["protocol_version"], "1.0");
        assert_eq!(v["models"][0]["state"], "ready");
        assert!(v["models"][0].get("last_error").is_none());
        assert_eq!(v["models"][1]["last_error"]["reason"], "backend");
        let text = render_text(&out);
        assert!(text.contains("m2: state=error"));
        assert!(text.contains("last_error: reason=backend message=boom"));
    }
}
