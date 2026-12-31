//! Read-only pre-flight environment diagnostics (`dlengine doctor`).
//!
//! Every check is a pure probe: no service instance is created, no port is bound, no endpoint
//! descriptor or lock file is written, and no dependency is downloaded.

use crate::cli::DoctorArgs;
use crate::endpoint::{self, Platform};
use crate::engine;
use crate::err::CErr;
use crate::inspect;
use crate::instance;
use crate::runtime;
use serde::Serialize;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
enum Status {
    Ok,
    Warn,
    Fail,
}

impl Status {
    fn label(self) -> &'static str {
        match self {
            Status::Ok => "ok",
            Status::Warn => "warn",
            Status::Fail => "fail",
        }
    }
}

#[derive(Debug, Serialize)]
struct Check {
    name: &'static str,
    status: Status,
    detail: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    advice: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    data: Option<serde_json::Value>,
}

impl Check {
    fn ok(name: &'static str, detail: impl Into<String>) -> Self {
        Self { name, status: Status::Ok, detail: detail.into(), advice: None, data: None }
    }
    fn warn(name: &'static str, detail: impl Into<String>, advice: impl Into<String>) -> Self {
        Self { name, status: Status::Warn, detail: detail.into(), advice: Some(advice.into()), data: None }
    }
    fn fail(name: &'static str, detail: impl Into<String>, advice: impl Into<String>) -> Self {
        Self { name, status: Status::Fail, detail: detail.into(), advice: Some(advice.into()), data: None }
    }
    fn with_data(mut self, data: serde_json::Value) -> Self {
        self.data = Some(data);
        self
    }
}

#[derive(Debug, Serialize)]
struct Report {
    ok: bool,
    checks: Vec<Check>,
}

fn non_empty_env(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.is_empty())
}

// ---------------------------------------------------------------------------
// Environment variables
// ---------------------------------------------------------------------------

fn check_positive_usize(var: &str, default: &str, allow_zero: bool) -> Option<Check> {
    let raw = std::env::var(var).ok()?;
    let name = Box::leak(format!("env.{var}").into_boxed_str());
    match raw.trim().parse::<usize>() {
        Ok(v) if v > 0 || allow_zero => Some(Check::ok(name, format!("{v}"))),
        Ok(v) => Some(Check::fail(
            name,
            format!("{var}={v} is out of range; engine falls back to {default}"),
            format!("set {var} to a positive integer, or unset it to use the default ({default})"),
        )),
        Err(_) => Some(Check::fail(
            name,
            format!("{var}={raw:?} is not a valid integer; engine falls back to {default}"),
            format!("set {var} to a positive integer, or unset it to use the default ({default})"),
        )),
    }
}

fn check_env() -> Vec<Check> {
    let mut checks = Vec::new();

    if let Ok(raw) = std::env::var("VLENY_ENGINE_STATE_DIR") {
        if raw.is_empty() {
            checks.push(Check::fail(
                "env.VLENY_ENGINE_STATE_DIR",
                "VLENY_ENGINE_STATE_DIR is set but empty",
                "set it to an absolute directory path, or unset it to use the platform default",
            ));
        } else {
            checks.push(Check::ok("env.VLENY_ENGINE_STATE_DIR", raw));
        }
    }

    if let Some(c) = check_positive_usize("VLENY_MAX_RESIDENT_MODELS", "0 (unlimited)", true) {
        checks.push(c);
    }
    if let Some(c) = check_positive_usize("VLENY_MODEL_REPLICAS", "2", false) {
        checks.push(c);
    }
    if let Some(c) = check_positive_usize("VLENY_REPLICA_IDLE_TTL_MS", "60000", true) {
        checks.push(c);
    }
    if let Some(c) = check_positive_usize("VLENY_CPU_THREADS", "CPU core count", false) {
        checks.push(c);
    }
    if let Some(c) = check_positive_usize("VLENY_PREPROCESS_THREADS", "min(CPU core count, 4)", false) {
        checks.push(c);
    }
    if let Some(c) = check_positive_usize("VLENY_PACKAGE_UPLOAD_IDLE_TIMEOUT_MS", "30000", true) {
        checks.push(c);
    }
    if let Some(c) = check_positive_usize("VLENY_TENSOR_SCRATCH_MAX_BYTES", "67108864 (64 MiB)", true) {
        checks.push(c);
    }
    if let Some(c) = check_positive_usize("VLENY_INFERENCE_BUDGET_BYTES", "1073741824 (1 GiB)", true) {
        checks.push(c);
    }
    if let Some(c) = check_positive_usize("VLENY_DECODE_BUDGET_BYTES", "536870912 (512 MiB)", true) {
        checks.push(c);
    }
    if let Some(c) = check_positive_usize("VLENY_BATCH_MAX_ITEMS", "64", true) {
        checks.push(c);
    }

    if let Ok(raw) = std::env::var("VLENY_VRAM_BUDGET_FRACTION") {
        match raw.trim().parse::<f64>() {
            Ok(v) if v.is_finite() && v > 0.0 && v <= 1.0 => {
                checks.push(Check::ok("env.VLENY_VRAM_BUDGET_FRACTION", format!("{v}")));
            }
            _ => checks.push(Check::fail(
                "env.VLENY_VRAM_BUDGET_FRACTION",
                format!(
                    "VLENY_VRAM_BUDGET_FRACTION={raw:?} is not a finite number in (0, 1]; \
                     engine falls back to 0.85"
                ),
                "set VLENY_VRAM_BUDGET_FRACTION to a number in (0, 1], or unset it to use 0.85",
            )),
        }
    }

    if let Ok(raw) = std::env::var("VLENY_SHUTDOWN_GRACE_MS") {
        match raw.trim().parse::<u64>() {
            Ok(v) => checks.push(Check::ok("env.VLENY_SHUTDOWN_GRACE_MS", format!("{v} ms"))),
            Err(_) => checks.push(Check::fail(
                "env.VLENY_SHUTDOWN_GRACE_MS",
                format!("VLENY_SHUTDOWN_GRACE_MS={raw:?} is not a non-negative integer; engine falls back to 5000"),
                "set VLENY_SHUTDOWN_GRACE_MS to a non-negative integer (milliseconds), or unset it to use 5000",
            )),
        }
    }

    // ONNX Runtime library overrides: `VLENY_` first, then the conventional names.
    for var in ["VLENY_ORT_DYLIB_PATH", "ORT_DYLIB_PATH"] {
        if let Ok(raw) = std::env::var(var) {
            let name: &'static str = Box::leak(format!("env.{var}").into_boxed_str());
            if raw.is_empty() {
                checks.push(Check::ok(name, "empty; ignored (falls back to the next source)"));
            } else if Path::new(&raw).is_file() {
                checks.push(Check::ok(name, raw));
            } else {
                checks.push(Check::fail(
                    name,
                    format!("{var} points to `{raw}`, which is not a readable file"),
                    format!("point {var} at an existing ONNX Runtime shared library, or unset it"),
                ));
            }
        }
    }

    if let Some(search) = non_empty_env("VLENY_ORT_DYLIB_SEARCH_PATH") {
        let lib_name = if cfg!(windows) {
            "onnxruntime.dll"
        } else if cfg!(target_os = "macos") {
            "libonnxruntime.dylib"
        } else {
            "libonnxruntime.so"
        };
        let dirs: Vec<PathBuf> = std::env::split_paths(&search).filter(|d| !d.as_os_str().is_empty()).collect();
        let found = dirs.iter().find(|d| d.join(lib_name).is_file());
        match found {
            Some(d) => checks.push(Check::ok(
                "env.VLENY_ORT_DYLIB_SEARCH_PATH",
                format!("{lib_name} found in `{}`", d.display()),
            )),
            None => checks.push(Check::fail(
                "env.VLENY_ORT_DYLIB_SEARCH_PATH",
                format!("no directory in VLENY_ORT_DYLIB_SEARCH_PATH contains `{lib_name}`"),
                "add a directory containing the ONNX Runtime library, or unset VLENY_ORT_DYLIB_SEARCH_PATH",
            )),
        }
    }

    // CUDA / cuDNN / TensorRT / OpenVINO roots: `VLENY_` override first, then conventional names.
    #[allow(unused_mut)]
    let mut roots: Vec<(&str, &[&str])> = vec![
        ("CUDA", &["VLENY_CUDA_HOME", "CUDA_HOME", "CUDA_PATH", "CUDAToolkit_ROOT"][..]),
        ("cuDNN", &["VLENY_CUDNN_HOME", "CUDNN_HOME", "CUDNN_PATH", "CUDNN_ROOT"][..]),
    ];
    #[cfg(feature = "tensorrt")]
    roots.push(("TensorRT", &["VLENY_TENSORRT_HOME", "TENSORRT_HOME"][..]));
    #[cfg(feature = "openvino")]
    roots.push(("OpenVINO", &["VLENY_OPENVINO_HOME", "OPENVINO_HOME"][..]));
    for (label, vars) in roots {
        for &var in vars {
            let Some(raw) = non_empty_env(var) else { continue };
            let name: &'static str = Box::leak(format!("env.{var}").into_boxed_str());
            if Path::new(&raw).is_dir() {
                checks.push(Check::ok(name, raw));
            } else {
                checks.push(Check::fail(
                    name,
                    format!("{var} points to `{raw}`, which is not an existing directory"),
                    format!("point {var} at the {label} runtime directory, or unset it"),
                ));
            }
        }
    }

    if checks.is_empty() {
        checks.push(Check::ok("env", "no VLENY_* overrides set; defaults apply"));
    }
    checks
}

/// Display the effective TensorRT engine cache configuration (only built with the `tensorrt`
/// feature). Read-only: does not create directories or files.
#[cfg(feature = "tensorrt")]
fn check_tensorrt_cache(state_dir: &Path) -> Check {
    let enabled = crate::tensorrt_cache::enabled();
    let root = crate::tensorrt_cache::effective_root(state_dir);
    if let Err(message) = crate::tensorrt_cache::root_override() {
        return Check::warn(
            "tensorrt_cache",
            format!("{message}; using `{}`", root.display()),
            "set VLENY_TENSORRT_CACHE_DIR to an absolute directory path, or unset it to use \
             `<state_dir>/tensorrt-cache`",
        );
    }
    if !enabled {
        return Check::ok("tensorrt_cache", "disabled (VLENY_TENSORRT_CACHE=0)");
    }
    let ttl = match crate::tensorrt_cache::ttl() {
        Some(ttl) => format!("{} ms", ttl.as_millis()),
        None => "disabled (VLENY_TENSORRT_CACHE_TTL_MS=0)".to_string(),
    };
    Check::ok(
        "tensorrt_cache",
        format!("enabled; root `{}`; expiry TTL {ttl}", root.display()),
    )
}

// ---------------------------------------------------------------------------
// ONNX Runtime
// ---------------------------------------------------------------------------

fn check_ort() -> Check {
    let lib = runtime::resolve_ort_library_path();
    let display = lib.display().to_string();
    match runtime::probe_ort_environment() {
        Ok(()) => Check::ok("ort", format!("loaded ONNX Runtime from `{display}`")),
        Err(e) => Check::fail(
            "ort",
            e,
            "set VLENY_ORT_DYLIB_PATH (or ORT_DYLIB_PATH) to the ONNX Runtime library, \
             place it beside dlengine, or add its directory to VLENY_ORT_DYLIB_SEARCH_PATH",
        ),
    }
}

// ---------------------------------------------------------------------------
// OpenVINO plugin EP
// ---------------------------------------------------------------------------

#[cfg(feature = "openvino")]
fn check_openvino() -> Check {
    match runtime::probe_openvino() {
        Ok(detail) => Check::ok("openvino", detail),
        Err(e) => Check::warn(
            "openvino",
            e,
            "set VLENY_OPENVINO_HOME (or OPENVINO_HOME) to the directory containing the OpenVINO EP plugin \
             and runtime files, or place them beside dlengine; the engine falls back to the default CPU EP",
        ),
    }
}

// ---------------------------------------------------------------------------
// CUDA
// ---------------------------------------------------------------------------

fn check_cuda() -> Check {
    match runtime::cuda_device_count() {
        Some(n) if n > 0 => {
            let mut devices = Vec::with_capacity(n);
            for ordinal in 0..n {
                if let Some(info) = runtime::cuda_device_info(ordinal) {
                    devices.push(serde_json::json!({
                        "ordinal": ordinal,
                        "name": info.name,
                        "total_bytes": info.total_bytes,
                        "free_bytes": info.free_bytes,
                    }));
                } else {
                    devices.push(serde_json::json!({
                        "ordinal": ordinal,
                        "name": null,
                        "total_bytes": null,
                        "free_bytes": null
                    }));
                }
            }
            let mut detail = format!("{n} CUDA device(s):");
            for d in &devices {
                let ordinal = d["ordinal"].as_u64().unwrap_or(0);
                let name = d["name"].as_str().unwrap_or("<unknown>");
                let total = d["total_bytes"].as_u64().unwrap_or(0);
                detail.push_str(&format!(
                    " cuda:{ordinal} {name} ({:.2} GiB)",
                    total as f64 / (1024.0 * 1024.0 * 1024.0)
                ));
            }
            Check::ok("cuda", detail).with_data(serde_json::Value::Array(devices))
        }
        Some(_) => Check::warn(
            "cuda",
            "CUDA driver is available but reports no devices",
            "engine falls back to CPU; install the NVIDIA driver / GPU if CUDA inference is required",
        ),
        None => {
            #[cfg(windows)]
            let detail = "CUDA driver (nvcuda.dll) is not available or cannot be initialized";
            #[cfg(not(windows))]
            let detail = "CUDA device query is not supported on this platform";
            Check::warn(
                "cuda",
                detail,
                "engine falls back to CPU; CUDA inference requires an NVIDIA driver and GPU",
            )
        }
    }
}

// ---------------------------------------------------------------------------
// Endpoint path, directory permissions and single-instance locks
// ---------------------------------------------------------------------------

fn current_platform() -> Platform {
    if cfg!(windows) {
        Platform::Windows
    } else {
        Platform::Posix
    }
}

#[cfg(unix)]
fn current_uid() -> Option<u32> {
    Some(unsafe { libc::getuid() })
}

#[cfg(not(unix))]
fn current_uid() -> Option<u32> {
    None
}

fn resolve_endpoint() -> Result<PathBuf, String> {
    let env: BTreeMap<String, String> = std::env::vars().collect();
    endpoint::resolve_path(current_platform(), &env, current_uid())
        .map(PathBuf::from)
        .map_err(|e| format!("{}: {}", e.code, e.message))
}

fn check_endpoint_path(path: &Path) -> Check {
    if !path.is_absolute() {
        return Check::fail(
            "endpoint",
            format!("endpoint path `{}` is not absolute", path.display()),
            "set VLENY_ENDPOINT_PATH (or DEPLOY_CONFIG_PATH) to an absolute path",
        );
    }
    let parent = match path.parent().filter(|p| !p.as_os_str().is_empty()) {
        Some(p) => p,
        None => {
            return Check::fail(
                "endpoint",
                format!("endpoint path `{}` has no parent directory", path.display()),
                "use an absolute path inside a directory",
            )
        }
    };
    match std::fs::symlink_metadata(parent) {
        Ok(meta) => {
            #[cfg(unix)]
            {
                use std::os::unix::fs::MetadataExt;
                let uid = unsafe { libc::geteuid() };
                if meta.file_type().is_symlink() || !meta.is_dir() {
                    return Check::fail(
                        "endpoint",
                        format!("endpoint directory `{}` must be a real directory", parent.display()),
                        "use a regular directory owned by the current user with mode 0700",
                    );
                }
                if meta.uid() != uid {
                    return Check::fail(
                        "endpoint",
                        format!("endpoint directory `{}` is not owned by the current user", parent.display()),
                        "use a directory owned by the current user with mode 0700",
                    );
                }
                if meta.mode() & 0o777 != 0o700 {
                    return Check::fail(
                        "endpoint",
                        format!(
                            "endpoint directory `{}` must have mode 0700 (found {:o})",
                            parent.display(),
                            meta.mode() & 0o777
                        ),
                        format!("run `chmod 700 {}`", parent.display()),
                    );
                }
            }
            #[cfg(not(unix))]
            {
                if !meta.is_dir() {
                    return Check::fail(
                        "endpoint",
                        format!("endpoint parent `{}` is not a directory", parent.display()),
                        "use an absolute file path inside a directory",
                    );
                }
            }
            Check::ok("endpoint", format!("`{}` (directory `{}` is ready)", path.display(), parent.display()))
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            Check::ok("endpoint", format!(
                "`{}` (directory `{}` will be created on startup)",
                path.display(),
                parent.display()
            ))
        }
        Err(e) => Check::fail(
            "endpoint",
            format!("cannot inspect endpoint directory `{}`: {e}", parent.display()),
            "check that the path is accessible",
        ),
    }
}

fn check_state_dir(state_dir: &Path) -> Check {
    if state_dir.as_os_str().is_empty() {
        return Check::fail(
            "state_dir",
            "state directory path is empty",
            "set VLENY_ENGINE_STATE_DIR to a directory path",
        );
    }
    match std::fs::symlink_metadata(state_dir) {
        Ok(meta) if meta.is_dir() => Check::ok("state_dir", state_dir.display().to_string()),
        Ok(_) => Check::fail(
            "state_dir",
            format!("state directory `{}` exists but is not a directory", state_dir.display()),
            "set VLENY_ENGINE_STATE_DIR to a directory path",
        ),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            Check::ok("state_dir", format!("{} (will be created on startup)", state_dir.display()))
        }
        Err(e) => Check::fail(
            "state_dir",
            format!("cannot inspect state directory `{}`: {e}", state_dir.display()),
            "check that the path is accessible",
        ),
    }
}

fn check_instance_lock(state_dir: &Path, endpoint_path: Option<&Path>) -> Check {
    let Some(endpoint_path) = endpoint_path else {
        return Check::fail(
            "instance_lock",
            "endpoint path could not be resolved; lock state unknown",
            "fix the endpoint path configuration first",
        );
    };
    match instance::probe(state_dir, endpoint_path) {
        Ok(()) => Check::ok("instance_lock", "no running instance holds the state directory or endpoint lock"),
        Err(e) => Check::fail(
            "instance_lock",
            e,
            "stop the running instance, or choose a different --endpoint and VLENY_ENGINE_STATE_DIR",
        ),
    }
}

// ---------------------------------------------------------------------------
// Optional model package validation
// ---------------------------------------------------------------------------

/// Engine capability declaration: supported Profiles, ONNX opset range and input/output
/// precisions this build accepts.
fn check_capabilities() -> Check {
    let caps = crate::manifest::engine_capabilities();
    let profiles: Vec<String> = caps
        .supported_profiles
        .iter()
        .map(|p| format!("{}/{}/{}", p.family, p.task.as_str(), p.profile_major))
        .collect();
    let precisions: Vec<&str> = caps.supported_precisions.iter().map(|p| p.as_str()).collect();
    Check::ok(
        "capabilities",
        format!(
            "profiles=[{}] onnx_opset={}..{} supported_precisions=[{}]",
            profiles.join(", "),
            caps.min_onnx_opset,
            caps.max_onnx_opset,
            precisions.join(", ")
        ),
    )
}

fn check_model(path: &Path) -> Check {
    match inspect::inspect_path(path) {
        Ok(m) => Check::ok(
            "model",
            format!(
                "family={} task={} profile_version={} precision={} sha256={}",
                m.family, m.task, m.profile_version, m.precision, m.sha256
            ),
        )
        .with_data(serde_json::to_value(&m).unwrap_or(serde_json::Value::Null)),
        Err(e) => Check::fail(
            "model",
            format_model_error(&e),
            "fix the model package; run `dlengine inspect -m <path>` for details",
        ),
    }
}

fn format_model_error(e: &CErr) -> String {
    let mut msg = format!("{}: {}", e.code.proto().as_str_name(), e.message);
    if let Some(p) = &e.field_path {
        msg.push_str(&format!(" (field `{p}`)"));
    }
    msg
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

fn collect(args: &DoctorArgs) -> Vec<Check> {
    // Make CUDA/cuDNN runtime (and TensorRT when the feature is enabled) directories
    // discoverable on PATH before probing ORT, matching server startup. This only mutates the
    // doctor process environment.
    runtime::prepare_cuda_environment();

    let mut checks = check_env();
    checks.push(check_ort());
    checks.push(check_cuda());
    #[cfg(feature = "openvino")]
    checks.push(check_openvino());
    checks.push(check_capabilities());

    let state_dir = engine::default_store_dir();
    checks.push(check_state_dir(&state_dir));
    #[cfg(feature = "tensorrt")]
    checks.push(check_tensorrt_cache(&state_dir));

    let endpoint_path = match resolve_endpoint() {
        Ok(p) => {
            checks.push(check_endpoint_path(&p));
            Some(p)
        }
        Err(e) => {
            checks.push(Check::fail(
                "endpoint",
                e,
                "set VLENY_ENDPOINT_PATH (or DEPLOY_CONFIG_PATH) to an absolute path",
            ));
            None
        }
    };
    checks.push(check_instance_lock(&state_dir, endpoint_path.as_deref()));

    if let Some(model) = &args.model {
        checks.push(check_model(model));
    }
    checks
}

fn text_report(report: &Report) -> String {
    let mut out = String::new();
    for c in &report.checks {
        out.push_str(&format!("[{}] {}: {}\n", c.status.label(), c.name, c.detail));
        if let Some(advice) = &c.advice {
            out.push_str(&format!("       advice: {advice}\n"));
        }
    }
    let ok = report.checks.iter().filter(|c| c.status == Status::Ok).count();
    let warn = report.checks.iter().filter(|c| c.status == Status::Warn).count();
    let fail = report.checks.iter().filter(|c| c.status == Status::Fail).count();
    out.push_str(&format!("summary: {ok} ok, {warn} warn, {fail} fail\n"));
    out
}

fn write_stdout(s: &str) -> Result<(), String> {
    use std::io::Write;
    let stdout = std::io::stdout();
    let mut lock = stdout.lock();
    lock.write_all(s.as_bytes())
        .and_then(|()| lock.flush())
        .map_err(|e| format!("cannot write output: {e}"))
}

/// Run the `doctor` subcommand and return the process exit code: 0 when no check failed,
/// 1 when at least one check failed (warnings alone do not fail).
pub fn run(args: &DoctorArgs) -> i32 {
    let checks = collect(args);
    let ok = checks.iter().all(|c| c.status != Status::Fail);
    let report = Report { ok, checks };
    let rendered = if args.json {
        match serde_json::to_string_pretty(&report) {
            Ok(s) => format!("{s}\n"),
            Err(e) => {
                eprintln!("dlengine: cannot serialize JSON output: {e}");
                return 1;
            }
        }
    } else {
        text_report(&report)
    };
    if let Err(e) = write_stdout(&rendered) {
        eprintln!("dlengine: {e}");
        return 1;
    }
    if report.ok {
        0
    } else {
        1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_report_counts_statuses() {
        let report = Report {
            ok: false,
            checks: vec![
                Check::ok("a", "fine"),
                Check::warn("b", "advisory", "do something"),
                Check::fail("c", "broken", "fix it"),
            ],
        };
        let text = text_report(&report);
        assert!(text.contains("[ok] a: fine"), "{text}");
        assert!(text.contains("[warn] b: advisory"), "{text}");
        assert!(text.contains("advice: fix it"), "{text}");
        assert!(text.contains("summary: 1 ok, 1 warn, 1 fail"), "{text}");
    }
}
