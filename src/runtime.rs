//! ONNX Runtime session layer for the inference engine.
//!
//! ONNX Runtime is loaded dynamically from the official runtime DLLs (`onnxruntime.dll` and
//! the GPU execution provider DLLs), so one `dlengine.exe` can run on GPU or fall back to CPU
//! without special builds. The `tensorrt` Cargo feature additionally registers the TensorRT EP
//! ahead of CUDA and falls back to a plain CUDA session when TensorRT is unavailable. The
//! `openvino` Cargo feature registers the OpenVINO plugin EP on the shared environment and runs
//! CPU sessions on it, falling back to the default CPU EP when the plugin is unavailable. The
//! engine performs its own preprocessing and decoding per the Vleny profiles, so this layer only
//! needs session creation, one warmup forward pass and raw tensor output extraction.

use crate::err::{CErr, CResult, Code};
use ort::environment::{Environment, GlobalThreadPoolOptions};
use ort::ep::{ArenaExtendStrategy, CUDA};
#[cfg(feature = "tensorrt")]
use ort::ep::TensorRT;
#[cfg(feature = "openvino")]
use ort::memory::DeviceType;
#[cfg(not(feature = "openvino"))]
use ort::session::builder::AutoDevicePolicy;
use ort::session::builder::{GraphOptimizationLevel, SessionBuilder};
use ort::session::Session;
use ort::memory::{AllocationDevice, Allocator, AllocatorType, MemoryInfo, MemoryType};
use ort::value::{DynValue, PrimitiveTensorElementType, Shape, Tensor, TensorRef};
use crate::cuda_preprocess::{CudaImage, CudaPreprocessParams, CudaPreprocessor, cuda_preprocess_enabled};
use crate::manifest::Precision;
use std::path::{Path, PathBuf};

use std::sync::{Arc, Mutex};

const CUDA_EP_NAME: &str = "CUDAExecutionProvider";
#[cfg(feature = "tensorrt")]
const TENSORRT_EP_NAME: &str = "TensorrtExecutionProvider";
#[cfg(feature = "openvino")]
const OPENVINO_EP_NAME: &str = "OpenVINOExecutionProvider";
/// Registration name passed to `Environment::register_ep_library`; unique per environment.
#[cfg(feature = "openvino")]
const OPENVINO_PLUGIN_NAME: &str = "openvino";
const RECORD_EP_ASSIGNMENT_KEY: &str = "session.record_ep_graph_assignment_info";

/// Requested execution device(s) from `--device`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeviceRequest {
    /// Try CUDA device 0 first, then fall back to CPU.
    Auto,
    /// CPU only.
    Cpu,
    /// One or more CUDA device ordinals (tried in order, falling back to CPU when all fail).
    Cuda(Vec<usize>),
}

impl DeviceRequest {
    /// Parse `auto`, `cpu`, `cuda`, `cuda:N`, or a comma-separated list of `cuda[:N]` entries.
    pub fn parse(s: &str) -> Result<Self, String> {
        let t = s.trim();
        if t == "auto" {
            return Ok(Self::Auto);
        }
        if t == "cpu" {
            return Ok(Self::Cpu);
        }
        let mut ordinals: Vec<usize> = Vec::new();
        for part in t.split(',') {
            let part = part.trim();
            let ordinal = if part == "cuda" {
                0
            } else if let Some(rest) = part.strip_prefix("cuda:") {
                if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
                    return Err(format!(
                        "invalid device `{s}`: expected auto, cpu, cuda[:N], or a comma-separated list of cuda[:N]"
                    ));
                }
                let ordinal: usize = rest
                    .parse()
                    .map_err(|_| format!("invalid CUDA device `{s}`: device index is out of range"))?;
                if ordinal > i32::MAX as usize {
                    return Err(format!("invalid CUDA device `{s}`: device index is out of range"));
                }
                ordinal
            } else {
                return Err(format!(
                    "invalid device `{s}`: expected auto, cpu, cuda[:N], or a comma-separated list of cuda[:N]"
                ));
            };
            if !ordinals.contains(&ordinal) {
                ordinals.push(ordinal);
            }
        }
        if ordinals.is_empty() {
            return Err(format!("invalid device `{s}`: expected auto, cpu, or cuda[:N]"));
        }
        Ok(Self::Cuda(ordinals))
    }

    /// CUDA ordinals to try, in order. Empty for `cpu`.
    pub fn cuda_candidates(&self) -> Vec<usize> {
        match self {
            Self::Cpu => Vec::new(),
            Self::Auto => vec![0],
            Self::Cuda(v) => v.clone(),
        }
    }
}

/// Actual device a backend session runs on.
#[derive(Debug, Clone)]
pub struct BackendDevice {
    pub name: String,
    pub vram_total_bytes: u64,
    pub is_cuda: bool,
    pub ordinal: Option<usize>,
}

fn non_empty_env_path(name: &str) -> Option<PathBuf> {
    std::env::var_os(name)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

/// Return the first non-empty path among `names`, in priority order.
fn first_env_path(names: &[&str]) -> Option<PathBuf> {
    names.iter().find_map(|name| non_empty_env_path(name))
}

/// Directories searched for the ONNX Runtime library file, lower priority than direct paths.
const ORT_DYLIB_SEARCH_VARS: &[&str] = &["VLENY_ORT_DYLIB_SEARCH_PATH"];

/// `VLENY_` override first, then the conventional CUDA Toolkit environment variables.
const CUDA_HOME_VARS: &[&str] = &["VLENY_CUDA_HOME", "CUDA_HOME", "CUDA_PATH", "CUDAToolkit_ROOT"];
/// `VLENY_` override first, then the conventional cuDNN environment variables.
const CUDNN_HOME_VARS: &[&str] = &["VLENY_CUDNN_HOME", "CUDNN_HOME", "CUDNN_PATH", "CUDNN_ROOT"];
/// `VLENY_` override first, then the conventional TensorRT environment variables.
#[cfg(feature = "tensorrt")]
const TENSORRT_HOME_VARS: &[&str] = &["VLENY_TENSORRT_HOME", "TENSORRT_HOME"];
/// `VLENY_` override first, then the conventional OpenVINO plugin directory variable.
#[cfg(feature = "openvino")]
const OPENVINO_HOME_VARS: &[&str] = &["VLENY_OPENVINO_HOME", "OPENVINO_HOME"];

fn path_key(p: &Path) -> String {
    let s = p.to_string_lossy();
    let s = s.trim_end_matches(['\\', '/']);
    if cfg!(windows) {
        s.to_ascii_lowercase()
    } else {
        s.to_string()
    }
}

/// Prepend CUDA/cuDNN runtime directories to `PATH` so ONNX Runtime can resolve
/// `cudart64_*`, `cublas64_*` and `cudnn64_9` without manual system PATH changes.
///
/// The CUDA Toolkit root comes from the first non-empty entry of `CUDA_HOME_VARS`; CUDA 12 keeps
/// runtime DLLs in `<root>\bin`, CUDA 13 moved them to `<root>\bin\x64`. Both layouts are added
/// when present. The cuDNN root comes from the first non-empty entry of `CUDNN_HOME_VARS`; cuDNN 9
/// keeps its DLLs in `<root>\bin`. When built with the `tensorrt` feature, the TensorRT root comes
/// from the first non-empty entry of `TENSORRT_HOME_VARS`; its Windows archive keeps DLLs in
/// `<root>\lib`, and a direct `lib` directory is accepted too.
pub fn prepare_cuda_environment() {
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Some(root) = first_env_path(CUDA_HOME_VARS) {
        // CUDA 13 layout first, then the CUDA 12 layout.
        for rel in ["bin/x64", "bin"] {
            let dir = root.join(rel);
            if dir.is_dir() {
                dirs.push(dir);
            }
        }
    }
    if let Some(root) = first_env_path(CUDNN_HOME_VARS) {
        // The cuDNN root normally has bin/, include/ and lib/, but accept a direct bin directory too.
        if root.join("cudnn64_9.dll").is_file() {
            dirs.push(root);
        } else {
            for rel in ["bin", "bin/x64"] {
                let dir = root.join(rel);
                if dir.is_dir() {
                    dirs.push(dir);
                }
            }
        }
    }
    #[cfg(feature = "tensorrt")]
    if let Some(root) = first_env_path(TENSORRT_HOME_VARS) {
        // The TensorRT Windows archive keeps DLLs in lib/, but accept a direct lib directory too.
        if root.join("nvinfer_10.dll").is_file() {
            dirs.push(root);
        } else {
            for rel in ["lib", "lib/x64", "bin", "bin/x64"] {
                let dir = root.join(rel);
                if dir.is_dir() {
                    dirs.push(dir);
                }
            }
        }
    }
    if dirs.is_empty() {
        return;
    }

    let old = std::env::var_os("PATH").unwrap_or_default();
    let old_dirs: Vec<PathBuf> = std::env::split_paths(&old).collect();
    let mut seen: std::collections::BTreeSet<String> = old_dirs.iter().map(|p| path_key(p)).collect();
    let mut new_dirs: Vec<PathBuf> = Vec::new();
    for dir in dirs {
        let key = path_key(&dir);
        if seen.insert(key) {
            new_dirs.push(dir);
        }
    }
    new_dirs.extend(old_dirs);

    // `join_paths` keeps platform separators and skips empty segments.
    if let Ok(path) = std::env::join_paths(new_dirs) {
        std::env::set_var("PATH", path);
    }
}

fn ort_library_name() -> &'static str {
    if cfg!(windows) {
        "onnxruntime.dll"
    } else if cfg!(target_os = "macos") {
        "libonnxruntime.dylib"
    } else {
        "libonnxruntime.so"
    }
}

/// Return `<dir>/<name>` for the first directory in the search-path variables that contains it.
fn ort_library_in_search_paths(name: &str) -> Option<PathBuf> {
    for var in ORT_DYLIB_SEARCH_VARS {
        let Some(value) = std::env::var_os(var).filter(|v| !v.is_empty()) else {
            continue;
        };
        for dir in std::env::split_paths(&value) {
            if dir.as_os_str().is_empty() {
                continue;
            }
            let candidate = dir.join(name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

fn ort_library_path() -> PathBuf {
    // `ORT_DYLIB_PATH` is the `ort` crate's conventional variable; the `VLENY_` override wins.
    // A direct library path takes precedence over search directories.
    if let Some(p) = first_env_path(&["VLENY_ORT_DYLIB_PATH", "ORT_DYLIB_PATH"]) {
        return p;
    }
    let name = ort_library_name();
    if let Some(p) = ort_library_in_search_paths(name) {
        return p;
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let beside_exe = dir.join(name);
            if beside_exe.is_file() {
                return beside_exe;
            }
        }
    }
    PathBuf::from(name)
}

/// Resolve the ONNX Runtime library path using the same lookup order as session creation:
/// `VLENY_ORT_DYLIB_PATH` / `ORT_DYLIB_PATH`, then `VLENY_ORT_DYLIB_SEARCH_PATH`, then the
/// executable's directory, then the system search order (bare library name).
pub fn resolve_ort_library_path() -> PathBuf {
    ort_library_path()
}

/// Load and initialize the ONNX Runtime environment once, reporting any failure. Used by
/// diagnostics (`dlengine doctor`) to verify the library resolves and loads without creating
/// any session.
pub fn probe_ort_environment() -> Result<(), String> {
    environment().map(|_| ())
}

fn environment() -> Result<Environment, String> {
    static ENV: Mutex<Option<Environment>> = Mutex::new(None);
    let mut env = ENV.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(existing) = env.as_ref() {
        return Ok(existing.clone());
    }
    // PATH must already be prepared by the caller before any threads are spawned
    // (`std::env::set_var` is not thread-safe); see `prepare_cuda_environment`.
    let lib = ort_library_path();
    // Load ONNX Runtime from the resolved library path before building any other `ort` value:
    // `GlobalThreadPoolOptions::default()` (and other builders) touch the global `ort::api()`,
    // which would otherwise lazily load the bare library name and ignore `VLENY_ORT_DYLIB_PATH`.
    let builder = ort::init_from(&lib)
        .map_err(|e| format!("Failed to load ONNX Runtime from `{}`: {e}", lib.display()))?
        .with_name("dlengine")
        .with_telemetry(false);
    // One shared global intra-op thread pool sized to the machine, so multiple CPU sessions
    // (model replicas) do not each spawn a full set of threads. Sessions created with
    // `with_independent_thread_pool` (CUDA sessions) ignore it.
    let pool = GlobalThreadPoolOptions::default()
        .with_intra_threads(cpu_thread_count())
        .and_then(|p| p.with_spin_control(false))
        .map_err(|e| format!("Failed to configure the ONNX Runtime thread pool: {e}"))?;
    let built = builder
        .with_global_thread_pool(pool)
        .build()
        .map_err(|e| format!("Failed to create the ONNX Runtime environment: {e}"))?;
    *env = Some(built.clone());
    Ok(built)
}

fn cpu_thread_count() -> usize {
    std::env::var("VLENY_CPU_THREADS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|v| *v > 0)
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(4, std::num::NonZero::get))
}

fn configure_builder(env: &Environment, independent_pool: bool, static_shapes: bool) -> Result<SessionBuilder, String> {
    let mut builder = Session::builder(env)
        .map_err(|e| format!("Failed to create session builder: {e}"))?;
    builder = builder
        .with_optimization_level(GraphOptimizationLevel::All)
        .map_err(|e| format!("Failed to set optimization level: {e}"))?
        .with_inter_threads(1)
        .map_err(|e| format!("Failed to set inter-op thread count: {e}"))?
        // Memory pattern reuse avoids per-run activation allocations, but it only applies to
        // fixed shapes; graphs with dynamic dimensions must not reuse a pattern across
        // differently shaped runs.
        .with_memory_pattern(static_shapes)
        .map_err(|e| format!("Failed to set memory pattern: {e}"))?;
    if independent_pool {
        // CUDA kernels do not use the CPU thread pool; keep a minimal private pool so this
        // session never competes for the shared CPU pool.
        builder = builder
            .with_independent_thread_pool()
            .map_err(|e| format!("Failed to use an independent thread pool: {e}"))?
            .with_intra_threads(1)
            .map_err(|e| format!("Failed to set intra-op thread count: {e}"))?;
    }
    Ok(builder)
}

#[cfg(feature = "openvino")]
fn openvino_plugin_library_name() -> &'static str {
    if cfg!(windows) {
        "onnxruntime_providers_openvino_plugin.dll"
    } else if cfg!(target_os = "macos") {
        "libonnxruntime_providers_openvino_plugin.dylib"
    } else {
        "libonnxruntime_providers_openvino_plugin.so"
    }
}

/// Resolve the OpenVINO EP plugin library: `VLENY_OPENVINO_HOME` / `OPENVINO_HOME` (directory, or
/// a direct plugin path), then the executable's directory. The plugin and the OpenVINO runtime
/// files it loads must be placed together; on Windows the SxS manifest
/// (`openvino_runtime.manifest`) must be beside them too.
#[cfg(feature = "openvino")]
fn openvino_plugin_path() -> Result<PathBuf, String> {
    let name = openvino_plugin_library_name();
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(root) = first_env_path(OPENVINO_HOME_VARS) {
        if root.file_name().is_some_and(|n| n == std::ffi::OsStr::new(name)) {
            candidates.push(root.clone());
        }
        candidates.push(root.join(name));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join(name));
        }
    }
    let Some(plugin) = candidates.into_iter().find(|p| p.is_file()) else {
        return Err(format!(
            "OpenVINO EP plugin `{name}` not found in VLENY_OPENVINO_HOME/OPENVINO_HOME or beside dlengine"
        ));
    };
    // ONNX Runtime loads the plugin by path; pass an absolute path so the location does not
    // depend on the process working directory or the ONNX Runtime library directory.
    let plugin = if plugin.is_absolute() {
        plugin
    } else {
        std::env::current_dir()
            .map_err(|e| format!("cannot resolve OpenVINO EP plugin path `{}`: {e}", plugin.display()))?
            .join(plugin)
    };
    #[cfg(windows)]
    {
        let manifest = plugin.with_file_name("openvino_runtime.manifest");
        if !manifest.is_file() {
            return Err(format!(
                "OpenVINO runtime manifest `{}` is missing; keep the OpenVINO runtime files beside the plugin",
                manifest.display()
            ));
        }
    }
    Ok(plugin)
}

/// Register the OpenVINO EP plugin on the shared environment once per process. Registration
/// failures are cached too: retrying a failed plugin load cannot succeed, and ORT rejects
/// registering the same library twice.
#[cfg(feature = "openvino")]
fn register_openvino_plugin(env: &Environment, plugin: &Path) -> Result<(), String> {
    static REGISTERED: Mutex<Option<Result<(), String>>> = Mutex::new(None);
    let mut guard = REGISTERED.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(result) = guard.as_ref() {
        return result.clone();
    }
    let result = env
        .register_ep_library(OPENVINO_PLUGIN_NAME, plugin)
        .map_err(|e| format!("failed to register OpenVINO EP plugin `{}`: {e}", plugin.display()));
    *guard = Some(result.clone());
    result
}

/// Find the OpenVINO physical CPU device exposed by the registered plugin. Non-Intel CPUs report
/// no matching device because the plugin only claims Intel hardware.
#[cfg(feature = "openvino")]
fn openvino_cpu_device(env: &Environment) -> Result<ort::device::Device<'_>, String> {
    env.devices()
        .filter(|d| matches!(d.ep(), Ok(name) if name == OPENVINO_EP_NAME))
        .find(|d| d.hardware_device().ty() == DeviceType::CPU)
        .ok_or_else(|| "no OpenVINO CPU device is available (an Intel CPU is required)".to_string())
}

/// The default ONNX Runtime CPU EP device, pinned explicitly with the `openvino` feature so
/// automatic EP selection cannot pick the registered OpenVINO plugin for plain CPU sessions.
#[cfg(feature = "openvino")]
fn default_cpu_device(env: &Environment) -> Result<ort::device::Device<'_>, String> {
    env.devices()
        .filter(|d| matches!(d.ep(), Ok(name) if name == "CPUExecutionProvider"))
        .find(|d| d.hardware_device().ty() == DeviceType::CPU)
        .ok_or_else(|| "ONNX Runtime did not report a default CPU execution provider device".to_string())
}

/// Build the OpenVINO plugin option value: the plugin reads a nested `device -> property` JSON
/// map. `INFERENCE_NUM_THREADS` bounds the OpenVINO CPU threads of this session (per replica,
/// independent of ORT's global thread pool).
#[cfg(feature = "openvino")]
fn openvino_load_config(threads: usize) -> String {
    serde_json::json!({ "CPU": { "INFERENCE_NUM_THREADS": threads.to_string() } }).to_string()
}

#[cfg(feature = "openvino")]
fn build_openvino_cpu_session(env: &Environment, path: &Path, static_shapes: bool) -> Result<Session, String> {
    let plugin = openvino_plugin_path()?;
    register_openvino_plugin(env, &plugin)?;
    let device = openvino_cpu_device(env)?;
    let threads = cpu_thread_count();
    let options = [(format!("{OPENVINO_EP_NAME}.load_config"), openvino_load_config(threads))];
    let started = std::time::Instant::now();
    let mut builder = configure_builder(env, false, static_shapes)?
        .with_config_entry(RECORD_EP_ASSIGNMENT_KEY, "1")
        .map_err(|e| format!("Failed to enable EP graph assignment tracking: {e}"))?
        .with_devices([device], Some(&options))
        .map_err(|e| format!("Failed to initialize OpenVINO execution provider: {e}"))?;
    let session = builder
        .commit_from_file(path)
        .map_err(|e| format!("Failed to load model on OpenVINO: {e}"))?;
    if !session_uses_openvino_ep(&session) {
        return Err("OpenVINO execution provider was not assigned any graph nodes".to_string());
    }
    let elapsed_ms = started.elapsed().as_millis() as u64;
    tracing::info!(
        openvino_threads = threads,
        elapsed_ms,
        "OpenVINO session created ({} threads, {} ms)",
        threads,
        elapsed_ms
    );
    Ok(session)
}

fn build_cpu_session(env: &Environment, path: &Path, static_shapes: bool) -> Result<Session, String> {
    #[cfg(feature = "openvino")]
    match build_openvino_cpu_session(env, path, static_shapes) {
        Ok(session) => return Ok(session),
        Err(e) => tracing::warn!(openvino_error = %e, "OpenVINO unavailable ({e}); falling back to CPU"),
    }
    build_default_cpu_session(env, path, static_shapes)
}

fn build_default_cpu_session(env: &Environment, path: &Path, static_shapes: bool) -> Result<Session, String> {
    let mut builder = configure_builder(env, false, static_shapes)?;
    #[cfg(feature = "openvino")]
    {
        // The OpenVINO plugin is registered on the shared environment; pin the default CPU EP
        // device explicitly so ORT's automatic EP selection cannot pick OpenVINO here.
        let device = default_cpu_device(env)?;
        builder = builder
            .with_devices([device], None)
            .map_err(|e| format!("Failed to select CPU execution provider: {e}"))?;
    }
    #[cfg(not(feature = "openvino"))]
    {
        // `ort` enables ORT's automatic EP selection by default; pin the policy to CPU explicitly
        // so the fallback session never picks another accelerator. A CPU-only session registers no
        // provider factory, leaving ORT to add the implicit CPU EP after applying this policy.
        builder = builder
            .with_auto_device(AutoDevicePolicy::PreferCPU)
            .map_err(|e| format!("Failed to select CPU execution provider: {e}"))?;
    }
    builder
        .commit_from_file(path)
        .map_err(|e| format!("Failed to load model on CPU: {e}"))
}

/// Register the OpenVINO EP plugin and confirm an OpenVINO CPU device is available without
/// creating a session. Used by `dlengine doctor`.
#[cfg(feature = "openvino")]
pub fn probe_openvino() -> Result<String, String> {
    let plugin = openvino_plugin_path()?;
    let env = environment()?;
    register_openvino_plugin(&env, &plugin)?;
    let device = openvino_cpu_device(&env)?;
    let vendor = device.hardware_device().vendor().unwrap_or("unknown");
    Ok(format!(
        "OpenVINO EP plugin `{}` registered; CPU device available ({vendor})",
        plugin.display()
    ))
}

fn apply_compute_stream(mut options: CUDA, stream: Option<*mut ()>) -> CUDA {
    if let Some(stream) = stream {
        // SAFETY: the stream is owned by the Backend's CudaPreprocessor, which outlives the
        // session built from this provider.
        options = unsafe { options.with_compute_stream(stream) };
    }
    options
}

fn cuda_provider(ordinal: usize, vram_limit: Option<u64>, stream: Option<*mut ()>) -> ort::ep::ExecutionProviderDispatch {
    let mut cuda = CUDA::default()
        .with_device_id(ordinal as i32)
        // Heuristic kernel search avoids the EXHAUSTIVE cuDNN autotune, which spikes memory
        // and conflicts when sessions are created on the same GPU from multiple threads.
        .with_conv_algorithm_search(ort::ep::cuda::ConvAlgorithmSearch::Heuristic)
        .with_conv_max_workspace(false)
        .with_arena_extend_strategy(ArenaExtendStrategy::SameAsRequested);
    if let Some(limit) = vram_limit {
        cuda = cuda.with_memory_limit(limit.min(usize::MAX as u64) as usize);
    }
    apply_compute_stream(cuda, stream).build().error_on_failure()
}

fn gpu_builder(env: &Environment, static_shapes: bool) -> Result<SessionBuilder, String> {
    let builder = configure_builder(env, true, static_shapes)?;
    builder
        .with_config_entry(RECORD_EP_ASSIGNMENT_KEY, "1")
        .map_err(|e| format!("Failed to enable EP graph assignment tracking: {e}"))
}

fn build_cuda_only_session(
    env: &Environment,
    path: &Path,
    ordinal: usize,
    vram_limit: Option<u64>,
    static_shapes: bool,
    stream: Option<*mut ()>,
) -> Result<Session, String> {
    let mut builder = gpu_builder(env, static_shapes)?
        .with_execution_providers([cuda_provider(ordinal, vram_limit, stream)])
        .map_err(|e| format!("Failed to initialize CUDA execution provider: {e}"))?;
    builder
        .commit_from_file(path)
        .map_err(|e| format!("Failed to load model on CUDA:{ordinal}: {e}"))
}

/// Build a GPU session with the TensorRT EP ahead of the CUDA EP. TensorRT handles the subgraphs
/// it can partition and leaves the rest to CUDA; CPU stays ORT's implicit last EP. When
/// `cache_dir` is set (static-shape graphs with the engine cache enabled), TensorRT reuses or
/// writes engine cache files there.
#[cfg(feature = "tensorrt")]
fn build_tensorrt_session(
    env: &Environment,
    path: &Path,
    ordinal: usize,
    vram_limit: Option<u64>,
    static_shapes: bool,
    cache_dir: Option<&Path>,
    stream: Option<*mut ()>,
) -> Result<Session, String> {
    let mut tensorrt = TensorRT::default().with_device_id(ordinal as i32);
    if let Some(dir) = cache_dir {
        tensorrt = tensorrt
            .with_engine_cache(true)
            .with_engine_cache_path(dir.to_string_lossy().into_owned());
    }
    if let Some(stream) = stream {
        // SAFETY: the stream is owned by the Backend's CudaPreprocessor, which outlives the
        // session built from this provider.
        tensorrt = unsafe { tensorrt.with_compute_stream(stream) };
    }
    let tensorrt = tensorrt.build().error_on_failure();
    let mut builder = gpu_builder(env, static_shapes)?
        .with_execution_providers([tensorrt, cuda_provider(ordinal, vram_limit, stream)])
        .map_err(|e| format!("Failed to initialize TensorRT/CUDA execution providers: {e}"))?;
    builder
        .commit_from_file(path)
        .map_err(|e| format!("Failed to load model on TensorRT/CUDA:{ordinal}: {e}"))
}

/// Model identity and cache directory for TensorRT engine cache diagnostics and management.
/// `dir` is `None` when the engine cache is disabled or the model digest is unusable; whether the
/// cache is actually used is decided at session creation (static-shape graphs only).
#[derive(Debug, Clone)]
pub struct TensorRtCacheInfo {
    pub model_id: String,
    pub sha256: String,
    pub precision: Precision,
    pub dir: Option<PathBuf>,
}

/// Build a TensorRT session with the engine cache enabled and report whether the cache was hit
/// or rebuilt, falling back to a plain CUDA session when TensorRT fails.
#[cfg(feature = "tensorrt")]
#[allow(clippy::too_many_arguments)]
fn build_tensorrt_cached_session(
    env: &Environment,
    path: &Path,
    ordinal: usize,
    vram_limit: Option<u64>,
    static_shapes: bool,
    cache: &TensorRtCacheInfo,
    dir: &Path,
    stream: Option<*mut ()>,
) -> Result<Session, String> {
    let _in_use = crate::tensorrt_cache::mark_in_use(dir);
    let started = std::time::Instant::now();
    if let Err(e) = std::fs::create_dir_all(dir) {
        tracing::warn!(
            model_id = %cache.model_id,
            sha256 = %cache.sha256,
            precision = cache.precision.as_str(),
            cache_dir = %dir.display(),
            error = %e,
            "cannot create TensorRT engine cache directory `{}` for model `{}` (sha256 {}, precision {}): \
             {e}; continuing without engine cache",
            dir.display(),
            cache.model_id,
            cache.sha256,
            cache.precision.as_str()
        );
        return match build_tensorrt_session(env, path, ordinal, vram_limit, static_shapes, None, stream) {
            Ok(session) => {
                let elapsed_ms = started.elapsed().as_millis() as u64;
                tracing::info!(
                    model_id = %cache.model_id,
                    sha256 = %cache.sha256,
                    precision = cache.precision.as_str(),
                    engine_cache = false,
                    elapsed_ms,
                    "TensorRT session created for model `{}` (sha256 {}, precision {}, no engine cache, {} ms)",
                    cache.model_id,
                    cache.sha256,
                    cache.precision.as_str(),
                    elapsed_ms
                );
                Ok(session)
            }
            Err(e) => {
                tracing::warn!(
                    tensorrt_error = %e,
                    "TensorRT unavailable ({e}); falling back to CUDA"
                );
                build_cuda_only_session(env, path, ordinal, vram_limit, static_shapes, stream)
            }
        };
    }
    let before = crate::tensorrt_cache::snapshot(dir);
    tracing::info!(
        model_id = %cache.model_id,
        sha256 = %cache.sha256,
        precision = cache.precision.as_str(),
        engine_cache = true,
        cache_dir = %dir.display(),
        "creating TensorRT session for model `{}` (sha256 {}, precision {}, engine cache `{}`)",
        cache.model_id,
        cache.sha256,
        cache.precision.as_str(),
        dir.display()
    );
    let result = build_tensorrt_session(env, path, ordinal, vram_limit, static_shapes, Some(dir), stream);
    let elapsed_ms = started.elapsed().as_millis() as u64;
    match result {
        Ok(session) => {
            let after = crate::tensorrt_cache::snapshot(dir);
            let outcome = crate::tensorrt_cache::classify(&before, &after);
            crate::tensorrt_cache::touch_dir_mtime(dir);
            tracing::info!(
                model_id = %cache.model_id,
                sha256 = %cache.sha256,
                precision = cache.precision.as_str(),
                engine_cache = true,
                cache_outcome = outcome.as_str(),
                cache_dir = %dir.display(),
                elapsed_ms,
                "TensorRT engine cache {} for model `{}` (sha256 {}, precision {}, engine cache `{}`, {} ms)",
                outcome.as_str(),
                cache.model_id,
                cache.sha256,
                cache.precision.as_str(),
                dir.display(),
                elapsed_ms
            );
            Ok(session)
        }
        Err(e) => {
            tracing::warn!(
                tensorrt_error = %e,
                "TensorRT unavailable ({e}); falling back to CUDA"
            );
            build_cuda_only_session(env, path, ordinal, vram_limit, static_shapes, stream)
        }
    }
}

fn build_cuda_session(
    env: &Environment,
    path: &Path,
    ordinal: usize,
    vram_limit: Option<u64>,
    static_shapes: bool,
    cache: Option<&TensorRtCacheInfo>,
    stream: Option<*mut ()>,
) -> Result<Session, String> {
    #[cfg(feature = "tensorrt")]
    {
        if let Some(cache) = cache {
            // Only static-shape graphs use the engine cache; dynamic-shape graphs keep the
            // current behavior (no cache, fall back to CUDA on failure).
            if let Some(dir) = cache.dir.as_deref().filter(|_| static_shapes) {
                return build_tensorrt_cached_session(env, path, ordinal, vram_limit, static_shapes, cache, dir, stream);
            }
            tracing::info!(
                model_id = %cache.model_id,
                sha256 = %cache.sha256,
                precision = cache.precision.as_str(),
                engine_cache = false,
                "creating TensorRT session for model `{}` (sha256 {}, precision {}, no engine cache)",
                cache.model_id,
                cache.sha256,
                cache.precision.as_str()
            );
            let started = std::time::Instant::now();
            match build_tensorrt_session(env, path, ordinal, vram_limit, static_shapes, None, stream) {
                Ok(session) => {
                    let elapsed_ms = started.elapsed().as_millis() as u64;
                    tracing::info!(
                        model_id = %cache.model_id,
                        sha256 = %cache.sha256,
                        precision = cache.precision.as_str(),
                        engine_cache = false,
                        elapsed_ms,
                        "TensorRT session created for model `{}` (sha256 {}, precision {}, no engine cache, {} ms)",
                        cache.model_id,
                        cache.sha256,
                        cache.precision.as_str(),
                        elapsed_ms
                    );
                    return Ok(session);
                }
                Err(e) => tracing::warn!(
                    tensorrt_error = %e,
                    "TensorRT unavailable ({e}); falling back to CUDA"
                ),
            }
        } else {
            match build_tensorrt_session(env, path, ordinal, vram_limit, static_shapes, None, stream) {
                Ok(session) => return Ok(session),
                Err(e) => tracing::warn!(
                    tensorrt_error = %e,
                    "TensorRT unavailable ({e}); falling back to CUDA"
                ),
            }
        }
    }
    let _ = cache;
    build_cuda_only_session(env, path, ordinal, vram_limit, static_shapes, stream)
}

/// True when `name` is a GPU execution provider this build can assign graph nodes to.
fn is_gpu_ep_name(name: &str) -> bool {
    #[cfg(feature = "tensorrt")]
    {
        name == CUDA_EP_NAME || name == TENSORRT_EP_NAME
    }
    #[cfg(not(feature = "tensorrt"))]
    {
        name == CUDA_EP_NAME
    }
}

fn unverified_gpu_ep_warning(reason: &str) -> String {
    #[cfg(feature = "tensorrt")]
    {
        format!("could not verify TensorRT/CUDA EP graph assignment ({reason}); assuming GPU")
    }
    #[cfg(not(feature = "tensorrt"))]
    {
        format!("could not verify CUDA EP graph assignment ({reason}); assuming CUDA")
    }
}

fn missing_gpu_ep_message() -> &'static str {
    #[cfg(feature = "tensorrt")]
    {
        "neither TensorRT nor CUDA execution provider was assigned any graph nodes"
    }
    #[cfg(not(feature = "tensorrt"))]
    {
        "CUDA execution provider was not assigned any graph nodes"
    }
}

/// Check whether the committed session actually assigned any graph nodes to an execution
/// provider accepted by `uses_ep`.
///
/// Session creation can succeed while the graph is fully placed on another EP (for example when
/// a provider is registered but rejects every node). Reporting that session as using the provider
/// would be misleading, so callers treat `false` as a provider failure and fall back. When the
/// graph assignment API is unavailable or reports no subgraphs, the provider is assumed to be in
/// use and `unverified_warning` is logged.
fn session_uses_ep(
    session: &Session,
    uses_ep: impl Fn(&str) -> bool,
    unverified_warning: impl Fn(&str) -> String,
) -> bool {
    use ort::AsPointer;
    use std::ffi::CStr;

    let api = ort::api();
    let mut subgraphs: *const *const ort::sys::OrtEpAssignedSubgraph = std::ptr::null();
    let mut num_subgraphs: usize = 0;
    // SAFETY: `session` is a live initialized session, `subgraphs`/`num_subgraphs` are valid
    // out-pointers, and the returned array is owned by the session and only read here.
    let status = unsafe {
        (api.Session_GetEpGraphAssignmentInfo)(
            session.ptr(),
            &mut subgraphs,
            &mut num_subgraphs,
        )
    };
    // SAFETY: `status` is an OrtStatusPtr returned by ORT; result_from_status takes ownership.
    if let Err(e) = unsafe { ort::Error::result_from_status(status) } {
        // Older runtimes or builds without assignment tracking cannot answer; session creation
        // already succeeded with the provider registered, so assume it is in use.
        tracing::warn!(reason = %e, "{}", unverified_warning(&e.to_string()));
        return true;
    }
    if subgraphs.is_null() || num_subgraphs == 0 {
        tracing::warn!(reason = "no subgraph info", "{}", unverified_warning("no subgraph info"));
        return true;
    }
    // SAFETY: ORT guarantees `subgraphs` points to `num_subgraphs` valid pointers owned by the
    // session for the lifetime of the session.
    let slices = unsafe { std::slice::from_raw_parts(subgraphs, num_subgraphs) };
    for &subgraph in slices {
        if subgraph.is_null() {
            continue;
        }
        let mut ep_name: *const std::ffi::c_char = std::ptr::null();
        // SAFETY: `subgraph` is a valid subgraph pointer; `ep_name` is a valid out-pointer.
        let status = unsafe { (api.EpAssignedSubgraph_GetEpName)(subgraph, &mut ep_name) };
        // SAFETY: `status` is an OrtStatusPtr returned by ORT.
        if unsafe { ort::Error::result_from_status(status) }.is_err() {
            continue;
        }
        if ep_name.is_null() {
            continue;
        }
        // SAFETY: `ep_name` is a NUL-terminated string owned by the session's subgraph.
        let name = unsafe { CStr::from_ptr(ep_name) }.to_string_lossy();
        if uses_ep(&name) {
            return true;
        }
    }
    false
}

/// Check whether the committed session assigned any graph nodes to a GPU EP
/// (`CUDAExecutionProvider`, or `TensorrtExecutionProvider` when built with the `tensorrt`
/// feature).
fn session_uses_gpu_ep(session: &Session) -> bool {
    session_uses_ep(session, is_gpu_ep_name, unverified_gpu_ep_warning)
}

/// Check whether the committed session assigned any graph nodes to `OpenVINOExecutionProvider`.
#[cfg(feature = "openvino")]
fn session_uses_openvino_ep(session: &Session) -> bool {
    session_uses_ep(session, |name| name == OPENVINO_EP_NAME, |reason| {
        format!("could not verify OpenVINO EP graph assignment ({reason}); assuming OpenVINO")
    })
}

/// Information about one CUDA device queried through the driver API.
#[derive(Debug, Clone)]
pub struct CudaDeviceInfo {
    pub ordinal: usize,
    pub name: String,
    pub total_bytes: u64,
    pub free_bytes: Option<u64>,
}

#[cfg(windows)]
pub(crate) mod cuda_driver {
    use super::CudaDeviceInfo;
    use std::collections::HashMap;
    use std::ffi::{c_char, c_void, CStr, OsStr};
    use std::os::windows::ffi::OsStrExt;
    use std::sync::{Mutex, OnceLock};
    use windows_sys::Win32::Foundation::FreeLibrary;
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};

    type CuInit = unsafe extern "system" fn(u32) -> i32;
    type CuDeviceGet = unsafe extern "system" fn(*mut i32, i32) -> i32;
    type CuDeviceGetCount = unsafe extern "system" fn(*mut i32) -> i32;
    type CuDeviceGetName = unsafe extern "system" fn(*mut c_char, i32, i32) -> i32;
    type CuDeviceTotalMem = unsafe extern "system" fn(*mut usize, i32) -> i32;
    type CuMemGetInfo = unsafe extern "system" fn(*mut usize, *mut usize) -> i32;
    type CuDevicePrimaryCtxRetain = unsafe extern "system" fn(*mut *mut c_void, i32) -> i32;
    type CuDevicePrimaryCtxRelease = unsafe extern "system" fn(i32) -> i32;
    type CuCtxPushCurrent = unsafe extern "system" fn(*mut c_void) -> i32;
    type CuCtxPopCurrent = unsafe extern "system" fn(*mut *mut c_void) -> i32;
    type CuCtxSetCurrent = unsafe extern "system" fn(*mut c_void) -> i32;
    type CuCtxGetCurrent = unsafe extern "system" fn(*mut *mut c_void) -> i32;
    type CuCtxSynchronize = unsafe extern "system" fn() -> i32;
    type CuModuleLoadData = unsafe extern "system" fn(*mut *mut c_void, *const c_void) -> i32;
    type CuModuleGetFunction = unsafe extern "system" fn(*mut *mut c_void, *mut c_void, *const c_char) -> i32;
    type CuModuleUnload = unsafe extern "system" fn(*mut c_void) -> i32;
    type CuLaunchKernel = unsafe extern "system" fn(
        *mut c_void,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        *mut c_void,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> i32;
    type CuStreamCreate = unsafe extern "system" fn(*mut *mut c_void, u32) -> i32;
    type CuStreamDestroy = unsafe extern "system" fn(*mut c_void) -> i32;
    type CuStreamSynchronize = unsafe extern "system" fn(*mut c_void) -> i32;
    type CuMemAlloc = unsafe extern "system" fn(*mut u64, usize) -> i32;
    type CuMemFree = unsafe extern "system" fn(u64) -> i32;
    type CuMemcpyHtoDAsync = unsafe extern "system" fn(u64, *const c_void, usize, *mut c_void) -> i32;
    #[cfg(test)]
    type CuMemcpyDtoH = unsafe extern "system" fn(*mut c_void, u64, usize) -> i32;

    struct CudaDriver {
        cu_init: CuInit,
        cu_device_get: CuDeviceGet,
        cu_device_get_count: Option<CuDeviceGetCount>,
        cu_device_get_name: CuDeviceGetName,
        cu_device_total_mem: CuDeviceTotalMem,
        cu_mem_get_info: Option<CuMemGetInfo>,
        cu_primary_ctx_retain: Option<CuDevicePrimaryCtxRetain>,
        cu_primary_ctx_release: Option<CuDevicePrimaryCtxRelease>,
        cu_ctx_push_current: Option<CuCtxPushCurrent>,
        cu_ctx_pop_current: Option<CuCtxPopCurrent>,
        cu_ctx_set_current: Option<CuCtxSetCurrent>,
        cu_ctx_get_current: Option<CuCtxGetCurrent>,
        cu_ctx_synchronize: Option<CuCtxSynchronize>,
        cu_module_load_data: Option<CuModuleLoadData>,
        cu_module_get_function: Option<CuModuleGetFunction>,
        cu_module_unload: Option<CuModuleUnload>,
        cu_launch_kernel: Option<CuLaunchKernel>,
        cu_stream_create: Option<CuStreamCreate>,
        cu_stream_destroy: Option<CuStreamDestroy>,
        cu_stream_synchronize: Option<CuStreamSynchronize>,
        cu_mem_alloc: Option<CuMemAlloc>,
        cu_mem_free: Option<CuMemFree>,
        cu_memcpy_htod_async: Option<CuMemcpyHtoDAsync>,
        #[cfg(test)]
        cu_memcpy_dtoh: Option<CuMemcpyDtoH>,
    }

    static DRIVER: OnceLock<Option<CudaDriver>> = OnceLock::new();

    /// A retained primary-context handle kept for the process lifetime.
    // SAFETY: the handle is only passed by value to `cuCtxSetCurrent`; it is never dereferenced
    // or freed from Rust, and the driver reference keeps it valid after `cuDevicePrimaryCtxRetain`.
    struct PrimaryCtx(*mut c_void);
    unsafe impl Send for PrimaryCtx {}
    unsafe impl Sync for PrimaryCtx {}

    // SAFETY: `T` is always one of the CUDA driver function pointer types above; the symbol is
    // resolved from the loaded NVIDIA driver library.
    unsafe fn symbol<T: Copy>(handle: *mut c_void, name: &[u8]) -> Option<T> {
        let proc = GetProcAddress(handle, name.as_ptr())?;
        let addr = proc as usize;
        Some(std::mem::transmute_copy(&addr))
    }

    fn driver() -> Option<&'static CudaDriver> {
        DRIVER
            .get_or_init(|| {
                let wide: Vec<u16> = OsStr::new("nvcuda.dll")
                    .encode_wide()
                    .chain(std::iter::once(0))
                    .collect();
                let handle = unsafe { LoadLibraryW(wide.as_ptr()) };
                if handle.is_null() {
                    return None;
                }
                // SAFETY: all symbolic lookups use NUL-terminated ASCII names and the matching
                // function pointer types; the `_v2` entry points are the 64-bit ABI variants.
                let loaded = unsafe {
                    let cu_init: Option<CuInit> = symbol(handle, b"cuInit\0");
                    let cu_device_get: Option<CuDeviceGet> = symbol(handle, b"cuDeviceGet\0");
                    let cu_device_get_count: Option<CuDeviceGetCount> = symbol(handle, b"cuDeviceGetCount\0");
                    let cu_device_get_name: Option<CuDeviceGetName> = symbol(handle, b"cuDeviceGetName\0");
                    let cu_device_total_mem: Option<CuDeviceTotalMem> =
                        symbol(handle, b"cuDeviceTotalMem_v2\0").or_else(|| symbol(handle, b"cuDeviceTotalMem\0"));
                    let cu_mem_get_info: Option<CuMemGetInfo> = symbol(handle, b"cuMemGetInfo_v2\0")
                        .or_else(|| symbol(handle, b"cuMemGetInfo\0"));
                    let cu_primary_ctx_retain: Option<CuDevicePrimaryCtxRetain> =
                        symbol(handle, b"cuDevicePrimaryCtxRetain\0");
                    let cu_primary_ctx_release: Option<CuDevicePrimaryCtxRelease> =
                        symbol(handle, b"cuDevicePrimaryCtxRelease_v2\0")
                            .or_else(|| symbol(handle, b"cuDevicePrimaryCtxRelease\0"));
                    let cu_ctx_push_current: Option<CuCtxPushCurrent> = symbol(handle, b"cuCtxPushCurrent_v2\0")
                        .or_else(|| symbol(handle, b"cuCtxPushCurrent\0"));
                    let cu_ctx_pop_current: Option<CuCtxPopCurrent> = symbol(handle, b"cuCtxPopCurrent_v2\0")
                        .or_else(|| symbol(handle, b"cuCtxPopCurrent\0"));
                    let cu_ctx_set_current: Option<CuCtxSetCurrent> = symbol(handle, b"cuCtxSetCurrent\0");
                    let cu_ctx_get_current: Option<CuCtxGetCurrent> = symbol(handle, b"cuCtxGetCurrent\0");
                    let cu_ctx_synchronize: Option<CuCtxSynchronize> = symbol(handle, b"cuCtxSynchronize\0");
                    let cu_module_load_data: Option<CuModuleLoadData> = symbol(handle, b"cuModuleLoadData\0");
                    let cu_module_get_function: Option<CuModuleGetFunction> = symbol(handle, b"cuModuleGetFunction\0");
                    let cu_module_unload: Option<CuModuleUnload> = symbol(handle, b"cuModuleUnload\0");
                    let cu_launch_kernel: Option<CuLaunchKernel> = symbol(handle, b"cuLaunchKernel\0");
                    let cu_stream_create: Option<CuStreamCreate> = symbol(handle, b"cuStreamCreate\0");
                    let cu_stream_destroy: Option<CuStreamDestroy> = symbol(handle, b"cuStreamDestroy_v2\0")
                        .or_else(|| symbol(handle, b"cuStreamDestroy\0"));
                    let cu_stream_synchronize: Option<CuStreamSynchronize> = symbol(handle, b"cuStreamSynchronize\0");
                    let cu_mem_alloc: Option<CuMemAlloc> = symbol(handle, b"cuMemAlloc_v2\0")
                        .or_else(|| symbol(handle, b"cuMemAlloc\0"));
                    let cu_mem_free: Option<CuMemFree> = symbol(handle, b"cuMemFree_v2\0")
                        .or_else(|| symbol(handle, b"cuMemFree\0"));
                    let cu_memcpy_htod_async: Option<CuMemcpyHtoDAsync> = symbol(handle, b"cuMemcpyHtoDAsync_v2\0")
                        .or_else(|| symbol(handle, b"cuMemcpyHtoDAsync\0"));
                    #[cfg(test)]
                    let cu_memcpy_dtoh: Option<CuMemcpyDtoH> = symbol(handle, b"cuMemcpyDtoH_v2\0")
                        .or_else(|| symbol(handle, b"cuMemcpyDtoH\0"));
                    match (cu_init, cu_device_get, cu_device_get_name, cu_device_total_mem) {
                        (Some(cu_init), Some(cu_device_get), Some(cu_device_get_name), Some(cu_device_total_mem)) => {
                            Some(CudaDriver {
                                cu_init,
                                cu_device_get,
                                cu_device_get_count,
                                cu_device_get_name,
                                cu_device_total_mem,
                                cu_mem_get_info,
                                cu_primary_ctx_retain,
                                cu_primary_ctx_release,
                                cu_ctx_push_current,
                                cu_ctx_pop_current,
                                cu_ctx_set_current,
                                cu_ctx_get_current,
                                cu_ctx_synchronize,
                                cu_module_load_data,
                                cu_module_get_function,
                                cu_module_unload,
                                cu_launch_kernel,
                                cu_stream_create,
                                cu_stream_destroy,
                                cu_stream_synchronize,
                                cu_mem_alloc,
                                cu_mem_free,
                                cu_memcpy_htod_async,
                                #[cfg(test)]
                                cu_memcpy_dtoh,
                            })
                        }
                        _ => None,
                    }
                };
                if loaded.is_none() {
                    // The driver may be absent or too old; do not keep a dangling module reference.
                    unsafe { FreeLibrary(handle) };
                }
                loaded
            })
            .as_ref()
    }

    /// Query a CUDA device's name, total memory and (when the driver API allows it) free
    /// memory through the device's primary context, which ONNX Runtime also uses.
    pub fn query(ordinal: usize) -> Option<CudaDeviceInfo> {
        let driver = driver()?;
        if ordinal > i32::MAX as usize {
            return None;
        }
        // SAFETY: driver function pointers are valid and called with CUDA driver API signatures.
        unsafe {
            if (driver.cu_init)(0) != 0 {
                return None;
            }
            let mut dev: i32 = 0;
            if (driver.cu_device_get)(&mut dev, ordinal as i32) != 0 {
                return None;
            }
            let mut name_buf = [0 as c_char; 256];
            let name = if (driver.cu_device_get_name)(name_buf.as_mut_ptr(), name_buf.len() as i32, dev) == 0 {
                CStr::from_ptr(name_buf.as_ptr()).to_string_lossy().into_owned()
            } else {
                String::new()
            };
            let mut total: usize = 0;
            let total_bytes = if (driver.cu_device_total_mem)(&mut total, dev) == 0 {
                total as u64
            } else {
                0
            };
            let free_bytes = query_free_bytes(driver, dev, total_bytes);
            Some(CudaDeviceInfo { ordinal, name, total_bytes, free_bytes })
        }
    }

    unsafe fn query_free_bytes(driver: &CudaDriver, dev: i32, total_bytes: u64) -> Option<u64> {
        let mem_get_info = driver.cu_mem_get_info?;
        let retain = driver.cu_primary_ctx_retain?;
        let release = driver.cu_primary_ctx_release?;
        let push = driver.cu_ctx_push_current?;
        let pop = driver.cu_ctx_pop_current?;
        // cuMemGetInfo requires a current context; retain the primary context ORT uses,
        // push it for the query, then pop and release our reference.
        let mut ctx: *mut c_void = std::ptr::null_mut();
        if retain(&mut ctx, dev) != 0 || ctx.is_null() {
            return None;
        }
        if push(ctx) != 0 {
            release(dev);
            return None;
        }
        let mut free: usize = 0;
        let mut total: usize = 0;
        let status = mem_get_info(&mut free, &mut total);
        let mut popped: *mut c_void = std::ptr::null_mut();
        let _ = pop(&mut popped);
        release(dev);
        if status != 0 {
            return None;
        }
        // WDDM reports a process budget rather than physical free memory; never exceed the
        // device total.
        let free = free as u64;
        let total = (total as u64).max(total_bytes);
        Some(if total > 0 { free.min(total) } else { free })
    }

    pub fn device_count() -> Option<usize> {
        let driver = driver()?;
        let get_count = driver.cu_device_get_count?;
        // SAFETY: driver function pointer called with the CUDA driver API signature.
        unsafe {
            if (driver.cu_init)(0) != 0 {
                return None;
            }
            let mut count: i32 = 0;
            if get_count(&mut count) != 0 || count < 0 {
                return None;
            }
            Some(count as usize)
        }
    }

    /// Wait for queued work on the device to finish so freed memory is returned before the
    /// next placement decision.
    pub fn synchronize(ordinal: usize) {
        let Some(driver) = driver() else { return };
        let (Some(retain), Some(push), Some(pop), Some(release), Some(sync)) = (
            driver.cu_primary_ctx_retain,
            driver.cu_ctx_push_current,
            driver.cu_ctx_pop_current,
            driver.cu_primary_ctx_release,
            driver.cu_ctx_synchronize,
        ) else {
            return;
        };
        if ordinal > i32::MAX as usize {
            return;
        }
        // SAFETY: driver function pointers are valid and called with CUDA driver API signatures.
        unsafe {
            let mut dev: i32 = 0;
            if (driver.cu_device_get)(&mut dev, ordinal as i32) != 0 {
                return;
            }
            let mut ctx: *mut c_void = std::ptr::null_mut();
            if retain(&mut ctx, dev) != 0 || ctx.is_null() {
                return;
            }
            if push(ctx) == 0 {
                let _ = sync();
                let mut popped: *mut c_void = std::ptr::null_mut();
                let _ = pop(&mut popped);
            }
            release(dev);
        }
    }

    /// True when the calling thread's current CUDA context is `ctx`. Returns `None` when the
    /// driver or `cuCtxGetCurrent` is unavailable.
    #[cfg(windows)]
    pub fn current_context_matches(ctx: *mut c_void) -> Option<bool> {
        if ctx.is_null() {
            return Some(false);
        }
        let driver = driver()?;
        let get_current = driver.cu_ctx_get_current?;
        let mut current: *mut c_void = std::ptr::null_mut();
        // SAFETY: driver function pointer is valid and called with the CUDA driver API signature.
        let status = unsafe { get_current(&mut current) };
        Some(status == 0 && current == ctx)
    }

    /// Primary context previously retained for `ordinal`, if any.
    #[cfg(windows)]
    pub fn primary_context(ordinal: usize) -> Option<*mut c_void> {
        let contexts = primary_contexts();
        let guard = contexts.lock().ok()?;
        guard.get(&ordinal).map(|&PrimaryCtx(ctx)| ctx)
    }

    fn primary_contexts() -> &'static Mutex<HashMap<usize, PrimaryCtx>> {
        // Retain each device's primary context once for the process lifetime; releasing it
        // would reset a context shared with ONNX Runtime.
        static PRIMARY_CONTEXTS: OnceLock<Mutex<HashMap<usize, PrimaryCtx>>> = OnceLock::new();
        PRIMARY_CONTEXTS.get_or_init(|| Mutex::new(HashMap::new()))
    }

    /// Make the device's primary context current on the calling thread. Sessions for several
    /// GPUs may be run from the same blocking thread; ONNX Runtime's CUDA EP caches per-thread
    /// state and expects the thread's current device to match the session's device.
    ///
    /// On success returns `Ok(())`; on failure returns the CUDA driver error code that failed
    /// (or `-1` when the driver or a required symbol is unavailable), so the caller can log it.
    #[cfg(windows)]
    pub fn try_set_current_device(ordinal: usize) -> Result<(), i32> {
        let Some(driver) = driver() else { return Err(-1) };
        let (Some(retain), Some(set_current)) = (driver.cu_primary_ctx_retain, driver.cu_ctx_set_current) else {
            return Err(-1);
        };
        if ordinal > i32::MAX as usize {
            return Err(-1);
        }
        // SAFETY: driver function pointers are valid and called with CUDA driver API signatures.
        unsafe {
            // `cuInit` is idempotent after the first successful call; calling it here lets the
            // preprocessor initialize its module before any ORT session has touched the driver.
            let _ = (driver.cu_init)(0);
            let mut dev: i32 = 0;
            let status = (driver.cu_device_get)(&mut dev, ordinal as i32);
            if status != 0 {
                return Err(status);
            }
            let mut guard = primary_contexts().lock().map_err(|_| -1)?;
            let ctx = match guard.get(&ordinal) {
                Some(&PrimaryCtx(ctx)) => ctx,
                None => {
                    let mut ctx: *mut c_void = std::ptr::null_mut();
                    let status = retain(&mut ctx, dev);
                    if status != 0 || ctx.is_null() {
                        return Err(if status != 0 { status } else { -1 });
                    }
                    guard.insert(ordinal, PrimaryCtx(ctx));
                    ctx
                }
            };
            if let Some(get_current) = driver.cu_ctx_get_current {
                let mut current: *mut c_void = std::ptr::null_mut();
                if get_current(&mut current) == 0 && current == ctx {
                    return Ok(());
                }
            }
            let status = set_current(ctx);
            if status != 0 {
                return Err(status);
            }
            Ok(())
        }
    }

    pub fn set_current_device(ordinal: usize) -> bool {
        try_set_current_device(ordinal).is_ok()
    }

    fn required_preprocess_driver() -> Result<&'static CudaDriver, String> {
        let driver = driver().ok_or_else(|| "CUDA driver is not available".to_string())?;
        if driver.cu_module_load_data.is_none()
            || driver.cu_module_get_function.is_none()
            || driver.cu_module_unload.is_none()
            || driver.cu_launch_kernel.is_none()
            || driver.cu_stream_create.is_none()
            || driver.cu_stream_destroy.is_none()
            || driver.cu_stream_synchronize.is_none()
            || driver.cu_mem_alloc.is_none()
            || driver.cu_mem_free.is_none()
            || driver.cu_memcpy_htod_async.is_none()
        {
            return Err("CUDA driver does not expose the preprocessing symbols".to_string());
        }
        Ok(driver)
    }

    /// A CUDA module loaded from embedded PTX into `ordinal`'s primary context.
    pub(crate) struct Module {
        handle: *mut c_void,
        ordinal: usize,
    }

    // SAFETY: the module handle is only used from the owning Backend (behind its mutex), and
    // accessors make the device context current before touching it.
    unsafe impl Send for Module {}

    impl Module {
        pub(crate) fn load(ordinal: usize, image: &'static [u8]) -> Result<Self, String> {
            let driver = required_preprocess_driver()?;
            try_set_current_device(ordinal).map_err(|code| format!("cuDevicePrimaryCtx/set current failed (driver error {code})"))?;
            debug_assert!(image.last() == Some(&0));
            let mut handle: *mut c_void = std::ptr::null_mut();
            // SAFETY: `image` is NUL-terminated for the process lifetime and the out-pointer is valid.
            let status = unsafe { (driver.cu_module_load_data.unwrap())(&mut handle, image.as_ptr().cast()) };
            if status != 0 || handle.is_null() {
                return Err(format!("cuModuleLoadData failed (driver error {status})"));
            }
            Ok(Self { handle, ordinal })
        }

        pub(crate) fn function(&self, name: &[u8]) -> Result<Function, String> {
            let driver = required_preprocess_driver()?;
            debug_assert!(name.last() == Some(&0));
            let mut handle: *mut c_void = std::ptr::null_mut();
            // SAFETY: module handle is live, `name` is NUL-terminated, out-pointer is valid.
            let status = unsafe { (driver.cu_module_get_function.unwrap())(&mut handle, self.handle, name.as_ptr().cast()) };
            if status != 0 || handle.is_null() {
                return Err(format!("cuModuleGetFunction failed (driver error {status})"));
            }
            Ok(Function(handle))
        }
    }

    impl Drop for Module {
        fn drop(&mut self) {
            if let Ok(driver) = required_preprocess_driver() {
                let _ = try_set_current_device(self.ordinal);
                // SAFETY: module handle was returned by cuModuleLoadData and is unloaded once.
                unsafe {
                    let _ = (driver.cu_module_unload.unwrap())(self.handle);
                }
            }
        }
    }

    /// A kernel function loaded from a [`Module`].
    #[derive(Clone, Copy)]
    pub(crate) struct Function(*mut c_void);

    // SAFETY: function handles are only invoked while the owning Backend is locked.
    unsafe impl Send for Function {}

    /// A non-blocking CUDA stream shared with the ORT CUDA/TensorRT execution providers.
    pub(crate) struct Stream {
        handle: *mut c_void,
        ordinal: usize,
    }

    // SAFETY: stream handle is only used while the owning Backend is locked.
    unsafe impl Send for Stream {}

    impl Stream {
        pub(crate) fn create(ordinal: usize) -> Result<Self, String> {
            let driver = required_preprocess_driver()?;
            try_set_current_device(ordinal).map_err(|code| format!("cuDevicePrimaryCtx/set current failed (driver error {code})"))?;
            let mut handle: *mut c_void = std::ptr::null_mut();
            // CU_STREAM_NON_BLOCKING = 1.
            let status = unsafe { (driver.cu_stream_create.unwrap())(&mut handle, 1) };
            if status != 0 || handle.is_null() {
                return Err(format!("cuStreamCreate failed (driver error {status})"));
            }
            Ok(Self { handle, ordinal })
        }

        pub(crate) fn raw(&self) -> *mut c_void {
            self.handle
        }

        pub(crate) fn synchronize(&self) -> Result<(), String> {
            let driver = required_preprocess_driver()?;
            let _ = try_set_current_device(self.ordinal);
            // SAFETY: stream handle is live.
            let status = unsafe { (driver.cu_stream_synchronize.unwrap())(self.handle) };
            if status != 0 {
                return Err(format!("cuStreamSynchronize failed (driver error {status})"));
            }
            Ok(())
        }
    }

    impl Drop for Stream {
        fn drop(&mut self) {
            if let Ok(driver) = required_preprocess_driver() {
                let _ = try_set_current_device(self.ordinal);
                // SAFETY: stream handle was returned by cuStreamCreate and is destroyed once.
                unsafe {
                    let _ = (driver.cu_stream_destroy.unwrap())(self.handle);
                }
            }
        }
    }

    /// Device memory allocation through the driver (primary context current required).
    pub(crate) fn mem_alloc(bytes: usize) -> Result<u64, String> {
        let driver = required_preprocess_driver()?;
        let mut ptr: u64 = 0;
        // SAFETY: out-pointer is valid.
        let status = unsafe { (driver.cu_mem_alloc.unwrap())(&mut ptr, bytes) };
        if status != 0 || ptr == 0 {
            return Err(format!("cuMemAlloc({bytes} bytes) failed (driver error {status})"));
        }
        Ok(ptr)
    }

    pub(crate) fn mem_free(ptr: u64) {
        if ptr == 0 {
            return;
        }
        if let Ok(driver) = required_preprocess_driver() {
            // SAFETY: pointer came from `mem_alloc` and is freed once.
            unsafe {
                let _ = (driver.cu_mem_free.unwrap())(ptr);
            }
        }
    }

    pub(crate) fn memcpy_htod_async(dst: u64, src: *const c_void, bytes: usize, stream: *mut c_void) -> Result<(), String> {
        let driver = required_preprocess_driver()?;
        // SAFETY: device range and host range are valid for `bytes`; the caller keeps `src`
        // alive until the stream is synchronized.
        let status = unsafe { (driver.cu_memcpy_htod_async.unwrap())(dst, src, bytes, stream) };
        if status != 0 {
            return Err(format!("cuMemcpyHtoDAsync({bytes} bytes) failed (driver error {status})"));
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn memcpy_dtoh(dst: *mut c_void, src: u64, bytes: usize) -> Result<(), String> {
        let driver = required_preprocess_driver()?;
        let Some(copy) = driver.cu_memcpy_dtoh else {
            return Err("CUDA driver does not expose cuMemcpyDtoH".to_string());
        };
        // SAFETY: host range and device range are valid for `bytes`; the stream was already
        // synchronized by the caller.
        let status = unsafe { copy(dst, src, bytes) };
        if status != 0 {
            return Err(format!("cuMemcpyDtoH({bytes} bytes) failed (driver error {status})"));
        }
        Ok(())
    }

    pub(crate) fn launch_kernel(
        function: Function,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        stream: *mut c_void,
        params: &mut [*mut c_void],
    ) -> Result<(), String> {
        let driver = required_preprocess_driver()?;
        // SAFETY: `function` is a live kernel handle, `params` points to one argument per kernel
        // parameter with matching types, and the stream is live.
        let status = unsafe {
            (driver.cu_launch_kernel.unwrap())(
                function.0,
                grid.0,
                grid.1,
                grid.2,
                block.0,
                block.1,
                block.2,
                0,
                stream,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        if status != 0 {
            return Err(format!("cuLaunchKernel failed (driver error {status})"));
        }
        Ok(())
    }
}

/// Query a CUDA device (name, total memory, free memory). `None` when the driver is absent
/// or the ordinal is invalid.
pub fn cuda_device_info(ordinal: usize) -> Option<CudaDeviceInfo> {
    #[cfg(windows)]
    {
        cuda_driver::query(ordinal)
    }
    #[cfg(not(windows))]
    {
        let _ = ordinal;
        None
    }
}

/// Number of CUDA devices reported by the driver, if it can be queried.
pub fn cuda_device_count() -> Option<usize> {
    #[cfg(windows)]
    {
        cuda_driver::device_count()
    }
    #[cfg(not(windows))]
    {
        None
    }
}

/// Wait for work queued on a CUDA device to finish after sessions were dropped.
pub fn cuda_synchronize(ordinal: usize) {
    #[cfg(windows)]
    {
        cuda_driver::synchronize(ordinal);
    }
    #[cfg(not(windows))]
    {
        let _ = ordinal;
    }
}

/// Set the calling thread's current CUDA device to the primary context of `ordinal`.
pub fn set_current_cuda_device(ordinal: usize) -> bool {
    #[cfg(windows)]
    {
        cuda_driver::set_current_device(ordinal)
    }
    #[cfg(not(windows))]
    {
        let _ = ordinal;
        false
    }
}

thread_local! {
    /// `(ordinal, primary context)` last made current on this thread by
    /// `try_set_current_cuda_device`, so consecutive runs can confirm it with `cuCtxGetCurrent`
    /// without the device lookup, primary-context map lock or `cuCtxSetCurrent`.
    static CURRENT_CUDA_DEVICE: std::cell::Cell<Option<(usize, usize)>> = const { std::cell::Cell::new(None) };
}

/// Reset the per-thread cached CUDA device so the next run re-checks the driver's current
/// context (used after inference failed or panicked).
pub fn reset_current_cuda_device() {
    CURRENT_CUDA_DEVICE.with(|c| c.set(None));
}

/// Set the calling thread's current CUDA device, logging a `dlengine:` diagnostic on failure.
/// Skips the driver's device lookup, primary-context lock and `cuCtxSetCurrent` when
/// `cuCtxGetCurrent` confirms the cached primary context for `ordinal` is still current.
pub fn try_set_current_cuda_device(ordinal: usize) {
    #[cfg(windows)]
    {
        if let Some((cached_ordinal, ctx)) = CURRENT_CUDA_DEVICE.with(|c| c.get()) {
            if cached_ordinal == ordinal
                && cuda_driver::current_context_matches(ctx as *mut std::ffi::c_void) == Some(true)
            {
                return;
            }
        }
        if let Err(code) = cuda_driver::try_set_current_device(ordinal) {
            CURRENT_CUDA_DEVICE.with(|c| c.set(None));
            tracing::warn!(
                device_ordinal = ordinal,
                driver_error = code,
                "failed to set current CUDA device {ordinal} (driver error {code}); \
                 continuing with the current context"
            );
            return;
        }
        let context = cuda_driver::primary_context(ordinal);
        let verified = context.is_some_and(|ctx| cuda_driver::current_context_matches(ctx) == Some(true));
        CURRENT_CUDA_DEVICE.with(|c| c.set(if verified { context.map(|ctx| (ordinal, ctx as usize)) } else { None }));
    }
    #[cfg(not(windows))]
    {
        let _ = ordinal;
    }
}

fn cuda_backend_device(ordinal: usize) -> BackendDevice {
    match cuda_device_info(ordinal) {
        Some(info) if !info.name.is_empty() => BackendDevice {
            name: format!("{} (CUDA:{ordinal})", info.name),
            vram_total_bytes: info.total_bytes,
            is_cuda: true,
            ordinal: Some(ordinal),
        },
        _ => BackendDevice {
            name: format!("CUDA:{ordinal}"),
            vram_total_bytes: 0,
            is_cuda: true,
            ordinal: Some(ordinal),
        },
    }
}

fn cpu_backend_device() -> BackendDevice {
    BackendDevice { name: "CPU".to_string(), vram_total_bytes: 0, is_cuda: false, ordinal: None }
}

/// Outcome of [`Backend::cuda_run`]. `Fallback` means the GPU path failed at runtime (after
/// disabling CUDA preprocessing on this replica with a visible warning) and the request must
/// be retried on the CPU path.
pub(crate) enum CudaRunOutcome {
    Outputs(RawOutputs),
    Fallback,
}

pub struct Backend {
    // Field order matters: `cuda_alloc` (created from `session`) drops before `session`, and
    // `session` drops before `cuda_pre`, which owns the compute stream configured on the
    // CUDA/TensorRT execution providers.
    cuda_alloc: Option<Allocator>,
    session: Session,
    input_name: String,
    output_names: Vec<Arc<str>>,
    device: BackendDevice,
    cuda_pre: Option<CudaPreprocessor>,
    /// Cached pinned output memory info for [`Self::cuda_run`], created on first use.
    cuda_out_mem: Option<MemoryInfo<'static>>,
}

/// Where a session should be created.
#[derive(Debug, Clone)]
pub enum LoadTarget {
    Cpu,
    Cuda {
        ordinal: usize,
        vram_limit: Option<u64>,
        /// TensorRT engine cache identity/directory for this model, if any.
        cache: Option<TensorRtCacheInfo>,
    },
}

/// Raw graph outputs as `(name, value)` in graph output order. The values stay owned by the
/// caller so downstream consumers can read tensor data without copying it.
pub type RawOutputs = Vec<(Arc<str>, DynValue)>;

impl Backend {
    /// Load an ONNX model on an explicit target device and run one warmup pass at
    /// `[batch, 3, height, width]`. Errors carry `(terminal, message)`: deterministic backend
    /// failures are terminal, resource/IO failures are transient.
    pub fn load(
        path: &Path,
        height: usize,
        width: usize,
        batch: usize,
        target: &LoadTarget,
        static_shapes: bool,
        precision: Precision,
    ) -> Result<Self, (bool, String)> {
        let mut backend = Self::load_unwarmed(path, target, static_shapes)?;
        backend.warmup(height, width, batch, precision).map_err(|msg| (true, msg))?;
        Ok(backend)
    }

    /// Create the backend session and resolve tensor names without running the warmup pass.
    /// Callers that need to observe the `MODEL_STATE_LOADING` -> `MODEL_STATE_WARMING` transition
    /// call [`Backend::warmup`] themselves. `static_shapes` enables ORT memory pattern reuse
    /// and must only be set when every graph input/output dimension is static.
    pub fn load_unwarmed(path: &Path, target: &LoadTarget, static_shapes: bool) -> Result<Self, (bool, String)> {
        let env = environment().map_err(|msg| (true, msg))?;
        match target {
            LoadTarget::Cpu => Self::load_cpu(&env, path, static_shapes).map_err(|msg| (true, msg)),
            LoadTarget::Cuda { ordinal, vram_limit, cache } => {
                Self::load_cuda(&env, path, *ordinal, *vram_limit, static_shapes, cache.as_ref())
                    .map_err(|msg| (true, msg))
            }
        }
    }

    fn load_cuda(
        env: &Environment,
        path: &Path,
        ordinal: usize,
        vram_limit: Option<u64>,
        static_shapes: bool,
        cache: Option<&TensorRtCacheInfo>,
    ) -> Result<Self, String> {
        let scratch_cap = crate::engine::scheduler::tensor_scratch_max_bytes();
        let cuda_pre = if cuda_preprocess_enabled() && scratch_cap > 0 {
            match CudaPreprocessor::new(ordinal, scratch_cap) {
                Ok(pre) => Some(pre),
                Err(e) => {
                    tracing::warn!(reason = %e, "CUDA preprocessing unavailable ({e}); falling back to CPU");
                    None
                }
            }
        } else {
            None
        };
        let stream = cuda_pre.as_ref().map(|pre| pre.stream() as *mut ());
        let session = build_cuda_session(env, path, ordinal, vram_limit, static_shapes, cache, stream)?;
        if !session_uses_gpu_ep(&session) {
            return Err(missing_gpu_ep_message().to_string());
        }
        let device = cuda_backend_device(ordinal);
        Self::from_session(session, device, cuda_pre)
    }

    fn load_cpu(env: &Environment, path: &Path, static_shapes: bool) -> Result<Self, String> {
        let session = build_cpu_session(env, path, static_shapes)?;
        Self::from_session(session, cpu_backend_device(), None)
    }

    fn from_session(session: Session, device: BackendDevice, cuda_pre: Option<CudaPreprocessor>) -> Result<Self, String> {
        let input_name = session.inputs().first().map(|i| i.name().to_string());
        let Some(input_name) = input_name else {
            // Drop the session before the CUDA preprocessor (which owns the compute stream the
            // execution providers hold) even on this error path.
            drop(session);
            return Err("model has no input tensor".to_string());
        };
        let output_names: Vec<Arc<str>> = session.outputs().iter().map(|o| Arc::from(o.name())).collect();
        Ok(Self { cuda_alloc: None, session, input_name, output_names, device, cuda_pre, cuda_out_mem: None })
    }

    /// Run one warmup forward pass at `[batch, 3, height, width]`.
    pub fn warmup(&mut self, height: usize, width: usize, batch: usize, precision: Precision) -> Result<(), String> {
        // Warmup tensor uses the same 3-channel input layout and element type as preprocessing;
        // guard against manifests whose declared H/W would make the dummy tensor enormous.
        let n = batch
            .checked_mul(3)
            .and_then(|v| v.checked_mul(height))
            .and_then(|v| v.checked_mul(width))
            .ok_or_else(|| "warmup tensor size overflow".to_string())?;
        let bytes = (n as u64).checked_mul(precision.elem_size() as u64);
        if bytes.is_none_or(|b| b > 512 * 1024 * 1024) {
            return Err("profile input tensor exceeds 512 MiB".to_string());
        }
        let shape = [batch, 3, height, width];
        match precision {
            Precision::Float32 => {
                let dummy: Vec<f32> = crate::alloc::zeroed(n)
                    .map_err(|_| "out of memory allocating warmup tensor".to_string())?;
                self.run(&dummy, &shape).map_err(|e| e.message)?;
            }
            Precision::Float16 => {
                let dummy: Vec<half::f16> = crate::alloc::zeroed(n)
                    .map_err(|_| "out of memory allocating warmup tensor".to_string())?;
                self.run(&dummy, &shape).map_err(|e| e.message)?;
            }
        }
        Ok(())
    }

    pub fn device_info(&self) -> &BackendDevice {
        &self.device
    }

    /// True when this backend was created with a usable CUDA preprocessing kernel/stream that
    /// has not been disabled by a runtime failure.
    pub(crate) fn has_cuda_preprocess(&self) -> bool {
        self.cuda_pre.as_ref().is_some_and(CudaPreprocessor::is_available)
    }

    /// Allocate an ORT-owned CUDA input tensor of `shape` on this session's device for the
    /// fused preprocessing kernels to fill. Because the tensor is owned (`UPGRADABLE`),
    /// `IoBinding::bind_input` aliases it instead of cloning it into an internal `Identity`
    /// session, keeping the zero-copy path and avoiding the ort rc.15 self-deadlock on borrowed
    /// device tensors.
    pub(crate) fn cuda_input_tensor<T: PrimitiveTensorElementType + Clone + std::fmt::Debug + 'static>(
        &mut self,
        shape: &[usize],
    ) -> CResult<Tensor<T>> {
        let device_id = match self.cuda_pre.as_ref().filter(|pre| pre.is_available()) {
            Some(pre) => pre.device_id(),
            None => return Err(CErr::new(Code::EngineUnavailable, "CUDA preprocessing is not active")),
        };
        // Reuse one session-bound CUDA allocator across requests instead of creating and tearing
        // down a memory info and allocator (plus its arena) on every request.
        if self.cuda_alloc.is_none() {
            let mem_info = MemoryInfo::new(AllocationDevice::CUDA, device_id, AllocatorType::Device, MemoryType::Default)
                .map_err(|e| CErr::new(Code::EngineUnavailable, format!("Failed to create CUDA memory info: {e}")))?;
            let allocator = Allocator::new(&self.session, mem_info)
                .map_err(|e| CErr::new(Code::EngineUnavailable, format!("Failed to create CUDA allocator: {e}")))?;
            self.cuda_alloc = Some(allocator);
        }
        let allocator = self.cuda_alloc.as_ref().expect("CUDA allocator initialized above");
        let ort_shape = Shape::new(shape.iter().map(|&d| d as i64));
        Tensor::<T>::new(allocator, ort_shape)
            .map_err(|e| CErr::new(Code::EngineUnavailable, format!("Failed to allocate CUDA input tensor: {e}")))
    }

    /// Upload `images` and run the fused preprocessing kernels into the ORT-owned device input
    /// tensor at `dest` (slots `0..images.len()`, `dest_bytes` bytes total). Returns `false`
    /// when the CPU path must be used (not applicable, over the device scratch cap, or a runtime
    /// failure that logged a visible fallback warning).
    pub(crate) fn cuda_preprocess(
        &mut self,
        dest: *mut std::ffi::c_void,
        dest_bytes: usize,
        images: &[CudaImage<'_>],
        params: &CudaPreprocessParams,
    ) -> bool {
        let Some(pre) = self.cuda_pre.as_mut() else { return false };
        pre.preprocess(images, params, dest, dest_bytes)
    }

    fn cuda_disable_preprocess(pre: &mut Option<CudaPreprocessor>, reason: String) -> CudaRunOutcome {
        if let Some(pre) = pre.as_mut() {
            pre.disable(reason);
        }
        CudaRunOutcome::Fallback
    }

    /// Run the session with the ORT-owned device input tensor already filled by
    /// [`Self::cuda_preprocess`]. Any binding or execution failure disables CUDA preprocessing
    /// on this replica (warning logged once) and returns [`CudaRunOutcome::Fallback`] so the
    /// caller can retry the request on the CPU path.
    pub(crate) fn cuda_run<T: PrimitiveTensorElementType + Clone + std::fmt::Debug + 'static>(
        &mut self,
        tensor: &Tensor<T>,
    ) -> CudaRunOutcome {
        if let Some(ordinal) = self.device.ordinal {
            try_set_current_cuda_device(ordinal);
        }
        let Some(device_id) = self.cuda_pre.as_ref().filter(|pre| pre.is_available()).map(|pre| pre.device_id()) else {
            return CudaRunOutcome::Fallback;
        };
        if self.cuda_out_mem.is_none() {
            match MemoryInfo::new(AllocationDevice::CUDA_PINNED, device_id, AllocatorType::Device, MemoryType::CPUOutput) {
                Ok(mem) => self.cuda_out_mem = Some(mem),
                Err(e) => {
                    return Self::cuda_disable_preprocess(&mut self.cuda_pre, format!("Failed to create output memory info: {e}"));
                }
            }
        }
        let out_mem = self.cuda_out_mem.as_ref().expect("output memory info initialized above");
        let mut binding = match self.session.create_binding() {
            Ok(binding) => binding,
            Err(e) => {
                return Self::cuda_disable_preprocess(&mut self.cuda_pre, format!("Failed to create IoBinding: {e}"));
            }
        };
        if let Err(e) = binding.bind_input(self.input_name.as_str(), tensor) {
            return Self::cuda_disable_preprocess(&mut self.cuda_pre, format!("Failed to bind input tensor: {e}"));
        }
        for name in &self.output_names {
            if let Err(e) = binding.bind_output_to_device(&**name, out_mem) {
                let reason = format!("Failed to bind output '{name}': {e}");
                return Self::cuda_disable_preprocess(&mut self.cuda_pre, reason);
            }
        }
        let mut outputs = match self.session.run_binding(&binding) {
            Ok(outputs) => outputs,
            Err(e) => {
                // Drain work that may have been queued on our stream before returning.
                if let Some(pre) = self.cuda_pre.as_ref() {
                    let _ = pre.synchronize();
                }
                return Self::cuda_disable_preprocess(&mut self.cuda_pre, format!("Inference failed: {e}"));
            }
        };
        if let Err(e) = binding.synchronize_outputs() {
            drop(outputs);
            if let Some(pre) = self.cuda_pre.as_ref() {
                let _ = pre.synchronize();
            }
            return Self::cuda_disable_preprocess(&mut self.cuda_pre, format!("Failed to synchronize outputs: {e}"));
        }
        let names_match = outputs.len() == self.output_names.len()
            && outputs.keys().zip(self.output_names.iter()).all(|(got, want)| got == &**want);
        let mut out = Vec::with_capacity(self.output_names.len());
        if names_match {
            // Graph outputs arrive in `session.outputs()` order: reuse the cached name handles
            // instead of allocating a new `String` per output on every run.
            for (want, (_, value)) in self.output_names.iter().zip(outputs) {
                out.push((Arc::clone(want), value));
            }
            return CudaRunOutcome::Outputs(out);
        }
        for name in &self.output_names {
            let Some(value) = outputs.remove(&**name) else {
                let reason = format!("Output '{name}' not found");
                drop(outputs);
                return Self::cuda_disable_preprocess(&mut self.cuda_pre, reason);
            };
            out.push((Arc::clone(name), value));
        }
        CudaRunOutcome::Outputs(out)
    }

    pub fn run<T: PrimitiveTensorElementType + Clone + std::fmt::Debug + 'static>(&mut self, input: &[T], shape: &[usize]) -> CResult<RawOutputs> {
        if let Some(ordinal) = self.device.ordinal {
            try_set_current_cuda_device(ordinal);
        }
        // `&[usize]` implements `ToShape`; no per-run heap `Vec<i64>` is allocated.
        let tensor = TensorRef::from_array_view((shape, input))
            .map_err(|e| CErr::new(Code::EngineUnavailable, format!("Failed to create input tensor: {e}")))?;
        // The passed model has exactly one graph input (validated on package load), so the
        // unnamed array form avoids the per-run `Vec` allocation of `inputs![name => tensor]`.
        let mut outputs = self
            .session
            .run(ort::inputs![tensor])
            .map_err(|e| CErr::new(Code::EngineUnavailable, format!("Inference failed: {e}")))?;
        let names_match = outputs.len() == self.output_names.len()
            && outputs.keys().zip(self.output_names.iter()).all(|(got, want)| got == &**want);
        let mut out = Vec::with_capacity(self.output_names.len());
        if names_match {
            // Graph outputs arrive in `session.outputs()` order: reuse the cached name handles
            // instead of allocating a new `String` per output on every run.
            for (want, (_, value)) in self.output_names.iter().zip(outputs) {
                out.push((Arc::clone(want), value));
            }
            return Ok(out);
        }
        for name in &self.output_names {
            let value = outputs
                .remove(&**name)
                .ok_or_else(|| CErr::new(Code::EngineUnavailable, format!("Output '{name}' not found")))?;
            out.push((Arc::clone(name), value));
        }
        Ok(out)
    }
}
