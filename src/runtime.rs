//! ONNX Runtime session layer for the inference engine.
//!
//! ONNX Runtime is loaded dynamically from the official runtime DLLs (`onnxruntime.dll` and
//! the CUDA execution provider DLLs), so one `dlengine.exe` can run on CUDA or fall back to CPU
//! without special builds. The engine performs its own preprocessing and decoding per the Vleny
//! profiles, so this layer only needs session creation, one warmup forward pass and raw tensor
//! output extraction.

use crate::err::{CErr, CResult, Code};
use ort::environment::Environment;
use ort::session::builder::{AutoDevicePolicy, GraphOptimizationLevel, SessionBuilder};
use ort::session::Session;
use ort::value::TensorRef;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

const CUDA_EP_NAME: &str = "CUDAExecutionProvider";
const RECORD_EP_ASSIGNMENT_KEY: &str = "session.record_ep_graph_assignment_info";

/// Requested execution device from `--device`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceRequest {
    /// Try CUDA device 0 first, then fall back to CPU.
    Auto,
    /// CPU only.
    Cpu,
    /// Explicit CUDA device ordinal, falling back to CPU when initialization fails.
    Cuda(usize),
}

impl DeviceRequest {
    /// Parse `auto`, `cpu`, `cuda` or `cuda:N`.
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "auto" => return Ok(Self::Auto),
            "cpu" => return Ok(Self::Cpu),
            "cuda" => return Ok(Self::Cuda(0)),
            _ => {}
        }
        let Some(rest) = s.strip_prefix("cuda:") else {
            return Err(format!("invalid device `{s}`: expected auto, cpu, or cuda[:N]"));
        };
        if rest.is_empty() || !rest.bytes().all(|b| b.is_ascii_digit()) {
            return Err(format!("invalid CUDA device `{s}`: expected cuda or cuda:N"));
        }
        let ordinal: usize = rest
            .parse()
            .map_err(|_| format!("invalid CUDA device `{s}`: device index is out of range"))?;
        if ordinal > i32::MAX as usize {
            return Err(format!("invalid CUDA device `{s}`: device index is out of range"));
        }
        Ok(Self::Cuda(ordinal))
    }

    fn cuda_ordinal(self) -> Option<usize> {
        match self {
            Self::Cuda(n) => Some(n),
            Self::Auto => Some(0),
            Self::Cpu => None,
        }
    }
}

/// Actual device a backend session runs on.
#[derive(Debug, Clone)]
pub struct BackendDevice {
    pub name: String,
    pub vram_total_bytes: u64,
    pub is_cuda: bool,
}

fn non_empty_env_path(name: &str) -> Option<PathBuf> {
    std::env::var_os(name)
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
}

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
/// CUDA 12 keeps runtime DLLs in `<CUDA_PATH>\bin`; CUDA 13 moved them to
/// `<CUDA_PATH>\bin\x64`. Both layouts are added when present. cuDNN 9 keeps its DLLs in
/// `<CUDNN_HOME>\bin`.
pub fn prepare_cuda_environment() {
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Some(root) = non_empty_env_path("CUDA_PATH") {
        // CUDA 13 layout first, then the CUDA 12 layout.
        for rel in ["bin/x64", "bin"] {
            let dir = root.join(rel);
            if dir.is_dir() {
                dirs.push(dir);
            }
        }
    }
    if let Some(root) = non_empty_env_path("CUDNN_HOME") {
        // CUDNN_HOME normally points at the cuDNN root (bin/, include/, lib/), but accept a
        // direct bin directory too.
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

fn ort_library_path() -> PathBuf {
    if let Some(p) = non_empty_env_path("ORT_DYLIB_PATH") {
        return p;
    }
    let name = ort_library_name();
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

fn environment() -> Result<Environment, String> {
    static ENV: Mutex<Option<Environment>> = Mutex::new(None);
    let mut env = ENV.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(existing) = env.as_ref() {
        return Ok(existing.clone());
    }
    // PATH must already be prepared by the caller before any threads are spawned
    // (`std::env::set_var` is not thread-safe); see `prepare_cuda_environment`.
    let lib = ort_library_path();
    let built = ort::init_from(&lib)
        .map_err(|e| format!("Failed to load ONNX Runtime from `{}`: {e}", lib.display()))?
        .with_name("dlengine")
        .with_telemetry(false)
        .build()
        .map_err(|e| format!("Failed to create the ONNX Runtime environment: {e}"))?;
    *env = Some(built.clone());
    Ok(built)
}

fn configure_builder(env: &Environment) -> Result<SessionBuilder, String> {
    let num_threads = std::thread::available_parallelism().map_or(4, std::num::NonZero::get);
    let builder = Session::builder(env)
        .map_err(|e| format!("Failed to create session builder: {e}"))?;
    builder
        .with_optimization_level(GraphOptimizationLevel::All)
        .map_err(|e| format!("Failed to set optimization level: {e}"))?
        .with_intra_threads(num_threads)
        .map_err(|e| format!("Failed to set intra-op thread count: {e}"))?
        .with_inter_threads(1)
        .map_err(|e| format!("Failed to set inter-op thread count: {e}"))?
        // Memory pattern only applies to fixed shapes; graphs with dynamic dimensions must
        // not reuse a pattern across differently shaped runs.
        .with_memory_pattern(false)
        .map_err(|e| format!("Failed to disable memory pattern: {e}"))
}

fn build_cpu_session(env: &Environment, path: &Path) -> Result<Session, String> {
    // `ort` enables ORT's automatic EP selection by default; pin the policy to CPU explicitly
    // so the fallback session never picks another accelerator. A CPU-only session registers no
    // provider factory, leaving ORT to add the implicit CPU EP after applying this policy.
    let mut builder = configure_builder(env)?;
    builder = builder
        .with_auto_device(AutoDevicePolicy::PreferCPU)
        .map_err(|e| format!("Failed to select CPU execution provider: {e}"))?;
    builder
        .commit_from_file(path)
        .map_err(|e| format!("Failed to load model on CPU: {e}"))
}

fn build_cuda_session(env: &Environment, path: &Path, ordinal: usize) -> Result<Session, String> {
    let cuda = ort::ep::CUDA::default()
        .with_device_id(ordinal as i32)
        .build()
        .error_on_failure();
    let mut builder = configure_builder(env)?;
    builder = builder
        .with_config_entry(RECORD_EP_ASSIGNMENT_KEY, "1")
        .map_err(|e| format!("Failed to enable EP graph assignment tracking: {e}"))?
        .with_execution_providers([cuda])
        .map_err(|e| format!("Failed to initialize CUDA execution provider: {e}"))?;
    builder
        .commit_from_file(path)
        .map_err(|e| format!("Failed to load model on CUDA:{ordinal}: {e}"))
}

/// Check whether the committed session actually assigned any graph nodes to the CUDA EP.
///
/// Session creation can succeed while the graph is fully placed on CPU (for example when the
/// CUDA provider is registered but rejects every node). Reporting that session as CUDA would
/// make `GetSystemInfo.device` misleading, so treat it as a CUDA failure and fall back.
fn session_uses_cuda(session: &Session) -> Result<bool, String> {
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
        // already succeeded with the CUDA EP registered, so assume it is in use.
        eprintln!("dlengine: could not verify CUDA EP graph assignment ({e}); assuming CUDA");
        return Ok(true);
    }
    if subgraphs.is_null() || num_subgraphs == 0 {
        eprintln!("dlengine: could not verify CUDA EP graph assignment (no subgraph info); assuming CUDA");
        return Ok(true);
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
        if name == CUDA_EP_NAME {
            return Ok(true);
        }
    }
    Ok(false)
}

#[cfg(windows)]
fn query_cuda_device(ordinal: usize) -> Option<(String, u64)> {
    use std::ffi::{c_char, c_void, CStr, OsStr};
    use std::os::windows::ffi::OsStrExt;
    use std::sync::OnceLock;
    use windows_sys::Win32::Foundation::FreeLibrary;
    use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};

    type CuInit = unsafe extern "system" fn(u32) -> i32;
    type CuDeviceGet = unsafe extern "system" fn(*mut i32, i32) -> i32;
    type CuDeviceGetName = unsafe extern "system" fn(*mut c_char, i32, i32) -> i32;
    type CuDeviceTotalMem = unsafe extern "system" fn(*mut usize, i32) -> i32;

    struct CudaDriver {
        cu_init: CuInit,
        cu_device_get: CuDeviceGet,
        cu_device_get_name: CuDeviceGetName,
        cu_device_total_mem: CuDeviceTotalMem,
    }

    static DRIVER: OnceLock<Option<CudaDriver>> = OnceLock::new();

    // SAFETY: `T` is always one of the CUDA driver function pointer types above; the symbol is
    // resolved from the loaded NVIDIA driver library.
    unsafe fn symbol<T: Copy>(handle: *mut c_void, name: &[u8]) -> Option<T> {
        let proc = GetProcAddress(handle, name.as_ptr())?;
        let addr = proc as usize;
        Some(std::mem::transmute_copy(&addr))
    }

    let driver: &CudaDriver = DRIVER.get_or_init(|| {
        let wide: Vec<u16> = OsStr::new("nvcuda.dll")
            .encode_wide()
            .chain(std::iter::once(0))
            .collect();
        let handle = unsafe { LoadLibraryW(wide.as_ptr()) };
        if handle.is_null() {
            return None;
        }
        // SAFETY: all symbolic lookups use NUL-terminated ASCII names and the matching
        // function pointer type; `cuDeviceTotalMem_v2` is the 64-bit ABI entry point.
        let loaded = unsafe {
            let cu_init: Option<CuInit> = symbol(handle, b"cuInit\0");
            let cu_device_get: Option<CuDeviceGet> = symbol(handle, b"cuDeviceGet\0");
            let cu_device_get_name: Option<CuDeviceGetName> =
                symbol(handle, b"cuDeviceGetName\0");
            let cu_device_total_mem: Option<CuDeviceTotalMem> = symbol(handle, b"cuDeviceTotalMem_v2\0")
                .or_else(|| symbol(handle, b"cuDeviceTotalMem\0"));
            match (cu_init, cu_device_get, cu_device_get_name, cu_device_total_mem) {
                (Some(cu_init), Some(cu_device_get), Some(cu_device_get_name), Some(cu_device_total_mem)) => {
                    Some(CudaDriver { cu_init, cu_device_get, cu_device_get_name, cu_device_total_mem })
                }
                _ => None,
            }
        };
        if loaded.is_none() {
            // The driver may be absent or too old; do not keep a dangling module reference.
            unsafe { FreeLibrary(handle) };
        }
        loaded
    }).as_ref()?;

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
        Some((name, total_bytes))
    }
}

#[cfg(not(windows))]
fn query_cuda_device(_ordinal: usize) -> Option<(String, u64)> {
    None
}

fn cuda_backend_device(ordinal: usize) -> BackendDevice {
    match query_cuda_device(ordinal) {
        Some((name, total)) if !name.is_empty() => BackendDevice {
            name: format!("{name} (CUDA:{ordinal})"),
            vram_total_bytes: total,
            is_cuda: true,
        },
        _ => BackendDevice {
            name: format!("CUDA:{ordinal}"),
            vram_total_bytes: 0,
            is_cuda: true,
        },
    }
}

fn cpu_backend_device() -> BackendDevice {
    BackendDevice { name: "CPU".to_string(), vram_total_bytes: 0, is_cuda: false }
}

pub struct Backend {
    session: Session,
    input_name: String,
    output_names: Vec<String>,
    device: BackendDevice,
}

/// Raw graph outputs as `(name, shape, flat_data)` in graph output order.
pub type RawOutputs = Vec<(String, Vec<usize>, Vec<f32>)>;

impl Backend {
    /// Load an ONNX model and run one warmup pass at `[batch, 3, height, width]`.
    /// Errors carry `(terminal, message)`: deterministic backend failures are terminal,
    /// resource/IO failures are transient.
    pub fn load(
        path: &Path,
        height: usize,
        width: usize,
        batch: usize,
        device: DeviceRequest,
    ) -> Result<Self, (bool, String)> {
        let env = environment().map_err(|msg| (true, msg))?;

        if let Some(ordinal) = device.cuda_ordinal() {
            match Self::load_cuda(&env, path, height, width, batch, ordinal) {
                Ok(backend) => return Ok(backend),
                Err(cuda_err) => {
                    if matches!(device, DeviceRequest::Cuda(_)) {
                        eprintln!(
                            "dlengine: CUDA device cuda:{ordinal} failed ({cuda_err}); falling back to CPU"
                        );
                    } else {
                        eprintln!("dlengine: CUDA unavailable ({cuda_err}); falling back to CPU");
                    }
                }
            }
        }

        Self::load_cpu(&env, path, height, width, batch)
            .map_err(|msg| (true, msg))
    }

    fn load_cuda(
        env: &Environment,
        path: &Path,
        height: usize,
        width: usize,
        batch: usize,
        ordinal: usize,
    ) -> Result<Self, String> {
        let session = build_cuda_session(env, path, ordinal)?;
        if !session_uses_cuda(&session)? {
            return Err("CUDA execution provider was not assigned any graph nodes".to_string());
        }
        let device = cuda_backend_device(ordinal);
        Self::finish(session, height, width, batch, device)
    }

    fn load_cpu(
        env: &Environment,
        path: &Path,
        height: usize,
        width: usize,
        batch: usize,
    ) -> Result<Self, String> {
        let session = build_cpu_session(env, path)?;
        Self::finish(session, height, width, batch, cpu_backend_device())
    }

    fn finish(
        session: Session,
        height: usize,
        width: usize,
        batch: usize,
        device: BackendDevice,
    ) -> Result<Self, String> {
        let input_name = session
            .inputs()
            .first()
            .map(|i| i.name().to_string())
            .ok_or_else(|| "model has no input tensor".to_string())?;
        let output_names: Vec<String> = session.outputs().iter().map(|o| o.name().to_string()).collect();
        let mut backend = Self { session, input_name, output_names, device };
        // Warmup tensor uses the same 3-channel input layout as preprocess_for_profile; guard
        // against manifests whose declared H/W would make the dummy tensor enormous.
        let n = batch
            .checked_mul(3)
            .and_then(|v| v.checked_mul(height))
            .and_then(|v| v.checked_mul(width))
            .ok_or_else(|| "warmup tensor size overflow".to_string())?;
        if (n as u64) * 4 > 512 * 1024 * 1024 {
            return Err("profile input tensor exceeds 512 MiB".to_string());
        }
        let dummy = vec![0f32; n];
        backend
            .run(&dummy, &[batch, 3, height, width])
            .map_err(|e| e.message)?;
        Ok(backend)
    }

    pub fn device_info(&self) -> &BackendDevice {
        &self.device
    }

    /// Run a raw forward pass with a flat NCHW `f32` tensor and return every graph output as
    /// `(name, shape, flat_data)` in graph output order.
    pub fn run(&mut self, input: &[f32], shape: &[usize]) -> CResult<RawOutputs> {
        let shape_i64: Vec<i64> = shape.iter().map(|&d| d as i64).collect();
        let tensor = TensorRef::from_array_view((shape_i64, input))
            .map_err(|e| CErr::new(Code::EngineUnavailable, format!("Failed to create input tensor: {e}")))?;
        let outputs = self
            .session
            .run(ort::inputs![self.input_name.as_str() => tensor])
            .map_err(|e| CErr::new(Code::EngineUnavailable, format!("Inference failed: {e}")))?;
        let mut out = Vec::with_capacity(self.output_names.len());
        for name in &self.output_names {
            let value = outputs
                .get(name.as_str())
                .ok_or_else(|| CErr::new(Code::EngineUnavailable, format!("Output '{name}' not found")))?;
            let (shape, data) = value
                .try_extract_tensor::<f32>()
                .map_err(|e| CErr::new(Code::EngineUnavailable, format!("Failed to extract output: {e}")))?;
            let shape_usize: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
            out.push((name.clone(), shape_usize, data.to_vec()));
        }
        Ok(out)
    }
}
