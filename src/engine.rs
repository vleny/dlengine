//! Engine core: model registry, lifecycle, validation and inference pipeline.

use crate::decode::{self, Params as DecodeParams, RawOutputs};
use crate::err::{CErr, CResult, Code};
use crate::geom;
use crate::imaging::{self, ImgFormat};
use crate::manifest::{ColorFormat, Manifest, ParamValue, Task};
use crate::pb;
use crate::shm::ShmRegistry;
use crate::vlenym;
use serde_json::Value;
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

pub const MAX_ITEMS: usize = 64;
pub const MAX_MODEL_ID_BYTES: usize = 256;
pub const MAX_REQUEST_ID_BYTES: usize = 256;
pub const MAX_COLLECTION_ID_BYTES: usize = 256;
pub const MAX_PACKAGE_CHUNK_BYTES: usize = 1_048_576;
pub const MAX_ITEM_PAYLOAD_BYTES: u64 = 134_217_728;
pub const MAX_TOTAL_PAYLOAD_BYTES: u64 = 536_870_912;
pub const MAX_INLINE_PAYLOAD_BYTES: u64 = 134_217_728;
pub const MAX_MESSAGE_BYTES: u32 = 135_266_304;
pub const MAX_RESPONSE_BYTES: usize = 135_266_304;
pub const PROTOCOL_VERSION: &str = "1.0";
pub const ENGINE_VERSION: &str = concat!("dlengine-", env!("CARGO_PKG_VERSION"));
pub const MAX_COLLECTION_RESULTS: usize = 4096;
pub const MAX_GLOBAL_COLLECTION_PENDING: usize = 4096;
pub const MAX_GLOBAL_COLLECTION_BYTES: usize = 512 * 1024 * 1024;
/// Upper bound for one `.vlenym` package (path read or streamed chunks).
pub const MAX_PACKAGE_BYTES: u64 = 4 * 1024 * 1024 * 1024;
/// Upper bound for in-memory payload bytes held by pending Submit snapshots.
pub const MAX_GLOBAL_COLLECTION_PENDING_BYTES: usize = 512 * 1024 * 1024;
/// Upper bound for the number of live result collections.
pub const MAX_COLLECTIONS: usize = 4096;

/// Lock a std mutex, recovering the guard if an earlier holder panicked so one panic cannot
/// poison every later request.
pub fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Atomically reserve `add` from `counter` while keeping the total at or below `max`.
pub fn reserve_budget(counter: &AtomicUsize, add: usize, max: usize) -> bool {
    let mut cur = counter.load(Ordering::SeqCst);
    loop {
        let Some(next) = cur.checked_add(add) else { return false };
        if next > max {
            return false;
        }
        match counter.compare_exchange_weak(cur, next, Ordering::SeqCst, Ordering::SeqCst) {
            Ok(_) => return true,
            Err(v) => cur = v,
        }
    }
}

#[derive(Debug, Clone)]
pub enum ModelState {
    Idle,
    Loading,
    Warming,
    Ready,
    Error { reason: pb::ModelFailureReason, message: String },
}

impl ModelState {
    pub fn proto(&self) -> pb::ModelState {
        match self {
            ModelState::Idle => pb::ModelState::Idle,
            ModelState::Loading => pb::ModelState::Loading,
            ModelState::Warming => pb::ModelState::Warming,
            ModelState::Ready => pb::ModelState::Ready,
            ModelState::Error { .. } => pb::ModelState::Error,
        }
    }
}

pub enum SourceInput {
    Path(String),
    Bytes(Vec<u8>),
}

pub use crate::runtime::{Backend, DeviceRequest};

pub struct SlotInner {
    pub state: ModelState,
    pub session: Option<Arc<Mutex<Backend>>>,
    pub vram_bytes: u64,
    pub last_used: Instant,
}

pub struct ModelSlot {
    pub model_id: String,
    pub sha256: String,
    pub key_semantics: Value,
    pub manifest: Manifest,
    pub graph: crate::onnx_check::GraphInfo,
    pub package_path: PathBuf,
    pub onnx_path: PathBuf,
    pub persist_dir: PathBuf,
    pub original_path: Option<String>,
    pub inner: Mutex<SlotInner>,
    pub cv: Condvar,
    pub in_flight: AtomicUsize,
}

impl ModelSlot {
    pub fn state(&self) -> ModelState {
        lock(&self.inner).state.clone()
    }
}

pub struct ModelResponse {
    pub model_id: String,
    pub sha256: String,
    pub family: String,
    pub task_type: Task,
    pub profile_version: String,
    pub params: BTreeMap<String, ParamValue>,
}

pub struct AcceptResponse {
    pub collection_id: String,
    pub request_id: String,
}

pub struct Collection {
    pub accepted: Vec<String>,
    pub accepted_set: BTreeSet<String>,
    pub first_accept: BTreeMap<String, AcceptResponse>,
    pub results: BTreeMap<String, pb::InferResponse>,
    pub sealed: Option<u32>,
    pub collect_expected: Option<u32>,
    pub consumed: bool,
    pub collecting: bool,
    pub last_active: Instant,
    pub total_bytes: usize,
    pub pending: usize,
}

pub struct CollectionSlot {
    pub inner: Mutex<Collection>,
    pub cv: Condvar,
}

pub struct Engine {
    pub models: Mutex<BTreeMap<String, Arc<ModelSlot>>>,
    pub collections: Mutex<BTreeMap<String, Arc<CollectionSlot>>>,
    pub shm: Mutex<ShmRegistry>,
    pub store_dir: PathBuf,
    pub max_resident: usize,
    pub backend_name: String,
    pub device_request: DeviceRequest,
    /// Actual device of the most recently loaded backend (`None` until a session exists or
    /// the backend was explicitly pinned to CPU).
    pub active_device: Mutex<Option<crate::runtime::BackendDevice>>,
    /// Serializes registration and unload so two concurrent LoadModel/UnloadModel calls for the
    /// same model_id cannot interleave their persistence writes.
    pub registry_lock: Mutex<()>,
    /// Total result bytes stored across all collections.
    pub collection_bytes: AtomicUsize,
    /// Total payload bytes reserved by pending Submit snapshots.
    pub collection_pending_bytes: AtomicUsize,
    /// Number of pending (accepted, not yet completed) Submit requests across collections.
    pub collection_pending: AtomicUsize,
    /// Set once a graceful shutdown has started; streaming handlers poll this to stop accepting
    /// new work and to end waits that would otherwise block server shutdown.
    pub shutdown: std::sync::atomic::AtomicBool,
    /// Wakes streaming readers waiting for new frames when shutdown starts.
    pub shutdown_notify: tokio::sync::Notify,
}

static REQ_COUNTER: AtomicU64 = AtomicU64::new(0);

pub fn new_request_id() -> String {
    use rand::RngCore;
    let mut b = [0u8; 8];
    rand::rng().fill_bytes(&mut b);
    format!("auto-{:016x}", u64::from_le_bytes(b))
}

pub fn default_store_dir() -> PathBuf {
    if let Ok(d) = std::env::var("VLENY_ENGINE_STATE_DIR") {
        return PathBuf::from(d);
    }
    #[cfg(windows)]
    {
        if let Ok(lad) = std::env::var("LOCALAPPDATA") {
            return PathBuf::from(lad).join("vleny").join("dlengine");
        }
    }
    if let Ok(xdg) = std::env::var("XDG_STATE_HOME") {
        return PathBuf::from(xdg).join("vleny").join("dlengine");
    }
    if let Ok(home) = std::env::var("HOME") {
        return PathBuf::from(home).join(".local").join("state").join("vleny").join("dlengine");
    }
    std::env::temp_dir().join("vleny-dlengine")
}

fn model_dir_name(model_id: &str) -> String {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(model_id.as_bytes());
    h.update([0u8]);
    hex::encode(&h.finalize()[..16])
}

fn write_atomic(path: &Path, data: &[u8]) -> std::io::Result<()> {
    let tmp = path.with_file_name(format!(
        ".{}.tmp-{}-{}",
        path.file_name().and_then(|s| s.to_str()).unwrap_or("f"),
        std::process::id(),
        REQ_COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    {
        use std::io::Write;
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(data)?;
        f.sync_all()?;
    }
    match std::fs::rename(&tmp, path) {
        Ok(()) => Ok(()),
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            Err(e)
        }
    }
}

/// Read a local model package path, enforcing the 4 GiB package cap before allocating.
pub fn read_package_file(p: &str) -> CResult<Vec<u8>> {
    use std::io::Read;
    let f = std::fs::File::open(p)
        .map_err(|e| CErr::package("package", format!("cannot read path `{p}`: {e}")))?;
    let meta = f
        .metadata()
        .map_err(|e| CErr::package("package", format!("cannot read path `{p}`: {e}")))?;
    if !meta.is_file() {
        return Err(CErr::package("package", format!("path `{p}` is not a regular file")));
    }
    if meta.len() > MAX_PACKAGE_BYTES {
        return Err(CErr::package("package", "package exceeds 4 GiB limit"));
    }
    let mut buf = Vec::with_capacity(meta.len() as usize);
    f.take(MAX_PACKAGE_BYTES + 1)
        .read_to_end(&mut buf)
        .map_err(|e| CErr::package("package", format!("cannot read path `{p}`: {e}")))?;
    if buf.len() as u64 > MAX_PACKAGE_BYTES {
        return Err(CErr::package("package", "package exceeds 4 GiB limit"));
    }
    Ok(buf)
}

pub fn json_values_equal(a: &Value, b: &Value) -> bool {
    fn norm(v: &Value) -> Value {
        match v {
            Value::Number(n) => {
                if let Some(i) = n.as_i64() {
                    Value::Number(i.into())
                } else if let Some(u) = n.as_u64() {
                    Value::Number(u.into())
                } else if let Some(f) = n.as_f64() {
                    if f.fract() == 0.0 && f.abs() < 9e15 {
                        Value::Number((f as i64).into())
                    } else {
                        Value::Number(serde_json::Number::from_f64(f).unwrap_or_else(|| 0.into()))
                    }
                } else {
                    Value::Null
                }
            }
            Value::Array(a) => Value::Array(a.iter().map(norm).collect()),
            Value::Object(o) => {
                let mut m = serde_json::Map::new();
                for (k, val) in o {
                    m.insert(k.clone(), norm(val));
                }
                Value::Object(m)
            }
            other => other.clone(),
        }
    }
    norm(a) == norm(b)
}

pub fn manifest_to_value(m: &Manifest) -> Value {
    let mut params = serde_json::Map::new();
    for (k, v) in &m.inference_params {
        params.insert(k.clone(), crate::manifest::param_value_to_json(v));
    }
    serde_json::json!({
        "manifest_version": m.manifest_version,
        "family": m.family,
        "task_type": m.task_type,
        "profile_version": m.profile_version,
        "model": {"file": m.model_file, "format": m.model_format, "sha256": m.model_sha256},
        "bindings": {
            "inputs": m.inputs.iter().map(|b| serde_json::json!({"role": b.role, "name": b.name})).collect::<Vec<_>>(),
            "outputs": m.outputs.iter().map(|b| serde_json::json!({"role": b.role, "name": b.name})).collect::<Vec<_>>(),
        },
        "profile_data": m.raw_profile_data,
        "inference": {"params": params},
    })
}

impl Engine {
    pub fn new() -> Arc<Engine> {
        Self::new_with_device(DeviceRequest::Auto)
    }

    pub fn new_with_device(device_request: DeviceRequest) -> Arc<Engine> {
        Self::new_with_device_and_store(device_request, default_store_dir())
    }

    pub fn new_with_device_and_store(device_request: DeviceRequest, store_dir: PathBuf) -> Arc<Engine> {
        let _ = std::fs::create_dir_all(store_dir.join("models"));
        let max_resident = std::env::var("VLENY_MAX_RESIDENT_MODELS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|v| *v > 0)
            .unwrap_or(4);
        let initial_device = match device_request {
            DeviceRequest::Cpu => Some(crate::runtime::BackendDevice {
                name: "CPU".to_string(),
                vram_total_bytes: 0,
                is_cuda: false,
            }),
            _ => None,
        };
        let engine = Arc::new(Engine {
            models: Mutex::new(BTreeMap::new()),
            collections: Mutex::new(BTreeMap::new()),
            shm: Mutex::new(ShmRegistry::new()),
            store_dir,
            max_resident,
            backend_name: "ONNX Runtime".to_string(),
            device_request,
            active_device: Mutex::new(initial_device),
            registry_lock: Mutex::new(()),
            collection_bytes: AtomicUsize::new(0),
            collection_pending_bytes: AtomicUsize::new(0),
            collection_pending: AtomicUsize::new(0),
            shutdown: std::sync::atomic::AtomicBool::new(false),
            shutdown_notify: tokio::sync::Notify::new(),
        });
        engine.restore_persisted();
        engine
    }

    fn restore_persisted(self: &Arc<Self>) {
        let dir = self.store_dir.join("models");
        let Ok(rd) = std::fs::read_dir(&dir) else { return };
        for e in rd.flatten() {
            let d = e.path();
            let fname = e.file_name();
            let fname = fname.to_string_lossy();
            if fname.starts_with('.') {
                // Leftover temp persistence dir or unload tombstone from an earlier run.
                let _ = std::fs::remove_dir_all(&d);
                continue;
            }
            if !d.is_dir() {
                continue;
            }
            let Ok(txt) = std::fs::read_to_string(d.join("meta.json")) else { continue };
            let Ok(meta) = serde_json::from_str::<Value>(&txt) else { continue };
            let model_id = meta["model_id"].as_str().unwrap_or("").to_string();
            if model_id.is_empty() {
                continue;
            }
            let sha = meta["sha256"].as_str().unwrap_or("").to_string();
            let manifest_v = meta.get("manifest").cloned().unwrap_or(Value::Null);
            let key_sem = meta.get("key_semantics").cloned().unwrap_or(Value::Null);
            let original_path = meta.get("original_path").and_then(|v| v.as_str()).map(|s| s.to_string());
            let pkg_path = d.join("package.vlenym");
            let onnx_path = d.join("model.onnx");

            let build_error = |reason: pb::ModelFailureReason, message: String, manifest: Option<Manifest>, graph: Option<crate::onnx_check::GraphInfo>| -> Arc<ModelSlot> {
                let manifest = manifest.unwrap_or_else(|| placeholder_manifest(&meta));
                let graph = graph.unwrap_or_else(empty_graph);
                Arc::new(ModelSlot {
                    model_id: model_id.clone(),
                    sha256: sha.clone(),
                    key_semantics: key_sem.clone(),
                    manifest,
                    graph,
                    package_path: pkg_path.clone(),
                    onnx_path: onnx_path.clone(),
                    persist_dir: d.clone(),
                    original_path: original_path.clone(),
                    inner: Mutex::new(SlotInner {
                        state: ModelState::Error { reason, message: message.clone() },
                        session: None,
                        vram_bytes: 0,
                        last_used: Instant::now(),
                    }),
                    cv: Condvar::new(),
                    in_flight: AtomicUsize::new(0),
                })
            };

            // Persisted terminal error stays terminal.
            if let Some(err) = meta.get("state_error") {
                let reason = match err["reason"].as_i64().unwrap_or(1) {
                    2 => pb::ModelFailureReason::Backend,
                    _ => pb::ModelFailureReason::Package,
                };
                let message = err["message"].as_str().unwrap_or("terminal error").to_string();
                let m = crate::manifest::validate_manifest_value(&manifest_v).ok();
                let g = m.as_ref().and_then(|m| std::fs::read(&onnx_path).ok().and_then(|b| crate::onnx_check::parse_onnx(&b, m).ok()));
                let slot = build_error(reason, message, m, g);
                lock(&self.models).insert(model_id, slot);
                continue;
            }
            // Validate manifest snapshot (private copy: semantics were validated at registration).
            let manifest = match crate::manifest::validate_manifest_value(&manifest_v) {
                Ok(m) => m,
                Err(e) => {
                    let slot = build_error(pb::ModelFailureReason::Package, format!("persisted manifest invalid: {}", e.message), None, None);
                    lock(&self.models).insert(model_id, slot);
                    continue;
                }
            };
            // Verify private copy onnx bytes match registered sha and parse graph.
            let ok_bytes = std::fs::read(&onnx_path).ok();
            let graph = match ok_bytes {
                Some(b) => {
                    use sha2::{Digest, Sha256};
                    let mut h = Sha256::new();
                    h.update(&b);
                    let digest = hex::encode(h.finalize());
                    if digest != sha || manifest.model_sha256 != sha {
                        let slot = build_error(pb::ModelFailureReason::Package, "persisted model.sha256 mismatch".into(), Some(manifest), None);
                        lock(&self.models).insert(model_id, slot);
                        continue;
                    }
                    match crate::onnx_check::parse_onnx(&b, &manifest) {
                        Ok(g) => g,
                        Err(e) => {
                            let slot = build_error(pb::ModelFailureReason::Package, e.message, Some(manifest), None);
                            lock(&self.models).insert(model_id, slot);
                            continue;
                        }
                    }
                }
                None => {
                    let slot = build_error(pb::ModelFailureReason::Package, "persisted model.onnx missing".into(), Some(manifest), None);
                    lock(&self.models).insert(model_id, slot);
                    continue;
                }
            };
            let slot = Arc::new(ModelSlot {
                model_id: model_id.clone(),
                sha256: sha.clone(),
                key_semantics: key_sem.clone(),
                manifest,
                graph,
                package_path: pkg_path,
                onnx_path,
                persist_dir: d,
                original_path,
                inner: Mutex::new(SlotInner { state: ModelState::Idle, session: None, vram_bytes: 0, last_used: Instant::now() }),
                cv: Condvar::new(),
                in_flight: AtomicUsize::new(0),
            });
            lock(&self.models).insert(model_id, slot);
        }
    }

    /// Persist a terminal load error only while `slot` is still the registered instance for its
    /// model_id, so an unloaded (or replaced) slot cannot clobber a newer registration's state.
    fn persist_error_state(engine: &Engine, slot: &ModelSlot, reason: pb::ModelFailureReason, message: &str) {
        {
            let models = lock(&engine.models);
            match models.get(&slot.model_id) {
                Some(cur) if std::ptr::eq(Arc::as_ptr(cur), slot) => {}
                _ => return,
            }
        }
        let mut meta = serde_json::json!({
            "model_id": slot.model_id,
            "sha256": slot.sha256,
            "family": slot.manifest.family,
            "task_type": slot.manifest.task_type,
            "profile_version": slot.manifest.profile_version,
            "manifest": manifest_to_value(&slot.manifest),
            "key_semantics": slot.key_semantics,
            "original_path": slot.original_path,
            "state_error": {"reason": if reason == pb::ModelFailureReason::Backend { 2 } else { 1 }, "message": message},
        });
        if let Some(obj) = meta.as_object_mut() {
            obj.retain(|_, v| !v.is_null());
        }
        let _ = write_atomic(&slot.persist_dir.join("meta.json"), meta.to_string().as_bytes());
    }

    // ---------------- shutdown ----------------

    pub fn is_shutting_down(&self) -> bool {
        self.shutdown.load(Ordering::SeqCst)
    }

    /// Begin graceful shutdown: flag streaming handlers to stop and wake any waiters.
    pub fn begin_shutdown(&self) {
        self.shutdown.store(true, Ordering::SeqCst);
        self.shutdown_notify.notify_waiters();
    }

    // ---------------- LoadModel / InspectModel / UnloadModel ----------------

    pub fn inspect_model(&self, data: Vec<u8>) -> CResult<vlenym::InspectedPackage> {
        vlenym::inspect_package(data)
    }

    pub fn unload_model(&self, model_id: &str) -> CResult<()> {
        if model_id.is_empty() || model_id.len() > MAX_MODEL_ID_BYTES {
            return Err(CErr::bad_path("model_id", "model_id must be non-empty and at most 256 bytes"));
        }
        let _reg = lock(&self.registry_lock);
        let removed = lock(&self.models).remove(model_id);
        if let Some(slot) = removed {
            // Tombstone first: rename the persist dir to a `.trash-*` name (skipped by
            // restore_persisted) so a failed delete can never resurrect the model on restart.
            let trash = slot.persist_dir.parent().map(|parent| {
                parent.join(format!(
                    ".trash-{}-{}-{}",
                    slot.persist_dir.file_name().and_then(|n| n.to_str()).unwrap_or("model"),
                    std::process::id(),
                    REQ_COUNTER.fetch_add(1, Ordering::Relaxed)
                ))
            });
            match trash {
                Some(t) if std::fs::rename(&slot.persist_dir, &t).is_ok() => {
                    let _ = std::fs::remove_dir_all(&t);
                }
                _ => {
                    let _ = std::fs::remove_dir_all(&slot.persist_dir);
                }
            }
        }
        Ok(())
    }

    pub fn register_model(self: &Arc<Self>, model_id: &str, source: SourceInput) -> CResult<ModelResponse> {
        if model_id.is_empty() || model_id.len() > MAX_MODEL_ID_BYTES {
            return Err(CErr::bad_path("model_id", "model_id must be non-empty and at most 256 bytes"));
        }
        // Terminal error check precedes package content validation.
        {
            let models = lock(&self.models);
            if let Some(slot) = models.get(model_id) {
                if let ModelState::Error { .. } = slot.state() {
                    return Err(CErr::new(Code::ModelFailed, format!("model `{model_id}` is in terminal MODEL_STATE_ERROR")));
                }
            }
        }
        let (bytes, original_path) = match source {
            SourceInput::Path(p) => {
                if p.is_empty() {
                    return Err(CErr::bad("path must be non-empty"));
                }
                let b = read_package_file(&p)?;
                (b, Some(p))
            }
            SourceInput::Bytes(b) => {
                if b.len() as u64 > MAX_PACKAGE_BYTES {
                    return Err(CErr::package("package", "package exceeds 4 GiB limit"));
                }
                (b, None)
            }
        };
        let loaded = vlenym::load_package(bytes)?;
        let bytes = loaded.package_bytes;
        let key_sem = crate::manifest::key_semantics(&loaded.manifest);
        let sha = loaded.model_sha256.clone();

        // Serialize the check-persist-register section so concurrent LoadModel/UnloadModel calls
        // for the same model_id cannot interleave their persistence writes.
        let _reg = lock(&self.registry_lock);
        {
            let models = lock(&self.models);
            if let Some(existing) = models.get(model_id) {
                if let ModelState::Error { .. } = existing.state() {
                    return Err(CErr::new(Code::ModelFailed, format!("model `{model_id}` is in terminal MODEL_STATE_ERROR")));
                }
                if existing.sha256 != sha || !json_values_equal(&existing.key_semantics, &key_sem) {
                    return Err(CErr::new(
                        Code::ModelIdConflict,
                        format!("model_id `{model_id}` already registered with different sha256 or manifest semantics"),
                    ));
                }
                return Ok(make_model_response(existing));
            }
        }

        // Persist private copy into a fresh temp directory, then rename it into place atomically.
        let models_root = self.store_dir.join("models");
        std::fs::create_dir_all(&models_root).map_err(|e| {
            CErr::new(Code::EngineUnavailable, format!("cannot create model store dir: {e}"))
        })?;
        let dir_name = model_dir_name(model_id);
        let dir = models_root.join(&dir_name);
        let tmp_dir = models_root.join(format!(
            ".tmp-{}-{}-{}",
            dir_name,
            std::process::id(),
            REQ_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        let tmp_pkg = tmp_dir.join("package.vlenym");
        let tmp_onnx = tmp_dir.join("model.onnx");
        let tmp_meta = tmp_dir.join("meta.json");
        let persist = (|| -> std::io::Result<()> {
            std::fs::create_dir_all(&tmp_dir)?;
            write_atomic(&tmp_onnx, &loaded.model_onnx)?;
            write_atomic(&tmp_pkg, &bytes)?;
            let meta = serde_json::json!({
                "model_id": model_id,
                "sha256": sha,
                "family": loaded.manifest.family,
                "task_type": loaded.manifest.task_type,
                "profile_version": loaded.manifest.profile_version,
                "manifest": manifest_to_value(&loaded.manifest),
                "key_semantics": key_sem,
                "original_path": original_path,
            });
            // meta.json is written last: a dir without meta.json is an incomplete persist.
            write_atomic(&tmp_meta, meta.to_string().as_bytes())
        })();
        if let Err(e) = persist {
            let _ = std::fs::remove_dir_all(&tmp_dir);
            return Err(CErr::new(Code::EngineUnavailable, format!("cannot persist model package: {e}")));
        }
        // A pre-existing final dir can only be an orphan from a crashed earlier run (registrations
        // are serialized by registry_lock and the registry check above found no live slot).
        if dir.exists() {
            let _ = std::fs::remove_dir_all(&dir);
        }
        if let Err(e) = std::fs::rename(&tmp_dir, &dir) {
            let _ = std::fs::remove_dir_all(&tmp_dir);
            return Err(CErr::new(Code::EngineUnavailable, format!("cannot persist model package: {e}")));
        }
        let pkg_path = dir.join("package.vlenym");
        let onnx_path = dir.join("model.onnx");

        let slot = Arc::new(ModelSlot {
            model_id: model_id.to_string(),
            sha256: sha.clone(),
            key_semantics: key_sem.clone(),
            manifest: loaded.manifest,
            graph: loaded.graph,
            package_path: pkg_path,
            onnx_path,
            persist_dir: dir,
            original_path,
            inner: Mutex::new(SlotInner { state: ModelState::Idle, session: None, vram_bytes: 0, last_used: Instant::now() }),
            cv: Condvar::new(),
            in_flight: AtomicUsize::new(0),
        });
        let resp = make_model_response(&slot);
        {
            let mut models = lock(&self.models);
            if let Some(existing) = models.get(model_id) {
                if existing.sha256 != sha || !json_values_equal(&existing.key_semantics, &key_sem) {
                    return Err(CErr::new(Code::ModelIdConflict, "model_id conflict"));
                }
                if let ModelState::Error { .. } = existing.state() {
                    return Err(CErr::new(Code::ModelFailed, "model is in terminal error state"));
                }
                return Ok(make_model_response(existing));
            }
            models.insert(model_id.to_string(), slot.clone());
        }
        drop(_reg);
        // Kick off background automatic loading/warming; LoadModel returns before warmup completes.
        let engine = self.clone();
        tokio::task::spawn_blocking(move || {
            let _ = engine.ensure_ready(&slot);
        });
        Ok(resp)
    }

    /// Ensure a model slot is loaded and warmed, returning the backend session.
    pub fn ensure_ready(self: &Arc<Self>, slot: &Arc<ModelSlot>) -> Result<Arc<Mutex<Backend>>, CErr> {
        loop {
            {
                let mut inner = lock(&slot.inner);
                match &inner.state {
                    ModelState::Ready => {
                        if let Some(s) = inner.session.clone() {
                            inner.last_used = Instant::now();
                            return Ok(s);
                        }
                    }
                    ModelState::Error { message, .. } => {
                        return Err(CErr::new(Code::ModelFailed, format!("model `{}` failed: {message}", slot.model_id)));
                    }
                    ModelState::Loading | ModelState::Warming => {
                        let (g, _) = slot.cv.wait_timeout(inner, Duration::from_millis(100)).unwrap_or_else(|e| e.into_inner());
                        drop(g);
                        continue;
                    }
                    ModelState::Idle => {
                        inner.state = ModelState::Loading;
                    }
                }
            }
            // Perform load outside the lock (single loader per slot; others wait on Condvar).
            // A panic inside the backend (or ORT bindings, e.g. an ORT DLL older than API 24)
            // must not leave the slot stuck in `Loading` forever.
            let result = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.do_load(slot))) {
                Ok(r) => r,
                Err(_) => Err(LoadFail::Transient("backend load panicked".to_string())),
            };
            let mut inner = lock(&slot.inner);
            match result {
                Ok(backend) => {
                    let device = backend.device_info().clone();
                    inner.session = Some(Arc::new(Mutex::new(backend)));
                    inner.state = ModelState::Ready;
                    inner.vram_bytes = if device.is_cuda { estimate_vram(slot) } else { 0 };
                    inner.last_used = Instant::now();
                    {
                        let mut active = lock(&self.active_device);
                        // Auto/CUDA mode may pick CPU when CUDA is unavailable; a CPU-only
                        // request keeps CPU even if a stale CUDA record somehow exists.
                        if self.device_request != DeviceRequest::Cpu || !device.is_cuda {
                            *active = Some(device);
                        }
                    }
                    slot.cv.notify_all();
                    return Ok(inner.session.clone().unwrap());
                }
                Err(LoadFail::Terminal(reason, msg)) => {
                    inner.state = ModelState::Error { reason, message: msg.clone() };
                    inner.vram_bytes = 0;
                    drop(inner);
                    Self::persist_error_state(self, slot, reason, &msg);
                    slot.cv.notify_all();
                    return Err(CErr::new(Code::ModelFailed, format!("model `{}` failed: {msg}", slot.model_id)));
                }
                Err(LoadFail::Transient(msg)) => {
                    inner.state = ModelState::Idle;
                    inner.session = None;
                    slot.cv.notify_all();
                    return Err(CErr::new(Code::EngineUnavailable, msg));
                }
            }
        }
    }

    fn do_load(self: &Arc<Self>, slot: &Arc<ModelSlot>) -> Result<Backend, LoadFail> {
        // Enforce LRU if at capacity.
        self.evict_if_needed(slot).map_err(LoadFail::Transient)?;

        // Re-verify stored private copy identity.
        let onnx_bytes = std::fs::read(&slot.onnx_path).map_err(|e| {
            LoadFail::Terminal(pb::ModelFailureReason::Package, format!("cannot read stored model.onnx: {e}"))
        })?;
        {
            use sha2::{Digest, Sha256};
            let mut h = Sha256::new();
            h.update(&onnx_bytes);
            if hex::encode(h.finalize()) != slot.sha256 {
                return Err(LoadFail::Terminal(pb::ModelFailureReason::Package, "model.sha256 mismatch on load".into()));
            }
        }
        if let Err(e) = crate::onnx_check::parse_onnx(&onnx_bytes, &slot.manifest) {
            return Err(LoadFail::Terminal(pb::ModelFailureReason::Package, e.message));
        }
        drop(onnx_bytes);
        let (h, w) = (slot.manifest.profile_data.input.height as usize, slot.manifest.profile_data.input.width as usize);
        Backend::load(&slot.onnx_path, h, w, 1, self.device_request).map_err(|(terminal, msg)| {
            if terminal {
                LoadFail::Terminal(pb::ModelFailureReason::Backend, msg)
            } else {
                LoadFail::Transient(msg)
            }
        })
    }

    fn evict_if_needed(&self, current: &Arc<ModelSlot>) -> Result<(), String> {
        loop {
            // Count resident models plus slots currently loading (including `current` and any
            // other loader racing with us): each Loading slot is about to add one resident.
            let (resident, loading) = {
                let models = lock(&self.models);
                let mut resident = Vec::new();
                let mut loading = 0usize;
                for s in models.values() {
                    if matches!(s.state(), ModelState::Ready) {
                        resident.push(s.clone());
                    } else if matches!(s.state(), ModelState::Loading) {
                        loading += 1;
                    }
                }
                (resident, loading)
            };
            if resident.len() + loading <= self.max_resident {
                return Ok(());
            }
            // pick LRU with no in-flight requests, excluding current
            let mut candidates: Vec<(Instant, Arc<ModelSlot>)> = resident
                .iter()
                .filter(|s| s.in_flight.load(Ordering::SeqCst) == 0 && !Arc::ptr_eq(s, current))
                .map(|s| (lock(&s.inner).last_used, s.clone()))
                .collect();
            candidates.sort_by_key(|(t, _)| *t);
            let mut evicted = false;
            for (_, cand) in candidates {
                let mut inner = lock(&cand.inner);
                if matches!(inner.state, ModelState::Ready) && cand.in_flight.load(Ordering::SeqCst) == 0 {
                    inner.session = None;
                    inner.state = ModelState::Idle;
                    inner.vram_bytes = 0;
                    evicted = true;
                    break;
                }
            }
            if !evicted {
                if resident.len() < self.max_resident {
                    // Only loaders remain to count; wait for a Loading slot to settle and retry.
                    std::thread::sleep(Duration::from_millis(20));
                    continue;
                }
                return Err("no evictable model: all resident models have in-flight requests".into());
            }
        }
    }

    pub fn expire_collections(&self, colls: &mut BTreeMap<String, Arc<CollectionSlot>>) {
        let now = Instant::now();
        let mut to_remove = Vec::new();
        for (id, slot) in colls.iter() {
            let c = lock(&slot.inner);
            let idle = c.collecting || c.pending > 0;
            if !idle && now.duration_since(c.last_active) > Duration::from_secs(600) {
                to_remove.push(id.clone());
            }
        }
        for id in to_remove {
            if let Some(slot) = colls.remove(&id) {
                let c = lock(&slot.inner);
                self.collection_bytes.fetch_sub(c.total_bytes, Ordering::SeqCst);
            }
        }
    }

    // ---------------- GetSystemInfo ----------------

    pub fn system_info(&self) -> pb::GetSystemInfoResponse {
        let models = lock(&self.models);
        let mut statuses = Vec::new();
        let mut vram_used = 0u64;
        for slot in models.values() {
            let inner = lock(&slot.inner);
            let state = inner.state.clone();
            let vram = if matches!(state, ModelState::Ready) { inner.vram_bytes } else { 0 };
            vram_used = vram_used.saturating_add(vram);
            let last_error = match &state {
                ModelState::Error { reason, message } => Some(pb::ModelFailure { reason: *reason as i32, message: message.clone() }),
                _ => None,
            };
            statuses.push(pb::ModelStatus {
                model_id: slot.model_id.clone(),
                sha256: slot.sha256.clone(),
                family: slot.manifest.family.clone(),
                task_type: slot.manifest.task.proto() as i32,
                vram_bytes: vram,
                state: state.proto() as i32,
                profile_version: slot.manifest.profile_version.clone(),
                last_error,
            });
        }
        let active = lock(&self.active_device).clone();
        let (device_name, vram_total_bytes) = match active {
            Some(d) => (d.name, d.vram_total_bytes),
            None => ("CPU".to_string(), 0),
        };
        pb::GetSystemInfoResponse {
            engine_version: ENGINE_VERSION.to_string(),
            backend: self.backend_name.clone(),
            device: device_name,
            vram_total_bytes,
            vram_used_bytes: vram_used,
            models: statuses,
            supported_image_formats: vec![
                pb::ImageFormat::Jpeg as i32,
                pb::ImageFormat::Png as i32,
                pb::ImageFormat::Webp as i32,
                pb::ImageFormat::Bmp as i32,
                pb::ImageFormat::Tiff as i32,
                pb::ImageFormat::Jpeg2000 as i32,
            ],
            protocol_version: PROTOCOL_VERSION.to_string(),
            limits: Some(pb::EngineLimits {
                max_items: MAX_ITEMS as u32,
                max_model_id_bytes: MAX_MODEL_ID_BYTES as u32,
                max_request_id_bytes: MAX_REQUEST_ID_BYTES as u32,
                max_package_chunk_bytes: MAX_PACKAGE_CHUNK_BYTES as u32,
                max_item_payload_bytes: MAX_ITEM_PAYLOAD_BYTES,
                max_total_payload_bytes: MAX_TOTAL_PAYLOAD_BYTES,
                max_inline_payload_bytes: MAX_INLINE_PAYLOAD_BYTES,
                max_message_bytes: MAX_MESSAGE_BYTES,
            }),
        }
    }
}

pub enum LoadFail {
    Terminal(pb::ModelFailureReason, String),
    Transient(String),
}

fn estimate_vram(slot: &ModelSlot) -> u64 {
    std::fs::metadata(&slot.onnx_path).map(|m| m.len()).unwrap_or(0)
}

fn empty_graph() -> crate::onnx_check::GraphInfo {
    crate::onnx_check::GraphInfo {
        inputs: vec![],
        outputs: vec![],
        initializer_names: BTreeSet::new(),
        batchable: false,
        opset: 0,
    }
}

fn placeholder_manifest(meta: &Value) -> Manifest {
    let family = meta["family"].as_str().unwrap_or("").to_string();
    let task_type = meta["task_type"].as_str().unwrap_or("").to_string();
    let task = Task::parse(&task_type).unwrap_or(Task::Detection);
    Manifest {
        manifest_version: "1.0".into(),
        family,
        task_type,
        task,
        profile_version: meta["profile_version"].as_str().unwrap_or("").to_string(),
        model_file: "model.onnx".into(),
        model_format: "onnx".into(),
        model_sha256: meta["sha256"].as_str().unwrap_or("").to_string(),
        inputs: vec![],
        outputs: vec![],
        profile_data: crate::manifest::ProfileData {
            input: crate::manifest::InputSpec { height: 32, width: 32, color_format: ColorFormat::Rgb },
            labels: vec!["unknown".into()],
            keypoint_names: vec![],
        },
        inference_params: BTreeMap::new(),
        inference_present: false,
        created_at: None,
        raw_profile_data: serde_json::json!({}),
    }
}

fn make_model_response(slot: &ModelSlot) -> ModelResponse {
    ModelResponse {
        model_id: slot.model_id.clone(),
        sha256: slot.sha256.clone(),
        family: slot.manifest.family.clone(),
        task_type: slot.manifest.task,
        profile_version: slot.manifest.profile_version.clone(),
        params: slot.manifest.inference_params.clone(),
    }
}

// ---------------------------------------------------------------------------
// Inference validation, snapshot and execution
// ---------------------------------------------------------------------------

pub struct PreparedItem {
    pub orig_w: u32,
    pub orig_h: u32,
    pub color: ColorFormat,
    pub pixels: Vec<u8>,
}

pub struct PreparedRequest {
    pub model: Arc<ModelSlot>,
    pub params: DecodeParams,
    pub items: Vec<PreparedItem>,
}

/// Validate request-level fields and collect model/params. Returns (slot, params).
pub fn validate_request_level(
    engine: &Arc<Engine>,
    req: &pb::InferRequest,
    request_id: &str,
    check_request_id_len: bool,
) -> CResult<(Arc<ModelSlot>, DecodeParams)> {
    if req.model_id.is_empty() || req.model_id.len() > MAX_MODEL_ID_BYTES {
        return Err(CErr::bad_path("model_id", "model_id must be non-empty and at most 256 bytes"));
    }
    let slot = {
        let models = lock(&engine.models);
        models.get(&req.model_id).cloned()
    };
    let slot = match slot {
        Some(s) => s,
        None => return Err(CErr::new(Code::ModelNotLoaded, format!("model `{}` is not loaded", req.model_id))),
    };
    if let ModelState::Error { message, .. } = slot.state() {
        return Err(CErr::new(Code::ModelFailed, format!("model `{}` failed: {message}", slot.model_id)));
    }
    if let Some(sha) = &req.sha256 {
        if sha.len() != 64 || !sha.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
            return Err(CErr::bad_path("sha256", "sha256 must be 64 lowercase hex characters"));
        }
        if *sha != slot.sha256 {
            return Err(CErr::new(Code::Sha256Mismatch, "sha256 does not match registered model"));
        }
    }
    if req.items.is_empty() || req.items.len() > MAX_ITEMS {
        return Err(CErr::bad("items must contain 1..64 entries"));
    }
    let req_params = decode::validate_infer_params(slot.manifest.task, &req.params)?;
    if check_request_id_len && request_id.len() > MAX_REQUEST_ID_BYTES {
        return Err(CErr::bad_path("request_id", "request_id exceeds 256 bytes"));
    }
    let params = DecodeParams::from_effective(&slot.manifest.inference_params, &req_params);
    Ok((slot, params))
}

/// Guard holding shm slot occupancy until terminal response.
pub struct ShmLease {
    engine: Arc<Engine>,
    /// session_id -> slots (pool_name, slot_index) to release; empty list means no lease
    sessions: Vec<(String, Vec<(String, u32)>)>,
}

impl Drop for ShmLease {
    fn drop(&mut self) {
        if self.sessions.is_empty() {
            return;
        }
        let mut reg = lock(&self.engine.shm);
        for (session_id, slots) in &self.sessions {
            if let Some(sess) = reg.sessions.get_mut(session_id) {
                for (pool, idx) in slots {
                    if let Some(p) = sess.pools.get_mut(pool) {
                        if let Some(occ) = p.occupied.get_mut(*idx as usize) {
                            *occ = false;
                        }
                    }
                }
                sess.idle_since = Instant::now();
                sess.in_use.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
            }
        }
        reg.expire();
    }
}

pub fn img_format_from_proto(v: i32) -> Option<ImgFormat> {
    match pb::ImageFormat::try_from(v).ok()? {
        pb::ImageFormat::Jpeg => Some(ImgFormat::Jpeg),
        pb::ImageFormat::Png => Some(ImgFormat::Png),
        pb::ImageFormat::Webp => Some(ImgFormat::Webp),
        pb::ImageFormat::Bmp => Some(ImgFormat::Bmp),
        pb::ImageFormat::Tiff => Some(ImgFormat::Tiff),
        pb::ImageFormat::Jpeg2000 => Some(ImgFormat::Jpeg2000),
        pb::ImageFormat::Unspecified => None,
    }
}

pub fn color_from_proto(v: i32) -> Option<ColorFormat> {
    match pb::ColorFormat::try_from(v).ok()? {
        pb::ColorFormat::Rgb => Some(ColorFormat::Rgb),
        pb::ColorFormat::Bgr => Some(ColorFormat::Bgr),
        pb::ColorFormat::Gray => Some(ColorFormat::Gray),
        pb::ColorFormat::Unspecified => None,
    }
}

struct ValidatedItem {
    orig_w: u32,
    orig_h: u32,
    color: ColorFormat,
    pixels: Vec<u8>,
}

/// Add one item's payload contributions to the running whole-request totals and reject as soon
/// as any limit is crossed.
fn add_running_totals(
    total: &mut u64,
    inline: &mut u64,
    decoded_total: &mut u64,
    payload: u64,
    inline_add: u64,
    decoded: u64,
) -> CResult<()> {
    *total = total
        .checked_add(payload)
        .ok_or_else(|| CErr::new(Code::PayloadTooLarge, "payload total overflow"))?;
    *inline = inline
        .checked_add(inline_add)
        .ok_or_else(|| CErr::new(Code::PayloadTooLarge, "inline payload total overflow"))?;
    *decoded_total = decoded_total
        .checked_add(decoded)
        .ok_or_else(|| CErr::new(Code::PayloadTooLarge, "decoded payload total overflow"))?;
    if *total > MAX_TOTAL_PAYLOAD_BYTES
        || *inline > MAX_INLINE_PAYLOAD_BYTES
        || *decoded_total > MAX_TOTAL_PAYLOAD_BYTES
    {
        return Err(CErr::new(Code::PayloadTooLarge, "request total payload exceeds limits"));
    }
    Ok(())
}

/// Full validation + payload materialization (copies shm into memory and acquires lease).
pub fn validate_and_prepare(
    engine: &Arc<Engine>,
    req: &pb::InferRequest,
    request_id: &str,
    same_machine: bool,
    check_request_id_len: bool,
) -> CResult<(PreparedRequest, ShmLease)> {
    let (slot, params) = validate_request_level(engine, req, request_id, check_request_id_len)?;
    let target_color = slot.manifest.profile_data.input.color_format;
    let _task = slot.manifest.task;

    let mut validated: Vec<ValidatedItem> = Vec::with_capacity(req.items.len());
    // Running whole-request totals, checked per item so oversized batches fail before later
    // items are decoded/allocated.
    let mut total: u64 = 0;
    let mut inline: u64 = 0;
    let mut decoded_total: u64 = 0;
    // shm references collected in item order: (item_index, slot_index, session_id, pool_name, data_size, seq)
    let mut shm_refs: Vec<(usize, pb::ShmSlot)> = Vec::new();
    let mut seen_slot_identity: BTreeSet<(String, String, u32)> = BTreeSet::new();
    let mut seen_physical: BTreeSet<(String, u32)> = BTreeSet::new();

    for (idx, item) in req.items.iter().enumerate() {
        let idx_u32 = idx as u32;
        let payload = item
            .payload
            .as_ref()
            .ok_or_else(|| CErr::input_item(idx_u32, "item payload is not set"))?;
        let storage = payload
            .storage
            .as_ref()
            .ok_or_else(|| CErr::input_item(idx_u32, "payload.storage is not set"))?;
        match storage {
            pb::pixel_payload::Storage::Pixels(pix) => {
                let frame = item
                    .frame
                    .as_ref()
                    .ok_or_else(|| CErr::input_item(idx_u32, "frame is required for pixels payload"))?;
                let (w, h, cf) = validate_frame(frame, idx_u32)?;
                let bytes = pix.len() as u64;
                if bytes > MAX_ITEM_PAYLOAD_BYTES {
                    return Err(CErr::new(Code::PayloadTooLarge, "item payload exceeds 128 MB").with_item(idx_u32));
                }
                add_running_totals(&mut total, &mut inline, &mut decoded_total, bytes, bytes, 0)?;
                validate_raw_pixels(w, h, cf, frame.stride, bytes, idx_u32)?;
                let pixels = compact_rows(pix, w, h, cf, frame.stride);
                check_color_compat(cf, target_color, idx_u32)?;
                validated.push(ValidatedItem {
                    orig_w: w,
                    orig_h: h,
                    color: cf,
                    pixels,
                });
            }
            pb::pixel_payload::Storage::Shm(slot_ref) => {
                let frame = item
                    .frame
                    .as_ref()
                    .ok_or_else(|| CErr::input_item(idx_u32, "frame is required for shm payload"))?;
                let (w, h, cf) = validate_frame(frame, idx_u32)?;
                let bytes = slot_ref.data_size;
                if bytes > MAX_ITEM_PAYLOAD_BYTES {
                    return Err(CErr::new(Code::PayloadTooLarge, "item payload exceeds 128 MB").with_item(idx_u32));
                }
                if !same_machine {
                    return Err(CErr::input_item(idx_u32, "shm payload requires a same-machine connection"));
                }
                // static checks executed later under registry lock, but basic field checks here
                if slot_ref.session_id.is_empty() {
                    return Err(CErr::input_item(idx_u32, "unknown shm session"));
                }
                add_running_totals(&mut total, &mut inline, &mut decoded_total, bytes, 0, 0)?;
                validate_raw_pixels(w, h, cf, frame.stride, bytes, idx_u32)?;
                check_color_compat(cf, target_color, idx_u32)?;
                // duplicate checks (item order: first occurrence valid, later illegal)
                let identity = (slot_ref.session_id.clone(), slot_ref.pool_name.clone(), slot_ref.slot_index);
                if !seen_slot_identity.insert(identity) {
                    return Err(CErr::input_item(idx_u32, "duplicate shm slot reference"));
                }
                if !seen_physical.insert((slot_ref.pool_name.clone(), slot_ref.slot_index)) {
                    return Err(CErr::input_item(idx_u32, "duplicate physical shm slot reference"));
                }
                shm_refs.push((idx, slot_ref.clone()));
                validated.push(ValidatedItem {
                    orig_w: w,
                    orig_h: h,
                    color: cf,
                    pixels: Vec::new(),
                });
            }
            pb::pixel_payload::Storage::Encoded(enc) => {
                if item.frame.is_some() {
                    return Err(CErr::input_item(idx_u32, "frame must not be set for encoded payload"));
                }
                if enc.data.is_empty() {
                    return Err(CErr::input_item(idx_u32, "encoded.data must not be empty"));
                }
                let declared = match enc.format {
                    None => None,
                    Some(v) => Some(
                        img_format_from_proto(v)
                            .ok_or_else(|| CErr::input_item(idx_u32, "invalid encoded.format"))?,
                    ),
                };
                let bytes = enc.data.len() as u64;
                if bytes > MAX_ITEM_PAYLOAD_BYTES {
                    return Err(CErr::new(Code::PayloadTooLarge, "item payload exceeds 128 MB").with_item(idx_u32));
                }
                add_running_totals(&mut total, &mut inline, &mut decoded_total, bytes, bytes, 0)?;
                let decoded = imaging::decode_encoded(&enc.data, declared).map_err(|e| match e {
                    imaging::ImgError::TooLarge(m) => {
                        CErr::new(Code::PayloadTooLarge, format!("encoded image: {m}")).with_item(idx_u32)
                    }
                    other => CErr::input_item(idx_u32, format!("encoded image: {}", other.message())),
                })?;
                if decoded.width == 0 || decoded.height == 0 || decoded.width > 65536 || decoded.height > 65536 {
                    return Err(CErr::input_item(idx_u32, "decoded image dimensions out of range"));
                }
                let decoded_bytes = decoded.width as u64 * decoded.height as u64 * decoded.color.channels() as u64;
                if decoded_bytes > MAX_ITEM_PAYLOAD_BYTES {
                    return Err(CErr::new(Code::PayloadTooLarge, "decoded image exceeds 128 MB").with_item(idx_u32));
                }
                add_running_totals(&mut total, &mut inline, &mut decoded_total, 0, 0, decoded_bytes)?;
                check_color_compat(decoded.color, target_color, idx_u32)?;
                validated.push(ValidatedItem {
                    orig_w: decoded.width,
                    orig_h: decoded.height,
                    color: decoded.color,
                    pixels: decoded.pixels,
                });
            }
        }
    }

    // shm static validation + atomic seq/occupy + read data (all under one lock).
    let mut lease_sessions: Vec<(String, Vec<(String, u32)>)> = Vec::new();
    if !shm_refs.is_empty() {
        let mut reg = lock(&engine.shm);
        reg.expire();
        let mut per_session: BTreeMap<String, Vec<(usize, pb::ShmSlot)>> = BTreeMap::new();
        for (idx, s) in &shm_refs {
            if !reg.sessions.contains_key(&s.session_id) {
                return Err(CErr::input_item(*idx as u32, "unknown or expired shm session"));
            }
            let sess = reg.sessions.get(&s.session_id).unwrap();
            let pool = match sess.pools.get(&s.pool_name) {
                Some(p) => p,
                None => return Err(CErr::input_item(*idx as u32, "pool is not registered in session")),
            };
            if s.slot_index >= pool.slot_count {
                return Err(CErr::input_item(*idx as u32, "slot_index out of range"));
            }
            if s.data_size == 0 || s.data_size > pool.slot_size {
                return Err(CErr::input_item(*idx as u32, "data_size exceeds slot_size"));
            }
            per_session.entry(s.session_id.clone()).or_default().push((*idx, s.clone()));
        }
        // Verify seq/occupied for all items in item order before mutating(原子性).
        for (idx, s) in &shm_refs {
            let sess = reg.sessions.get(&s.session_id).unwrap();
            let pool = sess.pools.get(&s.pool_name).unwrap();
            let si = s.slot_index as usize;
            if s.seq == 0 || s.seq <= pool.committed[si] {
                return Err(CErr::input_item(*idx as u32, "shm slot seq is stale or out of order"));
            }
            if pool.occupied[si] {
                return Err(CErr::new(Code::EngineUnavailable, "shm slot is occupied").with_item(*idx as u32));
            }
        }
        // Commit seq and occupy atomically.
        for (_, s) in &shm_refs {
            let sess = reg.sessions.get_mut(&s.session_id).unwrap();
            let pool = sess.pools.get_mut(&s.pool_name).unwrap();
            let si = s.slot_index as usize;
            pool.committed[si] = s.seq;
            pool.occupied[si] = true;
        }
        for (session_id, refs) in &per_session {
            let sess = reg.sessions.get_mut(session_id).unwrap();
            sess.in_use.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            lease_sessions.push((session_id.clone(), refs.iter().map(|(_, s)| (s.pool_name.clone(), s.slot_index)).collect()));
        }
        // Read slot data into validated items.
        for (idx, s) in &shm_refs {
            let sess = reg.sessions.get(&s.session_id).unwrap();
            let pool = sess.pools.get(&s.pool_name).unwrap();
            let start = match (s.slot_index as u64).checked_mul(pool.slot_size).and_then(|v| usize::try_from(v).ok()) {
                Some(v) => v,
                None => {
                    // Release occupancy acquired above.
                    for (session_id, slots) in &lease_sessions {
                        if let Some(sess) = reg.sessions.get_mut(session_id) {
                            for (pn, i) in slots {
                                if let Some(p) = sess.pools.get_mut(pn) {
                                    if let Some(o) = p.occupied.get_mut(*i as usize) {
                                        *o = false;
                                    }
                                }
                            }
                            sess.in_use.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
                        }
                    }
                    return Err(CErr::input_item(*idx as u32, "slot data out of mapped range"));
                }
            };
            let mut data = Vec::new();
            let read_ok = pool.mapped.read_into(start, s.data_size as usize, &mut data).is_some();
            let data = match read_ok {
                true => data,
                false => {
                    // Release occupancy acquired above.
                    for (session_id, slots) in &lease_sessions {
                        if let Some(sess) = reg.sessions.get_mut(session_id) {
                            for (pn, i) in slots {
                                if let Some(p) = sess.pools.get_mut(pn) {
                                    if let Some(o) = p.occupied.get_mut(*i as usize) {
                                        *o = false;
                                    }
                                }
                            }
                            sess.in_use.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
                        }
                    }
                    return Err(CErr::input_item(*idx as u32, "slot data out of mapped range"));
                }
            };
            let frame = req.items[*idx].frame.as_ref().unwrap();
            let cf = color_from_proto(frame.color_format).unwrap();
            validated[*idx].pixels = compact_rows(&data, validated[*idx].orig_w, validated[*idx].orig_h, cf, frame.stride);
        }
    }
    let lease = ShmLease { engine: engine.clone(), sessions: lease_sessions };
    Ok((
        PreparedRequest {
            model: slot,
            params,
            items: validated
                .into_iter()
                .map(|v| PreparedItem { orig_w: v.orig_w, orig_h: v.orig_h, color: v.color, pixels: v.pixels })
                .collect(),
        },
        lease,
    ))
}

fn validate_frame(frame: &pb::Frame, idx: u32) -> CResult<(u32, u32, ColorFormat)> {
    if frame.width == 0 || frame.width > 65536 || frame.height == 0 || frame.height > 65536 {
        return Err(CErr::input_item(idx, "frame dimensions must be in 1..65536"));
    }
    let cf = color_from_proto(frame.color_format)
        .ok_or_else(|| CErr::input_item(idx, "frame.color_format is invalid"))?;
    Ok((frame.width, frame.height, cf))
}

fn validate_raw_pixels(w: u32, h: u32, cf: ColorFormat, stride: u32, bytes: u64, idx: u32) -> CResult<()> {
    let c = cf.channels() as u64;
    let w = w as u64;
    let h = h as u64;
    let width_bytes = w.checked_mul(c).ok_or_else(|| CErr::input_item(idx, "arithmetic overflow"))?;
    let s = if stride == 0 {
        width_bytes
    } else {
        if (stride as u64) < width_bytes {
            return Err(CErr::input_item(idx, "stride smaller than width * channels"));
        }
        stride as u64
    };
    let _ = s;
    let min = (h - 1)
        .checked_mul(s)
        .and_then(|v| v.checked_add(width_bytes))
        .ok_or_else(|| CErr::input_item(idx, "arithmetic overflow"))?;
    let max = h.checked_mul(s).ok_or_else(|| CErr::input_item(idx, "arithmetic overflow"))?;
    if bytes < min || bytes > max {
        return Err(CErr::input_item(idx, "payload length does not match frame dimensions/stride"));
    }
    Ok(())
}

fn compact_rows(data: &[u8], w: u32, h: u32, cf: ColorFormat, stride: u32) -> Vec<u8> {
    let c = cf.channels();
    let row_bytes = w as usize * c;
    let s = if stride == 0 { row_bytes } else { stride as usize };
    if s == row_bytes {
        return data[..row_bytes * h as usize].to_vec();
    }
    let mut out = Vec::with_capacity(row_bytes * h as usize);
    for y in 0..h as usize {
        let start = y * s;
        let end = start + row_bytes;
        if end <= data.len() {
            out.extend_from_slice(&data[start..end]);
        } else {
            // last row may be shorter than stride but must include width*C bytes (guaranteed by validation)
            let avail = data.len().saturating_sub(start);
            out.extend_from_slice(&data[start..start + avail.min(row_bytes)]);
            out.resize(out.len() + (row_bytes - avail.min(row_bytes)), 0);
        }
    }
    out
}

fn check_color_compat(src: ColorFormat, dst: ColorFormat, idx: u32) -> CResult<()> {
    use ColorFormat::*;
    match (src, dst) {
        (Rgb, Gray) | (Bgr, Gray) => Err(CErr::input_item(idx, "color reduction to GRAY is not allowed")),
        _ => Ok(()),
    }
}

// ---------------------------------------------------------------------------
// Execution
// ---------------------------------------------------------------------------

pub fn execute_prepared(
    engine: &Arc<Engine>,
    req: &pb::InferRequest,
    request_id: &str,
    same_machine: bool,
    check_request_id_len: bool,
    _start: Instant,
) -> CResult<(pb::InferResult, ShmLease)> {
    let (prepared, lease) = validate_and_prepare(engine, req, request_id, same_machine, check_request_id_len)?;
    // Register in-flight on the model slot so LRU does not evict it.
    struct InFlightGuard<'a>(&'a AtomicUsize);
    impl Drop for InFlightGuard<'_> {
        fn drop(&mut self) {
            self.0.fetch_sub(1, Ordering::SeqCst);
        }
    }
    let slot = prepared.model.clone();
    slot.in_flight.fetch_add(1, Ordering::SeqCst);
    let _guard = InFlightGuard(&slot.in_flight);

    let session = engine.ensure_ready(&slot)?;
    let result = run_inference(&slot, &session, &prepared, request_id)?;
    Ok((result, lease))
}

fn run_inference(
    slot: &Arc<ModelSlot>,
    session: &Arc<Mutex<Backend>>,
    prepared: &PreparedRequest,
    request_id: &str,
) -> CResult<pb::InferResult> {
    let start = Instant::now();
    let manifest = &slot.manifest;
    let pd = &manifest.profile_data;
    let task = manifest.task;
    let target_w = pd.input.width;
    let target_h = pd.input.height;
    let dst_color = pd.input.color_format;

    let n_items = prepared.items.len();
    let per_item_elems = 3usize
        .checked_mul(target_h as usize)
        .and_then(|v| v.checked_mul(target_w as usize));
    // Batched execution needs one contiguous [N,3,H,W] buffer; cap its size the same way as a
    // single item tensor and fall back to per-item runs when it would not fit.
    let batch_fits = per_item_elems
        .and_then(|p| p.checked_mul(n_items))
        .and_then(|n| n.checked_mul(4))
        .is_some_and(|bytes| (bytes as u64) <= MAX_TOTAL_PAYLOAD_BYTES);
    let batchable = slot.graph.batchable && n_items > 1 && batch_fits;

    let mut preprocess_ns: u64 = 0;
    let mut infer_ns: u64 = 0;
    let mut postprocess_ns: u64 = 0;
    let mut results = Vec::with_capacity(n_items);

    if batchable {
        let per = per_item_elems.unwrap();
        let mut buf = vec![0f32; per * n_items];
        for (i, item) in prepared.items.iter().enumerate() {
            let t0 = Instant::now();
            let img = geom::ImageRef::new(item.orig_w, item.orig_h, item.color, &item.pixels);
            let p = geom::preprocess_for_profile(img, target_w, target_h, dst_color, task, Some((request_id, i)))
                .map_err(|mut e| {
                    e.item_index = Some(i as u32);
                    e
                })?;
            preprocess_ns = preprocess_ns.saturating_add(t0.elapsed().as_nanos() as u64);
            buf[i * per..(i + 1) * per].copy_from_slice(&p.tensor);
        }
        let t0 = Instant::now();
        let outs = run_session(session, &buf, &[n_items, 3, target_h as usize, target_w as usize])?;
        infer_ns = infer_ns.saturating_add(t0.elapsed().as_nanos() as u64);
        drop(buf);
        // Outputs are borrowed for decoding and sliced per batch index, never cloned per item.
        let mapped = map_outputs(slot, &outs);
        for (i, item) in prepared.items.iter().enumerate() {
            let t0 = Instant::now();
            results.push(decode_item(slot, &prepared.params, &mapped, i, item)?);
            postprocess_ns = postprocess_ns.saturating_add(t0.elapsed().as_nanos() as u64);
        }
    } else {
        for (i, item) in prepared.items.iter().enumerate() {
            let t0 = Instant::now();
            let img = geom::ImageRef::new(item.orig_w, item.orig_h, item.color, &item.pixels);
            let p = geom::preprocess_for_profile(img, target_w, target_h, dst_color, task, Some((request_id, i)))
                .map_err(|mut e| {
                    e.item_index = Some(i as u32);
                    e
                })?;
            preprocess_ns = preprocess_ns.saturating_add(t0.elapsed().as_nanos() as u64);
            let t0 = Instant::now();
            let outs = run_session(session, &p.tensor, &[1, 3, target_h as usize, target_w as usize])?;
            infer_ns = infer_ns.saturating_add(t0.elapsed().as_nanos() as u64);
            drop(p);
            let mapped = map_outputs(slot, &outs);
            let t0 = Instant::now();
            results.push(decode_item(slot, &prepared.params, &mapped, 0, item)?);
            postprocess_ns = postprocess_ns.saturating_add(t0.elapsed().as_nanos() as u64);
        }
    }
    let total_ns = (start.elapsed().as_nanos() as u64)
        .max(preprocess_ns.saturating_add(infer_ns).saturating_add(postprocess_ns));

    let result = pb::InferResult {
        results,
        timing: Some(pb::InferTiming {
            total_ns,
            wait_ns: 0,
            preprocess_ns,
            infer_ns,
            postprocess_ns,
        }),
    };
    let size = prost::Message::encoded_len(&result);
    if size > MAX_RESPONSE_BYTES {
        return Err(CErr::new(Code::EngineUnavailable, "response exceeds internal size limit"));
    }
    Ok(result)
}

fn decode_item(
    slot: &ModelSlot,
    params: &DecodeParams,
    outs: &RawOutputs<'_>,
    batch_index: usize,
    item: &PreparedItem,
) -> CResult<pb::ItemResult> {
    let pd = &slot.manifest.profile_data;
    let out = decode::decode(
        slot.manifest.task,
        pd,
        params,
        outs,
        batch_index,
        item.orig_w,
        item.orig_h,
    )?;
    let mut detections = Vec::with_capacity(out.detections.len());
    for d in out.detections {
        detections.push(pb::Detection {
            class_id: d.class_id,
            label: d.label,
            score: d.score,
            bbox: d.bbox.map(|b| pb::BBox { x1: b[0], y1: b[1], x2: b[2], y2: b[3] }),
            mask_rle: d.mask_rle.unwrap_or_default(),
            quad: d.quad.map(|q| pb::Quad { x1: q[0], y1: q[1], x2: q[2], y2: q[3], x3: q[4], y3: q[5], x4: q[6], y4: q[7] }),
            keypoints: d
                .keypoints
                .into_iter()
                .map(|k| pb::Keypoint { name: k.name, x: k.x, y: k.y, visibility: k.visibility })
                .collect(),
        });
    }
    Ok(pb::ItemResult {
        detections,
        scores: out
            .scores
            .into_iter()
            .map(|s| pb::ClassScore { class_id: s.class_id, label: s.label, score: s.score })
            .collect(),
    })
}

fn run_session(
    session: &Arc<Mutex<Backend>>,
    input: &[f32],
    shape: &[usize],
) -> CResult<RawSessionOutputs> {
    let sess = session.clone();
    let shape = shape.to_vec();
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
        let mut guard = lock(&sess);
        guard.run(input, &shape)
    }));
    match res {
        Ok(r) => r,
        Err(_) => Err(CErr::new(Code::EngineUnavailable, "inference panicked")),
    }
}

/// Bind graph output names to manifest roles, borrowing the session output tensors.
type RawSessionOutputs = Vec<(String, Vec<usize>, Vec<f32>)>;

fn map_outputs<'a>(slot: &ModelSlot, outs: &'a [(String, Vec<usize>, Vec<f32>)]) -> RawOutputs<'a> {
    let mut map = RawOutputs::new();
    for b in &slot.manifest.outputs {
        if let Some((_, shape, data)) = outs.iter().find(|(name, _, _)| *name == b.name) {
            map.insert(b.role.clone(), (shape.clone(), Cow::Borrowed(data.as_slice())));
        }
    }
    map
}

// ---------------------------------------------------------------------------
// Submit / Collect support
// ---------------------------------------------------------------------------

pub enum SnapshotStorage {
    Pixels(Vec<u8>),
    Encoded { data: Vec<u8>, format: Option<i32> },
    /// Valid shm reference whose slot bytes are read once validation passes.
    PendingShm(pb::ShmSlot),
    /// Placeholder: the item must be rejected with this error (already determined at Submit time).
    Reject(CErr),
}

pub struct SnapshotItem {
    pub frame: Option<pb::Frame>,
    pub storage: SnapshotStorage,
}

pub struct PayloadSnapshot {
    pub items: Vec<SnapshotItem>,
}

impl PayloadSnapshot {
    /// Total in-memory payload bytes held by this snapshot.
    pub fn total_bytes(&self) -> usize {
        let mut total = 0usize;
        for it in &self.items {
            let n = match &it.storage {
                SnapshotStorage::Pixels(p) => p.len(),
                SnapshotStorage::Encoded { data, .. } => data.len(),
                SnapshotStorage::PendingShm(s) => s.data_size as usize,
                SnapshotStorage::Reject(_) => 0,
            };
            total = total.saturating_add(n);
        }
        total
    }
}

/// Copy payload bytes synchronously (SubmitResponse 前), validating shm static/seq/occupancy.
/// Validation errors that belong to items are kept per item and reported later as terminal results.
pub fn snapshot_payloads(engine: &Arc<Engine>, req: &pb::InferRequest, same_machine: bool) -> PayloadSnapshot {
    let mut items: Vec<SnapshotItem> = Vec::with_capacity(req.items.len());
    let mut shm_pending: Vec<(usize, pb::ShmSlot)> = Vec::new();
    let mut seen_identity: BTreeSet<(String, String, u32)> = BTreeSet::new();
    let mut seen_physical: BTreeSet<(String, u32)> = BTreeSet::new();
    for (idx, item) in req.items.iter().enumerate() {
        let frame = item.frame;
        let payload = match &item.payload {
            Some(p) => p,
            None => {
                items.push(SnapshotItem { frame, storage: SnapshotStorage::Reject(CErr::input_item(idx as u32, "payload not set")) });
                continue;
            }
        };
        match &payload.storage {
            None => items.push(SnapshotItem { frame, storage: SnapshotStorage::Reject(CErr::input_item(idx as u32, "payload.storage is not set")) }),
            Some(pb::pixel_payload::Storage::Pixels(p)) => items.push(SnapshotItem { frame, storage: SnapshotStorage::Pixels(p.clone()) }),
            Some(pb::pixel_payload::Storage::Encoded(e)) => items.push(SnapshotItem { frame, storage: SnapshotStorage::Encoded { data: e.data.clone(), format: e.format } }),
            Some(pb::pixel_payload::Storage::Shm(s)) => {
                let err = if !same_machine {
                    Some(CErr::input_item(idx as u32, "shm requires same-machine connection"))
                } else if s.session_id.is_empty() {
                    Some(CErr::input_item(idx as u32, "unknown shm session"))
                } else if !seen_identity.insert((s.session_id.clone(), s.pool_name.clone(), s.slot_index)) {
                    Some(CErr::input_item(idx as u32, "duplicate shm slot reference"))
                } else if !seen_physical.insert((s.pool_name.clone(), s.slot_index)) {
                    Some(CErr::input_item(idx as u32, "duplicate physical shm slot"))
                } else {
                    None
                };
                if let Some(e) = err {
                    items.push(SnapshotItem { frame, storage: SnapshotStorage::Reject(e) });
                } else {
                    shm_pending.push((idx, s.clone()));
                    items.push(SnapshotItem { frame, storage: SnapshotStorage::PendingShm(s.clone()) });
                }
            }
        }
    }
    if !shm_pending.is_empty() {
        let mut reg = lock(&engine.shm);
        reg.expire();
        let mut item_err: BTreeMap<usize, CErr> = BTreeMap::new();
        // Any previously rejected items mean the entire request fails; still we must only read if all ok.
        let has_reject = items.iter().any(|it| matches!(it.storage, SnapshotStorage::Reject(_)));
        if has_reject {
            // Leave as-is; request will fail with first Reject error in item order.
        } else {
            let mut ok = true;
            for (idx, s) in &shm_pending {
                match reg.sessions.get(&s.session_id).and_then(|sess| sess.pools.get(&s.pool_name).map(|p| (sess, p))) {
                    None => {
                        item_err.insert(*idx, CErr::input_item(*idx as u32, "unknown shm session or pool"));
                        ok = false;
                    }
                    Some((_, pool)) => {
                        if s.slot_index >= pool.slot_count {
                            item_err.insert(*idx, CErr::input_item(*idx as u32, "slot_index out of range"));
                            ok = false;
                        } else if s.data_size == 0 || s.data_size > pool.slot_size {
                            item_err.insert(*idx, CErr::input_item(*idx as u32, "data_size exceeds slot_size"));
                            ok = false;
                        } else if s.seq == 0 || s.seq <= pool.committed[s.slot_index as usize] {
                            item_err.insert(*idx, CErr::input_item(*idx as u32, "stale shm seq"));
                            ok = false;
                        } else if pool.occupied[s.slot_index as usize] {
                            item_err.insert(*idx, CErr::new(Code::EngineUnavailable, "shm slot occupied").with_item(*idx as u32));
                            ok = false;
                        }
                    }
                }
                if !ok {
                    break;
                }
            }
            if ok {
                for (idx, s) in &shm_pending {
                    let sess = reg.sessions.get_mut(&s.session_id).unwrap();
                    let pool = sess.pools.get_mut(&s.pool_name).unwrap();
                    let si = s.slot_index as usize;
                    pool.committed[si] = s.seq;
                    pool.occupied[si] = true;
                    let mut data = Vec::new();
                    let read_ok = usize::try_from(s.slot_index as u64 * pool.slot_size)
                        .ok()
                        .and_then(|start| pool.mapped.read_into(start, s.data_size as usize, &mut data))
                        .is_some();
                    pool.occupied[si] = false;
                    if read_ok {
                        items[*idx].storage = SnapshotStorage::Pixels(data);
                    } else {
                        item_err.insert(*idx, CErr::input_item(*idx as u32, "slot data out of mapped range"));
                    }
                }
            }
            for (idx, e) in item_err {
                items[idx].storage = SnapshotStorage::Reject(e);
            }
        }
    }
    PayloadSnapshot { items }
}

/// Convert a snapshot to an InferRequest; rejected items become empty-pixel items whose error is
/// carried via `rejections`.
pub fn snapshot_to_request(
    model_id: &str,
    sha256: Option<String>,
    request_id: Option<String>,
    params: Vec<pb::Param>,
    snap: PayloadSnapshot,
) -> (pb::InferRequest, BTreeMap<usize, CErr>) {
            let mut rejections: BTreeMap<usize, CErr> = BTreeMap::new();
            let items = snap
                .items
                .into_iter()
                .enumerate()
                .map(|(idx, it)| {
                    let payload = match it.storage {
                        SnapshotStorage::Pixels(p) => Some(pb::PixelPayload { storage: Some(pb::pixel_payload::Storage::Pixels(p)) }),
                        SnapshotStorage::Encoded { data, format } => Some(pb::PixelPayload {
                            storage: Some(pb::pixel_payload::Storage::Encoded(pb::EncodedImage { data, format })),
                        }),
                        SnapshotStorage::PendingShm(_) => None,
                        SnapshotStorage::Reject(e) => {
                            rejections.insert(idx, e);
                            None
                        }
                    };
                    pb::InferItem { frame: it.frame, payload }
                })
                .collect();
    (
        pb::InferRequest {
            model_id: model_id.to_string(),
            sha256,
            request_id,
            params,
            items,
        },
        rejections,
    )
}
