//! Engine registry: persisted model restore, registration, unload and package helpers.

use crate::manifest::{Manifest, Precision};
use crate::err::{CErr, CResult, Code};
use crate::pb;
use crate::shm::ShmRegistry;
use crate::vlenym;
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::time::{Duration, Instant};
use super::{
    CollectionSlot, DeviceRequest,
    Engine, MAX_GLOBAL_STREAM_FRAMES, MAX_MODEL_ID_BYTES,
    MAX_PACKAGE_BYTES, ModelResponse, ModelSlot,
    ModelState, REQ_COUNTER, ResidencyPolicy,
    SlotInner, SourceInput, WorkGuard,
    default_store_dir, empty_graph, is_engine_store_dir_name,
    is_engine_store_dir_name_for, is_engine_temp_dir_name,
    lock, looks_like_engine_dir, lru_now,
    make_model_response, model_dir_name, parse_batch_max_items,
    persisted_graph, placeholder_manifest, read_lock,
    shutdown_grace, write_lock,
};

/// Precision persisted in `meta.json` (lowercase or proto enum name), if present and valid.
fn meta_precision(meta: &Value) -> Option<Precision> {
    meta.get("precision").and_then(|v| v.as_str()).and_then(Precision::parse)
}

pub(crate) fn write_atomic(path: &Path, data: &[u8]) -> std::io::Result<()> {
    write_atomic_inner(path, data, true)
}

/// Write `data` to a temp sibling and rename it into place without flushing to disk. Used for
/// `meta.json` after `model.onnx` has already been synced: a missing or partial `meta.json` is
/// treated as an incomplete persist by `restore_persisted`, so the rename itself is the commit.
fn write_atomic_unsynced(path: &Path, data: &[u8]) -> std::io::Result<()> {
    write_atomic_inner(path, data, false)
}

fn write_atomic_inner(path: &Path, data: &[u8], sync: bool) -> std::io::Result<()> {
    let tmp = path.with_file_name(format!(
        ".{}.tmp-{}-{}",
        path.file_name().and_then(|s| s.to_str()).unwrap_or("f"),
        std::process::id(),
        REQ_COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    let result = (|| -> std::io::Result<()> {
        use std::io::Write;
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(data)?;
        if sync {
            f.sync_all()?;
        }
        drop(f);
        std::fs::rename(&tmp, path)
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    result
}

/// Temp persistence dir produced while unpacking a package for `register_model`.
struct StreamedPersist {
    models_root: PathBuf,
    dir_name: String,
    tmp_dir: PathBuf,
}

/// Stream the package from `reader` into a fresh temp dir under `<store_dir>/models`, hashing
/// and decoding `model.onnx` in a single pass before syncing it. The temp dir is removed if
/// validation fails.
fn stream_package_for_register<R: std::io::Read + std::io::Seek>(
    store_dir: &Path,
    model_id: &str,
    reader: R,
) -> CResult<(vlenym::StreamedPackage, StreamedPersist)> {
    let models_root = store_dir.join("models");
    std::fs::create_dir_all(&models_root).map_err(|e| {
        CErr::new(Code::EngineUnavailable, format!("cannot create model store dir: {e}"))
    })?;
    let dir_name = model_dir_name(model_id);
    let tmp_dir = models_root.join(format!(
        ".tmp-{}-{}-{}",
        dir_name,
        std::process::id(),
        REQ_COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    let tmp_onnx = tmp_dir.join("model.onnx");
    if let Err(e) = std::fs::create_dir_all(&tmp_dir) {
        return Err(CErr::new(Code::EngineUnavailable, format!("cannot persist model package: {e}")));
    }
    match vlenym::load_package_stream(reader, &tmp_onnx) {
        Ok(loaded) => Ok((loaded, StreamedPersist { models_root, dir_name, tmp_dir })),
        Err(e) => {
            let _ = std::fs::remove_dir_all(&tmp_dir);
            Err(e)
        }
    }
}

/// Open a local model package path, checking it is a regular file within the 4 GiB package cap.
pub fn open_package_file(p: &str) -> CResult<std::fs::File> {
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
    Ok(f)
}

/// Read a local model package path, enforcing the 4 GiB package cap before allocating.
pub fn read_package_file(p: &str) -> CResult<Vec<u8>> {
    use std::io::Read;
    let oom = || CErr::new(Code::EngineUnavailable, format!("out of memory reading package `{p}`"));
    let mut f = open_package_file(p)?;
    let meta = f
        .metadata()
        .map_err(|e| CErr::package("package", format!("cannot read path `{p}`: {e}")))?;
    let declared = usize::try_from(meta.len()).map_err(|_| oom())?;
    let mut buf: Vec<u8> = crate::alloc::with_capacity(declared).map_err(|_| oom())?;
    let mut chunk = [0u8; 64 * 1024];
    loop {
        let n = f
            .read(&mut chunk)
            .map_err(|e| CErr::package("package", format!("cannot read path `{p}`: {e}")))?;
        if n == 0 {
            break;
        }
        if (buf.len() as u64).saturating_add(n as u64) > MAX_PACKAGE_BYTES {
            return Err(CErr::package("package", "package exceeds 4 GiB limit"));
        }
        if buf.capacity() - buf.len() < n {
            buf.try_reserve(n).map_err(|_| oom())?;
        }
        buf.extend_from_slice(&chunk[..n]);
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
            "outputs": m
                .outputs
                .iter()
                .map(|b| serde_json::json!({"role": b.role, "name": b.name}))
                .collect::<Vec<_>>(),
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
        let policy = ResidencyPolicy::from_env();
        let initial_device = match device_request {
            DeviceRequest::Cpu => Some(crate::runtime::BackendDevice {
                name: "CPU".to_string(),
                vram_total_bytes: 0,
                is_cuda: false,
                ordinal: None,
            }),
            _ => None,
        };
        let engine = Arc::new(Engine {
            models: RwLock::new(BTreeMap::new()),
            collections: Mutex::new(BTreeMap::new()),
            shm: Mutex::new(ShmRegistry::new()),
            store_dir,
            policy,
            backend_name: "ONNX Runtime".to_string(),
            device_request,
            active_device: Mutex::new(initial_device),
            registry_lock: Mutex::new(()),
            residency_lock: Mutex::new(()),
            replica_worker: Mutex::new(None),
            device_committed: Mutex::new(BTreeMap::new()),
            collection_bytes: AtomicUsize::new(0),
            collection_pending_bytes: AtomicUsize::new(0),
            collection_pending: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            shutdown_notify: tokio::sync::Notify::new(),
            global_stream_frames: Arc::new(tokio::sync::Semaphore::new(MAX_GLOBAL_STREAM_FRAMES)),
            infer_inflight: AtomicUsize::new(0),
            shutdown_deadline: Mutex::new(None),
            work_count: AtomicUsize::new(0),
            work_notify: tokio::sync::Notify::new(),
            batch_max_items: AtomicUsize::new(parse_batch_max_items(
                std::env::var("VLENY_BATCH_MAX_ITEMS").ok().as_deref(),
            )),
            batch_executions: AtomicU64::new(0),
            collection_expire_next_ms: AtomicU64::new(0),
            self_heal_plans: Mutex::new(BTreeMap::new()),
            self_heal_tick: Mutex::new(()),
        });
        engine.restore_persisted();
        engine
    }

    /// Clean up a hidden staging/tombstone directory left by an earlier run, only when it is
    /// owned by this engine: a matching generated name, a real directory (never a link), and
    /// containing only regular store files (or atomic temp siblings). Unknown/ambiguous
    /// directories are left intact with a diagnostic.
    fn remove_owned_temp_dir(d: &Path, fname: &str) {
        let Ok(meta) = std::fs::symlink_metadata(d) else {
            return;
        };
        if !meta.file_type().is_dir() {
            tracing::warn!("ignoring hidden entry `{fname}`: not a directory");
            return;
        }
        if !is_engine_temp_dir_name(fname) || !looks_like_engine_dir(d) {
            tracing::warn!("ignoring hidden directory `{fname}`: not an engine staging directory");
            return;
        }
        if let Err(err) = std::fs::remove_dir_all(d) {
            tracing::warn!("cannot remove leftover engine staging dir `{fname}`: {err}");
        }
    }

    /// Clean up a directory containing files that are not regular store files (or a link), only
    /// when the directory itself is a real engine store or engine temp directory and its name
    /// proves ownership. Anything else is preserved with a diagnostic.
    fn remove_owned_dir(d: &Path, fname: &str, model_id: &str) {
        let Ok(sym) = std::fs::symlink_metadata(d) else {
            return;
        };
        if !sym.file_type().is_dir() {
            tracing::warn!("ignoring model store entry `{fname}`: not a directory");
            return;
        }
        let owns = is_engine_temp_dir_name(fname)
            || (!model_id.is_empty() && is_engine_store_dir_name_for(fname, model_id));
        if !owns {
            tracing::warn!("ignoring model store dir `{fname}`: directory name is not owned by this engine");
            return;
        }
        if !looks_like_engine_dir(d) {
            tracing::warn!(
                "ignoring model store dir `{fname}`: contains entries not managed by this engine or cannot be inspected"
            );
            return;
        }
        if let Err(err) = std::fs::remove_dir_all(d) {
            tracing::warn!("cannot remove model store dir `{fname}`: {err}");
        }
    }

    fn restore_persisted(self: &Arc<Self>) {
        let dir = self.store_dir.join("models");
        let Ok(rd) = std::fs::read_dir(&dir) else {
            #[cfg(feature = "tensorrt")]
            crate::tensorrt_cache::on_restore_complete(&self.store_dir, &BTreeMap::new(), &[]);
            return;
        };
        // Collect complete store directories per model_id first so duplicates can be resolved
        // deterministically before any slot is built.
        struct RestoreDir {
            dir: PathBuf,
            meta: Value,
            mtime: Option<std::time::SystemTime>,
            name: String,
        }
        let mut candidates: BTreeMap<String, Vec<RestoreDir>> = BTreeMap::new();
        #[cfg(feature = "tensorrt")]
        let mut discarded_shas: Vec<String> = Vec::new();
        for e in rd {
            let e = match e {
                Ok(e) => e,
                Err(err) => {
                    tracing::warn!("cannot read model store entry: {err}");
                    continue;
                }
            };
            let d = e.path();
            let fname = e.file_name();
            let fname = fname.to_string_lossy().into_owned();
            if fname.starts_with('.') {
                // Leftover temp persistence dir or unload tombstone from an earlier run. Only
                // remove entries whose name and contents prove this engine created them; any
                // other hidden entry is user data and must stay untouched.
                Self::remove_owned_temp_dir(&d, &fname);
                continue;
            }
            // Only real directories: never follow symlinks into unrelated locations.
            let Ok(sym) = std::fs::symlink_metadata(&d) else { continue };
            if sym.file_type().is_symlink() {
                tracing::warn!("ignoring model store entry `{fname}`: symbolic link");
                continue;
            }
            if !sym.file_type().is_dir() {
                continue;
            }
            let meta_path = d.join("meta.json");
            let incomplete = |reason: &str| {
                tracing::warn!("ignoring model store dir `{fname}`: {reason}");
                if is_engine_store_dir_name(&fname) && looks_like_engine_dir(&d) {
                    if let Err(err) = std::fs::remove_dir_all(&d) {
                        tracing::warn!("cannot remove incomplete model store dir `{fname}`: {err}");
                    }
                }
            };
            let txt = match std::fs::read_to_string(&meta_path) {
                Ok(t) => t,
                Err(err) => {
                    incomplete(&format!("cannot read meta.json: {err}"));
                    continue;
                }
            };
            let meta = match serde_json::from_str::<Value>(&txt) {
                Ok(m) => m,
                Err(err) => {
                    incomplete(&format!("meta.json is not valid JSON: {err}"));
                    continue;
                }
            };
            let model_id = meta["model_id"].as_str().unwrap_or("").to_string();
            if model_id.is_empty() {
                incomplete("meta.json has no model_id");
                continue;
            }
            // A valid meta.json is still not enough: a non-managed directory (manual copy,
            // symlink content, unknown files) must never be selected, cleaned, or allowed to
            // shadow a real registration.
            if !is_engine_store_dir_name_for(&fname, &model_id) || !looks_like_engine_dir(&d) {
                Self::remove_owned_dir(&d, &fname, &model_id);
                continue;
            }
            let mtime = std::fs::metadata(&meta_path).and_then(|m| m.modified()).ok();
            candidates.entry(model_id).or_default().push(RestoreDir { dir: d, meta, mtime, name: fname });
        }
        for (model_id, mut dirs) in candidates {
            // Deterministic conflict rule: keep the directory whose meta.json was written most
            // recently; ties are broken by directory name (descending). Losers are removed so
            // they cannot linger as unreferenced orphans, but only after re-confirming ownership
            // so a directory changed since the scan is preserved and diagnosed.
            dirs.sort_by(|a, b| b.mtime.cmp(&a.mtime).then_with(|| b.name.cmp(&a.name)));
            let RestoreDir { dir: d, meta, name: keep_name, .. } = dirs.remove(0);
            for RestoreDir { dir: loser, name: loser_name, meta, .. } in dirs {
                tracing::warn!(
                    "duplicate model store dir for model `{model_id}`: \
                     keeping `{keep_name}`, removing `{loser_name}`"
                );
                #[cfg(feature = "tensorrt")]
                if let Some(sha) = meta["sha256"].as_str() {
                    discarded_shas.push(sha.to_string());
                }
                #[cfg(not(feature = "tensorrt"))]
                let _ = &meta;
                Self::remove_owned_dir(&loser, &loser_name, &model_id);
            }
            let sha = meta["sha256"].as_str().unwrap_or("").to_string();
            let manifest_v = meta.get("manifest").cloned().unwrap_or(Value::Null);
            let key_sem = meta.get("key_semantics").cloned().unwrap_or(Value::Null);
            let onnx_path = d.join("model.onnx");
            // Older stores also kept an unused copy of the original archive; drop it on restore
            // only after ownership/content checks, never from an unrecognized directory.
            if is_engine_store_dir_name_for(&keep_name, &model_id) && looks_like_engine_dir(&d) {
                let _ = std::fs::remove_file(d.join("package.vlenym"));
            }

            let build_error = |reason: pb::ModelFailureReason,
                               message: String,
                               manifest: Option<Manifest>,
                               graph: Option<crate::onnx_check::GraphInfo>|
             -> Arc<ModelSlot> {
                let precision = graph
                    .as_ref()
                    .and_then(|g| g.precision())
                    .or_else(|| meta_precision(&meta))
                    .unwrap_or(Precision::Float32);
                let manifest = manifest.unwrap_or_else(|| placeholder_manifest(&meta));
                let graph = graph.unwrap_or_else(empty_graph);
                Arc::new(ModelSlot {
                    model_id: model_id.clone(),
                    sha256: sha.clone(),
                    key_semantics: key_sem.clone(),
                    manifest,
                    graph,
                    precision,
                    onnx_path: onnx_path.clone(),
                    persist_dir: d.clone(),
                    inner: Mutex::new(SlotInner {
                        state: ModelState::Error { reason, message: message.clone() },
                        replicas: Vec::new(),
                        vram_bytes: 0,
                        device: None,
                        replicas_loading: 0,
                        load_error: None,
                        replica_failures: 0,
                        replica_retry_at: None,
                        generation: 0,
                        unloaded: false,
                        cleaned: false,
                        waiters: Vec::new(),
                        batch_entries: Vec::new(),
                    }),
                    cv: Condvar::new(),
                    in_flight: AtomicUsize::new(0),
                    last_used: AtomicU64::new(lru_now()),
                    wait_events: Mutex::new(BTreeMap::new()),
                    needs_cleanup: AtomicBool::new(false),
                    verified_onnx: Mutex::new(None),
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
                let g = m.as_ref().and_then(|m| {
                    if let Some(g) = persisted_graph(&meta, m) {
                        return Some(g);
                    }
                    crate::onnx_check::parse_onnx_file_with_sha256(&onnx_path, m).ok().and_then(|p| p.graph.ok())
                });
                let slot = build_error(reason, message, m, g);
                write_lock(&self.models).insert(model_id, slot);
                continue;
            }
            // Validate manifest snapshot (private copy: semantics were validated at registration).
            let manifest = match crate::manifest::validate_manifest_value(&manifest_v) {
                Ok(m) => m,
                Err(e) => {
                    let slot = build_error(
                        pb::ModelFailureReason::Package,
                        format!("persisted manifest invalid: {}", e.message),
                        None,
                        None,
                    );
                    write_lock(&self.models).insert(model_id, slot);
                    continue;
                }
            };
            // Verify private copy onnx bytes match registered sha. When the verified graph metadata
            // persisted at registration is usable, only the file digest is streamed; otherwise fall
            // back to streaming decode of the graph.
            let graph = if let Some(g) = persisted_graph(&meta, &manifest) {
                match crate::onnx_check::sha256_file(&onnx_path) {
                    Ok(digest) => {
                        if digest != sha || manifest.model_sha256 != sha {
                            let slot = build_error(
                                pb::ModelFailureReason::Package,
                                "persisted model.sha256 mismatch".into(),
                                Some(manifest),
                                None,
                            );
                            write_lock(&self.models).insert(model_id, slot);
                            continue;
                        }
                        g
                    }
                    Err(_) => {
                        let slot = build_error(
                            pb::ModelFailureReason::Package,
                            "persisted model.onnx missing".into(),
                            Some(manifest),
                            None,
                        );
                        write_lock(&self.models).insert(model_id, slot);
                        continue;
                    }
                }
            } else {
                match crate::onnx_check::parse_onnx_file_with_sha256(&onnx_path, &manifest) {
                    Ok(parsed) => {
                        if parsed.sha256 != sha || manifest.model_sha256 != sha {
                            let slot = build_error(
                                pb::ModelFailureReason::Package,
                                "persisted model.sha256 mismatch".into(),
                                Some(manifest),
                                None,
                            );
                            write_lock(&self.models).insert(model_id, slot);
                            continue;
                        }
                        match parsed.graph {
                            Ok(g) => g,
                            Err(e) => {
                                let slot = build_error(
                                    pb::ModelFailureReason::Package,
                                    e.message,
                                    Some(manifest),
                                    None,
                                );
                                write_lock(&self.models).insert(model_id, slot);
                                continue;
                            }
                        }
                    }
                    Err(_) => {
                        let slot = build_error(
                            pb::ModelFailureReason::Package,
                            "persisted model.onnx missing".into(),
                            Some(manifest),
                            None,
                        );
                        write_lock(&self.models).insert(model_id, slot);
                        continue;
                    }
                }
            };
            // Record the file identity only after the digest (and graph) above were verified.
            let verified = ModelSlot::onnx_stamp(&onnx_path);
            let precision = graph
                .precision()
                .or_else(|| meta_precision(&meta))
                .unwrap_or(Precision::Float32);
            let slot = Arc::new(ModelSlot {
                model_id: model_id.clone(),
                sha256: sha.clone(),
                key_semantics: key_sem.clone(),
                manifest,
                graph,
                precision,
                onnx_path,
                persist_dir: d,
                inner: Mutex::new(SlotInner {
                    state: ModelState::Idle,
                    replicas: Vec::new(),
                    vram_bytes: 0,
                    device: None,
                    replicas_loading: 0,
                    load_error: None,
                    replica_failures: 0,
                    replica_retry_at: None,
                    generation: 0,
                    unloaded: false,
                    cleaned: false,
                    waiters: Vec::new(),
                    batch_entries: Vec::new(),
                }),
                cv: Condvar::new(),
                in_flight: AtomicUsize::new(0),
                last_used: AtomicU64::new(lru_now()),
                wait_events: Mutex::new(BTreeMap::new()),
                needs_cleanup: AtomicBool::new(false),
                verified_onnx: Mutex::new(verified),
            });
            tracing::info!(
                target: "dlengine::model",
                model_id = %model_id,
                precision = slot.precision.as_str(),
                "restored persisted model `{}`",
                model_id
            );
            write_lock(&self.models).insert(model_id, slot);
        }
        #[cfg(feature = "tensorrt")]
        {
            let registered: BTreeMap<String, String> =
                read_lock(&self.models).iter().map(|(id, slot)| (id.clone(), slot.sha256.clone())).collect();
            crate::tensorrt_cache::on_restore_complete(&self.store_dir, &registered, &discarded_shas);
        }
    }

    /// Persist a terminal load error only while `slot` is still the registered instance for its
    /// model_id, so an unloaded (or replaced) slot cannot clobber a newer registration's state.
    pub(crate) fn persist_error_state(
        engine: &Engine,
        slot: &ModelSlot,
        reason: pb::ModelFailureReason,
        message: &str,
    ) {
        // Hold the models lock across the check and the write so a concurrent `unload_model`
        // (which holds the models write lock while removing `meta.json` and the slot) cannot
        // interleave with the error-state write and resurrect the unloaded model on restart.
        let models = read_lock(&engine.models);
        match models.get(&slot.model_id) {
            Some(cur) if std::ptr::eq(Arc::as_ptr(cur), slot) => {}
            _ => return,
        }
        if lock(&slot.inner).unloaded {
            return;
        }
        let mut meta = serde_json::json!({
            "model_id": slot.model_id,
            "sha256": slot.sha256,
            "family": slot.manifest.family,
            "task_type": slot.manifest.task_type,
            "profile_version": slot.manifest.profile_version,
            "precision": slot.precision.as_str(),
            "manifest": manifest_to_value(&slot.manifest),
            "key_semantics": slot.key_semantics,
            "graph": if slot.graph.opset > 0 { Some(slot.graph.clone()) } else { None },
            "state_error": {
                "reason": if reason == pb::ModelFailureReason::Backend { 2 } else { 1 },
                "message": message
            },
        });
        if let Some(obj) = meta.as_object_mut() {
            obj.retain(|_, v| !v.is_null());
        }
        let _ = write_atomic(&slot.persist_dir.join("meta.json"), meta.to_string().as_bytes());
    }

    /// Rewrite `meta.json` without `state_error` after a model recovered from a terminal error
    /// (`Ready`), so a restart restores it as a normal (`IDLE`) model instead of `ERROR`. Like
    /// [`Engine::persist_error_state`], holds the `models` read lock (and `slot.inner`) across
    /// the check and write so a concurrent unload or a new terminal failure cannot interleave,
    /// and only touches the currently registered instance of `slot.model_id`.
    pub(crate) fn clear_error_state(engine: &Engine, slot: &ModelSlot) {
        let models = read_lock(&engine.models);
        match models.get(&slot.model_id) {
            Some(cur) if std::ptr::eq(Arc::as_ptr(cur), slot) => {}
            _ => return,
        }
        let inner = lock(&slot.inner);
        if inner.unloaded || matches!(inner.state, ModelState::Error { .. }) {
            return;
        }
        if slot.persist_dir.as_os_str().is_empty() {
            return;
        }
        // A missing registration marker means the model was unloaded (or never persisted);
        // never recreate it. Read the current document and drop only the terminal marker.
        let meta_path = slot.persist_dir.join("meta.json");
        let Ok(txt) = std::fs::read_to_string(&meta_path) else { return };
        let Ok(mut meta) = serde_json::from_str::<Value>(&txt) else { return };
        let Some(obj) = meta.as_object_mut() else { return };
        if obj.remove("state_error").is_none() {
            return;
        }
        let _ = write_atomic(&meta_path, meta.to_string().as_bytes());
    }

    // ---------------- shutdown ----------------

    pub fn is_shutting_down(&self) -> bool {
        self.shutdown.load(Ordering::Acquire)
    }

    /// Begin graceful shutdown: reject new RPCs, stop streaming readers from accepting new
    /// frames, wake all waiters and record the bounded drain deadline.
    pub fn begin_shutdown(&self) {
        let deadline = Instant::now() + shutdown_grace();
        {
            let mut sd = lock(&self.shutdown_deadline);
            if sd.is_none() {
                *sd = Some(deadline);
            }
        }
        // Publish after the deadline write: an Acquire reader that observes `shutdown == true`
        // is guaranteed to see the recorded deadline when it takes the lock.
        self.shutdown.store(true, Ordering::Release);
        self.shutdown_notify.notify_waiters();
        let slots: Vec<Arc<ModelSlot>> = read_lock(&self.models).values().cloned().collect();
        for slot in slots {
            slot.notify_waiters();
        }
        let colls: Vec<Arc<CollectionSlot>> = lock(&self.collections).values().cloned().collect();
        for c in colls {
            c.notify.notify_waiters();
        }
        self.work_notify.notify_waiters();
    }

    pub fn shutdown_deadline(&self) -> Option<Instant> {
        // Shutdown not started yet: no deadline, without taking the mutex on every wait.
        if !self.is_shutting_down() {
            return None;
        }
        *lock(&self.shutdown_deadline)
    }

    /// True when shutdown has started and its bounded drain deadline has passed.
    pub fn shutdown_expired(&self) -> bool {
        self.shutdown_deadline().is_some_and(|d| Instant::now() >= d)
    }

    /// Register one accepted blocking task; released when the guard drops.
    pub fn begin_work(self: &Arc<Self>) -> WorkGuard {
        self.work_count.fetch_add(1, Ordering::SeqCst);
        WorkGuard { engine: self.clone() }
    }

    pub fn work_count(&self) -> usize {
        self.work_count.load(Ordering::SeqCst)
    }

    /// Wait until all accepted blocking tasks finished or `timeout` elapses.
    /// Returns true when idle.
    pub async fn wait_work_idle(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        loop {
            let notified = self.work_notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if self.work_count() == 0 {
                return true;
            }
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            let rem = deadline - now;
            tokio::select! {
                _ = &mut notified => {}
                _ = tokio::time::sleep(rem) => { return self.work_count() == 0; }
            }
        }
    }

    // ---------------- LoadModel / InspectModel / UnloadModel ----------------

    pub fn inspect_model(&self, data: Vec<u8>) -> CResult<vlenym::InspectedPackage> {
        vlenym::inspect_package(data)
    }

    /// InspectModel over an already-opened package file: reads only the ZIP central directory
    /// and `manifest.json`, without loading the package into memory.
    pub fn inspect_model_file(&self, f: std::fs::File) -> CResult<vlenym::InspectedPackage> {
        vlenym::inspect_package_reader(f)
    }

    pub fn unload_model(self: &Arc<Self>, model_id: &str) -> CResult<()> {
        if model_id.is_empty() || model_id.len() > MAX_MODEL_ID_BYTES {
            return Err(CErr::bad_path("model_id", "model_id must be non-empty and at most 256 bytes"));
        }
        let _reg = lock(&self.registry_lock);
        let removed = {
            // Serialize marker removal with `persist_error_state` through the `models` write
            // lock: it holds the read lock across its `meta.json` write, so no terminal state
            // can be persisted after the registration marker is removed here.
            let mut models = write_lock(&self.models);
            let Some(existing) = models.get(model_id).cloned() else {
                return Ok(());
            };
            let meta_path = existing.persist_dir.join("meta.json");
            if !existing.persist_dir.as_os_str().is_empty() {
                match std::fs::remove_file(&meta_path) {
                    Ok(()) => {}
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                    Err(e) => {
                        // The registration marker is still on disk: keep the in-memory slot
                        // intact so retrying UnloadModel (and in-flight requests) can proceed
                        // normally instead of reporting success while a restart would restore it.
                        return Err(CErr::new(
                            Code::EngineUnavailable,
                            format!(
                                "cannot unload model `{model_id}`: cannot remove persisted registration metadata: {e}"
                            ),
                        ));
                    }
                }
            }
            // Removal and in-flight acquisition are serialized by `models` + `slot.inner`:
            // `lease_model` holds `models` while incrementing `in_flight`; here the slot is
            // removed and marked `unloaded` under `slot.inner` before `models` is released.
            // A request either holds a lease (in-flight, keeps executing on the snapshot) or
            // observes MODEL_NOT_LOADED.
            let removed = models.remove(model_id);
            if let Some(slot) = &removed {
                let mut inner = lock(&slot.inner);
                inner.unloaded = true;
                self.clear_self_heal_for_slot(slot);
                slot.needs_cleanup.store(true, Ordering::SeqCst);
                slot.notify_waiters();
            }
            removed
        };
        if let Some(slot) = removed {
            // The persisted registration marker is already gone, so a restart cannot resurrect
            // the unloaded model even while in-flight leases still hold the private ONNX copy.
            // The directory itself is deleted once the last lease is released.
            tracing::info!(
                target: "dlengine::model",
                model_id = %slot.model_id,
                "model `{}` unloaded",
                slot.model_id
            );
            slot.notify_waiters();
            self.cleanup_unloaded_if_idle(&slot);
        }
        Ok(())
    }

    /// Delete the private store directory of an unloaded slot. The registration marker was
    /// already removed synchronously by `unload_model`; refuse to touch a path that now contains
    /// `meta.json` (a newer registration), is not an engine-owned store directory, or holds
    /// entries this engine does not manage. Failures are logged: resources were already
    /// released once, so cleanup must not re-run resource accounting.
    fn remove_unloaded_store_dir(slot: &ModelSlot) {
        let dir = &slot.persist_dir;
        let Some(name) = dir.file_name().and_then(|n| n.to_str()).map(str::to_owned) else {
            return;
        };
        let meta = match std::fs::symlink_metadata(dir) {
            Ok(m) => m,
            Err(_) => return,
        };
        if !meta.file_type().is_dir() {
            tracing::warn!("not removing unloaded model store dir `{name}`: not a directory");
            return;
        }
        match std::fs::symlink_metadata(dir.join("meta.json")) {
            Ok(_) => {
                tracing::warn!(
                    "not removing unloaded model store dir `{name}` for model `{}`: contains registration metadata",
                    slot.model_id
                );
                return;
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => {
                tracing::warn!(
                    "cannot inspect unloaded model store dir `{name}` for model `{}`: {e}",
                    slot.model_id
                );
                return;
            }
        }
        if !is_engine_store_dir_name_for(&name, &slot.model_id) || !looks_like_engine_dir(dir) {
            tracing::warn!(
                "not removing unloaded model store dir `{name}` for model `{}`: not recognized as engine-owned",
                slot.model_id
            );
            return;
        }
        if let Err(err) = std::fs::remove_dir_all(dir) {
            tracing::warn!(
                "cannot remove unloaded model store dir `{name}` for model `{}`: {err}",
                slot.model_id
            );
        }
    }

    /// Release the resources of an unloaded slot once no in-flight request references it.
    /// Safe to call repeatedly and concurrently; cleanup runs exactly once. Skipped while a
    /// primary load is in progress (state Loading/Warming); that loader calls back here when done.
    pub(crate) fn cleanup_unloaded_if_idle(self: &Arc<Self>, slot: &Arc<ModelSlot>) {
        if !slot.needs_cleanup.load(Ordering::SeqCst) {
            return;
        }
        let (vram, ordinal, replicas) = {
            let mut inner = lock(&slot.inner);
            if !inner.unloaded
                || inner.cleaned
                || slot.in_flight.load(Ordering::SeqCst) != 0
                || inner.replicas_loading > 0
                || matches!(inner.state, ModelState::Loading | ModelState::Warming)
            {
                return;
            }
            inner.cleaned = true;
            slot.needs_cleanup.store(false, Ordering::SeqCst);
            let vram = inner.vram_bytes.saturating_mul(inner.replicas.len() as u64);
            let ordinal = inner.device.as_ref().and_then(|d| d.ordinal);
            inner.vram_bytes = 0;
            inner.device = None;
            let replicas = std::mem::take(&mut inner.replicas);
            (vram, ordinal, replicas)
        };
        // Dropping the last replica references destroys the backend sessions; release VRAM
        // accounting and synchronize the device only after that.
        drop(replicas);
        if let Some(ord) = ordinal {
            if vram > 0 {
                let mut committed = lock(&self.device_committed);
                let e = committed.entry(ord).or_insert(0);
                *e = e.saturating_sub(vram);
            }
            if !self.is_shutting_down() {
                crate::runtime::cuda_synchronize(ord);
            }
        }
        Self::remove_unloaded_store_dir(slot);
        slot.notify_waiters();
    }

    pub fn register_model(self: &Arc<Self>, model_id: &str, source: SourceInput) -> CResult<ModelResponse> {
        self.register_with(model_id, || match source {
            SourceInput::Path(p) => {
                if p.is_empty() {
                    return Err(CErr::bad("path must be non-empty"));
                }
                let f = open_package_file(&p).map_err(|mut e| {
                    e.field_path = Some("source.path".into());
                    e
                })?;
                stream_package_for_register(&self.store_dir, model_id, f)
            }
            SourceInput::Bytes(b) => {
                if b.len() as u64 > MAX_PACKAGE_BYTES {
                    return Err(CErr::package("package", "package exceeds 4 GiB limit"));
                }
                stream_package_for_register(&self.store_dir, model_id, std::io::Cursor::new(b))
            }
        })
    }

    /// The upload has already enforced the package size limit and rewound this private file.
    pub(crate) fn register_uploaded_file(self: &Arc<Self>, model_id: &str, file: std::fs::File) -> CResult<ModelResponse> {
        self.register_with(model_id, || stream_package_for_register(&self.store_dir, model_id, file))
    }

    fn register_with(
        self: &Arc<Self>,
        model_id: &str,
        unpack: impl FnOnce() -> CResult<(vlenym::StreamedPackage, StreamedPersist)>,
    ) -> CResult<ModelResponse> {
        if model_id.is_empty() || model_id.len() > MAX_MODEL_ID_BYTES {
            return Err(CErr::bad_path("model_id", "model_id must be non-empty and at most 256 bytes"));
        }
        // Terminal error check precedes package content validation.
        {
            let models = read_lock(&self.models);
            if let Some(slot) = models.get(model_id) {
                if let ModelState::Error { .. } = slot.state() {
                    return Err(CErr::new(
                        Code::ModelFailed,
                        format!("model `{model_id}` is in terminal MODEL_STATE_ERROR"),
                    ));
                }
            }
        }
        let (loaded, streamed) = unpack()?;
        let vlenym::StreamedPackage { manifest, graph, model_sha256: sha } = loaded;
        let key_sem = crate::manifest::key_semantics(&manifest);
        let StreamedPersist { models_root, dir_name, tmp_dir } = streamed;

        // Serialize the check-persist-register section so concurrent LoadModel/UnloadModel calls
        // for the same model_id cannot interleave their persistence writes.
        let _reg = lock(&self.registry_lock);
        {
            let models = read_lock(&self.models);
            if let Some(existing) = models.get(model_id) {
                let _ = std::fs::remove_dir_all(&tmp_dir);
                if let ModelState::Error { .. } = existing.state() {
                    return Err(CErr::new(
                        Code::ModelFailed,
                        format!("model `{model_id}` is in terminal MODEL_STATE_ERROR"),
                    ));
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

        // `model.onnx` is already written and synced in the temp dir; write `meta.json` last
        // without another fsync. A crash before meta.json is complete leaves a dir that
        // `restore_persisted` treats as incomplete, so the rename is the commit point.
        let tmp_meta = tmp_dir.join("meta.json");
        let meta = serde_json::json!({
            "model_id": model_id,
            "sha256": sha,
            "family": manifest.family,
            "task_type": manifest.task_type,
            "profile_version": manifest.profile_version,
            "precision": graph
                .precision()
                .unwrap_or(Precision::Float32)
                .as_str(),
            "manifest": manifest_to_value(&manifest),
            "key_semantics": key_sem,
            "graph": &graph,
        });
        if let Err(e) = write_atomic_unsynced(&tmp_meta, meta.to_string().as_bytes()) {
            let _ = std::fs::remove_dir_all(&tmp_dir);
            return Err(CErr::new(Code::EngineUnavailable, format!("cannot persist model package: {e}")));
        }
        // A pre-existing final dir can be an orphan from a crashed earlier run, or the still-
        // referenced copy of an unloaded slot with in-flight requests. Never delete it here;
        // publish under a fresh sibling directory name instead.
        let mut final_dir = models_root.join(&dir_name);
        if final_dir.exists() {
            final_dir = models_root.join(format!(
                "{}-{}-{}",
                dir_name,
                std::process::id(),
                REQ_COUNTER.fetch_add(1, Ordering::Relaxed)
            ));
        }
        if let Err(e) = std::fs::rename(&tmp_dir, &final_dir) {
            let _ = std::fs::remove_dir_all(&tmp_dir);
            return Err(CErr::new(Code::EngineUnavailable, format!("cannot persist model package: {e}")));
        }
        let dir = final_dir;
        let onnx_path = dir.join("model.onnx");

        // The streamed model.onnx was hashed and decoded from the file just written and synced;
        // record its identity so the initial load does not re-read, re-hash or re-parse it.
        let verified = ModelSlot::onnx_stamp(&onnx_path);
        let precision = graph.precision().unwrap_or(Precision::Float32);
        let slot = Arc::new(ModelSlot {
            model_id: model_id.to_string(),
            sha256: sha.clone(),
            key_semantics: key_sem.clone(),
            manifest,
            graph,
            precision,
            onnx_path,
            persist_dir: dir,
            inner: Mutex::new(SlotInner {
                state: ModelState::Idle,
                replicas: Vec::new(),
                vram_bytes: 0,
                device: None,
                replicas_loading: 0,
                load_error: None,
                replica_failures: 0,
                replica_retry_at: None,
                generation: 0,
                unloaded: false,
                cleaned: false,
                waiters: Vec::new(),
                batch_entries: Vec::new(),
            }),
            cv: Condvar::new(),
            in_flight: AtomicUsize::new(0),
            last_used: AtomicU64::new(lru_now()),
            wait_events: Mutex::new(BTreeMap::new()),
            needs_cleanup: AtomicBool::new(false),
            verified_onnx: Mutex::new(verified),
        });
        let resp = make_model_response(&slot);
        {
            let mut models = write_lock(&self.models);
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
        #[cfg(feature = "tensorrt")]
        {
            // Remove engine cache directories of a model previously registered under this
            // `model_id` with another digest (for example after UnloadModel and re-registration).
            let registered: BTreeMap<String, String> =
                read_lock(&self.models).iter().map(|(id, s)| (id.clone(), s.sha256.clone())).collect();
            crate::tensorrt_cache::on_model_registered(&self.store_dir, model_id, &sha, &registered);
        }
        drop(_reg);
        tracing::info!(
            target: "dlengine::model",
            model_id = %model_id,
            sha256 = %sha,
            precision = slot.precision.as_str(),
            "model `{}` registered (sha256 {}, precision {})",
            model_id,
            sha,
            slot.precision.as_str()
        );
        // Kick off background automatic loading/warming; LoadModel returns before warmup completes.
        if !self.is_shutting_down() {
            let engine = self.clone();
            let work = self.begin_work();
            tokio::task::spawn_blocking(move || {
                let _work = work;
                let _ = engine.ensure_ready(&slot);
            });
        }
        Ok(resp)
    }
}
