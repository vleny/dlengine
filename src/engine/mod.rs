//! Engine core: model registry, lifecycle, validation and inference pipeline.

use crate::err::{CErr, CResult, Code};
use crate::manifest::{Manifest, ParamValue, Task};
use crate::pb;
use crate::shm::ShmRegistry;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::time::{Duration, Instant};

pub mod execute;
pub mod prepare;
pub mod registry;
pub mod residency;
pub mod scheduler;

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
/// Upper bound for one condvar wait in event-driven waits alongside [`wait_budget`]. Failures
/// and state changes wake the waiter directly, so this is only a safety net.
pub(crate) const MAX_EVENT_WAIT: Duration = Duration::from_secs(3600);

/// Maximum number of accepted-but-unfinished `InferStream` frames on one stream.
pub const MAX_STREAM_FRAMES: usize = 64;
/// Maximum number of accepted-but-unfinished `InferStream` frames across all streams.
pub const MAX_GLOBAL_STREAM_FRAMES: usize = 1024;
/// Maximum number of concurrent unary `Infer` requests executing or queued for the blocking pool.
pub const MAX_CONCURRENT_INFER: usize = 64;
/// Default graceful shutdown drain budget in milliseconds (`VLENY_SHUTDOWN_GRACE_MS`).
pub const DEFAULT_SHUTDOWN_GRACE_MS: u64 = 5_000;
/// Default idle lifetime of non-primary replicas (`VLENY_REPLICA_IDLE_TTL_MS`, 0 = disabled).
pub const DEFAULT_REPLICA_IDLE_TTL_MS: u64 = 60_000;
/// First retry delay after a failed on-demand replica expansion; doubles per consecutive
/// failure up to [`MAX_REPLICA_BACKOFF_MS`].
pub const BASE_REPLICA_BACKOFF_MS: u64 = 1_000;
/// Upper bound of the replica expansion backoff delay.
pub const MAX_REPLICA_BACKOFF_MS: u64 = 30_000;

/// Default maximum number of automatic reloads per model (`VLENY_MODEL_SELF_HEAL_MAX_RETRIES`).
pub const DEFAULT_MODEL_SELF_HEAL_MAX_RETRIES: u32 = 1;
/// First automatic reload delay after a terminal backend failure; doubles per attempt up to
/// [`MAX_MODEL_SELF_HEAL_BACKOFF_MS`].
pub const BASE_MODEL_SELF_HEAL_BACKOFF_MS: u64 = 1_000;
/// Upper bound of the model self-heal backoff delay.
pub const MAX_MODEL_SELF_HEAL_BACKOFF_MS: u64 = 60_000;

/// Parse `VLENY_MODEL_SELF_HEAL`: only `1` enables self-heal; unset or any other value keeps it
/// disabled.
pub fn parse_model_self_heal(raw: Option<&str>) -> bool {
    matches!(raw.map(str::trim), Some("1"))
}

/// Parse `VLENY_MODEL_SELF_HEAL_MAX_RETRIES`: unset/invalid uses the default (1); `0` disables
/// automatic reloads.
pub fn parse_model_self_heal_max_retries(raw: Option<&str>) -> u32 {
    raw.and_then(|v| v.trim().parse::<u32>().ok()).unwrap_or(DEFAULT_MODEL_SELF_HEAL_MAX_RETRIES)
}

/// Exponential backoff before self-heal `attempt` (1-based): 1 s, 2 s, 4 s, ... capped at 60 s.
pub fn model_self_heal_backoff_delay(attempt: u32) -> Duration {
    let shift = attempt.saturating_sub(1).min(6);
    let ms = BASE_MODEL_SELF_HEAL_BACKOFF_MS.saturating_mul(1u64 << shift).min(MAX_MODEL_SELF_HEAL_BACKOFF_MS);
    Duration::from_millis(ms)
}

/// Poll interval of the server's background self-heal task.
pub const SELF_HEAL_POLL_INTERVAL: Duration = Duration::from_millis(250);

/// Default maximum merged items in one cross-request dynamic batch (`VLENY_BATCH_MAX_ITEMS`).
pub const DEFAULT_BATCH_MAX_ITEMS: usize = 64;

/// Parse `VLENY_BATCH_MAX_ITEMS`: unset/invalid uses the default (64), `0` disables
/// cross-request dynamic batching.
pub fn parse_batch_max_items(raw: Option<&str>) -> usize {
    raw.and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(DEFAULT_BATCH_MAX_ITEMS)
}

/// Parse `VLENY_REPLICA_IDLE_TTL_MS`: unset/invalid uses the default (60 s), `0` disables
/// idle replica reclamation.
pub fn parse_replica_idle_ttl(raw: Option<&str>) -> Option<Duration> {
    let ms = match raw.map(str::trim) {
        None => DEFAULT_REPLICA_IDLE_TTL_MS,
        Some(v) => match v.parse::<u64>() {
            Ok(0) => return None,
            Ok(ms) => ms,
            Err(_) => DEFAULT_REPLICA_IDLE_TTL_MS,
        },
    };
    Some(Duration::from_millis(ms))
}

/// Exponential backoff after `failures` consecutive failed replica expansions:
/// 1 s, 2 s, 4 s, ... capped at 30 s.
pub fn replica_backoff_delay(failures: u32) -> Duration {
    let shift = failures.saturating_sub(1).min(6);
    let ms = BASE_REPLICA_BACKOFF_MS.saturating_mul(1u64 << shift).min(MAX_REPLICA_BACKOFF_MS);
    Duration::from_millis(ms)
}

pub(crate) fn replica_idle_expired(idle_since: Option<Instant>, now: Instant, ttl: Duration) -> bool {
    idle_since.is_some_and(|t| now.saturating_duration_since(t) >= ttl)
}

/// Lock a std mutex, recovering the guard if an earlier holder panicked so one panic cannot
/// poison every later request. Recovery is logged so a poisoned lock is never silently ignored.
pub fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    match m.lock() {
        Ok(g) => g,
        Err(p) => {
            tracing::warn!(
                lock = "mutex",
                type_name = std::any::type_name::<T>(),
                "recovered poisoned mutex `{}`",
                std::any::type_name::<T>()
            );
            p.into_inner()
        }
    }
}

/// Lock a std RwLock for reading, recovering the guard if an earlier writer panicked.
pub fn read_lock<T>(m: &RwLock<T>) -> std::sync::RwLockReadGuard<'_, T> {
    match m.read() {
        Ok(g) => g,
        Err(p) => {
            tracing::warn!(
                lock = "rwlock_read",
                type_name = std::any::type_name::<T>(),
                "recovered poisoned rwlock `{}` (read)",
                std::any::type_name::<T>()
            );
            p.into_inner()
        }
    }
}

/// Lock a std RwLock for writing, recovering the guard if an earlier writer panicked.
pub fn write_lock<T>(m: &RwLock<T>) -> std::sync::RwLockWriteGuard<'_, T> {
    match m.write() {
        Ok(g) => g,
        Err(p) => {
            tracing::warn!(
                lock = "rwlock_write",
                type_name = std::any::type_name::<T>(),
                "recovered poisoned rwlock `{}` (write)",
                std::any::type_name::<T>()
            );
            p.into_inner()
        }
    }
}

/// Render a panic payload as a short diagnostic string.
pub(crate) fn panic_payload_message(payload: &(dyn std::any::Any + Send)) -> &str {
    if let Some(s) = payload.downcast_ref::<&'static str>() {
        s
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.as_str()
    } else {
        "<non-string panic payload>"
    }
}

/// Log a panic with the model, request and pipeline stage so failures are searchable.
pub(crate) fn log_panic(model_id: &str, request_id: &str, stage: &str, message: &str) {
    tracing::error!(
        target: "dlengine::panic",
        model_id = (!model_id.is_empty()).then_some(model_id),
        request_id = (!request_id.is_empty()).then_some(request_id),
        stage,
        outcome = "panic",
        error_code = "ENGINE_UNAVAILABLE",
        "panic during {stage} for model `{model_id}` (request `{request_id}`): {message}"
    );
}

pub(super) const STAGE_PREPROCESS: u8 = 0;
pub(super) const STAGE_INFER: u8 = 1;
pub(super) const STAGE_POSTPROCESS: u8 = 2;
pub(super) const STAGE_REQUEST: u8 = 3;

pub(crate) fn stage_name(stage: u8) -> &'static str {
    match stage {
        STAGE_PREPROCESS => "preprocess",
        STAGE_INFER => "infer",
        STAGE_POSTPROCESS => "postprocess",
        STAGE_REQUEST => "request",
        _ => "unknown",
    }
}

thread_local! {
    /// Set when the innermost stage guard already logged the escaping panic on this thread,
    /// so the outer request-level handler does not log the same panic a second time.
    pub(crate) static STAGE_PANIC_LOGGED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Clear the per-thread stage-panic marker at the start of a request.
pub(crate) fn reset_panic_log_marker() {
    STAGE_PANIC_LOGGED.with(|f| f.set(false));
}

/// Log a panic that escaped the request pipeline (outside a known inference stage).
pub(crate) fn log_request_panic(model_id: &str, request_id: &str, payload: &(dyn std::any::Any + Send)) {
    if STAGE_PANIC_LOGGED.with(|f| f.replace(false)) {
        return;
    }
    log_panic(model_id, request_id, stage_name(STAGE_REQUEST), panic_payload_message(payload));
}

/// Run one inference stage, logging a panic with its stage before re-raising it.
pub(crate) fn stage_guard<T>(model_id: &str, request_id: &str, stage: u8, f: impl FnOnce() -> T) -> T {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(v) => v,
        Err(payload) => {
            log_panic(model_id, request_id, stage_name(stage), panic_payload_message(payload.as_ref()));
            STAGE_PANIC_LOGGED.with(|f| f.set(true));
            std::panic::resume_unwind(payload);
        }
    }
}

pub(crate) fn process_start() -> Instant {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    *START.get_or_init(Instant::now)
}

/// Monotonic seconds since process start used for LRU ordering.
pub(crate) fn lru_now() -> u64 {
    process_start().elapsed().as_secs()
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
    pub(crate) fn is_ready(&self) -> bool {
        matches!(self, ModelState::Ready)
    }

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

pub use crate::runtime::{Backend, DeviceRequest, LoadTarget};

/// Fixed per-session CUDA memory overhead added to the weight estimate (bytes).
pub const CUDA_SESSION_OVERHEAD_BYTES: u64 = 512 * 1024 * 1024;
/// VRAM kept free on each device for the driver and other processes (bytes).
pub const CUDA_VRAM_RESERVE_BYTES: u64 = 512 * 1024 * 1024;

pub struct SlotInner {
    pub state: ModelState,
    /// Resident backend sessions for this model. Non-empty when `state` is `Ready`; the first
    /// entry is the primary replica created at load time, further entries are replicas added
    /// on demand when concurrent requests contend for the model.
    pub replicas: Vec<Arc<Replica>>,
    /// Estimated VRAM of one replica (0 for CPU models).
    pub vram_bytes: u64,
    /// Device the replicas run on (`None` when idle or on CPU).
    pub device: Option<crate::runtime::BackendDevice>,
    /// Number of replica expansions currently in progress.
    pub replicas_loading: usize,
    /// Last transient load failure; cleared when a load starts again.
    pub load_error: Option<String>,
    /// Consecutive on-demand replica expansion failures.
    pub replica_failures: u32,
    /// Earliest time another expansion may be attempted after failures (backoff).
    pub replica_retry_at: Option<Instant>,
    /// Monotonic id of the current/last primary load attempt (bumped when an attempt starts).
    /// Waiters capture it so requests arriving during a failed attempt report `ENGINE_UNAVAILABLE`
    /// while later requests may trigger a new attempt.
    pub generation: u64,
    /// Set by `UnloadModel`; the slot was removed from the registry but may still serve
    /// in-flight requests using the registration snapshot they leased.
    pub unloaded: bool,
    /// Set once deferred resource cleanup for an unloaded slot has run.
    pub cleaned: bool,
    /// Requests currently waiting for a free replica of this model, ordered by priority
    /// (see [`waiter_precedes`]).
    pub waiters: Vec<Waiter>,
    /// Batch waiting entries for dynamic-batch models (parallel to `waiters`, keyed by waiter
    /// sequence number). Only present when the model graph is batchable and cross-request
    /// batching is enabled.
    pub batch_entries: Vec<Arc<BatchEntry>>,
}

pub struct ModelSlot {
    pub model_id: String,
    pub sha256: String,
    pub key_semantics: Value,
    pub manifest: Manifest,
    pub graph: crate::onnx_check::GraphInfo,
    /// Model input/output precision fixed at registration from the ONNX graph; kept in terminal
    /// error states as well.
    pub precision: crate::manifest::Precision,
    pub onnx_path: PathBuf,
    pub persist_dir: PathBuf,
    pub inner: Mutex<SlotInner>,
    pub cv: Condvar,
    /// Leases held by accepted requests (including readiness waits and `Submit`) and background
    /// replica builds. Acquired under `inner` before unload can mark the slot, released on drop.
    pub in_flight: AtomicUsize,
    /// Last use time in monotonic seconds since process start (LRU ordering). Updated with
    /// relaxed atomics and at most once per second, so the hot path does not write under a lock.
    pub last_used: AtomicU64,
    /// Per-waiter wake events of requests queued for a replica, keyed by waiter sequence number.
    /// Guarded separately from `inner` so cancellation can wake waiters without the slot lock.
    pub wait_events: Mutex<BTreeMap<u64, Arc<WaiterEvent>>>,
    /// Fast-path flag set when the slot is unloaded and waits for deferred cleanup; cleared once
    /// cleanup has run. Lets lease drops and cleanup calls skip the slot lock while registered.
    pub needs_cleanup: AtomicBool,
    /// Identity (size, mtime) of the `model.onnx` file whose SHA-256 digest was fully verified.
    /// A later load may skip re-hashing only while the file on disk still has this identity.
    pub verified_onnx: Mutex<Option<VerifiedOnnx>>,
}

/// File identity of an `model.onnx` whose SHA-256 was verified by a full read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedOnnx {
    pub len: u64,
    pub mtime: Option<std::time::SystemTime>,
}

impl ModelSlot {
    /// Current identity of the model file at `path`, or `None` if it cannot be stat'ed.
    pub fn onnx_stamp(path: &std::path::Path) -> Option<VerifiedOnnx> {
        let meta = std::fs::metadata(path).ok()?;
        Some(VerifiedOnnx { len: meta.len(), mtime: meta.modified().ok() })
    }

    /// Record that the model file was fully verified with identity `stamp`.
    pub fn mark_onnx_verified(&self, stamp: VerifiedOnnx) {
        *lock(&self.verified_onnx) = Some(stamp);
    }

    /// True when `stamp` matches the identity of the last fully verified model file.
    pub fn is_onnx_verified(&self, stamp: &VerifiedOnnx) -> bool {
        lock(&self.verified_onnx).as_ref() == Some(stamp)
    }
}

/// Wake event of one queued waiter so releases and queue changes can wake a single waiter.
#[derive(Debug)]
pub struct WaiterEvent {
    notified: Mutex<bool>,
    cv: Condvar,
}

impl WaiterEvent {
    pub(crate) fn new() -> Arc<Self> {
        Arc::new(Self { notified: Mutex::new(false), cv: Condvar::new() })
    }

    /// Mark the event notified (persisting until the waiter consumes it) and wake its waiter.
    pub(crate) fn notify(&self) {
        {
            let mut notified = lock(&self.notified);
            *notified = true;
        }
        self.cv.notify_all();
    }

    /// Sleep until notified or `timeout` elapses; consume a pending notification.
    pub(crate) fn wait(&self, timeout: Duration) {
        let mut notified = lock(&self.notified);
        if !*notified {
            let (guard, _) = self.cv.wait_timeout(notified, timeout).unwrap_or_else(|p| p.into_inner());
            notified = guard;
        }
        *notified = false;
    }
}

impl ModelSlot {
    /// Wake every waiter of this slot: the shared condvar (state/load waits) and each queued
    /// replica waiter's own wake event.
    pub(crate) fn notify_waiters(&self) {
        let events: Vec<Arc<WaiterEvent>> = lock(&self.wait_events).values().cloned().collect();
        self.cv.notify_all();
        for ev in events {
            ev.notify();
        }
    }

    /// Wake the waiter registered under `seq`, if it is still queued.
    pub(crate) fn notify_waiter(&self, seq: u64) {
        let event = lock(&self.wait_events).get(&seq).cloned();
        if let Some(ev) = event {
            ev.notify();
        }
    }
}

impl ModelSlot {
    pub fn state(&self) -> ModelState {
        lock(&self.inner).state.clone()
    }

    /// Record a use of this slot; a relaxed read/write that only stores when the second changed.
    pub fn touch_last_used(&self) {
        let now = lru_now();
        if self.last_used.load(Ordering::Relaxed) < now {
            self.last_used.store(now, Ordering::Relaxed);
        }
    }
}

pub struct ModelResponse {
    pub model_id: String,
    pub sha256: String,
    pub family: String,
    pub task_type: Task,
    pub profile_version: String,
    pub params: BTreeMap<String, ParamValue>,
    pub labels: Vec<String>,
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
    /// Wakes the active async `Collect` stream when the collection changes (new accepted
    /// request, seal, terminal result) or shutdown begins.
    pub notify: Arc<tokio::sync::Notify>,
}

/// Per-device placement state: VRAM budget and what is currently committed to the device.
pub struct DeviceBudget {
    /// Estimated total bytes of the device.
    pub total_bytes: u64,
    /// Estimated bytes of resident (ready or loading) sessions on the device.
    pub committed_bytes: u64,
    /// Number of resident sessions on the device.
    pub sessions: usize,
}

/// Placement / residency policy derived from the environment.
#[derive(Debug, Clone)]
pub struct ResidencyPolicy {
    /// Maximum number of resident models (`VLENY_MAX_RESIDENT_MODELS`, 0 = unlimited).
    pub max_resident_models: usize,
    /// Maximum resident sessions per model (`VLENY_MODEL_REPLICAS`, default 2).
    pub max_replicas: usize,
    /// Fraction of device VRAM used as the budget (`VLENY_VRAM_BUDGET_FRACTION`, default 0.85).
    pub vram_budget_fraction: f64,
    /// Idle lifetime of non-primary replicas before release (`VLENY_REPLICA_IDLE_TTL_MS`,
    /// default 60 s, 0 = disabled).
    pub replica_idle_ttl: Option<Duration>,
    /// Automatically reload a model after a terminal `Backend` failure
    /// (`VLENY_MODEL_SELF_HEAL=1`, default disabled).
    pub model_self_heal: bool,
    /// Maximum automatic reload attempts per model (`VLENY_MODEL_SELF_HEAL_MAX_RETRIES`,
    /// default 1, 0 = no automatic reloads).
    pub model_self_heal_max_retries: u32,
}

impl ResidencyPolicy {
    pub fn from_env() -> Self {
        let max_resident_models = std::env::var("VLENY_MAX_RESIDENT_MODELS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(0);
        let max_replicas = std::env::var("VLENY_MODEL_REPLICAS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|v| *v > 0)
            .unwrap_or(2);
        let vram_budget_fraction = std::env::var("VLENY_VRAM_BUDGET_FRACTION")
            .ok()
            .and_then(|v| v.trim().parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v > 0.0 && *v <= 1.0)
            .unwrap_or(0.85);
        let replica_idle_ttl = parse_replica_idle_ttl(std::env::var("VLENY_REPLICA_IDLE_TTL_MS").ok().as_deref());
        let model_self_heal =
            parse_model_self_heal(std::env::var("VLENY_MODEL_SELF_HEAL").ok().as_deref());
        let model_self_heal_max_retries = parse_model_self_heal_max_retries(
            std::env::var("VLENY_MODEL_SELF_HEAL_MAX_RETRIES").ok().as_deref(),
        );
        Self {
            max_resident_models,
            max_replicas,
            vram_budget_fraction,
            replica_idle_ttl,
            model_self_heal,
            model_self_heal_max_retries,
        }
    }

    /// VRAM budget for a device with `total` bytes.
    pub fn device_budget(&self, total: u64) -> u64 {
        if total == 0 {
            return 0;
        }
        let scaled = (total as f64 * self.vram_budget_fraction) as u64;
        scaled.saturating_sub(CUDA_VRAM_RESERVE_BYTES)
    }
}

/// Pending automatic reload of a model that entered a terminal `Backend` error while
/// `VLENY_MODEL_SELF_HEAL=1`.
pub(crate) struct SelfHealPlan {
    slot: std::sync::Weak<ModelSlot>,
    /// Number of automatic reloads scheduled for this terminal episode; the pending reload is
    /// the `attempts`-th one.
    attempts: u32,
    /// Earliest time the pending automatic reload may start.
    retry_at: Instant,
    /// Last terminal backend error message of this episode; restored if a claimed reload has
    /// to be rolled back before it could run.
    message: String,
}

impl SelfHealPlan {
    /// True when this plan belongs to the live `slot` instance (not a stale or removed one).
    fn is_for(&self, slot: &Arc<ModelSlot>) -> bool {
        self.slot.upgrade().is_some_and(|s| Arc::ptr_eq(&s, slot))
    }
}

pub struct Engine {
    pub models: RwLock<BTreeMap<String, Arc<ModelSlot>>>,
    pub collections: Mutex<BTreeMap<String, Arc<CollectionSlot>>>,
    pub shm: Mutex<ShmRegistry>,
    pub store_dir: PathBuf,
    pub policy: ResidencyPolicy,
    pub backend_name: String,
    pub device_request: DeviceRequest,
    /// Actual device of the most recently loaded backend (`None` until a session exists or
    /// the backend was explicitly pinned to CPU).
    pub active_device: Mutex<Option<crate::runtime::BackendDevice>>,
    /// Serializes registration and unload so two concurrent LoadModel/UnloadModel calls for the
    /// same model_id cannot interleave their persistence writes.
    pub registry_lock: Mutex<()>,
    /// Serializes residency changes (loading sessions, adding replicas, evicting) so VRAM
    /// budget checks and placement decisions see a consistent set of resident sessions.
    pub residency_lock: Mutex<()>,
    /// One lazy worker per engine: creating sessions is serialized by `residency_lock` anyway.
    replica_worker: Mutex<Option<std::sync::mpsc::Sender<residency::ReplicaExpansion>>>,
    /// Committed VRAM estimate per CUDA ordinal for sessions currently loading or resident.
    pub device_committed: Mutex<BTreeMap<usize, u64>>,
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
    /// Bounds accepted-but-unfinished `InferStream` frames across all streams.
    pub global_stream_frames: Arc<tokio::sync::Semaphore>,
    /// Number of accepted unary `Infer` requests not yet completed.
    pub infer_inflight: AtomicUsize,
    /// Wall-clock deadline of the graceful shutdown drain (`None` until shutdown starts).
    pub shutdown_deadline: Mutex<Option<Instant>>,
    /// Number of accepted blocking tasks still running (for shutdown drain).
    pub work_count: AtomicUsize,
    /// Wakes `wait_work_idle` when a task finishes.
    pub work_notify: tokio::sync::Notify,
    /// Maximum merged items in one cross-request dynamic batch (`VLENY_BATCH_MAX_ITEMS`,
    /// default 64, 0 disables cross-request batching). Resolved when the engine is created.
    pub batch_max_items: AtomicUsize,
    /// Number of cross-request batches executed (more than one request merged into one run).
    pub batch_executions: AtomicU64,
    /// Monotonic milliseconds since process start at which the next collection expiry scan is
    /// due (`0` = scan on the next call). Throttles full scans of `collections`.
    pub collection_expire_next_ms: AtomicU64,
    /// Pending self-heal reload plans keyed by model_id (`VLENY_MODEL_SELF_HEAL=1`). Mutated
    /// only while the target slot's `inner` lock is held (slot lock → plans lock). Each plan
    /// holds a weak reference so a stale plan never applies to a later registration of the
    /// same model_id.
    self_heal_plans: Mutex<BTreeMap<String, SelfHealPlan>>,
    /// Serializes [`Engine::run_self_heal_tick`] calls so a plan is never claimed twice.
    self_heal_tick: Mutex<()>,
}

/// Counts one accepted blocking task until dropped; brackets shutdown drain waits.
pub struct WorkGuard {
    pub(super) engine: Arc<Engine>,
}

impl Drop for WorkGuard {
    fn drop(&mut self) {
        self.engine.work_count.fetch_sub(1, Ordering::SeqCst);
        self.engine.work_notify.notify_waiters();
    }
}

/// Graceful shutdown drain budget (`VLENY_SHUTDOWN_GRACE_MS`, default 5000 ms).
pub fn shutdown_grace() -> Duration {
    let ms = std::env::var("VLENY_SHUTDOWN_GRACE_MS")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_SHUTDOWN_GRACE_MS);
    Duration::from_millis(ms)
}

/// Cooperative cancellation token shared between an RPC handler and its blocking work.
/// Cloning is cheap (one `Arc` refcount bump) and shares the same cancellation state (used to
/// hand a token to a batch leader that executes waiting requests on their behalf).
#[derive(Clone)]
pub struct CancelToken {
    inner: Arc<CancelInner>,
}

struct CancelInner {
    cancelled: AtomicBool,
    notify: tokio::sync::Notify,
    /// Slots whose queued waiters this token wakes on cancellation.
    slots: Mutex<Vec<std::sync::Weak<ModelSlot>>>,
}

impl CancelToken {
    /// Creates a token with a single heap allocation; callers hold `CancelToken` by value and
    /// clone it to share state (no outer `Arc` wrapper).
    pub fn new() -> Self {
        Self {
            inner: Arc::new(CancelInner {
                cancelled: AtomicBool::new(false),
                notify: tokio::sync::Notify::new(),
                slots: Mutex::new(Vec::new()),
            }),
        }
    }

    /// Register `slot` so its waiters are woken when this token cancels, allowing event-driven
    /// waits to observe cancellation instead of polling. Registered once per slot.
    pub(crate) fn watch_slot(&self, slot: &Arc<ModelSlot>) {
        let mut slots = lock(&self.inner.slots);
        if slots.iter().filter_map(std::sync::Weak::upgrade).any(|s| Arc::ptr_eq(&s, slot)) {
            return;
        }
        slots.push(Arc::downgrade(slot));
    }

    pub fn cancel(&self) {
        if !self.inner.cancelled.swap(true, Ordering::SeqCst) {
            self.inner.notify.notify_waiters();
            let slots: Vec<Arc<ModelSlot>> =
                lock(&self.inner.slots).iter().filter_map(std::sync::Weak::upgrade).collect();
            for slot in slots {
                slot.notify_waiters();
            }
        }
    }

    pub fn is_cancelled(&self) -> bool {
        self.inner.cancelled.load(Ordering::SeqCst)
    }

    /// Resolves once the token is cancelled.
    pub async fn cancelled(&self) {
        if self.is_cancelled() {
            return;
        }
        let notified = self.inner.notify.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        if self.is_cancelled() {
            return;
        }
        notified.await;
    }
}

impl Default for CancelToken {
    fn default() -> Self {
        Self::new()
    }
}

pub(crate) fn check_cancelled(cancel: Option<&CancelToken>) -> CResult<()> {
    if cancel.is_some_and(CancelToken::is_cancelled) {
        return Err(CErr::new(Code::EngineUnavailable, "request cancelled"));
    }
    Ok(())
}


pub(super) static REQ_COUNTER: AtomicU64 = AtomicU64::new(0);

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

pub(crate) fn model_dir_name(model_id: &str) -> String {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    h.update(model_id.as_bytes());
    h.update([0u8]);
    hex::encode(&h.finalize()[..16])
}

fn is_canonical_model_hash(s: &str) -> bool {
    s.len() == 32 && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn is_digits(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit())
}

/// True when `name` is a directory name produced by `register_model`: the canonical 32-hex
/// hash or a sibling `{hash}-{pid}-{counter}` name.
pub(crate) fn is_engine_store_dir_name(name: &str) -> bool {
    let mut parts = name.split('-');
    let Some(hash) = parts.next() else { return false };
    if !is_canonical_model_hash(hash) {
        return false;
    }
    match (parts.next(), parts.next(), parts.next()) {
        (None, None, None) => true,
        (Some(pid), Some(counter), None) => is_digits(pid) && is_digits(counter),
        _ => false,
    }
}

/// True when `name` is a store directory name owned by `model_id`: the canonical
/// `model_dir_name(model_id)` or a supported `{hash}-{pid}-{counter}` sibling.
pub(crate) fn is_engine_store_dir_name_for(name: &str, model_id: &str) -> bool {
    let canonical = model_dir_name(model_id);
    is_engine_store_dir_name(name) && name.split('-').next() == Some(canonical.as_str())
}

/// True when `name` is a hidden staging/tombstone directory name this engine generated:
/// `.tmp-{canonical_hash}-{pid}-{counter}` (registration temp dir) or the historical
/// `.trash-{store_dir_name}-{pid}-{counter}` unload tombstone.
pub(crate) fn is_engine_temp_dir_name(name: &str) -> bool {
    if let Some(rest) = name.strip_prefix(".tmp-") {
        let mut parts = rest.rsplitn(3, '-');
        return match (parts.next(), parts.next(), parts.next()) {
            (Some(counter), Some(pid), Some(hash)) => {
                is_digits(counter) && is_digits(pid) && is_canonical_model_hash(hash)
            }
            _ => false,
        };
    }
    if let Some(rest) = name.strip_prefix(".trash-") {
        let mut parts = rest.rsplitn(3, '-');
        return match (parts.next(), parts.next(), parts.next()) {
            (Some(counter), Some(pid), Some(store)) => {
                is_digits(counter) && is_digits(pid) && is_engine_store_dir_name(store)
            }
            _ => false,
        };
    }
    false
}

fn is_engine_store_file_name(name: &str) -> bool {
    matches!(name, "model.onnx" | "meta.json" | "package.vlenym")
}

/// True when `name` is a temporary sibling file produced by `write_atomic`:
/// `.{store_file}.tmp-{pid}-{counter}`.
fn is_engine_atomic_temp_file_name(name: &str) -> bool {
    let Some(rest) = name.strip_prefix('.') else { return false };
    let Some((base, suffix)) = rest.split_once(".tmp-") else { return false };
    if !is_engine_store_file_name(base) {
        return false;
    }
    let mut parts = suffix.split('-');
    match (parts.next(), parts.next(), parts.next()) {
        (Some(pid), Some(counter), None) => is_digits(pid) && is_digits(counter),
        _ => false,
    }
}

/// True when `d` is a directory containing only regular files this engine writes into a model
/// store or staging directory (store files plus atomic temp siblings) and at least one store
/// file. Unknown files (including hidden ones), subdirectories, links and traversal failures
/// make the directory unrecognized.
pub(crate) fn looks_like_engine_dir(d: &Path) -> bool {
    let Ok(rd) = std::fs::read_dir(d) else { return false };
    let mut saw_known = false;
    for e in rd {
        let Ok(e) = e else { return false };
        let name = e.file_name();
        let Some(name) = name.to_str() else { return false };
        let Ok(meta) = std::fs::symlink_metadata(e.path()) else { return false };
        if !meta.file_type().is_file() {
            return false;
        }
        if is_engine_store_file_name(name) {
            saw_known = true;
        } else if !is_engine_atomic_temp_file_name(name) {
            return false;
        }
    }
    saw_known
}

/// A request's registration snapshot: keeps `slot.in_flight` incremented for the request's whole
/// lifetime, including waiting for automatic readiness and until its terminal result is produced.
/// Dropping it may run deferred cleanup for an unloaded slot.
pub struct SlotLease {
    pub(super) engine: Arc<Engine>,
    pub(super) slot: Arc<ModelSlot>,
}

impl SlotLease {
    pub fn slot(&self) -> &Arc<ModelSlot> {
        &self.slot
    }
}

impl Drop for SlotLease {
    fn drop(&mut self) {
        let prev = self.slot.in_flight.fetch_sub(1, Ordering::SeqCst);
        debug_assert!(prev > 0);
        // Plain requests only decrement a counter that no waiter blocks on; only an unloaded
        // slot needs deferred cleanup (which wakes its own waiters).
        if self.slot.needs_cleanup.load(Ordering::SeqCst) {
            self.engine.cleanup_unloaded_if_idle(&self.slot);
        }
    }
}

/// Check cancellation, request deadline and shutdown drain deadline before/during waiting.
pub(crate) fn check_wait_abort(
    engine: &Engine,
    cancel: Option<&CancelToken>,
    deadline: Option<Instant>,
) -> CResult<()> {
    check_cancelled(cancel)?;
    if deadline.is_some_and(|d| Instant::now() >= d) {
        return Err(CErr::new(Code::EngineUnavailable, "request deadline exceeded while waiting"));
    }
    if engine.shutdown_expired() {
        return Err(CErr::new(Code::EngineUnavailable, "server shutdown drain deadline exceeded"));
    }
    Ok(())
}

/// Condvar wait budget: bounded by the fixed cap, the request deadline and the shutdown drain
/// deadline.
pub(crate) fn wait_budget(engine: &Engine, deadline: Option<Instant>, cap: Duration) -> Duration {
    let now = Instant::now();
    let mut d = cap;
    if let Some(sd) = engine.shutdown_deadline() {
        let rem = sd.saturating_duration_since(now);
        d = d.min(rem);
    }
    if let Some(dl) = deadline {
        let rem = dl.saturating_duration_since(now);
        d = d.min(rem);
    }
    d
}

pub use execute::{
    execute_bound, execute_prepared, execute_validated_bound, SnapshotItem, SnapshotStorage, PayloadSnapshot,
    snapshot_payloads, snapshot_to_request,
};
pub use prepare::{
    color_from_proto, img_format_from_proto, prepare_bound, validate_and_prepare, validate_bound_request,
    validate_request_level, PreparedItem, PreparedRequest, ShmLease,
};
pub use registry::{json_values_equal, manifest_to_value, open_package_file, read_package_file};
pub use residency::{estimate_model_vram, LoadFail};
pub use scheduler::{
    is_queue_head, waiter_precedes, BatchEntry, Replica, ReplicaGuard, Waiter, DEFAULT_TENSOR_SCRATCH_MAX_BYTES,
    WAITER_AGING_MS,
};
pub use residency::{bind_model, ModelBinding};

pub(crate) use execute::{
    decode_items_offset, map_outputs, preprocess_batch, preprocess_workers,
    run_inference, run_session, RawSessionOutputs, RunOutput,
};
pub(crate) use prepare::{check_shm_static, release_occupancy, shm_read_error};
pub(crate) use residency::{
    empty_graph, make_model_response, persisted_graph, placeholder_manifest,
};
#[cfg(test)]
pub(crate) use execute::preprocess_worker_count;
pub(crate) use scheduler::with_scratch;
