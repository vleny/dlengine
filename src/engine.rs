//! Engine core: model registry, lifecycle, validation and inference pipeline.

use crate::decode::{self, Params as DecodeParams, RawOutputs};
use crate::err::{CErr, CResult, Code};
use crate::geom;
use crate::imaging::{self, ImgFormat};
use crate::manifest::{ColorFormat, Manifest, ParamValue, Task};
use crate::pb;
use crate::shm::{ReadError, ShmRegistry};
use crate::vlenym;
use ort::value::DynValue;
use serde_json::Value;
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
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
/// Maximum number of accepted-but-unfinished `InferStream` frames on one stream.
pub const MAX_STREAM_FRAMES: usize = 64;
/// Maximum number of accepted-but-unfinished `InferStream` frames across all streams.
pub const MAX_GLOBAL_STREAM_FRAMES: usize = 1024;
/// Default graceful shutdown drain budget in milliseconds (`VLENY_SHUTDOWN_GRACE_MS`).
pub const DEFAULT_SHUTDOWN_GRACE_MS: u64 = 5_000;
/// Default idle lifetime of non-primary replicas (`VLENY_REPLICA_IDLE_TTL_MS`, 0 = disabled).
pub const DEFAULT_REPLICA_IDLE_TTL_MS: u64 = 60_000;
/// First retry delay after a failed on-demand replica expansion; doubles per consecutive
/// failure up to [`MAX_REPLICA_BACKOFF_MS`].
pub const BASE_REPLICA_BACKOFF_MS: u64 = 1_000;
/// Upper bound of the replica expansion backoff delay.
pub const MAX_REPLICA_BACKOFF_MS: u64 = 30_000;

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

fn replica_idle_expired(idle_since: Option<Instant>, now: Instant, ttl: Duration) -> bool {
    idle_since.is_some_and(|t| now.saturating_duration_since(t) >= ttl)
}

/// Lock a std mutex, recovering the guard if an earlier holder panicked so one panic cannot
/// poison every later request. Recovery is logged so a poisoned lock is never silently ignored.
pub fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    match m.lock() {
        Ok(g) => g,
        Err(p) => {
            eprintln!("dlengine: recovered poisoned mutex `{}`", std::any::type_name::<T>());
            p.into_inner()
        }
    }
}

/// Lock a std RwLock for reading, recovering the guard if an earlier writer panicked.
pub fn read_lock<T>(m: &RwLock<T>) -> std::sync::RwLockReadGuard<'_, T> {
    match m.read() {
        Ok(g) => g,
        Err(p) => {
            eprintln!("dlengine: recovered poisoned rwlock `{}` (read)", std::any::type_name::<T>());
            p.into_inner()
        }
    }
}

/// Lock a std RwLock for writing, recovering the guard if an earlier writer panicked.
pub fn write_lock<T>(m: &RwLock<T>) -> std::sync::RwLockWriteGuard<'_, T> {
    match m.write() {
        Ok(g) => g,
        Err(p) => {
            eprintln!("dlengine: recovered poisoned rwlock `{}` (write)", std::any::type_name::<T>());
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
    eprintln!("dlengine: panic during {stage} for model `{model_id}` (request `{request_id}`): {message}");
}

const STAGE_PREPROCESS: u8 = 0;
const STAGE_INFER: u8 = 1;
const STAGE_POSTPROCESS: u8 = 2;
const STAGE_REQUEST: u8 = 3;

fn stage_name(stage: u8) -> &'static str {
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
    static STAGE_PANIC_LOGGED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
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
fn stage_guard<T>(model_id: &str, request_id: &str, stage: u8, f: impl FnOnce() -> T) -> T {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(v) => v,
        Err(payload) => {
            log_panic(model_id, request_id, stage_name(stage), panic_payload_message(payload.as_ref()));
            STAGE_PANIC_LOGGED.with(|f| f.set(true));
            std::panic::resume_unwind(payload);
        }
    }
}

fn process_start() -> Instant {
    static START: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    *START.get_or_init(Instant::now)
}

/// Monotonic seconds since process start used for LRU ordering.
fn lru_now() -> u64 {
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
    fn is_ready(&self) -> bool {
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

/// A request waiting for a free replica; priority is derived from its gRPC deadline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Waiter {
    pub seq: u64,
    pub arrived: Instant,
    pub deadline: Option<Instant>,
}

/// Waiters that have waited at least this long are aged into the highest priority class
/// (served FIFO) so deadline-bearing requests cannot starve them indefinitely.
pub const WAITER_AGING_MS: u64 = 1_000;

fn next_waiter_seq() -> u64 {
    static SEQ: AtomicU64 = AtomicU64::new(1);
    SEQ.fetch_add(1, Ordering::Relaxed)
}

/// Priority class: 0 = aged (starving, FIFO), 1 = has a deadline (EDF), 2 = no deadline (FIFO).
fn waiter_class(w: &Waiter, now: Instant) -> u8 {
    if now.saturating_duration_since(w.arrived) >= Duration::from_millis(WAITER_AGING_MS) {
        0
    } else if w.deadline.is_some() {
        1
    } else {
        2
    }
}

/// True when `a` should be served before `b`. Aged waiters first (FIFO), then deadline-bearing
/// waiters by earliest deadline (ties and no-deadline waiters by arrival order).
pub fn waiter_precedes(a: &Waiter, b: &Waiter, now: Instant) -> bool {
    let (ca, cb) = (waiter_class(a, now), waiter_class(b, now));
    if ca != cb {
        return ca < cb;
    }
    if ca == 1 {
        if let (Some(da), Some(db)) = (a.deadline, b.deadline) {
            if da != db {
                return da < db;
            }
        }
    }
    a.seq < b.seq
}

/// True when `me` is the highest-priority waiter in `waiters` (or the only one).
pub fn is_queue_head(waiters: &[Waiter], me: &Waiter, now: Instant) -> bool {
    waiters.iter().all(|w| w.seq == me.seq || !waiter_precedes(w, me, now))
}

/// Removes the waiter from the slot queue when its request stops waiting (success, timeout,
/// cancellation or error) and wakes the next waiter.
struct WaiterGuard {
    slot: Arc<ModelSlot>,
    seq: u64,
}

impl Drop for WaiterGuard {
    fn drop(&mut self) {
        {
            let mut inner = lock(&self.slot.inner);
            inner.waiters.retain(|w| w.seq != self.seq);
            inner.batch_entries.retain(|e| e.waiter.seq != self.seq);
        }
        self.slot.cv.notify_all();
    }
}

/// A request waiting in the replica queue of a dynamic-batch model. The queue head claims its
/// replica and may merge this request with other waiting requests into one batched run; the
/// request thread waits on `cv` until the entry result is delivered.
pub struct BatchEntry {
    waiter: Waiter,
    request_id: String,
    cancel: Option<CancelToken>,
    start: Instant,
    /// True once a leader has taken `request`; the waiting thread then waits for `result`
    /// instead of competing for a replica. Only mutated while `slot.inner` is locked.
    claimed: AtomicBool,
    state: Mutex<BatchEntryState>,
    cv: Condvar,
}

struct BatchEntryState {
    /// Prepared request, taken by the leader that claims this entry.
    request: Option<PreparedRequest>,
    /// Terminal result (or error) delivered by the leader / RAII guard.
    result: Option<CResult<pb::InferResult>>,
}

/// One claimed request participating in a cross-request batch.
struct BatchMember {
    entry: Arc<BatchEntry>,
    request: PreparedRequest,
    /// Item offset of this member's items in the merged input tensor.
    offset: usize,
    preprocess_ns: u64,
    /// True once a result (or error) was delivered or the member was removed from the batch.
    delivered: bool,
}

/// Owns the claimed members of a batch. If the leader thread unwinds (panic) before delivering
/// results, dropping this guard wakes every unfinished member with an error so no waiting thread
/// blocks forever.
struct BatchDelivery {
    leader_entry: Arc<BatchEntry>,
    members: Vec<BatchMember>,
}

impl BatchDelivery {
    fn deliver(&mut self, idx: usize, result: CResult<pb::InferResult>) {
        let m = &mut self.members[idx];
        if m.delivered {
            return;
        }
        m.delivered = true;
        deliver_entry(&m.entry, result);
    }

    fn deliver_all_err(&mut self, err: &CErr) {
        for i in 0..self.members.len() {
            self.deliver(i, Err(err.clone()));
        }
    }

}

impl Drop for BatchDelivery {
    fn drop(&mut self) {
        let fallback = || CErr::new(Code::EngineUnavailable, "inference panicked");
        for m in &mut self.members {
            if !m.delivered {
                m.delivered = true;
                deliver_entry(&m.entry, Err(fallback()));
            }
        }
        let leader_done = self.members.first().is_some_and(|m| m.delivered);
        if !leader_done {
            deliver_entry(&self.leader_entry, Err(fallback()));
        }
    }
}

/// Result of claiming the queue head's replica and assembling a cross-request batch.
enum BatchPlan {
    /// No member could be included (the leader itself aborted); its error is already delivered.
    Empty,
    /// Only the leader participates: run the existing single-request path.
    Single(BatchMember),
    /// At least one claimed member (possibly the leader plus others) executes as one batch.
    Batch(BatchDelivery),
}

enum AcquireOutcome {
    Replica(ReplicaGuard),
    /// Another leader claimed this request's batch entry; wait for its result instead.
    ClaimedByBatch,
}

/// Set the terminal result of a batch entry and wake its waiting thread.
fn deliver_entry(entry: &BatchEntry, result: CResult<pb::InferResult>) {
    let mut state = lock(&entry.state);
    if state.result.is_none() {
        state.result = Some(result);
    }
    drop(state);
    entry.cv.notify_all();
}

/// Block until the leader that claimed `entry` delivers its result.
fn wait_entry_result(entry: &BatchEntry) -> CResult<pb::InferResult> {
    let mut state = lock(&entry.state);
    while state.result.is_none() {
        state = entry.cv.wait(state).unwrap_or_else(|p| p.into_inner());
    }
    state.result.take().expect("batch entry result is set")
}

pub struct ModelSlot {
    pub model_id: String,
    pub sha256: String,
    pub key_semantics: Value,
    pub manifest: Manifest,
    pub graph: crate::onnx_check::GraphInfo,
    pub onnx_path: PathBuf,
    pub persist_dir: PathBuf,
    pub inner: Mutex<SlotInner>,
    pub cv: Condvar,
    /// Number of accepted requests that still hold a lease on this slot (including requests
    /// waiting for automatic readiness and accepted `Submit` requests). Only mutated while the
    /// engine registry lock is held for acquisition, or by lease drops.
    pub in_flight: AtomicUsize,
    /// Last use time in monotonic seconds since process start (LRU ordering). Updated with
    /// relaxed atomics and at most once per second, so the hot path does not write under a lock.
    pub last_used: AtomicU64,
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
    pub cv: Condvar,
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
        Self { max_resident_models, max_replicas, vram_budget_fraction, replica_idle_ttl }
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
}

/// Counts one accepted blocking task until dropped; brackets shutdown drain waits.
pub struct WorkGuard {
    engine: Arc<Engine>,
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
/// Cloning is cheap and shares the same cancellation state (used to hand a token to a batch
/// leader that executes waiting requests on their behalf).
#[derive(Clone)]
pub struct CancelToken {
    inner: Arc<CancelInner>,
}

struct CancelInner {
    cancelled: AtomicBool,
    notify: tokio::sync::Notify,
}

impl CancelToken {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            inner: Arc::new(CancelInner {
                cancelled: AtomicBool::new(false),
                notify: tokio::sync::Notify::new(),
            }),
        })
    }

    pub fn cancel(&self) {
        if !self.inner.cancelled.swap(true, Ordering::SeqCst) {
            self.inner.notify.notify_waiters();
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

fn check_cancelled(cancel: Option<&CancelToken>) -> CResult<()> {
    if cancel.is_some_and(CancelToken::is_cancelled) {
        return Err(CErr::new(Code::EngineUnavailable, "request cancelled"));
    }
    Ok(())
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

/// True when `name` is a directory name produced by `register_model`: the canonical 32-hex
/// hash or a sibling `{hash}-{pid}-{counter}` name.
fn is_engine_store_dir_name(name: &str) -> bool {
    let mut parts = name.split('-');
    let Some(hash) = parts.next() else { return false };
    let hash_ok = hash.len() == 32
        && hash.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
    if !hash_ok {
        return false;
    }
    let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    match (parts.next(), parts.next(), parts.next()) {
        (None, None, None) => true,
        (Some(pid), Some(counter), None) => digits(pid) && digits(counter),
        _ => false,
    }
}

/// True when a directory contains at least one known store file and nothing this engine does
/// not write into a model store directory.
fn looks_like_engine_dir(d: &Path) -> bool {
    let Ok(rd) = std::fs::read_dir(d) else { return false };
    let mut saw_known = false;
    for e in rd.flatten() {
        let n = e.file_name();
        let n = n.to_string_lossy();
        if n == "model.onnx" || n == "meta.json" || n == "package.vlenym" {
            saw_known = true;
        } else if !n.starts_with('.') {
            return false;
        }
    }
    saw_known
}

fn write_atomic(path: &Path, data: &[u8]) -> std::io::Result<()> {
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
        f.sync_all()?;
        drop(f);
        std::fs::rename(&tmp, path)
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    result
}

/// Read a local model package path, enforcing the 4 GiB package cap before allocating.
pub fn read_package_file(p: &str) -> CResult<Vec<u8>> {
    use std::io::Read;
    let oom = || CErr::new(Code::EngineUnavailable, format!("out of memory reading package `{p}`"));
    let mut f = std::fs::File::open(p)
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
        buf.try_reserve(n).map_err(|_| oom())?;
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
            device_committed: Mutex::new(BTreeMap::new()),
            collection_bytes: AtomicUsize::new(0),
            collection_pending_bytes: AtomicUsize::new(0),
            collection_pending: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
            shutdown_notify: tokio::sync::Notify::new(),
            global_stream_frames: Arc::new(tokio::sync::Semaphore::new(MAX_GLOBAL_STREAM_FRAMES)),
            shutdown_deadline: Mutex::new(None),
            work_count: AtomicUsize::new(0),
            work_notify: tokio::sync::Notify::new(),
            batch_max_items: AtomicUsize::new(parse_batch_max_items(
                std::env::var("VLENY_BATCH_MAX_ITEMS").ok().as_deref(),
            )),
            batch_executions: AtomicU64::new(0),
        });
        engine.restore_persisted();
        engine
    }

    fn restore_persisted(self: &Arc<Self>) {
        let dir = self.store_dir.join("models");
        let Ok(rd) = std::fs::read_dir(&dir) else { return };
        // Collect complete store directories per model_id first so duplicates can be resolved
        // deterministically before any slot is built.
        struct RestoreDir {
            dir: PathBuf,
            meta: Value,
            mtime: Option<std::time::SystemTime>,
            name: String,
        }
        let mut candidates: BTreeMap<String, Vec<RestoreDir>> = BTreeMap::new();
        for e in rd.flatten() {
            let d = e.path();
            let fname = e.file_name();
            let fname = fname.to_string_lossy().into_owned();
            if fname.starts_with('.') {
                // Leftover temp persistence dir or unload tombstone from an earlier run.
                let _ = std::fs::remove_dir_all(&d);
                continue;
            }
            // Only real directories: never follow symlinks into unrelated locations.
            if !std::fs::symlink_metadata(&d).map(|m| m.is_dir()).unwrap_or(false) {
                continue;
            }
            let meta_path = d.join("meta.json");
            let incomplete = |reason: &str| {
                eprintln!("dlengine: ignoring model store dir `{fname}`: {reason}");
                if is_engine_store_dir_name(&fname) && looks_like_engine_dir(&d) {
                    if let Err(err) = std::fs::remove_dir_all(&d) {
                        eprintln!("dlengine: cannot remove incomplete model store dir `{fname}`: {err}");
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
            let mtime = std::fs::metadata(&meta_path).and_then(|m| m.modified()).ok();
            candidates.entry(model_id).or_default().push(RestoreDir { dir: d, meta, mtime, name: fname });
        }
        for (model_id, mut dirs) in candidates {
            // Deterministic conflict rule: keep the directory whose meta.json was written most
            // recently; ties are broken by directory name (descending). Losers are removed so
            // they cannot linger as unreferenced orphans.
            dirs.sort_by(|a, b| b.mtime.cmp(&a.mtime).then_with(|| b.name.cmp(&a.name)));
            let RestoreDir { dir: d, meta, name: keep_name, .. } = dirs.remove(0);
            for RestoreDir { dir: loser, name: loser_name, .. } in dirs {
                eprintln!(
                    "dlengine: duplicate model store dir for model `{model_id}`: keeping `{keep_name}`, removing `{loser_name}`"
                );
                if let Err(err) = std::fs::remove_dir_all(&loser) {
                    eprintln!("dlengine: cannot remove duplicate model store dir `{loser_name}`: {err}");
                }
            }
            let sha = meta["sha256"].as_str().unwrap_or("").to_string();
            let manifest_v = meta.get("manifest").cloned().unwrap_or(Value::Null);
            let key_sem = meta.get("key_semantics").cloned().unwrap_or(Value::Null);
            let onnx_path = d.join("model.onnx");
            // Older stores also kept an unused copy of the original archive; drop it on restore.
            let _ = std::fs::remove_file(d.join("package.vlenym"));

            let build_error = |reason: pb::ModelFailureReason, message: String, manifest: Option<Manifest>, graph: Option<crate::onnx_check::GraphInfo>| -> Arc<ModelSlot> {
                let manifest = manifest.unwrap_or_else(|| placeholder_manifest(&meta));
                let graph = graph.unwrap_or_else(empty_graph);
                Arc::new(ModelSlot {
                    model_id: model_id.clone(),
                    sha256: sha.clone(),
                    key_semantics: key_sem.clone(),
                    manifest,
                    graph,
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
                    let slot = build_error(pb::ModelFailureReason::Package, format!("persisted manifest invalid: {}", e.message), None, None);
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
                            let slot = build_error(pb::ModelFailureReason::Package, "persisted model.sha256 mismatch".into(), Some(manifest), None);
                            write_lock(&self.models).insert(model_id, slot);
                            continue;
                        }
                        g
                    }
                    Err(_) => {
                        let slot = build_error(pb::ModelFailureReason::Package, "persisted model.onnx missing".into(), Some(manifest), None);
                        write_lock(&self.models).insert(model_id, slot);
                        continue;
                    }
                }
            } else {
                match crate::onnx_check::parse_onnx_file_with_sha256(&onnx_path, &manifest) {
                    Ok(parsed) => {
                        if parsed.sha256 != sha || manifest.model_sha256 != sha {
                            let slot = build_error(pb::ModelFailureReason::Package, "persisted model.sha256 mismatch".into(), Some(manifest), None);
                            write_lock(&self.models).insert(model_id, slot);
                            continue;
                        }
                        match parsed.graph {
                            Ok(g) => g,
                            Err(e) => {
                                let slot = build_error(pb::ModelFailureReason::Package, e.message, Some(manifest), None);
                                write_lock(&self.models).insert(model_id, slot);
                                continue;
                            }
                        }
                    }
                    Err(_) => {
                        let slot = build_error(pb::ModelFailureReason::Package, "persisted model.onnx missing".into(), Some(manifest), None);
                        write_lock(&self.models).insert(model_id, slot);
                        continue;
                    }
                }
            };
            let slot = Arc::new(ModelSlot {
                model_id: model_id.clone(),
                sha256: sha.clone(),
                key_semantics: key_sem.clone(),
                manifest,
                graph,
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
            });
            write_lock(&self.models).insert(model_id, slot);
        }
    }

    /// Persist a terminal load error only while `slot` is still the registered instance for its
    /// model_id, so an unloaded (or replaced) slot cannot clobber a newer registration's state.
    fn persist_error_state(engine: &Engine, slot: &ModelSlot, reason: pb::ModelFailureReason, message: &str) {
        // Hold the registry lock across the check and the write so a concurrent `UnloadModel`
        // cannot remove the slot and its metadata while an error state is being written (which
        // would resurrect the unloaded model on the next restart).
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
            "manifest": manifest_to_value(&slot.manifest),
            "key_semantics": slot.key_semantics,
            "graph": if slot.graph.opset > 0 { Some(slot.graph.clone()) } else { None },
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
        self.shutdown.store(true, Ordering::SeqCst);
        self.shutdown_notify.notify_waiters();
        let slots: Vec<Arc<ModelSlot>> = read_lock(&self.models).values().cloned().collect();
        for slot in slots {
            slot.cv.notify_all();
        }
        let colls: Vec<Arc<CollectionSlot>> = lock(&self.collections).values().cloned().collect();
        for c in colls {
            c.cv.notify_all();
        }
        self.work_notify.notify_waiters();
    }

    pub fn shutdown_deadline(&self) -> Option<Instant> {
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

    pub fn unload_model(self: &Arc<Self>, model_id: &str) -> CResult<()> {
        if model_id.is_empty() || model_id.len() > MAX_MODEL_ID_BYTES {
            return Err(CErr::bad_path("model_id", "model_id must be non-empty and at most 256 bytes"));
        }
        let _reg = lock(&self.registry_lock);
        let removed = {
            // Removal and in-flight acquisition are serialized by `models` + `slot.inner`:
            // `lease_model` holds `models` while incrementing `in_flight`; here the slot is
            // removed and marked `unloaded` under `slot.inner` before `models` is released.
            // A request either holds a lease (in-flight, keeps executing on the snapshot) or
            // observes MODEL_NOT_LOADED.
            let mut models = write_lock(&self.models);
            let removed = models.remove(model_id);
            if let Some(slot) = &removed {
                let mut inner = lock(&slot.inner);
                inner.unloaded = true;
                slot.cv.notify_all();
            }
            removed
        };
        if let Some(slot) = removed {
            // Remove the persisted registration metadata synchronously: `restore_persisted`
            // skips directories without meta.json, so a crash before deferred deletion cannot
            // resurrect an explicitly unloaded model. In-flight requests keep reading the
            // private copy from `persist_dir`; the directory itself is deleted once idle.
            let _ = std::fs::remove_file(slot.persist_dir.join("meta.json"));
            slot.cv.notify_all();
            self.cleanup_unloaded_if_idle(&slot);
        }
        Ok(())
    }

    /// Release the resources of an unloaded slot once no in-flight request references it.
    /// Safe to call repeatedly and concurrently; cleanup runs exactly once. Skipped while a
    /// primary load is in progress (state Loading/Warming); that loader calls back here when done.
    fn cleanup_unloaded_if_idle(self: &Arc<Self>, slot: &Arc<ModelSlot>) {
        let (vram, ordinal, replicas) = {
            let mut inner = lock(&slot.inner);
            if !inner.unloaded
                || inner.cleaned
                || slot.in_flight.load(Ordering::SeqCst) != 0
                || matches!(inner.state, ModelState::Loading | ModelState::Warming)
            {
                return;
            }
            inner.cleaned = true;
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
        let _ = std::fs::remove_dir_all(&slot.persist_dir);
        slot.cv.notify_all();
    }

    pub fn register_model(self: &Arc<Self>, model_id: &str, source: SourceInput) -> CResult<ModelResponse> {
        if model_id.is_empty() || model_id.len() > MAX_MODEL_ID_BYTES {
            return Err(CErr::bad_path("model_id", "model_id must be non-empty and at most 256 bytes"));
        }
        // Terminal error check precedes package content validation.
        {
            let models = read_lock(&self.models);
            if let Some(slot) = models.get(model_id) {
                if let ModelState::Error { .. } = slot.state() {
                    return Err(CErr::new(Code::ModelFailed, format!("model `{model_id}` is in terminal MODEL_STATE_ERROR")));
                }
            }
        }
        let bytes = match source {
            SourceInput::Path(p) => {
                if p.is_empty() {
                    return Err(CErr::bad("path must be non-empty"));
                }
                // The package is copied into a private, engine-owned store; nothing references
                // the caller's path afterwards, so it is not recorded in the persisted metadata.
                read_package_file(&p)?
            }
            SourceInput::Bytes(b) => {
                if b.len() as u64 > MAX_PACKAGE_BYTES {
                    return Err(CErr::package("package", "package exceeds 4 GiB limit"));
                }
                b
            }
        };
        let vlenym::LoadedPackage { manifest, graph, model_onnx, model_sha256: sha } =
            vlenym::load_package(bytes)?;
        let key_sem = crate::manifest::key_semantics(&manifest);

        // Serialize the check-persist-register section so concurrent LoadModel/UnloadModel calls
        // for the same model_id cannot interleave their persistence writes.
        let _reg = lock(&self.registry_lock);
        {
            let models = read_lock(&self.models);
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
        let tmp_onnx = tmp_dir.join("model.onnx");
        let tmp_meta = tmp_dir.join("meta.json");
        let persist = (|| -> std::io::Result<()> {
            std::fs::create_dir_all(&tmp_dir)?;
            write_atomic(&tmp_onnx, &model_onnx)?;
            let meta = serde_json::json!({
                "model_id": model_id,
                "sha256": sha,
                "family": manifest.family,
                "task_type": manifest.task_type,
                "profile_version": manifest.profile_version,
                "manifest": manifest_to_value(&manifest),
                "key_semantics": key_sem,
                "graph": &graph,
            });
            // meta.json is written last: a dir without meta.json is an incomplete persist.
            write_atomic(&tmp_meta, meta.to_string().as_bytes())
        })();
        if let Err(e) = persist {
            let _ = std::fs::remove_dir_all(&tmp_dir);
            return Err(CErr::new(Code::EngineUnavailable, format!("cannot persist model package: {e}")));
        }
        // The decoded model bytes are persisted to disk; release them before slot setup.
        drop(model_onnx);
        // A pre-existing final dir can be an orphan from a crashed earlier run, or the still-
        // referenced copy of an unloaded slot with in-flight requests. Never delete it here;
        // publish under a fresh sibling directory name instead.
        let mut final_dir = dir.clone();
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

        let slot = Arc::new(ModelSlot {
            model_id: model_id.to_string(),
            sha256: sha.clone(),
            key_semantics: key_sem.clone(),
            manifest,
            graph,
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
        drop(_reg);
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

/// One resident backend session of a model. `busy` marks a replica handed to a request.
pub struct Replica {
    pub backend: Mutex<Backend>,
    pub busy: std::sync::atomic::AtomicBool,
    /// Set when a panic leaves the backend session in an unknown state; such a replica is
    /// discarded and rebuilt instead of being handed to another request.
    unhealthy: AtomicBool,
    /// When the replica last became idle (`None` while busy or never used). Non-primary replicas
    /// idle for longer than `VLENY_REPLICA_IDLE_TTL_MS` are released.
    pub idle_since: Mutex<Option<Instant>>,
    /// Reusable inference input tensor buffer (f32 elements), filled completely by preprocessing
    /// before each use. Bounded by `VLENY_TENSOR_SCRATCH_MAX_BYTES` (default 64 MiB).
    scratch: Mutex<Vec<f32>>,
}

impl Replica {
    fn new(backend: Backend) -> Arc<Self> {
        Arc::new(Self {
            backend: Mutex::new(backend),
            busy: std::sync::atomic::AtomicBool::new(false),
            unhealthy: AtomicBool::new(false),
            idle_since: Mutex::new(None),
            scratch: Mutex::new(Vec::new()),
        })
    }

    fn mark_unhealthy(&self) {
        self.unhealthy.store(true, Ordering::SeqCst);
    }

    fn is_unhealthy(&self) -> bool {
        self.unhealthy.load(Ordering::SeqCst) || self.backend.is_poisoned()
    }
}

/// Upper bound for the reusable per-replica tensor buffer (`VLENY_TENSOR_SCRATCH_MAX_BYTES`,
/// default 64 MiB). Larger requests allocate a one-off buffer instead of retaining it.
pub const DEFAULT_TENSOR_SCRATCH_MAX_BYTES: usize = 64 * 1024 * 1024;

fn tensor_scratch_max_bytes() -> usize {
    std::env::var("VLENY_TENSOR_SCRATCH_MAX_BYTES")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(DEFAULT_TENSOR_SCRATCH_MAX_BYTES)
}

/// Run `f` with a slice of `len` f32 elements backed by the replica's reusable buffer when it
/// fits the configured cap. Every element of the slice is written by the caller before it is
/// read (preprocessing fills the whole tensor). When the scratch buffer grows, old elements are
/// zeroed once so the retained capacity is bounded by the largest tensor actually used.
/// Tensor bytes are reserved from the process-wide inference budget
/// (`VLENY_INFERENCE_BUDGET_BYTES`) before allocation, waiting while the budget is exhausted.
fn with_scratch<R>(
    engine: &Engine,
    replica: &Replica,
    len: usize,
    cancel: Option<&CancelToken>,
    deadline: Option<Instant>,
    f: impl FnOnce(&mut [f32]) -> CResult<R>,
) -> CResult<R> {
    let bytes = len
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| CErr::new(Code::EngineUnavailable, "inference tensor size overflow"))?;
    let _permit = crate::alloc::inference_budget().acquire_wait(bytes, || {
        check_wait_abort(engine, cancel, deadline)?;
        Ok(wait_budget(engine, deadline, Duration::from_millis(20)))
    })?;
    let oom = || CErr::new(Code::EngineUnavailable, "out of memory allocating inference tensor");
    let max_bytes = tensor_scratch_max_bytes();
    if max_bytes == 0 || bytes > max_bytes {
        let mut one_off: Vec<f32> = crate::alloc::zeroed(len).map_err(|_| oom())?;
        return f(&mut one_off);
    }
    let mut guard = lock(&replica.scratch);
    if guard.len() < len {
        let additional = len - guard.len();
        guard.try_reserve_exact(additional).map_err(|_| oom())?;
        guard.resize(len, 0.0);
    }
    f(&mut guard[..len])
}

/// Holds a replica busy for the duration of one request and releases it on drop.
pub struct ReplicaGuard {
    slot: Arc<ModelSlot>,
    replica: Option<Arc<Replica>>,
    engine: Arc<Engine>,
}
impl ReplicaGuard {
    pub fn backend(&self) -> &Mutex<Backend> {
        &self.replica.as_deref().expect("replica guard holds a replica").backend
    }
    fn replica(&self) -> &Replica {
        self.replica.as_deref().expect("replica guard holds a replica")
    }
}

impl Drop for ReplicaGuard {
    fn drop(&mut self) {
        let Some(replica) = self.replica.take() else { return };
        // Discard a replica whose backend panicked before releasing it back to the pool.
        if replica.is_unhealthy() {
            self.engine.discard_unhealthy_replica(&self.slot, replica);
            return;
        }
        *lock(&replica.idle_since) = Some(Instant::now());
        replica.busy.store(false, Ordering::SeqCst);
        drop(replica);
        self.slot.cv.notify_all();
    }
}

/// A request's registration snapshot: keeps `slot.in_flight` incremented for the request's whole
/// lifetime, including waiting for automatic readiness and until its terminal result is produced.
/// Dropping it may run deferred cleanup for an unloaded slot.
pub struct SlotLease {
    engine: Arc<Engine>,
    slot: Arc<ModelSlot>,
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
        self.slot.cv.notify_all();
        self.engine.cleanup_unloaded_if_idle(&self.slot);
    }
}

/// Check cancellation, request deadline and shutdown drain deadline before/during waiting.
fn check_wait_abort(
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
fn wait_budget(engine: &Engine, deadline: Option<Instant>, cap: Duration) -> Duration {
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

/// Model registration snapshot captured when a request is received/accepted.
pub enum ModelBinding {
    Lease(SlotLease),
    Rejected(CErr),
}

impl ModelBinding {
    pub fn error(&self) -> Option<&CErr> {
        match self {
            ModelBinding::Lease(_) => None,
            ModelBinding::Rejected(e) => Some(e),
        }
    }
    pub fn lease(&self) -> Option<&SlotLease> {
        match self {
            ModelBinding::Lease(l) => Some(l),
            ModelBinding::Rejected(_) => None,
        }
    }
    pub fn lease_mut(&mut self) -> Option<&mut SlotLease> {
        match self {
            ModelBinding::Lease(l) => Some(l),
            ModelBinding::Rejected(_) => None,
        }
    }
}

/// Capture the registration snapshot for `model_id` at receipt/acceptance (validates the
/// `model_id` shape first, then registry state per §3.1 validation order).
pub fn bind_model(engine: &Arc<Engine>, model_id: &str) -> ModelBinding {
    if model_id.is_empty() || model_id.len() > MAX_MODEL_ID_BYTES {
        return ModelBinding::Rejected(CErr::bad_path(
            "model_id",
            "model_id must be non-empty and at most 256 bytes",
        ));
    }
    match engine.lease_model(model_id) {
        Ok(lease) => ModelBinding::Lease(lease),
        Err(e) => ModelBinding::Rejected(e),
    }
}

impl Engine {
    /// Lease the registered slot for `model_id`: the registration snapshot a request executes
    /// against. Returns `MODEL_FAILED` for a terminal error state and `MODEL_NOT_LOADED` when the
    /// model is not registered. The lease must be released at terminal response.
    pub fn lease_model(self: &Arc<Self>, model_id: &str) -> CResult<SlotLease> {
        let models = read_lock(&self.models);
        let Some(slot) = models.get(model_id).cloned() else {
            return Err(CErr::new(Code::ModelNotLoaded, format!("model `{model_id}` is not loaded")));
        };
        {
            let inner = lock(&slot.inner);
            if let ModelState::Error { message, .. } = &inner.state {
                return Err(CErr::new(Code::ModelFailed, format!("model `{model_id}` failed: {message}")));
            }
            slot.in_flight.fetch_add(1, Ordering::SeqCst);
        }
        drop(models);
        Ok(SlotLease { engine: self.clone(), slot })
    }

    /// LRU rule (§6): a model with any in-flight request (including requests waiting for
    /// automatic readiness and accepted `Submit` requests) must never be evicted.
    fn slot_evictable(slot: &ModelSlot, inner: &SlotInner) -> bool {
        !inner.unloaded && slot.in_flight.load(Ordering::SeqCst) == 0
    }

    /// Ensure a model slot is loaded and warmed (primary replica only). The attempt that fails
    /// transiently leaves the slot `IDLE`: waiters that issued during that attempt observe
    /// `ENGINE_UNAVAILABLE`, while later requests may start a new attempt.
    pub fn ensure_ready(self: &Arc<Self>, slot: &Arc<ModelSlot>) -> CResult<()> {
        self.ensure_ready_with(slot, None, None)
    }

    /// Cancellable/bounded variant of [`Engine::ensure_ready`].
    pub fn ensure_ready_with(
        self: &Arc<Self>,
        slot: &Arc<ModelSlot>,
        cancel: Option<&CancelToken>,
        deadline: Option<Instant>,
    ) -> CResult<()> {
        let result = self.ensure_ready_inner(slot, cancel, deadline);
        self.cleanup_unloaded_if_idle(slot);
        result
    }

    /// Bounded wait for `slot` to become `READY`; checks cancellation, shutdown and `deadline`.
    fn ensure_ready_inner(
        self: &Arc<Self>,
        slot: &Arc<ModelSlot>,
        cancel: Option<&CancelToken>,
        deadline: Option<Instant>,
    ) -> CResult<()> {
        let mut observed_generation: Option<u64> = None;
        loop {
            check_wait_abort(self, cancel, deadline)?;
            let attempt: Option<u64> = {
                let mut inner = lock(&slot.inner);
                match &inner.state {
                    ModelState::Ready => {
                        if !inner.replicas.is_empty() {
                            drop(inner);
                            slot.touch_last_used();
                            return Ok(());
                        }
                        // READY with no resident replica is a transient window while eviction or
                        // cleanup settles; wait and re-check.
                        let wait = wait_budget(self, deadline, Duration::from_millis(20));
                        if wait.is_zero() {
                            continue;
                        }
                        let _ = slot.cv.wait_timeout(inner, wait);
                        continue;
                    }
                    ModelState::Error { message, .. } => {
                        return Err(CErr::new(Code::ModelFailed, format!("model `{}` failed: {message}", slot.model_id)));
                    }
                    ModelState::Loading | ModelState::Warming => {
                        let g = inner.generation;
                        observed_generation = Some(observed_generation.map_or(g, |o| o.max(g)));
                        let wait = wait_budget(self, deadline, Duration::from_millis(50));
                        if wait.is_zero() {
                            continue;
                        }
                        let _ = slot.cv.wait_timeout(inner, wait);
                        continue;
                    }
                    ModelState::Idle => {
                        // A transient failure of an attempt this waiter observed: report it
                        // without retrying. Requests arriving after the failure (having never
                        // seen the attempt in progress) start a new attempt.
                        let g = inner.generation;
                        if observed_generation == Some(g) && inner.load_error.is_some() {
                            let msg = inner.load_error.clone().unwrap_or_default();
                            return Err(CErr::new(Code::EngineUnavailable, msg));
                        }
                        inner.state = ModelState::Loading;
                        inner.generation = inner.generation.wrapping_add(1);
                        inner.load_error = None;
                        inner.replica_failures = 0;
                        inner.replica_retry_at = None;
                        observed_generation = Some(inner.generation);
                        Some(inner.generation)
                    }
                }
            };
            if let Some(gen) = attempt {
                observed_generation = Some(gen);
                self.load_primary(slot, cancel, deadline);
            }
            // Loop back to observe the new state (Ready / Idle with load_error / Error).
        }
    }

    /// Acquire an idle replica for one request, loading the model and expanding the replica
    /// pool on demand when every existing replica is busy. Waits are bounded by `deadline`,
    /// cancellation and the shutdown drain deadline.
    pub fn acquire_replica(self: &Arc<Self>, slot: &Arc<ModelSlot>) -> CResult<ReplicaGuard> {
        self.acquire_replica_with(slot, None, None)
    }

    /// Cancellable/bounded variant of [`Engine::acquire_replica`].
    pub fn acquire_replica_with(
        self: &Arc<Self>,
        slot: &Arc<ModelSlot>,
        cancel: Option<&CancelToken>,
        deadline: Option<Instant>,
    ) -> CResult<ReplicaGuard> {
        // Register in the slot's waiter queue once so priority ordering (EDF by deadline,
        // FIFO for requests without one, aging for long waiters) is stable across wakeups.
        let me = Waiter { seq: next_waiter_seq(), arrived: Instant::now(), deadline };
        {
            let mut inner = lock(&slot.inner);
            inner.waiters.push(me);
        }
        let _queued = WaiterGuard { slot: slot.clone(), seq: me.seq };
        match self.acquire_replica_queued(slot, &me, cancel, deadline, None)? {
            AcquireOutcome::Replica(guard) => Ok(guard),
            AcquireOutcome::ClaimedByBatch => {
                Err(CErr::new(Code::EngineUnavailable, "inference panicked"))
            }
        }
    }

    /// Wait until this waiter (identified by `me`, already registered in `slot.waiters`) may
    /// claim an idle replica or expand the pool. When `entry` is set and a queue head claims the
    /// entry for a cross-request batch, returns [`AcquireOutcome::ClaimedByBatch`] instead.
    fn acquire_replica_queued(
        self: &Arc<Self>,
        slot: &Arc<ModelSlot>,
        me: &Waiter,
        cancel: Option<&CancelToken>,
        deadline: Option<Instant>,
        entry: Option<&Arc<BatchEntry>>,
    ) -> CResult<AcquireOutcome> {
        loop {
            check_wait_abort(self, cancel, deadline)?;
            if entry.is_some_and(|e| e.claimed.load(Ordering::SeqCst)) {
                return Ok(AcquireOutcome::ClaimedByBatch);
            }
            // Ensure the model is resident (handles Idle/Loading/Warming/Error).
            self.ensure_ready_inner(slot, cancel, deadline)?;
            // Cancellation may have arrived during the load; do not hand out a replica.
            check_wait_abort(self, cancel, deadline)?;
            // Only the highest-priority waiter may claim an idle replica or expand the pool.
            let (is_head, claimed, taken_by_batch) = {
                let inner = lock(&slot.inner);
                if entry.is_some_and(|e| e.claimed.load(Ordering::SeqCst)) {
                    (false, None, true)
                } else {
                    let head = is_queue_head(&inner.waiters, me, Instant::now());
                    let claimed = if head {
                        inner
                            .replicas
                            .iter()
                            .find(|r| {
                                !r.is_unhealthy()
                                    && r.busy.compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst).is_ok()
                            })
                            .cloned()
                    } else {
                        None
                    };
                    (head, claimed, false)
                }
            };
            if taken_by_batch {
                return Ok(AcquireOutcome::ClaimedByBatch);
            }
            if let Some(replica) = claimed {
                *lock(&replica.idle_since) = None;
                return Ok(AcquireOutcome::Replica(ReplicaGuard {
                    slot: slot.clone(),
                    replica: Some(replica),
                    engine: Arc::clone(self),
                }));
            }
            // Every replica is busy: expand on demand if allowed. Idle non-primary replicas are
            // reclaimed by the background reclaimer (server loop), not on this request path.
            if is_head && self.can_add_replica(slot) {
                match self.add_replica(slot, cancel, deadline) {
                    Ok(Some(replica)) => {
                        *lock(&replica.idle_since) = None;
                        replica.busy.store(true, Ordering::SeqCst);
                        return Ok(AcquireOutcome::Replica(ReplicaGuard {
                            slot: slot.clone(),
                            replica: Some(replica),
                            engine: Arc::clone(self),
                        }));
                    }
                    Ok(None) => {}
                    Err(e) => return Err(e),
                }
            }
            // Wait for a replica to become free (or for the slot state to change).
            let inner = lock(&slot.inner);
            if !inner.state.is_ready() {
                continue;
            }
            let wait = wait_budget(self, deadline, Duration::from_millis(20));
            if wait.is_zero() {
                continue;
            }
            let _ = slot.cv.wait_timeout(inner, wait);
        }
    }

    /// Whether requests for `slot` participate in cross-request dynamic batching: the model
    /// graph must be batchable and `VLENY_BATCH_MAX_ITEMS` must be non-zero.
    fn batch_enabled(&self, slot: &ModelSlot) -> bool {
        self.batch_max_items.load(Ordering::Relaxed) > 0 && slot.graph.batchable
    }

    /// Execute a prepared request, participating in cross-request dynamic batching when the
    /// model is batchable. Returns the request's inference result.
    fn execute_prepared_queued(
        self: &Arc<Self>,
        slot: &Arc<ModelSlot>,
        prepared: PreparedRequest,
        request_id: &str,
        cancel: Option<&CancelToken>,
        deadline: Option<Instant>,
        start: Instant,
    ) -> CResult<pb::InferResult> {
        check_wait_abort(self, cancel, deadline)?;
        if !self.batch_enabled(slot) {
            let guard = self.acquire_replica_with(slot, cancel, deadline)?;
            check_wait_abort(self, cancel, deadline)?;
            let wait_ns = start.elapsed().as_nanos() as u64;
            let mut result = run_inference(slot, &guard, self, &prepared, request_id, cancel, deadline)?;
            if let Some(t) = result.timing.as_mut() {
                t.wait_ns = wait_ns;
            }
            return Ok(result);
        }
        let me = Waiter { seq: next_waiter_seq(), arrived: Instant::now(), deadline };
        let entry = Arc::new(BatchEntry {
            waiter: me,
            request_id: request_id.to_string(),
            cancel: cancel.cloned(),
            start,
            claimed: AtomicBool::new(false),
            state: Mutex::new(BatchEntryState { request: Some(prepared), result: None }),
            cv: Condvar::new(),
        });
        {
            let mut inner = lock(&slot.inner);
            inner.waiters.push(me);
            inner.batch_entries.push(entry.clone());
        }
        let queued = WaiterGuard { slot: slot.clone(), seq: me.seq };
        let guard = match self.acquire_replica_queued(slot, &me, cancel, deadline, Some(&entry))? {
            AcquireOutcome::ClaimedByBatch => return wait_entry_result(&entry),
            AcquireOutcome::Replica(guard) => guard,
        };
        // The head now owns a replica: claim its own entry and assemble the batch from the
        // waiting queue (still under the slot lock so queue order and claims are atomic).
        let max_items = self.batch_max_items.load(Ordering::Relaxed);
        let plan = self.assemble_batch(slot, &entry, max_items);
        drop(queued);
        slot.cv.notify_all();
        match plan {
            BatchPlan::Empty => {
                drop(guard);
                wait_entry_result(&entry)
            }
            BatchPlan::Single(member) => {
                let wait_ns = start.elapsed().as_nanos() as u64;
                let mut result =
                    run_inference(slot, &guard, self, &member.request, request_id, cancel, deadline)?;
                if let Some(t) = result.timing.as_mut() {
                    t.wait_ns = wait_ns;
                }
                Ok(result)
            }
            BatchPlan::Batch(delivery) => self.run_batch(slot, &guard, delivery),
        }
    }

    /// Under the slot lock, claim the leader entry and consecutive eligible same-model waiting
    /// entries (in waiter priority order) into one batch. Entries that are already cancelled,
    /// expired or past the shutdown grace are removed and receive their own error. Members that
    /// would exceed `VLENY_BATCH_MAX_ITEMS` or the 512 MiB input tensor limit stop the scan so
    /// lower-priority waiters are not bypassed.
    fn assemble_batch(
        self: &Arc<Self>,
        slot: &Arc<ModelSlot>,
        leader: &Arc<BatchEntry>,
        max_items: usize,
    ) -> BatchPlan {
        let now = Instant::now();
        let pd = &slot.manifest.profile_data;
        let per_item_elems = 3usize
            .checked_mul(pd.input.height as usize)
            .and_then(|v| v.checked_mul(pd.input.width as usize));
        let per_bytes = per_item_elems.and_then(|p| p.checked_mul(4));

        let mut inner = lock(&slot.inner);
        inner.waiters.retain(|w| w.seq != leader.waiter.seq);
        inner.batch_entries.retain(|e| e.waiter.seq != leader.waiter.seq);

        let leader_request = lock(&leader.state).request.take();
        let mut members: Vec<BatchMember> = Vec::new();

        if let Err(e) = check_wait_abort(self, leader.cancel.as_ref(), leader.waiter.deadline) {
            // Leader aborted after claiming the replica: deliver its own error and leave the
            // remaining waiters untouched (the next head will serve them).
            deliver_entry(leader, Err(e));
            return BatchPlan::Empty;
        }
        let Some(leader_req) = leader_request else {
            deliver_entry(leader, Err(CErr::new(Code::EngineUnavailable, "inference panicked")));
            return BatchPlan::Empty;
        };
        let Some(per) = per_bytes else {
            // Cannot size the tensor: execute as a single request (run_inference reports the
            // profile size error).
            return BatchPlan::Single(BatchMember {
                entry: leader.clone(),
                request: leader_req,
                offset: 0,
                preprocess_ns: 0,
                delivered: false,
            });
        };
        let n = leader_req.items.len();
        let leader_bytes = (n as u64).saturating_mul(per as u64);
        let mut total_items = n;
        let mut total_bytes = leader_bytes;
        let can_merge = n <= max_items && leader_bytes <= MAX_TOTAL_PAYLOAD_BYTES;
        members.push(BatchMember {
            entry: leader.clone(),
            request: leader_req,
            offset: 0,
            preprocess_ns: 0,
            delivered: false,
        });

        if can_merge {
            let mut sorted: Vec<Waiter> = inner.waiters.clone();
            sorted.sort_by(|a, b| {
                if waiter_precedes(a, b, now) {
                    std::cmp::Ordering::Less
                } else if waiter_precedes(b, a, now) {
                    std::cmp::Ordering::Greater
                } else {
                    std::cmp::Ordering::Equal
                }
            });
            let mut remove_seqs: Vec<u64> = Vec::new();
            for w in sorted {
                if w.seq == leader.waiter.seq {
                    continue;
                }
                let Some(entry) = inner.batch_entries.iter().find(|e| e.waiter.seq == w.seq).cloned() else {
                    continue;
                };
                if entry.claimed.load(Ordering::SeqCst) {
                    continue;
                }
                if let Err(e) = check_wait_abort(self, entry.cancel.as_ref(), entry.waiter.deadline) {
                    entry.claimed.store(true, Ordering::SeqCst);
                    deliver_entry(&entry, Err(e));
                    remove_seqs.push(w.seq);
                    continue;
                }
                let req = lock(&entry.state).request.take();
                let Some(req) = req else {
                    entry.claimed.store(true, Ordering::SeqCst);
                    deliver_entry(&entry, Err(CErr::new(Code::EngineUnavailable, "inference panicked")));
                    remove_seqs.push(w.seq);
                    continue;
                };
                let n = req.items.len();
                let next_items = total_items.saturating_add(n);
                let next_bytes = total_bytes.saturating_add((n as u64).saturating_mul(per as u64));
                if next_items > max_items || next_bytes > MAX_TOTAL_PAYLOAD_BYTES {
                    // Put the request back so the waiter keeps waiting (it was not claimed).
                    lock(&entry.state).request = Some(req);
                    break;
                }
                entry.claimed.store(true, Ordering::SeqCst);
                members.push(BatchMember {
                    entry: entry.clone(),
                    request: req,
                    offset: total_items,
                    preprocess_ns: 0,
                    delivered: false,
                });
                total_items = next_items;
                total_bytes = next_bytes;
                remove_seqs.push(w.seq);
            }
            if !remove_seqs.is_empty() {
                inner.waiters.retain(|w| !remove_seqs.contains(&w.seq));
                inner.batch_entries.retain(|e| !remove_seqs.contains(&e.waiter.seq));
            }
        }

        if members.is_empty() {
            BatchPlan::Empty
        } else if members.len() == 1 {
            BatchPlan::Single(members.pop().unwrap())
        } else {
            BatchPlan::Batch(BatchDelivery { leader_entry: leader.clone(), members })
        }
    }

    /// Execute a cross-request batch on `guard`'s replica: acquire one tensor-budget permit and
    /// scratch buffer sized for all members, preprocess each member's items, run one session
    /// call, then decode each member's output slice with its own params and deliver results.
    fn run_batch(
        self: &Arc<Self>,
        slot: &Arc<ModelSlot>,
        guard: &ReplicaGuard,
        mut delivery: BatchDelivery,
    ) -> CResult<pb::InferResult> {
        let pd = &slot.manifest.profile_data;
        let per = 3usize
            .checked_mul(pd.input.height as usize)
            .and_then(|v| v.checked_mul(pd.input.width as usize))
            .unwrap_or(0);
        if per == 0 {
            let e = CErr::new(Code::EngineUnavailable, "profile input tensor exceeds 512 MiB");
            delivery.deliver_all_err(&e);
            return wait_entry_result(&delivery.leader_entry);
        }

        // Acquire one inference-budget permit for the whole batch. While waiting for the budget,
        // members that cancel or time out are removed and the request is retried with the
        // smaller tensor.
        let permit = {
            let res = crate::alloc::inference_budget().acquire_wait_shrink(
                || {
                    for m in delivery.members.iter_mut() {
                        if m.delivered {
                            continue;
                        }
                        if let Err(e) = check_wait_abort(self, m.entry.cancel.as_ref(), m.entry.waiter.deadline) {
                            m.delivered = true;
                            deliver_entry(&m.entry, Err(e));
                        }
                    }
                    let mut offset = 0usize;
                    let mut active = 0usize;
                    for m in delivery.members.iter_mut() {
                        if m.delivered {
                            continue;
                        }
                        m.offset = offset;
                        offset = offset.saturating_add(m.request.items.len());
                        active += 1;
                    }
                    if active == 0 {
                        return Err(CErr::new(Code::EngineUnavailable, "no active batch members"));
                    }
                    offset
                        .checked_mul(per)
                        .and_then(|len| len.checked_mul(std::mem::size_of::<f32>()))
                        .ok_or_else(|| CErr::new(Code::EngineUnavailable, "inference tensor size overflow"))
                },
                || Ok(wait_budget(self, None, Duration::from_millis(20))),
            );
            match res {
                Ok(p) => p,
                Err(e) => {
                    delivery.deliver_all_err(&e);
                    return wait_entry_result(&delivery.leader_entry);
                }
            }
        };

        let batch_start = Instant::now();
        let len: usize = delivery
            .members
            .iter()
            .filter(|m| !m.delivered)
            .map(|m| m.request.items.len())
            .sum::<usize>()
            .saturating_mul(per);
        let bytes = len.saturating_mul(std::mem::size_of::<f32>());
        let oom = || CErr::new(Code::EngineUnavailable, "out of memory allocating inference tensor");
        let max_bytes = tensor_scratch_max_bytes();
        if max_bytes == 0 || bytes > max_bytes {
            let mut one_off: Vec<f32> = match crate::alloc::zeroed(len) {
                Ok(v) => v,
                Err(_) => {
                    let e = oom();
                    delivery.deliver_all_err(&e);
                    return wait_entry_result(&delivery.leader_entry);
                }
            };
            self.run_batch_inner(slot, guard, &mut delivery, &mut one_off[..len], batch_start, per, &permit)
        } else {
            let mut scratch = lock(&guard.replica().scratch);
            if scratch.len() < len {
                let additional = len - scratch.len();
                if scratch.try_reserve_exact(additional).is_err() {
                    drop(scratch);
                    let e = oom();
                    delivery.deliver_all_err(&e);
                    return wait_entry_result(&delivery.leader_entry);
                }
                scratch.resize(len, 0.0);
            }
            self.run_batch_inner(slot, guard, &mut delivery, &mut scratch[..len], batch_start, per, &permit)
        }
    }

    /// Inner batch execution once the tensor buffer and budget permit are held.
    #[allow(clippy::too_many_arguments)]
    fn run_batch_inner(
        self: &Arc<Self>,
        slot: &Arc<ModelSlot>,
        guard: &ReplicaGuard,
        delivery: &mut BatchDelivery,
        buf: &mut [f32],
        batch_start: Instant,
        per: usize,
        _permit: &crate::alloc::BudgetPermit,
    ) -> CResult<pb::InferResult> {
        let manifest = &slot.manifest;
        let pd = &manifest.profile_data;
        let task = manifest.task;
        let target_w = pd.input.width;
        let target_h = pd.input.height;
        let dst_color = pd.input.color_format;

        // Active members own compact slices of the merged tensor (delivered members were
        // dropped from the offsets when the budget was acquired).
        let total_items = delivery
            .members
            .iter()
            .filter(|m| !m.delivered)
            .map(|m| m.offset + m.request.items.len())
            .max()
            .unwrap_or(0);

        // Preprocess each member's items into its slice of the merged tensor. A preprocessing
        // error or panic fails only that member.
        for idx in 0..delivery.members.len() {
            if delivery.members[idx].delivered {
                continue;
            }
            let m = &mut delivery.members[idx];
            let n = m.request.items.len();
            let off = m.offset;
            let rid = m.entry.request_id.clone();
            let t0 = Instant::now();
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                stage_guard(&slot.model_id, &rid, STAGE_PREPROCESS, || {
                    preprocess_batch(
                        &m.request.items,
                        &mut buf[off * per..(off + n) * per],
                        per,
                        target_w,
                        target_h,
                        dst_color,
                        task,
                        &rid,
                    )
                })
            }));
            m.preprocess_ns = t0.elapsed().as_nanos() as u64;
            match res {
                Ok(Ok(())) => {}
                Ok(Err(e)) => {
                    buf[off * per..(off + n) * per].fill(0.0);
                    m.delivered = true;
                    deliver_entry(&m.entry, Err(e));
                }
                Err(_) => {
                    buf[off * per..(off + n) * per].fill(0.0);
                    m.delivered = true;
                    deliver_entry(
                        &m.entry,
                        Err(CErr::new(Code::EngineUnavailable, "preprocessing panicked")),
                    );
                }
            }
        }

        let active: Vec<usize> = delivery
            .members
            .iter()
            .enumerate()
            .filter(|(_, m)| !m.delivered)
            .map(|(i, _)| i)
            .collect();
        if active.is_empty() {
            return wait_entry_result(&delivery.leader_entry);
        }
        if active.len() > 1 {
            self.batch_executions.fetch_add(1, Ordering::Relaxed);
            eprintln!(
                "dlengine: cross-request batch for model `{}`: {} requests, {} items",
                slot.model_id,
                active.len(),
                total_items
            );
        }

        let leader_rid = delivery.leader_entry.request_id.clone();
        let t0 = Instant::now();
        let outs = match run_session(
            guard,
            slot,
            &leader_rid,
            &buf[..total_items * per],
            &[total_items, 3, target_h as usize, target_w as usize],
        ) {
            Ok(outs) => outs,
            Err(e) => {
                delivery.deliver_all_err(&e);
                return wait_entry_result(&delivery.leader_entry);
            }
        };
        let infer_ns = t0.elapsed().as_nanos() as u64;
        let mapped = match map_outputs(slot, &outs) {
            Ok(m) => m,
            Err(e) => {
                delivery.deliver_all_err(&e);
                return wait_entry_result(&delivery.leader_entry);
            }
        };

        // Decode each member's slice of the shared outputs with its own DecodeParams. A
        // postprocessing error, panic or oversized response fails only that member.
        for idx in active {
            let m = &mut delivery.members[idx];
            if m.delivered {
                continue;
            }
            let rid = m.entry.request_id.clone();
            let n = m.request.items.len();
            let off = m.offset;
            let t0 = Instant::now();
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                stage_guard(&slot.model_id, &rid, STAGE_POSTPROCESS, || {
                    decode_items_offset(
                        slot,
                        &m.request.params,
                        &mapped,
                        &m.request.items,
                        off,
                        preprocess_workers(n),
                    )
                })
            }));
            let post_ns = t0.elapsed().as_nanos() as u64;
            match res {
                Ok(Ok(items)) => {
                    let pre_ns = m.preprocess_ns;
                    let wait_ns = batch_start
                        .saturating_duration_since(m.entry.start)
                        .as_nanos() as u64;
                    let total_ns = (batch_start.elapsed().as_nanos() as u64)
                        .max(pre_ns.saturating_add(infer_ns).saturating_add(post_ns));
                    let result = pb::InferResult {
                        results: items,
                        timing: Some(pb::InferTiming {
                            total_ns,
                            wait_ns,
                            preprocess_ns: pre_ns,
                            infer_ns,
                            postprocess_ns: post_ns,
                        }),
                    };
                    if prost::Message::encoded_len(&result) > MAX_RESPONSE_BYTES {
                        m.delivered = true;
                        deliver_entry(
                            &m.entry,
                            Err(CErr::new(Code::EngineUnavailable, "response exceeds internal size limit")),
                        );
                    } else {
                        m.delivered = true;
                        deliver_entry(&m.entry, Ok(result));
                    }
                }
                Ok(Err(e)) => {
                    m.delivered = true;
                    deliver_entry(&m.entry, Err(e));
                }
                Err(_) => {
                    m.delivered = true;
                    deliver_entry(
                        &m.entry,
                        Err(CErr::new(Code::EngineUnavailable, "postprocessing panicked")),
                    );
                }
            }
        }
        wait_entry_result(&delivery.leader_entry)
    }

    /// Release non-primary replicas of `slot` that have been idle for at least
    /// `policy.replica_idle_ttl`. The primary replica (`replicas[0]`) is never reclaimed so the
    /// model stays `Ready`; busy replicas and replicas held by a guard are skipped. The VRAM
    /// accounting is released after the backend sessions are dropped.
    pub fn reclaim_idle_replicas(self: &Arc<Self>, slot: &Arc<ModelSlot>) {
        // Do not start new teardown/CUDA synchronization work once graceful shutdown has begun.
        if self.is_shutting_down() {
            return;
        }
        let Some(ttl) = self.policy.replica_idle_ttl else { return };
        // Never block a request on a residency change in progress; the next tick retries.
        let _residency = match self.residency_lock.try_lock() {
            Ok(g) => g,
            Err(std::sync::TryLockError::Poisoned(p)) => {
                eprintln!("dlengine: recovered poisoned residency lock");
                p.into_inner()
            }
            Err(std::sync::TryLockError::WouldBlock) => return,
        };
        let now = Instant::now();
        let (ordinal, vram_each, removed) = {
            let mut inner = lock(&slot.inner);
            if !inner.state.is_ready() || inner.unloaded || inner.replicas.len() <= 1 {
                return;
            }
            let ordinal = inner.device.as_ref().and_then(|d| d.ordinal);
            let mut keep: Vec<Arc<Replica>> = Vec::with_capacity(inner.replicas.len());
            let mut removed: Vec<Arc<Replica>> = Vec::new();
            for (i, r) in inner.replicas.drain(..).enumerate() {
                let idle = *lock(&r.idle_since);
                if i > 0
                    && !r.busy.load(Ordering::SeqCst)
                    && Arc::strong_count(&r) == 1
                    && replica_idle_expired(idle, now, ttl)
                {
                    removed.push(r);
                } else {
                    keep.push(r);
                }
            }
            inner.replicas = keep;
            let vram_each = inner.vram_bytes;
            (ordinal, vram_each, removed)
        };
        if removed.is_empty() {
            return;
        }
        let count = removed.len() as u64;
        let total = vram_each.saturating_mul(count);
        drop(removed);
        if let Some(ord) = ordinal {
            if total > 0 {
                let mut committed = lock(&self.device_committed);
                let e = committed.entry(ord).or_insert(0);
                *e = e.saturating_sub(total);
            }
            crate::runtime::cuda_synchronize(ord);
        }
        eprintln!(
            "dlengine: reclaimed {count} idle replica(s) for model `{}`",
            slot.model_id
        );
        slot.cv.notify_all();
    }

    /// Reclaim idle replicas for every registered model; used by the background reclaimer.
    pub fn reclaim_all_idle_replicas(self: &Arc<Self>) {
        if self.policy.replica_idle_ttl.is_none() {
            return;
        }
        let slots: Vec<Arc<ModelSlot>> = read_lock(&self.models).values().cloned().collect();
        for slot in slots {
            self.reclaim_idle_replicas(&slot);
        }
    }

    /// Remove a replica whose backend panicked from the pool and release its VRAM accounting.
    /// When it was the last replica the slot returns to `IDLE`, so the next request loads a
    /// fresh primary replica instead of waiting for a session that can never serve again.
    fn discard_unhealthy_replica(&self, slot: &Arc<ModelSlot>, replica: Arc<Replica>) {
        let (vram, ordinal, remaining) = {
            let mut inner = lock(&slot.inner);
            let Some(pos) = inner.replicas.iter().position(|r| Arc::ptr_eq(r, &replica)) else {
                return;
            };
            let vram = inner.vram_bytes;
            let ordinal = inner.device.as_ref().and_then(|d| d.ordinal);
            inner.replicas.remove(pos);
            if inner.replicas.is_empty() {
                inner.state = ModelState::Idle;
                inner.vram_bytes = 0;
                inner.device = None;
                inner.replica_failures = 0;
                inner.replica_retry_at = None;
            }
            (vram, ordinal, inner.replicas.len())
        };
        // Dropping the last reference destroys the poisoned backend session; release VRAM
        // accounting and synchronize the device only after that.
        drop(replica);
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
        eprintln!(
            "dlengine: discarded unhealthy replica for model `{}` ({remaining} replica(s) remaining)",
            slot.model_id
        );
        slot.cv.notify_all();
    }

    /// Whether another replica may be added for `slot` (count limit and VRAM budget).
    fn can_add_replica(self: &Arc<Self>, slot: &Arc<ModelSlot>) -> bool {
        let inner = lock(&slot.inner);
        if !inner.state.is_ready() || inner.replicas_loading > 0 {
            return false;
        }
        if inner.replica_retry_at.is_some_and(|at| Instant::now() < at) {
            return false;
        }
        if inner.replicas.len() >= self.policy.max_replicas {
            return false;
        }
        let Some(device) = &inner.device else { return false };
        let Some(ordinal) = device.ordinal else {
            // CPU model: no VRAM budget to check.
            return true;
        };
        let committed = *lock(&self.device_committed).get(&ordinal).unwrap_or(&0);
        let info = crate::runtime::cuda_device_info(ordinal);
        let budget = info.map(|i| self.policy.device_budget(i.total_bytes)).unwrap_or(0);
        budget.saturating_sub(committed) >= inner.vram_bytes
    }

    /// Add one replica to `slot` (synchronously, under `residency_lock`). Returns `None` when
    /// the slot was unloaded, evicted, or the budget no longer allows another replica.
    fn add_replica(
        self: &Arc<Self>,
        slot: &Arc<ModelSlot>,
        cancel: Option<&CancelToken>,
        deadline: Option<Instant>,
    ) -> CResult<Option<Arc<Replica>>> {
        let _residency = self.acquire_residency(cancel, deadline)?;
        let (ordinal, device, need_vram) = {
            let mut inner = lock(&slot.inner);
            if !inner.state.is_ready() || inner.unloaded {
                return Ok(None);
            }
            if inner.replicas.len() >= self.policy.max_replicas || inner.replicas_loading > 0 {
                return Ok(None);
            }
            if inner.replica_retry_at.is_some_and(|at| Instant::now() < at) {
                return Ok(None);
            }
            let Some(device) = inner.device.clone() else { return Ok(None) };
            let ordinal = device.ordinal;
            if let Some(ord) = ordinal {
                let committed = *lock(&self.device_committed).get(&ord).unwrap_or(&0);
                let info = crate::runtime::cuda_device_info(ord);
                let budget = info.map(|i| self.policy.device_budget(i.total_bytes)).unwrap_or(0);
                if budget.saturating_sub(committed) < inner.vram_bytes {
                    return Ok(None);
                }
            }
            inner.replicas_loading += 1;
            (ordinal, device, inner.vram_bytes)
        };
        let result = if let Some(ord) = ordinal {
            let committed = *lock(&self.device_committed).get(&ord).unwrap_or(&0);
            let info = crate::runtime::cuda_device_info(ord);
            let budget = info.map(|i| self.policy.device_budget(i.total_bytes)).unwrap_or(0);
            let remaining = budget.saturating_sub(committed);
            let target = LoadTarget::Cuda { ordinal: ord, vram_limit: Some(remaining.max(need_vram)) };
            self.load_backend(slot, &target).map_err(|msg| CErr::new(Code::EngineUnavailable, msg))
        } else {
            self.load_backend(slot, &LoadTarget::Cpu).map_err(|msg| CErr::new(Code::EngineUnavailable, msg))
        };
        let mut inner = lock(&slot.inner);
        inner.replicas_loading = inner.replicas_loading.saturating_sub(1);
        match result {
            Ok(backend) => {
                if !inner.state.is_ready() || inner.unloaded || inner.device.as_ref().and_then(|d| d.ordinal) != device.ordinal {
                    // Slot was evicted or unloaded while we loaded; drop the backend.
                    slot.cv.notify_all();
                    return Ok(None);
                }
                let vram = backend_vram_estimate(slot, backend.device_info());
                if let Some(ord) = ordinal {
                    let mut committed = lock(&self.device_committed);
                    *committed.entry(ord).or_insert(0) += vram;
                }
                inner.vram_bytes = vram;
                inner.replica_failures = 0;
                inner.replica_retry_at = None;
                let replica = Replica::new(backend);
                inner.replicas.push(replica.clone());
                slot.cv.notify_all();
                Ok(Some(replica))
            }
            Err(e) => {
                // Expansion failed (e.g. out of memory): keep the existing replicas serving and
                // let this request wait for one of them instead of failing. Retry after an
                // exponential backoff (capped) rather than giving up permanently.
                let failures = inner.replica_failures.saturating_add(1);
                let delay = replica_backoff_delay(failures);
                inner.replica_failures = failures;
                inner.replica_retry_at = Some(Instant::now() + delay);
                eprintln!(
                    "dlengine: cannot add replica for model `{}`: {} (retry in {} ms)",
                    slot.model_id,
                    e.message,
                    delay.as_millis()
                );
                slot.cv.notify_all();
                Ok(None)
            }
        }
    }

    /// Acquire the residency lock without blocking forever: polls with a short sleep so
    /// cancellation, request deadline and the shutdown drain deadline stay responsive while
    /// another model load is in progress.
    fn acquire_residency(
        &self,
        cancel: Option<&CancelToken>,
        deadline: Option<Instant>,
    ) -> CResult<std::sync::MutexGuard<'_, ()>> {
        loop {
            check_wait_abort(self, cancel, deadline)?;
            match self.residency_lock.try_lock() {
                Ok(g) => return Ok(g),
                Err(std::sync::TryLockError::Poisoned(p)) => {
                    eprintln!("dlengine: recovered poisoned residency lock");
                    return Ok(p.into_inner());
                }
                Err(std::sync::TryLockError::WouldBlock) => {
                    std::thread::sleep(Duration::from_millis(5));
                }
            }
        }
    }

    /// Transition to `Loading`, then to `Warming` once the backend sessions exist, then to
    /// `Ready` after warmup. A transient failure returns the slot to `Idle` with `load_error`
    /// tagged with the attempt generation so waiters of that attempt report `ENGINE_UNAVAILABLE`
    /// while later requests start a new attempt.
    fn load_primary(
        self: &Arc<Self>,
        slot: &Arc<ModelSlot>,
        cancel: Option<&CancelToken>,
        deadline: Option<Instant>,
    ) {
        let _residency = match self.acquire_residency(cancel, deadline) {
            Ok(g) => g,
            Err(_) => {
                // Aborted before any load work started: return the slot to Idle so waiters in
                // this generation can retry or observe cancellation instead of hanging.
                let mut inner = lock(&slot.inner);
                if matches!(inner.state, ModelState::Loading | ModelState::Warming) {
                    inner.state = ModelState::Idle;
                    inner.vram_bytes = 0;
                    inner.replicas.clear();
                    inner.device = None;
                    inner.load_error = None;
                }
                slot.cv.notify_all();
                drop(inner);
                self.cleanup_unloaded_if_idle(slot);
                return;
            }
        };
        // Another thread may have finished loading while we waited for the residency lock.
        {
            let mut inner = lock(&slot.inner);
            if matches!(inner.state, ModelState::Ready | ModelState::Error { .. }) {
                return;
            }
            if inner.unloaded && slot.in_flight.load(Ordering::SeqCst) == 0 {
                inner.state = ModelState::Idle;
                inner.replicas.clear();
                inner.vram_bytes = 0;
                inner.device = None;
                drop(inner);
                self.cleanup_unloaded_if_idle(slot);
                return;
            }
        }
        let generation = {
            let inner = lock(&slot.inner);
            inner.generation
        };
        let result = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.do_load(slot))) {
            Ok(r) => r,
            Err(_) => Err(LoadFail::Transient("backend load panicked".to_string())),
        };
        let mut inner = lock(&slot.inner);
        let unloaded = inner.unloaded;
        match result {
            Ok((backends, device, vram)) => {
                if unloaded && slot.in_flight.load(Ordering::SeqCst) == 0 {
                    // Unloaded while loading with no waiter left: drop the backends without
                    // making the slot resident.
                    inner.state = ModelState::Idle;
                    inner.replicas.clear();
                    inner.vram_bytes = 0;
                    inner.device = None;
                    drop(inner);
                    drop(backends);
                    slot.cv.notify_all();
                    self.cleanup_unloaded_if_idle(slot);
                    return;
                }
                if let Some(ordinal) = device.ordinal {
                    let mut committed = lock(&self.device_committed);
                    *committed.entry(ordinal).or_insert(0) += vram.saturating_mul(backends.len() as u64);
                }
                inner.replicas = backends.into_iter().map(Replica::new).collect();
                inner.vram_bytes = vram;
                inner.device = Some(device.clone());
                inner.state = ModelState::Ready;
                slot.touch_last_used();
                inner.load_error = None;
                inner.replica_failures = 0;
                inner.replica_retry_at = None;
                {
                    let mut active = lock(&self.active_device);
                    if self.device_request != DeviceRequest::Cpu || !device.is_cuda {
                        *active = Some(device);
                    }
                }
                slot.cv.notify_all();
            }
            Err(LoadFail::Terminal(reason, msg)) => {
                inner.state = ModelState::Error { reason, message: msg.clone() };
                inner.vram_bytes = 0;
                inner.replicas.clear();
                inner.device = None;
                inner.load_error = None;
                drop(inner);
                Self::persist_error_state(self, slot, reason, &msg);
                slot.cv.notify_all();
                self.cleanup_unloaded_if_idle(slot);
                return;
            }
            Err(LoadFail::CudaInit(msg)) => {
                inner.state = ModelState::Error { reason: pb::ModelFailureReason::Backend, message: msg.clone() };
                inner.vram_bytes = 0;
                inner.replicas.clear();
                inner.device = None;
                inner.load_error = None;
                drop(inner);
                Self::persist_error_state(self, slot, pb::ModelFailureReason::Backend, &msg);
                slot.cv.notify_all();
                self.cleanup_unloaded_if_idle(slot);
                return;
            }
            Err(LoadFail::Transient(msg)) => {
                inner.state = ModelState::Idle;
                inner.replicas.clear();
                inner.vram_bytes = 0;
                inner.device = None;
                inner.load_error = Some(msg.clone());
                inner.replica_failures = 0;
                inner.replica_retry_at = None;
                inner.generation = generation;
                slot.cv.notify_all();
                drop(inner);
                eprintln!("dlengine: model `{}` failed to load: {msg}", slot.model_id);
                self.cleanup_unloaded_if_idle(slot);
                return;
            }
        }
        drop(inner);
        self.cleanup_unloaded_if_idle(slot);
    }

    fn do_load(
        self: &Arc<Self>,
        slot: &Arc<ModelSlot>,
    ) -> Result<(Vec<Backend>, crate::runtime::BackendDevice, u64), LoadFail> {
        // Re-verify stored private copy identity (load review, §2.1) by streaming the file through
        // SHA-256 and decoding only the graph metadata (weight payloads are not copied).
        let parsed = crate::onnx_check::parse_onnx_file_with_sha256(&slot.onnx_path, &slot.manifest)
            .map_err(|e| LoadFail::Terminal(pb::ModelFailureReason::Package, format!("cannot read stored model.onnx: {e}")))?;
        if parsed.sha256 != slot.sha256 {
            return Err(LoadFail::Terminal(pb::ModelFailureReason::Package, "model.sha256 mismatch on load".into()));
        }
        if let Err(e) = parsed.graph {
            return Err(LoadFail::Terminal(pb::ModelFailureReason::Package, e.message));
        }

        let candidates = self.device_request.cuda_candidates();
        if candidates.is_empty() {
            self.evict_for_model_limit(slot).map_err(LoadFail::Transient)?;
            return self.build_primary(slot, &LoadTarget::Cpu);
        }

        // Pick the allowed CUDA device with the most remaining budget that can hold one replica.
        // If session creation fails on that device, retry the remaining allowed devices before
        // falling back to CPU.
        let estimate = estimate_model_vram(slot);
        let mut remaining_candidates = candidates;
        let mut errors: Vec<String> = Vec::new();
        let mut last_cuda_error: Option<(usize, String)> = None;
        loop {
            let chosen = loop {
                let mut best: Option<(usize, u64)> = None;
                errors.clear();
                for ordinal in &remaining_candidates {
                    let Some(info) = crate::runtime::cuda_device_info(*ordinal) else {
                        errors.push(format!("cuda:{ordinal}: device not found"));
                        continue;
                    };
                    let budget = self.policy.device_budget(info.total_bytes);
                    let committed = *lock(&self.device_committed).get(ordinal).unwrap_or(&0);
                    let remaining = budget.saturating_sub(committed);
                    let free_ok = info
                        .free_bytes
                        .is_none_or(|free| free >= estimate.saturating_add(CUDA_VRAM_RESERVE_BYTES));
                    if remaining >= estimate && free_ok {
                        if best.is_none_or(|(_, best_rem)| remaining > best_rem) {
                            best = Some((*ordinal, remaining));
                        }
                    } else {
                        errors.push(format!(
                            "cuda:{ordinal}: insufficient VRAM (need {estimate}, remaining budget {remaining}, free {:?})",
                            info.free_bytes
                        ));
                    }
                }
                if let Some((ordinal, remaining)) = best {
                    break Some((ordinal, remaining));
                }
                // Try evicting LRU models on the allowed devices to make room.
                if self.evict_for_vram(&remaining_candidates, estimate) {
                    continue;
                }
                break None;
            };
            let Some((ordinal, remaining)) = chosen else { break };
            self.evict_for_model_limit(slot).map_err(LoadFail::Transient)?;
            let target = LoadTarget::Cuda { ordinal, vram_limit: Some(remaining.max(estimate)) };
            match self.build_primary(slot, &target) {
                Ok(backends) => return Ok(backends),
                Err(LoadFail::CudaInit(msg)) => {
                    remaining_candidates.retain(|o| *o != ordinal);
                    last_cuda_error = Some((ordinal, msg));
                    if remaining_candidates.is_empty() {
                        break;
                    }
                    eprintln!(
                        "dlengine: CUDA device cuda:{ordinal} failed ({}); trying another device",
                        last_cuda_error.as_ref().map(|x| x.1.as_str()).unwrap_or("")
                    );
                    continue;
                }
                Err(other) => return Err(other),
            }
        }

        if let Some((ordinal, cuda_err)) = last_cuda_error {
            if matches!(self.device_request, DeviceRequest::Auto) {
                eprintln!("dlengine: CUDA unavailable ({cuda_err}); falling back to CPU");
            } else {
                eprintln!("dlengine: CUDA device cuda:{ordinal} failed ({cuda_err}); falling back to CPU");
            }
        } else if !errors.is_empty() {
            eprintln!(
                "dlengine: no CUDA device can hold model `{}` ({}); falling back to CPU",
                slot.model_id,
                errors.join("; ")
            );
        }
        self.evict_for_model_limit(slot).map_err(LoadFail::Transient)?;
        self.build_primary(slot, &LoadTarget::Cpu)
    }

    /// Create the primary backend session for `target`, transition the slot to `Warming`, and
    /// run the warmup forward pass before reporting success (caller then publishes `Ready`).
    /// Session-creation failures on CUDA are tagged so `do_load` can try other devices / CPU.
    fn build_primary(
        self: &Arc<Self>,
        slot: &Arc<ModelSlot>,
        target: &LoadTarget,
    ) -> Result<(Vec<Backend>, crate::runtime::BackendDevice, u64), LoadFail> {
        let is_cuda = matches!(target, LoadTarget::Cuda { .. });
        let backend = match Backend::load_unwarmed(&slot.onnx_path, target) {
            Ok(b) => b,
            Err((_, msg)) => {
                return Err(if is_cuda {
                    LoadFail::CudaInit(msg)
                } else {
                    LoadFail::Terminal(pb::ModelFailureReason::Backend, msg)
                });
            }
        };
        {
            let mut inner = lock(&slot.inner);
            // A leased in-flight request keeps an unloaded snapshot usable through its deferred
            // cleanup; only a background load with no waiter aborts here.
            if inner.unloaded && slot.in_flight.load(Ordering::SeqCst) == 0 {
                return Err(LoadFail::Transient("model unloaded".into()));
            }
            inner.state = ModelState::Warming;
            inner.vram_bytes = backend_vram_estimate(slot, backend.device_info());
            slot.cv.notify_all();
        }
        let device = backend.device_info().clone();
        let vram = backend_vram_estimate(slot, &device);
        let (h, w) = (
            slot.manifest.profile_data.input.height as usize,
            slot.manifest.profile_data.input.width as usize,
        );
        let mut backends = vec![backend];
        if let Some(b) = backends.first_mut() {
            b.warmup(h, w, 1).map_err(|msg| LoadFail::Terminal(pb::ModelFailureReason::Backend, msg))?;
        }
        Ok((backends, device, vram))
    }

    /// Load + warm a backend session on `target` (replica expansion).
    fn load_backend(
        self: &Arc<Self>,
        slot: &Arc<ModelSlot>,
        target: &LoadTarget,
    ) -> Result<Backend, String> {
        let mut backend = Backend::load_unwarmed(&slot.onnx_path, target).map_err(|(_, msg)| msg)?;
        let (h, w) = (
            slot.manifest.profile_data.input.height as usize,
            slot.manifest.profile_data.input.width as usize,
        );
        backend.warmup(h, w, 1)?;
        Ok(backend)
    }

    /// Enforce `policy.max_resident_models` (0 = unlimited) by evicting LRU idle models.
    /// Never blocks or sleeps: when no evictable model exists (all resident models busy or
    /// still `Loading`/`Warming`), returns a transient error so the request reports
    /// `ENGINE_UNAVAILABLE` and can retry later.
    fn evict_for_model_limit(&self, current: &Arc<ModelSlot>) -> Result<(), String> {
        if self.policy.max_resident_models == 0 {
            return Ok(());
        }
        let limit = self.policy.max_resident_models;
        loop {
            let resident = {
                let models = read_lock(&self.models);
                let mut resident = 0usize;
                for s in models.values() {
                    let inner = lock(&s.inner);
                    if matches!(inner.state, ModelState::Ready | ModelState::Warming) {
                        resident += 1;
                    }
                }
                resident
            };
            // `current` is in `Loading` state and becomes resident after warmup; it needs one of
            // the `limit` slots, so evict when all slots are already occupied.
            if resident < limit {
                return Ok(());
            }
            if self.evict_one(current) {
                continue;
            }
            return Err("no evictable model: all resident models have in-flight requests or are still loading".into());
        }
    }

    /// Evict LRU idle models on `devices` until `need` bytes of budget are free. Returns true
    /// once the budget is sufficient (or eviction made progress).
    fn evict_for_vram(&self, devices: &[usize], need: u64) -> bool {
        let mut freed_any = false;
        loop {
            let mut best: Option<(usize, u64, Arc<ModelSlot>)> = None;
            for ordinal in devices {
                let committed = *lock(&self.device_committed).get(ordinal).unwrap_or(&0);
                let info = crate::runtime::cuda_device_info(*ordinal);
                let budget = info.map(|i| self.policy.device_budget(i.total_bytes)).unwrap_or(0);
                if budget.saturating_sub(committed) >= need {
                    return true;
                }
                let models = read_lock(&self.models);
                for s in models.values() {
                    let inner = lock(&s.inner);
                    if !inner.state.is_ready() || inner.unloaded {
                        continue;
                    }
                    if inner.device.as_ref().and_then(|d| d.ordinal) != Some(*ordinal) {
                        continue;
                    }
                    if !Self::slot_evictable(s, &inner) {
                        continue;
                    }
                    let last_used = s.last_used.load(Ordering::Relaxed);
                    if best.as_ref().is_none_or(|(_, t, _)| last_used < *t) {
                        best = Some((*ordinal, last_used, s.clone()));
                    }
                }
            }
            let Some((ordinal, _, victim)) = best else { return freed_any };
            if self.evict_slot(&victim, ordinal) {
                freed_any = true;
            } else {
                return freed_any;
            }
        }
    }

    /// Evict the LRU idle model other than `current`.
    fn evict_one(&self, current: &Arc<ModelSlot>) -> bool {
        let mut best: Option<(u64, Arc<ModelSlot>)> = None;
        {
            let models = read_lock(&self.models);
            for s in models.values() {
                if Arc::ptr_eq(s, current) {
                    continue;
                }
                let inner = lock(&s.inner);
                let last_used = s.last_used.load(Ordering::Relaxed);
                if inner.state.is_ready()
                    && Self::slot_evictable(s, &inner)
                    && best.as_ref().is_none_or(|(t, _)| last_used < *t)
                {
                    best = Some((last_used, s.clone()));
                }
            }
        }
        let Some((_, victim)) = best else { return false };
        let ordinal = lock(&victim.inner).device.as_ref().and_then(|d| d.ordinal);
        self.evict_slot(&victim, ordinal.unwrap_or(usize::MAX))
    }

    /// Evict a resident idle model back to `IDLE`: replicas are cleared, VRAM accounting is
    /// released and the device is synchronized. Fails when a replica is busy or in-flight
    /// requests prevent eviction.
    fn evict_slot(&self, victim: &Arc<ModelSlot>, ordinal: usize) -> bool {
        let (vram, replicas) = {
            let mut inner = lock(&victim.inner);
            if !inner.state.is_ready() {
                return false;
            }
            if inner.replicas.iter().any(|r| r.busy.load(Ordering::SeqCst)) {
                return false;
            }
            if !Self::slot_evictable(victim, &inner) {
                return false;
            }
            let vram = inner.vram_bytes.saturating_mul(inner.replicas.len() as u64);
            let replicas = std::mem::take(&mut inner.replicas);
            inner.state = ModelState::Idle;
            inner.vram_bytes = 0;
            inner.device = None;
            (vram, replicas)
        };
        drop(replicas);
        if ordinal != usize::MAX {
            if vram > 0 {
                let mut committed = lock(&self.device_committed);
                let e = committed.entry(ordinal).or_insert(0);
                *e = e.saturating_sub(vram);
            }
            // Sessions were dropped; wait for queued GPU work to finish so memory is returned.
            // Skip during shutdown: the unbounded device sync can stall the drain grace.
            if !self.is_shutting_down() {
                crate::runtime::cuda_synchronize(ordinal);
            }
        }
        victim.cv.notify_all();
        true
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
        let models = read_lock(&self.models);
        let mut statuses = Vec::new();
        let mut vram_used = 0u64;
        for slot in models.values() {
            let inner = lock(&slot.inner);
            let state = inner.state.clone();
            let vram = match state {
                ModelState::Ready => inner.vram_bytes.saturating_mul(inner.replicas.len() as u64),
                ModelState::Warming => inner.vram_bytes,
                _ => 0,
            };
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
    /// CUDA session creation failed (device/provider unavailable); `do_load` tries other
    /// candidate devices and may fall back to CPU.
    CudaInit(String),
    Transient(String),
}

/// Estimated VRAM needed to hold one replica of a model: ONNX file size plus fixed session
/// overhead (CUDA arena, cuBLAS/cuDNN handles, workspace).
pub fn estimate_model_vram(slot: &ModelSlot) -> u64 {
    let file = std::fs::metadata(&slot.onnx_path).map(|m| m.len()).unwrap_or(0);
    file.saturating_add(CUDA_SESSION_OVERHEAD_BYTES)
}

/// Estimated VRAM occupied by one resident replica on `device` (0 on CPU).
fn backend_vram_estimate(slot: &ModelSlot, device: &crate::runtime::BackendDevice) -> u64 {
    if device.is_cuda {
        estimate_model_vram(slot)
    } else {
        0
    }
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

/// Graph metadata persisted at registration, if present and still consistent with `manifest`.
fn persisted_graph(meta: &Value, manifest: &Manifest) -> Option<crate::onnx_check::GraphInfo> {
    let g: crate::onnx_check::GraphInfo = serde_json::from_value(meta.get("graph")?.clone()).ok()?;
    crate::onnx_check::validate_graph_info(&g, manifest).ok()?;
    Some(g)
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
        labels: slot.manifest.profile_data.labels.clone(),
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

/// Validate request-level fields (after the registration snapshot has been bound) in the order
/// required by §3.1: sha256 -> items count -> params -> request_id length.
pub fn validate_bound_request(
    slot: &ModelSlot,
    req: &pb::InferRequest,
    request_id: &str,
    check_request_id_len: bool,
) -> CResult<DecodeParams> {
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
    Ok(DecodeParams::from_effective(&slot.manifest.inference_params, &req_params))
}

/// Validate request-level fields and resolve the current registration (legacy entry point; new
/// code binds a snapshot with [`bind_model`] at request receipt and calls
/// [`validate_bound_request`]).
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
        let models = read_lock(&engine.models);
        models.get(&req.model_id).cloned()
    };
    let slot = match slot {
        Some(s) => s,
        None => return Err(CErr::new(Code::ModelNotLoaded, format!("model `{}` is not loaded", req.model_id))),
    };
    if let ModelState::Error { message, .. } = &slot.state() {
        return Err(CErr::new(Code::ModelFailed, format!("model `{}` failed: {message}", slot.model_id)));
    }
    let params = validate_bound_request(&slot, req, request_id, check_request_id_len)?;
    Ok((slot, params))
}

/// Guard holding shm slot occupancy until terminal response.
pub struct ShmLease {
    engine: Arc<Engine>,
    /// session_id -> slots (pool_name, slot_index) to release; empty list means no lease
    sessions: Vec<(String, Vec<(String, u32)>)>,
}

impl ShmLease {
    pub fn empty(engine: Arc<Engine>) -> Self {
        Self { engine, sessions: Vec::new() }
    }
}

impl Drop for ShmLease {
    fn drop(&mut self) {
        if self.sessions.is_empty() {
            return;
        }
        let mut reg = lock(&self.engine.shm);
        release_occupancy(&mut reg, &self.sessions);
        reg.expire();
    }
}

fn release_occupancy(reg: &mut ShmRegistry, sessions: &[(String, Vec<(String, u32)>)]) {
    for (session_id, slots) in sessions {
        if let Some(sess) = reg.sessions.get_mut(session_id) {
            for (pool, idx) in slots {
                if let Some(p) = sess.pools.get_mut(pool) {
                    if let Some(occ) = p.occupied.get_mut(*idx as usize) {
                        *occ = false;
                    }
                }
            }
            sess.idle_since = Instant::now();
            sess.in_use.fetch_sub(1, Ordering::SeqCst);
        }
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

/// Validated per-item payload. Inline `pixels` are borrowed from the request and only
/// materialized after whole-request validation passes, so they are never cloned.
enum ItemData<'a> {
    Pixels { frame: pb::Frame, pixels: &'a [u8] },
    Shm { s: pb::ShmSlot, frame: pb::Frame },
    /// Encoded item whose decoded pixels stay in `encoded_decoded` until the request passes
    /// whole-request validation, so encoded and decoded copies are not held at the same time.
    Encoded { idx: usize },
}

struct CheckedItem<'a> {
    orig_w: u32,
    orig_h: u32,
    color: ColorFormat,
    data: ItemData<'a>,
}

/// An encoded payload that passed the cheap structural checks and still needs pixel decoding.
struct EncodedJob<'a> {
    idx: usize,
    data: &'a [u8],
    declared: Option<ImgFormat>,
}

/// Accumulate whole-request payload totals (`total`, `inline`, `decoded_raw`). Overflow is
/// reported as `INPUT_MISMATCH` (§3.2 算术安全); exceeding a limit as `PAYLOAD_TOO_LARGE`
/// without `item_index` (§3.2).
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
        .ok_or_else(|| CErr::new(Code::InputMismatch, "payload total overflow"))?;
    *inline = inline
        .checked_add(inline_add)
        .ok_or_else(|| CErr::new(Code::InputMismatch, "inline payload total overflow"))?;
    *decoded_total = decoded_total
        .checked_add(decoded)
        .ok_or_else(|| CErr::new(Code::InputMismatch, "decoded payload total overflow"))?;
    if *total > MAX_TOTAL_PAYLOAD_BYTES
        || *inline > MAX_INLINE_PAYLOAD_BYTES
        || *decoded_total > MAX_TOTAL_PAYLOAD_BYTES
    {
        return Err(CErr::new(Code::PayloadTooLarge, "request total payload exceeds limits"));
    }
    Ok(())
}

/// Full validation + payload materialization (copies shm into memory and acquires lease).
/// Validation follows §3.1: request-level fields, then per-item checks in item order
/// (structure/frame -> single limit -> stride/decode -> color -> shm static), then
/// whole-request totals, then atomic shm seq/occupy/read.
pub fn validate_and_prepare(
    engine: &Arc<Engine>,
    req: &pb::InferRequest,
    request_id: &str,
    same_machine: bool,
    check_request_id_len: bool,
) -> CResult<(PreparedRequest, ShmLease)> {
    let (slot, params) = validate_request_level(engine, req, request_id, check_request_id_len)?;
    prepare_bound(engine, &slot, params, req, request_id, same_machine)
}

/// Validate and materialize a request against an already-bound registration snapshot.
pub fn prepare_bound(
    engine: &Arc<Engine>,
    slot: &Arc<ModelSlot>,
    params: DecodeParams,
    req: &pb::InferRequest,
    _request_id: &str,
    same_machine: bool,
) -> CResult<(PreparedRequest, ShmLease)> {
    let target_color = slot.manifest.profile_data.input.color_format;

    // Cheap structural pre-scan of encoded payloads. Pixel decoding happens in parallel
    // windows during the ordered validation pass below, so the first failing item index and
    // check precedence match serial order and at most `workers` images are decoded ahead.
    let mut encoded_jobs: Vec<EncodedJob<'_>> = crate::alloc::with_capacity(req.items.len().min(MAX_ITEMS))
        .map_err(|_| CErr::new(Code::EngineUnavailable, "out of memory preparing request payload"))?;
    let mut encoded_errors: BTreeMap<usize, CErr> = BTreeMap::new();
    for (idx, item) in req.items.iter().enumerate() {
        let Some(payload) = item.payload.as_ref() else { continue };
        let Some(pb::pixel_payload::Storage::Encoded(enc)) = payload.storage.as_ref() else { continue };
        let idx_u32 = idx as u32;
        if item.frame.is_some() {
            encoded_errors.insert(idx, CErr::input_item(idx_u32, "frame must not be set for encoded payload"));
            continue;
        }
        if enc.data.is_empty() {
            encoded_errors.insert(idx, CErr::input_item(idx_u32, "encoded.data must not be empty"));
            continue;
        }
        let declared = match enc.format {
            None => None,
            Some(v) => match img_format_from_proto(v) {
                Some(f) => Some(f),
                None => {
                    encoded_errors.insert(idx, CErr::input_item(idx_u32, "invalid encoded.format"));
                    continue;
                }
            },
        };
        if (enc.data.len() as u64) > MAX_ITEM_PAYLOAD_BYTES {
            encoded_errors.insert(
                idx,
                CErr::new(Code::PayloadTooLarge, "item payload exceeds 128 MB").with_item(idx_u32),
            );
            continue;
        }
        encoded_jobs.push(EncodedJob { idx, data: enc.data.as_slice(), declared });
    }
    let mut encoded_decoded: BTreeMap<usize, CResult<imaging::DecodedImage>> = BTreeMap::new();
    let mut decoded_ok: BTreeMap<usize, imaging::DecodedImage> = BTreeMap::new();
    let mut next_encoded_job = 0usize;

    let mut checked: Vec<CheckedItem<'_>> = Vec::with_capacity(req.items.len());
    let mut shm_refs: Vec<(usize, pb::ShmSlot)> = Vec::new();
    let mut seen_identity: BTreeSet<(String, String, u32)> = BTreeSet::new();
    let mut seen_physical: BTreeSet<(String, u32)> = BTreeSet::new();
    // Whole-request totals are only checked after every item passes (§3.1).
    let mut total: u64 = 0;
    let mut inline: u64 = 0;
    let mut decoded_total: u64 = 0;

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
                    .ok_or_else(|| CErr::input_item(idx_u32, "frame is required for pixels payload"))?;
                let (w, h, cf) = validate_frame(&frame, idx_u32)?;
                let bytes = pix.len() as u64;
                if bytes > MAX_ITEM_PAYLOAD_BYTES {
                    return Err(CErr::new(Code::PayloadTooLarge, "item payload exceeds 128 MB").with_item(idx_u32));
                }
                validate_raw_pixels(w, h, cf, frame.stride, bytes, idx_u32)?;
                check_color_compat(cf, target_color, idx_u32)?;
                let _ = add_running_totals(&mut total, &mut inline, &mut decoded_total, bytes, bytes, 0);
                checked.push(CheckedItem {
                    orig_w: w,
                    orig_h: h,
                    color: cf,
                    data: ItemData::Pixels { frame, pixels: pix.as_slice() },
                });
            }
            pb::pixel_payload::Storage::Shm(slot_ref) => {
                let frame = item
                    .frame
                    .ok_or_else(|| CErr::input_item(idx_u32, "frame is required for shm payload"))?;
                let (w, h, cf) = validate_frame(&frame, idx_u32)?;
                let bytes = slot_ref.data_size;
                if bytes > MAX_ITEM_PAYLOAD_BYTES {
                    return Err(CErr::new(Code::PayloadTooLarge, "item payload exceeds 128 MB").with_item(idx_u32));
                }
                if !same_machine {
                    return Err(CErr::input_item(idx_u32, "shm payload requires a same-machine connection"));
                }
                validate_raw_pixels(w, h, cf, frame.stride, bytes, idx_u32)?;
                check_color_compat(cf, target_color, idx_u32)?;
                // Step 5: shm slot static validation (item order; first occurrence valid).
                {
                    let mut reg = lock(&engine.shm);
                    reg.expire();
                    check_shm_static(&reg, slot_ref, idx_u32)?;
                }
                let identity = (slot_ref.session_id.clone(), slot_ref.pool_name.clone(), slot_ref.slot_index);
                if !seen_identity.insert(identity) {
                    return Err(CErr::input_item(idx_u32, "duplicate shm slot reference"));
                }
                if !seen_physical.insert((slot_ref.pool_name.clone(), slot_ref.slot_index)) {
                    return Err(CErr::input_item(idx_u32, "duplicate physical shm slot reference"));
                }
                let _ = add_running_totals(&mut total, &mut inline, &mut decoded_total, bytes, 0, 0);
                shm_refs.push((idx, slot_ref.clone()));
                checked.push(CheckedItem {
                    orig_w: w,
                    orig_h: h,
                    color: cf,
                    data: ItemData::Shm { s: slot_ref.clone(), frame },
                });
            }
            pb::pixel_payload::Storage::Encoded(enc) => {
                if let Some(e) = encoded_errors.remove(&idx) {
                    return Err(e);
                }
                if !encoded_decoded.contains_key(&idx) {
                    // The ordered pass reached an encoded item not yet decoded: decode the
                    // next window of jobs in parallel so decode work overlaps across items.
                    let window_len = preprocess_workers(encoded_jobs.len());
                    let end = (next_encoded_job + window_len).min(encoded_jobs.len());
                    let window = &encoded_jobs[next_encoded_job..end];
                    next_encoded_job = end;
                    decode_encoded_window(window, preprocess_workers(window.len()), &mut encoded_decoded);
                }
                let decoded = match encoded_decoded.remove(&idx) {
                    Some(Ok(d)) => d,
                    Some(Err(e)) => return Err(e),
                    None => return Err(CErr::input_item(idx_u32, "encoded image: not decoded")),
                };
                let bytes = enc.data.len() as u64;
                let decoded_bytes = (decoded.width as u64)
                    .checked_mul(decoded.height as u64)
                    .and_then(|v| v.checked_mul(decoded.color.channels() as u64))
                    .ok_or_else(|| CErr::input_item(idx_u32, "arithmetic overflow"))?;
                check_color_compat(decoded.color, target_color, idx_u32)?;
                let _ = add_running_totals(&mut total, &mut inline, &mut decoded_total, bytes, bytes, decoded_bytes);
                let (orig_w, orig_h, color) = (decoded.width, decoded.height, decoded.color);
                decoded_ok.insert(idx, decoded);
                checked.push(CheckedItem {
                    orig_w,
                    orig_h,
                    color,
                    data: ItemData::Encoded { idx },
                });
            }
        }
    }

    // All items passed. Whole-request totals (§3.2) take precedence over shm occupancy.
    let mut total: u64 = 0;
    let mut inline: u64 = 0;
    let mut decoded_total: u64 = 0;
    for c in checked.iter() {
        match &c.data {
            ItemData::Pixels { pixels, .. } => {
                let n = pixels.len() as u64;
                add_running_totals(&mut total, &mut inline, &mut decoded_total, n, n, 0)?;
            }
            ItemData::Encoded { idx } => {
                // `pixels` is the decoded buffer; encoded length was tracked separately below.
                let n = decoded_ok
                    .get(idx)
                    .map_or(0, |d| d.pixels.len() as u64);
                add_running_totals(&mut total, &mut inline, &mut decoded_total, 0, 0, n)?;
            }
            ItemData::Shm { s, .. } => {
                let n = s.data_size;
                add_running_totals(&mut total, &mut inline, &mut decoded_total, n, 0, 0)?;
            }
        }
    }
    // Encoded payload byte lengths also count toward payload totals. Recompute from the request
    // for encoded items (their original bytes are not kept in CheckedItem to save memory).
    for (idx, item) in req.items.iter().enumerate() {
        if let Some(pb::PixelPayload { storage: Some(pb::pixel_payload::Storage::Encoded(enc)) }) =
            item.payload.as_ref()
        {
            let n = enc.data.len() as u64;
            let _ = idx;
            add_running_totals(&mut total, &mut inline, &mut decoded_total, n, n, 0)?;
        }
    }

    let mut lease = ShmLease::empty(engine.clone());
    let mut out_items: Vec<PreparedItem> = Vec::with_capacity(checked.len());
    if !shm_refs.is_empty() {
        let mut reg = lock(&engine.shm);
        reg.expire();
        // Atomic seq/occupied validation across all slots in item order.
        for (idx, s) in &shm_refs {
            let sess = reg
                .sessions
                .get(&s.session_id)
                .ok_or_else(|| CErr::input_item(*idx as u32, "unknown or expired shm session"))?;
            let pool = sess
                .pools
                .get(&s.pool_name)
                .ok_or_else(|| CErr::input_item(*idx as u32, "pool is not registered in session"))?;
            let si = s.slot_index as usize;
            if s.seq == 0 || s.seq <= pool.committed[si] {
                return Err(CErr::input_item(*idx as u32, "shm slot seq is stale or out of order"));
            }
            if pool.occupied[si] {
                return Err(CErr::new(Code::EngineUnavailable, "shm slot is occupied").with_item(*idx as u32));
            }
        }
        // All slots valid: commit seq and occupy atomically.
        let mut per_session: BTreeMap<String, Vec<(String, u32)>> = BTreeMap::new();
        for (_, s) in &shm_refs {
            let sess = reg.sessions.get_mut(&s.session_id).unwrap();
            let pool = sess.pools.get_mut(&s.pool_name).unwrap();
            let si = s.slot_index as usize;
            pool.committed[si] = s.seq;
            pool.occupied[si] = true;
            per_session.entry(s.session_id.clone()).or_default().push((s.pool_name.clone(), s.slot_index));
        }
        for s in per_session.keys() {
            if let Some(sess) = reg.sessions.get_mut(s) {
                sess.in_use.fetch_add(1, Ordering::SeqCst);
            }
        }
        lease.sessions = per_session.into_iter().collect();
        // Read slot data (seq commits persist even if a read fails).
        let mut data_by_idx: BTreeMap<usize, Vec<u8>> = BTreeMap::new();
        for (idx, s) in &shm_refs {
            let sess = reg.sessions.get(&s.session_id).unwrap();
            let pool = sess.pools.get(&s.pool_name).unwrap();
            let start = (s.slot_index as u64)
                .checked_mul(pool.slot_size)
                .and_then(|v| usize::try_from(v).ok())
                .ok_or_else(|| CErr::input_item(*idx as u32, "slot data out of mapped range"))?;
            let mut data = Vec::new();
            if let Err(e) = pool.mapped.read_into_detailed(start, s.data_size as usize, &mut data) {
                // `lease` drops and releases occupancy when returning.
                return Err(shm_read_error(*idx as u32, e));
            }
            data_by_idx.insert(*idx, data);
        }
        drop(reg);
        let mut shm_iter = data_by_idx.into_iter();
        for (idx, c) in checked.into_iter().enumerate() {
            match c.data {
                ItemData::Pixels { frame, pixels } => {
                    let compact = try_compact_rows_from_slice(pixels, c.orig_w, c.orig_h, c.color, frame.stride)
                        .map_err(|_| payload_oom(idx))?;
                    out_items.push(PreparedItem { orig_w: c.orig_w, orig_h: c.orig_h, color: c.color, pixels: compact });
                }
                ItemData::Encoded { idx } => {
                    let d = decoded_ok.remove(&idx).expect("decoded item in item order");
                    out_items.push(PreparedItem { orig_w: c.orig_w, orig_h: c.orig_h, color: c.color, pixels: d.pixels });
                }
                ItemData::Shm { s: _, frame } => {
                    let (_, raw) = shm_iter.next().expect("shm data in item order");
                    let compact = try_compact_rows_into_owned(raw, c.orig_w, c.orig_h, c.color, frame.stride)
                        .map_err(|_| payload_oom(idx))?;
                    out_items.push(PreparedItem { orig_w: c.orig_w, orig_h: c.orig_h, color: c.color, pixels: compact });
                }
            }
        }
    } else {
        for (idx, c) in checked.into_iter().enumerate() {
            match c.data {
                ItemData::Pixels { frame, pixels } => {
                    let compact = try_compact_rows_from_slice(pixels, c.orig_w, c.orig_h, c.color, frame.stride)
                        .map_err(|_| payload_oom(idx))?;
                    out_items.push(PreparedItem { orig_w: c.orig_w, orig_h: c.orig_h, color: c.color, pixels: compact });
                }
                ItemData::Encoded { idx } => {
                    let d = decoded_ok.remove(&idx).expect("decoded item in item order");
                    out_items.push(PreparedItem { orig_w: c.orig_w, orig_h: c.orig_h, color: c.color, pixels: d.pixels });
                }
                ItemData::Shm { .. } => unreachable!("shm refs collected"),
            }
        }
    }
    Ok((
        PreparedRequest { model: slot.clone(), params, items: out_items },
        lease,
    ))
}

/// Decode a window of encoded jobs, across up to `workers` threads, and store the per-item
/// results keyed by item index.
fn decode_encoded_window(
    window: &[EncodedJob<'_>],
    workers: usize,
    out: &mut BTreeMap<usize, CResult<imaging::DecodedImage>>,
) {
    let n = window.len();
    let workers = workers.min(n).max(1);
    if workers <= 1 {
        for job in window {
            out.insert(job.idx, decode_encoded_item(job.data, job.declared, job.idx as u32));
        }
        return;
    }
    let chunk_len = n.div_ceil(workers);
    let mut slots: Vec<Option<(usize, CResult<imaging::DecodedImage>)>> = (0..n).map(|_| None).collect();
    let mut panic_payload = None;
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        let mut rest: &mut [Option<(usize, CResult<imaging::DecodedImage>)>] = &mut slots;
        let mut start = 0usize;
        while start < n {
            let len = chunk_len.min(n - start);
            let (region, tail) = rest.split_at_mut(len);
            rest = tail;
            let jobs = &window[start..start + len];
            handles.push(scope.spawn(move || {
                for (k, job) in jobs.iter().enumerate() {
                    region[k] = Some((job.idx, decode_encoded_item(job.data, job.declared, job.idx as u32)));
                }
            }));
            start += len;
        }
        for handle in handles {
            if let Err(payload) = handle.join() {
                if panic_payload.is_none() {
                    panic_payload = Some(payload);
                }
            }
        }
    });
    if let Some(payload) = panic_payload {
        std::panic::resume_unwind(payload);
    }
    for (idx, r) in slots.into_iter().flatten() {
        out.insert(idx, r);
    }
}

/// Decode one encoded item and run the post-decode checks, mapping errors to item-scoped
/// errors. Used by the parallel pre-decode stage in `prepare_bound`.
fn decode_encoded_item(data: &[u8], declared: Option<ImgFormat>, idx_u32: u32) -> CResult<imaging::DecodedImage> {
    let decoded = imaging::decode_encoded(data, declared).map_err(|e| match e {
        imaging::ImgError::TooLarge(m) => {
            CErr::new(Code::PayloadTooLarge, format!("encoded image: {m}")).with_item(idx_u32)
        }
        other => CErr::input_item(idx_u32, format!("encoded image: {}", other.message())),
    })?;
    if decoded.width == 0 || decoded.height == 0 || decoded.width > 65536 || decoded.height > 65536 {
        return Err(CErr::input_item(idx_u32, "decoded image dimensions out of range"));
    }
    let decoded_bytes = (decoded.width as u64)
        .checked_mul(decoded.height as u64)
        .and_then(|v| v.checked_mul(decoded.color.channels() as u64))
        .ok_or_else(|| CErr::input_item(idx_u32, "arithmetic overflow"))?;
    if decoded_bytes > MAX_ITEM_PAYLOAD_BYTES {
        return Err(CErr::new(Code::PayloadTooLarge, "decoded image exceeds 128 MB").with_item(idx_u32));
    }
    Ok(decoded)
}

/// Map a mapped-pool read failure: range/IO failures keep the caller-error code and message,
/// while allocation failure is reported as a transient engine shortage.
fn shm_read_error(idx: u32, e: ReadError) -> CErr {
    match e {
        ReadError::OutOfMemory => {
            CErr::new(Code::EngineUnavailable, "out of memory reading shm slot data").with_item(idx)
        }
        ReadError::OutOfRange | ReadError::Io => CErr::input_item(idx, "slot data out of mapped range"),
    }
}

fn check_shm_static(reg: &ShmRegistry, s: &pb::ShmSlot, idx: u32) -> CResult<()> {
    if s.session_id.is_empty() {
        return Err(CErr::input_item(idx, "unknown or expired shm session"));
    }
    let sess = reg
        .sessions
        .get(&s.session_id)
        .ok_or_else(|| CErr::input_item(idx, "unknown or expired shm session"))?;
    let pool = sess
        .pools
        .get(&s.pool_name)
        .ok_or_else(|| CErr::input_item(idx, "pool is not registered in session"))?;
    if s.slot_index >= pool.slot_count {
        return Err(CErr::input_item(idx, "slot_index out of range"));
    }
    if s.data_size == 0 || s.data_size > pool.slot_size {
        return Err(CErr::input_item(idx, "data_size exceeds slot_size"));
    }
    Ok(())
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

/// Trim or compact a validated pixel buffer. When the row stride already equals the compact
/// width (no padding) the owned buffer is truncated in place and returned without copying;
/// padded rows are copied once into a new compact buffer.
#[cfg(test)]
fn compact_rows_into_owned(data: Vec<u8>, w: u32, h: u32, cf: ColorFormat, stride: u32) -> Vec<u8> {
    try_compact_rows_into_owned(data, w, h, cf, stride).expect("pixel buffer allocation failed")
}

fn try_compact_rows_into_owned(
    mut data: Vec<u8>,
    w: u32,
    h: u32,
    cf: ColorFormat,
    stride: u32,
) -> Result<Vec<u8>, ()> {
    let c = cf.channels();
    let row_bytes = w as usize * c;
    let s = if stride == 0 { row_bytes } else { stride as usize };
    let needed = row_bytes.checked_mul(h as usize).ok_or(())?;
    if s == row_bytes {
        data.truncate(needed);
        return Ok(data);
    }
    let mut out = crate::alloc::with_capacity::<u8>(needed).map_err(|_| ())?;
    for y in 0..h as usize {
        let start = y * s;
        let end = start + row_bytes;
        if end <= data.len() {
            out.extend_from_slice(&data[start..end]);
        } else {
            // Last row may be shorter than stride but validation guarantees width*C bytes.
            let avail = data.len().saturating_sub(start).min(row_bytes);
            out.extend_from_slice(&data[start..start + avail]);
            out.resize(out.len() + (row_bytes - avail), 0);
        }
    }
    Ok(out)
}

/// Copy a validated borrowed pixel buffer into a compact owned buffer (no intermediate clone).
fn try_compact_rows_from_slice(
    data: &[u8],
    w: u32,
    h: u32,
    cf: ColorFormat,
    stride: u32,
) -> Result<Vec<u8>, ()> {
    let c = cf.channels();
    let row_bytes = w as usize * c;
    let s = if stride == 0 { row_bytes } else { stride as usize };
    let needed = row_bytes.checked_mul(h as usize).ok_or(())?;
    if s == row_bytes {
        let n = needed.min(data.len());
        let mut out = crate::alloc::with_capacity::<u8>(n).map_err(|_| ())?;
        out.extend_from_slice(&data[..n]);
        return Ok(out);
    }
    let mut out = crate::alloc::with_capacity::<u8>(needed).map_err(|_| ())?;
    for y in 0..h as usize {
        let start = y * s;
        let end = start + row_bytes;
        if end <= data.len() {
            out.extend_from_slice(&data[start..end]);
        } else {
            let avail = data.len().saturating_sub(start).min(row_bytes);
            out.extend_from_slice(&data[start..start + avail]);
            out.resize(out.len() + (row_bytes - avail), 0);
        }
    }
    Ok(out)
}

fn payload_oom(idx: usize) -> CErr {
    CErr::new(Code::EngineUnavailable, "out of memory preparing request payload").with_item(idx as u32)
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

/// Execute a request against a registration snapshot. `lease` keeps the model in-flight for the
/// caller's chosen lifetime (terminal response / Submit result).
#[allow(clippy::too_many_arguments)]
pub fn execute_bound(
    engine: &Arc<Engine>,
    lease: &SlotLease,
    req: &pb::InferRequest,
    request_id: &str,
    same_machine: bool,
    check_request_id_len: bool,
    cancel: Option<&CancelToken>,
    deadline: Option<Instant>,
    start: Instant,
) -> CResult<(pb::InferResult, ShmLease)> {
    reset_panic_log_marker();
    let slot = lease.slot().clone();
    check_wait_abort(engine, cancel, deadline)?;
    let params = validate_bound_request(&slot, req, request_id, check_request_id_len)?;
    let (prepared, shm_lease) = prepare_bound(engine, &slot, params, req, request_id, same_machine)?;
    let result = engine.execute_prepared_queued(&slot, prepared, request_id, cancel, deadline, start)?;
    Ok((result, shm_lease))
}

/// Legacy entry point (CLI): validates, binds the current registration, executes and returns the
/// shm lease held until the response is sent.
pub fn execute_prepared(
    engine: &Arc<Engine>,
    req: &pb::InferRequest,
    request_id: &str,
    same_machine: bool,
    check_request_id_len: bool,
    start: Instant,
) -> CResult<(pb::InferResult, ShmLease)> {
    let binding = bind_model(engine, &req.model_id);
    match binding {
        ModelBinding::Rejected(e) => Err(e),
        ModelBinding::Lease(lease) => {
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                execute_bound(engine, &lease, req, request_id, same_machine, check_request_id_len, None, None, start)
            })) {
                Ok(r) => r,
                Err(payload) => {
                    log_request_panic(&lease.slot().model_id, request_id, payload.as_ref());
                    Err(CErr::new(Code::EngineUnavailable, "inference panicked"))
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_inference(
    slot: &Arc<ModelSlot>,
    guard: &ReplicaGuard,
    engine: &Engine,
    prepared: &PreparedRequest,
    request_id: &str,
    cancel: Option<&CancelToken>,
    deadline: Option<Instant>,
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
    let batch_fits = per_item_elems
        .and_then(|p| p.checked_mul(n_items))
        .and_then(|n| n.checked_mul(4))
        .is_some_and(|bytes| (bytes as u64) <= MAX_TOTAL_PAYLOAD_BYTES);
    let batchable = slot.graph.batchable && n_items > 1 && batch_fits;

    let mut preprocess_ns: u64 = 0;
    let mut infer_ns: u64 = 0;
    let mut postprocess_ns: u64 = 0;
    let workers = preprocess_workers(n_items);
    let results: Vec<pb::ItemResult> = if batchable {
        let per = per_item_elems.unwrap();
        with_scratch(engine, guard.replica(), per * n_items, cancel, deadline, |buf| {
            let t0 = Instant::now();
            stage_guard(&slot.model_id, request_id, STAGE_PREPROCESS, || {
                preprocess_batch(
                    &prepared.items,
                    buf,
                    per,
                    target_w,
                    target_h,
                    dst_color,
                    task,
                    request_id,
                )
            })?;
            preprocess_ns = preprocess_ns.saturating_add(t0.elapsed().as_nanos() as u64);
            let t0 = Instant::now();
            let outs = run_session(guard, slot, request_id, buf, &[n_items, 3, target_h as usize, target_w as usize])?;
            infer_ns = infer_ns.saturating_add(t0.elapsed().as_nanos() as u64);
            let mapped = map_outputs(slot, &outs)?;
            let t0 = Instant::now();
            let decoded = stage_guard(&slot.model_id, request_id, STAGE_POSTPROCESS, || {
                decode_items(slot, &prepared.params, &mapped, &prepared.items, workers)
            })?;
            postprocess_ns = postprocess_ns.saturating_add(t0.elapsed().as_nanos() as u64);
            Ok::<Vec<pb::ItemResult>, CErr>(decoded)
        })?
    } else if batch_fits && n_items > 1 && workers > 1 {
        // Not batch-inferable, but all per-item tensors fit the payload budget: preprocess
        // every item in parallel up front, then run single-item inference sequentially and
        // decode each window of outputs in parallel.
        let per = per_item_elems.unwrap();
        with_scratch(engine, guard.replica(), per * n_items, cancel, deadline, |buf| {
            let t0 = Instant::now();
            stage_guard(&slot.model_id, request_id, STAGE_PREPROCESS, || {
                preprocess_batch(
                    &prepared.items,
                    buf,
                    per,
                    target_w,
                    target_h,
                    dst_color,
                    task,
                    request_id,
                )
            })?;
            preprocess_ns = preprocess_ns.saturating_add(t0.elapsed().as_nanos() as u64);
            let mut results = Vec::with_capacity(n_items);
            let mut pending: Vec<(usize, RawSessionOutputs)> = Vec::with_capacity(workers);
            let mut err: Option<CErr> = None;
            for i in 0..n_items {
                let tensor = &buf[i * per..(i + 1) * per];
                let t0 = Instant::now();
                let outs = match run_session(guard, slot, request_id, tensor, &[1, 3, target_h as usize, target_w as usize]) {
                    Ok(outs) => outs,
                    Err(e) => {
                        err = Some(e);
                        break;
                    }
                };
                infer_ns = infer_ns.saturating_add(t0.elapsed().as_nanos() as u64);
                pending.push((i, outs));
                if pending.len() == workers {
                    let t0 = Instant::now();
                    stage_guard(&slot.model_id, request_id, STAGE_POSTPROCESS, || {
                        decode_window_into(slot, &prepared.params, &prepared.items, &pending, workers, &mut results)
                    })?;
                    postprocess_ns = postprocess_ns.saturating_add(t0.elapsed().as_nanos() as u64);
                    pending.clear();
                }
            }
            if !pending.is_empty() {
                let t0 = Instant::now();
                stage_guard(&slot.model_id, request_id, STAGE_POSTPROCESS, || {
                    decode_window_into(slot, &prepared.params, &prepared.items, &pending, workers, &mut results)
                })?;
                postprocess_ns = postprocess_ns.saturating_add(t0.elapsed().as_nanos() as u64);
            }
            if let Some(e) = err {
                return Err(e);
            }
            Ok::<Vec<pb::ItemResult>, CErr>(results)
        })?
    } else {
        // Reuse one tensor buffer across items instead of allocating per item. Apply the same
        // 512 MiB canvas guard as preprocessing before allocating it.
        let per = per_item_elems
            .filter(|&p| (p as u64) * 4 <= 512 * 1024 * 1024)
            .ok_or_else(|| CErr::new(Code::EngineUnavailable, "profile input tensor exceeds 512 MiB"))?;
        with_scratch(engine, guard.replica(), per, cancel, deadline, |scratch| {
            let mut results = Vec::with_capacity(n_items);
            let mut pending: Vec<(usize, RawSessionOutputs)> = Vec::with_capacity(workers);
            let mut err: Option<CErr> = None;
            for i in 0..n_items {
                let item = &prepared.items[i];
                let t0 = Instant::now();
                let img = geom::ImageRef::new(item.orig_w, item.orig_h, item.color, &item.pixels);
                let pre = geom::preprocess_for_profile_into(
                    img,
                    target_w,
                    target_h,
                    dst_color,
                    task,
                    Some((request_id, i)),
                    scratch,
                )
                .map_err(|mut e| {
                    e.item_index = Some(i as u32);
                    e
                });
                preprocess_ns = preprocess_ns.saturating_add(t0.elapsed().as_nanos() as u64);
                if let Err(e) = pre {
                    err = Some(e);
                    break;
                }
                let t0 = Instant::now();
                let outs = match run_session(guard, slot, request_id, scratch, &[1, 3, target_h as usize, target_w as usize]) {
                    Ok(outs) => outs,
                    Err(e) => {
                        err = Some(e);
                        break;
                    }
                };
                infer_ns = infer_ns.saturating_add(t0.elapsed().as_nanos() as u64);
                pending.push((i, outs));
                if pending.len() == workers {
                    let t0 = Instant::now();
                    stage_guard(&slot.model_id, request_id, STAGE_POSTPROCESS, || {
                        decode_window_into(slot, &prepared.params, &prepared.items, &pending, workers, &mut results)
                    })?;
                    postprocess_ns = postprocess_ns.saturating_add(t0.elapsed().as_nanos() as u64);
                    pending.clear();
                }
            }
            if !pending.is_empty() {
                let t0 = Instant::now();
                stage_guard(&slot.model_id, request_id, STAGE_POSTPROCESS, || {
                    decode_window_into(slot, &prepared.params, &prepared.items, &pending, workers, &mut results)
                })?;
                postprocess_ns = postprocess_ns.saturating_add(t0.elapsed().as_nanos() as u64);
            }
            if let Some(e) = err {
                return Err(e);
            }
            Ok::<Vec<pb::ItemResult>, CErr>(results)
        })?
    };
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

/// Cached worker configuration resolved once per process: `VLENY_PREPROCESS_THREADS`
/// (parsed, non-zero) and the available CPU parallelism.
struct WorkerConfig {
    configured: Option<usize>,
    parallelism: usize,
}

fn worker_config() -> &'static WorkerConfig {
    static CONFIG: std::sync::OnceLock<WorkerConfig> = std::sync::OnceLock::new();
    CONFIG.get_or_init(|| WorkerConfig {
        configured: std::env::var("VLENY_PREPROCESS_THREADS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|v| *v > 0),
        parallelism: std::thread::available_parallelism().map_or(1, std::num::NonZero::get),
    })
}

/// Worker count for request-local preprocessing (`VLENY_PREPROCESS_THREADS`, default
/// `min(available_parallelism, 4)`), clamped to `[1, n_items]`. The configuration is
/// resolved once and cached for the lifetime of the process.
fn preprocess_workers(n_items: usize) -> usize {
    let cfg = worker_config();
    preprocess_worker_count(n_items, cfg.configured, cfg.parallelism)
}

fn preprocess_worker_count(n_items: usize, configured: Option<usize>, parallelism: usize) -> usize {
    let default = parallelism.clamp(1, 4);
    let wanted = configured.unwrap_or(default).max(1);
    wanted.min(n_items.max(1))
}

/// Preprocess every item into its contiguous `per`-element slot in `buf`, splitting the items
/// across up to `preprocess_workers(n_items)` threads. On failure the error of the lowest
/// failing item index is returned, matching serial item order.
#[allow(clippy::too_many_arguments)]
fn preprocess_batch(
    items: &[PreparedItem],
    buf: &mut [f32],
    per: usize,
    target_w: u32,
    target_h: u32,
    dst_color: ColorFormat,
    task: Task,
    request_id: &str,
) -> CResult<()> {
    let n = items.len();
    let workers = preprocess_workers(n);
    if workers <= 1 {
        for (i, item) in items.iter().enumerate() {
            let img = geom::ImageRef::new(item.orig_w, item.orig_h, item.color, &item.pixels);
            geom::preprocess_for_profile_into(
                img,
                target_w,
                target_h,
                dst_color,
                task,
                Some((request_id, i)),
                &mut buf[i * per..(i + 1) * per],
            )
            .map_err(|mut e| {
                e.item_index = Some(i as u32);
                e
            })?;
        }
        return Ok(());
    }
    let chunk_len = n.div_ceil(workers);
    let mut errors: Vec<(usize, CErr)> = Vec::new();
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        let mut rest: &mut [f32] = buf;
        let mut start = 0usize;
        while start < n {
            let len = chunk_len.min(n - start);
            let (region, tail) = rest.split_at_mut(len * per);
            rest = tail;
            let items = &items[start..start + len];
            handles.push(scope.spawn(move || -> Result<(), (usize, CErr)> {
                for (k, item) in items.iter().enumerate() {
                    let i = start + k;
                    let img = geom::ImageRef::new(item.orig_w, item.orig_h, item.color, &item.pixels);
                    geom::preprocess_for_profile_into(
                        img,
                        target_w,
                        target_h,
                        dst_color,
                        task,
                        Some((request_id, i)),
                        &mut region[k * per..(k + 1) * per],
                    )
                    .map_err(|mut e| {
                        e.item_index = Some(i as u32);
                        (i, e)
                    })?;
                }
                Ok(())
            }));
            start += len;
        }
        for handle in handles {
            match handle.join() {
                Ok(Ok(())) => {}
                Ok(Err(e)) => errors.push(e),
                Err(_) => errors.push((usize::MAX, CErr::new(Code::EngineUnavailable, "preprocessing panicked"))),
            }
        }
    });
    if let Some((_, e)) = errors.into_iter().min_by_key(|(i, _)| *i) {
        return Err(e);
    }
    Ok(())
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
    Ok(item_result_from(out))
}

fn item_result_from(out: decode::ItemOutput) -> pb::ItemResult {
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
    pb::ItemResult {
        detections,
        scores: out
            .scores
            .into_iter()
            .map(|s| pb::ClassScore { class_id: s.class_id, label: s.label, score: s.score })
            .collect(),
    }
}

/// Run `f` over indices `0..n`, split across up to `workers` threads, storing each result
/// in a preallocated slot. A panic in a worker is re-raised on the caller's thread after all
/// workers have joined, matching serial panic propagation.
fn parallel_map_slots<T: Send>(n: usize, workers: usize, f: impl Fn(usize) -> T + Sync) -> Vec<Option<T>> {
    let workers = workers.min(n).max(1);
    let mut slots: Vec<Option<T>> = (0..n).map(|_| None).collect();
    if workers <= 1 {
        for (i, slot) in slots.iter_mut().enumerate() {
            *slot = Some(f(i));
        }
        return slots;
    }
    let chunk_len = n.div_ceil(workers);
    let f = &f;
    let mut panic_payload = None;
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        let mut rest: &mut [Option<T>] = &mut slots;
        let mut start = 0usize;
        while start < n {
            let len = chunk_len.min(n - start);
            let (region, tail) = rest.split_at_mut(len);
            rest = tail;
            handles.push(scope.spawn(move || {
                for (k, slot) in region.iter_mut().enumerate() {
                    *slot = Some(f(start + k));
                }
            }));
            start += len;
        }
        for handle in handles {
            if let Err(payload) = handle.join() {
                if panic_payload.is_none() {
                    panic_payload = Some(payload);
                }
            }
        }
    });
    if let Some(payload) = panic_payload {
        std::panic::resume_unwind(payload);
    }
    slots
}

/// Decode every item from shared outputs, across up to `workers` threads. Results are
/// returned in item order; on failure the error of the lowest failing item index is
/// returned, matching serial order.
fn decode_items(
    slot: &ModelSlot,
    params: &DecodeParams,
    outs: &RawOutputs<'_>,
    items: &[PreparedItem],
    workers: usize,
) -> CResult<Vec<pb::ItemResult>> {
    decode_items_offset(slot, params, outs, items, 0, workers)
}

/// Decode `items` from shared batch outputs starting at batch index `offset` (used by
/// cross-request batches where each member owns the slice `[offset, offset + items.len())`).
fn decode_items_offset(
    slot: &ModelSlot,
    params: &DecodeParams,
    outs: &RawOutputs<'_>,
    items: &[PreparedItem],
    offset: usize,
    workers: usize,
) -> CResult<Vec<pb::ItemResult>> {
    let n = items.len();
    let slots = parallel_map_slots(n, workers, |i| decode_item(slot, params, outs, offset + i, &items[i]));
    let mut results = Vec::with_capacity(n);
    let mut errors: Vec<(usize, CErr)> = Vec::new();
    for (i, r) in slots.into_iter().enumerate() {
        match r {
            Some(Ok(v)) => results.push(v),
            Some(Err(e)) => errors.push((i, e)),
            None => errors.push((i, CErr::new(Code::EngineUnavailable, "postprocessing panicked"))),
        }
    }
    if let Some((_, e)) = errors.into_iter().min_by_key(|(i, _)| *i) {
        return Err(e);
    }
    Ok(results)
}

/// Decode a window of individually inferred items in parallel and append the results to
/// `out` in item order. On failure the error of the lowest failing item index in the
/// window is returned, matching serial order.
fn decode_window_into(
    slot: &ModelSlot,
    params: &DecodeParams,
    items: &[PreparedItem],
    pending: &[(usize, RawSessionOutputs)],
    workers: usize,
    out: &mut Vec<pb::ItemResult>,
) -> CResult<()> {
    let slots = parallel_map_slots(pending.len(), workers, |k| {
        let (i, outs) = &pending[k];
        map_outputs(slot, outs).and_then(|mapped| decode_item(slot, params, &mapped, 0, &items[*i]))
    });
    let mut results = Vec::with_capacity(pending.len());
    let mut errors: Vec<(usize, CErr)> = Vec::new();
    for ((i, _), r) in pending.iter().zip(slots) {
        match r {
            Some(Ok(v)) => results.push(v),
            Some(Err(e)) => errors.push((*i, e)),
            None => errors.push((*i, CErr::new(Code::EngineUnavailable, "postprocessing panicked"))),
        }
    }
    if let Some((_, e)) = errors.into_iter().min_by_key(|(i, _)| *i) {
        return Err(e);
    }
    out.extend(results);
    Ok(())
}

fn run_session(
    guard: &ReplicaGuard,
    slot: &ModelSlot,
    request_id: &str,
    input: &[f32],
    shape: &[usize],
) -> CResult<RawSessionOutputs> {
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut backend = lock(guard.backend());
        backend.run(input, shape)
    }));
    match res {
        Ok(r) => r,
        Err(payload) => {
            // The session state is unknown after a panic: mark the replica so the guard drops
            // and discards it instead of reusing it for later requests.
            guard.replica().mark_unhealthy();
            log_panic(&slot.model_id, request_id, stage_name(STAGE_INFER), panic_payload_message(payload.as_ref()));
            STAGE_PANIC_LOGGED.with(|f| f.set(true));
            Err(CErr::new(Code::EngineUnavailable, "inference panicked"))
        }
    }
}

type RawSessionOutputs = Vec<(String, DynValue)>;

/// Borrow tensor data from the still-alive session outputs into `RawOutputs`.
fn map_outputs<'a>(slot: &ModelSlot, outs: &'a RawSessionOutputs) -> CResult<RawOutputs<'a>> {
    let mut map = RawOutputs::new();
    for b in &slot.manifest.outputs {
        if let Some((_, value)) = outs.iter().find(|(name, _)| *name == b.name) {
            let (shape, data) = value
                .try_extract_tensor::<f32>()
                .map_err(|e| CErr::new(Code::EngineUnavailable, format!("Failed to extract output '{}': {e}", b.name)))?;
            let shape: Vec<usize> = shape.iter().map(|&d| d as usize).collect();
            map.insert(b.role.clone(), (shape, Cow::Borrowed(data)));
        }
    }
    Ok(map)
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

/// Snapshot payload bytes synchronously before `SubmitResponse` (§3.5 / §3.8): inline pixels
/// and encoded payloads are moved out of the request without copying; shm slots are validated,
/// their seq committed and occupancy taken and released within this call after the bytes are
/// read. Validation errors belonging to individual items are kept per item and reported later
/// as terminal results.
pub fn snapshot_payloads(engine: &Arc<Engine>, req: pb::InferRequest, same_machine: bool) -> PayloadSnapshot {
    let mut items: Vec<SnapshotItem> = Vec::with_capacity(req.items.len());
    let mut shm_pending: Vec<(usize, pb::ShmSlot)> = Vec::new();
    let mut seen_identity: BTreeSet<(String, String, u32)> = BTreeSet::new();
    let mut seen_physical: BTreeSet<(String, u32)> = BTreeSet::new();
    let mut has_reject = false;
    for (idx, item) in req.items.into_iter().enumerate() {
        let frame = item.frame;
        let payload = match item.payload {
            Some(p) => p,
            None => {
                has_reject = true;
                items.push(SnapshotItem { frame, storage: SnapshotStorage::Reject(CErr::input_item(idx as u32, "payload not set")) });
                continue;
            }
        };
        match payload.storage {
            None => {
                has_reject = true;
                items.push(SnapshotItem { frame, storage: SnapshotStorage::Reject(CErr::input_item(idx as u32, "payload.storage is not set")) });
            }
            Some(pb::pixel_payload::Storage::Pixels(p)) => items.push(SnapshotItem { frame, storage: SnapshotStorage::Pixels(p) }),
            Some(pb::pixel_payload::Storage::Encoded(e)) => {
                items.push(SnapshotItem { frame, storage: SnapshotStorage::Encoded { data: e.data, format: e.format } })
            }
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
                    has_reject = true;
                    items.push(SnapshotItem { frame, storage: SnapshotStorage::Reject(e) });
                } else {
                    shm_pending.push((idx, s.clone()));
                    items.push(SnapshotItem { frame, storage: SnapshotStorage::PendingShm(s) });
                }
            }
        }
    }
    if !shm_pending.is_empty() {
        let mut reg = lock(&engine.shm);
        reg.expire();
        let mut item_err: BTreeMap<usize, CErr> = BTreeMap::new();
        if !has_reject {
            // Static checks per item in item order; a bad item still lets later valid shm items be
            // read and released before SubmitResponse so no slot occupancy leaks.
            let mut valid: Vec<(usize, pb::ShmSlot)> = Vec::new();
            for (idx, s) in &shm_pending {
                match check_shm_static(&reg, s, *idx as u32) {
                    Ok(()) => valid.push((*idx, s.clone())),
                    Err(e) => {
                        item_err.insert(*idx, e);
                    }
                }
            }
            // seq then occupancy across all valid slots before any mutation.
            let mut seq_ok = true;
            for (idx, s) in &valid {
                let sess = reg.sessions.get(&s.session_id).unwrap();
                let pool = sess.pools.get(&s.pool_name).unwrap();
                let si = s.slot_index as usize;
                if s.seq == 0 || s.seq <= pool.committed[si] {
                    item_err.insert(*idx, CErr::input_item(*idx as u32, "stale shm seq"));
                    seq_ok = false;
                    break;
                }
            }
            let mut occ_ok = seq_ok;
            if seq_ok {
                for (idx, s) in &valid {
                    let sess = reg.sessions.get(&s.session_id).unwrap();
                    let pool = sess.pools.get(&s.pool_name).unwrap();
                    let si = s.slot_index as usize;
                    if pool.occupied[si] {
                        item_err.insert(*idx, CErr::new(Code::EngineUnavailable, "shm slot occupied").with_item(*idx as u32));
                        occ_ok = false;
                        break;
                    }
                }
            }
            if occ_ok {
                // Commit seq for all referenced slots (persists even if a read fails) and take
                // occupancy for the read; occupancy is released before SubmitResponse.
                for (_, s) in &valid {
                    let sess = reg.sessions.get_mut(&s.session_id).unwrap();
                    let pool = sess.pools.get_mut(&s.pool_name).unwrap();
                    let si = s.slot_index as usize;
                    pool.committed[si] = s.seq;
                    pool.occupied[si] = true;
                }
                let mut per_session: BTreeMap<String, Vec<(String, u32)>> = BTreeMap::new();
                for (_, s) in &valid {
                    per_session.entry(s.session_id.clone()).or_default().push((s.pool_name.clone(), s.slot_index));
                }
                for sess_id in per_session.keys() {
                    if let Some(sess) = reg.sessions.get_mut(sess_id) {
                        sess.in_use.fetch_add(1, Ordering::SeqCst);
                    }
                }
                let mut reads: Vec<(usize, Result<Vec<u8>, ReadError>)> = Vec::new();
                for (idx, s) in &valid {
                    let sess = reg.sessions.get(&s.session_id).unwrap();
                    let pool = sess.pools.get(&s.pool_name).unwrap();
                    let mut data = Vec::new();
                    let r = usize::try_from(s.slot_index as u64 * pool.slot_size)
                        .map_err(|_| ReadError::OutOfRange)
                        .and_then(|start| pool.mapped.read_into_detailed(start, s.data_size as usize, &mut data).map(|()| data));
                    reads.push((*idx, r));
                }
                let released: Vec<(String, Vec<(String, u32)>)> = per_session.into_iter().collect();
                release_occupancy(&mut reg, &released);
                reg.expire();
                for (idx, r) in reads {
                    match r {
                        Ok(data) => items[idx].storage = SnapshotStorage::Pixels(data),
                        Err(e) => {
                            item_err.insert(idx, shm_read_error(idx as u32, e));
                        }
                    }
                }
            }
        }
        for (idx, e) in item_err {
            items[idx].storage = SnapshotStorage::Reject(e);
        }
    }
    PayloadSnapshot { items }
}

/// Convert a snapshot to an InferRequest; rejected items become empty items whose error is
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

#[cfg(test)]
mod preprocess_parallel_tests {
    use super::*;

    #[test]
    fn worker_count_defaults_and_clamps() {
        assert_eq!(preprocess_worker_count(1, None, 8), 1);
        assert_eq!(preprocess_worker_count(64, None, 1), 1);
        assert_eq!(preprocess_worker_count(64, None, 8), 4);
        assert_eq!(preprocess_worker_count(2, None, 8), 2);
        assert_eq!(preprocess_worker_count(64, Some(3), 8), 3);
        assert_eq!(preprocess_worker_count(64, Some(16), 8), 16);
    }

    #[test]
    fn parallel_preprocess_preserves_order_and_error_index() {
        let make = |w: u32, h: u32, v: u8| PreparedItem {
            orig_w: w,
            orig_h: h,
            color: ColorFormat::Rgb,
            pixels: vec![v; (w * h * 3) as usize],
        };
        let items = vec![make(8, 8, 10), make(8, 8, 20), make(8, 8, 30), make(8, 8, 40), make(8, 8, 50)];
        let per = 3 * 16 * 16;
        let mut buf = vec![0f32; per * items.len()];
        preprocess_batch(&items, &mut buf, per, 16, 16, ColorFormat::Rgb, Task::Detection, "r").unwrap();
        // Uniform source pixels give distinct, order-preserving tensors.
        for (i, item) in items.iter().enumerate() {
            let expected = item.pixels[0] as f32 / 255.0;
            let slot = &buf[i * per..(i + 1) * per];
            assert!(slot.iter().all(|&v| (v - expected).abs() < 1e-6), "item {i}");
        }
        // RGB source with a GRAY profile target fails color reduction for every item; the
        // reported error index must be the lowest failing one.
        let mut bad = vec![make(8, 8, 10), make(8, 8, 20)];
        bad[1].orig_w = 8;
        let mut buf = vec![0f32; per * bad.len()];
        let err = preprocess_batch(&bad, &mut buf, per, 16, 16, ColorFormat::Gray, Task::Detection, "r")
            .unwrap_err();
        assert_eq!(err.item_index, Some(0));
    }

    #[test]
    fn compact_rows_reuses_unpadded_buffer_and_strips_padding() {
        // Stride equals width * channels: the owned buffer is reused (no copy) as-is.
        let data: Vec<u8> = (1..=12).collect();
        let ptr = data.as_ptr();
        let out = compact_rows_into_owned(data, 2, 2, ColorFormat::Rgb, 6);
        assert_eq!(out, (1..=12).collect::<Vec<u8>>());
        assert_eq!(out.as_ptr(), ptr);
        // stride == 0 is treated as compact and also reuses the buffer.
        let data = vec![1u8, 2, 3, 4, 5, 6];
        let ptr = data.as_ptr();
        let out = compact_rows_into_owned(data, 2, 1, ColorFormat::Rgb, 0);
        assert_eq!(out, vec![1, 2, 3, 4, 5, 6]);
        assert_eq!(out.as_ptr(), ptr);
        // Padded rows are copied into a compact buffer.
        let padded = vec![1, 2, 3, 4, 5, 6, 9, 9, 7, 8, 9, 10, 11, 12, 9, 9];
        let out = compact_rows_into_owned(padded, 2, 2, ColorFormat::Rgb, 8);
        assert_eq!(out, (1..=12).collect::<Vec<u8>>());
    }
}

#[cfg(test)]
mod replica_tests {
    use super::*;

    #[test]
    fn idle_ttl_parsing() {
        assert_eq!(parse_replica_idle_ttl(None), Some(Duration::from_millis(DEFAULT_REPLICA_IDLE_TTL_MS)));
        assert_eq!(parse_replica_idle_ttl(Some("0")), None);
        assert_eq!(parse_replica_idle_ttl(Some(" 250 ")), Some(Duration::from_millis(250)));
        assert_eq!(parse_replica_idle_ttl(Some("bogus")), Some(Duration::from_millis(DEFAULT_REPLICA_IDLE_TTL_MS)));
        assert_eq!(parse_replica_idle_ttl(Some("-1")), Some(Duration::from_millis(DEFAULT_REPLICA_IDLE_TTL_MS)));
    }

    #[test]
    fn backoff_doubles_and_caps() {
        assert_eq!(replica_backoff_delay(1), Duration::from_millis(1_000));
        assert_eq!(replica_backoff_delay(2), Duration::from_millis(2_000));
        assert_eq!(replica_backoff_delay(3), Duration::from_millis(4_000));
        assert_eq!(replica_backoff_delay(5), Duration::from_millis(16_000));
        assert_eq!(replica_backoff_delay(6), Duration::from_millis(30_000));
        assert_eq!(replica_backoff_delay(100), Duration::from_millis(MAX_REPLICA_BACKOFF_MS));
        assert_eq!(replica_backoff_delay(0), Duration::from_millis(1_000));
    }

    #[test]
    fn idle_expiry_check() {
        let now = Instant::now();
        let ttl = Duration::from_millis(50);
        assert!(!replica_idle_expired(None, now, ttl));
        assert!(!replica_idle_expired(Some(now), now, ttl));
        assert!(replica_idle_expired(Some(now - ttl), now, ttl));
        assert!(replica_idle_expired(Some(now - Duration::from_millis(80)), now, ttl));
    }
}

#[cfg(test)]
mod waiter_tests {
    use super::*;

    fn w(seq: u64, arrived: Instant, deadline: Option<Instant>) -> Waiter {
        Waiter { seq, arrived, deadline }
    }

    #[test]
    fn earlier_deadline_precedes_later_deadline() {
        let now = Instant::now();
        let late = w(1, now, Some(now + Duration::from_secs(10)));
        let soon = w(2, now, Some(now + Duration::from_secs(2)));
        assert!(waiter_precedes(&soon, &late, now));
        assert!(!waiter_precedes(&late, &soon, now));
    }

    #[test]
    fn deadline_bearing_precedes_no_deadline() {
        let now = Instant::now();
        let plain = w(1, now, None);
        let urgent = w(2, now, Some(now + Duration::from_secs(5)));
        assert!(waiter_precedes(&urgent, &plain, now));
        assert!(!waiter_precedes(&plain, &urgent, now));
    }

    #[test]
    fn same_priority_is_fifo_and_deadline_ties_are_fifo() {
        let now = Instant::now();
        let a = w(1, now, None);
        let b = w(2, now, None);
        assert!(waiter_precedes(&a, &b, now));
        let c = w(3, now, Some(now + Duration::from_secs(5)));
        let d = w(4, now, Some(now + Duration::from_secs(5)));
        assert!(waiter_precedes(&c, &d, now));
    }

    #[test]
    fn aged_waiter_promoted_above_deadline_waiters() {
        let now = Instant::now();
        let old_arrived = now - Duration::from_millis(WAITER_AGING_MS + 1);
        let aged = w(1, old_arrived, None);
        let urgent = w(2, now, Some(now + Duration::from_secs(1)));
        assert!(waiter_precedes(&aged, &urgent, now));
        // Two aged waiters stay FIFO among themselves.
        let aged2 = w(3, old_arrived, Some(now + Duration::from_secs(1)));
        assert!(waiter_precedes(&aged, &aged2, now));
    }

    #[test]
    fn queue_head_only_for_best_waiter() {
        let now = Instant::now();
        let plain = w(1, now, None);
        let urgent = w(2, now, Some(now + Duration::from_secs(1)));
        let queue = vec![plain, urgent];
        assert!(is_queue_head(&queue, &urgent, now));
        assert!(!is_queue_head(&queue, &plain, now));
        assert!(is_queue_head(&[plain], &plain, now));
    }
}
