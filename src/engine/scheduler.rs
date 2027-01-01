//! Engine scheduler: replica acquisition, waiter queue and dynamic batching.

use crate::cuda_preprocess::{CudaImage, CudaPreprocessParams};
use crate::decode::TensorData;
use crate::err::{CErr, CResult, Code};
use crate::geom;
use crate::manifest::{InputSize, Precision};
use crate::pb;
use ort::value::PrimitiveTensorElementType;
use std::borrow::Cow;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};
use super::execute::{CudaRunAttempt, cuda_run_session, decode_item, parallel_map_slots, preprocess_item};
use super::{
    Backend, CancelToken, Engine, MAX_EVENT_WAIT, MAX_RESPONSE_BYTES, MAX_TOTAL_PAYLOAD_BYTES, ModelSlot,
    PreparedRequest, RawSessionOutputs, RunOutput, WaiterEvent,
    STAGE_POSTPROCESS, STAGE_PREPROCESS, check_wait_abort, decode_items_offset, lock, map_outputs, preprocess_batch,
    preprocess_workers, run_inference, run_session, stage_guard, wait_budget,
};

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

pub(crate) fn next_waiter_seq() -> u64 {
    static SEQ: AtomicU64 = AtomicU64::new(1);
    SEQ.fetch_add(1, Ordering::Relaxed)
}

/// Priority class: 0 = aged (starving, FIFO), 1 = has a deadline (EDF), 2 = no deadline (FIFO).
pub(crate) fn waiter_class(w: &Waiter, now: Instant) -> u8 {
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
        let next_head: Option<u64>;
        {
            let mut inner = lock(&self.slot.inner);
            inner.waiters.retain(|w| w.seq != self.seq);
            inner.batch_entries.retain(|e| e.waiter.seq != self.seq);
            next_head = queue_head_seq(&inner.waiters, Instant::now());
        }
        lock(&self.slot.wait_events).remove(&self.seq);
        // Removing a waiter may change the queue head: wake the new head's single waiter.
        if let Some(seq) = next_head {
            self.slot.notify_waiter(seq);
        }
    }
}

/// Sequence number of the highest-priority waiter in `waiters`, or `None` when empty.
pub(crate) fn queue_head_seq(waiters: &[Waiter], now: Instant) -> Option<u64> {
    waiters
        .iter()
        .min_by(|a, b| {
            if waiter_precedes(a, b, now) {
                std::cmp::Ordering::Less
            } else if waiter_precedes(b, a, now) {
                std::cmp::Ordering::Greater
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .map(|w| w.seq)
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

/// The tensor index stays fixed even when preprocessing leaves a hole in the batch.
struct BatchItem {
    member: usize,
    local: usize,
    batch: usize,
}

struct Timed<T> {
    start: Instant,
    end: Instant,
    result: CResult<T>,
}

/// Catch inside the worker so a panic cannot skip the next request in its chunk.
fn batch_stage<T>(model_id: &str, request_id: &str, stage: u8, f: impl FnOnce() -> CResult<T>) -> Timed<T> {
    let start = Instant::now();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| stage_guard(model_id, request_id, stage, f)))
        .unwrap_or_else(|_| {
            let message = if stage == STAGE_PREPROCESS { "preprocessing panicked" } else { "postprocessing panicked" };
            Err(CErr::new(Code::EngineUnavailable, message).mark_panic_logged())
        });
    Timed { start, end: Instant::now(), result }
}

/// Consume one member's slots in local order. Parallel durations overlap, so use their span.
fn collect_stage<T>(slots: &mut [Option<Timed<T>>]) -> CResult<(Vec<T>, u64)> {
    let missing = || CErr::new(Code::EngineUnavailable, "missing batch item result");
    let mut start = None;
    let mut end: Option<Instant> = None;
    let mut values = Vec::with_capacity(slots.len());
    for slot in slots {
        let item = slot.take().ok_or_else(missing)?;
        start = Some(start.map_or(item.start, |s: Instant| s.min(item.start)));
        end = Some(end.map_or(item.end, |e| e.max(item.end)));
        values.push(item.result?);
    }
    let ns = match (start, end) {
        (Some(s), Some(e)) => e.saturating_duration_since(s).as_nanos() as u64,
        _ => 0,
    };
    Ok((values, ns))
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

/// Result of the preprocess-and-Run phase of a cross-request batch. `Run` carries the output
/// handled after the input buffer and replica are released.
enum BatchStageOutcome {
    Finished(CResult<pb::InferResult>),
    Run {
        outs: RawSessionOutputs,
        active: Vec<usize>,
        work: Vec<BatchItem>,
        infer_ns: u64,
        workers: usize,
        batch_size: InputSize,
    },
}

/// Result of the GPU preprocessing attempt for a cross-request batch. `Run` carries the outputs
/// so the caller can release the budget permit and input tensor before decoding, matching the
/// CPU path.
enum BatchGpuAttempt {
    Done(CResult<pb::InferResult>),
    Run {
        guard: ReplicaGuard,
        delivery: BatchDelivery,
        outs: RawSessionOutputs,
        active: Vec<usize>,
        work: Vec<BatchItem>,
        infer_ns: u64,
        workers: usize,
        batch_size: InputSize,
    },
    Fallback(ReplicaGuard, BatchDelivery),
}

/// Result of claiming the queue head's replica and assembling a cross-request batch.
enum BatchPlan {
    /// Another leader already claimed this request's entry; the caller must release its
    /// replica and wait for the claiming leader's result instead of producing a second one.
    ClaimedByBatch,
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
pub(crate) fn deliver_entry(entry: &BatchEntry, result: CResult<pb::InferResult>) {
    let mut state = lock(&entry.state);
    if state.result.is_none() {
        state.result = Some(result);
    }
    drop(state);
    entry.cv.notify_all();
}

/// Block until the leader that claimed `entry` delivers its result.
pub(crate) fn wait_entry_result(entry: &BatchEntry) -> CResult<pb::InferResult> {
    let mut state = lock(&entry.state);
    while state.result.is_none() {
        state = entry.cv.wait(state).unwrap_or_else(|p| p.into_inner());
    }
    state.result.take().unwrap_or_else(|| Err(CErr::new(Code::EngineUnavailable, "inference panicked")))
}

/// One resident backend session of a model. `busy` marks a replica handed to a request.
pub struct Replica {
    pub backend: Mutex<Backend>,
    pub busy: std::sync::atomic::AtomicBool,
    /// Set when a panic leaves the backend session in an unknown state; such a replica is
    /// discarded and rebuilt instead of being handed to another request.
    pub(super) unhealthy: AtomicBool,
    /// When the replica last became idle (`None` while busy or never used). Non-primary replicas
    /// idle for longer than `VLENY_REPLICA_IDLE_TTL_MS` are released.
    pub idle_since: Mutex<Option<Instant>>,
    /// Reusable inference input tensor buffers (one per supported element type), filled
    /// completely by preprocessing before each use. Bounded by
    /// `VLENY_TENSOR_SCRATCH_MAX_BYTES` (default 64 MiB, measured in bytes).
    pub(super) scratch32: Mutex<Vec<f32>>,
    pub(super) scratch16: Mutex<Vec<half::f16>>,
    /// True while a detached output batch from this replica is being decoded. At most one extra
    /// batch is allowed per replica; further outputs stay on the old path holding the replica.
    detached_outputs: AtomicBool,
    /// Deferred VRAM accounting when a replica is discarded while detached outputs keep its
    /// session alive. Declared last so the backend session drops before the accounting release.
    retire: ReplicaRetire,
}

impl Replica {
    pub(crate) fn new(backend: Backend) -> Arc<Self> {
        Arc::new(Self {
            backend: Mutex::new(backend),
            busy: std::sync::atomic::AtomicBool::new(false),
            unhealthy: AtomicBool::new(false),
            idle_since: Mutex::new(None),
            scratch32: Mutex::new(Vec::new()),
            scratch16: Mutex::new(Vec::new()),
            detached_outputs: AtomicBool::new(false),
            retire: ReplicaRetire::default(),
        })
    }

    pub(crate) fn mark_unhealthy(&self) {
        self.unhealthy.store(true, Ordering::SeqCst);
    }

    pub(crate) fn is_unhealthy(&self) -> bool {
        self.unhealthy.load(Ordering::SeqCst) || self.backend.is_poisoned()
    }

    pub(super) fn defer_vram_release(
        &self,
        engine: &Arc<Engine>,
        vram: u64,
        ordinal: Option<usize>,
    ) {
        self.retire.set(engine, vram, ordinal);
    }
}

struct RetireInfo {
    engine: std::sync::Weak<Engine>,
    vram: u64,
    ordinal: Option<usize>,
}

#[derive(Default)]
pub(super) struct ReplicaRetire {
    inner: Mutex<Option<RetireInfo>>,
}

impl ReplicaRetire {
    fn set(&self, engine: &Arc<Engine>, vram: u64, ordinal: Option<usize>) {
        *lock(&self.inner) = Some(RetireInfo {
            engine: Arc::downgrade(engine),
            vram,
            ordinal,
        });
    }
}

impl Drop for ReplicaRetire {
    fn drop(&mut self) {
        let info = lock(&self.inner).take();
        if let Some(info) = info {
            if let Some(engine) = info.engine.upgrade() {
                engine.release_replica_vram(info.vram, info.ordinal);
            }
        }
    }
}

/// Keeps a released replica's backend session alive while its detached outputs are decoded and
/// frees the replica's detached-output slot on drop.
pub(crate) struct DetachedReplica {
    replica: Arc<Replica>,
}

impl Drop for DetachedReplica {
    fn drop(&mut self) {
        self.replica.detached_outputs.store(false, Ordering::SeqCst);
    }
}

/// Upper bound for the reusable per-replica tensor buffer (`VLENY_TENSOR_SCRATCH_MAX_BYTES`,
/// default 64 MiB). Larger requests allocate a one-off buffer instead of retaining it.
pub const DEFAULT_TENSOR_SCRATCH_MAX_BYTES: usize = 64 * 1024 * 1024;

/// Resolved once and cached for the lifetime of the process.
pub(crate) fn tensor_scratch_max_bytes() -> usize {
    static MAX_BYTES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MAX_BYTES.get_or_init(|| {
        std::env::var("VLENY_TENSOR_SCRATCH_MAX_BYTES")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_TENSOR_SCRATCH_MAX_BYTES)
    })
}

/// Element type of an inference input tensor: ties the preprocessing writer, the reusable
/// scratch buffer, the ORT session input and the output extraction together.
pub(crate) trait RunElem:
    geom::TensorElem + PrimitiveTensorElementType + Clone + Send + Sync + std::fmt::Debug + 'static
{
    fn scratch(replica: &Replica) -> &Mutex<Vec<Self>>;
    fn output<'a>(data: &'a [Self]) -> TensorData<'a>;
}

impl RunElem for f32 {
    fn scratch(replica: &Replica) -> &Mutex<Vec<Self>> {
        &replica.scratch32
    }

    fn output<'a>(data: &'a [Self]) -> TensorData<'a> {
        TensorData::F32(Cow::Borrowed(data))
    }
}

impl RunElem for half::f16 {
    fn scratch(replica: &Replica) -> &Mutex<Vec<Self>> {
        &replica.scratch16
    }

    fn output<'a>(data: &'a [Self]) -> TensorData<'a> {
        TensorData::F16(Cow::Borrowed(data))
    }
}

/// Run `f` with a slice of `len` elements of type `T` backed by the replica's reusable buffer
/// for that element type when it fits the configured cap (in bytes). Every element of the slice is written by the caller before it is
/// read (preprocessing fills the whole tensor). When the scratch buffer grows, old elements are
/// zeroed once so the retained capacity is bounded by the largest tensor actually used.
/// Tensor bytes are reserved from the process-wide inference budget
/// (`VLENY_INFERENCE_BUDGET_BYTES`) before allocation, waiting while the budget is exhausted.
pub(crate) fn with_scratch<T: RunElem, R>(
    engine: &Engine,
    replica: &Replica,
    len: usize,
    cancel: Option<&CancelToken>,
    deadline: Option<Instant>,
    f: impl FnOnce(&mut [T]) -> CResult<R>,
) -> CResult<R> {
    let bytes = len
        .checked_mul(T::SIZE)
        .ok_or_else(|| CErr::new(Code::UnsupportedInputSize, "inference tensor size overflow"))?;
    let _permit = crate::alloc::inference_budget().acquire_wait(bytes, || {
        check_wait_abort(engine, cancel, deadline)?;
        Ok(wait_budget(engine, deadline, Duration::from_millis(20)))
    })?;
    let oom = || CErr::new(Code::EngineUnavailable, "out of memory allocating inference tensor");
    let max_bytes = tensor_scratch_max_bytes();
    if max_bytes == 0 || bytes > max_bytes {
        let mut one_off: Vec<T> = crate::alloc::zeroed(len).map_err(|_| oom())?;
        let out = f(&mut one_off);
        drop(one_off);
        return out;
    }
    let mut guard = lock(T::scratch(replica));
    if guard.len() < len {
        let additional = len - guard.len();
        guard.try_reserve_exact(additional).map_err(|_| oom())?;
        guard.resize(len, T::from_f32(0.0));
    }
    f(&mut guard[..len])
}

/// Acquire the process-wide inference-budget permit for a device-resident input tensor of
/// `len` elements without touching host scratch buffers. Waits are bounded by cancellation,
/// `deadline` and the shutdown drain deadline, matching [`with_scratch`].
pub(crate) fn acquire_device_budget<T: RunElem>(
    len: usize,
    engine: &Engine,
    cancel: Option<&CancelToken>,
    deadline: Option<Instant>,
) -> CResult<crate::alloc::BudgetPermit> {
    let bytes = len
        .checked_mul(T::SIZE)
        .ok_or_else(|| CErr::new(Code::UnsupportedInputSize, "inference tensor size overflow"))?;
    crate::alloc::inference_budget().acquire_wait(bytes, || {
        check_wait_abort(engine, cancel, deadline)?;
        Ok(wait_budget(engine, deadline, Duration::from_millis(20)))
    })
}

/// Holds a replica busy for the duration of one request and releases it on drop.
pub struct ReplicaGuard {
    pub(super) slot: Arc<ModelSlot>,
    /// `Some` while the guard is alive. `Drop` takes it out before discarding an unhealthy
    /// replica so the guard's own reference is released before `discard_replica`
    /// releases VRAM accounting and synchronizes the device.
    replica: Option<Arc<Replica>>,
    pub(super) engine: Arc<Engine>,
}

impl ReplicaGuard {
    /// The backend mutex of the held replica (`None` only once `Drop` has taken it).
    pub fn backend(&self) -> Option<&Mutex<Backend>> {
        self.replica.as_ref().map(|r| &r.backend)
    }
    /// The held replica (`None` only once `Drop` has taken it).
    pub(crate) fn replica(&self) -> Option<&Replica> {
        self.replica.as_deref()
    }

    /// Release the replica's busy flag while keeping its session alive for outputs being
    /// decoded. Succeeds only when the replica is healthy and has no other detached output
    /// batch; otherwise returns `self` so the caller keeps the replica held through decode.
    pub(crate) fn try_detach(mut self) -> Result<DetachedReplica, ReplicaGuard> {
        let Some(replica) = self.replica.take() else { return Err(self) };
        if replica.is_unhealthy() {
            self.replica = Some(replica);
            return Err(self);
        }
        if replica
            .detached_outputs
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .is_err()
        {
            self.replica = Some(replica);
            return Err(self);
        }
        let hold = Arc::clone(&replica);
        release_replica(&self.slot, &self.engine, replica);
        Ok(DetachedReplica { replica: hold })
    }
}

fn release_replica(slot: &Arc<ModelSlot>, engine: &Arc<Engine>, replica: Arc<Replica>) {
    let inner = lock(&slot.inner);
    // Expansion can invalidate the model while this session is still in use.
    if replica.is_unhealthy() || matches!(inner.state, super::ModelState::Error { .. }) {
        drop(inner);
        engine.discard_replica(slot, replica);
        return;
    }
    *lock(&replica.idle_since) = Some(Instant::now());
    replica.busy.store(false, Ordering::SeqCst);
    drop(replica);
    // A replica became free: only the queue head may claim it (lower-priority waiters stay
    // parked until it is their turn).
    let next_head = queue_head_seq(&inner.waiters, Instant::now());
    // `slot.cv` is only awaited by `ensure_ready_inner`: for a Ready slot with no resident
    // replica, or while Loading/Warming. This replica stays in `inner.replicas`, so a Ready slot
    // with no other head waiter has nobody parked on `slot.cv`; every transition into that state
    // (publish, clear, discard, eviction) notifies through `notify_waiters`. Still wake everyone
    // on any other state.
    let wake_all = next_head.is_none()
        && (!inner.state.is_ready() || inner.replicas.is_empty() || inner.unloaded);
    drop(inner);
    if let Some(seq) = next_head {
        slot.notify_waiter(seq);
    } else if wake_all {
        slot.cv.notify_all();
    }
}

impl Drop for ReplicaGuard {
    fn drop(&mut self) {
        let Some(replica) = self.replica.take() else { return };
        release_replica(&self.slot, &self.engine, replica);
    }
}

impl Engine {
    /// Claim an idle replica immediately when the model is ready and no waiters are queued.
    /// Returns `None` when the caller must take the queued path (waiters, not ready, or every
    /// replica busy/unhealthy).
    fn try_claim_idle_replica(self: &Arc<Self>, slot: &Arc<ModelSlot>) -> Option<ReplicaGuard> {
        let inner = lock(&slot.inner);
        if !inner.state.is_ready() || !inner.waiters.is_empty() {
            return None;
        }
        let replica = inner
            .replicas
            .iter()
            .find(|r| {
                !r.is_unhealthy()
                    && r.busy.compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst).is_ok()
            })
            .cloned()?;
        *lock(&replica.idle_since) = None;
        slot.touch_last_used();
        Some(ReplicaGuard { slot: slot.clone(), replica: Some(replica), engine: Arc::clone(self) })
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
        check_wait_abort(self, cancel, deadline)?;
        // Uncontended fast path: with no queued waiters, a ready idle replica can go straight
        // to this request without registering a waiter and its wake event.
        if let Some(guard) = self.try_claim_idle_replica(slot) {
            return Ok(guard);
        }
        if let Some(token) = cancel {
            token.watch_slot(slot);
        }
        // Register in the slot's waiter queue once so priority ordering (EDF by deadline,
        // FIFO for requests without one, aging for long waiters) is stable across wakeups.
        let me = Waiter { seq: next_waiter_seq(), arrived: Instant::now(), deadline };
        {
            let mut inner = lock(&slot.inner);
            inner.waiters.push(me);
            lock(&slot.wait_events).insert(me.seq, WaiterEvent::new());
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
            // Only the highest-priority waiter may claim an idle replica or reserve an
            // expansion. Reservation and head selection happen under the same slot lock.
            let (is_head, claimed, taken_by_batch, expansion) = {
                let mut inner = lock(&slot.inner);
                if entry.is_some_and(|e| e.claimed.load(Ordering::SeqCst)) {
                    (false, None, true, None)
                } else {
                    let head = is_queue_head(&inner.waiters, me, Instant::now());
                    let claimed = if head && inner.state.is_ready() {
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
                    let expansion = if head && claimed.is_none() {
                        self.reserve_replica_locked(slot, &mut inner)
                    } else {
                        None
                    };
                    (head, claimed, false, expansion)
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
            // Every replica is busy: dispatch the reserved expansion to the background worker.
            // The head stays in its queue position and continues to re-check idle replicas.
            if let Some(expansion) = expansion {
                self.dispatch_replica_expansion(expansion);
            }
            // Every replica is busy: wait for a release or queue change. Only the queue head
            // is woken on a release, and a failed expansion waits until its retry backoff ends.
            let (state_ready, retry_in) = {
                let inner = lock(&slot.inner);
                let retry_in = is_head
                    .then(|| inner.replica_retry_at.map(|at| at.saturating_duration_since(Instant::now())))
                    .flatten();
                (inner.state.is_ready(), retry_in)
            };
            if !state_ready {
                continue;
            }
            let mut wait = wait_budget(self, deadline, MAX_EVENT_WAIT);
            if let Some(r) = retry_in {
                wait = wait.min(r);
            }
            if wait.is_zero() {
                continue;
            }
            let event = lock(&slot.wait_events).get(&me.seq).cloned();
            match event {
                Some(ev) => ev.wait(wait),
                // The event was removed because this waiter left the queue (claimed by a batch
                // or removed by the leader): re-check the entry state instead of sleeping.
                None => continue,
            }
        }
    }

    /// Whether requests for `slot` participate in cross-request dynamic batching: the model
    /// graph must be batchable and `VLENY_BATCH_MAX_ITEMS` must be non-zero.
    pub(crate) fn batch_enabled(&self, slot: &ModelSlot) -> bool {
        self.batch_max_items.load(Ordering::Relaxed) > 0 && slot.graph.batchable
    }

    /// Execute a prepared request, participating in cross-request dynamic batching when the
    /// model is batchable. Returns the request's inference result.
    pub(crate) fn execute_prepared_queued(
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
            let mut result = run_inference(slot, guard, self, &prepared, request_id, cancel, deadline)?;
            if let Some(t) = result.timing.as_mut() {
                t.wait_ns = wait_ns;
            }
            return Ok(result);
        }
        // Uncontended fast path: with no queued waiters, an idle ready replica runs this request
        // directly as a single batch, skipping the batch entry, wake event and queue registration
        // that the batch path would immediately remove again.
        if let Some(guard) = self.try_claim_idle_replica(slot) {
            check_wait_abort(self, cancel, deadline)?;
            let wait_ns = start.elapsed().as_nanos() as u64;
            let mut result = run_inference(slot, guard, self, &prepared, request_id, cancel, deadline)?;
            if let Some(t) = result.timing.as_mut() {
                t.wait_ns = wait_ns;
            }
            return Ok(result);
        }
        let me = Waiter { seq: next_waiter_seq(), arrived: Instant::now(), deadline };
        if let Some(token) = cancel {
            token.watch_slot(slot);
        }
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
            lock(&slot.wait_events).insert(me.seq, WaiterEvent::new());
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
        match plan {
            BatchPlan::ClaimedByBatch | BatchPlan::Empty => {
                drop(guard);
                wait_entry_result(&entry)
            }
            BatchPlan::Single(member) => {
                let wait_ns = start.elapsed().as_nanos() as u64;
                let mut result =
                    run_inference(slot, guard, self, &member.request, request_id, cancel, deadline)?;
                if let Some(t) = result.timing.as_mut() {
                    t.wait_ns = wait_ns;
                }
                Ok(result)
            }
            BatchPlan::Batch(delivery) => self.run_batch(slot, guard, delivery),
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

        let mut inner = lock(&slot.inner);
        // Winning a replica and assembling the batch are not one atomic step: another leader
        // may have claimed this entry as a follower after the replica was acquired. Re-check
        // under the slot lock before taking the request or removing any queue state.
        if leader.claimed.load(Ordering::SeqCst) {
            return BatchPlan::ClaimedByBatch;
        }
        inner.waiters.retain(|w| w.seq != leader.waiter.seq);
        inner.batch_entries.retain(|e| e.waiter.seq != leader.waiter.seq);

        let leader_request = lock(&leader.state).request.take();
        let leader_size = leader_request.as_ref().map(|r| r.input_size);
        let per_item_elems = leader_size.and_then(|sz| {
            3usize.checked_mul(sz.height as usize).and_then(|v| v.checked_mul(sz.width as usize))
        });
        let per_bytes = per_item_elems.and_then(|p| p.checked_mul(slot.precision.elem_size()));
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

        if can_merge && !inner.waiters.is_empty() {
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
                if Some(req.input_size) != leader_size {
                    // Different effective input sizes cannot share one batched run: leave this
                    // waiter queued for a later leader with a matching size.
                    lock(&entry.state).request = Some(req);
                    continue;
                }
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
            // Entries removed from the queue leave the leader's batch; dropped waiting entries
            // that were never claimed keep their result until their waiter leaves the queue.
            // Wake every claimed/removed waiter so it re-checks its entry state instead of
            // staying parked on its event.
            {
                let mut events = lock(&slot.wait_events);
                for seq in &remove_seqs {
                    if let Some(ev) = events.remove(seq) {
                        ev.notify();
                    }
                }
            }
            if let Some(seq) = queue_head_seq(&inner.waiters, Instant::now()) {
                slot.notify_waiter(seq);
            }
        }

        if members.is_empty() {
            BatchPlan::Empty
        } else if members.len() == 1 {
            BatchPlan::Single(match members.into_iter().next() {
                Some(member) => member,
                None => return BatchPlan::Empty,
            })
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
        guard: ReplicaGuard,
        delivery: BatchDelivery,
    ) -> CResult<pb::InferResult> {
        match slot.precision {
            Precision::Float32 => self.run_batch_prec::<f32>(slot, guard, delivery),
            Precision::Float16 => self.run_batch_prec::<half::f16>(slot, guard, delivery),
        }
    }

    /// GPU preprocessing fast path for a cross-request batch. On any inapplicable or failed
    /// preprocessing it returns the untouched delivery and guard so the CPU path can run the
    /// whole batch (including per-member validation errors) unchanged.
    fn run_batch_gpu<T: RunElem>(
        self: &Arc<Self>,
        slot: &Arc<ModelSlot>,
        guard: ReplicaGuard,
        mut delivery: BatchDelivery,
    ) -> BatchGpuAttempt {
        if !guard.backend().is_some_and(|b| lock(b).has_cuda_preprocess()) {
            return BatchGpuAttempt::Fallback(guard, delivery);
        }
        let manifest = &slot.manifest;
        let pd = &manifest.profile_data;
        let task = manifest.task;
        let batch_size = delivery
            .members
            .first()
            .map(|m| m.request.input_size)
            .unwrap_or_else(|| pd.input.default_size());
        let target_w = batch_size.width;
        let target_h = batch_size.height;
        let dst_color = pd.input.color_format;

        let active: Vec<usize> = delivery
            .members
            .iter()
            .enumerate()
            .filter(|(_, m)| !m.delivered)
            .map(|(i, _)| i)
            .collect();
        if active.is_empty() {
            return BatchGpuAttempt::Done(wait_entry_result(&delivery.leader_entry));
        }
        // Member offsets were assigned by the budget-acquisition closure above.
        let total_items: usize = active
            .iter()
            .map(|&idx| delivery.members[idx].request.items.len())
            .sum();
        if total_items == 0 {
            return BatchGpuAttempt::Fallback(guard, delivery);
        }
        let mut images: Vec<CudaImage<'_>> = Vec::with_capacity(total_items);
        let mut work: Vec<BatchItem> = Vec::with_capacity(total_items);
        for &idx in &active {
            let m = &delivery.members[idx];
            for (local, item) in m.request.items.iter().enumerate() {
                images.push(CudaImage {
                    width: item.orig_w,
                    height: item.orig_h,
                    color: item.color,
                    pixels: item.pixels.as_ref(),
                });
                work.push(BatchItem { member: idx, local, batch: m.offset + local });
            }
        }
        let params = CudaPreprocessParams { target_w, target_h, dst_color, task, f16: T::SIZE == 2 };
        let shape = [total_items, 3, target_h as usize, target_w as usize];
        let Some(tensor_bytes) = shape.iter().try_fold(T::SIZE, |acc, &d| acc.checked_mul(d)) else {
            return BatchGpuAttempt::Fallback(guard, delivery);
        };
        let first_rid = delivery.members[active[0]].entry.request_id.clone();
        let t0 = Instant::now();
        let ready = stage_guard(&slot.model_id, &first_rid, STAGE_PREPROCESS, || {
            let backend = guard.backend()?;
            let mut backend = lock(backend);
            let mut tensor = backend.cuda_input_tensor::<T>(&shape).ok()?;
            let dest = tensor.data_ptr_mut();
            if dest.is_null() {
                return None;
            }
            backend.cuda_preprocess(dest, tensor_bytes, &images, &params).then_some(tensor)
        });
        let preprocess_ns = t0.elapsed().as_nanos() as u64;
        drop(images);
        let Some(tensor) = ready else {
            return BatchGpuAttempt::Fallback(guard, delivery);
        };
        for &idx in &active {
            delivery.members[idx].preprocess_ns = preprocess_ns;
        }
        let workers = preprocess_workers(total_items);
        // Announce only once the GPU run is taken or terminally failed; a fallback runs the CPU
        // batch path, which does its own announcement.
        let announce = || {
            if active.len() > 1 {
                self.batch_executions.fetch_add(1, Ordering::Relaxed);
                tracing::info!(
                    model_id = %slot.model_id,
                    requests = active.len(),
                    items = total_items,
                    "cross-request batch for model `{}`: {} requests, {} items",
                    slot.model_id,
                    active.len(),
                    total_items
                );
            }
        };
        let panic_rid = first_rid;
        let t0 = Instant::now();
        let outs = match cuda_run_session::<T>(&guard, slot, &panic_rid, &tensor) {
            CudaRunAttempt::Outputs(outs) => {
                announce();
                outs
            }
            CudaRunAttempt::Fallback => return BatchGpuAttempt::Fallback(guard, delivery),
            CudaRunAttempt::Error(e) => {
                announce();
                let panicked = e.panic_logged();
                for &i in &active {
                    let rid = &delivery.members[i].entry.request_id;
                    let member_err = if panicked && *rid != panic_rid {
                        e.clone().clear_panic_logged()
                    } else {
                        e.clone()
                    };
                    delivery.deliver(i, Err(member_err));
                }
                return BatchGpuAttempt::Done(wait_entry_result(&delivery.leader_entry));
            }
        };
        let infer_ns = t0.elapsed().as_nanos() as u64;
        // Drop the device input tensor before handing the outputs back; the caller releases the
        // budget permit before decoding, matching the CPU path.
        drop(tensor);
        BatchGpuAttempt::Run { guard, delivery, outs, active, work, infer_ns, workers, batch_size }
    }

    fn run_batch_prec<T: RunElem>(
        self: &Arc<Self>,
        slot: &Arc<ModelSlot>,
        guard: ReplicaGuard,
        mut delivery: BatchDelivery,
    ) -> CResult<pb::InferResult> {
        let batch_size = delivery
            .members
            .first()
            .map(|m| m.request.input_size)
            .unwrap_or_else(|| slot.manifest.profile_data.input.default_size());
        let per = 3usize
            .checked_mul(batch_size.height as usize)
            .and_then(|v| v.checked_mul(batch_size.width as usize))
            .unwrap_or(0);
        if per == 0 {
            let mut delivery = delivery;
            let e = CErr::new(Code::UnsupportedInputSize, "profile input tensor exceeds 512 MiB");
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
                        .and_then(|len| len.checked_mul(T::SIZE))
                        .ok_or_else(|| CErr::new(Code::UnsupportedInputSize, "inference tensor size overflow"))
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
        // Try the fused GPU preprocessing path while holding the same budget permit; on any
        // fallback the guard and delivery continue through the CPU path below.
        let (guard, mut delivery) = match self.run_batch_gpu::<T>(slot, guard, delivery) {
            BatchGpuAttempt::Done(res) => return res,
            BatchGpuAttempt::Run { guard, mut delivery, outs, active, work, infer_ns, workers, batch_size } => {
                // The input tensor and budget permit are no longer needed once the run has
                // produced host-side outputs; release them before decoding like the CPU path.
                drop(permit);
                let output = RunOutput::attach(guard, outs);
                return Self::decode_batch(
                    slot,
                    &mut delivery,
                    &output.outs,
                    active,
                    work,
                    batch_start,
                    infer_ns,
                    workers,
                    batch_size,
                );
            }
            BatchGpuAttempt::Fallback(guard, delivery) => (guard, delivery),
        };
        let len: usize = delivery
            .members
            .iter()
            .filter(|m| !m.delivered)
            .map(|m| m.request.items.len())
            .sum::<usize>()
            .saturating_mul(per);
        let bytes = len.saturating_mul(T::SIZE);
        let oom = || CErr::new(Code::EngineUnavailable, "out of memory allocating inference tensor");
        let max_bytes = tensor_scratch_max_bytes();
        let outcome = if max_bytes == 0 || bytes > max_bytes {
            let mut one_off: Vec<T> = match crate::alloc::zeroed(len) {
                Ok(v) => v,
                Err(_) => {
                    let e = oom();
                    delivery.deliver_all_err(&e);
                    return wait_entry_result(&delivery.leader_entry);
                }
            };
            let outcome =
                self.run_batch_inner::<T>(slot, &guard, &mut delivery, &mut one_off[..len], per, &permit);
            drop(one_off);
            outcome
        } else {
            let Some(replica) = guard.replica() else {
                let e = CErr::new(Code::EngineUnavailable, "replica guard holds no replica");
                delivery.deliver_all_err(&e);
                return wait_entry_result(&delivery.leader_entry);
            };
            let mut scratch = lock(T::scratch(replica));
            if scratch.len() < len {
                let additional = len - scratch.len();
                if scratch.try_reserve_exact(additional).is_err() {
                    drop(scratch);
                    let e = oom();
                    delivery.deliver_all_err(&e);
                    return wait_entry_result(&delivery.leader_entry);
                }
                scratch.resize(len, T::from_f32(0.0));
            }
            let outcome =
                self.run_batch_inner::<T>(slot, &guard, &mut delivery, &mut scratch[..len], per, &permit);
            drop(scratch);
            outcome
        };
        // The input tensor buffer, scratch lock and budget permit are no longer needed once the
        // single Run has returned all outputs. Release the replica before decoding them; the
        // RunOutput keeps the session and replica lifetime alive until decode ends.
        drop(permit);
        match outcome {
            BatchStageOutcome::Finished(result) => result,
            BatchStageOutcome::Run { outs, active, work, infer_ns, workers, batch_size } => {
                let output = RunOutput::attach(guard, outs);
                Self::decode_batch(
                    slot,
                    &mut delivery,
                    &output.outs,
                    active,
                    work,
                    batch_start,
                    infer_ns,
                    workers,
                    batch_size,
                )
            }
        }
    }

    /// Inner batch execution once the tensor buffer and budget permit are held.
    #[allow(clippy::too_many_arguments)]
    fn run_batch_inner<T: RunElem>(
        self: &Arc<Self>,
        slot: &Arc<ModelSlot>,
        guard: &ReplicaGuard,
        delivery: &mut BatchDelivery,
        buf: &mut [T],
        per: usize,
        _permit: &crate::alloc::BudgetPermit,
    ) -> BatchStageOutcome {
        let manifest = &slot.manifest;
        let pd = &manifest.profile_data;
        let task = manifest.task;
        let batch_size = delivery
            .members
            .first()
            .map(|m| m.request.input_size)
            .unwrap_or_else(|| pd.input.default_size());
        let target_w = batch_size.width;
        let target_h = batch_size.height;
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
        let workers = preprocess_workers(total_items);
        let mut active: Vec<usize> = delivery
            .members
            .iter()
            .enumerate()
            .filter(|(_, m)| !m.delivered)
            .map(|(i, _)| i)
            .collect();
        let mut work = Vec::new();
        let mut pre = Vec::new();
        if workers > 1 && active.len() > 1 && total_items > 0 {
            work.reserve_exact(total_items);
            for &member in &active {
                let m = &delivery.members[member];
                work.extend(
                    (0..m.request.items.len()).map(|local| BatchItem { member, local, batch: m.offset + local }),
                );
            }
            pre.resize_with(total_items, || None);
            let chunk = total_items.div_ceil(workers);
            let members = &delivery.members;
            std::thread::scope(|scope| {
                for ((jobs, region), slots) in work
                    .chunks(chunk)
                    .zip(buf.chunks_mut(chunk * per))
                    .zip(pre.chunks_mut(chunk))
                {
                    scope.spawn(move || {
                        for ((job, dst), out) in jobs.iter().zip(region.chunks_exact_mut(per)).zip(slots) {
                            let m = &members[job.member];
                            let rid = &m.entry.request_id;
                            *out = Some(batch_stage(&slot.model_id, rid, STAGE_PREPROCESS, || {
                                let item = &m.request.items[job.local];
                                preprocess_item::<_, T>(item, dst, batch_size, dst_color, task, rid, job.local)
                            }));
                        }
                    });
                }
            });
        }

        // No worker can still write to a failed member's region when we clear it.
        for &idx in &active {
            let m = &delivery.members[idx];
            let off = m.offset;
            let end = off + m.request.items.len();
            let region = &mut buf[off * per..end * per];
            let result = if work.is_empty() {
                let rid = &m.entry.request_id;
                let timed = batch_stage(&slot.model_id, rid, STAGE_PREPROCESS, || {
                    preprocess_batch::<T, _>(&m.request.items, region, per, target_w, target_h, dst_color, task, rid)
                });
                timed.result.map(|()| timed.end.saturating_duration_since(timed.start).as_nanos() as u64)
            } else {
                collect_stage(&mut pre[off..end]).map(|(_, ns)| ns)
            };
            match result {
                Ok(ns) => delivery.members[idx].preprocess_ns = ns,
                Err(e) => {
                    region.fill(T::from_f32(0.0));
                    delivery.deliver(idx, Err(e));
                }
            }
        }
        active.retain(|&idx| !delivery.members[idx].delivered);
        if active.is_empty() {
            return BatchStageOutcome::Finished(wait_entry_result(&delivery.leader_entry));
        }
        if active.len() > 1 {
            self.batch_executions.fetch_add(1, Ordering::Relaxed);
            tracing::info!(
                model_id = %slot.model_id,
                requests = active.len(),
                items = total_items,
                "cross-request batch for model `{}`: {} requests, {} items",
                slot.model_id,
                active.len(),
                total_items
            );
        }

        let leader_rid = delivery.leader_entry.request_id.clone();
        // Attribute a panic during the shared Run to the first member still waiting for its
        // terminal result; the leader may already have failed during preprocessing.
        let panic_rid = delivery
            .members
            .iter()
            .find(|m| !m.delivered)
            .map(|m| m.entry.request_id.clone())
            .unwrap_or_else(|| leader_rid.clone());
        let t0 = Instant::now();
        let outs = match run_session::<T>(
            guard,
            slot,
            &panic_rid,
            &buf[..total_items * per],
            &[total_items, 3, target_h as usize, target_w as usize],
        ) {
            Ok(outs) => outs,
            Err(e) => {
                // The panic event names only `panic_rid`; every other member still gets its own
                // terminal failure event instead of being suppressed as already logged.
                let panicked = e.panic_logged();
                let targets: Vec<(usize, bool)> = delivery
                    .members
                    .iter()
                    .enumerate()
                    .filter(|(_, m)| !m.delivered)
                    .map(|(i, m)| (i, m.entry.request_id != panic_rid))
                    .collect();
                for (i, other) in targets {
                    let member_err = if panicked && other {
                        e.clone().clear_panic_logged()
                    } else {
                        e.clone()
                    };
                    delivery.deliver(i, Err(member_err));
                }
                return BatchStageOutcome::Finished(wait_entry_result(&delivery.leader_entry));
            }
        };
        let infer_ns = t0.elapsed().as_nanos() as u64;
        BatchStageOutcome::Run { outs, active, work, infer_ns, workers, batch_size }
    }

    /// Decode one batch's outputs after the input buffer, budget permit and replica were released.
    #[allow(clippy::too_many_arguments)]
    fn decode_batch(
        slot: &Arc<ModelSlot>,
        delivery: &mut BatchDelivery,
        outs: &RawSessionOutputs,
        active: Vec<usize>,
        mut work: Vec<BatchItem>,
        batch_start: Instant,
        infer_ns: u64,
        workers: usize,
        batch_size: InputSize,
    ) -> CResult<pb::InferResult> {
        let mapped = match map_outputs(slot, outs) {
            Ok(m) => m,
            Err(e) => {
                delivery.deliver_all_err(&e);
                return wait_entry_result(&delivery.leader_entry);
            }
        };
        let mapped = mapped.as_slice();

        // Only the work queue shrinks. Each job still reads its original ORT output row.
        work.retain(|job| !delivery.members[job.member].delivered);
        let mut post = parallel_map_slots(work.len(), workers, |i| {
            let job = &work[i];
            let m = &delivery.members[job.member];
            batch_stage(&slot.model_id, &m.entry.request_id, STAGE_POSTPROCESS, || {
                decode_item(slot, &m.request.params, mapped, job.batch, &m.request.items[job.local], batch_size)
            })
        });
        let mut remaining = post.as_mut_slice();
        for idx in active {
            let m = &delivery.members[idx];
            let decoded = if work.is_empty() {
                let timed = batch_stage(&slot.model_id, &m.entry.request_id, STAGE_POSTPROCESS, || {
                    decode_items_offset(
                        slot,
                        &m.request.params,
                        mapped,
                        &m.request.items,
                        m.offset,
                        batch_size,
                        workers,
                    )
                });
                timed.result.map(|items| (items, timed.end.saturating_duration_since(timed.start).as_nanos() as u64))
            } else {
                let (slots, rest) = remaining.split_at_mut(m.request.items.len());
                remaining = rest;
                collect_stage(slots)
            };
            let result = decoded.and_then(|(results, post_ns)| {
                let pre_ns = m.preprocess_ns;
                let wait_ns = batch_start.saturating_duration_since(m.entry.start).as_nanos() as u64;
                let total_ns = (batch_start.elapsed().as_nanos() as u64)
                    .max(pre_ns.saturating_add(infer_ns).saturating_add(post_ns));
                let result = pb::InferResult {
                    results,
                    timing: Some(pb::InferTiming {
                        total_ns,
                        wait_ns,
                        preprocess_ns: pre_ns,
                        infer_ns,
                        postprocess_ns: post_ns,
                    }),
                };
                if super::execute::response_encoded_len(&m.entry.request_id, &result) > MAX_RESPONSE_BYTES {
                    return Err(CErr::new(Code::ResponseTooLarge, "response exceeds internal size limit"));
                }
                Ok(result)
            });
            delivery.deliver(idx, result);
        }
        wait_entry_result(&delivery.leader_entry)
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
