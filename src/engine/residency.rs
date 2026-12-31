//! Engine residency: model loading, replica pool management and eviction.

use crate::endpoint::{MAX_PROTOCOL_VERSION, MIN_PROTOCOL_VERSION};
use crate::manifest::{ColorFormat, Manifest, Task};
use crate::err::{CErr, CResult, Code};
use crate::pb;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};
use super::{
    Backend, CUDA_SESSION_OVERHEAD_BYTES, CUDA_VRAM_RESERVE_BYTES,
    CancelToken, CollectionSlot, DeviceRequest,
    ENGINE_VERSION, Engine, LoadTarget,
    MAX_INLINE_PAYLOAD_BYTES, MAX_ITEMS, MAX_ITEM_PAYLOAD_BYTES,
    MAX_EVENT_WAIT, MAX_MESSAGE_BYTES, MAX_MODEL_ID_BYTES, MAX_PACKAGE_CHUNK_BYTES,
    MAX_REQUEST_ID_BYTES, MAX_TOTAL_PAYLOAD_BYTES, ModelResponse,
    ModelSlot, ModelState,
    Replica, SelfHealPlan, SlotInner, SlotLease, VerifiedOnnx, WorkGuard,
    check_wait_abort, lock, model_self_heal_backoff_delay, process_start, read_lock,
    scheduler::queue_head_seq,
    replica_backoff_delay, replica_idle_expired, wait_budget,
};

/// Idle lifetime of a collection before it is reclaimed.
const COLLECTION_IDLE_TTL: Duration = Duration::from_secs(600);
/// Minimum interval between full collection expiry scans.
const COLLECTION_EXPIRE_SCAN_INTERVAL: Duration = Duration::from_secs(1);

/// One reserved background replica expansion. The reservation owns `replicas_loading`, a slot
/// lease and a work guard until it is published or released by RAII.
pub(crate) struct ReplicaExpansion {
    engine: Arc<Engine>,
    slot: Arc<ModelSlot>,
    device: crate::runtime::BackendDevice,
    vram_bytes: u64,
    generation: u64,
    lease: Option<SlotLease>,
    work: Option<WorkGuard>,
    released: bool,
}

fn notify_queue_head(slot: &ModelSlot) {
    let head = {
        let inner = lock(&slot.inner);
        queue_head_seq(&inner.waiters, Instant::now())
    };
    if let Some(seq) = head {
        slot.notify_waiter(seq);
    }
}

impl ReplicaExpansion {
    fn still_current(&self, inner: &SlotInner) -> bool {
        inner.state.is_ready()
            && !inner.unloaded
            && !inner.cleaned
            && inner.generation == self.generation
            && inner.device.as_ref().is_some_and(|d| {
                d.is_cuda == self.device.is_cuda
                    && d.ordinal == self.device.ordinal
                    && d.name == self.device.name
            })
    }

    /// Release the reservation without recording a failure: unload, eviction, shutdown,
    /// budget changes or a stale generation must not start a retry backoff.
    fn release_reservation(&mut self) {
        if self.released {
            return;
        }
        self.released = true;
        {
            let mut inner = lock(&self.slot.inner);
            inner.replicas_loading = inner.replicas_loading.saturating_sub(1);
        }
        drop(self.lease.take());
        drop(self.work.take());
        self.engine.cleanup_unloaded_if_idle(&self.slot);
        notify_queue_head(&self.slot);
    }

    fn finish_terminal_failure(&mut self, reason: pb::ModelFailureReason, message: String) {
        if self.released {
            return;
        }
        self.released = true;
        let (valid, idle) = {
            let mut inner = lock(&self.slot.inner);
            let valid = inner.replicas_loading > 0
                && self.still_current(&inner)
                && !self.engine.is_shutting_down();
            inner.replicas_loading = inner.replicas_loading.saturating_sub(1);
            let idle = if valid {
                inner.state = ModelState::Error { reason, message: message.clone() };
                inner
                    .replicas
                    .iter()
                    .filter(|r| !r.busy.load(Ordering::SeqCst))
                    .cloned()
                    .collect::<Vec<_>>()
            } else {
                Vec::new()
            };
            (valid, idle)
        };
        if valid {
            self.slot.notify_waiters();
            Engine::persist_error_state(&self.engine, &self.slot, reason, &message);
            for replica in idle {
                self.engine.discard_replica(&self.slot, replica);
            }
        }
        drop(self.lease.take());
        drop(self.work.take());
        self.engine.cleanup_unloaded_if_idle(&self.slot);
        if valid {
            self.engine.schedule_self_heal(&self.slot, reason, &message);
        }
        notify_queue_head(&self.slot);
    }

    fn finish_failure(&mut self, message: String) {
        if self.released {
            return;
        }
        self.released = true;
        {
            let mut inner = lock(&self.slot.inner);
            let valid = inner.replicas_loading > 0
                && self.still_current(&inner)
                && !self.engine.is_shutting_down();
            inner.replicas_loading = inner.replicas_loading.saturating_sub(1);
            if valid {
                let failures = inner.replica_failures.saturating_add(1);
                let delay = replica_backoff_delay(failures);
                inner.replica_failures = failures;
                inner.replica_retry_at = Some(Instant::now() + delay);
                tracing::warn!(
                    model_id = %self.slot.model_id,
                    error = %message,
                    retry_ms = delay.as_millis() as u64,
                    "cannot add replica for model `{}`: {} (retry in {} ms)",
                    self.slot.model_id,
                    message,
                    delay.as_millis()
                );
            }
        }
        drop(self.lease.take());
        drop(self.work.take());
        self.engine.cleanup_unloaded_if_idle(&self.slot);
        notify_queue_head(&self.slot);
    }

    fn run(&mut self) {
        let engine = Arc::clone(&self.engine);
        let residency = loop {
            if engine.is_shutting_down() {
                self.release_reservation();
                return;
            }
            match engine.residency_lock.try_lock() {
                Ok(g) => break g,
                Err(std::sync::TryLockError::Poisoned(p)) => {
                    tracing::warn!(lock = "residency", "recovered poisoned residency lock");
                    break p.into_inner();
                }
                Err(std::sync::TryLockError::WouldBlock) => {
                    std::thread::sleep(Duration::from_millis(5));
                }
            }
        };
        let target = {
            let inner = lock(&self.slot.inner);
            if inner.replicas_loading == 0
                || !self.still_current(&inner)
                || self.engine.is_shutting_down()
                || inner.replicas.len() >= self.engine.policy.max_replicas
            {
                drop(inner);
                drop(residency);
                self.release_reservation();
                return;
            }
            let need_vram = inner.vram_bytes.max(self.vram_bytes);
            if let Some(ord) = self.device.ordinal {
                let committed = *lock(&self.engine.device_committed).get(&ord).unwrap_or(&0);
                let info = crate::runtime::cuda_device_info(ord);
                let budget = info.map(|i| self.engine.policy.device_budget(i.total_bytes)).unwrap_or(0);
                let remaining = budget.saturating_sub(committed);
                if remaining < need_vram {
                    drop(inner);
                    drop(residency);
                    self.release_reservation();
                    return;
                }
                LoadTarget::Cuda {
                    ordinal: ord,
                    vram_limit: Some(remaining),
                    cache: self.engine.tensorrt_cache_info(&self.slot),
                }
            } else {
                LoadTarget::Cpu
            }
        };
        let backend = match self.engine.load_backend(&self.slot, &target) {
            Ok(b) => b,
            Err(LoadFail::Terminal(reason, message)) => {
                drop(residency);
                self.finish_terminal_failure(reason, message);
                return;
            }
            Err(LoadFail::Transient(message) | LoadFail::CudaInit(message)) => {
                drop(residency);
                self.finish_failure(message);
                return;
            }
        };
        let vram = backend_vram_estimate(&self.slot, backend.device_info());
        let replica = Replica::new(backend);
        *lock(&replica.idle_since) = Some(Instant::now());
        let mut inner = lock(&self.slot.inner);
        let publishable = inner.replicas_loading > 0
            && self.still_current(&inner)
            && !self.engine.is_shutting_down()
            && inner.replicas.len() < self.engine.policy.max_replicas
            && inner.replicas.try_reserve(1).is_ok();
        if !publishable {
            drop(inner);
            drop(residency);
            drop(replica);
            self.release_reservation();
            return;
        }
        if let Some(ord) = self.device.ordinal {
            let mut committed = lock(&self.engine.device_committed);
            *committed.entry(ord).or_insert(0) += vram;
        }
        inner.vram_bytes = vram;
        inner.replica_failures = 0;
        inner.replica_retry_at = None;
        inner.replicas_loading = inner.replicas_loading.saturating_sub(1);
        inner.replicas.push(replica);
        let replica_count = inner.replicas.len();
        self.released = true;
        let lease = self.lease.take();
        let work = self.work.take();
        drop(inner);
        drop(residency);
        drop(lease);
        drop(work);
        tracing::info!(
            target: "dlengine::replica",
            model_id = %self.slot.model_id,
            replicas = replica_count,
            device = %self.device.name,
            device_ordinal = self.device.ordinal,
            "replica expanded for model `{}` ({} replica(s) total)",
            self.slot.model_id,
            replica_count
        );
        self.engine.cleanup_unloaded_if_idle(&self.slot);
        notify_queue_head(&self.slot);
    }
}

impl Drop for ReplicaExpansion {
    fn drop(&mut self) {
        if !self.released {
            self.release_reservation();
        }
    }
}

impl Engine {
    /// TensorRT engine cache identity/directory for `slot`. `None` in builds without the
    /// `tensorrt` feature, so GPU sessions keep the existing behavior.
    pub(crate) fn tensorrt_cache_info(&self, slot: &ModelSlot) -> Option<crate::runtime::TensorRtCacheInfo> {
        #[cfg(feature = "tensorrt")]
        {
            Some(crate::runtime::TensorRtCacheInfo {
                model_id: slot.model_id.clone(),
                sha256: slot.sha256.clone(),
                precision: slot.precision,
                dir: crate::tensorrt_cache::session_dir(&self.store_dir, &slot.sha256),
            })
        }
        #[cfg(not(feature = "tensorrt"))]
        {
            let _ = slot;
            None
        }
    }

    /// Delete expired TensorRT engine cache directories of models that are no longer registered.
    #[cfg(feature = "tensorrt")]
    pub fn cleanup_expired_tensorrt_cache(self: &Arc<Self>) {
        let protected: BTreeSet<String> = read_lock(&self.models).values().map(|slot| slot.sha256.clone()).collect();
        crate::tensorrt_cache::cleanup_expired(&self.store_dir, &protected);
    }

    /// Lease the registered slot for `model_id`: the registration snapshot a request executes
    /// against. Returns `MODEL_FAILED` for a terminal error state and `MODEL_NOT_LOADED` when the
    /// model is not registered. The lease must be released at terminal response.
    pub fn lease_model(self: &Arc<Self>, model_id: &str) -> CResult<SlotLease> {
        let models = read_lock(&self.models);
        let Some(slot) = models.get(model_id).cloned() else {
            return Err(CErr::path(
                Code::ModelNotLoaded,
                "model_id",
                format!("model `{model_id}` is not loaded"),
            ));
        };
        {
            let inner = lock(&slot.inner);
            if let ModelState::Error { message, .. } = &inner.state {
                return Err(CErr::path(
                    Code::ModelFailed,
                    "model_id",
                    format!("model `{model_id}` failed: {message}"),
                ));
            }
            if inner.unloaded {
                return Err(CErr::path(
                    Code::ModelNotLoaded,
                    "model_id",
                    format!("model `{model_id}` is not loaded"),
                ));
            }
            slot.in_flight.fetch_add(1, Ordering::SeqCst);
        }
        drop(models);
        Ok(SlotLease { engine: self.clone(), slot })
    }

    /// LRU rule (§6): a model with any in-flight request (including requests waiting for
    /// automatic readiness and accepted `Submit` requests) must never be evicted.
    pub(crate) fn slot_evictable(slot: &ModelSlot, inner: &SlotInner) -> bool {
        !inner.unloaded
            && inner.replicas_loading == 0
            && slot.in_flight.load(Ordering::SeqCst) == 0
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
    pub(crate) fn ensure_ready_inner(
        self: &Arc<Self>,
        slot: &Arc<ModelSlot>,
        cancel: Option<&CancelToken>,
        deadline: Option<Instant>,
    ) -> CResult<()> {
        if let Some(token) = cancel {
            token.watch_slot(slot);
        }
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
                        let wait = wait_budget(self, deadline, MAX_EVENT_WAIT);
                        if wait.is_zero() {
                            continue;
                        }
                        let _ = slot.cv.wait_timeout(inner, wait);
                        continue;
                    }
                    ModelState::Error { message, .. } => {
                        return Err(CErr::new(
                            Code::ModelFailed,
                            format!("model `{}` failed: {message}", slot.model_id),
                        ));
                    }
                    ModelState::Loading | ModelState::Warming => {
                        let g = inner.generation;
                        observed_generation = Some(observed_generation.map_or(g, |o| o.max(g)));
                        let wait = wait_budget(self, deadline, MAX_EVENT_WAIT);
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
                tracing::warn!(lock = "residency", "recovered poisoned residency lock");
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
        tracing::info!(
            model_id = %slot.model_id,
            replicas = count,
            "reclaimed {count} idle replica(s) for model `{}`",
            slot.model_id
        );
        slot.notify_waiters();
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

    // ---------------- model self-heal ----------------

    /// Schedule an automatic reload of `slot` after it entered a terminal error. Only enabled
    /// with `VLENY_MODEL_SELF_HEAL=1`, only for `Backend` failures and never during shutdown; a
    /// `Package` failure, an exhausted retry budget, or an already pending plan schedules nothing.
    /// The queued plan is picked up by [`Engine::run_self_heal_tick`].
    pub(crate) fn schedule_self_heal(
        self: &Arc<Self>,
        slot: &Arc<ModelSlot>,
        reason: pb::ModelFailureReason,
        message: &str,
    ) {
        if !self.policy.model_self_heal
            || reason != pb::ModelFailureReason::Backend
            || self.is_shutting_down()
        {
            return;
        }
        let max = self.policy.model_self_heal_max_retries;
        let attempt = 1;
        let delay = model_self_heal_backoff_delay(attempt);
        // Lock order: `slot.inner` -> `self_heal_plans`.
        let inner = lock(&slot.inner);
        let mut plans = lock(&self.self_heal_plans);
        if inner.unloaded || !matches!(inner.state, ModelState::Error { .. }) {
            Self::remove_plan_for_locked(&mut plans, slot);
            return;
        }
        // The terminal episode already has a pending reload: keep its count and backoff.
        if plans.get(&slot.model_id).is_some_and(|p| p.is_for(slot)) {
            return;
        }
        if max == 0 {
            return;
        }
        plans.insert(
            slot.model_id.clone(),
            SelfHealPlan {
                slot: Arc::downgrade(slot),
                attempts: attempt,
                retry_at: Instant::now() + delay,
                message: message.to_string(),
            },
        );
        drop(plans);
        drop(inner);
        tracing::info!(
            target: "dlengine::model",
            model_id = %slot.model_id,
            error = %message,
            attempt,
            max_attempts = max,
            retry_ms = delay.as_millis() as u64,
            "model `{}` entered terminal backend error ({message}); self-heal will try reload {attempt} of {max} in {} ms",
            slot.model_id,
            delay.as_millis()
        );
    }

    /// Remove the pending self-heal plan of `slot` only if it belongs to `slot` itself (never a
    /// plan of a newer registration of the same model_id).
    fn remove_plan_for_locked(plans: &mut BTreeMap<String, SelfHealPlan>, slot: &Arc<ModelSlot>) {
        if plans.get(&slot.model_id).is_some_and(|p| p.is_for(slot)) {
            plans.remove(&slot.model_id);
        }
    }

    /// Drop the pending self-heal plan of `slot` (e.g. on `UnloadModel`). Called with the slot's
    /// `inner` lock held, keeping the `slot.inner` -> `self_heal_plans` lock order.
    pub(crate) fn clear_self_heal_for_slot(&self, slot: &Arc<ModelSlot>) {
        Self::remove_plan_for_locked(&mut lock(&self.self_heal_plans), slot);
    }

    /// Run one background tick of the self-heal scheduler: start due automatic reloads and drop
    /// plans whose model was unloaded, replaced or no longer sits in a terminal backend error.
    /// Runs each due reload synchronously on the calling thread; the server calls it periodically
    /// from a blocking task holding a work guard. No-op unless `VLENY_MODEL_SELF_HEAL=1` and not
    /// shutting down. Never called from `Engine` construction.
    pub fn run_self_heal_tick(self: &Arc<Self>) {
        if !self.policy.model_self_heal || self.policy.model_self_heal_max_retries == 0
            || self.is_shutting_down()
        {
            return;
        }
        // Serialize ticks (and recover from a poisoned lock): a plan is claimed, executed and
        // rescheduled by one tick at a time.
        let _tick = lock(&self.self_heal_tick);
        let candidates: Vec<(String, Arc<ModelSlot>)> = {
            let plans = lock(&self.self_heal_plans);
            plans
                .iter()
                .filter(|(_, plan)| plan.retry_at <= Instant::now())
                .filter_map(|(id, plan)| plan.slot.upgrade().map(|slot| (id.clone(), slot)))
                .collect()
        };
        for (model_id, slot) in candidates {
            if self.is_shutting_down() {
                return;
            }
            // Claim the due reload: return the slot to `Loading` and bump its generation exactly
            // like a fresh request-driven attempt, so `load_primary` runs again.
            let claimed_gen = {
                let mut inner = lock(&slot.inner);
                let mut plans = lock(&self.self_heal_plans);
                let current = plans.get(&model_id).is_some_and(|p| p.is_for(&slot));
                if !current {
                    None
                } else if inner.unloaded || !matches!(inner.state, ModelState::Error { .. }) {
                    Self::remove_plan_for_locked(&mut plans, &slot);
                    None
                } else if plans.get(&model_id).is_some_and(|p| p.retry_at <= Instant::now()) {
                    inner.state = ModelState::Loading;
                    inner.generation = inner.generation.wrapping_add(1);
                    inner.load_error = None;
                    inner.replica_failures = 0;
                    inner.replica_retry_at = None;
                    slot.notify_waiters();
                    Some(inner.generation)
                } else {
                    None
                }
            };
            if let Some(generation) = claimed_gen {
                self.run_self_heal_attempt(&slot, generation);
            }
        }
    }

    /// Restore the terminal error of a claimed self-heal attempt that could not run (shutdown
    /// began first) and drop its plan.
    fn cancel_claimed_self_heal(&self, slot: &Arc<ModelSlot>, message: String) {
        let mut inner = lock(&slot.inner);
        let mut plans = lock(&self.self_heal_plans);
        Self::remove_plan_for_locked(&mut plans, slot);
        if matches!(inner.state, ModelState::Loading) && !inner.unloaded {
            inner.state = ModelState::Error { reason: pb::ModelFailureReason::Backend, message };
            inner.vram_bytes = 0;
            inner.replicas.clear();
            inner.device = None;
            inner.load_error = None;
            drop(plans);
            drop(inner);
            slot.notify_waiters();
        }
    }

    /// Execute one claimed automatic reload. `load_primary` reports success by moving the slot to
    /// `Ready` and a repeated terminal failure by moving it back to `Error`; the retry budget and
    /// backoff are advanced here, and the persisted `state_error` is cleared on success.
    fn run_self_heal_attempt(self: &Arc<Self>, slot: &Arc<ModelSlot>, claimed_gen: u64) {
        if self.is_shutting_down() {
            let message = lock(&self.self_heal_plans)
                .get(&slot.model_id)
                .filter(|p| p.is_for(slot))
                .map(|p| p.message.clone())
                .unwrap_or_default();
            self.cancel_claimed_self_heal(slot, message);
            return;
        }
        self.load_primary(slot, None, None);

        enum Outcome {
            /// Not ours, unloaded, shutdown, or not retryable (`Package`): nothing to report.
            Stale,
            Ready { attempts: u32 },
            Retry { attempt: u32, max: u32, message: String, next: u32, delay_ms: u64 },
            Exhausted { attempts: u32, message: String },
        }
        let mut restore_error = false;
        let outcome = {
            let mut inner = lock(&slot.inner);
            let mut plans = lock(&self.self_heal_plans);
            if !plans.get(&slot.model_id).is_some_and(|p| p.is_for(slot)) {
                Outcome::Stale
            } else if inner.unloaded {
                Self::remove_plan_for_locked(&mut plans, slot);
                Outcome::Stale
            } else if inner.generation != claimed_gen {
                // A newer generation means another load (request-driven) took over the slot
                // after our load returned `Idle`: leave that load alone and end this self-heal
                // episode (a later terminal failure schedules a fresh one).
                Self::remove_plan_for_locked(&mut plans, slot);
                Outcome::Stale
            } else {
                // A transient failure (or a load aborted before it started) leaves the slot
                // `Idle`; keep the terminal error through the backoff period and count the
                // attempt as failed.
                if !matches!(inner.state, ModelState::Error { .. } | ModelState::Ready) {
                    if let Some(plan) = plans.get(&slot.model_id) {
                        inner.state = ModelState::Error {
                            reason: pb::ModelFailureReason::Backend,
                            message: plan.message.clone(),
                        };
                        inner.vram_bytes = 0;
                        inner.replicas.clear();
                        inner.device = None;
                        inner.load_error = None;
                        restore_error = true;
                    }
                }
                match &inner.state {
                    ModelState::Ready => {
                        let attempts = plans.remove(&slot.model_id).map(|p| p.attempts).unwrap_or(0);
                        Outcome::Ready { attempts }
                    }
                    ModelState::Error { reason, message } if *reason == pb::ModelFailureReason::Backend => {
                        let message = message.clone();
                        let done = match plans.get(&slot.model_id) {
                            Some(p) => p.attempts,
                            None => return,
                        };
                        let max = self.policy.model_self_heal_max_retries;
                        if self.is_shutting_down() {
                            // Shutdown in progress: never schedule another attempt.
                            Self::remove_plan_for_locked(&mut plans, slot);
                            Outcome::Stale
                        } else if done >= max {
                            Self::remove_plan_for_locked(&mut plans, slot);
                            Outcome::Exhausted { attempts: done, message }
                        } else {
                            let next = done.saturating_add(1);
                            let delay = model_self_heal_backoff_delay(next);
                            if let Some(plan) = plans.get_mut(&slot.model_id) {
                                plan.attempts = next;
                                plan.retry_at = Instant::now() + delay;
                                plan.message = message.clone();
                            }
                            Outcome::Retry {
                                attempt: done,
                                max,
                                message,
                                next,
                                delay_ms: delay.as_millis() as u64,
                            }
                        }
                    }
                    // `Package` failures are not retried; the slot keeps its terminal state.
                    _ => {
                        Self::remove_plan_for_locked(&mut plans, slot);
                        Outcome::Stale
                    }
                }
            }
        };
        if restore_error {
            slot.notify_waiters();
        }
        match outcome {
            Outcome::Stale => {}
            Outcome::Ready { attempts } => {
                // Clear the persisted terminal marker so a restart restores this model as normal
                // (`IDLE`) instead of `ERROR`.
                Self::clear_error_state(self, slot);
                tracing::info!(
                    target: "dlengine::model",
                    model_id = %slot.model_id,
                    attempts,
                    "model `{}` self-heal succeeded after {attempts} attempt(s) (state READY)",
                    slot.model_id
                );
            }
            Outcome::Retry { attempt, max, message, next, delay_ms } => {
                tracing::warn!(
                    target: "dlengine::model",
                    model_id = %slot.model_id,
                    error = %message,
                    attempt,
                    max_attempts = max,
                    next_attempt = next,
                    retry_ms = delay_ms,
                    "model `{}` self-heal attempt {attempt} of {max} failed: {message}; next retry {next} of {max} in {delay_ms} ms",
                    slot.model_id
                );
            }
            Outcome::Exhausted { attempts, message } => {
                tracing::error!(
                    target: "dlengine::model",
                    model_id = %slot.model_id,
                    error = %message,
                    attempts,
                    "model `{}` self-heal exhausted after {attempts} attempt(s): {message}; giving up (terminal MODEL_FAILED)",
                    slot.model_id
                );
            }
        }
    }

    /// Retire a failed or invalidated session without clearing a terminal model error.
    pub(crate) fn discard_replica(self: &Arc<Self>, slot: &Arc<ModelSlot>, replica: Arc<Replica>) {
        let (vram, ordinal, remaining) = {
            let mut inner = lock(&slot.inner);
            let Some(pos) = inner.replicas.iter().position(|r| Arc::ptr_eq(r, &replica)) else {
                return;
            };
            let vram = inner.vram_bytes;
            let ordinal = inner.device.as_ref().and_then(|d| d.ordinal);
            inner.replicas.remove(pos);
            if inner.replicas.is_empty() {
                if inner.state.is_ready() {
                    inner.state = ModelState::Idle;
                }
                inner.vram_bytes = 0;
                inner.device = None;
                inner.replica_failures = 0;
                inner.replica_retry_at = None;
            }
            (vram, ordinal, inner.replicas.len())
        };
        // Detached outputs may still hold this replica alive while they decode. Defer VRAM
        // accounting and device synchronization until the last reference drops (the backend field
        // of Replica drops before ReplicaRetire).
        replica.defer_vram_release(self, vram, ordinal);
        drop(replica);
        tracing::warn!(
            model_id = %slot.model_id,
            replicas_remaining = remaining,
            "discarded unhealthy replica for model `{}` ({remaining} replica(s) remaining)",
            slot.model_id
        );
        slot.notify_waiters();
    }

    /// Release deferred VRAM accounting after a discarded replica's backend session is destroyed.
    pub(crate) fn release_replica_vram(&self, vram: u64, ordinal: Option<usize>) {
        let Some(ord) = ordinal else { return };
        if vram > 0 {
            let mut committed = lock(&self.device_committed);
            let e = committed.entry(ord).or_insert(0);
            *e = e.saturating_sub(vram);
        }
        if !self.is_shutting_down() {
            crate::runtime::cuda_synchronize(ord);
        }
    }

    /// Reserve one on-demand replica expansion while `slot.inner` is held. Only the queue head
    /// calls this; the reservation owns the loading count, a slot lease and a work guard until
    /// the background worker publishes or releases it.
    pub(crate) fn reserve_replica_locked(
        self: &Arc<Self>,
        slot: &Arc<ModelSlot>,
        inner: &mut SlotInner,
    ) -> Option<ReplicaExpansion> {
        if !inner.state.is_ready()
            || inner.unloaded
            || inner.cleaned
            || inner.replicas_loading > 0
            || self.is_shutting_down()
        {
            return None;
        }
        if inner.replica_retry_at.is_some_and(|at| Instant::now() < at) {
            return None;
        }
        if inner.replicas.len() >= self.policy.max_replicas {
            return None;
        }
        let device = inner.device.clone()?;
        if let Some(ord) = device.ordinal {
            let committed = *lock(&self.device_committed).get(&ord).unwrap_or(&0);
            let info = crate::runtime::cuda_device_info(ord);
            let budget = info.map(|i| self.policy.device_budget(i.total_bytes)).unwrap_or(0);
            if budget.saturating_sub(committed) < inner.vram_bytes {
                return None;
            }
        }
        let generation = inner.generation;
        let vram_bytes = inner.vram_bytes;
        inner.replicas_loading += 1;
        inner.replica_retry_at = None;
        // Increment while `slot.inner` is held so unload either observes the lease or is seen
        // as unloaded by the check above.
        slot.in_flight.fetch_add(1, Ordering::SeqCst);
        let lease = SlotLease { engine: Arc::clone(self), slot: Arc::clone(slot) };
        let work = self.begin_work();
        Some(ReplicaExpansion {
            engine: Arc::clone(self),
            slot: Arc::clone(slot),
            device,
            vram_bytes,
            generation,
            lease: Some(lease),
            work: Some(work),
            released: false,
        })
    }

    /// Dispatch a reserved expansion to the engine's lazy background worker. The worker does not
    /// depend on the triggering request's runtime, cancellation or deadline.
    pub(crate) fn dispatch_replica_expansion(self: &Arc<Self>, mut expansion: ReplicaExpansion) {
        let tx = {
            let mut guard = lock(&self.replica_worker);
            if let Some(tx) = guard.as_ref() {
                tx.clone()
            } else {
                let (tx, rx) = std::sync::mpsc::channel::<ReplicaExpansion>();
                let spawned = std::thread::Builder::new()
                    .name("dlengine-replica".to_string())
                    .spawn(move || {
                        while let Ok(mut expansion) = rx.recv() {
                            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                expansion.run();
                            }));
                            if result.is_err() {
                                expansion.finish_failure("replica expansion panicked".to_string());
                            }
                        }
                    });
                match spawned {
                    Ok(_) => {
                        *guard = Some(tx.clone());
                        tx
                    }
                    Err(e) => {
                        tracing::error!(error = %e, "cannot start replica expansion worker: {e}");
                        drop(guard);
                        expansion.finish_failure(format!("cannot start replica expansion worker: {e}"));
                        return;
                    }
                }
            }
        };
        if let Err(e) = tx.send(expansion) {
            let mut expansion = e.0;
            *lock(&self.replica_worker) = None;
            expansion.finish_failure("replica expansion worker stopped".to_string());
        }
    }

    /// Acquire the residency lock without blocking forever: polls with a short sleep so
    /// cancellation, request deadline and the shutdown drain deadline stay responsive while
    /// another model load is in progress.
    pub(crate) fn acquire_residency(
        &self,
        cancel: Option<&CancelToken>,
        deadline: Option<Instant>,
    ) -> CResult<std::sync::MutexGuard<'_, ()>> {
        loop {
            check_wait_abort(self, cancel, deadline)?;
            match self.residency_lock.try_lock() {
                Ok(g) => return Ok(g),
                Err(std::sync::TryLockError::Poisoned(p)) => {
                    tracing::warn!(lock = "residency", "recovered poisoned residency lock");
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
    pub(crate) fn load_primary(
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
                slot.notify_waiters();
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
                    slot.notify_waiters();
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
                let replica_count = inner.replicas.len();
                {
                    let mut active = lock(&self.active_device);
                    if self.device_request != DeviceRequest::Cpu || !device.is_cuda {
                        *active = Some(device.clone());
                    }
                }
                tracing::info!(
                    target: "dlengine::model",
                    model_id = %slot.model_id,
                    precision = slot.precision.as_str(),
                    device = %device.name,
                    device_ordinal = device.ordinal,
                    is_cuda = device.is_cuda,
                    replicas = replica_count,
                    vram_bytes = vram,
                    "model `{}` loaded on {} (precision {})",
                    slot.model_id,
                    device.name,
                    slot.precision.as_str()
                );
                slot.notify_waiters();
            }
            Err(LoadFail::Terminal(reason, msg)) => {
                inner.state = ModelState::Error { reason, message: msg.clone() };
                inner.vram_bytes = 0;
                inner.replicas.clear();
                inner.device = None;
                inner.load_error = None;
                drop(inner);
                tracing::error!(
                    target: "dlengine::model",
                    model_id = %slot.model_id,
                    error = %msg,
                    "model `{}` failed to load: {msg}",
                    slot.model_id
                );
                Self::persist_error_state(self, slot, reason, &msg);
                slot.notify_waiters();
                self.cleanup_unloaded_if_idle(slot);
                self.schedule_self_heal(slot, reason, &msg);
                return;
            }
            Err(LoadFail::CudaInit(msg)) => {
                inner.state = ModelState::Error { reason: pb::ModelFailureReason::Backend, message: msg.clone() };
                inner.vram_bytes = 0;
                inner.replicas.clear();
                inner.device = None;
                inner.load_error = None;
                drop(inner);
                tracing::error!(
                    target: "dlengine::model",
                    model_id = %slot.model_id,
                    error = %msg,
                    "model `{}` failed to load: {msg}",
                    slot.model_id
                );
                Self::persist_error_state(self, slot, pb::ModelFailureReason::Backend, &msg);
                slot.notify_waiters();
                self.cleanup_unloaded_if_idle(slot);
                self.schedule_self_heal(slot, pb::ModelFailureReason::Backend, &msg);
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
                slot.notify_waiters();
                drop(inner);
                tracing::error!(
                    target: "dlengine::model",
                    model_id = %slot.model_id,
                    error = %msg,
                    "model `{}` failed to load: {msg}",
                    slot.model_id
                );
                self.cleanup_unloaded_if_idle(slot);
                return;
            }
        }
        drop(inner);
        self.cleanup_unloaded_if_idle(slot);
    }

    pub(crate) fn do_load(
        self: &Arc<Self>,
        slot: &Arc<ModelSlot>,
    ) -> Result<(Vec<Backend>, crate::runtime::BackendDevice, u64), LoadFail> {
        // Re-verify stored private copy identity (load review, §2.1). An unchanged file reuses
        // the recorded verified identity without reading it; otherwise stream the file through
        // SHA-256 and decode only the graph metadata (weight payloads are not copied).
        Self::verify_stored_onnx(slot)?;

        let candidates = self.device_request.cuda_candidates();
        if candidates.is_empty() {
            self.evict_for_model_limit(slot).map_err(LoadFail::Transient)?;
            return self.build_primary(slot, &LoadTarget::Cpu);
        }

        // Pick the allowed CUDA device with the most remaining budget that can hold one replica.
        // If session creation fails on that device, retry the remaining allowed devices before
        // falling back to CPU.
        let estimate = cuda_replica_vram_estimate(slot);
        let mut remaining_candidates = candidates;
        let mut errors: Vec<String> = Vec::new();
        let mut last_cuda_error: Option<(usize, String)> = None;
        loop {
            // One placement round: a candidate must satisfy both the booked budget and the
            // device's known free memory. Pick the allowed CUDA device with the most remaining
            // budget; if session creation later fails on it, retry the remaining allowed
            // devices before falling back to CPU.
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
                        "cuda:{ordinal}: insufficient VRAM (need {estimate}, \
                         remaining budget {remaining}, free {:?})",
                        info.free_bytes
                    ));
                }
            }
            let Some((ordinal, remaining)) = best else {
                // No device satisfies placement: try evicting one LRU idle model on the allowed
                // devices. Continue only when eviction actually released resources; the booked
                // budget alone is not progress (it cannot change free_bytes or the candidate set).
                if self.evict_for_vram(&remaining_candidates) {
                    continue;
                }
                break;
            };
            self.evict_for_model_limit(slot).map_err(LoadFail::Transient)?;
            let target = LoadTarget::Cuda {
                ordinal,
                vram_limit: Some(remaining.max(estimate)),
                cache: self.tensorrt_cache_info(slot),
            };
            match self.build_primary(slot, &target) {
                Ok(backends) => return Ok(backends),
                Err(LoadFail::CudaInit(msg)) => {
                    remaining_candidates.retain(|o| *o != ordinal);
                    last_cuda_error = Some((ordinal, msg));
                    if remaining_candidates.is_empty() {
                        break;
                    }
                    tracing::warn!(
                        model_id = %slot.model_id,
                        device_ordinal = ordinal,
                        error = last_cuda_error.as_ref().map(|x| x.1.as_str()).unwrap_or(""),
                        "CUDA device cuda:{ordinal} failed ({}); trying another device",
                        last_cuda_error.as_ref().map(|x| x.1.as_str()).unwrap_or("")
                    );
                    continue;
                }
                Err(other) => return Err(other),
            }
        }

        if let Some((ordinal, cuda_err)) = last_cuda_error {
            if matches!(self.device_request, DeviceRequest::Auto) {
                tracing::warn!(
                    model_id = %slot.model_id,
                    precision = slot.precision.as_str(),
                    error = %cuda_err,
                    "CUDA unavailable ({cuda_err}); model `{}` (precision {}) falling back to CPU \
                     (actual device: CPU)",
                    slot.model_id,
                    slot.precision.as_str()
                );
            } else {
                tracing::warn!(
                    model_id = %slot.model_id,
                    precision = slot.precision.as_str(),
                    device_ordinal = ordinal,
                    error = %cuda_err,
                    "CUDA device cuda:{ordinal} failed ({cuda_err}); model `{}` (precision {}) \
                     falling back to CPU (actual device: CPU)",
                    slot.model_id,
                    slot.precision.as_str()
                );
            }
        } else if !errors.is_empty() {
            tracing::warn!(
                model_id = %slot.model_id,
                precision = slot.precision.as_str(),
                error = %errors.join("; "),
                "no CUDA device can hold model `{}` (precision {}) ({}); falling back to CPU \
                 (actual device: CPU)",
                slot.model_id,
                slot.precision.as_str(),
                errors.join("; ")
            );
        }
        self.evict_for_model_limit(slot).map_err(LoadFail::Transient)?;
        self.build_primary(slot, &LoadTarget::Cpu)
    }

    /// Create the primary backend session for `target`, transition the slot to `Warming`, and
    /// run the warmup forward pass before reporting success (caller then publishes `Ready`).
    /// Session-creation failures on CUDA are tagged so `do_load` can try other devices / CPU.
    pub(crate) fn build_primary(
        self: &Arc<Self>,
        slot: &Arc<ModelSlot>,
        target: &LoadTarget,
    ) -> Result<(Vec<Backend>, crate::runtime::BackendDevice, u64), LoadFail> {
        let is_cuda = matches!(target, LoadTarget::Cuda { .. });
        let backend = match Backend::load_unwarmed(&slot.onnx_path, target, slot.graph.all_static()) {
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
            slot.notify_waiters();
        }
        let device = backend.device_info().clone();
        let vram = backend_vram_estimate(slot, &device);
        let (h, w) = (
            slot.manifest.profile_data.input.height as usize,
            slot.manifest.profile_data.input.width as usize,
        );
        let mut backends = vec![backend];
        if let Some(b) = backends.first_mut() {
            b.warmup(h, w, 1, slot.precision)
                .map_err(|msg| LoadFail::Terminal(pb::ModelFailureReason::Backend, msg))?;
        }
        Ok((backends, device, vram))
    }

    /// Reuse the verified identity unless the file changed. Never cache a stamp observed
    /// across a concurrent replacement, or treat a temporary read failure as corruption.
    fn verify_stored_onnx(slot: &ModelSlot) -> Result<Option<VerifiedOnnx>, LoadFail> {
        let stamp = ModelSlot::onnx_stamp(&slot.onnx_path);
        if stamp.as_ref().is_some_and(|s| s.mtime.is_some() && slot.is_onnx_verified(s)) {
            return Ok(stamp);
        }
        let parsed = crate::onnx_check::parse_onnx_file_with_sha256(&slot.onnx_path, &slot.manifest)
            .map_err(|e| {
                let msg = format!("cannot read stored model.onnx: {e}");
                if e.kind() == std::io::ErrorKind::NotFound {
                    LoadFail::Terminal(pb::ModelFailureReason::Package, msg)
                } else {
                    LoadFail::Transient(msg)
                }
            })?;
        if ModelSlot::onnx_stamp(&slot.onnx_path) != stamp {
            return Err(LoadFail::Transient("stored model.onnx changed during verification".into()));
        }
        if parsed.sha256 != slot.sha256 {
            return Err(LoadFail::Terminal(pb::ModelFailureReason::Package, "model.sha256 mismatch on load".into()));
        }
        if let Err(e) = parsed.graph {
            return Err(LoadFail::Terminal(pb::ModelFailureReason::Package, e.message));
        }
        if let Some(stamp) = stamp {
            slot.mark_onnx_verified(stamp.clone());
            return Ok(Some(stamp));
        }
        Ok(None)
    }

    /// Load + warm a backend session on `target` (replica expansion).
    pub(crate) fn load_backend(
        self: &Arc<Self>,
        slot: &Arc<ModelSlot>,
        target: &LoadTarget,
    ) -> Result<Backend, LoadFail> {
        let verified = Self::verify_stored_onnx(slot)?;
        let mut backend = Backend::load_unwarmed(&slot.onnx_path, target, slot.graph.all_static())
            .map_err(|(_, msg)| LoadFail::Transient(msg))?;
        let (h, w) = (
            slot.manifest.profile_data.input.height as usize,
            slot.manifest.profile_data.input.width as usize,
        );
        backend.warmup(h, w, 1, slot.precision).map_err(LoadFail::Transient)?;
        if verified.is_none() || ModelSlot::onnx_stamp(&slot.onnx_path) != verified {
            return Err(LoadFail::Transient("stored model.onnx changed during replica load".into()));
        }
        Ok(backend)
    }

    /// Enforce `policy.max_resident_models` (0 = unlimited) by evicting LRU idle models.
    /// Never blocks or sleeps: when no evictable model exists (all resident models busy or
    /// still `Loading`/`Warming`), returns a transient error so the request reports
    /// `ENGINE_UNAVAILABLE` and can retry later.
    pub(crate) fn evict_for_model_limit(&self, current: &Arc<ModelSlot>) -> Result<(), String> {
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

    /// Evict one LRU idle model on `devices` to make room for a load. Returns true only when a
    /// resident model was actually evicted (its replicas and accounting released); false when
    /// no evictable model remains or the victim could not be evicted. Callers re-evaluate
    /// placement after each successful eviction; booked budget alone is not progress.
    fn evict_for_vram(&self, devices: &[usize]) -> bool {
        let mut best: Option<(usize, u64, Arc<ModelSlot>)> = None;
        for ordinal in devices {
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
        let Some((ordinal, _, victim)) = best else { return false };
        self.evict_slot(&victim, ordinal)
    }

    /// Evict the LRU idle model other than `current`.
    pub(crate) fn evict_one(&self, current: &Arc<ModelSlot>) -> bool {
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
    pub(crate) fn evict_slot(&self, victim: &Arc<ModelSlot>, ordinal: usize) -> bool {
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
        let replica_count = replicas.len();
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
        tracing::info!(
            target: "dlengine::model",
            model_id = %victim.model_id,
            replicas = replica_count,
            vram_bytes = vram,
            device_ordinal = (ordinal != usize::MAX).then_some(ordinal),
            "evicted idle model `{}` ({} replica(s), {} VRAM bytes)",
            victim.model_id,
            replica_count,
            vram
        );
        victim.notify_waiters();
        true
    }

    pub fn expire_collections(&self, colls: &mut BTreeMap<String, Arc<CollectionSlot>>) {
        if colls.is_empty() {
            return;
        }
        let now_ms = process_start().elapsed().as_millis() as u64;
        let next = self.collection_expire_next_ms.load(Ordering::Relaxed);
        if now_ms < next {
            return;
        }
        // Claim this scan window so concurrent Submit/Collect callers skip the full traversal
        // until the interval elapses; the scan itself runs under the collections lock.
        let due = now_ms.saturating_add(COLLECTION_EXPIRE_SCAN_INTERVAL.as_millis() as u64);
        if self
            .collection_expire_next_ms
            .compare_exchange(next, due, Ordering::AcqRel, Ordering::Relaxed)
            .is_err()
        {
            return;
        }
        let now = Instant::now();
        let mut to_remove = Vec::new();
        for (id, slot) in colls.iter() {
            let c = lock(&slot.inner);
            let idle = c.collecting || c.pending > 0;
            if !idle && now.duration_since(c.last_active) > COLLECTION_IDLE_TTL {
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
        let mut statuses = Vec::with_capacity(models.len());
        let mut vram_used = 0u64;
        for slot in models.values() {
            let inner = lock(&slot.inner);
            let (vram, last_error) = match &inner.state {
                ModelState::Ready => (inner.vram_bytes.saturating_mul(inner.replicas.len() as u64), None),
                ModelState::Warming => (inner.vram_bytes, None),
                ModelState::Error { reason, message } => (
                    0,
                    Some(pb::ModelFailure { reason: *reason as i32, message: message.clone() }),
                ),
                ModelState::Idle | ModelState::Loading => (0, None),
            };
            vram_used = vram_used.saturating_add(vram);
            statuses.push(pb::ModelStatus {
                model_id: slot.model_id.clone(),
                sha256: slot.sha256.clone(),
                family: slot.manifest.family.clone(),
                task_type: slot.manifest.task.proto() as i32,
                vram_bytes: vram,
                state: inner.state.proto() as i32,
                profile_version: slot.manifest.profile_version.clone(),
                precision: slot.precision.proto() as i32,
                last_error,
            });
        }
        let (device_name, vram_total_bytes) = match lock(&self.active_device).as_ref() {
            Some(d) => (d.name.clone(), d.vram_total_bytes),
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
            protocol_version: MAX_PROTOCOL_VERSION.to_string(),
            min_protocol_version: MIN_PROTOCOL_VERSION.to_string(),
            max_protocol_version: MAX_PROTOCOL_VERSION.to_string(),
            supported_profiles: crate::manifest::engine_capabilities()
                .supported_profiles
                .iter()
                .map(|p| pb::SupportedProfile {
                    family: p.family.clone(),
                    task_type: p.task.proto() as i32,
                    profile_major: p.profile_major,
                })
                .collect(),
            min_onnx_opset: crate::manifest::engine_capabilities().min_onnx_opset as u32,
            max_onnx_opset: crate::manifest::engine_capabilities().max_onnx_opset as u32,
            supported_precisions: crate::manifest::engine_capabilities()
                .supported_precisions
                .iter()
                .map(|p| p.proto() as i32)
                .collect(),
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

/// VRAM booked for one CUDA replica: the model estimate plus the CUDA preprocessing scratch
/// reserve (normalization table and the configurable scratch cap, when enabled).
fn cuda_replica_vram_estimate(slot: &ModelSlot) -> u64 {
    estimate_model_vram(slot).saturating_add(crate::cuda_preprocess::device_scratch_reserve_bytes())
}

/// Estimated VRAM occupied by one resident replica on `device` (0 on CPU).
pub(crate) fn backend_vram_estimate(slot: &ModelSlot, device: &crate::runtime::BackendDevice) -> u64 {
    if device.is_cuda {
        cuda_replica_vram_estimate(slot)
    } else {
        0
    }
}

pub(crate) fn empty_graph() -> crate::onnx_check::GraphInfo {
    crate::onnx_check::GraphInfo {
        inputs: vec![],
        outputs: vec![],
        initializer_names: BTreeSet::new(),
        batchable: false,
        opset: 0,
    }
}

/// Graph metadata persisted at registration, if present and still consistent with `manifest`.
pub(crate) fn persisted_graph(meta: &Value, manifest: &Manifest) -> Option<crate::onnx_check::GraphInfo> {
    let g: crate::onnx_check::GraphInfo = serde_json::from_value(meta.get("graph")?.clone()).ok()?;
    crate::onnx_check::validate_graph_info(&g, manifest).ok()?;
    Some(g)
}

pub(crate) fn placeholder_manifest(meta: &Value) -> Manifest {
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
            input: crate::manifest::InputSpec { height: 32, width: 32, color_format: ColorFormat::Rgb, dynamic: None },
            labels: vec!["unknown".into()],
            keypoint_names: vec![],
        },
        inference_params: BTreeMap::new(),
        inference_present: false,
        created_at: None,
        raw_profile_data: serde_json::json!({}),
    }
}

pub(crate) fn make_model_response(slot: &ModelSlot) -> ModelResponse {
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
