//! Fallible large-allocation helpers and process-wide memory budgets for inference tensors and
//! image decode buffers. Allocation sizes driven by external input fail with an error instead of
//! aborting the process.

use crate::err::{CErr, Code, CResult};
use std::alloc::{alloc_zeroed, Layout};
use std::collections::TryReserveError;
use std::sync::{Condvar, Mutex, OnceLock};
use std::time::Duration;

/// Allocate a zero-filled vector of `len` elements, returning the reservation error instead of
/// aborting when the allocation fails.
pub fn zeroed<T: Clone + Default>(len: usize) -> Result<Vec<T>, TryReserveError> {
    let mut v = Vec::new();
    v.try_reserve_exact(len)?;
    v.resize(len, T::default());
    Ok(v)
}

/// Allocate a zero-filled byte vector through the global allocator's zeroed path
/// (`alloc_zeroed`), returning `None` instead of aborting when the allocation fails.
///
/// Unlike `zeroed::<u8>`, this does not memset the buffer: the allocator may hand back
/// lazily-zeroed pages that are only materialized when written, which avoids touching tens of
/// megabytes for large image decode buffers. The returned bytes are guaranteed to be zero.
pub fn zeroed_bytes(len: usize) -> Option<Vec<u8>> {
    if len == 0 {
        return Some(Vec::new());
    }
    // `Vec::from_raw_parts` requires the total size not to exceed `isize::MAX`.
    if len > isize::MAX as usize {
        return None;
    }
    let layout = Layout::array::<u8>(len).ok()?;
    // SAFETY: `layout` has non-zero size (checked above) and alignment 1, and matches the
    // layout `Vec<u8>` passes to the global allocator on deallocation.
    let ptr = unsafe { alloc_zeroed(layout) };
    let ptr = std::ptr::NonNull::new(ptr)?;
    // SAFETY: `ptr` came from the global allocator with `layout` (size `len`, align 1) and is
    // non-null; `len` bytes are initialized to zero by `alloc_zeroed`, and the capacity is
    // exactly `len`.
    Some(unsafe { Vec::from_raw_parts(ptr.as_ptr(), len, len) })
}

/// Allocate an empty vector with capacity for `len` elements without aborting on failure.
pub fn with_capacity<T>(len: usize) -> Result<Vec<T>, TryReserveError> {
    let mut v = Vec::new();
    v.try_reserve_exact(len)?;
    Ok(v)
}

/// Grow `v` by `additional` elements without aborting on failure.
pub fn reserve<T>(v: &mut Vec<T>, additional: usize) -> Result<(), TryReserveError> {
    v.try_reserve(additional)
}

/// Grow `v` by exactly `additional` elements without aborting on failure.
pub fn reserve_exact<T>(v: &mut Vec<T>, additional: usize) -> Result<(), TryReserveError> {
    v.try_reserve_exact(additional)
}

/// Byte accounting plus the number of threads currently parked on the condvar. Both live under
/// the same mutex so a release either observes the waiter (and wakes it) or the waiter observes
/// the released bytes before parking.
#[derive(Debug)]
struct BudgetState {
    used: usize,
    waiters: usize,
}

/// A counting byte semaphore. A limit of `0` means unlimited (permits carry no reservation).
#[derive(Debug)]
pub struct ByteBudget {
    max: usize,
    state: Mutex<BudgetState>,
    cv: Condvar,
}

/// Held byte reservation; releasing it wakes waiters.
#[derive(Debug)]
pub struct BudgetPermit {
    budget: &'static ByteBudget,
    bytes: usize,
}

impl Drop for BudgetPermit {
    fn drop(&mut self) {
        if self.bytes == 0 {
            return;
        }
        let mut state = lock(&self.budget.state);
        state.used = state.used.saturating_sub(self.bytes);
        // Only wake parked threads when there are any; `waiters` is checked under the same mutex
        // the waiter increments before releasing it in `wait_timeout`.
        let wake = state.waiters > 0;
        drop(state);
        if wake {
            self.budget.cv.notify_all();
        }
    }
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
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

impl ByteBudget {
    pub fn new(max: usize) -> Self {
        Self { max, state: Mutex::new(BudgetState { used: 0, waiters: 0 }), cv: Condvar::new() }
    }

    pub fn max(&self) -> usize {
        self.max
    }

    /// Reserve `bytes` immediately; `None` when the budget is currently exhausted.
    pub fn try_acquire(&'static self, bytes: usize) -> Option<BudgetPermit> {
        if self.max == 0 {
            return Some(BudgetPermit { budget: self, bytes: 0 });
        }
        if bytes > self.max {
            return None;
        }
        let mut state = lock(&self.state);
        if state.used.saturating_add(bytes) > self.max {
            return None;
        }
        state.used += bytes;
        Some(BudgetPermit { budget: self, bytes })
    }

    /// Reserve `bytes`, waiting while the budget is exhausted. `wait` returns how long to wait
    /// before re-checking and fails when the caller must abort (cancelled, deadline, shutdown).
    pub fn acquire_wait<F>(&'static self, bytes: usize, mut wait: F) -> CResult<BudgetPermit>
    where
        F: FnMut() -> CResult<Duration>,
    {
        if self.max == 0 {
            return Ok(BudgetPermit { budget: self, bytes: 0 });
        }
        if bytes > self.max {
            return Err(CErr::new(
                Code::EngineUnavailable,
                format!("memory request of {bytes} bytes exceeds the configured budget of {} bytes", self.max),
            ));
        }
        let mut state = lock(&self.state);
        loop {
            if state.used.saturating_add(bytes) <= self.max {
                state.used += bytes;
                return Ok(BudgetPermit { budget: self, bytes });
            }
            let dur = wait()?;
            state.waiters += 1;
            let (guard, _) = self
                .cv
                .wait_timeout(state, dur)
                .unwrap_or_else(|p| p.into_inner());
            state = guard;
            state.waiters -= 1;
        }
    }

    /// Reserve a variable amount of bytes, waiting while the budget is exhausted. `bytes` is
    /// evaluated before every attempt and on every wakeup so the caller can shrink the request
    /// (for example after dropping work that timed out) or fail with an error; `wait` returns how
    /// long to wait before re-checking and fails when the caller must abort.
    pub fn acquire_wait_shrink<B, F>(&'static self, mut bytes: B, mut wait: F) -> CResult<BudgetPermit>
    where
        B: FnMut() -> CResult<usize>,
        F: FnMut() -> CResult<Duration>,
    {
        if self.max == 0 {
            let _ = bytes()?;
            return Ok(BudgetPermit { budget: self, bytes: 0 });
        }
        let mut state = lock(&self.state);
        loop {
            let n = bytes()?;
            if n > self.max {
                return Err(CErr::new(
                    Code::EngineUnavailable,
                    format!("memory request of {n} bytes exceeds the configured budget of {} bytes", self.max),
                ));
            }
            if state.used.saturating_add(n) <= self.max {
                state.used += n;
                return Ok(BudgetPermit { budget: self, bytes: n });
            }
            let dur = wait()?;
            state.waiters += 1;
            let (guard, _) = self
                .cv
                .wait_timeout(state, dur)
                .unwrap_or_else(|p| p.into_inner());
            state = guard;
            state.waiters -= 1;
        }
    }
}

/// Process-wide budget for concurrent inference input tensors (`VLENY_INFERENCE_BUDGET_BYTES`).
pub fn inference_budget() -> &'static ByteBudget {
    static BUDGET: OnceLock<ByteBudget> = OnceLock::new();
    BUDGET.get_or_init(|| ByteBudget::new(env_bytes("VLENY_INFERENCE_BUDGET_BYTES", 1024 * 1024 * 1024)))
}

/// Process-wide budget for concurrent image decode buffers (`VLENY_DECODE_BUDGET_BYTES`).
pub fn decode_budget() -> &'static ByteBudget {
    static BUDGET: OnceLock<ByteBudget> = OnceLock::new();
    BUDGET.get_or_init(|| ByteBudget::new(env_bytes("VLENY_DECODE_BUDGET_BYTES", 512 * 1024 * 1024)))
}

fn env_bytes(var: &str, default: usize) -> usize {
    std::env::var(var)
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(default)
}
