//! Submit/Collect collection lifecycle: idle expiry sweep.

use crate::engine::{CollectionSlot, Engine, lock, process_start};
use std::collections::BTreeMap;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Idle lifetime of a collection before it is reclaimed.
const COLLECTION_IDLE_TTL: Duration = Duration::from_secs(600);
/// Minimum interval between full collection expiry scans.
const COLLECTION_EXPIRE_SCAN_INTERVAL: Duration = Duration::from_secs(1);

pub(crate) fn expire_collections(engine: &Engine, colls: &mut BTreeMap<String, Arc<CollectionSlot>>) {
        if colls.is_empty() {
            return;
        }
        let now_ms = process_start().elapsed().as_millis() as u64;
        let next = engine.collection_expire_next_ms.load(Ordering::Relaxed);
        if now_ms < next {
            return;
        }
        // Claim this scan window so concurrent Submit/Collect callers skip the full traversal
        // until the interval elapses; the scan itself runs under the collections lock.
        let due = now_ms.saturating_add(COLLECTION_EXPIRE_SCAN_INTERVAL.as_millis() as u64);
        if engine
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
                engine.collection_bytes.fetch_sub(c.total_bytes, Ordering::SeqCst);
            }
        }
    }

impl Engine {
    pub fn expire_collections(&self, colls: &mut BTreeMap<String, Arc<CollectionSlot>>) {
        expire_collections(self, colls);
    }
}
