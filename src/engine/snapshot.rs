//! Submit payload snapshots: synchronous capture of inline, encoded and shm payloads.

use crate::err::{CErr, Code};
use crate::pb;
use bytes::Bytes;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use super::{
    Engine, ShmLease, check_shm_static, lock, shm_read_error,
};

// ---------------------------------------------------------------------------
// Submit / Collect support
// ---------------------------------------------------------------------------

pub enum SnapshotStorage {
    Pixels(Bytes),
    Encoded { data: Bytes, format: Option<i32> },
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
    pub input_size: Option<pb::ImageSize>,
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
pub fn snapshot_payloads(
    engine: &Arc<Engine>,
    items_in: Vec<pb::InferItem>,
    input_size: Option<pb::ImageSize>,
    same_machine: bool,
) -> PayloadSnapshot {
    let mut items: Vec<SnapshotItem> = Vec::with_capacity(items_in.len());
    // Borrowed keys avoid cloning shm session/pool names per item; `items_in` outlives the scan.
    let mut shm_reject: BTreeMap<usize, CErr> = BTreeMap::new();
    {
        let mut seen_identity: BTreeSet<(&str, &str, u32)> = BTreeSet::new();
        let mut seen_physical: BTreeSet<(&str, u32)> = BTreeSet::new();
        for (idx, item) in items_in.iter().enumerate() {
            let Some(Some(pb::pixel_payload::Storage::Shm(s))) =
                item.payload.as_ref().map(|p| p.storage.as_ref())
            else {
                continue;
            };
            let err = if !same_machine {
                Some(CErr::input_item(idx as u32, "shm requires same-machine connection"))
            } else if s.session_id.is_empty() {
                Some(CErr::input_item(idx as u32, "unknown shm session"))
            } else if !seen_identity.insert((s.session_id.as_str(), s.pool_name.as_str(), s.slot_index)) {
                Some(CErr::input_item(idx as u32, "duplicate shm slot reference"))
            } else if !seen_physical.insert((s.pool_name.as_str(), s.slot_index)) {
                Some(CErr::input_item(idx as u32, "duplicate physical shm slot"))
            } else {
                None
            };
            if let Some(e) = err {
                shm_reject.insert(idx, e);
            }
        }
    }
    let mut has_reject = !shm_reject.is_empty();
    let mut shm_refs: Vec<(usize, pb::ShmSlot)> = Vec::new();
    for (idx, item) in items_in.into_iter().enumerate() {
        let frame = item.frame;
        let payload = match item.payload {
            Some(p) => p,
            None => {
                has_reject = true;
                items.push(SnapshotItem {
                    frame,
                    storage: SnapshotStorage::Reject(CErr::input_item(idx as u32, "payload not set")),
                });
                continue;
            }
        };
        match payload.storage {
            None => {
                has_reject = true;
                items.push(SnapshotItem {
                    frame,
                    storage: SnapshotStorage::Reject(CErr::input_item(
                        idx as u32,
                        "payload.storage is not set",
                    )),
                });
            }
            Some(pb::pixel_payload::Storage::Pixels(p)) => items.push(SnapshotItem {
                frame,
                storage: SnapshotStorage::Pixels(p),
            }),
            Some(pb::pixel_payload::Storage::Encoded(e)) => {
                items.push(SnapshotItem { frame, storage: SnapshotStorage::Encoded { data: e.data, format: e.format } })
            }
            Some(pb::pixel_payload::Storage::Shm(s)) => {
                if let Some(e) = shm_reject.remove(&idx) {
                    has_reject = true;
                    items.push(SnapshotItem { frame, storage: SnapshotStorage::Reject(e) });
                } else {
                    shm_refs.push((idx, s.clone()));
                    items.push(SnapshotItem { frame, storage: SnapshotStorage::PendingShm(s) });
                }
            }
        }
    }
    if !shm_refs.is_empty() {
        // Declare the lease first: even on panic the registry guard must drop before it.
        let mut lease = ShmLease::empty(engine.clone());
        let mut reads = Vec::new();
        let mut item_err: BTreeMap<usize, CErr> = BTreeMap::new();
        let mut reg = lock(&engine.shm);
        reg.expire();
        if !has_reject {
            // Static problems and occupancy/seq checks never mutate the registry; release reads
            // happen after the guard drops below.
            let mut valid = shm_refs;
            valid.retain(|(idx, s)| match check_shm_static(&reg, s, *idx as u32) {
                Ok(()) => true,
                Err(e) => {
                    item_err.insert(*idx, e);
                    false
                }
            });
            // seq then occupancy across all valid slots before any mutation.
            let mut seq_ok = true;
            for (idx, s) in &valid {
                let Some(sess) = reg.sessions.get(&s.session_id) else {
                    item_err.insert(
                        *idx,
                        CErr::input_item(*idx as u32, "unknown or expired shm session"),
                    );
                    seq_ok = false;
                    break;
                };
                let Some(pool) = sess.pools.get(&s.pool_name) else {
                    item_err.insert(
                        *idx,
                        CErr::input_item(*idx as u32, "pool is not registered in session"),
                    );
                    seq_ok = false;
                    break;
                };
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
                    let Some(sess) = reg.sessions.get(&s.session_id) else {
                        item_err.insert(
                            *idx,
                            CErr::input_item(*idx as u32, "unknown or expired shm session"),
                        );
                        occ_ok = false;
                        break;
                    };
                    let Some(pool) = sess.pools.get(&s.pool_name) else {
                        item_err.insert(
                            *idx,
                            CErr::input_item(*idx as u32, "pool is not registered in session"),
                        );
                        occ_ok = false;
                        break;
                    };
                    let si = s.slot_index as usize;
                    if pool.occupied[si] {
                        item_err.insert(
                            *idx,
                            CErr::new(Code::EngineUnavailable, "shm slot occupied").with_item(*idx as u32),
                        );
                        occ_ok = false;
                        break;
                    }
                }
            }
            if occ_ok && !valid.is_empty() {
                let first_idx = valid[0].0;
                match lease.commit_validated(&mut reg, valid) {
                    Ok(plan) => reads = plan,
                    Err(e) => {
                        item_err.insert(first_idx, shm_read_error(first_idx as u32, e));
                    }
                }
            }
        }
        drop(reg);
        for read in reads {
            let idx = read.idx;
            items[idx].storage = match read.read() {
                Ok(data) => SnapshotStorage::Pixels(data.into()),
                Err(e) => SnapshotStorage::Reject(shm_read_error(idx as u32, e)),
            };
        }
        drop(lease);
        for (idx, e) in item_err {
            items[idx].storage = SnapshotStorage::Reject(e);
        }
    }
    PayloadSnapshot { items, input_size }
}

/// Convert a snapshot to an InferRequest; rejected items become empty items whose error is
/// carried via `rejections`.
pub fn snapshot_to_request(
    model_id: &str,
    sha256: Option<String>,
    params: Vec<pb::Param>,
    snap: PayloadSnapshot,
) -> (pb::InferRequest, BTreeMap<usize, CErr>) {
    let mut rejections: BTreeMap<usize, CErr> = BTreeMap::new();
    let input_size = snap.input_size;
    let items = snap
        .items
        .into_iter()
        .enumerate()
        .map(|(idx, it)| {
            let payload = match it.storage {
                SnapshotStorage::Pixels(p) => Some(pb::PixelPayload {
                    storage: Some(pb::pixel_payload::Storage::Pixels(p)),
                }),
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
            // The request_id travels alongside the request (Submit passes it explicitly).
            request_id: None,
            params,
            items,
            input_size,
        },
        rejections,
    )
}
