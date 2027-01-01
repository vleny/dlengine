//! Engine request preparation: validation, payload decoding and shm handling.

use crate::alloc::BudgetPermit;
use crate::decode::{self, Params as DecodeParams};
use crate::imaging::{self, ImgFormat};
use crate::manifest::{validate_input_size, ColorFormat, InputSize, InputSpec};
use crate::err::{CErr, CResult, Code};
use crate::pb;
use crate::shm::{MappedPool, ReadError, ShmRegistry};
use bytes::Bytes;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Instant;
#[cfg(test)]
use std::time::Duration;
#[cfg(test)]
use crate::manifest::Task;
use super::{
    Engine, MAX_INLINE_PAYLOAD_BYTES, MAX_ITEMS,
    MAX_ITEM_PAYLOAD_BYTES, MAX_MODEL_ID_BYTES, MAX_REQUEST_ID_BYTES,
    MAX_TOTAL_PAYLOAD_BYTES, ModelSlot, ModelState,
    lock, preprocess_workers, read_lock,
};
#[cfg(test)]
use super::{
    DEFAULT_REPLICA_IDLE_TTL_MS, MAX_REPLICA_BACKOFF_MS, parse_replica_idle_ttl, preprocess_batch,
    preprocess_worker_count, replica_backoff_delay, replica_idle_expired,
};

pub struct PreparedItem<P = Bytes> {
    pub orig_w: u32,
    pub orig_h: u32,
    pub color: ColorFormat,
    pub pixels: P,
}

pub struct PreparedRequest {
    pub model: Arc<ModelSlot>,
    pub params: DecodeParams,
    pub items: Vec<PreparedItem>,
    pub input_size: InputSize,
    /// Decode-budget reservations backing decoded pixel buffers in `items`. Declared after
    /// `items` so pixels are freed before their reservations are released on drop.
    _decode_permits: Vec<BudgetPermit>,
}

/// Effective input size for a request: explicit `input_size` validated against the model
/// declaration, or the model default size when unset.
fn request_input_size(input: &InputSpec, req: &pb::InferRequest) -> CResult<InputSize> {
    match &req.input_size {
        Some(sz) => validate_input_size(input, sz.width, sz.height),
        None => Ok(input.default_size()),
    }
}

/// Validate request-level fields (after the registration snapshot has been bound) in the order
/// required by §3.1: sha256 -> items count -> params -> input_size -> request_id length.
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
            return Err(CErr::path(
                Code::Sha256Mismatch,
                "sha256",
                "sha256 does not match registered model",
            ));
        }
    }
    if req.items.is_empty() || req.items.len() > MAX_ITEMS {
        return Err(CErr::bad_path("items", "items must contain 1..64 entries"));
    }
    let req_params = decode::validate_infer_params(slot.manifest.task, &req.params)?;
    let _ = request_input_size(&slot.manifest.profile_data.input, req)?;
    if check_request_id_len && request_id.len() > MAX_REQUEST_ID_BYTES {
        return Err(CErr::bad_path("request_id", "request_id exceeds 256 bytes"));
    }
    Ok(DecodeParams::from_effective(&slot.manifest.inference_params, &req_params))
}

/// Validate request-level fields and resolve the current registration (legacy entry point; new
/// code binds a snapshot with [`super::bind_model`] at request receipt and calls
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
        None => {
            return Err(CErr::path(
                Code::ModelNotLoaded,
                "model_id",
                format!("model `{}` is not loaded", req.model_id),
            ));
        }
    };
    if let ModelState::Error { message, .. } = &slot.state() {
        return Err(CErr::path(
            Code::ModelFailed,
            "model_id",
            format!("model `{}` failed: {message}", slot.model_id),
        ));
    }
    let params = validate_bound_request(&slot, req, request_id, check_request_id_len)?;
    Ok((slot, params))
}

/// The mapping stays alive independently of the registry guard. Copy only while leased.
pub(super) struct ShmRead {
    pub(super) idx: usize,
    mapped: Arc<MappedPool>,
    start: Option<usize>,
    len: usize,
}

impl ShmRead {
    pub(super) fn read(&self) -> Result<Vec<u8>, ReadError> {
        let start = self.start.ok_or(ReadError::OutOfRange)?;
        let mut data = Vec::new();
        self.mapped.read_into_detailed(start, self.len, &mut data)?;
        Ok(data)
    }
}

/// Guard holding shm slot occupancy until terminal response or Submit snapshot completion.
pub struct ShmLease {
    engine: Arc<Engine>,
    /// Reuse the validated references as release records, grouped by session.
    slots: Vec<(usize, pb::ShmSlot)>,
}

impl ShmLease {
    pub fn empty(engine: Arc<Engine>) -> Self {
        Self { engine, slots: Vec::new() }
    }

    /// Called once under the same lock as validation. The caller owns the lease outside
    /// the guard's scope so unwinding always unlocks the registry before Drop re-locks it.
    pub(super) fn commit_validated(
        &mut self,
        reg: &mut ShmRegistry,
        mut slots: Vec<(usize, pb::ShmSlot)>,
    ) -> Result<Vec<ShmRead>, ReadError> {
        let mut reads = crate::alloc::with_capacity(slots.len()).map_err(|_| ReadError::OutOfMemory)?;
        for (idx, s) in &slots {
            let pool = &reg.sessions[&s.session_id].pools[&s.pool_name];
            // Report offset overflow in read order, after seq commit, like a short read.
            let start = u64::from(s.slot_index)
                .checked_mul(pool.slot_size)
                .and_then(|v| usize::try_from(v).ok());
            reads.push(ShmRead {
                idx: *idx,
                mapped: pool.mapped.clone(),
                start,
                len: s.data_size as usize,
            });
        }

        // Only the release records change order. No allocation or fallible work after this point.
        slots.sort_unstable_by(|a, b| a.1.session_id.cmp(&b.1.session_id));
        self.slots = slots;
        for group in self.slots.chunk_by(|a, b| a.1.session_id == b.1.session_id) {
            let sess = reg.sessions.get_mut(&group[0].1.session_id).expect("validated session");
            sess.in_use.fetch_add(1, Ordering::SeqCst);
            for (_, s) in group {
                let pool = sess.pools.get_mut(&s.pool_name).expect("validated pool");
                let si = s.slot_index as usize;
                pool.committed[si] = s.seq;
                pool.occupied[si] = true;
            }
        }
        Ok(reads)
    }
}

impl Drop for ShmLease {
    fn drop(&mut self) {
        if self.slots.is_empty() {
            return;
        }
        let mut reg = lock(&self.engine.shm);
        super::release_occupancy(&mut reg, &self.slots);
        reg.expire();
    }
}

pub(crate) fn release_occupancy(reg: &mut ShmRegistry, slots: &[(usize, pb::ShmSlot)]) {
    for group in slots.chunk_by(|a, b| a.1.session_id == b.1.session_id) {
        if let Some(sess) = reg.sessions.get_mut(&group[0].1.session_id) {
            for (_, s) in group {
                if let Some(p) = sess.pools.get_mut(&s.pool_name) {
                    if let Some(occ) = p.occupied.get_mut(s.slot_index as usize) {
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

/// Borrow inline pixels until whole-request validation passes, then share compact
/// buffers with the queued request or copy just the active bytes of padded rows.
enum ItemData<'a> {
    Pixels { frame: pb::Frame, pixels: &'a Bytes },
    Shm { data_size: u64, frame: pb::Frame },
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
pub(crate) fn add_running_totals(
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
    let input_size = request_input_size(&slot.manifest.profile_data.input, req)?;

    // Cheap structural pre-scan of encoded payloads. Pixel decoding happens in parallel
    // windows during the ordered validation pass below, so the first failing item index and
    // check precedence match serial order and at most `workers` images are decoded ahead.
    // Left empty (no allocation) for requests without encoded payloads; capacity is reserved
    // fallibly only once the first encoded item appears.
    let mut encoded_jobs: Vec<EncodedJob<'_>> = Vec::new();
    let mut encoded_jobs_reserved = false;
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
        if !encoded_jobs_reserved {
            encoded_jobs
                .try_reserve_exact(req.items.len().min(MAX_ITEMS))
                .map_err(|_| CErr::new(Code::EngineUnavailable, "out of memory preparing request payload"))?;
            encoded_jobs_reserved = true;
        }
        encoded_jobs.push(EncodedJob { idx, data: enc.data.as_ref(), declared });
    }
    let mut encoded_decoded: BTreeMap<usize, CResult<imaging::DecodedImage>> = BTreeMap::new();
    let mut decoded_ok: BTreeMap<usize, imaging::DecodedImage> = BTreeMap::new();
    let mut next_encoded_job = 0usize;

    let mut checked: Vec<CheckedItem<'_>> = Vec::with_capacity(req.items.len());
    let mut shm_refs: Vec<(usize, pb::ShmSlot)> = Vec::new();
    // Borrowed keys avoid cloning shm session/pool names per item; `req` outlives this pass.
    let mut seen_identity: BTreeSet<(&str, &str, u32)> = BTreeSet::new();
    let mut seen_physical: BTreeSet<(&str, u32)> = BTreeSet::new();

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
                checked.push(CheckedItem {
                    orig_w: w,
                    orig_h: h,
                    color: cf,
                    data: ItemData::Pixels { frame, pixels: pix },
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
                validate_raw_pixels(w, h, cf, frame.stride, bytes, idx_u32)?;
                check_color_compat(cf, target_color, idx_u32)?;
                if !same_machine {
                    return Err(CErr::input_item(idx_u32, "shm payload requires a same-machine connection"));
                }
                // Step 5: shm slot static validation (item order; first occurrence valid).
                {
                    let mut reg = lock(&engine.shm);
                    reg.expire();
                    check_shm_static(&reg, slot_ref, idx_u32)?;
                }
                let identity = (slot_ref.session_id.as_str(), slot_ref.pool_name.as_str(), slot_ref.slot_index);
                if !seen_identity.insert(identity) {
                    return Err(CErr::input_item(idx_u32, "duplicate shm slot reference"));
                }
                if !seen_physical.insert((slot_ref.pool_name.as_str(), slot_ref.slot_index)) {
                    return Err(CErr::input_item(idx_u32, "duplicate physical shm slot reference"));
                }
                shm_refs.push((idx, slot_ref.clone()));
                checked.push(CheckedItem {
                    orig_w: w,
                    orig_h: h,
                    color: cf,
                    data: ItemData::Shm { data_size: bytes, frame },
                });
            }
            pb::pixel_payload::Storage::Encoded(_) => {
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
                // Item-level arithmetic overflow check keeps its validation-pass precedence;
                // the resulting byte count is only summed in the whole-request pass below.
                let _decoded_bytes = (decoded.width as u64)
                    .checked_mul(decoded.height as u64)
                    .and_then(|v| v.checked_mul(decoded.color.channels() as u64))
                    .ok_or_else(|| CErr::input_item(idx_u32, "arithmetic overflow"))?;
                check_color_compat(decoded.color, target_color, idx_u32)?;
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
            ItemData::Shm { data_size, .. } => {
                let n = *data_size;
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
    let mut decode_permits = Vec::with_capacity(decoded_ok.len());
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
        let first_idx = shm_refs[0].0;
        let reads = lease.commit_validated(&mut reg, shm_refs)
            .map_err(|e| shm_read_error(first_idx as u32, e))?;
        drop(reg);

        // Keep read failures ahead of row compaction errors. Committed seq survives either.
        let mut data_by_idx = crate::alloc::with_capacity(reads.len()).map_err(|_| payload_oom(first_idx))?;
        for read in reads {
            let data = read.read().map_err(|e| shm_read_error(read.idx as u32, e))?;
            data_by_idx.push((read.idx, data));
        }
        let mut shm_iter = data_by_idx.into_iter();
        for (idx, c) in checked.into_iter().enumerate() {
            match c.data {
                ItemData::Pixels { frame, pixels } => {
                    let compact = try_compact_pixel_bytes(pixels, c.orig_w, c.orig_h, c.color, frame.stride)
                        .map_err(|_| payload_oom(idx))?;
                    out_items.push(PreparedItem {
                        orig_w: c.orig_w,
                        orig_h: c.orig_h,
                        color: c.color,
                        pixels: compact,
                    });
                }
                ItemData::Encoded { idx } => {
                    let Some(d) = decoded_ok.remove(&idx) else {
                        return Err(CErr::input_item(idx as u32, "decoded item missing"));
                    };
                    decode_permits.push(d.permit);
                    out_items.push(PreparedItem {
                        orig_w: c.orig_w,
                        orig_h: c.orig_h,
                        color: c.color,
                        pixels: d.pixels.into(),
                    });
                }
                ItemData::Shm { data_size: _, frame } => {
                    let Some((_, raw)) = shm_iter.next() else {
                        return Err(CErr::input_item(idx as u32, "shm data missing"));
                    };
                    let compact = try_compact_rows_into_owned(raw, c.orig_w, c.orig_h, c.color, frame.stride)
                        .map_err(|_| payload_oom(idx))?;
                    out_items.push(PreparedItem {
                        orig_w: c.orig_w,
                        orig_h: c.orig_h,
                        color: c.color,
                        pixels: compact.into(),
                    });
                }
            }
        }
    } else {
        for (idx, c) in checked.into_iter().enumerate() {
            match c.data {
                ItemData::Pixels { frame, pixels } => {
                    let compact = try_compact_pixel_bytes(pixels, c.orig_w, c.orig_h, c.color, frame.stride)
                        .map_err(|_| payload_oom(idx))?;
                    out_items.push(PreparedItem {
                        orig_w: c.orig_w,
                        orig_h: c.orig_h,
                        color: c.color,
                        pixels: compact,
                    });
                }
                ItemData::Encoded { idx } => {
                    let Some(d) = decoded_ok.remove(&idx) else {
                        return Err(CErr::input_item(idx as u32, "decoded item missing"));
                    };
                    decode_permits.push(d.permit);
                    out_items.push(PreparedItem {
                        orig_w: c.orig_w,
                        orig_h: c.orig_h,
                        color: c.color,
                        pixels: d.pixels.into(),
                    });
                }
                ItemData::Shm { .. } => unreachable!("shm refs collected"),
            }
        }
    }
    Ok((
        PreparedRequest {
            model: slot.clone(),
            params,
            items: out_items,
            input_size,
            _decode_permits: decode_permits,
        },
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
    let spawned = n.div_ceil(chunk_len).saturating_sub(1);
    let mut slots: Vec<Option<(usize, CResult<imaging::DecodedImage>)>> = (0..n).map(|_| None).collect();
    let mut panic_payload = None;
    let (first, mut rest) = slots.split_at_mut(chunk_len);
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(spawned);
        let mut start = chunk_len;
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
        // The caller runs the first chunk inline so a panic there propagates immediately.
        for (k, job) in window[..chunk_len].iter().enumerate() {
            first[k] = Some((job.idx, decode_encoded_item(job.data, job.declared, job.idx as u32)));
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
pub(crate) fn decode_encoded_item(
    data: &[u8],
    declared: Option<ImgFormat>,
    idx_u32: u32,
) -> CResult<imaging::DecodedImage> {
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
pub(crate) fn shm_read_error(idx: u32, e: ReadError) -> CErr {
    match e {
        ReadError::OutOfMemory => {
            CErr::new(Code::EngineUnavailable, "out of memory reading shm slot data").with_item(idx)
        }
        ReadError::OutOfRange | ReadError::Io => CErr::input_item(idx, "slot data out of mapped range"),
    }
}

pub(crate) fn check_shm_static(reg: &ShmRegistry, s: &pb::ShmSlot, idx: u32) -> CResult<()> {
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

pub(crate) fn validate_frame(frame: &pb::Frame, idx: u32) -> CResult<(u32, u32, ColorFormat)> {
    if frame.width == 0 || frame.width > 65536 || frame.height == 0 || frame.height > 65536 {
        return Err(CErr::input_item(idx, "frame dimensions must be in 1..65536"));
    }
    let cf = color_from_proto(frame.color_format)
        .ok_or_else(|| CErr::input_item(idx, "frame.color_format is invalid"))?;
    Ok((frame.width, frame.height, cf))
}

pub(crate) fn validate_raw_pixels(w: u32, h: u32, cf: ColorFormat, stride: u32, bytes: u64, idx: u32) -> CResult<()> {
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

pub(crate) fn try_compact_rows_into_owned(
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

/// Share validated compact pixels with the request, including owned Submit snapshots.
fn try_compact_pixel_bytes(
    pixels: &Bytes,
    w: u32,
    h: u32,
    cf: ColorFormat,
    stride: u32,
) -> Result<Bytes, ()> {
    let row_bytes = (w as usize).checked_mul(cf.channels()).ok_or(())?;
    let needed = row_bytes.checked_mul(h as usize).ok_or(())?;
    if stride == 0 || stride as usize == row_bytes {
        return Ok(pixels.slice(..needed));
    }
    let mut out = crate::alloc::with_capacity::<u8>(needed).map_err(|_| ())?;
    // validate_raw_pixels guarantees exactly h rows; only the last may omit padding.
    for row in pixels.chunks(stride as usize) {
        out.extend_from_slice(&row[..row_bytes]);
    }
    Ok(out.into())
}

pub(crate) fn payload_oom(idx: usize) -> CErr {
    CErr::new(Code::EngineUnavailable, "out of memory preparing request payload").with_item(idx as u32)
}

pub(crate) fn check_color_compat(src: ColorFormat, dst: ColorFormat, idx: u32) -> CResult<()> {
    use ColorFormat::*;
    match (src, dst) {
        (Rgb, Gray) | (Bgr, Gray) => Err(CErr::input_item(idx, "color reduction to GRAY is not allowed")),
        _ => Ok(()),
    }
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
