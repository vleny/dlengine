//! Engine execution: inference runs, preprocessing and payload snapshots.

use crate::decode::{self, Params as DecodeParams, ShapeBuf};
use crate::cuda_preprocess::{CudaImage, CudaPreprocessParams};
use crate::geom;
use crate::manifest::{ColorFormat, InputSize, Precision, Task};
use crate::err::{CErr, CResult, Code};
use crate::pb;
use bytes::Bytes;
use ort::value::{DynValue, Tensor};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::Instant;
use super::scheduler::{DetachedReplica, RunElem, acquire_device_budget};
use super::{
    CancelToken, Engine, MAX_RESPONSE_BYTES,
    MAX_TOTAL_PAYLOAD_BYTES, ModelBinding, ModelSlot,
    PreparedItem, PreparedRequest, ReplicaGuard,
    STAGE_INFER, STAGE_PANIC_LOGGED, STAGE_POSTPROCESS,
    STAGE_PREPROCESS, ShmLease, SlotLease,
    bind_model, check_shm_static, check_wait_abort,
    lock, log_panic, log_request_panic,
    panic_payload_message, prepare_bound,
    reset_panic_log_marker, shm_read_error, stage_guard,
    stage_name, validate_bound_request, with_scratch,
};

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
    execute_validated_with(engine, &slot, params, req, request_id, same_machine, cancel, deadline, start)
}

/// Execute a request whose request-level validation has already produced `params`, skipping the
/// duplicate validation done by [`execute_bound`].
#[allow(clippy::too_many_arguments)]
pub fn execute_validated_bound(
    engine: &Arc<Engine>,
    lease: &SlotLease,
    params: DecodeParams,
    req: &pb::InferRequest,
    request_id: &str,
    same_machine: bool,
    cancel: Option<&CancelToken>,
    deadline: Option<Instant>,
    start: Instant,
) -> CResult<(pb::InferResult, ShmLease)> {
    reset_panic_log_marker();
    let slot = lease.slot().clone();
    check_wait_abort(engine, cancel, deadline)?;
    execute_validated_with(engine, &slot, params, req, request_id, same_machine, cancel, deadline, start)
}

#[allow(clippy::too_many_arguments)]
fn execute_validated_with(
    engine: &Arc<Engine>,
    slot: &Arc<ModelSlot>,
    params: DecodeParams,
    req: &pb::InferRequest,
    request_id: &str,
    same_machine: bool,
    cancel: Option<&CancelToken>,
    deadline: Option<Instant>,
    start: Instant,
) -> CResult<(pb::InferResult, ShmLease)> {
    let (prepared, shm_lease) = prepare_bound(engine, slot, params, req, request_id, same_machine)?;
    let result = engine.execute_prepared_queued(slot, prepared, request_id, cancel, deadline, start)?;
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
                    Err(CErr::new(Code::EngineUnavailable, "inference panicked").mark_panic_logged())
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_inference(
    slot: &Arc<ModelSlot>,
    guard: ReplicaGuard,
    engine: &Engine,
    prepared: &PreparedRequest,
    request_id: &str,
    cancel: Option<&CancelToken>,
    deadline: Option<Instant>,
) -> CResult<pb::InferResult> {
    match slot.precision {
        Precision::Float32 => run_inference_prec::<f32>(slot, guard, engine, prepared, request_id, cancel, deadline),
        Precision::Float16 => {
            run_inference_prec::<half::f16>(slot, guard, engine, prepared, request_id, cancel, deadline)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_inference_prec<T: RunElem>(
    slot: &Arc<ModelSlot>,
    guard: ReplicaGuard,
    engine: &Engine,
    prepared: &PreparedRequest,
    request_id: &str,
    cancel: Option<&CancelToken>,
    deadline: Option<Instant>,
) -> CResult<pb::InferResult> {
    match run_inference_prec_cuda::<T>(slot, guard, engine, prepared, request_id, cancel, deadline) {
        CudaAttempt::Done(res) => res,
        CudaAttempt::Fallback(guard) => {
            run_inference_prec_cpu::<T>(slot, guard, engine, prepared, request_id, cancel, deadline)
        }
    }
}

/// Outcome of the GPU preprocessing attempt. `Fallback` returns the still-held replica guard
/// so the caller can run the unchanged CPU path for this request (used when validation should
/// be reported by the CPU path, when device scratch would exceed its cap, or when CUDA
/// preprocessing failed at runtime and logged a visible fallback warning).
enum CudaAttempt {
    Done(CResult<pb::InferResult>),
    Fallback(ReplicaGuard),
}

/// Upload `items`' raw pixels and run the fused CUDA preprocessing kernels into a freshly
/// allocated ORT-owned CUDA input tensor of shape `[items.len(), 3, target_h, target_w]`.
/// Returns `None` when the CPU path must be used.
fn cuda_preprocess_items<T: RunElem, P: AsRef<[u8]>>(
    guard: &ReplicaGuard,
    items: &[PreparedItem<P>],
    target_w: u32,
    target_h: u32,
    dst_color: ColorFormat,
    task: Task,
) -> Option<Tensor<T>> {
    let images: Vec<CudaImage<'_>> = items
        .iter()
        .map(|item| CudaImage {
            width: item.orig_w,
            height: item.orig_h,
            color: item.color,
            pixels: item.pixels.as_ref(),
        })
        .collect();
    let params = CudaPreprocessParams { target_w, target_h, dst_color, task, f16: T::SIZE == 2 };
    let shape = [items.len(), 3, target_h as usize, target_w as usize];
    let dest_bytes = shape.iter().try_fold(T::SIZE, |acc, &d| acc.checked_mul(d))?;
    let backend = guard.backend()?;
    let mut backend = lock(backend);
    let mut tensor = backend.cuda_input_tensor::<T>(&shape).ok()?;
    let dest = tensor.data_ptr_mut();
    if dest.is_null() {
        return None;
    }
    backend.cuda_preprocess(dest, dest_bytes, &images, &params).then_some(tensor)
}

/// GPU preprocessing fast path of [`run_inference_prec`]: the same task/batch branch selection
/// as the CPU path, but preprocessing writes into the device input tensor and inference binds
/// it through ORT `IoBinding` on the shared compute stream. Any preprocessing fallback returns
/// the guard and discards every partial result so the CPU path can run the request from scratch.
#[allow(clippy::too_many_arguments)]
fn run_inference_prec_cuda<T: RunElem>(
    slot: &Arc<ModelSlot>,
    guard: ReplicaGuard,
    engine: &Engine,
    prepared: &PreparedRequest,
    request_id: &str,
    cancel: Option<&CancelToken>,
    deadline: Option<Instant>,
) -> CudaAttempt {
    if !guard.backend().is_some_and(|b| lock(b).has_cuda_preprocess()) {
        return CudaAttempt::Fallback(guard);
    }
    let start = Instant::now();
    let manifest = &slot.manifest;
    let pd = &manifest.profile_data;
    let task = manifest.task;
    let target_w = prepared.input_size.width;
    let target_h = prepared.input_size.height;
    let dst_color = pd.input.color_format;

    let n_items = prepared.items.len();
    let per_item_elems = 3usize
        .checked_mul(target_h as usize)
        .and_then(|v| v.checked_mul(target_w as usize));
    let batch_fits = per_item_elems
        .and_then(|p| p.checked_mul(n_items))
        .and_then(|n| n.checked_mul(T::SIZE))
        .is_some_and(|bytes| (bytes as u64) <= MAX_TOTAL_PAYLOAD_BYTES);
    let batchable = slot.graph.batchable && n_items > 1 && batch_fits;

    let mut preprocess_ns: u64 = 0;
    let mut infer_ns: u64 = 0;
    let mut postprocess_ns: u64 = 0;
    let workers = preprocess_workers(n_items);
    if n_items == 1 {
        let too_large = || CErr::new(Code::UnsupportedInputSize, "profile input tensor exceeds 512 MiB");
        let per = match per_item_elems {
            Some(p) => p,
            None => return CudaAttempt::Done(Err(too_large())),
        };
        if per
            .checked_mul(T::SIZE)
            .filter(|&bytes| bytes as u64 <= MAX_TOTAL_PAYLOAD_BYTES)
            .is_none()
        {
            return CudaAttempt::Done(Err(too_large()));
        }
        if guard.replica().is_none() {
            return CudaAttempt::Done(Err(CErr::new(Code::EngineUnavailable, "replica guard holds no replica")));
        }
        let permit = match acquire_device_budget::<T>(per, engine, cancel, deadline) {
            Ok(p) => p,
            Err(e) => return CudaAttempt::Done(Err(e)),
        };
        let t0 = Instant::now();
        let Some(tensor) = cuda_preprocess_items::<T, _>(
            &guard,
            &prepared.items[..1],
            target_w,
            target_h,
            dst_color,
            task,
        ) else {
            return CudaAttempt::Fallback(guard);
        };
        preprocess_ns = preprocess_ns.saturating_add(t0.elapsed().as_nanos() as u64);
        let t0 = Instant::now();
        let outs = match cuda_run_session::<T>(&guard, slot, request_id, &tensor) {
            CudaRunAttempt::Outputs(outs) => outs,
            CudaRunAttempt::Fallback => return CudaAttempt::Fallback(guard),
            CudaRunAttempt::Error(e) => return CudaAttempt::Done(Err(e)),
        };
        infer_ns = infer_ns.saturating_add(t0.elapsed().as_nanos() as u64);
        // The device input tensor and its inference-budget permit are no longer needed once the
        // run has produced host-side outputs; release them before postprocessing like the CPU path.
        drop(tensor);
        drop(permit);
        let output = RunOutput::attach(guard, outs);
        let t0 = Instant::now();
        let decoded = match stage_guard(&slot.model_id, request_id, STAGE_POSTPROCESS, || {
            let mapped = map_outputs_prec::<T>(slot, &output.outs)?;
            decode_items(slot, &prepared.params, mapped.as_slice(), &prepared.items, prepared.input_size, workers)
        }) {
            Ok(v) => v,
            Err(e) => return CudaAttempt::Done(Err(e)),
        };
        postprocess_ns = postprocess_ns.saturating_add(t0.elapsed().as_nanos() as u64);
        CudaAttempt::Done(finish_inference(
            request_id,
            decoded,
            start,
            preprocess_ns,
            infer_ns,
            postprocess_ns,
        ))
    } else if batchable {
        let Some(per) = per_item_elems else {
            return CudaAttempt::Done(Err(CErr::new(
                Code::UnsupportedInputSize,
                "inference tensor size overflow",
            )));
        };
        if guard.replica().is_none() {
            return CudaAttempt::Done(Err(CErr::new(Code::EngineUnavailable, "replica guard holds no replica")));
        }
        let permit = match acquire_device_budget::<T>(per * n_items, engine, cancel, deadline) {
            Ok(p) => p,
            Err(e) => return CudaAttempt::Done(Err(e)),
        };
        let t0 = Instant::now();
        let ready = stage_guard(&slot.model_id, request_id, STAGE_PREPROCESS, || {
            cuda_preprocess_items::<T, _>(&guard, &prepared.items, target_w, target_h, dst_color, task)
        });
        preprocess_ns = preprocess_ns.saturating_add(t0.elapsed().as_nanos() as u64);
        let Some(tensor) = ready else {
            return CudaAttempt::Fallback(guard);
        };
        let t0 = Instant::now();
        let outs = match cuda_run_session::<T>(&guard, slot, request_id, &tensor) {
            CudaRunAttempt::Outputs(outs) => outs,
            CudaRunAttempt::Fallback => return CudaAttempt::Fallback(guard),
            CudaRunAttempt::Error(e) => return CudaAttempt::Done(Err(e)),
        };
        infer_ns = infer_ns.saturating_add(t0.elapsed().as_nanos() as u64);
        // The device input tensor and its inference-budget permit are no longer needed once the
        // run has produced host-side outputs; release them before postprocessing like the CPU path.
        drop(tensor);
        drop(permit);
        let output = RunOutput::attach(guard, outs);
        let mapped = match map_outputs_prec::<T>(slot, &output.outs) {
            Ok(m) => m,
            Err(e) => return CudaAttempt::Done(Err(e)),
        };
        let t0 = Instant::now();
        let decoded = match stage_guard(&slot.model_id, request_id, STAGE_POSTPROCESS, || {
            decode_items(slot, &prepared.params, mapped.as_slice(), &prepared.items, prepared.input_size, workers)
        }) {
            Ok(v) => v,
            Err(e) => return CudaAttempt::Done(Err(e)),
        };
        postprocess_ns = postprocess_ns.saturating_add(t0.elapsed().as_nanos() as u64);
        CudaAttempt::Done(finish_inference(
            request_id,
            decoded,
            start,
            preprocess_ns,
            infer_ns,
            postprocess_ns,
        ))
    } else if batch_fits && n_items > 1 && workers > 1 {
        let Some(per) = per_item_elems else {
            return CudaAttempt::Done(Err(CErr::new(
                Code::UnsupportedInputSize,
                "inference tensor size overflow",
            )));
        };
        if guard.replica().is_none() {
            return CudaAttempt::Done(Err(CErr::new(Code::EngineUnavailable, "replica guard holds no replica")));
        }
        let _permit = match acquire_device_budget::<T>(per * n_items, engine, cancel, deadline) {
            Ok(p) => p,
            Err(e) => return CudaAttempt::Done(Err(e)),
        };
        let mut results = Vec::with_capacity(n_items);
        let mut pending: Vec<(usize, RawSessionOutputs)> = Vec::with_capacity(workers);
        let mut err: Option<CErr> = None;
        for i in 0..n_items {
            let t0 = Instant::now();
            let tensor = match stage_guard(&slot.model_id, request_id, STAGE_PREPROCESS, || {
                cuda_preprocess_items::<T, _>(
                    &guard,
                    std::slice::from_ref(&prepared.items[i]),
                    target_w,
                    target_h,
                    dst_color,
                    task,
                )
            }) {
                Some(tensor) => tensor,
                None => return CudaAttempt::Fallback(guard),
            };
            preprocess_ns = preprocess_ns.saturating_add(t0.elapsed().as_nanos() as u64);
            let t0 = Instant::now();
            let outs = match cuda_run_session::<T>(&guard, slot, request_id, &tensor) {
                CudaRunAttempt::Outputs(outs) => outs,
                CudaRunAttempt::Fallback => return CudaAttempt::Fallback(guard),
                CudaRunAttempt::Error(e) => {
                    err = Some(e);
                    break;
                }
            };
            infer_ns = infer_ns.saturating_add(t0.elapsed().as_nanos() as u64);
            drop(tensor);
            pending.push((i, outs));
            if pending.len() == workers {
                let t0 = Instant::now();
                if let Err(e) = stage_guard(&slot.model_id, request_id, STAGE_POSTPROCESS, || {
                    decode_window_into(
                        slot,
                        &prepared.params,
                        &prepared.items,
                        prepared.input_size,
                        &pending,
                        workers,
                        &mut results,
                    )
                }) {
                    return CudaAttempt::Done(Err(e));
                }
                postprocess_ns = postprocess_ns.saturating_add(t0.elapsed().as_nanos() as u64);
                pending.clear();
            }
        }
        if !pending.is_empty() {
            let t0 = Instant::now();
            if let Err(e) = stage_guard(&slot.model_id, request_id, STAGE_POSTPROCESS, || {
                decode_window_into(
                    slot,
                    &prepared.params,
                    &prepared.items,
                    prepared.input_size,
                    &pending,
                    workers,
                    &mut results,
                )
            }) {
                return CudaAttempt::Done(Err(e));
            }
            postprocess_ns = postprocess_ns.saturating_add(t0.elapsed().as_nanos() as u64);
        }
        if let Some(e) = err {
            return CudaAttempt::Done(Err(e));
        }
        CudaAttempt::Done(finish_inference(
            request_id,
            results,
            start,
            preprocess_ns,
            infer_ns,
            postprocess_ns,
        ))
    } else {
        let too_large = || CErr::new(Code::UnsupportedInputSize, "profile input tensor exceeds 512 MiB");
        let per = match per_item_elems {
            Some(p) => p,
            None => return CudaAttempt::Done(Err(too_large())),
        };
        let per_bytes = match per
            .checked_mul(T::SIZE)
            .filter(|&bytes| bytes as u64 <= MAX_TOTAL_PAYLOAD_BYTES)
        {
            Some(v) => v,
            None => return CudaAttempt::Done(Err(too_large())),
        };
        if guard.replica().is_none() {
            return CudaAttempt::Done(Err(CErr::new(Code::EngineUnavailable, "replica guard holds no replica")));
        }
        let window = if slot.graph.batchable && !batch_fits {
            let limit = match crate::alloc::inference_budget().max() {
                0 => MAX_TOTAL_PAYLOAD_BYTES as usize,
                max => max.min(MAX_TOTAL_PAYLOAD_BYTES as usize),
            };
            (limit / per_bytes).clamp(1, n_items)
        } else {
            1
        };
        let _permit = match acquire_device_budget::<T>(per * window, engine, cancel, deadline) {
            Ok(p) => p,
            Err(e) => return CudaAttempt::Done(Err(e)),
        };
        let mut results = Vec::with_capacity(n_items);
        if window > 1 {
            for items in prepared.items.chunks(window) {
                let t0 = Instant::now();
                let ready = stage_guard(&slot.model_id, request_id, STAGE_PREPROCESS, || {
                    cuda_preprocess_items::<T, _>(&guard, items, target_w, target_h, dst_color, task)
                });
                preprocess_ns = preprocess_ns.saturating_add(t0.elapsed().as_nanos() as u64);
                let Some(tensor) = ready else {
                    return CudaAttempt::Fallback(guard);
                };
                let t0 = Instant::now();
                let outs = match cuda_run_session::<T>(&guard, slot, request_id, &tensor) {
                    CudaRunAttempt::Outputs(outs) => outs,
                    CudaRunAttempt::Fallback => return CudaAttempt::Fallback(guard),
                    CudaRunAttempt::Error(e) => return CudaAttempt::Done(Err(e)),
                };
                infer_ns = infer_ns.saturating_add(t0.elapsed().as_nanos() as u64);
                drop(tensor);
                let mapped = match map_outputs_prec::<T>(slot, &outs) {
                    Ok(m) => m,
                    Err(e) => return CudaAttempt::Done(Err(e)),
                };
                let t0 = Instant::now();
                let decoded = match stage_guard(&slot.model_id, request_id, STAGE_POSTPROCESS, || {
                    decode_items(slot, &prepared.params, mapped.as_slice(), items, prepared.input_size, workers)
                }) {
                    Ok(v) => v,
                    Err(e) => return CudaAttempt::Done(Err(e)),
                };
                postprocess_ns = postprocess_ns.saturating_add(t0.elapsed().as_nanos() as u64);
                results.extend(decoded);
            }
            return CudaAttempt::Done(finish_inference(
                request_id,
                results,
                start,
                preprocess_ns,
                infer_ns,
                postprocess_ns,
            ));
        }
        let mut pending: Vec<(usize, RawSessionOutputs)> = Vec::with_capacity(workers);
        for i in results.len()..n_items {
            let item = &prepared.items[i];
            let t0 = Instant::now();
            let tensor = match stage_guard(&slot.model_id, request_id, STAGE_PREPROCESS, || {
                cuda_preprocess_items::<T, _>(
                    &guard,
                    std::slice::from_ref(item),
                    target_w,
                    target_h,
                    dst_color,
                    task,
                )
            }) {
                Some(tensor) => tensor,
                None => return CudaAttempt::Fallback(guard),
            };
            preprocess_ns = preprocess_ns.saturating_add(t0.elapsed().as_nanos() as u64);
            let t0 = Instant::now();
            let outs = match cuda_run_session::<T>(&guard, slot, request_id, &tensor) {
                CudaRunAttempt::Outputs(outs) => outs,
                CudaRunAttempt::Fallback => return CudaAttempt::Fallback(guard),
                CudaRunAttempt::Error(e) => return CudaAttempt::Done(Err(e)),
            };
            infer_ns = infer_ns.saturating_add(t0.elapsed().as_nanos() as u64);
            drop(tensor);
            pending.push((i, outs));
            if pending.len() == workers {
                let t0 = Instant::now();
                if let Err(e) = stage_guard(&slot.model_id, request_id, STAGE_POSTPROCESS, || {
                    decode_window_into(
                        slot,
                        &prepared.params,
                        &prepared.items,
                        prepared.input_size,
                        &pending,
                        workers,
                        &mut results,
                    )
                }) {
                    return CudaAttempt::Done(Err(e));
                }
                postprocess_ns = postprocess_ns.saturating_add(t0.elapsed().as_nanos() as u64);
                pending.clear();
            }
        }
        if !pending.is_empty() {
            let t0 = Instant::now();
            if let Err(e) = stage_guard(&slot.model_id, request_id, STAGE_POSTPROCESS, || {
                decode_window_into(
                    slot,
                    &prepared.params,
                    &prepared.items,
                    prepared.input_size,
                    &pending,
                    workers,
                    &mut results,
                )
            }) {
                return CudaAttempt::Done(Err(e));
            }
            postprocess_ns = postprocess_ns.saturating_add(t0.elapsed().as_nanos() as u64);
        }
        CudaAttempt::Done(finish_inference(
            request_id,
            results,
            start,
            preprocess_ns,
            infer_ns,
            postprocess_ns,
        ))
    }
}

#[allow(clippy::too_many_arguments)]
fn run_inference_prec_cpu<T: RunElem>(
    slot: &Arc<ModelSlot>,
    guard: ReplicaGuard,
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
    let target_w = prepared.input_size.width;
    let target_h = prepared.input_size.height;
    let dst_color = pd.input.color_format;

    let n_items = prepared.items.len();
    let per_item_elems = 3usize
        .checked_mul(target_h as usize)
        .and_then(|v| v.checked_mul(target_w as usize));
    let batch_fits = per_item_elems
        .and_then(|p| p.checked_mul(n_items))
        .and_then(|n| n.checked_mul(T::SIZE))
        .is_some_and(|bytes| (bytes as u64) <= MAX_TOTAL_PAYLOAD_BYTES);
    let batchable = slot.graph.batchable && n_items > 1 && batch_fits;

    let mut preprocess_ns: u64 = 0;
    let mut infer_ns: u64 = 0;
    let mut postprocess_ns: u64 = 0;
    let workers = preprocess_workers(n_items);
    let results: Vec<pb::ItemResult> = if n_items == 1 {
        let too_large = || CErr::new(Code::UnsupportedInputSize, "profile input tensor exceeds 512 MiB");
        let per = per_item_elems.ok_or_else(too_large)?;
        per.checked_mul(T::SIZE)
            .filter(|&bytes| bytes as u64 <= MAX_TOTAL_PAYLOAD_BYTES)
            .ok_or_else(too_large)?;
        let Some(replica) = guard.replica() else {
            return Err(CErr::new(Code::EngineUnavailable, "replica guard holds no replica"));
        };
        let outs = with_scratch::<T, _>(engine, replica, per, cancel, deadline, |scratch| {
            let item = &prepared.items[0];
            let t0 = Instant::now();
            let img = geom::ImageRef::new(item.orig_w, item.orig_h, item.color, &item.pixels);
            let pre = geom::preprocess_for_profile_into(
                img,
                target_w,
                target_h,
                dst_color,
                task,
                Some((request_id, 0)),
                scratch,
            )
            .map_err(|mut e| {
                if e.code == Code::UnsupportedInputSize {
                    e.item_index = None;
                } else {
                    e.item_index = Some(0);
                }
                e
            });
            preprocess_ns = preprocess_ns.saturating_add(t0.elapsed().as_nanos() as u64);
            pre?;
            let t0 = Instant::now();
            let outs = run_session::<T>(
                &guard,
                slot,
                request_id,
                scratch,
                &[1, 3, target_h as usize, target_w as usize],
            )?;
            infer_ns = infer_ns.saturating_add(t0.elapsed().as_nanos() as u64);
            Ok::<RawSessionOutputs, CErr>(outs)
        })?;
        let output = RunOutput::attach(guard, outs);
        let t0 = Instant::now();
        let decoded = stage_guard(&slot.model_id, request_id, STAGE_POSTPROCESS, || {
            let mapped = map_outputs_prec::<T>(slot, &output.outs)?;
            decode_items(slot, &prepared.params, mapped.as_slice(), &prepared.items, prepared.input_size, workers)
        })?;
        postprocess_ns = postprocess_ns.saturating_add(t0.elapsed().as_nanos() as u64);
        decoded
    } else if batchable {
        let Some(per) = per_item_elems else {
            return Err(CErr::new(Code::UnsupportedInputSize, "inference tensor size overflow"));
        };
        let Some(replica) = guard.replica() else {
            return Err(CErr::new(Code::EngineUnavailable, "replica guard holds no replica"));
        };
        let outs = with_scratch::<T, _>(engine, replica, per * n_items, cancel, deadline, |buf| {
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
            let outs =
                run_session::<T>(&guard, slot, request_id, buf, &[n_items, 3, target_h as usize, target_w as usize])?;
            infer_ns = infer_ns.saturating_add(t0.elapsed().as_nanos() as u64);
            Ok::<RawSessionOutputs, CErr>(outs)
        })?;
        let output = RunOutput::attach(guard, outs);
        let mapped = map_outputs_prec::<T>(slot, &output.outs)?;
        let t0 = Instant::now();
        let decoded = stage_guard(&slot.model_id, request_id, STAGE_POSTPROCESS, || {
            decode_items(slot, &prepared.params, mapped.as_slice(), &prepared.items, prepared.input_size, workers)
        })?;
        postprocess_ns = postprocess_ns.saturating_add(t0.elapsed().as_nanos() as u64);
        decoded
    } else if batch_fits && n_items > 1 && workers > 1 {
        // Not batch-inferable, but all per-item tensors fit the payload budget: preprocess
        // every item in parallel up front, then run single-item inference sequentially and
        // decode each window of outputs in parallel.
        let Some(per) = per_item_elems else {
            return Err(CErr::new(Code::UnsupportedInputSize, "inference tensor size overflow"));
        };
        let Some(replica) = guard.replica() else {
            return Err(CErr::new(Code::EngineUnavailable, "replica guard holds no replica"));
        };
        with_scratch::<T, _>(engine, replica, per * n_items, cancel, deadline, |buf| {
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
                let outs = match run_session::<T>(
                    &guard,
                    slot,
                    request_id,
                    tensor,
                    &[1, 3, target_h as usize, target_w as usize],
                ) {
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
                        decode_window_into(
                            slot,
                            &prepared.params,
                            &prepared.items,
                            prepared.input_size,
                            &pending,
                            workers,
                            &mut results,
                        )
                    })?;
                    postprocess_ns = postprocess_ns.saturating_add(t0.elapsed().as_nanos() as u64);
                    pending.clear();
                }
            }
            if !pending.is_empty() {
                let t0 = Instant::now();
                stage_guard(&slot.model_id, request_id, STAGE_POSTPROCESS, || {
                    decode_window_into(
                        slot,
                        &prepared.params,
                        &prepared.items,
                        prepared.input_size,
                        &pending,
                        workers,
                        &mut results,
                    )
                })?;
                postprocess_ns = postprocess_ns.saturating_add(t0.elapsed().as_nanos() as u64);
            }
            if let Some(e) = err {
                return Err(e);
            }
            Ok::<Vec<pb::ItemResult>, CErr>(results)
        })?
    } else {
        let too_large = || CErr::new(Code::UnsupportedInputSize, "profile input tensor exceeds 512 MiB");
        let per = per_item_elems.ok_or_else(too_large)?;
        let per_bytes = per
            .checked_mul(T::SIZE)
            .filter(|&bytes| bytes as u64 <= MAX_TOTAL_PAYLOAD_BYTES)
            .ok_or_else(too_large)?;
        let Some(replica) = guard.replica() else {
            return Err(CErr::new(Code::EngineUnavailable, "replica guard holds no replica"));
        };
        // Only split oversized dynamic batches. Reserve at least one item so with_scratch
        // still reports the original budget error when even a single tensor cannot fit.
        let window = if slot.graph.batchable && !batch_fits {
            let limit = match crate::alloc::inference_budget().max() {
                0 => MAX_TOTAL_PAYLOAD_BYTES as usize,
                max => max.min(MAX_TOTAL_PAYLOAD_BYTES as usize),
            };
            (limit / per_bytes).clamp(1, n_items)
        } else {
            1
        };
        with_scratch::<T, _>(engine, replica, per * window, cancel, deadline, |scratch| {
            let mut results = Vec::with_capacity(n_items);
            let mut err = None;
            let mut end = n_items;
            if window > 1 {
                for items in prepared.items.chunks(window) {
                    let n = items.len();
                    let buf = &mut scratch[..n * per];
                    let t0 = Instant::now();
                    let pre = stage_guard(&slot.model_id, request_id, STAGE_PREPROCESS, || {
                        preprocess_batch(items, buf, per, target_w, target_h, dst_color, task, request_id)
                    });
                    preprocess_ns = preprocess_ns.saturating_add(t0.elapsed().as_nanos() as u64);
                    if let Err(mut e) = pre {
                        let Some(i) = e.item_index else { return Err(e) };
                        // Check the preceding items in this window on the original serial path:
                        // an earlier Run or decode failure takes precedence over this error.
                        end = results.len() + i as usize;
                        e.item_index = Some(end as u32);
                        err = Some(e);
                        break;
                    }
                    let t0 = Instant::now();
                    let outs =
                        run_session::<T>(&guard, slot, request_id, buf, &[n, 3, target_h as usize, target_w as usize])?;
                    infer_ns = infer_ns.saturating_add(t0.elapsed().as_nanos() as u64);
                    let mapped = map_outputs_prec::<T>(slot, &outs)?;
                    let t0 = Instant::now();
                    let decoded = stage_guard(&slot.model_id, request_id, STAGE_POSTPROCESS, || {
                        decode_items(slot, &prepared.params, mapped.as_slice(), items, prepared.input_size, workers)
                    })?;
                    postprocess_ns = postprocess_ns.saturating_add(t0.elapsed().as_nanos() as u64);
                    results.extend(decoded);
                }
                if err.is_none() {
                    return Ok(results);
                }
            }
            let scratch = &mut scratch[..per];
            let mut pending: Vec<(usize, RawSessionOutputs)> = Vec::with_capacity(workers);
            for i in results.len()..end {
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
                    if e.code == Code::UnsupportedInputSize {
                        e.item_index = None;
                    } else {
                        e.item_index = Some(i as u32);
                    }
                    e
                });
                preprocess_ns = preprocess_ns.saturating_add(t0.elapsed().as_nanos() as u64);
                if let Err(e) = pre {
                    err = Some(e);
                    break;
                }
                let t0 = Instant::now();
                let outs = match run_session::<T>(
                    &guard,
                    slot,
                    request_id,
                    scratch,
                    &[1, 3, target_h as usize, target_w as usize],
                ) {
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
                        decode_window_into(
                            slot,
                            &prepared.params,
                            &prepared.items,
                            prepared.input_size,
                            &pending,
                            workers,
                            &mut results,
                        )
                    })?;
                    postprocess_ns = postprocess_ns.saturating_add(t0.elapsed().as_nanos() as u64);
                    pending.clear();
                }
            }
            if !pending.is_empty() {
                let t0 = Instant::now();
                stage_guard(&slot.model_id, request_id, STAGE_POSTPROCESS, || {
                    decode_window_into(
                        slot,
                        &prepared.params,
                        &prepared.items,
                        prepared.input_size,
                        &pending,
                        workers,
                        &mut results,
                    )
                })?;
                postprocess_ns = postprocess_ns.saturating_add(t0.elapsed().as_nanos() as u64);
            }
            if let Some(e) = err {
                return Err(e);
            }
            Ok::<Vec<pb::ItemResult>, CErr>(results)
        })?
    };
    finish_inference(request_id, results, start, preprocess_ns, infer_ns, postprocess_ns)
}

/// Assemble the terminal `InferResult` with its timing fields and response size guard.
fn finish_inference(
    request_id: &str,
    results: Vec<pb::ItemResult>,
    start: Instant,
    preprocess_ns: u64,
    infer_ns: u64,
    postprocess_ns: u64,
) -> CResult<pb::InferResult> {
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
    let size = response_encoded_len(request_id, &result);
    if size > MAX_RESPONSE_BYTES {
        return Err(CErr::new(Code::ResponseTooLarge, "response exceeds internal size limit"));
    }
    Ok(result)
}

/// Encoded size of a complete `InferResponse` carrying `result` in its success branch,
/// matching protobuf wire encoding (an empty `request_id` is omitted).
pub(crate) fn response_encoded_len(request_id: &str, result: &pb::InferResult) -> usize {
    let rid_len = if request_id.is_empty() {
        0
    } else {
        prost::encoding::key_len(3)
            + prost::encoding::encoded_len_varint(request_id.len() as u64)
            + request_id.len()
    };
    rid_len + prost::encoding::message::encoded_len(1, result)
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
pub(crate) fn preprocess_workers(n_items: usize) -> usize {
    let cfg = worker_config();
    preprocess_worker_count(n_items, cfg.configured, cfg.parallelism)
}

pub(crate) fn preprocess_worker_count(n_items: usize, configured: Option<usize>, parallelism: usize) -> usize {
    let default = parallelism.clamp(1, 4);
    let wanted = configured.unwrap_or(default).max(1);
    wanted.min(n_items.max(1))
}

/// Write one tensor slot, keeping diagnostics relative to the originating request.
pub(super) fn preprocess_item<P: AsRef<[u8]>, T: geom::TensorElem>(
    item: &PreparedItem<P>,
    buf: &mut [T],
    size: InputSize,
    dst_color: ColorFormat,
    task: Task,
    request_id: &str,
    index: usize,
) -> CResult<()> {
    let img = geom::ImageRef::new(item.orig_w, item.orig_h, item.color, item.pixels.as_ref());
    geom::preprocess_for_profile_into(img, size.width, size.height, dst_color, task, Some((request_id, index)), buf)
        .map(|_| ())
        .map_err(|e| {
            if e.code == Code::UnsupportedInputSize {
                e
            } else {
                e.with_item(index as u32)
            }
        })
}

/// Preprocess every item into its contiguous `per`-element slot in `buf`, splitting the items
/// across up to `preprocess_workers(n_items)` threads. The caller runs the first chunk inline;
/// on failure the error of the lowest failing item index is returned, matching serial item order.
#[allow(clippy::too_many_arguments)]
pub(crate) fn preprocess_batch<T: geom::TensorElem, P: AsRef<[u8]> + Sync>(
    items: &[PreparedItem<P>],
    buf: &mut [T],
    per: usize,
    target_w: u32,
    target_h: u32,
    dst_color: ColorFormat,
    task: Task,
    request_id: &str,
) -> CResult<()> {
    let n = items.len();
    let size = InputSize { width: target_w, height: target_h };
    let workers = preprocess_workers(n);
    if workers <= 1 {
        for (i, item) in items.iter().enumerate() {
            preprocess_item(item, &mut buf[i * per..(i + 1) * per], size, dst_color, task, request_id, i)?;
        }
        return Ok(());
    }
    let chunk_len = n.div_ceil(workers);
    let spawned = n.div_ceil(chunk_len).saturating_sub(1);
    let mut errors: Vec<(usize, CErr)> = Vec::new();
    let (first, mut rest) = buf.split_at_mut(chunk_len * per);
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(spawned);
        let mut start = chunk_len;
        while start < n {
            let len = chunk_len.min(n - start);
            let (region, tail) = rest.split_at_mut(len * per);
            rest = tail;
            let items = &items[start..start + len];
            handles.push(scope.spawn(move || -> Result<(), (usize, CErr)> {
                for (k, item) in items.iter().enumerate() {
                    let i = start + k;
                    let dst = &mut region[k * per..(k + 1) * per];
                    preprocess_item(item, dst, size, dst_color, task, request_id, i).map_err(|e| (i, e))?;
                }
                Ok(())
            }));
            start += len;
        }
        for (k, item) in items[..chunk_len].iter().enumerate() {
            let dst = &mut first[k * per..(k + 1) * per];
            if let Err(e) = preprocess_item(item, dst, size, dst_color, task, request_id, k) {
                errors.push((k, e));
                break;
            }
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

pub(crate) fn decode_item(
    slot: &ModelSlot,
    params: &DecodeParams,
    outs: &[decode::OutputRef<'_, '_>],
    batch_index: usize,
    item: &PreparedItem,
    input_size: InputSize,
) -> CResult<pb::ItemResult> {
    let pd = &slot.manifest.profile_data;
    let out = decode::decode_refs(
        slot.manifest.task,
        pd,
        params,
        outs,
        batch_index,
        item.orig_w,
        item.orig_h,
        input_size,
    )?;
    Ok(item_result_from(out, item.orig_w, item.orig_h))
}

pub(crate) fn item_result_from(out: decode::ItemOutput, width: u32, height: u32) -> pb::ItemResult {
    let mut detections = Vec::with_capacity(out.detections.len());
    for d in out.detections {
        detections.push(pb::Detection {
            class_id: d.class_id,
            label: d.label,
            score: d.score,
            bbox: d.bbox.map(|b| pb::BBox { x1: b[0], y1: b[1], x2: b[2], y2: b[3] }),
            mask_rle: d.mask_rle.map(Bytes::from).unwrap_or_default(),
            quad: d.quad.map(|q| pb::Quad {
                x1: q[0],
                y1: q[1],
                x2: q[2],
                y2: q[3],
                x3: q[4],
                y3: q[5],
                x4: q[6],
                y4: q[7],
            }),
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
        width,
        height,
    }
}

/// Run `f` over indices `0..n`, split across up to `workers` threads, storing each result
/// in a preallocated slot. The caller runs the first chunk inline, so a panic there propagates
/// immediately like serial execution; a panic in a spawned worker is re-raised on the caller's
/// thread after all workers have joined.
pub(crate) fn parallel_map_slots<T: Send>(n: usize, workers: usize, f: impl Fn(usize) -> T + Sync) -> Vec<Option<T>> {
    let workers = workers.min(n).max(1);
    let mut slots: Vec<Option<T>> = (0..n).map(|_| None).collect();
    if workers <= 1 {
        for (i, slot) in slots.iter_mut().enumerate() {
            *slot = Some(f(i));
        }
        return slots;
    }
    let chunk_len = n.div_ceil(workers);
    let spawned = n.div_ceil(chunk_len).saturating_sub(1);
    let f = &f;
    let mut panic_payload = None;
    let (first, mut rest) = slots.split_at_mut(chunk_len);
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(spawned);
        let mut start = chunk_len;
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
        for (k, slot) in first.iter_mut().enumerate() {
            *slot = Some(f(k));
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
pub(crate) fn decode_items(
    slot: &ModelSlot,
    params: &DecodeParams,
    outs: &[decode::OutputRef<'_, '_>],
    items: &[PreparedItem],
    input_size: InputSize,
    workers: usize,
) -> CResult<Vec<pb::ItemResult>> {
    decode_items_offset(slot, params, outs, items, 0, input_size, workers)
}

/// Decode `items` from shared batch outputs starting at batch index `offset` (used by
/// cross-request batches where each member owns the slice `[offset, offset + items.len())`).
pub(crate) fn decode_items_offset(
    slot: &ModelSlot,
    params: &DecodeParams,
    outs: &[decode::OutputRef<'_, '_>],
    items: &[PreparedItem],
    offset: usize,
    input_size: InputSize,
    workers: usize,
) -> CResult<Vec<pb::ItemResult>> {
    let n = items.len();
    if n == 1 {
        return Ok(vec![decode_item(slot, params, outs, offset, &items[0], input_size)?]);
    }
    let slots = parallel_map_slots(n, workers, |i| decode_item(slot, params, outs, offset + i, &items[i], input_size));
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
pub(crate) fn decode_window_into(
    slot: &ModelSlot,
    params: &DecodeParams,
    items: &[PreparedItem],
    input_size: InputSize,
    pending: &[(usize, RawSessionOutputs)],
    workers: usize,
    out: &mut Vec<pb::ItemResult>,
) -> CResult<()> {
    if pending.len() == 1 {
        let (i, outs) = &pending[0];
        let mapped = map_outputs(slot, outs)?;
        out.push(decode_item(slot, params, mapped.as_slice(), 0, &items[*i], input_size)?);
        return Ok(());
    }
    let slots = parallel_map_slots(pending.len(), workers, |k| {
        let (i, outs) = &pending[k];
        map_outputs(slot, outs).and_then(|mapped| decode_item(slot, params, mapped.as_slice(), 0, &items[*i], input_size))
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

pub(crate) fn run_session<T: RunElem>(
    guard: &ReplicaGuard,
    slot: &ModelSlot,
    request_id: &str,
    input: &[T],
    shape: &[usize],
) -> CResult<RawSessionOutputs> {
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let Some(backend) = guard.backend() else {
            return Err(CErr::new(Code::EngineUnavailable, "replica guard holds no replica"));
        };
        let mut backend = lock(backend);
        backend.run(input, shape)
    }));
    match res {
        Ok(r) => {
            if r.is_err() {
                // Inference failed: drop the cached CUDA device so the next run re-checks the
                // driver's current context instead of trusting the thread-local shortcut.
                crate::runtime::reset_current_cuda_device();
            }
            r
        }
        Err(payload) => {
            crate::runtime::reset_current_cuda_device();
            // The session state is unknown after a panic: mark the replica so the guard drops
            // and discards it instead of reusing it for later requests.
            if let Some(replica) = guard.replica() {
                replica.mark_unhealthy();
            }
            log_panic(&slot.model_id, request_id, stage_name(STAGE_INFER), panic_payload_message(payload.as_ref()));
            STAGE_PANIC_LOGGED.with(|f| f.set(true));
            Err(CErr::new(Code::EngineUnavailable, "inference panicked").mark_panic_logged())
        }
    }
}

/// Result of running the session on the ORT-owned device input tensor filled by CUDA
/// preprocessing. `Fallback` means CUDA preprocessing was disabled on this replica after a
/// binding/execution failure (warning logged once) and the caller must retry on the CPU path.
pub(crate) enum CudaRunAttempt {
    Outputs(RawSessionOutputs),
    Fallback,
    Error(CErr),
}

/// Run the session on the ORT-owned device input tensor filled by CUDA preprocessing, with the
/// same panic / CUDA-context reset / unhealthy-replica handling as [`run_session`].
pub(crate) fn cuda_run_session<T: RunElem>(
    guard: &ReplicaGuard,
    slot: &ModelSlot,
    request_id: &str,
    tensor: &Tensor<T>,
) -> CudaRunAttempt {
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let Some(backend) = guard.backend() else {
            return CudaRunAttempt::Error(CErr::new(Code::EngineUnavailable, "replica guard holds no replica"));
        };
        let mut backend = lock(backend);
        match backend.cuda_run::<T>(tensor) {
            crate::runtime::CudaRunOutcome::Outputs(outs) => CudaRunAttempt::Outputs(outs),
            crate::runtime::CudaRunOutcome::Fallback => CudaRunAttempt::Fallback,
        }
    }));
    match res {
        Ok(CudaRunAttempt::Outputs(outs)) => CudaRunAttempt::Outputs(outs),
        Ok(CudaRunAttempt::Fallback) => {
            crate::runtime::reset_current_cuda_device();
            CudaRunAttempt::Fallback
        }
        Ok(CudaRunAttempt::Error(e)) => {
            crate::runtime::reset_current_cuda_device();
            CudaRunAttempt::Error(e)
        }
        Err(payload) => {
            crate::runtime::reset_current_cuda_device();
            if let Some(replica) = guard.replica() {
                replica.mark_unhealthy();
            }
            log_panic(&slot.model_id, request_id, stage_name(STAGE_INFER), panic_payload_message(payload.as_ref()));
            STAGE_PANIC_LOGGED.with(|f| f.set(true));
            CudaRunAttempt::Error(CErr::new(Code::EngineUnavailable, "inference panicked").mark_panic_logged())
        }
    }
}

pub(crate) type RawSessionOutputs = Vec<(Arc<str>, DynValue)>;

/// Owner guards are never read; they only keep the session and replica alive until `outs` drops.
#[allow(dead_code)]
enum OutputOwner {
    Detached(DetachedReplica),
    Guard(ReplicaGuard),
}

/// A successful single Run's outputs together with the reference that keeps the session and
/// output allocator alive during decode. Field order matters: `outs` drops before `_owner`, so
/// every ORT value is released before its session can be destroyed.
pub(crate) struct RunOutput {
    pub(crate) outs: RawSessionOutputs,
    _owner: OutputOwner,
}

impl RunOutput {
    /// Release the replica for the next Run when a detached-output slot is free; otherwise keep
    /// the guard (and its busy flag) held until this value drops.
    pub(crate) fn attach(guard: ReplicaGuard, outs: RawSessionOutputs) -> Self {
        let owner = match guard.try_detach() {
            Ok(detached) => OutputOwner::Detached(detached),
            Err(guard) => OutputOwner::Guard(guard),
        };
        Self { outs, _owner: owner }
    }
}

/// Borrowed output view holding up to [`INLINE_OUTPUTS`] mapped outputs without allocating.
pub(crate) struct OutputRefs<'a> {
    inline: [decode::OutputRef<'a, 'a>; INLINE_OUTPUTS],
    inline_len: usize,
    heap: Vec<decode::OutputRef<'a, 'a>>,
}

/// Manifest outputs beyond this count fall back to a heap `Vec`.
const INLINE_OUTPUTS: usize = 4;

impl<'a> OutputRefs<'a> {
    pub(crate) fn as_slice(&self) -> &[decode::OutputRef<'_, '_>] {
        if self.heap.is_empty() {
            &self.inline[..self.inline_len]
        } else {
            self.heap.as_slice()
        }
    }
}

/// Borrow tensor data from the still-alive session outputs without cloning roles or shapes.
pub(crate) fn map_outputs<'a>(slot: &'a ModelSlot, outs: &'a RawSessionOutputs) -> CResult<OutputRefs<'a>> {
    match slot.precision {
        Precision::Float32 => map_outputs_prec::<f32>(slot, outs),
        Precision::Float16 => map_outputs_prec::<half::f16>(slot, outs),
    }
}

fn map_outputs_prec<'a, T: RunElem>(slot: &'a ModelSlot, outs: &'a RawSessionOutputs) -> CResult<OutputRefs<'a>> {
    if slot.manifest.outputs.len() <= INLINE_OUTPUTS {
        let mut inline: [decode::OutputRef<'a, 'a>; INLINE_OUTPUTS] = std::array::from_fn(|_| decode::OutputRef::EMPTY);
        let mut inline_len = 0;
        for b in &slot.manifest.outputs {
            if let Some((_, value)) = outs.iter().find(|(name, _)| &**name == b.name.as_str()) {
                let (shape, data) = value.try_extract_tensor::<T>().map_err(|e| {
                    CErr::new(Code::EngineUnavailable, format!("Failed to extract output '{}': {e}", b.name))
                })?;
                inline[inline_len] = decode::OutputRef::new(
                    b.role.as_str(),
                    ShapeBuf::from_dims(shape.iter().map(|&d| d as usize)),
                    T::output(data),
                );
                inline_len += 1;
            }
        }
        Ok(OutputRefs { inline, inline_len, heap: Vec::new() })
    } else {
        let mut v = Vec::with_capacity(slot.manifest.outputs.len());
        for b in &slot.manifest.outputs {
            if let Some((_, value)) = outs.iter().find(|(name, _)| &**name == b.name.as_str()) {
                let (shape, data) = value.try_extract_tensor::<T>().map_err(|e| {
                    CErr::new(Code::EngineUnavailable, format!("Failed to extract output '{}': {e}", b.name))
                })?;
                v.push(decode::OutputRef::new(
                    b.role.as_str(),
                    ShapeBuf::from_dims(shape.iter().map(|&d| d as usize)),
                    T::output(data),
                ));
            }
        }
        Ok(OutputRefs { inline: std::array::from_fn(|_| decode::OutputRef::EMPTY), inline_len: 0, heap: v })
    }
}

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
