use crate::engine::{self, CancelToken, Engine, ModelBinding, SlotLease, WorkGuard};
use crate::err::{CErr, CResult, Code};
use crate::pb;
use crate::proto::dl::engine::v1::inference_service_server::{InferenceService, InferenceServiceServer};
use std::collections::{BTreeMap, BTreeSet};
use std::pin::Pin;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::mpsc;
use tokio_stream::Stream;
use tonic::{Request, Response, Status, Streaming};

mod collect;
mod upload;

use collect::CollectStream;
pub use upload::DEFAULT_PACKAGE_UPLOAD_IDLE_TIMEOUT_MS;
use upload::{read_source_inspect, read_source_load, StreamSource, UploadFile};

pub fn server(engine: Arc<Engine>) -> InferenceServiceServer<DlService> {
    InferenceServiceServer::new(DlService { engine })
        .max_decoding_message_size(engine::MAX_MESSAGE_BYTES as usize)
        .max_encoding_message_size(engine::MAX_MESSAGE_BYTES as usize)
}

pub struct DlService {
    pub engine: Arc<Engine>,
}

fn same_machine<T>(req: &Request<T>) -> bool {
    let info = req.extensions().get::<tonic::transport::server::TcpConnectInfo>();
    match info.and_then(|i| i.remote_addr()) {
        Some(std::net::SocketAddr::V4(a)) => *a.ip() == std::net::Ipv4Addr::new(127, 0, 0, 1),
        Some(std::net::SocketAddr::V6(a)) => *a.ip() == std::net::Ipv6Addr::LOCALHOST,
        None => false,
    }
}

fn map_err(e: CErr, request_id: &str) -> Status {
    e.to_status(request_id)
}

fn stream_error_response(e: &CErr, request_id: &str) -> pb::InferResponse {
    pb::InferResponse {
        request_id: request_id.to_string(),
        result: Some(pb::infer_response::Result::Error(e.to_engine_error(request_id))),
    }
}

fn shutdown_status() -> Status {
    Status::unavailable("server shutting down")
}


/// Parse the `grpc-timeout` header into an absolute deadline (None when absent/invalid).
fn request_deadline<T>(req: &Request<T>) -> Option<Instant> {
    let raw = req.metadata().get("grpc-timeout")?.to_str().ok()?;
    if raw.len() < 2 {
        return None;
    }
    let (digits, unit) = raw.split_at(raw.len() - 1);
    let n: u64 = digits.parse().ok()?;
    let dur = match unit {
        "H" => Duration::from_secs(n.saturating_mul(3600)),
        "M" => Duration::from_secs(n.saturating_mul(60)),
        "S" => Duration::from_secs(n),
        "m" => Duration::from_millis(n),
        "u" => Duration::from_micros(n),
        "n" => Duration::from_nanos(n),
        _ => return None,
    };
    Instant::now().checked_add(dur)
}

/// Resolves once the engine has begun graceful shutdown.
async fn shutdown_signal(engine: &Engine) {
    loop {
        let notified = engine.shutdown_notify.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        if engine.is_shutting_down() {
            return;
        }
        notified.await;
    }
}

/// Cancels the shared token when the owning handler future is dropped (client cancel, timeout or
/// transport failure).
struct CancelOnDrop(CancelToken);

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        self.0.cancel();
    }
}

/// Run one inference request against a bound registration snapshot on the blocking pool,
/// converting panics into a terminal error.
#[allow(clippy::too_many_arguments)]
fn execute_guarded_bound(
    engine: &Arc<Engine>,
    lease: &SlotLease,
    req: &pb::InferRequest,
    request_id: &str,
    same_machine: bool,
    cancel: Option<&CancelToken>,
    deadline: Option<Instant>,
    start: Instant,
) -> CResult<(pb::InferResult, engine::ShmLease)> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        engine::execute_bound(
            engine,
            lease,
            req,
            request_id,
            same_machine,
            true,
            cancel,
            deadline,
            start,
        )
    })) {
        Ok(r) => r,
        Err(payload) => {
            engine::log_request_panic(&lease.slot().model_id, request_id, payload.as_ref());
            Err(CErr::new(Code::EngineUnavailable, "inference panicked").mark_panic_logged())
        }
    }
}

struct DoneFrame {
    out: Result<pb::InferResponse, Status>,
    /// Whether this frame registered its `request_id` in the in-flight set and therefore owns
    /// removing it once written. Duplicate-request rejections share the original request's id
    /// and must not clear the original's registration.
    owns_inflight: bool,
    _lease: Option<SlotLease>,
    _stream_permit: Option<tokio::sync::OwnedSemaphorePermit>,
    _global_permit: Option<tokio::sync::OwnedSemaphorePermit>,
    _work: Option<WorkGuard>,
}

fn request_response(
    model_id: &str,
    rid: &str,
    res: CResult<(pb::InferResult, engine::ShmLease)>,
) -> pb::InferResponse {
    match res {
        Ok((success, lease)) => {
            drop(lease);
            crate::logging::inference_ok(model_id, rid, &success);
            pb::InferResponse {
                request_id: rid.to_string(),
                result: Some(pb::infer_response::Result::Success(success)),
            }
        }
        Err(e) => {
            crate::logging::inference_error(model_id, rid, &e);
            stream_error_response(&e, rid)
        }
    }
}

fn estimate_payload_bytes(req: &pb::InferRequest) -> usize {
    let mut total: usize = 0;
    for item in &req.items {
        let Some(p) = &item.payload else { continue };
        let n = match &p.storage {
            Some(pb::pixel_payload::Storage::Pixels(v)) => v.len(),
            Some(pb::pixel_payload::Storage::Encoded(e)) => e.data.len(),
            Some(pb::pixel_payload::Storage::Shm(s)) => s.data_size as usize,
            None => 0,
        };
        total = total.saturating_add(n);
    }
    total
}

/// Releases the unary `Infer` concurrency slot when the blocking task completes.
struct InferInflightGuard(Arc<Engine>);

impl Drop for InferInflightGuard {
    fn drop(&mut self) {
        self.0.infer_inflight.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Releases the global pending counters when a Submit finishes (or panics).
struct SubmitBudgetGuard {
    engine: Arc<Engine>,
    bytes: usize,
    pending: bool,
}

impl Drop for SubmitBudgetGuard {
    fn drop(&mut self) {
        if self.pending {
            self.engine.collection_pending.fetch_sub(1, Ordering::SeqCst);
        }
        self.engine.collection_pending_bytes.fetch_sub(self.bytes, Ordering::SeqCst);
    }
}

/// Store one terminal Submit result in its collection, charging the global result byte budget.
/// Falls back to a small terminal error frame if the budget cannot hold the result.
fn finalize_collection_result(
    engine: &Arc<Engine>,
    coll_slot: &Arc<engine::CollectionSlot>,
    model_id: &str,
    rid: String,
    mut resp: pb::InferResponse,
    log_result: bool,
) {
    let mut size = prost::Message::encoded_len(&resp);
    if !engine::reserve_budget(&engine.collection_bytes, size, engine::MAX_GLOBAL_COLLECTION_BYTES) {
        resp = stream_error_response(
            &CErr::new(Code::EngineUnavailable, "collection result capacity reached"),
            &rid,
        );
        size = prost::Message::encoded_len(&resp);
        if !engine::reserve_budget(&engine.collection_bytes, size, engine::MAX_GLOBAL_COLLECTION_BYTES) {
            size = 0;
        }
    }
    if log_result {
        crate::logging::inference_response(model_id, &resp);
    }
    let mut c = engine::lock(&coll_slot.inner);
    c.results.insert(rid, resp);
    c.pending = c.pending.saturating_sub(1);
    c.total_bytes = c.total_bytes.saturating_add(size);
    c.last_active = Instant::now();
    drop(c);
    // Wake an active Collect stream so it observes the new terminal result.
    coll_slot.notify.notify_waiters();
}


#[tonic::async_trait]
impl InferenceService for DlService {
    async fn load_model(
        &self,
        request: Request<Streaming<pb::LoadModelRequest>>,
    ) -> Result<Response<pb::LoadModelResponse>, Status> {
        if self.engine.is_shutting_down() {
            return Err(shutdown_status());
        }
        let deadline = request_deadline(&request);
        // Count the upload phase as in-flight work so graceful shutdown drains it.
        let work = self.engine.begin_work();
        let (model_id, source) = read_source_load(request.into_inner(), &self.engine, deadline).await?;
        let engine = self.engine.clone();
        let resp = tokio::task::spawn_blocking(move || {
            let _work = work;
            match source {
                StreamSource::Path(p) => engine.register_model(&model_id, engine::SourceInput::Path(p)),
                StreamSource::Bytes(b) => engine.register_model(&model_id, engine::SourceInput::Bytes(b)),
                StreamSource::File(UploadFile { file, _permit, .. }) => engine.register_uploaded_file(&model_id, file),
            }
        })
        .await
        .map_err(|e| Status::internal(format!("task join error: {e}")))?;
        match resp {
            Ok(r) => Ok(Response::new(pb::LoadModelResponse {
                model_id: r.model_id,
                sha256: r.sha256,
                family: r.family,
                task_type: r.task_type.proto() as i32,
                params: r.params.iter().map(|(k, v)| v.to_proto(k)).collect(),
                profile_version: r.profile_version,
            })),
            Err(e) => Err(e.to_status("")),
        }
    }

    async fn inspect_model(
        &self,
        request: Request<Streaming<pb::InspectModelRequest>>,
    ) -> Result<Response<pb::InspectModelResponse>, Status> {
        if self.engine.is_shutting_down() {
            return Err(shutdown_status());
        }
        let deadline = request_deadline(&request);
        // Count the upload phase as in-flight work so graceful shutdown drains it.
        let work = self.engine.begin_work();
        let source = read_source_inspect(&self.engine, request.into_inner(), deadline).await?;
        let engine = self.engine.clone();
        let r = tokio::task::spawn_blocking(move || {
            let _work = work;
            match source {
                StreamSource::Path(p) => {
                    let f = engine::open_package_file(&p).map_err(|mut e| {
                        e.field_path = Some("source.path".into());
                        e
                    })?;
                    engine.inspect_model_file(f)
                }
                StreamSource::Bytes(b) => engine.inspect_model(b),
                StreamSource::File(UploadFile { file, _permit, .. }) => engine.inspect_model_file(file),
            }
        })
        .await
        .map_err(|e| Status::internal(format!("task join error: {e}")))?
        .map_err(|e| e.to_status(""))?;
        Ok(Response::new(pb::InspectModelResponse {
            family: r.family,
            task_type: r.task.proto() as i32,
            profile_version: r.profile_version,
        }))
    }

    async fn unload_model(
        &self,
        request: Request<pb::UnloadModelRequest>,
    ) -> Result<Response<pb::UnloadModelResponse>, Status> {
        if self.engine.is_shutting_down() {
            return Err(shutdown_status());
        }
        let req = request.into_inner();
        let engine = self.engine.clone();
        let work = engine.begin_work();
        tokio::task::spawn_blocking(move || {
            let _work = work;
            engine.unload_model(&req.model_id)
        })
        .await
        .map_err(|e| Status::internal(format!("task join error: {e}")))?
        .map_err(|e| e.to_status(""))?;
        Ok(Response::new(pb::UnloadModelResponse {}))
    }

    async fn infer(
        &self,
        request: Request<pb::InferRequest>,
    ) -> Result<Response<pb::InferResponse>, Status> {
        if self.engine.is_shutting_down() {
            return Err(shutdown_status());
        }
        let deadline = request_deadline(&request);
        let sm = same_machine(&request);
        let mut req = request.into_inner();
        let model_id = req.model_id.clone();
        let request_id = req.request_id.take().unwrap_or_default();
        let start = Instant::now();
        // Bind the registration snapshot at receipt so a later UnloadModel does not affect this
        // request and the model stays in-flight until the terminal response is produced.
        let lease = match engine::bind_model(&self.engine, &req.model_id) {
            ModelBinding::Lease(l) => l,
            ModelBinding::Rejected(e) => {
                crate::logging::inference_error(&model_id, &request_id, &e);
                return Err(map_err(e, &request_id));
            }
        };
        if !engine::reserve_budget(&self.engine.infer_inflight, 1, engine::MAX_CONCURRENT_INFER) {
            let e = CErr::new(Code::EngineUnavailable, "infer concurrency capacity reached");
            crate::logging::inference_error(&model_id, &request_id, &e);
            return Err(e.to_status(&request_id));
        }
        let inflight = InferInflightGuard(self.engine.clone());
        let cancel = CancelToken::new();
        let _cancel_guard = CancelOnDrop(cancel.clone());
        let engine = self.engine.clone();
        let rid = request_id.clone();
        let work = engine.begin_work();
        let task_cancel = cancel.clone();
        let res = tokio::task::spawn_blocking(move || {
            let _work = work;
            let _inflight = inflight;
            execute_guarded_bound(&engine, &lease, &req, &rid, sm, Some(&task_cancel), deadline, start)
        })
        .await;
        let res = match res {
            Ok(r) => r,
            Err(e) => {
                cancel.cancel();
                let detail = format!("task join error: {e}");
                crate::logging::inference_failed(&model_id, &request_id, None, &detail);
                return Err(Status::internal(detail));
            }
        };
        match res {
            Ok((result, shm_lease)) => {
                drop(shm_lease);
                crate::logging::inference_ok(&model_id, &request_id, &result);
                Ok(Response::new(pb::InferResponse {
                    request_id,
                    result: Some(pb::infer_response::Result::Success(result)),
                }))
            }
            Err(e) => {
                crate::logging::inference_error(&model_id, &request_id, &e);
                Err(map_err(e, &request_id))
            }
        }
    }

    type InferStreamStream = Pin<Box<dyn Stream<Item = Result<pb::InferResponse, Status>> + Send>>;

    async fn infer_stream(
        &self,
        request: Request<Streaming<pb::InferRequest>>,
    ) -> Result<Response<Self::InferStreamStream>, Status> {
        if self.engine.is_shutting_down() {
            return Err(shutdown_status());
        }
        let deadline = request_deadline(&request);
        let sm = same_machine(&request);
        let mut inbound = request.into_inner();
        let engine = self.engine.clone();
        let cancel = CancelToken::new();
        let (tx, rx) = mpsc::channel::<Result<pb::InferResponse, Status>>(16);
        let inflight: Arc<std::sync::Mutex<BTreeSet<Arc<str>>>> =
            Arc::new(std::sync::Mutex::new(BTreeSet::new()));
        // Writer task: owns tx; receives completed responses (and terminal transport errors) from
        // worker tasks; removes request_id from inflight when written.
        let (done_tx, mut done_rx) = mpsc::channel::<DoneFrame>(128);
        let writer_inflight = inflight.clone();
        let writer_tx = tx.clone();
        let writer_engine = engine.clone();
        let writer_cancel = cancel.clone();
        tokio::spawn(async move {
            let shutdown = async {
                shutdown_signal(&writer_engine).await;
                if let Some(deadline) = writer_engine.shutdown_deadline() {
                    tokio::time::sleep_until(deadline.into()).await;
                }
            };
            // Bound both waiting for a worker and waiting for a slow reader to make space.
            let forward = async {
                while let Some(frame) = done_rx.recv().await {
                    let Ok(permit) = writer_tx.reserve().await else { break };
                    if let Ok(resp) = &frame.out {
                        // A duplicate rejection does not own the original's in-flight id.
                        if frame.owns_inflight {
                            engine::lock(&writer_inflight).remove(resp.request_id.as_str());
                        }
                    }
                    let terminal = frame.out.is_err();
                    permit.send(frame.out);
                    if terminal {
                        break;
                    }
                }
            };
            tokio::select! {
                biased;
                _ = shutdown => {
                    let _ = writer_tx.try_send(Err(shutdown_status()));
                }
                _ = writer_tx.closed() => {}
                _ = forward => {}
            }
            writer_cancel.cancel();
            engine::lock(&writer_inflight).clear();
        });
        drop(tx);
        // Reader task: stops accepting new frames on shutdown/cancel and lets already accepted
        // frames run to completion; dropping `reader_done` lets the writer finish once all
        // in-flight worker tasks have delivered their terminal responses.
        let reader_engine = engine.clone();
        let reader_inflight = inflight.clone();
        let reader_done = done_tx.clone();
        let reader_cancel = cancel.clone();
        let reader = async move {
            let per_stream = Arc::new(tokio::sync::Semaphore::new(engine::MAX_STREAM_FRAMES));
            // Pin one cancellation future and one shutdown future for the whole stream and poll
            // them from a single select each frame instead of creating fresh notifiers per frame.
            let cancelled = reader_cancel.cancelled();
            tokio::pin!(cancelled);
            let shutdown = shutdown_signal(&reader_engine);
            tokio::pin!(shutdown);
            let mut stream_permit: Option<tokio::sync::OwnedSemaphorePermit> = None;
            let mut global_permit: Option<tokio::sync::OwnedSemaphorePermit> = None;
            loop {
                // Per-stream window + global frame cap bound accepted in-flight frames; acquire
                // before reading so a full window stops reading new frames (backpressure).
                let msg = tokio::select! {
                    biased;
                    _ = &mut cancelled => break,
                    _ = &mut shutdown => break,
                    p = per_stream.clone().acquire_owned(), if stream_permit.is_none() => match p {
                        Ok(p) => {
                            stream_permit = Some(p);
                            continue;
                        }
                        Err(_) => break,
                    },
                    p = reader_engine.global_stream_frames.clone().acquire_owned(), if global_permit.is_none() => match p {
                        Ok(p) => {
                            global_permit = Some(p);
                            continue;
                        }
                        Err(_) => break,
                    },
                    r = inbound.message(), if stream_permit.is_some() && global_permit.is_some() => r,
                };
                let (Some(stream_permit), Some(global_permit)) =
                    (stream_permit.take(), global_permit.take())
                else {
                    break;
                };
                match msg {
                    Ok(Some(mut frame)) => {
                        // Move the request_id out of the frame once and share it by reference
                        // count instead of cloning the string per frame.
                        let rid: Arc<str> = Arc::from(frame.request_id.take().unwrap_or_default());
                        // Pre-check request_id before §3.1 validation. A frame owns its
                        // in-flight registration only when it inserted the id itself; duplicate,
                        // empty and oversize rejections never registered.
                        let (pre_err, owns_inflight) = if rid.is_empty() {
                            (
                                Some(CErr::bad_path(
                                    "request_id",
                                    "InferStream frame requires non-empty request_id",
                                )),
                                false,
                            )
                        } else if rid.len() > engine::MAX_REQUEST_ID_BYTES {
                            (Some(CErr::bad_path("request_id", "request_id exceeds 256 bytes")), false)
                        } else {
                            let mut set = engine::lock(&reader_inflight);
                            if set.contains(&*rid) {
                                (Some(CErr::bad_path("request_id", "duplicate in-flight request_id")), false)
                            } else {
                                set.insert(rid.clone());
                                (None, true)
                            }
                        };
                        if let Some(e) = pre_err {
                            crate::logging::inference_error(&frame.model_id, &rid, &e);
                            let resp = stream_error_response(&e, &rid);
                            let frame = DoneFrame {
                                out: Ok(resp),
                                owns_inflight,
                                _lease: None,
                                _stream_permit: Some(stream_permit),
                                _global_permit: Some(global_permit),
                                _work: None,
                            };
                            if reader_done.send(frame).await.is_err() {
                                break;
                            }
                            continue;
                        }
                        match engine::bind_model(&engine, &frame.model_id) {
                            ModelBinding::Rejected(e) => {
                                crate::logging::inference_error(&frame.model_id, &rid, &e);
                                let resp = stream_error_response(&e, &rid);
                                let done_frame = DoneFrame {
                                    out: Ok(resp),
                                    owns_inflight,
                                    _lease: None,
                                    _stream_permit: Some(stream_permit),
                                    _global_permit: Some(global_permit),
                                    _work: None,
                                };
                                if reader_done.send(done_frame).await.is_err() {
                                    break;
                                }
                            }
                            ModelBinding::Lease(lease) => {
                                let engine = engine.clone();
                                let done = reader_done.clone();
                                let rid_for_task = rid.clone();
                                let task_cancel = reader_cancel.clone();
                                let start = Instant::now();
                                // Register drain accounting before submitting to the blocking
                                // pool, so already-accepted work counts even before it runs.
                                let work = engine.begin_work();
                                tokio::task::spawn_blocking(move || {
                                    let result = execute_guarded_bound(
                                        &engine,
                                        &lease,
                                        &frame,
                                        &rid_for_task,
                                        sm,
                                        Some(&task_cancel),
                                        deadline,
                                        start,
                                    );
                                    let resp = request_response(&frame.model_id, &rid_for_task, result);
                                    // Hold lease, permits and drain guard until the terminal response is written.
                                    let done_frame = DoneFrame {
                                        out: Ok(resp),
                                        owns_inflight,
                                        _lease: Some(lease),
                                        _stream_permit: Some(stream_permit),
                                        _global_permit: Some(global_permit),
                                        _work: Some(work),
                                    };
                                    let _ = done.blocking_send(done_frame);
                                });
                            }
                        }
                    }
                    Ok(None) => break,
                    Err(status) => {
                        // Transport decode failure terminates the response stream with a non-OK
                        // status and cancels accepted frames.
                        reader_cancel.cancel();
                        engine::lock(&reader_inflight).clear();
                        let _ = reader_done
                            .send(DoneFrame {
                                out: Err(status),
                                owns_inflight: false,
                                _lease: None,
                                _stream_permit: Some(stream_permit),
                                _global_permit: Some(global_permit),
                                _work: None,
                            })
                            .await;
                        break;
                    }
                }
            }
            drop(reader_done);
        };
        tokio::spawn(reader);
        let stream = tokio_stream::wrappers::ReceiverStream::new(rx);
        Ok(Response::new(Box::pin(stream)))
    }

    async fn submit(
        &self,
        request: Request<pb::SubmitRequest>,
    ) -> Result<Response<pb::SubmitResponse>, Status> {
        if self.engine.is_shutting_down() {
            return Err(shutdown_status());
        }
        let sm = same_machine(&request);
        let req = request.into_inner();
        let collection_id = req.collection_id;
        if collection_id.is_empty() || collection_id.len() > engine::MAX_COLLECTION_ID_BYTES {
            return Err(CErr::bad_path("collection_id", "collection_id must be non-empty and at most 256 bytes")
                .to_status(""));
        }
        let mut infer_req = req
            .request
            .ok_or_else(|| CErr::bad_path("request", "request is not set").to_status(""))?;
        let explicit_rid = infer_req.request_id.take().filter(|s| !s.is_empty());
        if let Some(r) = &explicit_rid {
            if r.len() > engine::MAX_REQUEST_ID_BYTES {
                return Err(CErr::bad_path("request.request_id", "request_id exceeds 256 bytes").to_status(""));
            }
        }
        // Capture the registration snapshot before accepting: an accepted Submit continues on this
        // snapshot even if the model is unloaded while the payload snapshot or wait is in progress.
        let binding = engine::bind_model(&self.engine, &infer_req.model_id);
        // Fast pre-check before paying for the payload snapshot.
        {
            let mut colls = engine::lock(&self.engine.collections);
            self.engine.expire_collections(&mut colls);
            if let Some(existing) = colls.get(&collection_id) {
                let c = engine::lock(&existing.inner);
                if let Some(r) = &explicit_rid {
                    if let Some(first) = c.first_accept.get(r) {
                        return Ok(Response::new(pb::SubmitResponse {
                            collection_id: first.collection_id.clone(),
                            request_id: first.request_id.clone(),
                        }));
                    }
                }
                if c.sealed.is_some() || c.consumed {
                    return Err(
                    CErr::path(Code::CollectionConflict, "collection_id", "collection is sealed or consumed")
                        .to_status(""),
                );
                }
                if c.accepted.len() >= engine::MAX_COLLECTION_RESULTS {
                    return Err(CErr::new(Code::EngineUnavailable, "collection capacity reached").to_status(""));
                }
            } else if colls.len() >= engine::MAX_COLLECTIONS {
                return Err(CErr::new(Code::EngineUnavailable, "collection capacity reached").to_status(""));
            }
        }
        // Reserve pending payload budget up front (estimated from the request), then snapshot
        // payloads on the blocking pool and reconcile the reservation with the actual size.
        let estimated = estimate_payload_bytes(&infer_req);
        if !engine::reserve_budget(
            &self.engine.collection_pending_bytes,
            estimated,
            engine::MAX_GLOBAL_COLLECTION_PENDING_BYTES,
        ) {
            return Err(CErr::new(Code::EngineUnavailable, "collection pending payload capacity reached").to_status(""));
        }
        let mut budget = SubmitBudgetGuard {
            engine: self.engine.clone(),
            bytes: estimated,
            pending: false,
        };
        let pb::InferRequest { model_id, sha256, params, items, input_size, .. } = infer_req;
        let snap_engine = self.engine.clone();
        let snap_work = snap_engine.begin_work();
        let snapshot = tokio::task::spawn_blocking(move || {
            let _work = snap_work;
            engine::snapshot_payloads(&snap_engine, items, input_size, sm)
        })
        .await
        .map_err(|e| Status::internal(format!("task join error: {e}")))?;
        let actual = snapshot.total_bytes();
        if actual > budget.bytes {
            let extra = actual - budget.bytes;
            if !engine::reserve_budget(
                &self.engine.collection_pending_bytes,
                extra,
                engine::MAX_GLOBAL_COLLECTION_PENDING_BYTES,
            ) {
                return Err(
                    CErr::new(Code::EngineUnavailable, "collection pending payload capacity reached").to_status(""),
                );
            }
            budget.bytes = actual;
        } else if actual < budget.bytes {
            let release = budget.bytes - actual;
            self.engine.collection_pending_bytes.fetch_sub(release, Ordering::SeqCst);
            budget.bytes = actual;
        }
        if !engine::reserve_budget(&self.engine.collection_pending, 1, engine::MAX_GLOBAL_COLLECTION_PENDING) {
            return Err(CErr::new(Code::EngineUnavailable, "collection pending capacity reached").to_status(""));
        }
        budget.pending = true;
        // Commit acceptance under the collections lock.
        let (coll_slot, request_id) = {
            let mut colls = engine::lock(&self.engine.collections);
            self.engine.expire_collections(&mut colls);
            let slot = if let Some(existing) = colls.get(&collection_id) {
                existing.clone()
            } else {
                if colls.len() >= engine::MAX_COLLECTIONS {
                    return Err(CErr::new(Code::EngineUnavailable, "collection capacity reached").to_status(""));
                }
                let slot = Arc::new(engine::CollectionSlot {
                    inner: std::sync::Mutex::new(engine::Collection {
                        accepted: Vec::new(),
                        accepted_set: BTreeSet::new(),
                        first_accept: BTreeMap::new(),
                        results: BTreeMap::new(),
                        sealed: None,
                        collect_expected: None,
                        consumed: false,
                        collecting: false,
                        last_active: Instant::now(),
                        total_bytes: 0,
                        pending: 0,
                    }),
                    notify: Arc::new(tokio::sync::Notify::new()),
                });
                colls.insert(collection_id.clone(), slot.clone());
                slot
            };
            let mut c = engine::lock(&slot.inner);
            if let Some(r) = &explicit_rid {
                if let Some(first) = c.first_accept.get(r) {
                    return Ok(Response::new(pb::SubmitResponse {
                        collection_id: first.collection_id.clone(),
                        request_id: first.request_id.clone(),
                    }));
                }
            }
            if c.sealed.is_some() || c.consumed {
                return Err(
                    CErr::path(Code::CollectionConflict, "collection_id", "collection is sealed or consumed")
                        .to_status(""),
                );
            }
            if c.accepted.len() >= engine::MAX_COLLECTION_RESULTS {
                return Err(CErr::new(Code::EngineUnavailable, "collection capacity reached").to_status(""));
            }
            let rid = explicit_rid.clone().unwrap_or_else(engine::new_request_id);
            c.accepted.push(rid.clone());
            c.first_accept.insert(
                rid.clone(),
                engine::AcceptResponse { collection_id: collection_id.clone(), request_id: rid.clone() },
            );
            c.pending += 1;
            // An in-flight Collect fixes expected_count; reaching it seals the collection.
            if c.collecting {
                if let Some(expected) = c.collect_expected {
                    if c.accepted.len() as u32 >= expected {
                        c.sealed = Some(expected);
                    }
                }
            }
            c.last_active = Instant::now();
            drop(c);
            // Wake an in-flight Collect so it observes the new accepted request and the seal.
            slot.notify.notify_waiters();
            (slot, rid)
        };
        // Background execution: holds the registration snapshot (and its in-flight reference)
        // until the terminal result is stored in the collection.
        let engine = self.engine.clone();
        let rid = request_id.clone();
        let work = engine.begin_work();
        tokio::task::spawn_blocking(move || {
            let _work = work;
            let _budget = budget;
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let (rebuilt, rejections) =
                    engine::snapshot_to_request(&model_id, sha256, params, snapshot);
                run_collected_request(&engine, binding, &rebuilt, &rid, rejections, sm)
            }));
            let (resp, log_result) = match res {
                Ok(Ok(success)) => (
                    pb::InferResponse {
                        request_id: rid.clone(),
                        result: Some(pb::infer_response::Result::Success(success)),
                    },
                    true,
                ),
                Ok(Err(e)) => {
                    let log_result = !e.panic_logged();
                    (stream_error_response(&e, &rid), log_result)
                }
                Err(payload) => {
                    engine::log_request_panic(&model_id, &rid, payload.as_ref());
                    (
                        stream_error_response(
                            &CErr::new(Code::EngineUnavailable, "inference panicked"),
                            &rid,
                        ),
                        false,
                    )
                }
            };
            finalize_collection_result(&engine, &coll_slot, &model_id, rid, resp, log_result);
        });
        Ok(Response::new(pb::SubmitResponse { collection_id, request_id }))
    }

    type CollectStream = Pin<Box<dyn Stream<Item = Result<pb::InferResponse, Status>> + Send>>;

    async fn collect(
        &self,
        request: Request<pb::CollectRequest>,
    ) -> Result<Response<Self::CollectStream>, Status> {
        if self.engine.is_shutting_down() {
            return Err(shutdown_status());
        }
        let req = request.into_inner();
        if req.collection_id.is_empty() || req.collection_id.len() > engine::MAX_COLLECTION_ID_BYTES {
            return Err(CErr::bad_path("collection_id", "collection_id must be non-empty and at most 256 bytes")
                .to_status(""));
        }
        if req.expected_count == 0 {
            return Err(CErr::bad_path("expected_count", "expected_count must be >= 1").to_status(""));
        }
        if req.expected_count as usize > engine::MAX_COLLECTION_RESULTS {
            return Err(CErr::bad_path("expected_count", "expected_count exceeds collection limit").to_status(""));
        }
        let slot = {
            let mut colls = engine::lock(&self.engine.collections);
            self.engine.expire_collections(&mut colls);
            colls.get(&req.collection_id).cloned()
        };
        let slot = match slot {
            Some(s) => s,
            None => {
                return Err(
                    CErr::path(Code::CollectionNotFound, "collection_id", "collection not found").to_status(""),
                );
            }
        };
        {
            let mut c = engine::lock(&slot.inner);
            if c.collecting {
                return Err(
                    CErr::path(Code::CollectionConflict, "collection_id", "a Collect is already in progress")
                        .to_status(""),
                );
            }
            if c.consumed {
                return Err(
                    CErr::path(Code::CollectionConflict, "collection_id", "collection is consumed").to_status(""),
                );
            }
            if let Some(sealed) = c.sealed {
                if sealed != req.expected_count {
                    return Err(
                        CErr::bad_path("expected_count", "expected_count differs from sealed value").to_status(""),
                    );
                }
            } else {
                if c.accepted.len() > req.expected_count as usize {
                    return Err(CErr::bad_path(
                        "expected_count",
                        "collection has more accepted requests than expected_count",
                    )
                    .to_status(""));
                }
                if c.accepted.len() == req.expected_count as usize {
                    c.sealed = Some(req.expected_count);
                }
            }
            c.collecting = true;
            c.collect_expected = Some(req.expected_count);
            c.last_active = Instant::now();
        }
        let expected = req.expected_count;
        let stream = CollectStream::new(self.engine.clone(), slot, expected);
        Ok(Response::new(Box::pin(stream)))
    }

    async fn get_system_info(
        &self,
        _request: Request<pb::GetSystemInfoRequest>,
    ) -> Result<Response<pb::GetSystemInfoResponse>, Status> {
        if self.engine.is_shutting_down() {
            return Err(shutdown_status());
        }
        // Read-only in-memory snapshot: run it on the async task instead of scheduling a
        // blocking-pool task. The guard still counts the request as in-flight work so graceful
        // shutdown drains it.
        let _work = self.engine.begin_work();
        let info = self.engine.system_info();
        Ok(Response::new(info))
    }

    async fn register_shm_pool(
        &self,
        request: Request<pb::RegisterShmPoolRequest>,
    ) -> Result<Response<pb::RegisterShmPoolResponse>, Status> {
        if self.engine.is_shutting_down() {
            return Err(shutdown_status());
        }
        let sm = same_machine(&request);
        let req = request.into_inner();
        let engine = self.engine.clone();
        let work = engine.begin_work();
        let session_id = tokio::task::spawn_blocking(move || {
            let _work = work;
            let mut reg = engine::lock(&engine.shm);
            reg.expire();
            crate::shm::register_pool(&mut reg, &req.pool_name, req.slot_count, req.slot_size, sm)
        })
        .await
        .map_err(|e| Status::internal(format!("task join error: {e}")))?
        .map_err(|e| e.to_status(""))?;
        Ok(Response::new(pb::RegisterShmPoolResponse { session_id }))
    }
}

/// Execute a reconstructed Submit request (payload snapshot) against the bound registration
/// snapshot and produce its terminal result.
fn run_collected_request(
    engine: &Arc<Engine>,
    binding: ModelBinding,
    req: &pb::InferRequest,
    request_id: &str,
    rejections: BTreeMap<usize, CErr>,
    same_machine: bool,
) -> Result<pb::InferResult, CErr> {
    // Request-level validation first (so request-level errors take precedence over item rejections).
    let lease = match binding {
        ModelBinding::Rejected(e) => return Err(e),
        ModelBinding::Lease(l) => l,
    };
    let params = engine::validate_bound_request(lease.slot(), req, request_id, true)?;
    if let Some((_idx, e)) = rejections.iter().next() {
        return Err(e.clone());
    }
    let start = Instant::now();
    let (result, lease) = engine::execute_validated_bound(
        engine,
        &lease,
        params,
        req,
        request_id,
        same_machine,
        None,
        None,
        start,
    )?;
    drop(lease);
    Ok(result)
}
