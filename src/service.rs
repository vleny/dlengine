use crate::engine::{self, Engine};
use crate::err::{CErr, CResult, Code};
use crate::pb;
use crate::proto::dl::engine::v1::inference_service_server::{InferenceService, InferenceServiceServer};
use std::collections::{BTreeMap, BTreeSet};
use std::pin::Pin;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Instant;
use tokio::sync::mpsc;
use tokio_stream::Stream;
use tonic::{Request, Response, Status, Streaming};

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

fn echo_request_id(req: &pb::InferRequest) -> String {
    req.request_id.clone().unwrap_or_default()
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

async fn next_message_or_shutdown<T: prost::Message + Default>(
    engine: &Engine,
    stream: &mut Streaming<T>,
) -> Result<Option<T>, Status> {
    let notified = engine.shutdown_notify.notified();
    tokio::pin!(notified);
    notified.as_mut().enable();
    if engine.is_shutting_down() {
        return Err(shutdown_status());
    }
    tokio::select! {
        biased;
        _ = &mut notified => Err(shutdown_status()),
        r = stream.message() => r,
    }
}

/// Run one inference request on the blocking pool, converting panics into a terminal error.
fn execute_guarded(
    engine: &Arc<Engine>,
    req: &pb::InferRequest,
    request_id: &str,
    same_machine: bool,
    start: Instant,
) -> CResult<(pb::InferResult, engine::ShmLease)> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        engine::execute_prepared(engine, req, request_id, same_machine, true, start)
    })) {
        Ok(r) => r,
        Err(_) => Err(CErr::new(Code::EngineUnavailable, "inference panicked")),
    }
}

fn request_response(rid: &str, res: CResult<(pb::InferResult, engine::ShmLease)>) -> pb::InferResponse {
    match res {
        Ok((success, lease)) => {
            drop(lease);
            pb::InferResponse {
                request_id: rid.to_string(),
                result: Some(pb::infer_response::Result::Success(success)),
            }
        }
        Err(e) => stream_error_response(&e, rid),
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
    rid: String,
    mut resp: pb::InferResponse,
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
    let mut c = engine::lock(&coll_slot.inner);
    c.results.insert(rid, resp);
    c.pending = c.pending.saturating_sub(1);
    c.total_bytes = c.total_bytes.saturating_add(size);
    c.last_active = Instant::now();
    coll_slot.cv.notify_all();
}


/// Validate stream fields for LoadModel / InspectModel client-streaming source rules.
enum StreamSource {
    Path(String),
    Bytes(Vec<u8>),
}

fn terminal_model_error(engine: &Engine, model_id: &str) -> Option<CErr> {
    let models = engine::lock(&engine.models);
    let slot = models.get(model_id)?;
    match slot.state() {
        engine::ModelState::Error { .. } => Some(CErr::new(
            Code::ModelFailed,
            format!("model `{model_id}` is in terminal MODEL_STATE_ERROR"),
        )),
        _ => None,
    }
}

fn check_package_chunk(data: &[u8]) -> Result<(), Status> {
    if data.is_empty() || data.len() > engine::MAX_PACKAGE_CHUNK_BYTES {
        return Err(CErr::bad("package_chunk data must be 1..1MB").to_status(""));
    }
    Ok(())
}

fn extend_package(buf: &mut Vec<u8>, chunk: &[u8]) -> Result<(), Status> {
    if (buf.len() as u64).saturating_add(chunk.len() as u64) > engine::MAX_PACKAGE_BYTES {
        return Err(CErr::package("package", "package exceeds 4 GiB limit").to_status(""));
    }
    buf.extend_from_slice(chunk);
    Ok(())
}

async fn read_source_load(
    mut stream: Streaming<pb::LoadModelRequest>,
    engine: &Engine,
) -> Result<(String, StreamSource), Status> {
    use pb::load_model_request::Source;
    let first = match next_message_or_shutdown(engine, &mut stream).await? {
        Some(m) => m,
        None => return Err(CErr::bad("empty LoadModel stream").to_status("")),
    };
    // Validate model_id and source branch of first message.
    if first.model_id.is_empty() || first.model_id.len() > engine::MAX_MODEL_ID_BYTES {
        return Err(CErr::bad_path("model_id", "model_id must be non-empty and at most 256 bytes").to_status(""));
    }
    let model_id = first.model_id.clone();
    // Terminal MODEL_STATE_ERROR check happens before reading the rest of the stream / validating content.
    if let Some(e) = terminal_model_error(engine, &model_id) {
        return Err(e.to_status(""));
    }
    let source = first.source.as_ref().ok_or_else(|| CErr::bad("source is not set").to_status(""))?;
    match source {
        Source::Path(p) => {
            if p.is_empty() {
                return Err(CErr::bad("path must be non-empty").to_status(""));
            }
            // Only one request message allowed with path.
            if next_message_or_shutdown(engine, &mut stream).await?.is_some() {
                return Err(CErr::bad("multiple messages with path source").to_status(""));
            }
            Ok((model_id, StreamSource::Path(p.clone())))
        }
        Source::PackageChunk(c) => {
            check_package_chunk(&c.data)?;
            let mut buf = Vec::with_capacity(c.data.len().min(engine::MAX_PACKAGE_CHUNK_BYTES));
            extend_package(&mut buf, &c.data)?;
            loop {
                match next_message_or_shutdown(engine, &mut stream).await {
                    Ok(Some(m)) => {
                        if m.model_id != model_id {
                            return Err(CErr::bad("model_id differs between stream messages").to_status(""));
                        }
                        match m.source.as_ref() {
                            Some(Source::PackageChunk(c2)) => {
                                check_package_chunk(&c2.data)?;
                                extend_package(&mut buf, &c2.data)?;
                            }
                            _ => return Err(CErr::bad("mixed or missing source branch in stream").to_status("")),
                        }
                    }
                    Ok(None) => break,
                    Err(status) => return Err(status),
                }
            }
            Ok((model_id, StreamSource::Bytes(buf)))
        }
    }
}

async fn read_source_inspect(
    engine: &Engine,
    mut stream: Streaming<pb::InspectModelRequest>,
) -> Result<StreamSource, Status> {
    use pb::inspect_model_request::Source;
    let first = match next_message_or_shutdown(engine, &mut stream).await? {
        Some(m) => m,
        None => return Err(CErr::bad("empty InspectModel stream").to_status("")),
    };
    let source = first.source.as_ref().ok_or_else(|| CErr::bad("source is not set").to_status(""))?;
    match source {
        Source::Path(p) => {
            if p.is_empty() {
                return Err(CErr::bad("path must be non-empty").to_status(""));
            }
            if next_message_or_shutdown(engine, &mut stream).await?.is_some() {
                return Err(CErr::bad("multiple messages with path source").to_status(""));
            }
            Ok(StreamSource::Path(p.clone()))
        }
        Source::PackageChunk(c) => {
            check_package_chunk(&c.data)?;
            let mut buf = Vec::with_capacity(c.data.len().min(engine::MAX_PACKAGE_CHUNK_BYTES));
            extend_package(&mut buf, &c.data)?;
            loop {
                match next_message_or_shutdown(engine, &mut stream).await {
                    Ok(Some(m)) => match m.source.as_ref() {
                        Some(Source::PackageChunk(c2)) => {
                            check_package_chunk(&c2.data)?;
                            extend_package(&mut buf, &c2.data)?;
                        }
                        _ => return Err(CErr::bad("mixed or missing source branch in stream").to_status("")),
                    },
                    Ok(None) => break,
                    Err(status) => return Err(status),
                }
            }
            Ok(StreamSource::Bytes(buf))
        }
    }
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
        let (model_id, source) = read_source_load(request.into_inner(), &self.engine).await?;
        let engine = self.engine.clone();
        let mid = model_id.clone();
        let resp = tokio::task::spawn_blocking(move || {
            let src = match source {
                StreamSource::Path(p) => engine::SourceInput::Path(p),
                StreamSource::Bytes(b) => engine::SourceInput::Bytes(b),
            };
            engine.register_model(&mid, src)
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
        let source = read_source_inspect(&self.engine, request.into_inner()).await?;
        let engine = self.engine.clone();
        let r = tokio::task::spawn_blocking(move || {
            let bytes = match source {
                StreamSource::Path(p) => engine::read_package_file(&p)?,
                StreamSource::Bytes(b) => b,
            };
            engine.inspect_model(bytes)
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
        let req = request.into_inner();
        let engine = self.engine.clone();
        tokio::task::spawn_blocking(move || engine.unload_model(&req.model_id))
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
        let sm = same_machine(&request);
        let req = request.into_inner();
        let request_id = echo_request_id(&req);
        let start = Instant::now();
        let engine = self.engine.clone();
        let rid = request_id.clone();
        let res = tokio::task::spawn_blocking(move || {
            execute_guarded(&engine, &req, &rid, sm, start)
        })
        .await
        .map_err(|e| Status::internal(format!("task join error: {e}")))?;
        match res {
            Ok((result, lease)) => {
                drop(lease);
                Ok(Response::new(pb::InferResponse {
                    request_id,
                    result: Some(pb::infer_response::Result::Success(result)),
                }))
            }
            Err(e) => Err(map_err(e, &request_id)),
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
        let sm = same_machine(&request);
        let mut inbound = request.into_inner();
        let engine = self.engine.clone();
        let (tx, rx) = mpsc::channel::<Result<pb::InferResponse, Status>>(16);
        let inflight: Arc<tokio::sync::Mutex<BTreeSet<String>>> = Arc::new(tokio::sync::Mutex::new(BTreeSet::new()));
        // Writer task: owns tx; receives completed responses (and terminal transport errors) from
        // worker tasks; removes request_id from inflight when written.
        let (done_tx, mut done_rx) = mpsc::channel::<Result<pb::InferResponse, Status>>(128);
        let writer_inflight = inflight.clone();
        let writer_tx = tx.clone();
        let writer = tokio::spawn(async move {
            while let Some(item) = done_rx.recv().await {
                let (out, terminal) = match item {
                    Ok(resp) => {
                        let mut set = writer_inflight.lock().await;
                        set.remove(&resp.request_id);
                        (Ok(resp), false)
                    }
                    Err(status) => {
                        let mut set = writer_inflight.lock().await;
                        set.clear();
                        (Err(status), true)
                    }
                };
                if writer_tx.send(out).await.is_err() || terminal {
                    break;
                }
            }
        });
        drop(tx);
        // Reader task
        let reader_engine = engine.clone();
        let reader_inflight = inflight.clone();
        let reader_done = done_tx.clone();
        let reader = async move {
            // Per-stream window: limit in-flight frames to bound memory.
            let sem = Arc::new(tokio::sync::Semaphore::new(64));
            loop {
                let permit = match sem.clone().acquire_owned().await {
                    Ok(p) => p,
                    Err(_) => break,
                };
                let msg = {
                    let notified = reader_engine.shutdown_notify.notified();
                    tokio::pin!(notified);
                    notified.as_mut().enable();
                    if reader_engine.is_shutting_down() {
                        Err(shutdown_status())
                    } else {
                        tokio::select! {
                            biased;
                            _ = &mut notified => Err(shutdown_status()),
                            r = inbound.message() => r,
                        }
                    }
                };
                match msg {
                    Ok(Some(frame)) => {
                        let rid_opt = frame.request_id.clone();
                        let rid = rid_opt.clone().unwrap_or_default();
                        // Pre-check request_id
                        let pre_err = if rid.is_empty() {
                            Some(CErr::bad("InferStream frame requires non-empty request_id"))
                        } else if rid.len() > engine::MAX_REQUEST_ID_BYTES {
                            Some(CErr::bad("request_id exceeds 256 bytes"))
                        } else {
                            let mut set = reader_inflight.lock().await;
                            if set.contains(&rid) {
                                Some(CErr::bad("duplicate in-flight request_id"))
                            } else {
                                set.insert(rid.clone());
                                None
                            }
                        };
                        if let Some(e) = pre_err {
                            let resp = stream_error_response(&e, &rid);
                            drop(permit);
                            if reader_done.send(Ok(resp)).await.is_err() {
                                break;
                            }
                            continue;
                        }
                        let engine = engine.clone();
                        let done = reader_done.clone();
                        let rid_for_task = rid.clone();
                        tokio::task::spawn_blocking(move || {
                            let start = Instant::now();
                            let result = execute_guarded(&engine, &frame, &rid_for_task, sm, start);
                            let resp = request_response(&rid_for_task, result);
                            // drop permit before send
                            drop(permit);
                            let _ = done.blocking_send(Ok(resp));
                        });
                    }
                    Ok(None) => {
                        drop(permit);
                        break;
                    }
                    Err(status) => {
                        // Transport decode failure or shutdown: terminate the response stream
                        // with the same error after clearing inflight bookkeeping.
                        drop(permit);
                        let mut set = reader_inflight.lock().await;
                        set.clear();
                        drop(set);
                        let _ = reader_done.send(Err(status)).await;
                        break;
                    }
                }
            }
            drop(reader_done);
        };
        tokio::spawn(reader);
        tokio::spawn(async move {
            let _ = writer.await;
        });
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
            return Err(CErr::bad("collection_id must be non-empty and at most 256 bytes").to_status(""));
        }
        let infer_req = req.request.ok_or_else(|| CErr::bad("request is not set").to_status(""))?;
        let explicit_rid = infer_req.request_id.clone().filter(|s| !s.is_empty());
        if let Some(r) = &explicit_rid {
            if r.len() > engine::MAX_REQUEST_ID_BYTES {
                return Err(CErr::bad("request_id exceeds 256 bytes").to_status(""));
            }
        }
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
                    return Err(CErr::new(Code::CollectionConflict, "collection is sealed or consumed").to_status(""));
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
        let model_id = infer_req.model_id.clone();
        let sha256 = infer_req.sha256.clone();
        let params = infer_req.params.clone();
        let snap_engine = self.engine.clone();
        let snapshot = tokio::task::spawn_blocking(move || engine::snapshot_payloads(&snap_engine, &infer_req, sm))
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
                return Err(CErr::new(Code::EngineUnavailable, "collection pending payload capacity reached").to_status(""));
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
                    cv: std::sync::Condvar::new(),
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
                return Err(CErr::new(Code::CollectionConflict, "collection is sealed or consumed").to_status(""));
            }
            if c.accepted.len() >= engine::MAX_COLLECTION_RESULTS {
                return Err(CErr::new(Code::EngineUnavailable, "collection capacity reached").to_status(""));
            }
            let rid = explicit_rid.clone().unwrap_or_else(engine::new_request_id);
            c.accepted.push(rid.clone());
            c.accepted_set.insert(rid.clone());
            c.first_accept.insert(rid.clone(), engine::AcceptResponse { collection_id: collection_id.clone(), request_id: rid.clone() });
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
            (slot, rid)
        };
        // Background execution
        let engine = self.engine.clone();
        let rid = request_id.clone();
        tokio::task::spawn_blocking(move || {
            let _budget = budget;
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let (rebuilt, rejections) =
                    engine::snapshot_to_request(&model_id, sha256, Some(rid.clone()), params, snapshot);
                run_collected_request(&engine, &rebuilt, &rid, rejections, sm)
            }));
            let resp = match res {
                Ok(Ok(success)) => pb::InferResponse {
                    request_id: rid.clone(),
                    result: Some(pb::infer_response::Result::Success(success)),
                },
                Ok(Err(e)) => stream_error_response(&e, &rid),
                Err(_) => stream_error_response(&CErr::new(Code::EngineUnavailable, "inference panicked"), &rid),
            };
            finalize_collection_result(&engine, &coll_slot, rid, resp);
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
        if req.expected_count == 0 {
            return Err(CErr::bad("expected_count must be >= 1").to_status(""));
        }
        if req.expected_count as usize > engine::MAX_COLLECTION_RESULTS {
            return Err(CErr::bad("expected_count exceeds collection limit").to_status(""));
        }
        if req.collection_id.len() > engine::MAX_COLLECTION_ID_BYTES {
            return Err(CErr::bad("collection_id is too long").to_status(""));
        }
        let slot = {
            let mut colls = engine::lock(&self.engine.collections);
            self.engine.expire_collections(&mut colls);
            colls.get(&req.collection_id).cloned()
        };
        let slot = match slot {
            Some(s) => s,
            None => return Err(CErr::new(Code::CollectionNotFound, "collection not found").to_status("")),
        };
        {
            let mut c = engine::lock(&slot.inner);
            if c.collecting {
                return Err(CErr::new(Code::CollectionConflict, "a Collect is already in progress").to_status(""));
            }
            if c.consumed {
                return Err(CErr::new(Code::CollectionConflict, "collection is consumed").to_status(""));
            }
            if let Some(sealed) = c.sealed {
                if sealed != req.expected_count {
                    return Err(CErr::bad("expected_count differs from sealed value").to_status(""));
                }
            } else {
                if c.accepted.len() > req.expected_count as usize {
                    return Err(CErr::bad("collection has more accepted requests than expected_count").to_status(""));
                }
                if c.accepted.len() == req.expected_count as usize {
                    c.sealed = Some(req.expected_count);
                }
            }
            c.collecting = true;
            c.collect_expected = Some(req.expected_count);
            c.last_active = Instant::now();
        }
        let (tx, rx) = mpsc::channel::<Result<pb::InferResponse, Status>>(16);
        let engine = self.engine.clone();
        let slot_clone = slot.clone();
        let expected = req.expected_count;
        tokio::task::spawn_blocking(move || {
            // Wait until accepted count reaches expected and all accepted pending are resolved.
            let ok = {
                let mut c = engine::lock(&slot_clone.inner);
                loop {
                    if tx.is_closed() || engine.is_shutting_down() {
                        break false;
                    }
                    if c.sealed.is_none() && c.accepted.len() as u32 >= expected {
                        c.sealed = Some(expected);
                    }
                    let sealed_ok = c.sealed == Some(expected);
                    if sealed_ok && c.results.len() >= expected as usize && c.pending == 0 {
                        break true;
                    }
                    // If sealed with different count, abort
                    if let Some(s) = c.sealed {
                        if s != expected {
                            break false;
                        }
                    }
                    let (g, _) = slot_clone.cv.wait_timeout(c, std::time::Duration::from_millis(100)).unwrap_or_else(|e| e.into_inner());
                    c = g;
                }
            };
            let mut consumed_ok = true;
            if ok {
                let order: Vec<String> = {
                    let c = engine::lock(&slot_clone.inner);
                    c.accepted.iter().take(expected as usize).cloned().collect()
                };
                for rid in order {
                    if engine.is_shutting_down() {
                        consumed_ok = false;
                        break;
                    }
                    let resp = {
                        let c = engine::lock(&slot_clone.inner);
                        c.results.get(&rid).cloned()
                    };
                    if let Some(resp) = resp {
                        if tx.blocking_send(Ok(resp)).is_err() {
                            consumed_ok = false;
                            break;
                        }
                    }
                }
            }
            let released;
            let aborted = !(ok && consumed_ok);
            {
                let mut c = engine::lock(&slot_clone.inner);
                c.collecting = false;
                c.collect_expected = None;
                released = if !aborted {
                    c.consumed = true;
                    let bytes = c.total_bytes;
                    c.total_bytes = 0;
                    c.results.clear();
                    bytes
                } else {
                    0
                };
                c.last_active = Instant::now();
            }
            if released > 0 {
                engine.collection_bytes.fetch_sub(released, Ordering::SeqCst);
            }
            if engine.is_shutting_down() {
                let _ = tx.blocking_send(Err(shutdown_status()));
            }
            slot_clone.cv.notify_all();
        });
        let stream = tokio_stream::wrappers::ReceiverStream::new(rx);
        Ok(Response::new(Box::pin(stream)))
    }

    async fn get_system_info(
        &self,
        _request: Request<pb::GetSystemInfoRequest>,
    ) -> Result<Response<pb::GetSystemInfoResponse>, Status> {
        let engine = self.engine.clone();
        let info = tokio::task::spawn_blocking(move || engine.system_info())
            .await
            .map_err(|e| Status::internal(format!("task join error: {e}")))?;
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
        let session_id = tokio::task::spawn_blocking(move || {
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

/// Execute a reconstructed Submit request (payload snapshot) and produce terminal result.
fn run_collected_request(
    engine: &Arc<Engine>,
    req: &pb::InferRequest,
    request_id: &str,
    rejections: BTreeMap<usize, CErr>,
    same_machine: bool,
) -> Result<pb::InferResult, CErr> {
    // Request-level validation first (so request-level errors take precedence over item rejections).
    engine::validate_request_level(engine, req, request_id, true)?;
    if let Some((_idx, e)) = rejections.iter().next() {
        return Err(e.clone());
    }
    let start = Instant::now();
    let (result, lease) = engine::execute_prepared(engine, req, request_id, same_machine, true, start)?;
    drop(lease);
    Ok(result)
}
