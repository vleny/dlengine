//! Streaming package upload handling for `LoadModel` and `InspectModel`.

use crate::engine::{self, Engine, WorkGuard};
use crate::err::{CErr, Code};
use crate::pb;
use bytes::Bytes;
use std::io::{Seek, Write};
use std::pin::Pin;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tonic::{Status, Streaming};
use super::shutdown_status;

/// Default idle time allowed between two `package_chunk` messages of a streaming
/// `LoadModel` / `InspectModel` upload (`VLENY_PACKAGE_UPLOAD_IDLE_TIMEOUT_MS`).
pub(super) const DEFAULT_PACKAGE_UPLOAD_IDLE_TIMEOUT_MS: u64 = 30_000;

/// Idle timeout for streaming package uploads: `VLENY_PACKAGE_UPLOAD_IDLE_TIMEOUT_MS`,
/// `0` disables the idle timeout (a `grpc-timeout` deadline is still honored), invalid values
/// fall back to the default.
fn package_upload_idle_timeout() -> Option<Duration> {
    let ms = std::env::var("VLENY_PACKAGE_UPLOAD_IDLE_TIMEOUT_MS")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_PACKAGE_UPLOAD_IDLE_TIMEOUT_MS);
    if ms == 0 {
        None
    } else {
        Some(Duration::from_millis(ms))
    }
}


/// Reusable wait state for chunked package uploads. The shutdown notification and the
/// idle/deadline timer are created once per upload and reset for each chunk instead of
/// registering a new `Notified` and a new timer for every message.
struct UploadWait<'a> {
    engine: &'a Arc<Engine>,
    deadline: Option<Instant>,
    idle: Option<Duration>,
    notified: Pin<Box<tokio::sync::futures::Notified<'a>>>,
    timer: Option<Pin<Box<tokio::time::Sleep>>>,
}

impl<'a> UploadWait<'a> {
    fn new(engine: &'a Arc<Engine>, idle: Option<Duration>, deadline: Option<Instant>) -> Self {
        let mut notified = Box::pin(engine.shutdown_notify.notified());
        // Register in the waiter list before the first wait so a shutdown between messages is
        // not missed.
        notified.as_mut().enable();
        Self { engine, deadline, idle, notified, timer: None }
    }

    async fn next_message<T: prost::Message + Default>(
        &mut self,
        stream: &mut Streaming<T>,
    ) -> Result<Option<T>, Status> {
        self.wait(self.idle, stream.message()).await
    }

    // Local backpressure is not client inactivity. Await each write before reading again;
    // a cancelled wait can detach at most one job, which owns the file, permit and guard.
    async fn disk(
        &mut self,
        op: impl FnOnce() -> std::io::Result<UploadFile> + Send + 'static,
    ) -> Result<UploadFile, Status> {
        let io = async move {
            tokio::task::spawn_blocking(op)
                .await
                .map_err(|e| Status::internal(format!("task join error: {e}")))?
                .map_err(|e| CErr::new(Code::EngineUnavailable, format!("package upload I/O failed: {e}")).to_status(""))
        };
        let file = self.wait(None, io).await?;
        // Completion and expiry can both be ready, including on the final rewind.
        self.check_active(Instant::now())?;
        Ok(file)
    }

    fn check_active(&self, now: Instant) -> Result<(), Status> {
        if self.engine.is_shutting_down() {
            return Err(shutdown_status());
        }
        if self.deadline.is_some_and(|d| now >= d) {
            return Err(CErr::new(Code::EngineUnavailable, "request deadline exceeded during package upload").to_status(""));
        }
        Ok(())
    }

    async fn wait<T>(
        &mut self,
        mut budget: Option<Duration>,
        operation: impl std::future::Future<Output = Result<T, Status>>,
    ) -> Result<T, Status> {
        let now = Instant::now();
        self.check_active(now)?;
        if let Some(d) = self.deadline {
            let rem = d.saturating_duration_since(now);
            budget = Some(budget.map_or(rem, |b| b.min(rem)));
        }
        let Some(target) = budget.and_then(|b| now.checked_add(b)).map(tokio::time::Instant::from_std) else {
            return tokio::select! {
                biased;
                _ = self.notified.as_mut() => Err(shutdown_status()),
                r = operation => r,
            };
        };
        let timer = self.timer.get_or_insert_with(|| Box::pin(tokio::time::sleep_until(target)));
        if timer.deadline() != target {
            timer.as_mut().reset(target);
        }
        tokio::select! {
            biased;
            _ = self.notified.as_mut() => Err(shutdown_status()),
            r = operation => r,
            _ = timer.as_mut() => {
                let msg = if self.deadline.is_some_and(|d| Instant::now() >= d) {
                    "request deadline exceeded during package upload"
                } else {
                    "package upload idle timeout"
                };
                Err(CErr::new(Code::EngineUnavailable, msg).to_status(""))
            }
        }
    }
}

pub(super) enum StreamSource {
    Path(String),
    Bytes(Vec<u8>),
    File(UploadFile),
}

fn terminal_model_error(engine: &Engine, model_id: &str) -> Option<CErr> {
    let models = engine::read_lock(&engine.models);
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
        return Err(CErr::bad_path("source.package_chunk", "package_chunk data must be 1..1MB").to_status(""));
    }
    Ok(())
}

fn validate_stream_model_id(model_id: &str, expected: &str) -> Result<(), Status> {
    if model_id.is_empty() || model_id.len() > engine::MAX_MODEL_ID_BYTES {
        return Err(CErr::bad_path("model_id", "model_id must be non-empty and at most 256 bytes").to_status(""));
    }
    if model_id != expected {
        return Err(CErr::bad_path("model_id", "model_id differs between stream messages").to_status(""));
    }
    Ok(())
}


// Keep up to eight full chunks in memory. Four open spills bound temporary package
// data to 16 GiB per process, including files still being read by blocking tasks.
const UPLOAD_MEMORY_BYTES: usize = 8 * 1024 * 1024;
static UPLOAD_FILES: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(4);

pub(super) struct UploadFile {
    // Drop the delete-on-close handle before releasing its slot, including on Windows.
    pub(super) file: std::fs::File,
    pub(super) _permit: tokio::sync::SemaphorePermit<'static>,
    // Outlive the RPC's own guard if it is cancelled during a blocking operation.
    _work: WorkGuard,
}

#[derive(Default)]
struct PackageUpload {
    total: u64,
    buf: Vec<u8>,
    spill: Option<UploadFile>,
}

impl PackageUpload {
    async fn push(&mut self, chunk: Bytes, wait: &mut UploadWait<'_>) -> Result<(), Status> {
        check_package_chunk(&chunk)?;
        self.total = self.total.checked_add(chunk.len() as u64)
            .filter(|&n| n <= engine::MAX_PACKAGE_BYTES)
            .ok_or_else(|| CErr::package("package", "package exceeds 4 GiB limit").to_status(""))?;
        if self.total <= UPLOAD_MEMORY_BYTES as u64 {
            if self.buf.capacity() - self.buf.len() < chunk.len() {
                let target = (self.buf.capacity() * 2).max(self.total as usize).min(UPLOAD_MEMORY_BYTES);
                self.buf.try_reserve_exact(target - self.buf.len())
                    .map_err(|_| CErr::new(Code::EngineUnavailable, "out of memory buffering package").to_status(""))?;
            }
            self.buf.extend_from_slice(&chunk);
            return Ok(());
        }

        let spill = match self.spill.take() {
            Some(mut spill) => wait.disk(move || {
                spill.file.write_all(&chunk)?;
                Ok(spill)
            }).await?,
            None => {
                let permit = UPLOAD_FILES.try_acquire().map_err(|_| {
                    CErr::new(Code::EngineUnavailable, "temporary package upload capacity reached").to_status("")
                })?;
                let prefix = std::mem::take(&mut self.buf);
                let work = wait.engine.begin_work();
                wait.disk(move || {
                    let mut spill = UploadFile { file: tempfile::tempfile()?, _permit: permit, _work: work };
                    spill.file.write_all(&prefix)?;
                    spill.file.write_all(&chunk)?;
                    Ok(spill)
                }).await?
            }
        };
        self.spill = Some(spill);
        Ok(())
    }

    async fn finish(self, wait: &mut UploadWait<'_>) -> Result<StreamSource, Status> {
        let Some(mut spill) = self.spill else {
            return Ok(StreamSource::Bytes(self.buf));
        };
        let spill = wait.disk(move || {
            spill.file.flush()?;
            spill.file.rewind()?;
            Ok(spill)
        }).await?;
        Ok(StreamSource::File(spill))
    }
}

pub(super) async fn read_source_load(
    mut stream: Streaming<pb::LoadModelRequest>,
    engine: &Arc<Engine>,
    deadline: Option<Instant>,
) -> Result<(String, StreamSource), Status> {
    use pb::load_model_request::Source;
    let idle = package_upload_idle_timeout();
    let mut wait = UploadWait::new(engine, idle, deadline);
    let first = match wait.next_message(&mut stream).await? {
        Some(m) => m,
        None => return Err(CErr::bad_path("source", "empty LoadModel stream").to_status("")),
    };
    // Validate model_id and source branch of first message.
    if first.model_id.is_empty() || first.model_id.len() > engine::MAX_MODEL_ID_BYTES {
        return Err(CErr::bad_path("model_id", "model_id must be non-empty and at most 256 bytes").to_status(""));
    }
    let model_id = first.model_id.clone();
    let is_path = match first.source.as_ref() {
        Some(Source::Path(_)) => true,
        Some(Source::PackageChunk(_)) => false,
        None => return Err(CErr::bad_path("source", "source is not set").to_status("")),
    };
    // Terminal MODEL_STATE_ERROR check happens after the source branch check and before the
    // remaining stream messages / package content are validated.
    if let Some(e) = terminal_model_error(engine, &model_id) {
        return Err(e.to_status(""));
    }
    if is_path {
        let Some(Source::Path(p)) = first.source.as_ref() else {
            return Err(CErr::bad_path("source", "source is not set").to_status(""));
        };
        if p.is_empty() {
            return Err(CErr::bad_path("source.path", "path must be non-empty").to_status(""));
        }
        let path = p.clone();
        if let Some(m) = wait.next_message(&mut stream).await? {
            validate_stream_model_id(&m.model_id, &model_id)?;
            return Err(match m.source.as_ref() {
                Some(Source::Path(_)) => {
                    CErr::bad_path("source.path", "multiple messages with path source")
                }
                _ => CErr::bad_path(
                    "source",
                    "mixed or missing source branch in stream: multiple messages with path source",
                ),
            }
            .to_status(""));
        }
        Ok((model_id, StreamSource::Path(path)))
    } else {
        let Some(Source::PackageChunk(c)) = first.source else {
            return Err(CErr::bad_path("source", "source is not set").to_status(""));
        };
        let mut pkg = PackageUpload::default();
        pkg.push(c.data, &mut wait).await?;
        while let Some(m) = wait.next_message(&mut stream).await? {
            validate_stream_model_id(&m.model_id, &model_id)?;
            let Some(Source::PackageChunk(chunk)) = m.source else {
                return Err(CErr::bad_path("source", "mixed or missing source branch in stream").to_status(""));
            };
            pkg.push(chunk.data, &mut wait).await?;
        }
        Ok((model_id, pkg.finish(&mut wait).await?))
    }
}

pub(super) async fn read_source_inspect(
    engine: &Arc<Engine>,
    mut stream: Streaming<pb::InspectModelRequest>,
    deadline: Option<Instant>,
) -> Result<StreamSource, Status> {
    use pb::inspect_model_request::Source;
    let idle = package_upload_idle_timeout();
    let mut wait = UploadWait::new(engine, idle, deadline);
    let first = match wait.next_message(&mut stream).await? {
        Some(m) => m,
        None => return Err(CErr::bad_path("source", "empty InspectModel stream").to_status("")),
    };
    let is_path = match first.source.as_ref() {
        Some(Source::Path(_)) => true,
        Some(Source::PackageChunk(_)) => false,
        None => return Err(CErr::bad_path("source", "source is not set").to_status("")),
    };
    if is_path {
        let Some(Source::Path(p)) = first.source.as_ref() else {
            return Err(CErr::bad_path("source", "source is not set").to_status(""));
        };
        if p.is_empty() {
            return Err(CErr::bad_path("source.path", "path must be non-empty").to_status(""));
        }
        let path = p.clone();
        if let Some(m) = wait.next_message(&mut stream).await? {
            return Err(match m.source.as_ref() {
                Some(Source::Path(_)) => {
                    CErr::bad_path("source.path", "multiple messages with path source")
                }
                _ => CErr::bad_path(
                    "source",
                    "mixed or missing source branch in stream: multiple messages with path source",
                ),
            }
            .to_status(""));
        }
        Ok(StreamSource::Path(path))
    } else {
        let Some(Source::PackageChunk(c)) = first.source else {
            return Err(CErr::bad_path("source", "source is not set").to_status(""));
        };
        let mut pkg = PackageUpload::default();
        pkg.push(c.data, &mut wait).await?;
        while let Some(m) = wait.next_message(&mut stream).await? {
            let Some(Source::PackageChunk(chunk)) = m.source else {
                return Err(CErr::bad_path("source", "mixed or missing source branch in stream").to_status(""));
            };
            pkg.push(chunk.data, &mut wait).await?;
        }
        pkg.finish(&mut wait).await
    }
}
