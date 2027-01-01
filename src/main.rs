//! dlengine: Vleny dl-specifications inference engine (gRPC server).

use clap::Parser;
use dlengine::cli::{self, Cli, Command};
use dlengine::endpoint::{MAX_PROTOCOL_VERSION, MIN_PROTOCOL_VERSION};
use dlengine::engine::{self, Engine};
use dlengine::runtime;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};
use tokio_stream::StreamExt as _;

const ENDPOINT_VERSION: u32 = 1;
const PROTO_PACKAGE: &str = "dl.engine.v1";
/// Upper bound for waiting on leftover blocking tasks when dropping the Tokio runtime after the
/// graceful drain deadline has passed.
const SHUTDOWN_RUNTIME_DRAIN: Duration = Duration::from_secs(1);

// HTTP/2 transport tuning for the gRPC server. These only affect transport flow control and
// connection limits; the wire format and service semantics are unchanged.
/// Per-stream receive window (4 MiB): large responses up to `MAX_RESPONSE_BYTES` no longer stall
/// on frequent 64 KiB-level `WINDOW_UPDATE` round trips.
const HTTP2_STREAM_WINDOW_BYTES: u32 = 4 * 1024 * 1024;
/// Connection-level receive window, kept bounded (not streams × stream window) so a connection
/// with many concurrent streams does not reserve memory proportional to the stream count.
const HTTP2_CONNECTION_WINDOW_BYTES: u32 = 32 * 1024 * 1024;
/// Maximum HTTP/2 frame payload size (1 MiB): larger frames mean fewer send/recv calls and
/// headers per byte while staying far below the protocol maximum (16 MiB - 1).
const HTTP2_MAX_FRAME_BYTES: u32 = 1024 * 1024;
/// Concurrent HTTP/2 streams per connection (bounds connection resources from slow clients).
const HTTP2_MAX_CONCURRENT_STREAMS: u32 = 256;
/// Max concurrent in-flight RPC handlers per connection; excess requests wait for a slot
/// (backpressure) instead of being rejected.
const HTTP2_CONCURRENCY_LIMIT_PER_CONNECTION: usize = 256;
/// Keepalive ping interval: detects half-open or idle-dead peer connections.
const HTTP2_KEEPALIVE_INTERVAL: Duration = Duration::from_secs(30);
/// Time to wait for a keepalive ping acknowledgement before closing the connection.
const HTTP2_KEEPALIVE_TIMEOUT: Duration = Duration::from_secs(20);

/// Resolve the endpoint descriptor path: `DEPLOY_CONFIG_PATH` > `VLENY_ENDPOINT_PATH` > platform
/// default. Every source must yield an absolute path; errors carry `ENDPOINT_PATH_INVALID(path)`.
fn resolve_endpoint_path() -> Result<PathBuf, String> {
    fn absolute(p: PathBuf) -> Result<PathBuf, String> {
        if !p.is_absolute() {
            return Err(format!(
                "ENDPOINT_PATH_INVALID({}): endpoint path must be absolute",
                p.display()
            ));
        }
        Ok(p)
    }
    if let Ok(p) = std::env::var("DEPLOY_CONFIG_PATH") {
        return absolute(PathBuf::from(p));
    }
    if let Ok(p) = std::env::var("VLENY_ENDPOINT_PATH") {
        return absolute(PathBuf::from(p));
    }
    #[cfg(windows)]
    {
        let lad = std::env::var("LOCALAPPDATA").map_err(|_| {
            "ENDPOINT_PATH_INVALID(path): LOCALAPPDATA is not set".to_string()
        })?;
        let base = PathBuf::from(lad);
        if !base.is_absolute() {
            return Err(format!(
                "ENDPOINT_PATH_INVALID({}): LOCALAPPDATA must be absolute",
                base.display()
            ));
        }
        return Ok(base.join("vleny").join("engine-endpoint.json"));
    }
    #[cfg(unix)]
    {
        if let Ok(xdg) = std::env::var("XDG_RUNTIME_DIR") {
            if !xdg.is_empty() {
                let base = PathBuf::from(xdg);
                if !base.is_absolute() {
                    return Err(format!(
                        "ENDPOINT_PATH_INVALID({}): XDG_RUNTIME_DIR must be absolute",
                        base.display()
                    ));
                }
                return Ok(base.join("vleny").join("engine-endpoint.json"));
            }
        }
        return Ok(PathBuf::from(format!(
            "/tmp/vleny-{}/engine-endpoint.json",
            unsafe { libc::getuid() }
        )));
    }
    #[allow(unreachable_code)]
    absolute(std::env::temp_dir().join("vleny").join("engine-endpoint.json"))
}

fn validate_endpoint_path(p: &Path) -> Result<(), String> {
    if !p.is_absolute() {
        return Err(format!("ENDPOINT_PATH_INVALID({}): endpoint path must be absolute", p.display()));
    }
    Ok(())
}

/// Only exact `127.0.0.1` / `::1` loopback is accepted; the rest of `127.0.0.0/8`, IPv4-mapped
/// addresses, `localhost` names and wildcard binds are rejected.
fn is_exact_loopback(ip: std::net::IpAddr) -> bool {
    match ip {
        std::net::IpAddr::V4(v4) => v4 == std::net::Ipv4Addr::new(127, 0, 0, 1),
        std::net::IpAddr::V6(v6) => v6 == std::net::Ipv6Addr::LOCALHOST,
    }
}

fn endpoint_address(addr: SocketAddr) -> String {
    let host = match addr.ip() {
        std::net::IpAddr::V4(v4) => v4.to_string(),
        std::net::IpAddr::V6(v6) => format!("[{}]", v6),
    };
    format!("{}:{}", host, addr.port())
}

fn publish_endpoint(path: &Path, addr: SocketAddr) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        #[cfg(unix)]
        {
            use std::os::unix::fs::{MetadataExt, PermissionsExt};
            let uid = unsafe { libc::geteuid() };
            match std::fs::symlink_metadata(parent) {
                Ok(meta) => {
                    if meta.file_type().is_symlink() || !meta.is_dir() {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::PermissionDenied,
                            format!("endpoint directory `{}` must be a real directory", parent.display()),
                        ));
                    }
                    if meta.uid() != uid {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::PermissionDenied,
                            format!("endpoint directory `{}` is not owned by the current user", parent.display()),
                        ));
                    }
                    if meta.mode() & 0o777 != 0o700 {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::PermissionDenied,
                            format!(
                                "endpoint directory `{}` must have mode 0700 (found {:o})",
                                parent.display(),
                                meta.mode() & 0o777
                            ),
                        ));
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    std::fs::create_dir_all(parent)?;
                    std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700))?;
                    let meta = std::fs::symlink_metadata(parent)?;
                    if meta.file_type().is_symlink()
                        || !meta.is_dir()
                        || meta.uid() != uid
                        || meta.mode() & 0o777 != 0o700
                    {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::PermissionDenied,
                            format!("endpoint directory `{}` is not private", parent.display()),
                        ));
                    }
                }
                Err(e) => return Err(e),
            }
        }
        #[cfg(not(unix))]
        {
            std::fs::create_dir_all(parent)?;
            // Windows has no portable mode-0700 equivalent; the descriptor is written with
            // default user-profile ACLs, matching the existing behavior.
        }
    }
    let doc = serde_json::json!({
        "endpoint_version": ENDPOINT_VERSION,
        "proto_package": PROTO_PACKAGE,
        "min_protocol_version": MIN_PROTOCOL_VERSION.to_string(),
        "max_protocol_version": MAX_PROTOCOL_VERSION.to_string(),
        "transport": "tcp",
        "address": endpoint_address(addr),
        "tls": {"enabled": false},
    });
    let tmp = path.with_file_name(format!(
        ".{}.tmp-{}-{}",
        path.file_name().and_then(|s| s.to_str()).unwrap_or("engine-endpoint.json"),
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    let write_res = (|| -> std::io::Result<()> {
        use std::io::Write;
        let mut opts = std::fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut f = opts.open(&tmp)?;
        f.write_all(doc.to_string().as_bytes())?;
        f.sync_all()?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::{MetadataExt, PermissionsExt};
            let meta = f.metadata()?;
            if meta.mode() & 0o777 != 0o600 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    format!("endpoint temp file mode is {:o}, expected 0600", meta.mode() & 0o777),
                ));
            }
            std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600))?;
        }
        Ok(())
    })();
    if let Err(e) = write_res.and_then(|()| std::fs::rename(&tmp, path)) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    Ok(())
}

/// Remove the endpoint descriptor on shutdown only if it still points at this server, so a
/// newer instance that replaced the file is not clobbered.
fn remove_endpoint(path: &Path, addr: SocketAddr) {
    let Ok(txt) = std::fs::read_to_string(path) else { return };
    let ours = matches!(
        serde_json::from_str::<serde_json::Value>(&txt),
        Ok(v) if v.get("address").and_then(|a| a.as_str()) == Some(endpoint_address(addr).as_str())
    );
    if ours {
        let _ = std::fs::remove_file(path);
    }
}

async fn wait_for_shutdown_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{signal, SignalKind};
        match signal(SignalKind::terminate()) {
            Ok(mut term) => {
                tokio::select! {
                    _ = tokio::signal::ctrl_c() => {}
                    _ = term.recv() => {}
                }
            }
            Err(_) => {
                let _ = tokio::signal::ctrl_c().await;
            }
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}

fn main() {
    let cli = Cli::parse();
    if cli.version {
        println!("{}", engine::ENGINE_VERSION);
        std::process::exit(0);
    }
    match &cli.command {
        Some(Command::Predict(args)) => std::process::exit(cli::run_predict(args)),
        Some(Command::Inspect(args)) => std::process::exit(dlengine::inspect::run(args)),
        Some(Command::Doctor(args)) => std::process::exit(dlengine::doctor::run(args)),
        Some(Command::Status(args)) => std::process::exit(dlengine::status::run_status(args)),
        Some(Command::Pack(args)) => std::process::exit(dlengine::pack::run(args.as_ref())),
        None => {}
    }
    dlengine::logging::init();
    let endpoint_path = match cli.endpoint.clone() {
        Some(p) => p,
        None => match resolve_endpoint_path() {
            Ok(p) => p,
            Err(e) => {
                eprintln!("dlengine: {e}");
                std::process::exit(2);
            }
        },
    };
    if let Err(e) = validate_endpoint_path(&endpoint_path) {
        eprintln!("dlengine: {e}");
        std::process::exit(2);
    }
    // Single-instance guard: hold advisory locks on the state directory and endpoint path for
    // the whole server lifetime. Running several instances requires distinct state dirs and
    // endpoint paths.
    let _instance_lock = match dlengine::instance::acquire(&engine::default_store_dir(), &endpoint_path) {
        Ok(lock) => lock,
        Err(e) => {
            tracing::error!("{e}");
            std::process::exit(1);
        }
    };
    // Make CUDA/cuDNN runtime DLLs discoverable before the runtime threads (and any ORT
    // sessions) exist, since it mutates the process environment.
    runtime::prepare_cuda_environment();
    let rt = match tokio::runtime::Builder::new_multi_thread().enable_all().build() {
        Ok(rt) => rt,
        Err(e) => {
            tracing::error!("cannot start async runtime: {e}");
            std::process::exit(1);
        }
    };
    rt.block_on(async_main(cli, endpoint_path));
    // After the drain grace deadline, remaining blocking tasks may be stuck in ONNX Runtime or
    // CUDA calls that cannot be cancelled; bound runtime teardown so they cannot hang exit.
    rt.shutdown_timeout(SHUTDOWN_RUNTIME_DRAIN);
}

async fn async_main(cli: Cli, endpoint_path: PathBuf) {
    let (host, listen_port) = cli.listen;
    let ip: std::net::IpAddr = host.parse().unwrap_or(std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST));
    let addr = SocketAddr::new(ip, cli.port.unwrap_or(listen_port));
    // Same-machine only: refuse non-loopback before binding so no listening socket is ever
    // opened on a non-loopback address, even briefly.
    if !is_exact_loopback(ip) {
        tracing::error!("refusing to listen on non-loopback address {addr}");
        std::process::exit(1);
    }
    let listener = match tokio::net::TcpListener::bind(addr).await {
        Ok(l) => l,
        Err(e) => {
            tracing::error!("cannot bind {addr}: {e}");
            std::process::exit(1);
        }
    };
    let local_addr = listener.local_addr().unwrap_or(addr);
    // Defensive re-check on the actual bound address.
    if !is_exact_loopback(local_addr.ip()) {
        tracing::error!("refusing to listen on non-loopback address {local_addr}");
        std::process::exit(1);
    }
    if let Err(e) = publish_endpoint(&endpoint_path, local_addr) {
        tracing::error!("cannot publish endpoint descriptor `{}`: {e}", endpoint_path.display());
        std::process::exit(1);
    }
    let engine = Engine::new_with_device(cli.device.clone());
    let reclaimer_engine = engine.clone();
    let (reclaim_stop, mut reclaim_stop_rx) = tokio::sync::watch::channel(false);
    #[cfg(feature = "tensorrt")]
    let mut trt_cache_stop_rx = reclaim_stop.subscribe();
    #[cfg(feature = "tensorrt")]
    let trt_cache_engine = engine.clone();
    #[cfg(feature = "tensorrt")]
    let trt_cache_task = tokio::spawn(async move {
        if !dlengine::tensorrt_cache::cleanup_scheduled() {
            return;
        }
        // Scan once after startup restore completes, then every 24 hours.
        let mut first = true;
        loop {
            if !first {
                tokio::select! {
                    _ = tokio::time::sleep(dlengine::tensorrt_cache::CLEANUP_INTERVAL) => {}
                    _ = trt_cache_stop_rx.changed() => return,
                }
            }
            first = false;
            if trt_cache_engine.is_shutting_down() {
                return;
            }
            let engine = trt_cache_engine.clone();
            let work = engine.begin_work();
            let _ = tokio::task::spawn_blocking(move || {
                let _work = work;
                engine.cleanup_expired_tensorrt_cache();
            })
            .await;
        }
    });
    let reclaimer = tokio::spawn(async move {
        let Some(ttl) = reclaimer_engine.policy.replica_idle_ttl else { return };
        let period = (ttl / 2).clamp(Duration::from_millis(200), Duration::from_secs(10));
        loop {
            tokio::select! {
                _ = tokio::time::sleep(period) => {}
                _ = reclaim_stop_rx.changed() => return,
            }
            if reclaimer_engine.is_shutting_down() {
                return;
            }
            let engine = reclaimer_engine.clone();
            let work = engine.begin_work();
            let _ = tokio::task::spawn_blocking(move || {
                let _work = work;
                engine.reclaim_all_idle_replicas();
            })
            .await;
        }
    });
    // Optional background model self-heal (`VLENY_MODEL_SELF_HEAL=1`): poll due automatic
    // reloads of models in terminal `Backend` error and run them on a blocking task holding a
    // work guard, matching the reclaimer's shutdown behavior.
    let self_heal_engine = engine.clone();
    let (self_heal_stop, mut self_heal_stop_rx) = tokio::sync::watch::channel(false);
    let self_heal = tokio::spawn(async move {
        if !self_heal_engine.policy.model_self_heal
            || self_heal_engine.policy.model_self_heal_max_retries == 0
        {
            return;
        }
        loop {
            tokio::select! {
                _ = tokio::time::sleep(engine::SELF_HEAL_POLL_INTERVAL) => {}
                _ = self_heal_stop_rx.changed() => return,
            }
            if self_heal_engine.is_shutting_down() {
                return;
            }
            let engine = self_heal_engine.clone();
            let work = engine.begin_work();
            let _ = tokio::task::spawn_blocking(move || {
                let _work = work;
                engine.run_self_heal_tick();
            })
            .await;
        }
    });
    let service = dlengine::service::server(engine.clone());
    // `serve_with_incoming*` ignores `Server::tcp_nodelay` (tonic documents that setting as
    // disabled for caller-provided incoming streams), so set TCP_NODELAY on each accepted socket
    // here; otherwise Nagle can hold small gRPC request/response writes until an ACK arrives.
    let incoming = tokio_stream::wrappers::TcpListenerStream::new(listener).map(|accepted| {
        accepted.inspect(|stream| {
            if let Err(e) = stream.set_nodelay(true) {
                tracing::warn!(error = %e, "cannot set TCP_NODELAY on accepted connection");
            }
        })
    });
    tracing::info!(
        address = %local_addr,
        endpoint = %endpoint_path.display(),
        "listening on {local_addr}, endpoint {}",
        endpoint_path.display()
    );
    let (stop_accepting, stopped) = tokio::sync::oneshot::channel();
    let server = tonic::transport::Server::builder()
        .initial_stream_window_size(HTTP2_STREAM_WINDOW_BYTES)
        .initial_connection_window_size(HTTP2_CONNECTION_WINDOW_BYTES)
        .max_frame_size(HTTP2_MAX_FRAME_BYTES)
        .max_concurrent_streams(HTTP2_MAX_CONCURRENT_STREAMS)
        .concurrency_limit_per_connection(HTTP2_CONCURRENCY_LIMIT_PER_CONNECTION)
        .http2_keepalive_interval(Some(HTTP2_KEEPALIVE_INTERVAL))
        .http2_keepalive_timeout(Some(HTTP2_KEEPALIVE_TIMEOUT))
        .add_service(service)
        .serve_with_incoming_shutdown(incoming, async move {
            let _ = stopped.await;
        });
    // Tonic waits for open connections after it stops accepting. Bound that wait by the
    // same absolute deadline as the work drain, even if a client stops reading responses.
    let result = {
        tokio::pin!(server);
        tokio::select! {
            result = &mut server => result,
            _ = wait_for_shutdown_signal() => {
                tracing::info!("shutting down");
                let _ = reclaim_stop.send(true);
                let _ = self_heal_stop.send(true);
                engine.begin_shutdown();
                let _ = stop_accepting.send(());
                let deadline = engine.shutdown_deadline().unwrap_or_else(Instant::now);
                match tokio::time::timeout_at(deadline.into(), &mut server).await {
                    Ok(result) => result,
                    Err(_) => {
                        tracing::warn!("shutdown deadline reached while draining gRPC connections");
                        Ok(())
                    }
                }
            }
        }
    };
    // An in-flight reclaim or self-heal tick holds a WorkGuard and is covered by the bounded
    // wait below.
    reclaimer.abort();
    self_heal.abort();
    #[cfg(feature = "tensorrt")]
    trt_cache_task.abort();
    // Bounded drain: wait for accepted blocking tasks until the shutdown grace deadline.
    let remaining = engine
        .shutdown_deadline()
        .map(|d| d.saturating_duration_since(Instant::now()))
        .unwrap_or_else(engine::shutdown_grace);
    let _ = engine.wait_work_idle(remaining).await;
    remove_endpoint(&endpoint_path, local_addr);
    if let Err(e) = result {
        tracing::error!("server error: {e}");
        std::process::exit(1);
    }
}
