//! dlengine: Vleny dl-specifications inference engine (gRPC server).

use dlengine::engine::{self, DeviceRequest, Engine};
use dlengine::runtime;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};


const ENDPOINT_VERSION: u32 = 1;
const PROTO_PACKAGE: &str = "dl.engine.v1";

fn default_endpoint_path() -> PathBuf {
    if let Ok(p) = std::env::var("VLENY_ENDPOINT_PATH") {
        return PathBuf::from(p);
    }
    #[cfg(windows)]
    {
        if let Ok(lad) = std::env::var("LOCALAPPDATA") {
            return PathBuf::from(lad).join("vleny").join("engine-endpoint.json");
        }
    }
    #[cfg(unix)]
    {
        if let Ok(xdg) = std::env::var("XDG_RUNTIME_DIR") {
            if !xdg.is_empty() {
                return PathBuf::from(xdg).join("vleny").join("engine-endpoint.json");
            }
        }
        return PathBuf::from(format!("/tmp/vleny-{}/engine-endpoint.json", unsafe { libc::getuid() }));
    }
    #[allow(unreachable_code)]
    std::env::temp_dir().join("vleny").join("engine-endpoint.json")
}

fn validate_endpoint_path(p: &Path) -> Result<(), String> {
    if !p.is_absolute() {
        return Err(format!("endpoint path `{}` must be absolute", p.display()));
    }
    Ok(())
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
        std::fs::create_dir_all(parent)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700));
        }
    }
    let doc = serde_json::json!({
        "endpoint_version": ENDPOINT_VERSION,
        "proto_package": PROTO_PACKAGE,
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
        let mut f = std::fs::OpenOptions::new().write(true).create_new(true).open(&tmp)?;
        f.write_all(doc.to_string().as_bytes())?;
        f.sync_all()?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600));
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

struct Cli {
    host: String,
    port: u16,
    endpoint: Option<PathBuf>,
    device: DeviceRequest,
}

fn usage() -> &'static str {
    "dlengine [--listen 127.0.0.1:PORT] [--port PORT] [--endpoint PATH] [--device auto|cpu|cuda[:N]]"
}

fn parse_args() -> Result<Cli, String> {
    let mut host = "127.0.0.1".to_string();
    let mut port: u16 = 0;
    let mut endpoint: Option<PathBuf> = None;
    let mut device = DeviceRequest::Auto;
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--listen" | "--addr" => {
                if let Some(v) = args.get(i + 1) {
                    if let Some((h, p)) = v.rsplit_once(':') {
                        host = h.trim_matches(|c| c == '[' || c == ']').to_string();
                        port = p.parse().unwrap_or(0);
                    }
                    i += 1;
                }
            }
            "--port" => {
                if let Some(v) = args.get(i + 1) {
                    port = v.parse().unwrap_or(0);
                    i += 1;
                }
            }
            "--endpoint" => {
                if let Some(v) = args.get(i + 1) {
                    endpoint = Some(PathBuf::from(v));
                    i += 1;
                }
            }
            "--device" => {
                let Some(v) = args.get(i + 1) else {
                    return Err("--device requires a value: auto, cpu, or cuda[:N]".to_string());
                };
                device = DeviceRequest::parse(v)?;
                i += 1;
            }
            "--version" => {
                println!("{}", engine::ENGINE_VERSION);
                std::process::exit(0);
            }
            "--help" | "-h" => {
                println!("{}", usage());
                std::process::exit(0);
            }
            other if other.starts_with("--device=") => {
                let v = &other["--device=".len()..];
                device = DeviceRequest::parse(v)?;
            }
            _ => {}
        }
        i += 1;
    }
    Ok(Cli { host, port, endpoint, device })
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
    let mut cli = match parse_args() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("dlengine: {e}");
            std::process::exit(2);
        }
    };
    let endpoint_path = cli.endpoint.take().unwrap_or_else(default_endpoint_path);
    if let Err(e) = validate_endpoint_path(&endpoint_path) {
        eprintln!("dlengine: {e}");
        std::process::exit(2);
    }
    // Make CUDA/cuDNN runtime DLLs discoverable before the runtime threads (and any ORT
    // sessions) exist, since it mutates the process environment.
    runtime::prepare_cuda_environment();
    let rt = match tokio::runtime::Builder::new_multi_thread().enable_all().build() {
        Ok(rt) => rt,
        Err(e) => {
            eprintln!("dlengine: cannot start async runtime: {e}");
            std::process::exit(1);
        }
    };
    rt.block_on(async_main(cli, endpoint_path));
}

async fn async_main(cli: Cli, endpoint_path: PathBuf) {
    let ip: std::net::IpAddr = cli.host.parse().unwrap_or(std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST));
    let addr = SocketAddr::new(ip, cli.port);
    let listener = match tokio::net::TcpListener::bind(addr).await {
        Ok(l) => l,
        Err(e) => {
            eprintln!("dlengine: cannot bind {addr}: {e}");
            std::process::exit(1);
        }
    };
    let local_addr = listener.local_addr().unwrap_or(addr);
    // Same-machine only by default: refuse non-loopback plaintext unless deployment config allows.
    if !local_addr.ip().is_loopback() {
        eprintln!("dlengine: refusing to listen on non-loopback address {local_addr} without TLS");
        std::process::exit(1);
    }
    if let Err(e) = publish_endpoint(&endpoint_path, local_addr) {
        eprintln!("dlengine: cannot publish endpoint descriptor `{}`: {e}", endpoint_path.display());
        std::process::exit(1);
    }
    let engine = Engine::new_with_device(cli.device);
    let service = dlengine::service::server(engine.clone());
    let incoming = tokio_stream::wrappers::TcpListenerStream::new(listener);
    eprintln!("dlengine: listening on {local_addr}, endpoint {}", endpoint_path.display());
    let shutdown_engine = engine.clone();
    let shutdown = async move {
        wait_for_shutdown_signal().await;
        eprintln!("dlengine: shutting down");
        shutdown_engine.begin_shutdown();
    };
    let result = tonic::transport::Server::builder()
        .add_service(service)
        .serve_with_incoming_shutdown(incoming, shutdown)
        .await;
    remove_endpoint(&endpoint_path, local_addr);
    if let Err(e) = result {
        eprintln!("dlengine: server error: {e}");
        std::process::exit(1);
    }
}
