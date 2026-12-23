//! dlengine: Vleny dl-specifications inference engine (gRPC server).

use dlengine::engine::{self, DeviceRequest, Engine};
use dlengine::runtime;
use serde_json::Value;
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

fn publish_endpoint(path: &Path, addr: SocketAddr) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700));
        }
    }
    let host = match addr.ip() {
        std::net::IpAddr::V4(v4) => v4.to_string(),
        std::net::IpAddr::V6(v6) => format!("[{}]", v6),
    };
    let doc = serde_json::json!({
        "endpoint_version": ENDPOINT_VERSION,
        "proto_package": PROTO_PACKAGE,
        "transport": "tcp",
        "address": format!("{}:{}", host, addr.port()),
        "tls": {"enabled": false},
    });
    let tmp = path.with_file_name(format!(
        ".{}.tmp-{}",
        path.file_name().and_then(|s| s.to_str()).unwrap_or("engine-endpoint.json"),
        std::process::id()
    ));
    {
        use std::io::Write;
        let mut f = std::fs::OpenOptions::new().write(true).create_new(true).open(&tmp)?;
        f.write_all(doc.to_string().as_bytes())?;
        f.sync_all()?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600));
        }
    }
    std::fs::rename(&tmp, path)?;
    Ok(())
}

fn remove_endpoint(path: &Path) {
    let _ = std::fs::remove_file(path);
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

#[tokio::main]
async fn main() {
    let cli = match parse_args() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("dlengine: {e}");
            std::process::exit(2);
        }
    };
    let endpoint_path = cli.endpoint.unwrap_or_else(default_endpoint_path);
    if let Err(e) = validate_endpoint_path(&endpoint_path) {
        eprintln!("dlengine: {e}");
        std::process::exit(2);
    }
    // Make CUDA/cuDNN runtime DLLs discoverable before the first ORT session is built.
    runtime::prepare_cuda_environment();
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
    let service = dlengine::service::server(engine);
    let incoming = tokio_stream::wrappers::TcpListenerStream::new(listener);
    eprintln!("dlengine: listening on {local_addr}, endpoint {}", endpoint_path.display());
    let shutdown = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    let result = tonic::transport::Server::builder()
        .add_service(service)
        .serve_with_incoming_shutdown(incoming, shutdown)
        .await;
    remove_endpoint(&endpoint_path);
    if let Err(e) = result {
        eprintln!("dlengine: server error: {e}");
        std::process::exit(1);
    }
}

#[allow(dead_code)]
fn _unused(_: Value) {}
