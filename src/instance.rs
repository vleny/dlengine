//! Single-instance guard: non-blocking advisory file locks on the state directory and the
//! endpoint path.
//!
//! Two resources are locked in a fixed order (state directory first, then endpoint) so two
//! instances never deadlock, and a failure to take either lock aborts startup with the
//! existing instance's address. Locks are held on dedicated `.lock` files (never on the
//! endpoint file itself, which is atomically replaced and deleted) and are never unlinked:
//! the kernel releases them when the process exits or crashes, so a leftover lock file does
//! not mean an instance is alive.

use std::fs::{File, OpenOptions, TryLockError};
use std::path::{Path, PathBuf};
use std::time::Duration;

/// Held for the lifetime of the server process. Dropping releases the locks (endpoint first,
/// then state directory).
pub struct InstanceLock {
    _state: File,
    _endpoint: File,
}

fn lock_path_for_state(state_dir: &Path) -> PathBuf {
    state_dir.join(".dlengine.lock")
}

fn owner_path_for_state(state_dir: &Path) -> PathBuf {
    state_dir.join(".dlengine.owner.json")
}

/// Derive the lock path next to the endpoint descriptor. Rejects paths without a usable
/// file name instead of silently falling back to another file's lock.
fn lock_path_for_endpoint(endpoint: &Path) -> Result<PathBuf, String> {
    let name = endpoint
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|n| !n.is_empty())
        .ok_or_else(|| format!("invalid endpoint path `{}`: missing file name", endpoint.display()))?;
    if name == "." || name == ".." {
        return Err(format!("invalid endpoint path `{}`: missing file name", endpoint.display()));
    }
    Ok(endpoint.with_file_name(format!("{name}.lock")))
}

fn canonical_dir(dir: &Path) -> PathBuf {
    std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf())
}

/// Render a path for messages, stripping the Windows verbatim `\\?\` prefix that
/// `canonicalize` adds.
fn display_path(p: &Path) -> String {
    let s = p.to_string_lossy();
    if let Some(rest) = s.strip_prefix(r"\\?\UNC\") {
        return format!(r"\\{rest}");
    }
    s.strip_prefix(r"\\?\").unwrap_or(&s).to_string()
}

fn open_lock_file(path: &Path) -> Result<File, String> {
    let mut opts = OpenOptions::new();
    opts.read(true).write(true).create(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        // Refuse to follow a planted symlink and keep the lock file private to the owner.
        opts.mode(0o600).custom_flags(libc::O_NOFOLLOW);
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        // Without FILE_SHARE_DELETE another process cannot rename or delete the lock file
        // while it is held.
        const FILE_SHARE_READ: u32 = 1;
        const FILE_SHARE_WRITE: u32 = 2;
        opts.share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE);
    }
    opts.open(path)
        .map_err(|e| format!("cannot open lock file `{}`: {e}", path.display()))
}

fn try_acquire(path: &Path) -> Result<Option<File>, String> {
    let file = open_lock_file(path)?;
    match file.try_lock() {
        Ok(()) => Ok(Some(file)),
        Err(TryLockError::WouldBlock) => Ok(None),
        Err(TryLockError::Error(e)) => Err(format!("cannot lock `{}`: {e}", path.display())),
    }
}

/// Maximum size of a descriptor/owner file we are willing to read for diagnostics.
const MAX_DESCRIPTOR_BYTES: u64 = 64 * 1024;

/// Read a small JSON file (bounded, so a huge or special file cannot exhaust memory).
fn read_small_json(path: &Path) -> Option<serde_json::Value> {
    use std::io::Read;
    let file = File::open(path).ok()?;
    let mut buf = Vec::new();
    file.take(MAX_DESCRIPTOR_BYTES + 1).read_to_end(&mut buf).ok()?;
    if buf.len() as u64 > MAX_DESCRIPTOR_BYTES {
        return None;
    }
    serde_json::from_slice(&buf).ok()
}

/// Read the `address` field from an endpoint descriptor, if it is readable and valid.
fn read_endpoint_address(endpoint: &Path) -> Option<String> {
    let v = read_small_json(endpoint)?;
    v.get("address").and_then(|a| a.as_str()).map(|s| s.to_string())
}

/// Best-effort description of the instance holding the state directory lock: the owner file
/// records the holder's pid and endpoint path, and the endpoint file gives its address.
fn describe_state_holder(owner: &Path) -> String {
    let v = read_small_json(owner).unwrap_or(serde_json::Value::Null);
    let pid = v.get("pid").and_then(|p| p.as_u64());
    let endpoint = v.get("endpoint").and_then(|e| e.as_str());
    // The owner file is informational; reads of the cited descriptor are bounded to keep a
    // corrupt or hostile entry from exhausting memory.
    let address = endpoint.and_then(|e| read_endpoint_address(Path::new(e)));
    match (pid, endpoint, address) {
        (Some(pid), Some(ep), Some(addr)) => {
            format!("pid {pid}, endpoint `{ep}`, address {addr}")
        }
        (Some(pid), Some(ep), None) => format!("pid {pid}, endpoint `{ep}`"),
        (Some(pid), None, _) => format!("pid {pid}"),
        _ => "another instance".to_string(),
    }
}

/// Describe the instance holding the endpoint lock. The holder may have taken the lock just
/// before publishing its descriptor, so retry briefly.
fn describe_endpoint_holder(endpoint: &Path) -> String {
    for _ in 0..5 {
        if let Some(addr) = read_endpoint_address(endpoint) {
            return format!("address {addr}");
        }
        std::thread::sleep(Duration::from_millis(200));
    }
    "address not yet published".to_string()
}

/// Create `dir` (and parents) with mode 0700 on Unix for any directory this process creates.
/// Existing directories are left untouched.
fn create_private_dir(dir: &Path) -> std::io::Result<()> {
    if dir.is_dir() {
        return Ok(());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        // Create missing components with mode 0700 from the start (no permissive window).
        let mut builder = std::fs::DirBuilder::new();
        builder.recursive(true).mode(0o700);
        builder.create(dir)
    }
    #[cfg(not(unix))]
    {
        std::fs::create_dir_all(dir)
    }
}

fn write_owner_file(owner_path: &Path, info: &serde_json::Value) {
    use std::io::Write;
    let tmp = owner_path.with_extension(format!(
        "tmp-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let written = (|| -> std::io::Result<()> {
        let mut f = opts.open(&tmp)?;
        f.write_all(info.to_string().as_bytes())?;
        f.sync_all()
    })();
    if written.is_ok() {
        if std::fs::rename(&tmp, owner_path).is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
    } else {
        let _ = std::fs::remove_file(&tmp);
    }
}

/// Acquire the process-wide locks. Fails when another live instance holds the state directory
/// or the endpoint path; running multiple instances requires distinct `--endpoint` paths and
/// distinct `VLENY_ENGINE_STATE_DIR` directories.
pub fn acquire(state_dir: &Path, endpoint: &Path) -> Result<InstanceLock, String> {
    if let Err(e) = create_private_dir(state_dir) {
        return Err(format!("cannot create state directory `{}`: {e}", state_dir.display()));
    }
    let state_dir = canonical_dir(state_dir);
    let state_lock_path = lock_path_for_state(&state_dir);
    let owner_path = owner_path_for_state(&state_dir);
    let state = match try_acquire(&state_lock_path)? {
        Some(f) => f,
        None => {
            return Err(format!(
                "another dlengine instance is already using state directory `{}` ({}); \
                 use a different VLENY_ENGINE_STATE_DIR and --endpoint to run multiple instances",
                display_path(&state_dir),
                describe_state_holder(&owner_path),
            ));
        }
    };

    let endpoint_parent = endpoint
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    if let Err(e) = create_private_dir(endpoint_parent) {
        return Err(format!(
            "cannot create endpoint directory `{}`: {e}",
            endpoint_parent.display()
        ));
    }
    let endpoint_name = endpoint
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|n| !n.is_empty() && *n != "." && *n != "..")
        .ok_or_else(|| format!("invalid endpoint path `{}`: missing file name", endpoint.display()))?;
    let endpoint_abs = canonical_dir(endpoint_parent).join(endpoint_name);
    let endpoint_lock_path = lock_path_for_endpoint(&endpoint_abs)?;
    let endpoint_file = match try_acquire(&endpoint_lock_path)? {
        Some(f) => f,
        None => {
            return Err(format!(
                "another dlengine instance is already using endpoint `{}` ({}); \
                 use a different --endpoint and VLENY_ENGINE_STATE_DIR to run multiple instances",
                display_path(&endpoint_abs),
                describe_endpoint_holder(&endpoint_abs),
            ));
        }
    };

    // Informational only: lets a later instance report who holds the state directory. Kept in
    // a separate unlocked file because the locked bytes cannot be read through another handle.
    let info = serde_json::json!({
        "pid": std::process::id(),
        "endpoint": display_path(&endpoint_abs),
    });
    write_owner_file(&owner_path, &info);

    Ok(InstanceLock { _state: state, _endpoint: endpoint_file })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ProbeState {
    /// Lock file is missing or not locked: no live instance holds it.
    Free,
    /// Another process holds the lock.
    Held,
}

/// Open an existing lock file without creating it and check whether it is currently held.
fn probe_lock(path: &Path) -> Result<ProbeState, String> {
    if !path.exists() {
        return Ok(ProbeState::Free);
    }
    let mut opts = OpenOptions::new();
    opts.read(true).write(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600).custom_flags(libc::O_NOFOLLOW);
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_SHARE_READ: u32 = 1;
        const FILE_SHARE_WRITE: u32 = 2;
        opts.share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE);
    }
    let file = match opts.open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(ProbeState::Free),
        Err(e) => return Err(format!("cannot open lock file `{}`: {e}", path.display())),
    };
    match file.try_lock() {
        Ok(()) => {
            // Release immediately; the probe must not keep the lock.
            drop(file);
            Ok(ProbeState::Free)
        }
        Err(TryLockError::WouldBlock) => Ok(ProbeState::Held),
        Err(TryLockError::Error(e)) => Err(format!("cannot lock `{}`: {e}", path.display())),
    }
}

/// Read-only probe for `dlengine doctor`: report whether another live instance holds the state
/// directory lock or the endpoint lock, without creating directories, lock files or descriptors.
/// Returns the same holder description as `acquire` when a lock is held.
pub fn probe(state_dir: &Path, endpoint: &Path) -> Result<(), String> {
    if state_dir.is_dir() {
        let state_dir = canonical_dir(state_dir);
        let state_lock_path = lock_path_for_state(&state_dir);
        let owner_path = owner_path_for_state(&state_dir);
        if probe_lock(&state_lock_path)? == ProbeState::Held {
            return Err(format!(
                "another dlengine instance is already using state directory `{}` ({}); \
                 use a different VLENY_ENGINE_STATE_DIR and --endpoint to run multiple instances",
                display_path(&state_dir),
                describe_state_holder(&owner_path),
            ));
        }
    }
    let endpoint_name = endpoint
        .file_name()
        .and_then(|n| n.to_str())
        .filter(|n| !n.is_empty() && *n != "." && *n != "..")
        .ok_or_else(|| format!("invalid endpoint path `{}`: missing file name", endpoint.display()))?;
    let endpoint_parent = endpoint
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    if endpoint_parent.is_dir() {
        let endpoint_abs = canonical_dir(endpoint_parent).join(endpoint_name);
        let lock_path = lock_path_for_endpoint(&endpoint_abs)?;
        if probe_lock(&lock_path)? == ProbeState::Held {
            return Err(format!(
                "another dlengine instance is already using endpoint `{}` ({}); \
                 use a different --endpoint and VLENY_ENGINE_STATE_DIR to run multiple instances",
                display_path(&endpoint_abs),
                describe_endpoint_holder(&endpoint_abs),
            ));
        }
    }
    Ok(())
}
