//! TensorRT EP engine cache management (only compiled with the `tensorrt` feature).
//!
//! Cache layout: `<cache_root>/<model_sha256>/`, where `<cache_root>` defaults to
//! `<state_dir>/tensorrt-cache` or is overridden by an absolute `VLENY_TENSORRT_CACHE_DIR`.
//! TensorRT version, GPU and input shapes are distinguished by ORT's own cache file names.
//! Everything here is local filesystem work; no network access or downloads are performed.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, SystemTime};

/// Subdirectory of the state directory holding TensorRT engine caches by default.
pub const CACHE_DIR_NAME: &str = "tensorrt-cache";
/// File in the cache root recording which `model_id`s used which cache directories.
const OWNERS_FILE_NAME: &str = "owners.json";
/// Default TTL for cache directories of models that are no longer registered (7 days).
pub const DEFAULT_TTL_MS: u64 = 7 * 24 * 60 * 60 * 1000;
/// Interval between background expiry scans after the startup scan.
pub const CLEANUP_INTERVAL: Duration = Duration::from_secs(24 * 60 * 60);

/// Per-model session creation in progress, so expiry/replacement cleanup never removes a cache
/// directory that a session is currently creating files in.
static IN_USE: Mutex<BTreeMap<PathBuf, usize>> = Mutex::new(BTreeMap::new());
/// Serializes updates to the cache ownership map and replacement deletions.
static OWNERS_LOCK: Mutex<()> = Mutex::new(());
static WARNED_CACHE_DIR: AtomicBool = AtomicBool::new(false);
static TRASH_COUNTER: AtomicU64 = AtomicU64::new(0);

/// True when `VLENY_TENSORRT_CACHE` is not `0`. Unset or unparsable values use the default
/// (enabled).
pub fn enabled() -> bool {
    match std::env::var("VLENY_TENSORRT_CACHE") {
        Ok(raw) => raw.trim() != "0",
        Err(_) => true,
    }
}

/// Cache TTL for unregistered model directories. Unset or invalid values use the default
/// (7 days); `0` disables automatic expiry cleanup.
pub fn ttl() -> Option<Duration> {
    let ms = match std::env::var("VLENY_TENSORRT_CACHE_TTL_MS") {
        Ok(raw) => match raw.trim().parse::<u64>() {
            Ok(0) => return None,
            Ok(ms) => ms,
            Err(_) => DEFAULT_TTL_MS,
        },
        Err(_) => DEFAULT_TTL_MS,
    };
    Some(Duration::from_millis(ms))
}

/// Whether the background cache expiry task should run.
pub fn cleanup_scheduled() -> bool {
    enabled() && ttl().is_some()
}

/// `VLENY_TENSORRT_CACHE_DIR` override when it is a non-empty absolute path. Empty/unset returns
/// `Ok(None)`; a relative path returns an error message (the caller falls back to the default).
pub fn root_override() -> Result<Option<PathBuf>, String> {
    match std::env::var_os("VLENY_TENSORRT_CACHE_DIR") {
        Some(value) if !value.is_empty() => {
            let path = PathBuf::from(&value);
            if path.is_absolute() {
                Ok(Some(path))
            } else {
                Err(format!(
                    "VLENY_TENSORRT_CACHE_DIR=`{}` is not an absolute path; ignoring it",
                    path.display()
                ))
            }
        }
        _ => Ok(None),
    }
}

fn root_and_warning(store_dir: &Path) -> (PathBuf, Option<String>) {
    match root_override() {
        Ok(Some(path)) => (path, None),
        Ok(None) => (store_dir.join(CACHE_DIR_NAME), None),
        Err(message) => (store_dir.join(CACHE_DIR_NAME), Some(message)),
    }
}

/// Effective cache root without emitting diagnostics (used by `doctor`).
#[allow(dead_code)]
pub fn effective_root(store_dir: &Path) -> PathBuf {
    root_and_warning(store_dir).0
}

/// Effective cache root, warning once when a relative override is ignored.
fn effective_root_warn(store_dir: &Path) -> PathBuf {
    let (root, warning) = root_and_warning(store_dir);
    if let Some(message) = warning {
        if !WARNED_CACHE_DIR.swap(true, Ordering::Relaxed) {
            tracing::warn!(
                cache_dir = %root.display(),
                "{message}; using `{}`",
                root.display()
            );
        }
    }
    root
}

/// True when `name` is a 64-character lowercase hex string (a model SHA-256).
pub fn is_sha256_name(name: &str) -> bool {
    name.len() == 64 && name.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// Per-model engine cache directory for `sha256`, or `None` when caching is disabled or the
/// digest is not a valid lowercase hex SHA-256.
pub fn session_dir(store_dir: &Path, sha256: &str) -> Option<PathBuf> {
    if !enabled() || !is_sha256_name(sha256) {
        return None;
    }
    Some(effective_root_warn(store_dir).join(sha256))
}

/// File metadata used to tell whether a session created or rewrote cache files.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileStamp {
    pub len: u64,
    pub modified: Option<SystemTime>,
}

pub type CacheSnapshot = BTreeMap<String, FileStamp>;

/// Recursively snapshot regular files under `dir` (relative path -> length/mtime).
pub fn snapshot(dir: &Path) -> CacheSnapshot {
    fn collect(dir: &Path, base: &Path, out: &mut CacheSnapshot) {
        let Ok(entries) = std::fs::read_dir(dir) else { return };
        for entry in entries.flatten() {
            let path = entry.path();
            let Ok(meta) = std::fs::symlink_metadata(&path) else { continue };
            let file_type = meta.file_type();
            if file_type.is_dir() {
                collect(&path, base, out);
            } else if file_type.is_file() {
                let rel = path.strip_prefix(base).unwrap_or(&path).to_string_lossy().into_owned();
                out.insert(rel, FileStamp { len: meta.len(), modified: meta.modified().ok() });
            }
        }
    }
    let mut out = CacheSnapshot::new();
    collect(dir, dir, &mut out);
    out
}

/// Result of comparing cache snapshots taken before and after session creation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CacheOutcome {
    /// Existing cache files were reused unchanged.
    Hit,
    /// New cache files appeared or existing files were updated.
    Built,
    /// No cache files exist before or after (TensorRT produced no engine cache file).
    Empty,
}

impl CacheOutcome {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Hit => "hit",
            Self::Built => "built",
            Self::Empty => "empty",
        }
    }
}

/// Classify a session as cache hit, rebuilt, or empty.
pub fn classify(before: &CacheSnapshot, after: &CacheSnapshot) -> CacheOutcome {
    if before != after {
        CacheOutcome::Built
    } else if after.is_empty() {
        CacheOutcome::Empty
    } else {
        CacheOutcome::Hit
    }
}

/// Refresh the cache directory's mtime so expiry and orphan age measure time since last use.
pub fn touch_dir_mtime(dir: &Path) {
    #[cfg(unix)]
    {
        if let Ok(file) = std::fs::File::open(dir) {
            let _ = file.set_modified(SystemTime::now());
        }
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        // FILE_WRITE_ATTRIBUTES | FILE_FLAG_BACKUP_SEMANTICS (required to open a directory).
        const FILE_WRITE_ATTRIBUTES: u32 = 0x100;
        const FILE_FLAG_BACKUP_SEMANTICS: u32 = 0x0200_0000;
        if let Ok(file) = std::fs::OpenOptions::new()
            .access_mode(FILE_WRITE_ATTRIBUTES)
            .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
            .open(dir)
        {
            let _ = file.set_modified(SystemTime::now());
        }
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = dir;
    }
}

/// Marks a cache directory as being used by a session creation in progress; dropped when the
/// session has been created (or failed).
pub struct InUseGuard {
    dir: PathBuf,
}

pub fn mark_in_use(dir: &Path) -> InUseGuard {
    let key = dir.to_path_buf();
    {
        let mut in_use = IN_USE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        *in_use.entry(key.clone()).or_insert(0) += 1;
    }
    InUseGuard { dir: key }
}

impl Drop for InUseGuard {
    fn drop(&mut self) {
        let mut in_use = IN_USE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(count) = in_use.get_mut(&self.dir) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                in_use.remove(&self.dir);
            }
        }
    }
}

fn remove_cache_dir(root: &Path, path: &Path) {
    // Rename out of the cache root while holding the in-use lock so a concurrently starting
    // session either sees the directory moved away (and rebuilds) or is already marked in use
    // (and the deletion is skipped).
    let Some(sha) = path.file_name().and_then(|name| name.to_str()) else { return };
    if !is_sha256_name(sha) {
        return;
    }
    let trash = root.join(format!(
        ".expired-{}-{}-{}",
        sha,
        std::process::id(),
        TRASH_COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    {
        let in_use = IN_USE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if in_use.contains_key(path) {
            return;
        }
        if let Err(e) = std::fs::rename(path, &trash) {
            tracing::warn!(
                cache_dir = %path.display(),
                error = %e,
                "cannot remove TensorRT engine cache `{}`: {e}",
                path.display()
            );
            return;
        }
    }
    if let Err(e) = std::fs::remove_dir_all(&trash) {
        tracing::warn!(
            cache_dir = %trash.display(),
            error = %e,
            "cannot delete TensorRT engine cache `{}`: {e}",
            trash.display()
        );
    }
}

/// Remove `<root>/<sha256>` if it is a real directory (never a symlink) and is not in use.
fn remove_root_cache_dir(root: &Path, sha: &str) {
    if !is_sha256_name(sha) {
        return;
    }
    let path = root.join(sha);
    let Ok(meta) = std::fs::symlink_metadata(&path) else { return };
    if !meta.file_type().is_dir() {
        return;
    }
    remove_cache_dir(root, &path);
}

/// `model_id -> set of digests` whose cache directories were used by that model id. Persisted
/// in `<root>/owners.json` so a later registration under the same `model_id` with a different
/// digest can remove the previous model's cache directory, including across restarts.
type Owners = BTreeMap<String, BTreeSet<String>>;

fn owners_path(root: &Path) -> PathBuf {
    root.join(OWNERS_FILE_NAME)
}

fn read_owners(root: &Path) -> Owners {
    let Ok(text) = std::fs::read_to_string(owners_path(root)) else { return Owners::new() };
    serde_json::from_str::<BTreeMap<String, Vec<String>>>(&text)
        .map(|map| map.into_iter().map(|(id, shas)| (id, shas.into_iter().collect())).collect())
        .unwrap_or_default()
}

fn write_owners(root: &Path, owners: &Owners) {
    let path = owners_path(root);
    if owners.is_empty() {
        let _ = std::fs::remove_file(&path);
        return;
    }
    let json = match serde_json::to_vec(owners) {
        Ok(v) => v,
        Err(_) => return,
    };
    if let Err(e) = std::fs::create_dir_all(root) {
        tracing::warn!(
            cache_dir = %root.display(),
            error = %e,
            "cannot create TensorRT engine cache directory `{}`: {e}",
            root.display()
        );
        return;
    }
    let tmp = root.join(format!(
        ".owners.json.tmp-{}-{}",
        std::process::id(),
        TRASH_COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    if let Err(e) = std::fs::write(&tmp, &json).and_then(|()| std::fs::rename(&tmp, &path)) {
        let _ = std::fs::remove_file(&tmp);
        tracing::warn!(
            cache_meta = %path.display(),
            error = %e,
            "cannot write TensorRT engine cache metadata `{}`: {e}",
            path.display()
        );
    }
}

fn owners_reference(owners: &Owners, sha: &str) -> bool {
    owners.values().any(|shas| shas.contains(sha))
}

/// Update the ownership map from the current registered models (`model_id -> sha256`) and remove
/// cache directories of replaced models: digest `old` is removed when it belonged to the same
/// `model_id` before and is not `new`, not used by any currently registered model (`protected`),
/// and not referenced by another `model_id` in the ownership map.
fn sync_registered(root: &Path, current: &BTreeMap<String, String>, extra_stale: &[String]) {
    let _guard = OWNERS_LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut owners = read_owners(root);
    let protected: BTreeSet<&str> = current.values().map(String::as_str).collect();
    let mut changed = false;
    let mut candidates: BTreeSet<String> = BTreeSet::new();
    for (model_id, sha) in current {
        if !is_sha256_name(sha) {
            continue;
        }
        let old = owners.remove(model_id).unwrap_or_default();
        for old_sha in old {
            if &old_sha != sha {
                candidates.insert(old_sha);
            }
        }
        let now = BTreeSet::from([sha.clone()]);
        if owners.get(model_id) != Some(&now) {
            changed = true;
        }
        owners.insert(model_id.clone(), now);
    }
    candidates.extend(extra_stale.iter().cloned());
    for stale in candidates {
        if protected.contains(stale.as_str()) || owners_reference(&owners, &stale) {
            continue;
        }
        remove_root_cache_dir(root, &stale);
    }
    if changed || owners.is_empty() {
        write_owners(root, &owners);
    }
}

/// Called after startup restore completes with the registered models and any digest discarded
/// while resolving duplicate model store directories for the same `model_id`.
pub fn on_restore_complete(store_dir: &Path, current: &BTreeMap<String, String>, stale_shas: &[String]) {
    if !enabled() {
        return;
    }
    let root = effective_root_warn(store_dir);
    sync_registered(&root, current, stale_shas);
}

/// Called after a model registration succeeds: record that `model_id` uses the cache directory
/// of `sha` and delete cache directories of the digest previously used by the same `model_id`
/// (for example after `UnloadModel` and re-registration, or after a restart), unless another
/// registered or tracked model still uses that digest.
pub fn on_model_registered(
    store_dir: &Path,
    model_id: &str,
    sha: &str,
    current: &BTreeMap<String, String>,
) {
    if !enabled() || !is_sha256_name(sha) {
        return;
    }
    let root = effective_root_warn(store_dir);
    let mut map = current.clone();
    map.insert(model_id.to_string(), sha.to_string());
    sync_registered(&root, &map, &[]);
}

/// Delete cache subdirectories under the effective root whose names are 64-character lowercase
/// hex digests not in `protected` and whose directory mtime is older than the TTL. Non-hex
/// entries (including `owners.json` and temporary files) and symlinks are ignored.
pub fn cleanup_expired(store_dir: &Path, protected: &BTreeSet<String>) {
    if !enabled() {
        return;
    }
    let Some(ttl) = ttl() else { return };
    let root = effective_root_warn(store_dir);
    let Ok(entries) = std::fs::read_dir(&root) else { return };
    let now = SystemTime::now();
    for entry in entries.flatten() {
        let file_name = entry.file_name();
        let Some(name) = file_name.to_str() else { continue };
        if !is_sha256_name(name) || protected.contains(name) {
            continue;
        }
        let path = entry.path();
        let Ok(meta) = std::fs::symlink_metadata(&path) else { continue };
        if !meta.file_type().is_dir() {
            continue;
        }
        let Ok(modified) = meta.modified() else { continue };
        let Ok(age) = now.duration_since(modified) else { continue };
        if age <= ttl {
            continue;
        }
        remove_cache_dir(&root, &path);
    }
}
