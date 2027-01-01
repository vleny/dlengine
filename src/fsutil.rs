//! Atomic file replacement helpers shared by model persistence and packaging.

use std::sync::atomic::{AtomicU64, Ordering};

static TMP_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Write `data` to a temporary sibling file and rename it into place. With `sync`, the file is
/// flushed to disk before the rename. On failure the temporary file is removed.
pub fn write_atomic_inner(path: &std::path::Path, data: &[u8], sync: bool) -> std::io::Result<()> {
    let tmp = path.with_file_name(format!(
        ".{}.tmp-{}-{}",
        path.file_name().and_then(|s| s.to_str()).unwrap_or("f"),
        std::process::id(),
        TMP_COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    let result = (|| -> std::io::Result<()> {
        use std::io::Write;
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(data)?;
        if sync {
            f.sync_all()?;
        }
        drop(f);
        std::fs::rename(&tmp, path)
    })();
    if result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    result
}

/// Atomic write flushed to disk before the rename.
pub fn write_atomic(path: &std::path::Path, data: &[u8]) -> std::io::Result<()> {
    write_atomic_inner(path, data, true)
}

/// Atomic write without an fsync; the rename itself is the commit point.
pub fn write_atomic_unsynced(path: &std::path::Path, data: &[u8]) -> std::io::Result<()> {
    write_atomic_inner(path, data, false)
}
