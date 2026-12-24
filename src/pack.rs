//! Offline `.vlenym` model package builder (`dlengine pack`).
//!
//! Packs a local `model.onnx` and `manifest.json` into a spec-compliant `.vlenym` archive
//! (`model.onnx` ZSTD-compressed, `manifest.json` stored), then re-validates the produced bytes
//! with the same checks as `LoadModel` (`vlenym::load_package`). Fully offline: no ONNX Runtime
//! loading, no network access.

use crate::cli::PackArgs;
use crate::engine;
use crate::vlenym;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::io::{Cursor, Write};
use std::path::{Path, PathBuf};
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipWriter};

/// Check that the manifest declares the actual SHA-256 of `model.onnx`. Returns the expected
/// value as declared in the manifest so the caller can report both values on mismatch.
pub fn validate_manifest_sha256(manifest: &Value, actual_sha256: &str) -> Result<(), String> {
    let declared = manifest
        .get("model")
        .and_then(|m| m.get("sha256"))
        .and_then(|s| s.as_str());
    match declared {
        Some(sha) if sha == actual_sha256 => Ok(()),
        Some(sha) => Err(format!(
            "manifest model.sha256 mismatch: manifest declares {sha}, actual model.onnx SHA-256 is {actual_sha256}"
        )),
        None => Err(format!(
            "manifest is missing model.sha256; set it to the actual model.onnx SHA-256 {actual_sha256}"
        )),
    }
}

/// Build the `.vlenym` archive bytes from the ONNX model and manifest JSON bytes.
pub fn build_package(onnx: &[u8], manifest_json: &[u8]) -> Result<Vec<u8>, String> {
    let mut w = ZipWriter::new(Cursor::new(Vec::new()));
    let onnx_opts = SimpleFileOptions::default()
        .compression_method(CompressionMethod::Zstd)
        .large_file(onnx.len() as u64 >= u32::MAX as u64);
    w.start_file("model.onnx", onnx_opts)
        .map_err(|e| format!("cannot add model.onnx to archive: {e}"))?;
    w.write_all(onnx)
        .map_err(|e| format!("cannot write model.onnx to archive: {e}"))?;
    let manifest_opts = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
    w.start_file("manifest.json", manifest_opts)
        .map_err(|e| format!("cannot add manifest.json to archive: {e}"))?;
    w.write_all(manifest_json)
        .map_err(|e| format!("cannot write manifest.json to archive: {e}"))?;
    let cursor = w.finish().map_err(|e| format!("cannot finish archive: {e}"))?;
    Ok(cursor.into_inner())
}

fn sha256_hex(data: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(data);
    hex::encode(hasher.finalize())
}

fn read_limited(path: &Path, max: u64, what: &str) -> Result<Vec<u8>, String> {
    use std::io::Read;
    let meta = std::fs::metadata(path)
        .map_err(|e| format!("cannot read {what} `{}`: {e}", path.display()))?;
    if !meta.is_file() {
        return Err(format!("{what} `{}` is not a regular file", path.display()));
    }
    if meta.len() > max {
        return Err(format!("{what} `{}` exceeds the {max} byte limit", path.display()));
    }
    let mut f = std::fs::File::open(path)
        .map_err(|e| format!("cannot read {what} `{}`: {e}", path.display()))?;
    let declared = usize::try_from(meta.len()).map_err(|_| {
        format!("out of memory reading {what} `{}`", path.display())
    })?;
    let mut buf: Vec<u8> = crate::alloc::with_capacity(declared).map_err(|_| {
        format!("out of memory reading {what} `{}`", path.display())
    })?;
    let mut chunk = [0u8; 64 * 1024];
    loop {
        let n = f
            .read(&mut chunk)
            .map_err(|e| format!("cannot read {what} `{}`: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        if (buf.len() as u64).saturating_add(n as u64) > max {
            return Err(format!("{what} `{}` exceeds the {max} byte limit", path.display()));
        }
        buf.try_reserve(n).map_err(|_| {
            format!("out of memory reading {what} `{}`", path.display())
        })?;
        buf.extend_from_slice(&chunk[..n]);
    }
    Ok(buf)
}

/// Validate inputs and produce the package bytes without touching the filesystem for output.
pub fn pack_bytes(onnx: &[u8], manifest_json: &[u8]) -> Result<Vec<u8>, String> {
    let actual = sha256_hex(onnx);
    pack_bytes_with_sha(onnx, manifest_json, &actual)
}

/// Like [`pack_bytes`] but reuses the caller-computed `model.onnx` SHA-256 instead of hashing the
/// model again.
pub fn pack_bytes_with_sha(
    onnx: &[u8],
    manifest_json: &[u8],
    actual_sha256: &str,
) -> Result<Vec<u8>, String> {
    let manifest: Value = serde_json::from_slice(manifest_json)
        .map_err(|e| format!("manifest is not valid JSON: {e}"))?;
    if !manifest.is_object() {
        return Err("manifest must be a JSON object".to_string());
    }
    validate_manifest_sha256(&manifest, actual_sha256)?;
    let bytes = build_package(onnx, manifest_json)?;
    // Re-validate the produced archive with the same checks as LoadModel so a successful pack
    // is guaranteed loadable. The SHA-256 was computed from the same `onnx` bytes just packed,
    // so validation reuses it and borrows the archive buffer without cloning.
    vlenym::validate_package_with_sha(&bytes, actual_sha256).map_err(|e| {
        format!(
            "generated package failed validation: {}: {}",
            e.code.proto().as_str_name(),
            e.message
        )
    })?;
    Ok(bytes)
}

fn same_file(a: &Path, b: &Path) -> bool {
    match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        (Ok(x), Ok(y)) => x == y,
        _ => a == b,
    }
}

/// Run the `pack` subcommand and return the process exit code: 0 on success, 1 on validation or
/// IO failure (2 is reserved for clap argument errors).
pub fn run(args: &PackArgs) -> i32 {
    match run_inner(args) {
        Ok((bytes, sha)) => {
            println!(
                "packed {}: {} bytes (model.onnx sha256={})",
                args.output.display(),
                bytes.len(),
                sha
            );
            0
        }
        Err(e) => {
            eprintln!("dlengine: {e}");
            1
        }
    }
}

fn run_inner(args: &PackArgs) -> Result<(Vec<u8>, String), String> {
    let output: PathBuf = args.output.clone();
    if same_file(&output, &args.onnx) || same_file(&output, &args.manifest) {
        return Err("output path must differ from the input --onnx and --manifest files".to_string());
    }
    let onnx = read_limited(&args.onnx, vlenym::MAX_ONNX_BYTES, "ONNX model")?;
    let manifest = read_limited(&args.manifest, vlenym::MAX_MANIFEST_BYTES, "manifest")?;
    let sha = sha256_hex(&onnx);
    let bytes = pack_bytes_with_sha(&onnx, &manifest, &sha)?;
    if bytes.len() as u64 > engine::MAX_PACKAGE_BYTES {
        return Err("generated package exceeds the 4 GiB package limit".to_string());
    }
    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("cannot create output directory `{}`: {e}", parent.display()))?;
        }
    }
    let tmp = output.with_file_name(format!(
        ".{}.tmp-{}-{}",
        output.file_name().and_then(|s| s.to_str()).unwrap_or("package.vlenym"),
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    if let Err(e) = std::fs::write(&tmp, &bytes) {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("cannot write package `{}`: {e}", output.display()));
    }
    if let Err(e) = std::fs::rename(&tmp, &output) {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("cannot write package `{}`: {e}", output.display()));
    }
    Ok((bytes, sha))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha_check_requires_matching_declared_value() {
        let ok = serde_json::json!({"model": {"sha256": "abc"}});
        assert!(validate_manifest_sha256(&ok, "abc").is_ok());
        let mismatch = validate_manifest_sha256(&ok, "def").unwrap_err();
        assert!(mismatch.contains("abc") && mismatch.contains("def"), "{mismatch}");
        let missing = serde_json::json!({"model": {}});
        let err = validate_manifest_sha256(&missing, "abc").unwrap_err();
        assert!(err.contains("missing model.sha256") && err.contains("abc"), "{err}");
    }

    #[test]
    fn built_package_has_expected_entries_and_methods() {
        let onnx = b"not-a-real-onnx";
        let manifest = br#"{"model":{"sha256":"x"}}"#;
        let bytes = build_package(onnx, manifest).unwrap();
        let mut archive = zip::ZipArchive::new(Cursor::new(bytes)).unwrap();
        assert_eq!(archive.len(), 2);
        let mut names = Vec::new();
        for i in 0..archive.len() {
            let f = archive.by_index(i).unwrap();
            let name = f.name().unwrap().to_string();
            if name == "model.onnx" {
                assert_eq!(f.compression(), CompressionMethod::Zstd);
            } else {
                assert_eq!(name, "manifest.json");
                assert_eq!(f.compression(), CompressionMethod::Stored);
            }
            names.push(name);
        }
        assert!(names.contains(&"model.onnx".to_string()));
        assert!(names.contains(&"manifest.json".to_string()));
    }

    #[test]
    fn sha256_hex_matches_known_vector() {
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }
}
