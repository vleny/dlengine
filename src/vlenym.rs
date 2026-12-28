use crate::err::{CErr, Code, CResult};
use crate::manifest::{EngineCapabilities, Manifest, Shell, engine_capabilities};
use crate::onnx_check::{self, GraphInfo};
use sha2::{Digest, Sha256};
use std::io::{Cursor, Read, Seek, Write};
use std::path::Path;
use zip::CompressionMethod;

/// Upper bound for `model.onnx` after decompression (matches the README contract).
pub const MAX_ONNX_BYTES: u64 = 4 * 1024 * 1024 * 1024;
/// Upper bound for `manifest.json` (it is a small JSON document).
pub const MAX_MANIFEST_BYTES: u64 = 16 * 1024 * 1024;
/// Upper bound for the declared uncompressed total of `extra/*` entries.
pub const MAX_EXTRA_UNCOMPRESSED_BYTES: u64 = 8 * 1024 * 1024 * 1024;

pub struct Container<R: Read + Seek = Cursor<Vec<u8>>> {
    /// Entries sorted by name; built with fallible allocations only.
    pub entries: Vec<(String, EntryMeta)>,
    archive: zip::ZipArchive<R>,
}

fn lookup_entry<'a>(entries: &'a [(String, EntryMeta)], name: &str) -> Option<&'a EntryMeta> {
    entries.binary_search_by(|(k, _)| k.as_str().cmp(name)).ok().map(|i| &entries[i].1)
}

fn entry_list_oom() -> CErr {
    CErr::new(Code::EngineUnavailable, "out of memory reading package entries")
}

pub struct EntryMeta {
    pub index: usize,
    pub method: u16,
    pub encrypted: bool,
    pub is_symlink: bool,
    pub is_dir: bool,
}

fn valid_entry_name(name: &str) -> bool {
    if name.is_empty() || name.starts_with('/') || name.contains('\\') {
        return false;
    }
    for seg in name.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." {
            return false;
        }
        if seg.contains(':') {
            return false;
        }
    }
    true
}

/// Validate an archive entry name: directory entries (trailing `/`) are checked without the
/// trailing separator so `extra/` is accepted while `extra//`, `extra/./` and `extra/../` are not.
fn valid_zip_entry_name(name: &str, is_dir: bool) -> bool {
    if is_dir {
        if let Some(stripped) = name.strip_suffix('/') {
            return valid_entry_name(stripped);
        }
    }
    valid_entry_name(name)
}

fn top_level_allowed(name: &str) -> bool {
    name == "model.onnx" || name == "manifest.json" || name.starts_with("extra/")
}

struct RawEntry {
    idx: usize,
    name: String,
    method: CompressionMethod,
    encrypted: bool,
    is_symlink: bool,
    size: u64,
}

/// Shared entry-list validation for `open` (LoadModel) and `open_inspect` (InspectModel):
/// duplicate names, UTF-8 names, §2 path rules, top-level whitelist and required entries.
/// Directory entries are validated for naming and then ignored.
fn read_entry_list<R: Read + Seek>(
    archive: zip::ZipArchive<R>,
) -> CResult<(zip::ZipArchive<R>, Vec<RawEntry>)> {
    if archive.has_duplicate_names() {
        return Err(CErr::package("package", "archive contains duplicate entry names"));
    }
    let n = archive.len();
    let mut entries: Vec<RawEntry> =
        crate::alloc::with_capacity(n).map_err(|_| entry_list_oom())?;
    // `has_duplicate_names` above rejects duplicate raw entry names; UTF-8 decoding is
    // injective, so decoded names cannot collide either.
    for idx in 0..n {
        let e = archive
            .by_index_data(idx)
            .map_err(|e| CErr::package("package", format!("cannot read ZIP entry: {e}")))?;
        let name = std::str::from_utf8(e.name_raw())
            .map_err(|_| CErr::package("package", "entry name is not valid UTF-8"))?;
        let is_dir = e.is_dir();
        if !valid_zip_entry_name(name, is_dir) {
            return Err(CErr::package("package", format!("invalid entry name `{name}`")));
        }
        if is_dir {
            // Directory entries are ignored (do not count as files).
            continue;
        }
        if !top_level_allowed(name) {
            return Err(CErr::package("package", format!("undefined top-level entry `{name}`")));
        }
        let mut name_copy = String::new();
        name_copy.try_reserve_exact(name.len()).map_err(|_| entry_list_oom())?;
        name_copy.push_str(name);
        entries.push(RawEntry {
            idx,
            name: name_copy,
            method: e.compression(),
            encrypted: e.encrypted(),
            is_symlink: e.is_symlink(),
            size: e.size(),
        });
    }
    if !entries.iter().any(|e| e.name == "model.onnx") {
        return Err(CErr::package("package", "missing required entry `model.onnx`"));
    }
    if !entries.iter().any(|e| e.name == "manifest.json") {
        return Err(CErr::package("package", "missing required entry `manifest.json`"));
    }
    Ok((archive, entries))
}

fn method_id(method: CompressionMethod) -> Option<u16> {
    match method {
        CompressionMethod::Stored => Some(0),
        CompressionMethod::Deflated => Some(8),
        CompressionMethod::Zstd => Some(93),
        _ => None,
    }
}

impl Container<Cursor<Vec<u8>>> {
    /// LoadModel path: strict container validation (entry list, methods, encryption, symlink,
    /// declared sizes, `model.onnx` must be ZSTD).
    pub fn open(data: Vec<u8>) -> CResult<Self> {
        Self::open_archive(open_zip(Cursor::new(data))?)
    }

    /// InspectModel path (§2.8 upper bound): entry list and §2 path rules only. Compression
    /// methods, encryption, symlinks and declared sizes of `model.onnx` / `extra/*` are not
    /// checked; `manifest.json` readability, CRC and JSON are checked by `inspect_package`.
    pub fn open_inspect(data: Vec<u8>) -> CResult<Self> {
        Self::open_inspect_archive(open_zip(Cursor::new(data))?)
    }
}

impl<R: Read + Seek> Container<R> {
    /// LoadModel path over an already-opened archive or seekable reader (e.g. a `File`): strict
    /// container validation (entry list, methods, encryption, symlink, declared sizes,
    /// `model.onnx` must be ZSTD).
    pub fn open_reader(reader: R) -> CResult<Self> {
        Self::open_archive(open_zip(reader)?)
    }

    /// InspectModel path over an already-opened archive or seekable reader (e.g. a `File`): entry
    /// list and §2 path rules only, reading the ZIP central directory without loading the whole
    /// package into memory.
    pub fn open_inspect_reader(reader: R) -> CResult<Self> {
        Self::open_inspect_archive(open_zip(reader)?)
    }
}

fn open_zip<R: Read + Seek>(reader: R) -> CResult<zip::ZipArchive<R>> {
    zip::ZipArchive::new(reader)
        .map_err(|e| CErr::package("package", format!("not a valid ZIP archive: {e}")))
}

impl<R: Read + Seek> Container<R> {
    /// LoadModel path over an already-opened archive: strict container validation (entry list,
    /// methods, encryption, symlink, declared sizes, `model.onnx` must be ZSTD).
    fn open_archive(archive: zip::ZipArchive<R>) -> CResult<Self> {
        let (archive, raw_entries) = read_entry_list(archive)?;
        let mut entries: Vec<(String, EntryMeta)> =
            crate::alloc::with_capacity(raw_entries.len()).map_err(|_| entry_list_oom())?;
        for r in raw_entries {
            if r.is_symlink {
                return Err(CErr::package("package", format!("entry `{}` is a symbolic link", r.name)));
            }
            if r.encrypted {
                return Err(CErr::package("package", format!("entry `{}` is encrypted", r.name)));
            }
            let Some(method) = method_id(r.method) else {
                return Err(CErr::package(
                    "package",
                    format!("entry `{}` uses unsupported compression method {:?}", r.name, r.method),
                ));
            };
            check_declared_size(&r.name, r.size)?;
            entries.push((
                r.name,
                EntryMeta {
                    index: r.idx,
                    method,
                    encrypted: r.encrypted,
                    is_symlink: r.is_symlink,
                    is_dir: false,
                },
            ));
        }
        entries.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        if lookup_entry(&entries, "model.onnx").is_none_or(|m| m.method != 93) {
            return Err(CErr::package("package", "`model.onnx` must use ZSTD compression"));
        }
        Ok(Self { entries, archive })
    }

    /// InspectModel path over an already-opened archive (§2.8 upper bound): entry list and §2
    /// path rules only. Compression methods, encryption, symlinks and declared sizes of
    /// `model.onnx` / `extra/*` are not checked; `manifest.json` readability, CRC and JSON are
    /// checked by `inspect_package`.
    fn open_inspect_archive(archive: zip::ZipArchive<R>) -> CResult<Self> {
        let (archive, raw_entries) = read_entry_list(archive)?;
        let mut entries: Vec<(String, EntryMeta)> =
            crate::alloc::with_capacity(raw_entries.len()).map_err(|_| entry_list_oom())?;
        for r in raw_entries {
            entries.push((
                r.name,
                EntryMeta {
                    index: r.idx,
                    method: method_id(r.method).unwrap_or(0),
                    encrypted: r.encrypted,
                    is_symlink: r.is_symlink,
                    is_dir: false,
                },
            ));
        }
        entries.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        Ok(Self { entries, archive })
    }
}

impl<R: Read + Seek> Container<R> {
    /// Read one entry fully, refusing entries whose declared uncompressed size exceeds `max`.
    /// The zip reader itself stops decompression at the declared size, so `max` bounds memory
    /// even for a forged archive (a mismatch fails with an IO/CRC error).
    pub fn read_entry_limited(
        &mut self,
        name: &str,
        max: Option<u64>,
    ) -> Result<Vec<u8>, zip::result::ZipError> {
        let idx = match lookup_entry(&self.entries, name) {
            Some(m) => m.index,
            None => return Err(zip::result::ZipError::FileNotFound),
        };
        let mut f = self.archive.by_index(idx)?;
        let declared = f.size();
        if let Some(max) = max {
            if declared > max {
                return Err(zip::result::ZipError::InvalidArchive(std::borrow::Cow::Borrowed(
                    "entry exceeds size limit",
                )));
            }
        }
        // Reserve the declared size up front so decompression never grows the buffer
        // infallibly; the extra byte absorbs the reader's one-past-the-limit probe that
        // detects archives whose actual size exceeds the declared size.
        let cap = usize::try_from(declared)
            .ok()
            .and_then(|n| n.checked_add(1))
            .ok_or_else(zip_oom_error)?;
        let mut buf = crate::alloc::with_capacity::<u8>(cap).map_err(|_| zip_oom_error())?;
        f.read_to_end(&mut buf)?;
        Ok(buf)
    }
}

fn zip_oom_error() -> zip::result::ZipError {
    zip::result::ZipError::Io(std::io::Error::new(
        std::io::ErrorKind::OutOfMemory,
        "out of memory reading package entry",
    ))
}

/// True when a zip error is a failed allocation rather than a malformed archive.
fn is_oom_zip(e: &zip::result::ZipError) -> bool {
    matches!(e, zip::result::ZipError::Io(io) if io.kind() == std::io::ErrorKind::OutOfMemory)
}

/// Reject entries whose declared uncompressed size exceeds the per-kind limits.
fn check_declared_size(name: &str, size: u64) -> CResult<()> {
    let limit = if name == "model.onnx" {
        MAX_ONNX_BYTES
    } else if name == "manifest.json" {
        MAX_MANIFEST_BYTES
    } else {
        MAX_EXTRA_UNCOMPRESSED_BYTES
    };
    if size > limit {
        return Err(CErr::package("package", format!("entry `{name}` is too large")));
    }
    Ok(())
}

pub struct InspectedPackage {
    pub family: String,
    pub task_type: String,
    pub task: crate::manifest::Task,
    pub profile_version: String,
}

/// InspectModel: manifest only, profile resolution only (no profile_data / graph validation).
pub fn inspect_package(data: Vec<u8>) -> CResult<InspectedPackage> {
    inspect_package_with_caps(data, Some(engine_capabilities()))
}

/// Like [`inspect_package`], checking the engine-declared `supported_profiles` when `caps` is
/// provided (`UNSUPPORTED_PROFILE` after `UNKNOWN_PROFILE`).
pub fn inspect_package_with_caps(
    data: Vec<u8>,
    caps: Option<&EngineCapabilities>,
) -> CResult<InspectedPackage> {
    inspect_package_reader_with_caps(Cursor::new(data), caps)
}

/// InspectModel over any seekable source (e.g. a `File`): reads only the ZIP central directory
/// and `manifest.json`, so memory use is independent of the package size.
pub fn inspect_package_reader<R: Read + Seek>(reader: R) -> CResult<InspectedPackage> {
    inspect_package_reader_with_caps(reader, Some(engine_capabilities()))
}

/// Like [`inspect_package_reader`], validating Profile support against `caps` when provided.
pub fn inspect_package_reader_with_caps<R: Read + Seek>(
    reader: R,
    caps: Option<&EngineCapabilities>,
) -> CResult<InspectedPackage> {
    let mut c = Container::open_inspect_reader(reader)?;
    let manifest_bytes = c
        .read_entry_limited("manifest.json", Some(MAX_MANIFEST_BYTES))
        .map_err(|e| {
            if is_oom_zip(&e) {
                CErr::new(Code::EngineUnavailable, "out of memory reading manifest.json")
            } else {
                CErr::package("package", format!("cannot read manifest.json: {e}"))
            }
        })?;
    let v: serde_json::Value = serde_json::from_slice(&manifest_bytes)
        .map_err(|e| CErr::package("manifest", format!("manifest.json is not valid JSON: {e}")))?;
    let shell: Shell = crate::manifest::parse_shell(&v)?;
    let task = crate::manifest::resolve_profile_with_caps(&shell, caps)?;
    Ok(InspectedPackage {
        family: shell.family,
        task_type: shell.task_type,
        task,
        profile_version: shell.profile_version,
    })
}

pub struct LoadedPackage {
    pub manifest: Manifest,
    pub graph: GraphInfo,
    pub model_onnx: Vec<u8>,
    pub model_sha256: String,
}

/// LoadModel synchronous validation: container, manifest, profile resolution, profile data,
/// model.sha256, ONNX graph structure and cross-validation.
pub fn load_package(data: Vec<u8>) -> CResult<LoadedPackage> {
    load_package_with_caps(data, Some(engine_capabilities()))
}

/// Like [`load_package`], validating Profile support and the default-domain opset range
/// against `caps` when provided (`UNSUPPORTED_PROFILE` / `UNSUPPORTED_OPSET`).
pub fn load_package_with_caps(
    data: Vec<u8>,
    caps: Option<&EngineCapabilities>,
) -> CResult<LoadedPackage> {
    load_package_impl(open_zip(Cursor::new(data))?, None, caps)
}

/// Run the same validation as [`load_package`] over borrowed archive bytes, trusting a
/// caller-computed `model.onnx` SHA-256 (used by the packer, which hashed the source model and
/// produced the archive itself), so the caller keeps ownership of its archive buffer.
pub fn validate_package_with_sha(data: &[u8], onnx_sha256: &str) -> CResult<()> {
    load_package_impl(open_zip(Cursor::new(data))?, Some(onnx_sha256), Some(engine_capabilities()))
        .map(|_| ())
}

/// Read `manifest.json`, validate the manifest shell and resolve the Profile (including the
/// engine capability check). Profile-specific validation happens after the ONNX opset check.
fn read_shell_and_profile<R: Read + Seek>(
    c: &mut Container<R>,
    caps: Option<&EngineCapabilities>,
) -> CResult<(Shell, crate::manifest::Task)> {
    let manifest_bytes = c
        .read_entry_limited("manifest.json", Some(MAX_MANIFEST_BYTES))
        .map_err(|e| {
            if is_oom_zip(&e) {
                CErr::new(Code::EngineUnavailable, "out of memory reading manifest.json")
            } else {
                CErr::package("package", format!("cannot read manifest.json: {e}"))
            }
        })?;
    let v: serde_json::Value = serde_json::from_slice(&manifest_bytes)
        .map_err(|e| CErr::package("manifest", format!("manifest.json is not valid JSON: {e}")))?;
    let shell = crate::manifest::parse_shell(&v)?;
    let task = crate::manifest::resolve_profile_with_caps(&shell, caps)?;
    Ok((shell, task))
}

fn load_package_impl<R: Read + Seek>(
    archive: zip::ZipArchive<R>,
    known_onnx_sha256: Option<&str>,
    caps: Option<&EngineCapabilities>,
) -> CResult<LoadedPackage> {
    let mut c = Container::open_archive(archive)?;
    let (shell, task) = read_shell_and_profile(&mut c, caps)?;
    let model_onnx = c
        .read_entry_limited("model.onnx", Some(MAX_ONNX_BYTES))
        .map_err(|e| {
            if is_oom_zip(&e) {
                CErr::new(Code::EngineUnavailable, "out of memory decompressing model.onnx")
            } else {
                CErr::package("package", format!("cannot decompress model.onnx: {e}"))
            }
        })?;
    // The archive bytes are no longer needed once `model.onnx` is extracted.
    drop(c);

    if model_onnx.len() as u64 > MAX_ONNX_BYTES {
        return Err(CErr::package("package", "model.onnx is too large"));
    }

    let digest = match known_onnx_sha256 {
        Some(sha) => sha.to_string(),
        None => {
            let mut hasher = Sha256::new();
            hasher.update(&model_onnx);
            hex::encode(hasher.finalize())
        }
    };
    if digest != shell.model_sha256 {
        return Err(CErr::package(
            "model.sha256",
            format!("model.sha256 mismatch: manifest {}, actual {digest}", shell.model_sha256),
        ));
    }

    // Order per inference-protocol §2.1: ONNX graph structure and engine opset range, then
    // Profile-specific data contract and tensor validation.
    let raw = onnx_check::parse_onnx_raw(&model_onnx, &shell.inputs, &shell.outputs, caps)?;
    let manifest = crate::manifest::validate_profile(&shell, task)?;
    let graph = onnx_check::finish_graph(raw, &manifest)?;
    onnx_check::check_precision_supported(&graph, caps)?;
    Ok(LoadedPackage { manifest, graph, model_onnx, model_sha256: digest })
}

pub struct StreamedPackage {
    pub manifest: Manifest,
    pub graph: GraphInfo,
    pub model_sha256: String,
}

fn onnx_decompress_zip_error(e: &zip::result::ZipError) -> CErr {
    if is_oom_zip(e) {
        CErr::new(Code::EngineUnavailable, "out of memory decompressing model.onnx")
    } else {
        CErr::package("package", format!("cannot decompress model.onnx: {e}"))
    }
}

/// LoadModel path over an already-opened seekable source (e.g. a `File`): same container,
/// manifest and `model.sha256` checks as [`load_package`], but `model.onnx` is decompressed in
/// fixed-size chunks into `dest` while the same bytes are hashed and decoded. Neither the
/// package nor the full model is held in memory.
pub fn load_package_stream<R: Read + Seek>(reader: R, dest: &Path) -> CResult<StreamedPackage> {
    load_package_stream_with_caps(reader, dest, Some(engine_capabilities()))
}

/// Like [`load_package_stream`], validating Profile support and the default-domain opset range
/// against `caps` when provided.
pub fn load_package_stream_with_caps<R: Read + Seek>(
    reader: R,
    dest: &Path,
    caps: Option<&EngineCapabilities>,
) -> CResult<StreamedPackage> {
    let mut c = Container::open_reader(reader)?;
    let (shell, task) = read_shell_and_profile(&mut c, caps)?;
    let idx = lookup_entry(&c.entries, "model.onnx")
        .map(|m| m.index)
        .ok_or_else(|| CErr::package("package", "missing required entry `model.onnx`"))?;
    let persist_err = |e: std::io::Error| {
        CErr::new(Code::EngineUnavailable, format!("cannot persist model package: {e}"))
    };
    let mut out = std::fs::File::create(dest).map_err(persist_err)?;
    let onnx_check::ParsedRawOnnxFile { graph: raw_graph, sha256: digest } = {
        let mut f = c.archive.by_index(idx).map_err(|e| onnx_decompress_zip_error(&e))?;
        let declared = f.size();
        if declared > MAX_ONNX_BYTES {
            return Err(CErr::package("package", "model.onnx is too large"));
        }
        let read_err = |e| onnx_decompress_zip_error(&zip::result::ZipError::Io(e));
        let mut total = 0u64;
        let parsed = onnx_check::parse_onnx_raw_stream(
            &mut f,
            declared,
            &shell.inputs,
            &shell.outputs,
            caps,
            read_err,
            |chunk| {
                total += chunk.len() as u64;
                if total > MAX_ONNX_BYTES {
                    return Err(CErr::package("package", "model.onnx is too large"));
                }
                out.write_all(chunk).map_err(persist_err)
            },
        )?;
        // A bounded Buf can end before the ZIP reader sees EOF. Probe with a nonempty
        // buffer to trigger CRC verification and reject any undeclared output.
        if total != declared || f.read(&mut [0u8; 1]).map_err(read_err)? != 0 {
            return Err(CErr::package("package", "model.onnx size differs from its declared uncompressed size"));
        }
        parsed
    };
    out.sync_all().map_err(persist_err)?;
    drop(out);
    drop(c);
    if digest != shell.model_sha256 {
        return Err(CErr::package(
            "model.sha256",
            format!("model.sha256 mismatch: manifest {}, actual {digest}", shell.model_sha256),
        ));
    }
    let manifest = crate::manifest::validate_profile(&shell, task)?;
    let graph = raw_graph.and_then(|raw| {
        let g = onnx_check::finish_graph(raw, &manifest)?;
        onnx_check::check_precision_supported(&g, caps)?;
        Ok(g)
    })?;
    Ok(StreamedPackage { manifest, graph, model_sha256: digest })
}

