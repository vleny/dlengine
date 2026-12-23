use crate::err::{CErr, CResult};
use crate::manifest::{Manifest, Shell};
use crate::onnx_check::{self, GraphInfo};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{Cursor, Read};
use zip::CompressionMethod;

/// Upper bound for `model.onnx` after decompression (matches the README contract).
pub const MAX_ONNX_BYTES: u64 = 4 * 1024 * 1024 * 1024;
/// Upper bound for `manifest.json` (it is a small JSON document).
pub const MAX_MANIFEST_BYTES: u64 = 16 * 1024 * 1024;
/// Upper bound for the declared uncompressed total of `extra/*` entries.
pub const MAX_EXTRA_UNCOMPRESSED_BYTES: u64 = 8 * 1024 * 1024 * 1024;

pub struct Container {
    pub entries: BTreeMap<String, EntryMeta>,
    archive: zip::ZipArchive<Cursor<Vec<u8>>>,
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

impl Container {
    /// Open the ZIP container and validate the entry list (both InspectModel and LoadModel).
    pub fn open(data: Vec<u8>) -> CResult<Self> {
        let archive = zip::ZipArchive::new(Cursor::new(data))
            .map_err(|e| CErr::package("package", format!("not a valid ZIP archive: {e}")))?;
        if archive.has_duplicate_names() {
            return Err(CErr::package("package", "archive contains duplicate entry names"));
        }
        let n = archive.len();
        let mut entries: BTreeMap<String, EntryMeta> = BTreeMap::new();
        let mut seen_raw: BTreeSet<Vec<u8>> = BTreeSet::new();
        for idx in 0..n {
            let e = archive
                .by_index_data(idx)
                .map_err(|e| CErr::package("package", format!("cannot read ZIP entry: {e}")))?;
            let raw = e.name_raw().to_vec();
            if !seen_raw.insert(raw.clone()) {
                return Err(CErr::package("package", "archive contains duplicate entry names"));
            }
            let name = std::str::from_utf8(&raw)
                .map_err(|_| CErr::package("package", "entry name is not valid UTF-8"))?
                .to_string();
            let is_symlink = e.is_symlink();
            if e.is_dir() {
                // Directory entries are ignored (do not count as files), but their names still
                // must obey the entry-name rules and not hide path traversal or reserved names.
                if !valid_entry_name(&name) {
                    return Err(CErr::package("package", format!("invalid entry name `{name}`")));
                }
                continue;
            }
            if name != "model.onnx" && name != "manifest.json" && !name.starts_with("extra/") {
                return Err(CErr::package("package", format!("undefined top-level entry `{name}`")));
            }
            if !valid_entry_name(&name) {
                return Err(CErr::package("package", format!("invalid entry name `{name}`")));
            }
            if is_symlink {
                return Err(CErr::package("package", format!("entry `{name}` is a symbolic link")));
            }
            if e.encrypted() {
                return Err(CErr::package("package", format!("entry `{name}` is encrypted")));
            }
            let method = match e.compression() {
                CompressionMethod::Stored => 0u16,
                CompressionMethod::Deflated => 8u16,
                CompressionMethod::Zstd => 93u16,
                other => {
                    return Err(CErr::package(
                        "package",
                        format!("entry `{name}` uses unsupported compression method {other:?}"),
                    ))
                }
            };
            check_declared_size(&name, e.size())?;
            entries.insert(
                name,
                EntryMeta { index: idx, method, encrypted: e.encrypted(), is_symlink, is_dir: false },
            );
        }
        if !entries.contains_key("model.onnx") {
            return Err(CErr::package("package", "missing required entry `model.onnx`"));
        }
        if !entries.contains_key("manifest.json") {
            return Err(CErr::package("package", "missing required entry `manifest.json`"));
        }
        // methods per entry kind
        if entries["model.onnx"].method != 93 {
            return Err(CErr::package("package", "`model.onnx` must use ZSTD compression"));
        }
        for (name, meta) in &entries {
            if matches!(meta.method, 0 | 8 | 93) {
                continue;
            }
            return Err(CErr::package(
                "package",
                format!("entry `{name}` uses unsupported compression method {}", meta.method),
            ));
        }
        Ok(Self { entries, archive })
    }

    /// InspectModel path: entry-name rules only; compression methods and encryption are not checked.
    pub fn open_inspect(data: Vec<u8>) -> CResult<Self> {
        // Accept any compression method for inspect, so filter out errors raised by the strict open.
        let archive = zip::ZipArchive::new(Cursor::new(data))
            .map_err(|e| CErr::package("package", format!("not a valid ZIP archive: {e}")))?;
        if archive.has_duplicate_names() {
            return Err(CErr::package("package", "archive contains duplicate entry names"));
        }
        let n = archive.len();
        let mut entries: BTreeMap<String, EntryMeta> = BTreeMap::new();
        let mut seen_raw: BTreeSet<Vec<u8>> = BTreeSet::new();
        for idx in 0..n {
            let e = archive
                .by_index_data(idx)
                .map_err(|e| CErr::package("package", format!("cannot read ZIP entry: {e}")))?;
            let raw = e.name_raw().to_vec();
            if !seen_raw.insert(raw.clone()) {
                return Err(CErr::package("package", "archive contains duplicate entry names"));
            }
            let name = std::str::from_utf8(&raw)
                .map_err(|_| CErr::package("package", "entry name is not valid UTF-8"))?
                .to_string();
            if e.is_dir() {
                if !valid_entry_name(&name) {
                    return Err(CErr::package("package", format!("invalid entry name `{name}`")));
                }
                continue;
            }
            if name != "model.onnx" && name != "manifest.json" && !name.starts_with("extra/") {
                return Err(CErr::package("package", format!("undefined top-level entry `{name}`")));
            }
            if !valid_entry_name(&name) {
                return Err(CErr::package("package", format!("invalid entry name `{name}`")));
            }
            if e.is_symlink() {
                return Err(CErr::package("package", format!("entry `{name}` is a symbolic link")));
            }
            check_declared_size(&name, e.size())?;
            entries.insert(
                name,
                EntryMeta {
                    index: idx,
                    method: 0,
                    encrypted: e.encrypted(),
                    is_symlink: false,
                    is_dir: false,
                },
            );
        }
        if !entries.contains_key("model.onnx") {
            return Err(CErr::package("package", "missing required entry `model.onnx`"));
        }
        if !entries.contains_key("manifest.json") {
            return Err(CErr::package("package", "missing required entry `manifest.json`"));
        }
        Ok(Self { entries, archive })
    }

    /// Read one entry fully, refusing entries whose declared uncompressed size exceeds `max`.
    /// The zip reader itself stops decompression at the declared size, so `max` bounds memory
    /// even for a forged archive (a mismatch fails with an IO/CRC error).
    pub fn read_entry_limited(
        &mut self,
        name: &str,
        max: Option<u64>,
    ) -> Result<Vec<u8>, zip::result::ZipError> {
        let idx = match self.entries.get(name) {
            Some(m) => m.index,
            None => return Err(zip::result::ZipError::FileNotFound),
        };
        let mut f = self.archive.by_index(idx)?;
        if let Some(max) = max {
            if f.size() > max {
                return Err(zip::result::ZipError::InvalidArchive(std::borrow::Cow::Borrowed(
                    "entry exceeds size limit",
                )));
            }
        }
        let mut buf = Vec::with_capacity((f.size() as usize).min(16 * 1024 * 1024));
        f.read_to_end(&mut buf)?;
        Ok(buf)
    }

    /// Consume the container and return the archive's raw bytes.
    pub fn into_bytes(self) -> Vec<u8> {
        self.archive.into_inner().into_inner()
    }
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
    let mut c = Container::open_inspect(data)?;
    let manifest_bytes = c
        .read_entry_limited("manifest.json", Some(MAX_MANIFEST_BYTES))
        .map_err(|e| CErr::package("package", format!("cannot read manifest.json: {e}")))?;
    let v: serde_json::Value = serde_json::from_slice(&manifest_bytes)
        .map_err(|e| CErr::package("manifest", format!("manifest.json is not valid JSON: {e}")))?;
    let shell: Shell = crate::manifest::parse_shell(&v)?;
    let task = crate::manifest::resolve_profile(&shell)?;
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
    pub package_bytes: Vec<u8>,
    pub model_sha256: String,
}

/// LoadModel synchronous validation: container, manifest, profile resolution, profile data,
/// model.sha256, ONNX graph structure and cross-validation.
pub fn load_package(data: Vec<u8>) -> CResult<LoadedPackage> {
    let mut c = Container::open(data)?;
    let manifest_bytes = c
        .read_entry_limited("manifest.json", Some(MAX_MANIFEST_BYTES))
        .map_err(|e| CErr::package("package", format!("cannot read manifest.json: {e}")))?;
    let v: serde_json::Value = serde_json::from_slice(&manifest_bytes)
        .map_err(|e| CErr::package("manifest", format!("manifest.json is not valid JSON: {e}")))?;
    let shell = crate::manifest::parse_shell(&v)?;
    let task = crate::manifest::resolve_profile(&shell)?;
    let manifest = crate::manifest::validate_profile(&shell, task)?;

    // model.sha256 entry must exist according to model.file and be "model.onnx"
    if manifest.model_file != "model.onnx" {
        return Err(CErr::package("model.file", "model.file must be \"model.onnx\""));
    }
    let model_onnx = c
        .read_entry_limited("model.onnx", Some(MAX_ONNX_BYTES))
        .map_err(|e| CErr::package("package", format!("cannot decompress model.onnx: {e}")))?;

    if model_onnx.len() as u64 > MAX_ONNX_BYTES {
        return Err(CErr::package("package", "model.onnx is too large"));
    }

    let mut hasher = Sha256::new();
    hasher.update(&model_onnx);
    let digest = hex::encode(hasher.finalize());
    if digest != manifest.model_sha256 {
        return Err(CErr::package(
            "model.sha256",
            format!("model.sha256 mismatch: manifest {}, actual {digest}", manifest.model_sha256),
        ));
    }

    let graph = onnx_check::parse_onnx(&model_onnx, &manifest)?;
    // Hand the original archive bytes back without an extra copy of the whole package.
    let package_bytes = c.into_bytes();
    Ok(LoadedPackage { manifest, graph, model_onnx, package_bytes, model_sha256: digest })
}

