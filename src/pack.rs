//! Offline `.vlenym` model package builder (`dlengine pack`).
//!
//! Packs a local `model.onnx` into a spec-compliant `.vlenym` archive (`model.onnx` ZSTD-compressed,
//! `manifest.json` stored), presetting manifest fields from ONNX metadata and graph shapes when no
//! `--manifest` is given, asking interactively for anything still missing, and re-validating the
//! produced bytes with the same checks as `LoadModel` (`vlenym::load_package`). Fully offline: no
//! ONNX Runtime loading, no network access.

use crate::cli::PackArgs;
use crate::engine;
use crate::err::CErr;
use crate::manifest::{self, ColorFormat, Task};
use crate::manifest::Precision;
use crate::onnx_check::{self, Dim, ExtractedOnnx, FLOAT32, TensorInfo};
use crate::vlenym;
use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{Cursor, IsTerminal, Write};
use std::path::{Path, PathBuf};
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipWriter};

const MAX_KEYPOINTS: usize = 10_000;
const COCO17_KEYPOINTS: [&str; 17] = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
];

/// Check that the manifest declares the actual SHA-256 of `model.onnx`. Returns the expected
/// value as declared in the manifest so the caller can report both values on mismatch.
pub fn validate_manifest_sha256(manifest: &Value, actual_sha256: &str) -> Result<(), String> {
    let declared = manifest.get("model").and_then(|m| m.get("sha256")).and_then(|s| s.as_str());
    match declared {
        Some(sha) if sha == actual_sha256 => Ok(()),
        Some(sha) => Err(format!(
            "manifest model.sha256 mismatch: manifest declares {sha}, actual model.onnx SHA-256 is {actual_sha256}"
        )),
        None => {
            Err(format!("manifest is missing model.sha256; set it to the actual model.onnx SHA-256 {actual_sha256}"))
        }
    }
}

/// Build the `.vlenym` archive bytes from the ONNX model and manifest JSON bytes.
pub fn build_package(onnx: &[u8], manifest_json: &[u8]) -> Result<Vec<u8>, String> {
    let mut w = ZipWriter::new(Cursor::new(Vec::new()));
    let onnx_opts = SimpleFileOptions::default()
        .compression_method(CompressionMethod::Zstd)
        .large_file(onnx.len() as u64 >= u32::MAX as u64);
    w.start_file("model.onnx", onnx_opts).map_err(|e| format!("cannot add model.onnx to archive: {e}"))?;
    w.write_all(onnx).map_err(|e| format!("cannot write model.onnx to archive: {e}"))?;
    let manifest_opts = SimpleFileOptions::default().compression_method(CompressionMethod::Stored);
    w.start_file("manifest.json", manifest_opts).map_err(|e| format!("cannot add manifest.json to archive: {e}"))?;
    w.write_all(manifest_json).map_err(|e| format!("cannot write manifest.json to archive: {e}"))?;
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
    let meta = std::fs::metadata(path).map_err(|e| format!("cannot read {what} `{}`: {e}", path.display()))?;
    if !meta.is_file() {
        return Err(format!("{what} `{}` is not a regular file", path.display()));
    }
    if meta.len() > max {
        return Err(format!("{what} `{}` exceeds the {max} byte limit", path.display()));
    }
    let mut f = std::fs::File::open(path).map_err(|e| format!("cannot read {what} `{}`: {e}", path.display()))?;
    let declared =
        usize::try_from(meta.len()).map_err(|_| format!("out of memory reading {what} `{}`", path.display()))?;
    let mut buf: Vec<u8> = crate::alloc::with_capacity(declared)
        .map_err(|_| format!("out of memory reading {what} `{}`", path.display()))?;
    let mut chunk = [0u8; 64 * 1024];
    loop {
        let n = f.read(&mut chunk).map_err(|e| format!("cannot read {what} `{}`: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        if (buf.len() as u64).saturating_add(n as u64) > max {
            return Err(format!("{what} `{}` exceeds the {max} byte limit", path.display()));
        }
        if buf.capacity() - buf.len() < n {
            buf.try_reserve(n).map_err(|_| format!("out of memory reading {what} `{}`", path.display()))?;
        }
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
pub fn pack_bytes_with_sha(onnx: &[u8], manifest_json: &[u8], actual_sha256: &str) -> Result<Vec<u8>, String> {
    let manifest: Value =
        serde_json::from_slice(manifest_json).map_err(|e| format!("manifest is not valid JSON: {e}"))?;
    if !manifest.is_object() {
        return Err("manifest must be a JSON object".to_string());
    }
    validate_manifest_sha256(&manifest, actual_sha256)?;
    let bytes = build_package(onnx, manifest_json)?;
    // Re-validate the produced archive with the same checks as LoadModel so a successful pack
    // is guaranteed loadable. The SHA-256 was computed from the same `onnx` bytes just packed,
    // so validation reuses it and borrows the archive buffer without cloning.
    vlenym::validate_package_with_sha(&bytes, actual_sha256)
        .map_err(|e| format!("generated package failed validation: {}", describe_cerr(&e)))?;
    Ok(bytes)
}

fn describe_cerr(e: &CErr) -> String {
    let mut msg = format!("{}: {}", e.code.proto().as_str_name(), e.message);
    if let Some(p) = &e.field_path {
        msg.push_str(&format!(" (field `{p}`)"));
    }
    msg
}

fn same_file(a: &Path, b: &Path) -> bool {
    match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        (Ok(x), Ok(y)) => x == y,
        _ => a == b,
    }
}

fn default_output(onnx: &Path) -> PathBuf {
    let mut p = onnx.to_path_buf();
    p.set_extension("vlenym");
    p
}

fn write_atomic(path: &Path, data: &[u8], what: &str) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("cannot create output directory `{}`: {e}", parent.display()))?;
        }
    }
    let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("out");
    let tmp = path.with_file_name(format!(
        ".{name}.tmp-{}-{}",
        std::process::id(),
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0)
    ));
    if let Err(e) = std::fs::write(&tmp, data) {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("cannot write {what} `{}`: {e}", path.display()));
    }
    if let Err(e) = std::fs::rename(&tmp, path) {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("cannot write {what} `{}`: {e}", path.display()));
    }
    Ok(())
}

fn check_no_generation_flags(args: &PackArgs) -> Result<(), String> {
    let flags: [(&str, bool); 13] = [
        ("--family", args.family.is_some()),
        ("--task", args.task.is_some()),
        ("--profile-version", args.profile_version.is_some()),
        ("--labels", args.labels.is_some()),
        ("--labels-file", args.labels_file.is_some()),
        ("--keypoint-names", args.keypoint_names.is_some()),
        ("--height", args.height.is_some()),
        ("--width", args.width.is_some()),
        ("--color-format", args.color_format.is_some()),
        ("--detections-output", args.detections_output.is_some()),
        ("--prototypes-output", args.prototypes_output.is_some()),
        ("--scores-output", args.scores_output.is_some()),
        ("--params", args.params.is_some()),
    ];
    if let Some((flag, _)) = flags.iter().find(|(_, set)| *set) {
        return Err(format!("`{flag}` cannot be combined with --manifest (edit the manifest file instead)"));
    }
    Ok(())
}

struct Packed {
    output: PathBuf,
    size: usize,
    sha256: String,
    manifest_out: Option<PathBuf>,
}

/// Run the `pack` subcommand and return the process exit code: 0 on success, 1 on validation or
/// IO failure (2 is reserved for clap argument errors).
pub fn run(args: &PackArgs) -> i32 {
    match run_inner(args) {
        Ok(p) => {
            println!("packed {}: {} bytes (model.onnx sha256={})", p.output.display(), p.size, p.sha256);
            if let Some(m) = &p.manifest_out {
                println!("wrote manifest {}", m.display());
            }
            0
        }
        Err(e) => {
            eprintln!("dlengine: {e}");
            1
        }
    }
}

fn run_inner(args: &PackArgs) -> Result<Packed, String> {
    let output = args.output.clone().unwrap_or_else(|| default_output(&args.onnx));
    if args.manifest.is_some() && args.manifest_out.is_some() {
        return Err("`--manifest-out` cannot be combined with --manifest".to_string());
    }
    if args.manifest.is_some() {
        check_no_generation_flags(args)?;
    }
    if same_file(&output, &args.onnx) {
        return Err("output path must differ from the input --onnx file".to_string());
    }
    if args.manifest.as_deref().is_some_and(|m| same_file(&output, m)) {
        return Err("output path must differ from the input --manifest file".to_string());
    }
    if args.labels_file.as_deref().is_some_and(|l| same_file(&output, l)) {
        return Err("output path must differ from the --labels-file".to_string());
    }
    if let Some(mo) = &args.manifest_out {
        if same_file(mo, &output) {
            return Err("--manifest-out path must differ from the output package path".to_string());
        }
        if same_file(mo, &args.onnx) {
            return Err("--manifest-out path must differ from the input --onnx file".to_string());
        }
        if args.manifest.as_deref().is_some_and(|m| same_file(mo, m)) {
            return Err("--manifest-out path must differ from the input --manifest file".to_string());
        }
        if args.labels_file.as_deref().is_some_and(|l| same_file(mo, l)) {
            return Err("--manifest-out path must differ from the --labels-file".to_string());
        }
    }
    let onnx = read_limited(&args.onnx, vlenym::MAX_ONNX_BYTES, "ONNX model")?;
    let sha = sha256_hex(&onnx);
    let manifest_bytes: Vec<u8> = if let Some(manifest_path) = args.manifest.as_deref() {
        read_limited(manifest_path, vlenym::MAX_MANIFEST_BYTES, "manifest")?
    } else {
        generate_manifest(args, &onnx, &sha)?
    };
    let bytes = pack_bytes_with_sha(&onnx, &manifest_bytes, &sha)?;
    if bytes.len() as u64 > engine::MAX_PACKAGE_BYTES {
        return Err("generated package exceeds the 4 GiB package limit".to_string());
    }
    write_atomic(&output, &bytes, "package")?;
    if let Some(mo) = &args.manifest_out {
        write_atomic(mo, &manifest_bytes, "manifest")?;
    }
    Ok(Packed { output, size: bytes.len(), sha256: sha, manifest_out: args.manifest_out.clone() })
}

// ---------------------------------------------------------------------------
// Manifest generation from ONNX metadata and graph shapes
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum Source {
    Flag(&'static str),
    Metadata(&'static str),
    Graph,
    InputShape,
    OutputShape,
    OutputShapes,
    Default,
    Prompt,
    Convention,
    Generated,
    Computed,
}

impl Source {
    fn text(self) -> String {
        match self {
            Source::Flag(f) => format!("flag {f}"),
            Source::Metadata(k) => format!("ONNX metadata `{k}`"),
            Source::Graph => "ONNX graph".to_string(),
            Source::InputShape => "ONNX input shape".to_string(),
            Source::OutputShape => "ONNX output shape".to_string(),
            Source::OutputShapes => "ONNX output shapes".to_string(),
            Source::Default => "default".to_string(),
            Source::Prompt => "entered".to_string(),
            Source::Convention => "convention".to_string(),
            Source::Generated => "generated".to_string(),
            Source::Computed => "computed".to_string(),
        }
    }
}

struct SummaryItem {
    field: String,
    value: String,
    source: String,
}

#[derive(Clone, Copy)]
struct TaskCandidate {
    task: Task,
    nc: usize,
}

struct OutputPlan {
    outputs: Vec<(&'static str, String)>,
    expected_nc: usize,
    nk: Option<usize>,
}

struct ManifestFields<'a> {
    family: &'a str,
    task: Task,
    profile_version: &'a str,
    sha256: &'a str,
    input_name: &'a str,
    outputs: &'a [(&'static str, String)],
    height: u32,
    width: u32,
    color_format: ColorFormat,
    labels: &'a [String],
    keypoint_names: Option<&'a [String]>,
    params: Option<&'a Map<String, Value>>,
}

fn generate_manifest(args: &PackArgs, onnx: &[u8], sha: &str) -> Result<Vec<u8>, String> {
    let interactive = if args.non_interactive {
        false
    } else if args.interactive {
        true
    } else {
        std::io::stdin().is_terminal()
    };
    let planner = Planner::new(args, onnx, interactive)?;
    planner.plan(sha)
}

struct Planner<'a> {
    args: &'a PackArgs,
    interactive: bool,
    onnx: &'a [u8],
    ex: ExtractedOnnx,
    meta: BTreeMap<String, String>,
    flag_family: Option<String>,
    flag_task: Option<Task>,
    flag_profile_version: Option<String>,
    flag_color_format: Option<ColorFormat>,
    flag_labels: Option<(Vec<String>, &'static str)>,
    flag_kpt_names: Option<Vec<String>>,
    params: Option<Map<String, Value>>,
    meta_names: Option<Vec<String>>,
    meta_task: Option<(Task, &'static str)>,
    meta_kpt_shape: Option<(usize, usize)>,
    meta_kpt_names: Vec<Vec<String>>,
    meta_imgsz: Option<(u32, u32)>,
    summary: Vec<SummaryItem>,
}

impl<'a> Planner<'a> {
    fn new(args: &'a PackArgs, onnx: &'a [u8], interactive: bool) -> Result<Self, String> {
        let ex = onnx_check::extract_onnx_metadata(onnx).map_err(|e| describe_cerr(&e))?;
        validate_extracted_inputs(&ex)?;
        let meta = metadata_map(&ex);
        let flag_family = match &args.family {
            Some(raw) => Some(parse_family_flag(raw)?),
            None => None,
        };
        let flag_task = match &args.task {
            Some(raw) => Some(parse_task_flag(raw)?),
            None => None,
        };
        let flag_profile_version = match &args.profile_version {
            Some(raw) => Some(parse_profile_version_flag(raw)?),
            None => None,
        };
        let flag_color_format = match &args.color_format {
            Some(raw) => Some(parse_color_format_flag(raw)?),
            None => None,
        };
        if args.labels.is_some() && args.labels_file.is_some() {
            return Err("`--labels` and `--labels-file` cannot be combined".to_string());
        }
        let flag_labels = if let Some(raw) = &args.labels {
            let names = parse_csv_names(raw, "labels").map_err(|e| format!("invalid --labels: {e}"))?;
            Some((names, "--labels"))
        } else if let Some(path) = &args.labels_file {
            let names = read_labels_file(path)?;
            Some((names, "--labels-file"))
        } else {
            None
        };
        let flag_kpt_names = match &args.keypoint_names {
            Some(raw) => {
                Some(parse_csv_names(raw, "keypoint names").map_err(|e| format!("invalid --keypoint-names: {e}"))?)
            }
            None => None,
        };
        let params = parse_params_flag(args)?;
        let mut me = Self {
            args,
            interactive,
            onnx,
            ex,
            meta,
            flag_family,
            flag_task,
            flag_profile_version,
            flag_color_format,
            flag_labels,
            flag_kpt_names,
            params,
            meta_names: None,
            meta_task: None,
            meta_kpt_shape: None,
            meta_kpt_names: Vec::new(),
            meta_imgsz: None,
            summary: Vec::new(),
        };
        if me.interactive {
            me.print_overview();
        }
        me.load_metadata()?;
        Ok(me)
    }

    fn record(&mut self, field: &str, value: impl Into<String>, source: Source) {
        self.summary.push(SummaryItem { field: field.to_string(), value: value.into(), source: source.text() });
    }

    fn note(&self, msg: impl AsRef<str>) {
        if self.interactive {
            println!("note: {}", msg.as_ref());
        } else {
            eprintln!("dlengine: {}", msg.as_ref());
        }
    }

    fn print_overview(&self) {
        println!("ONNX input:");
        if let Some(input) = self.ex.inputs.first() {
            println!("  {}", describe_tensor(input));
        }
        println!("ONNX outputs:");
        for t in &self.ex.outputs {
            println!("  {}", describe_tensor(t));
        }
        let mut parts = Vec::new();
        for key in ["task", "head", "imgsz", "names", "kpt_shape", "kpt_names", "family", "description"] {
            if let Some(raw) = get_meta(&self.meta, key) {
                let shown = if key == "names" {
                    match self.meta_names.as_ref() {
                        Some(names) => format!("<{} classes>", names.len()),
                        None => short_value(raw, 60),
                    }
                } else {
                    short_value(raw, 60)
                };
                parts.push(format!("{key}={shown}"));
            }
        }
        if parts.is_empty() {
            println!("ONNX metadata: (none)");
        } else {
            println!("ONNX metadata: {}", parts.join(", "));
        }
        println!();
    }

    fn load_metadata(&mut self) -> Result<(), String> {
        if let Some(raw) = get_meta(&self.meta, "names").map(|s| s.to_string()) {
            match parse_names_metadata(&raw) {
                Ok(names) => self.meta_names = Some(names),
                Err(e) => self.note(format!("ignored ONNX metadata `names`: {e}")),
            }
        }
        let raw_task = get_meta(&self.meta, "task").map(|s| s.to_string());
        let raw_head = get_meta(&self.meta, "head").map(|s| s.to_string());
        if let Some(raw) = raw_task {
            match parse_task_value(&raw) {
                Some(task) => self.meta_task = Some((task, "task")),
                None => self.note(format!("ignored ONNX metadata `task={raw}`: unrecognized task")),
            }
        }
        if self.meta_task.is_none() {
            if let Some(raw) = raw_head {
                match parse_head_value(&raw) {
                    Some(task) => self.meta_task = Some((task, "head")),
                    None => self.note(format!("ignored ONNX metadata `head={raw}`: unrecognized head")),
                }
            }
        }
        if let Some(raw) = get_meta(&self.meta, "kpt_shape").map(|s| s.to_string()) {
            match parse_kpt_shape(&raw) {
                Ok(shape) => self.meta_kpt_shape = Some(shape),
                Err(e) => self.note(format!("ignored ONNX metadata `kpt_shape`: {e}")),
            }
        }
        if let Some(raw) = get_meta(&self.meta, "kpt_names").map(|s| s.to_string()) {
            match parse_kpt_names(&raw) {
                Ok(lists) => self.meta_kpt_names = lists,
                Err(e) => self.note(format!("ignored ONNX metadata `kpt_names`: {e}")),
            }
        }
        if let Some(raw) = get_meta(&self.meta, "imgsz").map(|s| s.to_string()) {
            match parse_imgsz(&raw) {
                Ok(size) => self.meta_imgsz = Some(size),
                Err(e) => self.note(format!("ignored ONNX metadata `imgsz`: {e}")),
            }
        }
        if let Some(raw) = get_meta(&self.meta, "end2end").map(|s| s.to_string()) {
            if is_truthy_flag(&raw) {
                return Err(
                    "ONNX metadata `end2end=true`: end-to-end (embedded NMS) models are not supported by the supported profiles"
                        .to_string(),
                );
            }
        }
        Ok(())
    }

    fn plan(mut self, sha: &str) -> Result<Vec<u8>, String> {
        let family = self.resolve_family()?;
        let task = self.resolve_task()?;
        self.check_task_flags(task)?;
        let profile_version = self.resolve_profile_version();
        self.record("model.sha256", sha, Source::Computed);
        let input_name = self
            .ex
            .inputs
            .first()
            .map(|t| t.name.clone())
            .ok_or_else(|| "ONNX model has no input tensor".to_string())?;
        self.record("bindings.inputs.image", input_name.clone(), Source::Graph);
        let color_format = self.resolve_color_format();
        let (height, width) = self.resolve_input_size(task)?;
        let plan = self.resolve_outputs(task)?;
        let labels = self.resolve_labels(plan.expected_nc)?;
        let keypoint_names = if task == Task::Pose {
            let nk = plan.nk.ok_or_else(|| "internal error: pose plan is missing the keypoint count".to_string())?;
            Some(self.resolve_keypoint_names(nk)?)
        } else {
            None
        };
        let params = self.params.clone().filter(|m| !m.is_empty());
        match &params {
            Some(map) => {
                let text = serde_json::to_string(map).map_err(|e| format!("cannot serialize --params: {e}"))?;
                self.record("inference.params", text, Source::Flag("--params"));
            }
            None => self.record("inference.params", "none (Profile defaults)", Source::Default),
        }
        let fields = ManifestFields {
            family: &family,
            task,
            profile_version: &profile_version,
            sha256: sha,
            input_name: &input_name,
            outputs: &plan.outputs,
            height,
            width,
            color_format,
            labels: &labels,
            keypoint_names: keypoint_names.as_deref(),
            params: params.as_ref(),
        };
        let value = build_manifest(&fields);
        let manifest = manifest::validate_manifest_value(&value).map_err(|e| describe_cerr(&e))?;
        onnx_check::parse_onnx(self.onnx, &manifest).map_err(|e| describe_cerr(&e))?;
        if self.interactive {
            self.print_preview();
            self.confirm()?;
        }
        let mut text = serde_json::to_string_pretty(&value).map_err(|e| format!("cannot serialize manifest: {e}"))?;
        text.push('\n');
        Ok(text.into_bytes())
    }

    fn print_preview(&self) {
        println!();
        println!("Manifest preview:");
        let width = self.summary.iter().map(|item| item.field.chars().count()).max().unwrap_or(0);
        for item in &self.summary {
            println!("  {:<width$}  {}  [{}]", item.field, item.value, item.source, width = width);
        }
        println!();
    }

    fn confirm(&self) -> Result<(), String> {
        loop {
            let line = read_line("Pack with these settings? [Y/n]: ")?;
            let answer = line.trim().to_ascii_lowercase();
            match answer.as_str() {
                "" | "y" | "yes" => return Ok(()),
                "n" | "no" => return Err("aborted; no package written".to_string()),
                _ => println!("please answer y or n"),
            }
        }
    }

    fn check_task_flags(&self, task: Task) -> Result<(), String> {
        if self.args.scores_output.is_some() && task != Task::Classification {
            return Err("`--scores-output` is only valid for classification models".to_string());
        }
        if self.args.prototypes_output.is_some() && task != Task::Segmentation {
            return Err("`--prototypes-output` is only valid for segmentation models".to_string());
        }
        if self.args.detections_output.is_some() && task == Task::Classification {
            return Err("`--detections-output` is not valid for classification models".to_string());
        }
        if self.flag_kpt_names.is_some() && task != Task::Pose {
            return Err("`--keypoint-names` is only valid for pose models".to_string());
        }
        Ok(())
    }

    fn resolve_family(&mut self) -> Result<String, String> {
        if let Some(family) = self.flag_family.clone() {
            self.record("family", family.clone(), Source::Flag("--family"));
            return Ok(family);
        }
        if let Some((family, key)) = detect_family(&self.meta, &self.ex) {
            self.record("family", family, Source::Metadata(key));
            return Ok(family.to_string());
        }
        if self.interactive {
            let family = self.prompt_family()?;
            self.record("family", family.clone(), Source::Prompt);
            return Ok(family);
        }
        self.note("model family not found in ONNX metadata; using yolov8 (pass --family to override)");
        self.record("family", "yolov8", Source::Default);
        Ok("yolov8".to_string())
    }

    fn prompt_family(&self) -> Result<String, String> {
        loop {
            let line = read_line("family (yolov8, yolov11) [yolov8]: ")?;
            let raw = line.trim();
            let candidate = if raw.is_empty() { "yolov8" } else { raw };
            match parse_family_flag(candidate) {
                Ok(family) => return Ok(family),
                Err(e) => println!("invalid: {e}"),
            }
        }
    }

    fn resolve_task(&mut self) -> Result<Task, String> {
        if let Some(task) = self.flag_task {
            self.record("task_type", task.as_str(), Source::Flag("--task"));
            return Ok(task);
        }
        if let Some((task, key)) = self.meta_task {
            self.record("task_type", task.as_str(), Source::Metadata(key));
            return Ok(task);
        }
        let known_nc = self.known_nc();
        let candidates = self.task_candidates(self.kpt_nk_hint());
        let filtered: Vec<TaskCandidate> = match known_nc {
            Some(n) => candidates.iter().copied().filter(|c| c.nc == n).collect(),
            None => candidates.clone(),
        };
        match filtered.as_slice() {
            [only] => {
                let task = only.task;
                self.record("task_type", task.as_str(), Source::OutputShapes);
                return Ok(task);
            }
            [] => {}
            many => {
                if !self.interactive {
                    return Err(format!("task is ambiguous between {}; pass --task", format_candidates(many)));
                }
                let options: Vec<Task> = many.iter().map(|c| c.task).collect();
                let default = options.first().copied().unwrap_or(Task::Detection);
                let task = self.prompt_task(&options, default)?;
                self.record("task_type", task.as_str(), Source::Prompt);
                return Ok(task);
            }
        }
        if candidates.is_empty() {
            if !self.interactive {
                return Err(format!("cannot infer task from ONNX output shapes ({}); pass --task", self.output_list()));
            }
            let options = all_tasks();
            let default = self.default_task_by_outputs();
            let task = self.prompt_task(&options, default)?;
            self.record("task_type", task.as_str(), Source::Prompt);
            return Ok(task);
        }
        let nc = known_nc.unwrap_or(0);
        if !self.interactive {
            return Err(format!(
                "no ONNX output tensor shape matches {nc} class labels (possible tasks: {}); pass --task or check --labels",
                format_candidates(&candidates)
            ));
        }
        self.note(format!(
            "no output tensor shape matches {nc} classes (candidates: {}); choose the task manually",
            format_candidates(&candidates)
        ));
        let options: Vec<Task> = candidates.iter().map(|c| c.task).collect();
        let default = options.first().copied().unwrap_or(Task::Detection);
        let task = self.prompt_task(&options, default)?;
        self.record("task_type", task.as_str(), Source::Prompt);
        Ok(task)
    }

    fn prompt_task(&self, options: &[Task], default: Task) -> Result<Task, String> {
        let names: Vec<&str> = options.iter().map(|t| t.as_str()).collect();
        let list = names.join(", ");
        loop {
            let line = read_line(&format!("task ({list}) [{}]: ", default.as_str()))?;
            let raw = line.trim();
            if raw.is_empty() {
                return Ok(default);
            }
            match Task::parse(&raw.to_ascii_lowercase()) {
                Some(task) if options.contains(&task) => return Ok(task),
                _ => println!("invalid task `{raw}`: enter one of {list}"),
            }
        }
    }

    /// Float element type allowed for model tensors: the input tensor's precision (`float32` or
    /// `float16`), defaulting to `float32` when the input is missing or invalid.
    fn float_elem_type(&self) -> i32 {
        self.ex
            .inputs
            .first()
            .map(|t| t.elem_type)
            .filter(|&e| Precision::from_elem_type(e).is_some())
            .unwrap_or(FLOAT32)
    }

    fn default_task_by_outputs(&self) -> Task {
        let float = self.float_elem_type();
        if self.ex.outputs.iter().any(|t| t.elem_type == float && t.rank() == 2) {
            return Task::Classification;
        }
        if self.ex.outputs.iter().any(|t| t.elem_type == float && t.rank() == 4 && t.static_dim(1) == Some(32)) {
            return Task::Segmentation;
        }
        if self.kpt_nk_hint().is_some() {
            return Task::Pose;
        }
        Task::Detection
    }

    fn known_nc(&self) -> Option<usize> {
        if let Some((labels, _)) = &self.flag_labels {
            return Some(labels.len());
        }
        self.meta_names.as_ref().map(Vec::len)
    }

    fn meta_kpt_names_nk(&self) -> Option<usize> {
        let first = self.meta_kpt_names.first()?.len();
        if first > 0 && self.meta_kpt_names.iter().all(|list| list.len() == first) { Some(first) } else { None }
    }

    fn kpt_nk_hint(&self) -> Option<usize> {
        if let Some((nk, _)) = self.meta_kpt_shape {
            return Some(nk);
        }
        if let Some(names) = &self.flag_kpt_names {
            return Some(names.len());
        }
        self.meta_kpt_names_nk()
    }

    fn task_candidates(&self, kpt_nk: Option<usize>) -> Vec<TaskCandidate> {
        let float = self.float_elem_type();
        let mut out: Vec<TaskCandidate> = Vec::new();
        for t in &self.ex.outputs {
            if t.elem_type != float || t.rank() != 2 {
                continue;
            }
            if let Some(nc) = static_dim_positive(t, 1) {
                push_task_candidate(&mut out, Task::Classification, nc);
            }
        }
        let has_prototypes =
            self.ex.outputs.iter().any(|t| t.elem_type == float && t.rank() == 4 && t.static_dim(1) == Some(32));
        if has_prototypes {
            push_rank3_candidates(&self.ex.outputs, float, &mut out, Task::Segmentation, Some(36));
        }
        let pose_base =
            kpt_nk.and_then(|nk| i64::try_from(nk).ok()).and_then(|n| n.checked_mul(3)).and_then(|v| v.checked_add(4));
        push_rank3_candidates(&self.ex.outputs, float, &mut out, Task::Pose, pose_base);
        push_rank3_candidates(&self.ex.outputs, float, &mut out, Task::Detection, Some(4));
        push_rank3_candidates(&self.ex.outputs, float, &mut out, Task::Obb, Some(8));
        out
    }

    fn resolve_profile_version(&mut self) -> String {
        if let Some(v) = self.flag_profile_version.clone() {
            self.record("profile_version", v.clone(), Source::Flag("--profile-version"));
            return v;
        }
        self.record("profile_version", "1.0", Source::Default);
        "1.0".to_string()
    }

    fn resolve_color_format(&mut self) -> ColorFormat {
        if let Some(cf) = self.flag_color_format {
            self.record("profile_data.input.color_format", cf.as_str(), Source::Flag("--color-format"));
            return cf;
        }
        self.record("profile_data.input.color_format", ColorFormat::Rgb.as_str(), Source::Default);
        ColorFormat::Rgb
    }

    fn resolve_input_size(&mut self, task: Task) -> Result<(u32, u32), String> {
        let input = self.ex.inputs.first();
        let static_h = input.and_then(|t| t.static_dim(2)).and_then(|v| u32::try_from(v).ok());
        let static_w = input.and_then(|t| t.static_dim(3)).and_then(|v| u32::try_from(v).ok());
        if let Some(h) = static_h {
            check_input_dim(task, "ONNX input tensor height", h)?;
        }
        if let Some(w) = static_w {
            check_input_dim(task, "ONNX input tensor width", w)?;
        }
        let meta_h = self.meta_imgsz.map(|(h, _)| h);
        let meta_w = self.meta_imgsz.map(|(_, w)| w);
        let flag_h = self.args.height;
        let flag_w = self.args.width;
        let (height, h_src) = self.resolve_one_dim(task, "height", "--height", flag_h, static_h, meta_h, None)?;
        let (width, w_src) = self.resolve_one_dim(task, "width", "--width", flag_w, static_w, meta_w, Some(height))?;
        let source = if h_src.text() == w_src.text() {
            h_src
        } else {
            self.record("profile_data.input.height", height.to_string(), h_src);
            self.record("profile_data.input.width", width.to_string(), w_src);
            return Ok((height, width));
        };
        self.record("profile_data.input", format!("{height}x{width}"), source);
        Ok((height, width))
    }

    #[allow(clippy::too_many_arguments)]
    fn resolve_one_dim(
        &mut self,
        task: Task,
        label: &'static str,
        flag_name: &'static str,
        flag: Option<u32>,
        static_dim: Option<u32>,
        meta_dim: Option<u32>,
        square_default: Option<u32>,
    ) -> Result<(u32, Source), String> {
        if let Some(value) = flag {
            check_input_dim(task, flag_name, value)?;
            if let Some(static_value) = static_dim {
                if static_value != value {
                    return Err(format!(
                        "`{flag_name} {value}` does not match ONNX input tensor {label} {static_value}"
                    ));
                }
            }
            return Ok((value, Source::Flag(flag_name)));
        }
        if let Some(value) = static_dim {
            return Ok((value, Source::InputShape));
        }
        if let Some(value) = meta_dim {
            check_input_dim(task, &format!("ONNX metadata imgsz {label}"), value)?;
            return Ok((value, Source::Metadata("imgsz")));
        }
        if self.interactive {
            let default = square_default.unwrap_or(640);
            let prompt = format!("input {label} [{default}]: ");
            loop {
                let line = read_line(&prompt)?;
                let raw = line.trim();
                let candidate = if raw.is_empty() { default.to_string() } else { raw.to_string() };
                match candidate.parse::<u32>() {
                    Ok(value) => match check_input_dim(task, &format!("input {label}"), value) {
                        Ok(()) => return Ok((value, Source::Prompt)),
                        Err(e) => println!("invalid: {e}"),
                    },
                    Err(_) => println!("invalid: `{candidate}` is not a positive integer"),
                }
            }
        }
        Err(format!("input {label} not found in ONNX input shape or metadata; pass --{label}"))
    }

    fn resolve_outputs(&mut self, task: Task) -> Result<OutputPlan, String> {
        let known_nc = self.known_nc();
        match task {
            Task::Classification => self.resolve_classification(known_nc),
            Task::Detection => {
                let flag = self.args.detections_output.clone();
                self.resolve_rank3_plan("detections", 4, "--detections-output", flag, known_nc)
            }
            Task::Obb => {
                let flag = self.args.detections_output.clone();
                self.resolve_rank3_plan("detections", 8, "--detections-output", flag, known_nc)
            }
            Task::Segmentation => self.resolve_segmentation(known_nc),
            Task::Pose => self.resolve_pose(known_nc),
        }
    }

    fn rank_candidates(&self, rank: usize, pred: impl Fn(&TensorInfo) -> bool) -> Vec<usize> {
        self.ex
            .outputs
            .iter()
            .enumerate()
            .filter(|(_, t)| t.elem_type == self.float_elem_type() && t.rank() == rank && pred(t))
            .map(|(i, _)| i)
            .collect()
    }

    fn output_list(&self) -> String {
        self.ex.outputs.iter().map(describe_tensor).collect::<Vec<_>>().join(", ")
    }

    fn select_tensor(
        &mut self,
        role: &str,
        flag_name: &'static str,
        flag_value: Option<String>,
        candidates: &[usize],
    ) -> Result<(usize, Source), String> {
        let (idx, src) = match flag_value {
            Some(name) => {
                let pos = self.ex.outputs.iter().position(|o| o.name == name).ok_or_else(|| {
                    format!(
                        "`{flag_name} {name}` does not match any ONNX output tensor; outputs: {}",
                        self.output_list()
                    )
                })?;
                (pos, Source::Flag(flag_name))
            }
            None => match candidates {
                [] => {
                    return Err(format!(
                        "no ONNX output tensor matches role `{role}`; outputs: {}; pass {flag_name}",
                        self.output_list()
                    ));
                }
                [only] => (*only, Source::OutputShape),
                many => {
                    if !self.interactive {
                        let names: Vec<&str> =
                            many.iter().filter_map(|&i| self.ex.outputs.get(i).map(|t| t.name.as_str())).collect();
                        return Err(format!(
                            "multiple ONNX outputs match role `{role}` ({}); pass {flag_name}",
                            names.join(", ")
                        ));
                    }
                    println!("multiple ONNX outputs match role `{role}`:");
                    for (k, &i) in many.iter().enumerate() {
                        if let Some(t) = self.ex.outputs.get(i) {
                            println!("  {}) {}", k + 1, describe_tensor(t));
                        }
                    }
                    let first = many.first().copied().unwrap_or(0);
                    let chosen = loop {
                        let line = read_line(&format!("select tensor for role `{role}` [1]: "))?;
                        let raw = line.trim();
                        if raw.is_empty() {
                            break first;
                        }
                        match raw.parse::<usize>() {
                            Ok(n) if n >= 1 && n <= many.len() => {
                                break *many.get(n - 1).unwrap_or(&first);
                            }
                            _ => println!("invalid selection `{raw}`: enter 1..{}", many.len()),
                        }
                    };
                    (chosen, Source::Prompt)
                }
            },
        };
        let Some(t) = self.ex.outputs.get(idx) else {
            return Err(format!("no ONNX output tensor matches role `{role}`"));
        };
        if t.elem_type != self.float_elem_type() {
            return Err(format!(
                "ONNX output tensor `{}` for role `{role}` dtype must be float32 or float16 matching the input tensor, got {}",
                t.name,
                onnx_check::dtype_name(t.elem_type)
            ));
        }
        if let Some(Dim::Static(v)) = t.dims.first() {
            if *v != 1 {
                return Err(format!("ONNX output tensor `{}` batch dim must be 1 or dynamic, got {v}", t.name));
            }
        }
        Ok((idx, src))
    }

    fn resolve_classification(&mut self, known_nc: Option<usize>) -> Result<OutputPlan, String> {
        let cands = self.rank_candidates(2, |t| static_dim_positive(t, 1).is_some());
        let cands = narrow_by_nc(cands, &self.ex.outputs, |t| static_dim_positive(t, 1), known_nc);
        let flag = self.args.scores_output.clone();
        let (idx, src) = self.select_tensor("scores", "--scores-output", flag, &cands)?;
        let (name, nc) = {
            let Some(t) = self.ex.outputs.get(idx) else {
                return Err("internal error: selected output tensor missing".to_string());
            };
            if t.rank() != 2 {
                return Err(format!("scores output tensor `{}` must be rank 2, got {}", t.name, t.rank()));
            }
            let Some(nc) = static_dim_positive(t, 1) else {
                return Err(format!("scores output tensor `{}` class dim must be a static positive integer", t.name));
            };
            (t.name.clone(), nc)
        };
        self.record("bindings.outputs.scores", name.clone(), src);
        Ok(OutputPlan { outputs: vec![("scores", name)], expected_nc: nc, nk: None })
    }

    fn resolve_rank3_plan(
        &mut self,
        role: &'static str,
        base_channels: i64,
        flag_name: &'static str,
        flag_value: Option<String>,
        known_nc: Option<usize>,
    ) -> Result<OutputPlan, String> {
        let base = base_channels;
        let cands = self.rank_candidates(3, |t| t.static_dim(1).is_some_and(|d| d > base));
        let cands = narrow_by_nc(
            cands,
            &self.ex.outputs,
            |t| {
                t.static_dim(1)
                    .and_then(|d| d.checked_sub(base))
                    .and_then(|n| usize::try_from(n).ok())
                    .filter(|n| *n > 0)
            },
            known_nc,
        );
        let (idx, src) = self.select_tensor(role, flag_name, flag_value, &cands)?;
        let (name, nc) = {
            let Some(t) = self.ex.outputs.get(idx) else {
                return Err("internal error: selected output tensor missing".to_string());
            };
            if t.rank() != 3 {
                return Err(format!("{role} output tensor `{}` must be rank 3, got {}", t.name, t.rank()));
            }
            let Some(d) = t.static_dim(1).filter(|d| *d > base) else {
                return Err(format!(
                    "{role} output tensor `{}` channel dim must be a static value greater than {base}",
                    t.name
                ));
            };
            let Ok(nc) = usize::try_from(d - base) else {
                return Err(format!("{role} output tensor `{}` channel dim is out of range", t.name));
            };
            (t.name.clone(), nc)
        };
        self.record(&format!("bindings.outputs.{role}"), name.clone(), src);
        Ok(OutputPlan { outputs: vec![(role, name)], expected_nc: nc, nk: None })
    }

    fn resolve_segmentation(&mut self, known_nc: Option<usize>) -> Result<OutputPlan, String> {
        let det_cands = self.rank_candidates(3, |t| t.static_dim(1).is_some_and(|d| d > 36));
        let nc_of = |t: &TensorInfo| {
            t.static_dim(1).and_then(|d| d.checked_sub(36)).and_then(|n| usize::try_from(n).ok()).filter(|n| *n > 0)
        };
        let det_cands = narrow_by_nc(det_cands, &self.ex.outputs, nc_of, known_nc);
        let det_flag = self.args.detections_output.clone();
        let (det_idx, det_src) = self.select_tensor("detections", "--detections-output", det_flag, &det_cands)?;
        let (det_name, nc) = {
            let Some(t) = self.ex.outputs.get(det_idx) else {
                return Err("internal error: selected output tensor missing".to_string());
            };
            if t.rank() != 3 {
                return Err(format!("detections output tensor `{}` must be rank 3, got {}", t.name, t.rank()));
            }
            let Some(d) = t.static_dim(1).filter(|d| *d > 36) else {
                return Err(format!(
                    "detections output tensor `{}` channel dim must be a static value greater than 36 (4+nc+32)",
                    t.name
                ));
            };
            let Ok(nc) = usize::try_from(d - 36) else {
                return Err(format!("detections output tensor `{}` channel dim is out of range", t.name));
            };
            (t.name.clone(), nc)
        };
        let proto_cands = self.rank_candidates(4, |t| t.static_dim(1) == Some(32));
        let proto_flag = self.args.prototypes_output.clone();
        let (proto_idx, proto_src) =
            self.select_tensor("prototypes", "--prototypes-output", proto_flag, &proto_cands)?;
        let proto_name = {
            let Some(t) = self.ex.outputs.get(proto_idx) else {
                return Err("internal error: selected output tensor missing".to_string());
            };
            if t.rank() != 4 {
                return Err(format!("prototypes output tensor `{}` must be rank 4, got {}", t.name, t.rank()));
            }
            if t.static_dim(1) != Some(32) {
                return Err(format!("prototypes output tensor `{}` channel dim must be 32", t.name));
            }
            t.name.clone()
        };
        self.record("bindings.outputs.detections", det_name.clone(), det_src);
        self.record("bindings.outputs.prototypes", proto_name.clone(), proto_src);
        Ok(OutputPlan {
            outputs: vec![("detections", det_name), ("prototypes", proto_name)],
            expected_nc: nc,
            nk: None,
        })
    }

    fn resolve_pose(&mut self, known_nc: Option<usize>) -> Result<OutputPlan, String> {
        let nk = self.resolve_keypoint_count(known_nc)?;
        let nk_i = i64::try_from(nk).map_err(|_| "keypoint count is too large".to_string())?;
        let base = 4i64
            .checked_add(nk_i.checked_mul(3).ok_or_else(|| "keypoint count is too large".to_string())?)
            .ok_or_else(|| "keypoint count is too large".to_string())?;
        let flag = self.args.detections_output.clone();
        let mut plan = self.resolve_rank3_plan("pose_detections", base, "--detections-output", flag, known_nc)?;
        plan.nk = Some(nk);
        Ok(plan)
    }

    fn resolve_keypoint_count(&mut self, known_nc: Option<usize>) -> Result<usize, String> {
        if let Some((nk, ndim)) = self.meta_kpt_shape {
            if ndim != 3 {
                return Err(format!(
                    "ONNX metadata kpt_shape describes {ndim} values per keypoint; YOLO pose profiles require 3 ([nk, 3])"
                ));
            }
            return check_keypoint_count(nk, "ONNX metadata kpt_shape");
        }
        if let Some(names) = self.flag_kpt_names.clone() {
            return check_keypoint_count(names.len(), "--keypoint-names");
        }
        if let Some(nk) = self.meta_kpt_names_nk() {
            return check_keypoint_count(nk, "ONNX metadata kpt_names");
        }
        if let Some(nc) = known_nc {
            let Ok(nc_i) = i64::try_from(nc) else {
                return Err("class count is too large".to_string());
            };
            let mut found: Vec<usize> = Vec::new();
            for t in &self.ex.outputs {
                if t.elem_type != self.float_elem_type() || t.rank() != 3 {
                    continue;
                }
                let Some(d) = t.static_dim(1) else {
                    continue;
                };
                let rem = d - 4 - nc_i;
                if rem <= 0 || rem % 3 != 0 {
                    continue;
                }
                let Ok(nk) = usize::try_from(rem / 3) else {
                    continue;
                };
                if nk > 0 && nk <= MAX_KEYPOINTS && !found.contains(&nk) {
                    found.push(nk);
                }
            }
            if let [nk] = found.as_slice() {
                return Ok(*nk);
            }
        }
        if self.interactive {
            return self.prompt_keypoint_count();
        }
        Err("cannot determine keypoint count for pose model; pass --keypoint-names".to_string())
    }

    fn prompt_keypoint_count(&self) -> Result<usize, String> {
        loop {
            let line = read_line("keypoint count [17]: ")?;
            let raw = line.trim();
            let candidate = if raw.is_empty() { "17" } else { raw };
            match candidate.parse::<usize>() {
                Ok(n) if (1..=MAX_KEYPOINTS).contains(&n) => return Ok(n),
                _ => println!("invalid: keypoint count must be an integer in 1..={MAX_KEYPOINTS}"),
            }
        }
    }

    fn resolve_labels(&mut self, expected_nc: usize) -> Result<Vec<String>, String> {
        if let Some((labels, flag)) = self.flag_labels.clone() {
            if labels.len() != expected_nc {
                return Err(format!(
                    "`{flag}` provides {} labels but the model output shape implies {expected_nc} classes",
                    labels.len()
                ));
            }
            self.record("profile_data.labels", names_summary("classes", &labels), Source::Flag(flag));
            return Ok(labels);
        }
        if let Some(names) = self.meta_names.clone() {
            if names.len() == expected_nc {
                self.record("profile_data.labels", names_summary("classes", &names), Source::Metadata("names"));
                return Ok(names);
            }
            let msg = format!(
                "ONNX metadata `names` has {} entries but the model output shape implies {expected_nc} classes",
                names.len()
            );
            if !self.interactive {
                return Err(format!("{msg}; pass --labels or --labels-file"));
            }
            println!("{msg}; enter {expected_nc} class labels.");
        } else if !self.interactive {
            return Err(format!(
                "class labels not found in ONNX metadata; pass --labels or --labels-file (model has {expected_nc} classes)"
            ));
        }
        let labels = self.prompt_labels(expected_nc)?;
        self.record("profile_data.labels", names_summary("classes", &labels), Source::Prompt);
        Ok(labels)
    }

    fn prompt_labels(&self, expected_nc: usize) -> Result<Vec<String>, String> {
        loop {
            let line = read_line(&format!("class labels ({expected_nc}, comma-separated): "))?;
            let raw = line.trim();
            if raw.is_empty() {
                println!("enter {expected_nc} comma-separated class labels");
                continue;
            }
            match parse_csv_names(raw, "labels") {
                Ok(labels) if labels.len() == expected_nc => return Ok(labels),
                Ok(labels) => println!("expected {expected_nc} class labels, got {}", labels.len()),
                Err(e) => println!("invalid class labels: {e}"),
            }
        }
    }

    fn resolve_keypoint_names(&mut self, nk: usize) -> Result<Vec<String>, String> {
        if let Some(names) = self.flag_kpt_names.clone() {
            if names.len() != nk {
                return Err(format!(
                    "`--keypoint-names` provides {} names but the model expects {nk} keypoints",
                    names.len()
                ));
            }
            self.record(
                "profile_data.keypoint_names",
                names_summary("names", &names),
                Source::Flag("--keypoint-names"),
            );
            return Ok(names);
        }
        let matched = self.meta_kpt_names.iter().find(|list| list.len() == nk).cloned();
        if let Some(names) = matched {
            self.record("profile_data.keypoint_names", names_summary("names", &names), Source::Metadata("kpt_names"));
            return Ok(names);
        }
        if !self.meta_kpt_names.is_empty() {
            self.note(format!("ONNX metadata `kpt_names` does not provide {nk} keypoint names; ignoring it"));
        }
        let default: Vec<String> = if nk == 17 {
            COCO17_KEYPOINTS.iter().map(|s| (*s).to_string()).collect()
        } else {
            (0..nk).map(|i| format!("keypoint_{i}")).collect()
        };
        let default_src = if nk == 17 { Source::Convention } else { Source::Generated };
        if self.interactive {
            let hint = if nk == 17 { "COCO-17 names".to_string() } else { format!("keypoint_0..keypoint_{}", nk - 1) };
            loop {
                let line = read_line(&format!("keypoint names ({nk}, comma-separated) [{hint}]: "))?;
                let raw = line.trim();
                if raw.is_empty() {
                    self.record("profile_data.keypoint_names", names_summary("names", &default), default_src);
                    return Ok(default);
                }
                match parse_csv_names(raw, "keypoint names") {
                    Ok(names) if names.len() == nk => {
                        self.record("profile_data.keypoint_names", names_summary("names", &names), Source::Prompt);
                        return Ok(names);
                    }
                    Ok(names) => println!("expected {nk} keypoint names, got {}", names.len()),
                    Err(e) => println!("invalid keypoint names: {e}"),
                }
            }
        }
        if matches!(default_src, Source::Generated) {
            self.note(
                "keypoint names not found in ONNX metadata; generated placeholder names (pass --keypoint-names to override)",
            );
        }
        self.record("profile_data.keypoint_names", names_summary("names", &default), default_src);
        Ok(default)
    }
}

// ---------------------------------------------------------------------------
// Prompt I/O
// ---------------------------------------------------------------------------

fn read_line(prompt: &str) -> Result<String, String> {
    print!("{prompt}");
    std::io::stdout().flush().map_err(|e| format!("cannot write prompt: {e}"))?;
    let mut line = String::new();
    let n = std::io::stdin().read_line(&mut line).map_err(|e| format!("cannot read input: {e}"))?;
    if n == 0 {
        println!();
        return Err(
            "unexpected end of input while prompting; pass the fields as flags or use --non-interactive".to_string()
        );
    }
    Ok(line.trim_end_matches(['\r', '\n']).to_string())
}

// ---------------------------------------------------------------------------
// Manifest assembly and validation helpers
// ---------------------------------------------------------------------------

fn validate_extracted_inputs(ex: &ExtractedOnnx) -> Result<(), String> {
    if ex.inputs.len() != 1 {
        let names: Vec<&str> = ex.inputs.iter().map(|t| t.name.as_str()).collect();
        let list = if names.is_empty() { "none".to_string() } else { names.join(", ") };
        return Err(format!(
            "ONNX graph must have exactly one input tensor (excluding initializers), found {} ({list})",
            names.len()
        ));
    }
    let input = &ex.inputs[0];
    if input.rank() != 4 {
        return Err(format!("ONNX input tensor `{}` rank must be 4, got {}", input.name, input.rank()));
    }
    if Precision::from_elem_type(input.elem_type).is_none() {
        return Err(format!(
            "ONNX input tensor `{}` dtype must be float32 or float16, got {}",
            input.name,
            onnx_check::dtype_name(input.elem_type)
        ));
    }
    if let Some(Dim::Static(v)) = input.dims.first() {
        if *v != 1 {
            return Err(format!("ONNX input tensor `{}` batch dim must be 1 or dynamic, got {v}", input.name));
        }
    }
    if input.static_dim(1) != Some(3) {
        return Err(format!("ONNX input tensor `{}` channel dim must be 3", input.name));
    }
    if ex.outputs.is_empty() {
        return Err("ONNX graph has no output tensors".to_string());
    }
    Ok(())
}

fn build_manifest(f: &ManifestFields<'_>) -> Value {
    let outputs: Vec<Value> =
        f.outputs.iter().map(|(role, name)| serde_json::json!({"role": role, "name": name})).collect();
    let mut profile_data = Map::new();
    profile_data.insert(
        "input".to_string(),
        serde_json::json!({
            "height": f.height,
            "width": f.width,
            "color_format": f.color_format.as_str(),
        }),
    );
    profile_data.insert("labels".to_string(), serde_json::json!(f.labels));
    if let Some(names) = f.keypoint_names {
        profile_data.insert("keypoint_names".to_string(), serde_json::json!(names));
    }
    let mut root = Map::new();
    root.insert("manifest_version".to_string(), Value::String("1.0".to_string()));
    root.insert("family".to_string(), Value::String(f.family.to_string()));
    root.insert("task_type".to_string(), Value::String(f.task.as_str().to_string()));
    root.insert("profile_version".to_string(), Value::String(f.profile_version.to_string()));
    root.insert("model".to_string(), serde_json::json!({"file": "model.onnx", "format": "onnx", "sha256": f.sha256}));
    root.insert(
        "bindings".to_string(),
        serde_json::json!({
            "inputs": [{"role": "image", "name": f.input_name}],
            "outputs": outputs,
        }),
    );
    root.insert("profile_data".to_string(), Value::Object(profile_data));
    if let Some(params) = f.params.filter(|p| !p.is_empty()) {
        root.insert("inference".to_string(), serde_json::json!({"params": Value::Object(params.clone())}));
    }
    Value::Object(root)
}

fn check_input_dim(task: Task, what: &str, value: u32) -> Result<(), String> {
    if value == 0 || value > 65536 {
        return Err(format!("{what} must be in 1..=65536, got {value}"));
    }
    if task != Task::Classification && !value.is_multiple_of(32) {
        return Err(format!("{what} must be a multiple of 32 for {} models, got {value}", task.as_str()));
    }
    Ok(())
}

fn check_keypoint_count(nk: usize, source: &str) -> Result<usize, String> {
    if nk == 0 || nk > MAX_KEYPOINTS {
        return Err(format!("keypoint count {nk} from {source} must be in 1..={MAX_KEYPOINTS}"));
    }
    Ok(nk)
}

fn static_dim_positive(t: &TensorInfo, idx: usize) -> Option<usize> {
    let v = t.static_dim(idx)?;
    if v > 0 { usize::try_from(v).ok() } else { None }
}

fn narrow_by_nc(
    cands: Vec<usize>,
    outputs: &[TensorInfo],
    nc_of: impl Fn(&TensorInfo) -> Option<usize>,
    known_nc: Option<usize>,
) -> Vec<usize> {
    if cands.len() > 1 {
        if let Some(n) = known_nc {
            let matched: Vec<usize> =
                cands.iter().copied().filter(|&i| outputs.get(i).and_then(&nc_of) == Some(n)).collect();
            if !matched.is_empty() {
                return matched;
            }
        }
    }
    cands
}

fn push_task_candidate(out: &mut Vec<TaskCandidate>, task: Task, nc: usize) {
    if !out.iter().any(|c| c.task == task) {
        out.push(TaskCandidate { task, nc });
    }
}

fn push_rank3_candidates(
    outputs: &[TensorInfo],
    elem_type: i32,
    out: &mut Vec<TaskCandidate>,
    task: Task,
    base: Option<i64>,
) {
    let Some(base) = base else {
        return;
    };
    for t in outputs {
        if t.elem_type != elem_type || t.rank() != 3 {
            continue;
        }
        let Some(nc) =
            t.static_dim(1).and_then(|d| d.checked_sub(base)).and_then(|n| usize::try_from(n).ok()).filter(|n| *n > 0)
        else {
            continue;
        };
        push_task_candidate(out, task, nc);
    }
}

fn format_candidates(candidates: &[TaskCandidate]) -> String {
    candidates.iter().map(|c| format!("{} ({} classes)", c.task.as_str(), c.nc)).collect::<Vec<_>>().join(", ")
}

fn all_tasks() -> [Task; 5] {
    [Task::Classification, Task::Detection, Task::Segmentation, Task::Obb, Task::Pose]
}

fn describe_tensor(t: &TensorInfo) -> String {
    let dtype = onnx_check::dtype_name(t.elem_type);
    let dims: Vec<String> = t
        .dims
        .iter()
        .map(|d| match d {
            Dim::Static(v) => v.to_string(),
            Dim::Dynamic => "dynamic".to_string(),
        })
        .collect();
    format!("{}: {} [{}]", t.name, dtype, dims.join(", "))
}

fn short_value(raw: &str, max: usize) -> String {
    let mut out = String::new();
    for (i, c) in raw.chars().enumerate() {
        if i >= max {
            out.push_str("...");
            break;
        }
        out.push(if c.is_whitespace() { ' ' } else { c });
    }
    out
}

fn names_summary(kind: &str, names: &[String]) -> String {
    if names.len() <= 4 {
        format!("{} {}: {}", names.len(), kind, names.join(", "))
    } else {
        let head: Vec<&str> = names.iter().take(3).map(String::as_str).collect();
        format!("{} {}: {}, ...", names.len(), kind, head.join(", "))
    }
}

fn validate_name_list(list: &[String], what: &str) -> Result<(), String> {
    if list.is_empty() {
        return Err(format!("{what} must not be empty"));
    }
    let mut seen = BTreeSet::new();
    for (i, s) in list.iter().enumerate() {
        if s.is_empty() {
            return Err(format!("entry {} of {what} is empty", i + 1));
        }
        if !seen.insert(s.as_str()) {
            return Err(format!("{what} contains duplicate entry `{s}`"));
        }
    }
    Ok(())
}

fn parse_csv_names(raw: &str, what: &str) -> Result<Vec<String>, String> {
    let parts: Vec<String> = raw.split(',').map(|p| p.trim().to_string()).collect();
    if parts.iter().all(|p| p.is_empty()) {
        return Err(format!("{what} must not be empty"));
    }
    if let Some(index) = parts.iter().position(|p| p.is_empty()) {
        return Err(format!("entry {} of {what} is empty", index + 1));
    }
    validate_name_list(&parts, what)?;
    Ok(parts)
}

fn read_labels_file(path: &Path) -> Result<Vec<String>, String> {
    let bytes = read_limited(path, vlenym::MAX_MANIFEST_BYTES, "labels file")?;
    let text = String::from_utf8(bytes).map_err(|_| format!("labels file `{}` is not valid UTF-8", path.display()))?;
    let labels: Vec<String> =
        text.lines().map(str::trim).filter(|line| !line.is_empty()).map(|line| line.to_string()).collect();
    validate_name_list(&labels, "labels file").map_err(|e| format!("labels file `{}`: {e}", path.display()))?;
    Ok(labels)
}

fn parse_family_flag(raw: &str) -> Result<String, String> {
    let v = raw.trim().to_ascii_lowercase();
    if manifest::SUPPORTED_FAMILIES.contains(&v.as_str()) {
        Ok(v)
    } else {
        Err(format!(
            "unsupported --family `{}`: expected one of {}",
            raw.trim(),
            manifest::SUPPORTED_FAMILIES.join(", ")
        ))
    }
}

fn parse_task_flag(raw: &str) -> Result<Task, String> {
    Task::parse(&raw.trim().to_ascii_lowercase()).ok_or_else(|| {
        format!(
            "unsupported --task `{}`: expected one of classification, detection, segmentation, obb, pose",
            raw.trim()
        )
    })
}

fn parse_profile_version_flag(raw: &str) -> Result<String, String> {
    let v = raw.trim();
    if !manifest::is_version_str(v) {
        return Err(format!("invalid --profile-version `{raw}`: expected <major>.<minor>"));
    }
    let major = v.split('.').next().unwrap_or("");
    if major != manifest::SUPPORTED_PROFILE_MAJOR {
        return Err(format!(
            "unsupported --profile-version `{raw}`: only major {} profiles are supported",
            manifest::SUPPORTED_PROFILE_MAJOR
        ));
    }
    Ok(v.to_string())
}

fn parse_color_format_flag(raw: &str) -> Result<ColorFormat, String> {
    match raw.trim().to_ascii_uppercase().as_str() {
        "RGB" => Ok(ColorFormat::Rgb),
        "BGR" => Ok(ColorFormat::Bgr),
        _ => Err(format!("unsupported --color-format `{}`: expected RGB or BGR", raw.trim())),
    }
}

fn parse_params_flag(args: &PackArgs) -> Result<Option<Map<String, Value>>, String> {
    let Some(raw) = args.params.as_deref() else {
        return Ok(None);
    };
    let value: Value = serde_json::from_str(raw).map_err(|e| format!("invalid --params JSON: {e}"))?;
    match value {
        Value::Object(map) => Ok(Some(map)),
        _ => Err("`--params` must be a JSON object of inference parameter overrides".to_string()),
    }
}

// ---------------------------------------------------------------------------
// ONNX metadata parsing
// ---------------------------------------------------------------------------

fn metadata_map(ex: &ExtractedOnnx) -> BTreeMap<String, String> {
    let mut meta = BTreeMap::new();
    for (k, v) in &ex.graph_metadata_props {
        meta.insert(k.clone(), v.clone());
    }
    for (k, v) in &ex.metadata_props {
        meta.insert(k.clone(), v.clone());
    }
    meta
}

fn get_meta<'a>(meta: &'a BTreeMap<String, String>, key: &str) -> Option<&'a str> {
    if let Some(value) = meta.get(key) {
        return Some(value.as_str());
    }
    meta.iter().find(|(k, _)| k.as_str().eq_ignore_ascii_case(key)).map(|(_, v)| v.as_str())
}

fn detect_family(meta: &BTreeMap<String, String>, ex: &ExtractedOnnx) -> Option<(&'static str, &'static str)> {
    if let Some(raw) = get_meta(meta, "family") {
        match raw.trim().to_ascii_lowercase().as_str() {
            "yolov8" => return Some(("yolov8", "family")),
            "yolov11" => return Some(("yolov11", "family")),
            _ => {}
        }
    }
    for key in ["model", "description", "args"] {
        if let Some(raw) = get_meta(meta, key) {
            if let Some(family) = detect_family_text(raw) {
                return Some((family, key));
            }
        }
    }
    let docs = [ex.doc_string.as_deref(), ex.graph_doc_string.as_deref(), ex.graph_name.as_deref()];
    for text in docs.into_iter().flatten() {
        if let Some(family) = detect_family_text(text) {
            return Some((family, "doc_string"));
        }
    }
    None
}

fn detect_family_text(text: &str) -> Option<&'static str> {
    let lower = text.to_ascii_lowercase();
    let v11 = lower.contains("yolov11")
        || lower.contains("yolo11")
        || lower.contains("yolo-11")
        || lower.contains("yolo_v11");
    let v8 =
        lower.contains("yolov8") || lower.contains("yolo8") || lower.contains("yolo-8") || lower.contains("yolo_v8");
    match (v8, v11) {
        (true, false) => Some("yolov8"),
        (false, true) => Some("yolov11"),
        _ => None,
    }
}

fn parse_task_value(raw: &str) -> Option<Task> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "detect" | "detection" => Some(Task::Detection),
        "classify" | "classification" => Some(Task::Classification),
        "segment" | "segmentation" => Some(Task::Segmentation),
        "pose" => Some(Task::Pose),
        "obb" => Some(Task::Obb),
        _ => None,
    }
}

fn parse_head_value(raw: &str) -> Option<Task> {
    let lower = raw.trim().to_ascii_lowercase();
    if let Some(task) = parse_task_value(&lower) {
        return Some(task);
    }
    if lower.contains("classif") {
        Some(Task::Classification)
    } else if lower.contains("segment") {
        Some(Task::Segmentation)
    } else if lower.contains("pose") {
        Some(Task::Pose)
    } else if lower.contains("obb") {
        Some(Task::Obb)
    } else if lower.contains("detect") {
        Some(Task::Detection)
    } else {
        None
    }
}

fn is_truthy_flag(raw: &str) -> bool {
    matches!(raw.trim().to_ascii_lowercase().as_str(), "true" | "1" | "yes")
}

#[derive(Debug, Clone)]
enum PyVal {
    Str(String),
    Int(i64),
    List(Vec<PyVal>),
    Dict(Vec<(PyVal, PyVal)>),
}

struct PyParser {
    chars: Vec<char>,
    pos: usize,
}

impl PyParser {
    fn new(text: &str) -> Self {
        Self { chars: text.chars().collect(), pos: 0 }
    }

    fn skip_ws(&mut self) {
        while self.chars.get(self.pos).is_some_and(|c| c.is_whitespace()) {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).copied()
    }

    fn bump(&mut self) -> Option<char> {
        let c = self.peek()?;
        self.pos += 1;
        Some(c)
    }

    fn is_eof(&self) -> bool {
        self.pos >= self.chars.len()
    }

    fn parse_value(&mut self) -> Result<PyVal, String> {
        self.skip_ws();
        match self.peek() {
            Some('{') => self.parse_dict(),
            Some('[') | Some('(') => self.parse_list(),
            Some('"') | Some('\'') => Ok(PyVal::Str(self.parse_string()?)),
            Some(c) if c == '-' || c.is_ascii_digit() => self.parse_int(),
            Some(c) => Err(format!("unexpected character `{c}` at position {}", self.pos)),
            None => Err("unexpected end of value".to_string()),
        }
    }

    fn parse_dict(&mut self) -> Result<PyVal, String> {
        self.bump();
        let mut entries = Vec::new();
        loop {
            self.skip_ws();
            if self.peek() == Some('}') {
                self.bump();
                break;
            }
            let key = self.parse_value()?;
            self.skip_ws();
            if self.bump() != Some(':') {
                return Err(format!("expected `:` at position {}", self.pos));
            }
            let value = self.parse_value()?;
            entries.push((key, value));
            self.skip_ws();
            match self.bump() {
                Some(',') => {}
                Some('}') => break,
                Some(c) => return Err(format!("expected `,` or `}}` at position {} (found `{c}`)", self.pos)),
                None => return Err("unterminated mapping".to_string()),
            }
        }
        Ok(PyVal::Dict(entries))
    }

    fn parse_list(&mut self) -> Result<PyVal, String> {
        let open = self.bump().unwrap_or('[');
        let close = if open == '(' { ')' } else { ']' };
        let mut items = Vec::new();
        loop {
            self.skip_ws();
            if self.peek() == Some(close) {
                self.bump();
                break;
            }
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.bump() {
                Some(',') => {}
                Some(c) if c == close => break,
                Some(c) => return Err(format!("expected `,` or `{close}` at position {} (found `{c}`)", self.pos)),
                None => return Err("unterminated sequence".to_string()),
            }
        }
        Ok(PyVal::List(items))
    }

    fn parse_int(&mut self) -> Result<PyVal, String> {
        let start = self.pos;
        if self.peek() == Some('-') {
            self.pos += 1;
        }
        while self.peek().is_some_and(|c| c.is_ascii_digit()) {
            self.pos += 1;
        }
        let s: String = self.chars.get(start..self.pos).map(|slice| slice.iter().collect()).unwrap_or_default();
        let value = s.parse::<i64>().map_err(|_| format!("invalid integer `{s}`"))?;
        Ok(PyVal::Int(value))
    }

    fn parse_string(&mut self) -> Result<String, String> {
        let quote = self.bump().ok_or_else(|| "unterminated string".to_string())?;
        let mut out = String::new();
        loop {
            let c = self.bump().ok_or_else(|| "unterminated string".to_string())?;
            if c == quote {
                break;
            }
            if c != '\\' {
                out.push(c);
                continue;
            }
            let esc = self.bump().ok_or_else(|| "unterminated escape sequence".to_string())?;
            match esc {
                '\\' => out.push('\\'),
                '\'' => out.push('\''),
                '"' => out.push('"'),
                'n' => out.push('\n'),
                'r' => out.push('\r'),
                't' => out.push('\t'),
                'x' => {
                    let v = self.read_hex(2)?;
                    out.push(char::from_u32(v).ok_or_else(|| format!("invalid escape \\x{v:02x}"))?);
                }
                'u' => {
                    let v = self.read_hex(4)?;
                    out.push(char::from_u32(v).ok_or_else(|| format!("invalid escape \\u{v:04x}"))?);
                }
                'U' => {
                    let v = self.read_hex(8)?;
                    out.push(char::from_u32(v).ok_or_else(|| format!("invalid escape \\U{v:08x}"))?);
                }
                other => {
                    out.push('\\');
                    out.push(other);
                }
            }
        }
        Ok(out)
    }

    fn read_hex(&mut self, n: usize) -> Result<u32, String> {
        let mut value: u32 = 0;
        for _ in 0..n {
            let c = self.bump().ok_or_else(|| "unterminated hex escape".to_string())?;
            let digit = c.to_digit(16).ok_or_else(|| format!("invalid hex digit `{c}` in escape"))?;
            value = value
                .checked_mul(16)
                .and_then(|v| v.checked_add(digit))
                .ok_or_else(|| "hex escape overflow".to_string())?;
        }
        Ok(value)
    }
}

fn parse_generic_literal(raw: &str) -> Result<PyVal, String> {
    let text = raw.trim();
    if text.is_empty() {
        return Err("value is empty".to_string());
    }
    if let Ok(v) = serde_json::from_str::<Value>(text) {
        return json_to_pyval(&v);
    }
    let mut parser = PyParser::new(text);
    let value = parser.parse_value()?;
    parser.skip_ws();
    if !parser.is_eof() {
        return Err(format!("unexpected trailing text at position {}", parser.pos));
    }
    Ok(value)
}

fn json_to_pyval(v: &Value) -> Result<PyVal, String> {
    match v {
        Value::String(s) => Ok(PyVal::Str(s.clone())),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Ok(PyVal::Int(i))
            } else if let Some(u) = n.as_u64() {
                i64::try_from(u).map(PyVal::Int).map_err(|_| format!("integer {u} is out of range"))
            } else {
                Err(format!("non-integer number `{n}`"))
            }
        }
        Value::Array(items) => {
            let mut out = Vec::new();
            for item in items {
                out.push(json_to_pyval(item)?);
            }
            Ok(PyVal::List(out))
        }
        Value::Object(map) => {
            let mut out = Vec::new();
            for (k, v) in map {
                out.push((PyVal::Str(k.clone()), json_to_pyval(v)?));
            }
            Ok(PyVal::Dict(out))
        }
        Value::Null | Value::Bool(_) => Err("unsupported literal value".to_string()),
    }
}

fn string_items(items: &[PyVal], what: &str) -> Result<Vec<String>, String> {
    let mut out = Vec::new();
    for item in items {
        let PyVal::Str(s) = item else {
            return Err(format!("{what} entries must be strings"));
        };
        out.push(s.clone());
    }
    Ok(out)
}

fn check_contiguous_ids(pairs: &[(i64, String)]) -> Result<(), String> {
    for (index, (id, _)) in pairs.iter().enumerate() {
        if *id != index as i64 {
            return Err(format!("class id keys must be contiguous from 0 (found `{id}` at position {index})"));
        }
    }
    Ok(())
}

fn names_from_pylit(val: &PyVal) -> Result<Vec<String>, String> {
    match val {
        PyVal::List(items) => string_items(items, "class names"),
        PyVal::Dict(entries) => {
            let mut pairs: Vec<(i64, String)> = Vec::new();
            for (k, v) in entries {
                let id = match k {
                    PyVal::Int(i) => *i,
                    PyVal::Str(s) => s.parse::<i64>().map_err(|_| format!("class id key `{s}` is not an integer"))?,
                    _ => return Err("mapping keys must be class ids".to_string()),
                };
                let PyVal::Str(label) = v else {
                    return Err(format!("label for class id {id} is not a string"));
                };
                pairs.push((id, label.clone()));
            }
            pairs.sort_by_key(|(id, _)| *id);
            check_contiguous_ids(&pairs)?;
            Ok(pairs.into_iter().map(|(_, label)| label).collect())
        }
        PyVal::Str(_) | PyVal::Int(_) => Err("expected a list or mapping of class names".to_string()),
    }
}

fn parse_names_metadata(raw: &str) -> Result<Vec<String>, String> {
    let val = parse_generic_literal(raw)?;
    let names = names_from_pylit(&val)?;
    validate_name_list(&names, "class names")?;
    Ok(names)
}

fn py_int_list(val: &PyVal, what: &str) -> Result<Vec<i64>, String> {
    match val {
        PyVal::Int(v) => Ok(vec![*v]),
        PyVal::List(items) => {
            let mut out = Vec::new();
            for item in items {
                let PyVal::Int(v) = item else {
                    return Err(format!("{what} must be integers"));
                };
                out.push(*v);
            }
            Ok(out)
        }
        _ => Err(format!("{what} must be an integer or a list of integers")),
    }
}

fn parse_imgsz(raw: &str) -> Result<(u32, u32), String> {
    let val = parse_generic_literal(raw)?;
    let values = py_int_list(&val, "imgsz dimensions")?;
    let (first, second) = match values.as_slice() {
        [one] => (*one, *one),
        [h, w] => (*h, *w),
        _ => return Err("expected one or two integers".to_string()),
    };
    if first <= 0 || second <= 0 || first > 65536 || second > 65536 {
        return Err(format!("dimensions {first}x{second} are outside 1..=65536"));
    }
    let h = u32::try_from(first).map_err(|_| format!("height {first} is out of range"))?;
    let w = u32::try_from(second).map_err(|_| format!("width {second} is out of range"))?;
    Ok((h, w))
}

fn parse_kpt_shape(raw: &str) -> Result<(usize, usize), String> {
    let val = parse_generic_literal(raw)?;
    let values = py_int_list(&val, "kpt_shape")?;
    let (nk, dims) = match values.as_slice() {
        [nk, dims] => (*nk, *dims),
        _ => return Err("expected exactly two integers [nk, values_per_keypoint]".to_string()),
    };
    if nk <= 0 || dims <= 0 {
        return Err("values must be positive".to_string());
    }
    let nk = usize::try_from(nk).map_err(|_| format!("keypoint count {nk} is out of range"))?;
    let dims = usize::try_from(dims).map_err(|_| format!("keypoint dimension {dims} is out of range"))?;
    Ok((nk, dims))
}

fn parse_kpt_names(raw: &str) -> Result<Vec<Vec<String>>, String> {
    let val = parse_generic_literal(raw)?;
    let lists = match val {
        PyVal::List(items) => vec![string_items(&items, "keypoint names")?],
        PyVal::Dict(entries) => {
            let mut out = Vec::new();
            for (_, v) in &entries {
                let PyVal::List(items) = v else {
                    return Err("mapping values must be lists of keypoint names".to_string());
                };
                out.push(string_items(items, "keypoint names")?);
            }
            if out.is_empty() {
                return Err("mapping is empty".to_string());
            }
            out
        }
        _ => return Err("expected a list of keypoint names or a mapping of class ids to name lists".to_string()),
    };
    for list in &lists {
        validate_name_list(list, "keypoint names")?;
    }
    Ok(lists)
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
        assert_eq!(sha256_hex(b"abc"), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    }
}
