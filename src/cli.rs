//! One-shot inference CLI (`dlengine predict`) backed by the in-process engine.

use crate::engine::{self, DeviceRequest, Engine, SourceInput};
use crate::export::{self, ExportFormat};
use crate::err::CErr;
use crate::manifest::Task;
use crate::pb;
use crate::runtime;
use crate::status::StatusArgs;
use bytes::Bytes;
use clap::{Args, Parser, Subcommand};
use serde::Serialize;
use std::path::{Path, PathBuf};
use std::time::Instant;

const MODEL_ID: &str = "cli";
const MAX_SOURCE_ITEMS: usize = engine::MAX_ITEMS;
const IMAGE_EXTENSIONS: &[&str] = &["jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff", "jp2"];

#[derive(Parser, Debug)]
#[command(
    name = "dlengine",
    version = "0.1.0",
    disable_version_flag = true,
    about = "Vleny inference engine (gRPC server) and one-shot inference CLI",
    args_conflicts_with_subcommands = true,
    after_help = "Run `dlengine predict --help` for one-shot inference options, \
        or `dlengine inspect --help` to validate a model package."
)]
pub struct Cli {
    /// Server listen address `host:port` (loopback only).
    #[arg(
        long,
        visible_alias = "addr",
        value_name = "HOST:PORT",
        default_value = "127.0.0.1:0",
        value_parser = parse_listen
    )]
    pub listen: (String, u16),
    /// Server listen port; overrides the port in --listen.
    #[arg(long, value_name = "PORT", value_parser = clap::value_parser!(u16))]
    pub port: Option<u16>,
    /// Absolute path of the endpoint descriptor to publish (server mode).
    #[arg(long, value_name = "PATH")]
    pub endpoint: Option<PathBuf>,
    /// Execution device: auto, cpu, cuda[:N], or a comma-separated list of cuda[:N].
    #[arg(long, value_name = "DEVICE", default_value = "auto", value_parser = parse_device)]
    pub device: DeviceRequest,
    /// Print the engine version and exit.
    #[arg(short = 'V', long)]
    pub version: bool,
    #[command(subcommand)]
    pub command: Option<Command>,
}

#[derive(Subcommand, Debug)]
pub enum Command {
    /// Run one-shot inference on images with a local .vlenym model
    Predict(PredictArgs),
    /// Validate a local .vlenym model package offline (no ONNX Runtime, no network)
    Inspect(InspectArgs),
    /// Check the local environment (env vars, ONNX Runtime, CUDA, endpoint, locks) before startup
    Doctor(DoctorArgs),
    /// Print official download links for runtime dependencies (offline, static data)
    Deps(DepsArgs),
    /// Query a running engine's status via GetSystemInfo
    Status(StatusArgs),
    /// Pack a local ONNX model into a .vlenym package, presetting manifest fields from ONNX
    /// metadata and asking interactively for anything missing (offline)
    Pack(Box<PackArgs>),
}

#[derive(Args, Debug, Clone)]
pub struct PackArgs {
    /// Local ONNX model file to embed as `model.onnx`.
    #[arg(value_name = "ONNX")]
    pub onnx: PathBuf,

    /// Existing manifest.json. When omitted, `pack` presets fields from ONNX metadata and graph
    /// shapes, then asks for anything still missing on the terminal (or uses the --pack-* flags).
    #[arg(long, value_name = "PATH")]
    pub manifest: Option<PathBuf>,

    /// Output `.vlenym` package path; defaults to the ONNX file with a `.vlenym` extension.
    #[arg(short, long, value_name = "PATH")]
    pub output: Option<PathBuf>,

    /// Model family: yolov8 or yolov11 (overrides preset metadata).
    #[arg(long, value_name = "FAMILY")]
    pub family: Option<String>,

    /// Task type: classification, detection, segmentation, obb or pose.
    #[arg(long, value_name = "TASK")]
    pub task: Option<String>,

    /// Profile version such as 1.0.
    #[arg(long, value_name = "VERSION")]
    pub profile_version: Option<String>,

    /// Comma-separated class labels in class_id order (overrides ONNX names metadata).
    #[arg(long, value_name = "LABELS")]
    pub labels: Option<String>,

    /// Read class labels from a file, one label per line.
    #[arg(long, value_name = "PATH")]
    pub labels_file: Option<PathBuf>,

    /// Comma-separated keypoint names in order (pose task).
    #[arg(long, value_name = "NAMES")]
    pub keypoint_names: Option<String>,

    /// Input height in pixels (overrides ONNX input shape / imgsz metadata).
    #[arg(long, value_name = "N")]
    pub height: Option<u32>,

    /// Input width in pixels (overrides ONNX input shape / imgsz metadata).
    #[arg(long, value_name = "N")]
    pub width: Option<u32>,

    /// Input channel order: RGB or BGR.
    #[arg(long, value_name = "FORMAT")]
    pub color_format: Option<String>,

    /// Graph output tensor name bound to role `detections` (or `pose_detections` for pose).
    #[arg(long, value_name = "TENSOR")]
    pub detections_output: Option<String>,

    /// Graph output tensor name bound to role `prototypes` (segmentation).
    #[arg(long, value_name = "TENSOR")]
    pub prototypes_output: Option<String>,

    /// Graph output tensor name bound to role `scores` (classification).
    #[arg(long, value_name = "TENSOR")]
    pub scores_output: Option<String>,

    /// Package inference.params overrides as a JSON object, e.g. '{"conf_threshold":0.4}'.
    #[arg(long, value_name = "JSON")]
    pub params: Option<String>,

    /// Also write the generated manifest.json to this path (conflicts with --manifest).
    #[arg(long, value_name = "PATH", conflicts_with = "manifest")]
    pub manifest_out: Option<PathBuf>,

    /// Force interactive prompts even when stdin is not a terminal.
    #[arg(short, long, conflicts_with = "non_interactive")]
    pub interactive: bool,

    /// Never prompt; fail when a required field cannot be preset or passed by flag.
    #[arg(long, conflicts_with = "interactive")]
    pub non_interactive: bool,
}

#[derive(Args, Debug, Clone)]
pub struct InspectArgs {
    /// Path to a local .vlenym model package.
    #[arg(short, long, value_name = "PATH")]
    pub model: PathBuf,

    /// Output structured JSON instead of text.
    #[arg(long)]
    pub json: bool,
}

#[derive(Args, Debug, Clone)]
pub struct DoctorArgs {
    /// Output structured JSON instead of text.
    #[arg(long)]
    pub json: bool,

    /// Also validate this local .vlenym model package (same checks as `dlengine inspect`).
    #[arg(short, long, value_name = "PATH")]
    pub model: Option<PathBuf>,
}

#[derive(Args, Debug, Clone)]
pub struct DepsArgs {
    /// Output structured JSON instead of text.
    #[arg(long)]
    pub json: bool,
}

fn parse_device(s: &str) -> Result<DeviceRequest, String> {
    DeviceRequest::parse(s)
}

fn parse_listen(s: &str) -> Result<(String, u16), String> {
    let Some((host, port)) = s.rsplit_once(':') else {
        return Err(format!("invalid listen address `{s}`: expected host:port"));
    };
    // Brackets are allowed only around a literal IPv6 address (`[::1]:PORT`); reject stray
    // or unbalanced brackets instead of trimming them.
    let (host, bracketed) = if let Some(rest) = host.strip_prefix('[') {
        let Some(inner) = rest.strip_suffix(']') else {
            return Err(format!("invalid listen host `{host}`: unbalanced brackets"));
        };
        if inner.contains(['[', ']']) {
            return Err(format!("invalid listen host `{host}`: unexpected bracket"));
        }
        (inner, true)
    } else if host.contains(['[', ']']) {
        return Err(format!("invalid listen host `{host}`: unexpected bracket"));
    } else {
        (host, false)
    };
    // Brackets are only for IPv6 literals; a bare IPv4 or IPv6 address is also accepted.
    let valid = if bracketed {
        host.parse::<std::net::Ipv6Addr>().is_ok()
    } else {
        host.parse::<std::net::Ipv6Addr>().is_ok() || host.parse::<std::net::Ipv4Addr>().is_ok()
    };
    if !valid {
        return Err(format!("invalid listen host `{host}`: expected an IP address"));
    }
    if port.is_empty() || !port.bytes().all(|b| b.is_ascii_digit()) {
        return Err(format!("invalid listen port `{port}`"));
    }
    let port: u16 = port.parse().map_err(|_| format!("invalid listen port `{port}`"))?;
    Ok((host.to_string(), port))
}

#[derive(Args, Debug, Clone)]
pub struct PredictArgs {
    /// Path to a local .vlenym model package.
    #[arg(short, long, value_name = "PATH")]
    pub model: PathBuf,

    /// Image files or directories (directories are scanned for images); repeatable.
    #[arg(short, long, value_name = "PATH", required = true, action = clap::ArgAction::Append)]
    pub source: Vec<PathBuf>,

    /// Execution device: auto, cpu, cuda[:N], or a comma-separated list of cuda[:N].
    #[arg(long, value_name = "DEVICE", default_value = "auto", value_parser = parse_device)]
    pub device: DeviceRequest,

    /// Classification: return classes with score strictly greater than CONF.
    /// Other tasks: confidence threshold. Default: model manifest value or engine default.
    #[arg(long, value_name = "CONF", value_parser = parse_unit_interval)]
    pub conf: Option<f64>,

    /// NMS IoU threshold for detection, segmentation, obb and pose.
    #[arg(long, value_name = "IOU", value_parser = parse_unit_interval)]
    pub iou: Option<f64>,

    /// Maximum number of detections per image.
    #[arg(long, value_name = "N", value_parser = parse_positive_i64)]
    pub max_det: Option<i64>,

    /// Class-agnostic NMS (detection, segmentation, obb and pose). Bare flag means true.
    #[arg(long, num_args = 0..=1, default_missing_value = "true", action = clap::ArgAction::Set)]
    pub agnostic_nms: Option<bool>,
    /// Output structured JSON (aligned with the protocol InferResult) instead of text.
    #[arg(long)]
    pub json: bool,

    /// Export results as annotation files to stdout instead of text/JSON: jsonl (one line per
    /// image), coco (one COCO detection document), or yolo (one label file per image).
    #[arg(long, value_enum, value_name = "FORMAT", conflicts_with = "json")]
    pub format: Option<ExportFormat>,

    /// Render detections onto the source images and write PNG overlays next to each image
    /// (`<stem>.render.png`); stdout then lists the written paths.
    #[arg(long, conflicts_with = "json")]
    pub render: bool,
}

fn parse_unit_interval(s: &str) -> Result<f64, String> {
    let v: f64 = s.parse().map_err(|_| format!("`{s}` is not a number"))?;
    if !v.is_finite() || !(0.0..=1.0).contains(&v) {
        return Err(format!("`{s}` must be a finite number in [0, 1]"));
    }
    Ok(v)
}

fn parse_positive_i64(s: &str) -> Result<i64, String> {
    let v: i64 = s.parse().map_err(|_| format!("`{s}` is not an integer"))?;
    if v <= 0 {
        return Err(format!("`{s}` must be a positive integer"));
    }
    Ok(v)
}

/// Build the inference params from explicitly provided CLI options.
fn build_params(args: &PredictArgs) -> Vec<pb::Param> {
    use crate::manifest::ParamValue;
    let mut params = Vec::new();
    if let Some(conf) = args.conf {
        params.push(ParamValue::Number(conf).to_proto("conf_threshold"));
    }
    if let Some(iou) = args.iou {
        params.push(ParamValue::Number(iou).to_proto("iou_threshold"));
    }
    if let Some(max_det) = args.max_det {
        params.push(ParamValue::Integer(max_det).to_proto("max_det"));
    }
    if let Some(agnostic) = args.agnostic_nms {
        params.push(ParamValue::Bool(agnostic).to_proto("agnostic_nms"));
    }
    params
}

/// Expand `--source` entries into an ordered image file list, scanning directories by suffix.
fn expand_sources(sources: &[PathBuf]) -> Result<Vec<PathBuf>, String> {
    let mut out = Vec::new();
    for src in sources {
        if src.is_dir() {
            let mut entries: Vec<PathBuf> = Vec::new();
            for entry in
                std::fs::read_dir(src).map_err(|e| format!("cannot read source directory `{}`: {e}", src.display()))?
            {
                let Ok(entry) = entry else { continue };
                let p = entry.path();
                if p.is_file() && has_image_extension(&p) {
                    entries.push(p);
                    if entries.len() > MAX_SOURCE_ITEMS {
                        return Err(format!(
                            "too many input images in `{}`; at most {MAX_SOURCE_ITEMS} per run",
                            src.display()
                        ));
                    }
                }
            }
            entries.sort();
            if entries.is_empty() {
                return Err(format!("source directory `{}` contains no images", src.display()));
            }
            out.extend(entries);
        } else if src.is_file() {
            out.push(src.clone());
        } else {
            return Err(format!("source `{}` does not exist", src.display()));
        }
        if out.len() > MAX_SOURCE_ITEMS {
            return Err(format!("too many input images; at most {MAX_SOURCE_ITEMS} per run"));
        }
    }
    if out.is_empty() {
        return Err("no input images: pass at least one --source".to_string());
    }
    Ok(out)
}

fn has_image_extension(p: &Path) -> bool {
    p.extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .is_some_and(|e| IMAGE_EXTENSIONS.contains(&e.as_str()))
}

struct InferOutcome {
    model: engine::ModelResponse,
    task: Task,
    files: Vec<PathBuf>,
    /// Image dimensions parsed from the bytes read for inference (populated for `--format`).
    dims: Vec<Result<export::ImageDims, String>>,
    /// Original encoded image bytes recovered after inference (populated for `--render`).
    images: Vec<Bytes>,
    result: pb::InferResult,
}

fn run_predict_inner(args: &PredictArgs) -> Result<InferOutcome, String> {
    if !args.model.is_file() {
        return Err(format!("model package `{}` does not exist", args.model.display()));
    }
    let files = expand_sources(&args.source)?;

    // One-shot run: keep the engine state private and clean it up on exit.
    let tmp = tempfile::Builder::new()
        .prefix("dlengine-cli-")
        .tempdir()
        .map_err(|e| format!("cannot create temporary state directory: {e}"))?;
    runtime::prepare_cuda_environment();
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| format!("cannot start async runtime: {e}"))?;
    let outcome = rt.block_on(run_async(args, files, tmp.path().to_path_buf()));
    drop(rt);
    drop(tmp);
    outcome
}

async fn run_async(args: &PredictArgs, files: Vec<PathBuf>, state_dir: PathBuf) -> Result<InferOutcome, String> {
    let engine = Engine::new_with_device_and_store(args.device.clone(), state_dir);
    let model_path = args
        .model
        .to_str()
        .ok_or_else(|| format!("model package path `{}` is not valid UTF-8", args.model.display()))?
        .to_string();
    let model = {
        let engine = engine.clone();
        tokio::task::spawn_blocking(move || engine.register_model(MODEL_ID, SourceInput::Path(model_path)))
            .await
            .map_err(|e| format!("task join error: {e}"))?
            .map_err(|e| e.to_string())?
    };
    let task = model.task_type;

    // Pre-check sizes before reading so an oversized file is rejected without allocating it.
    let mut total_size: u64 = 0;
    for path in &files {
        let meta = std::fs::metadata(path).map_err(|e| format!("cannot read image `{}`: {e}", path.display()))?;
        let len = meta.len();
        if len > engine::MAX_ITEM_PAYLOAD_BYTES {
            return Err(format!("image `{}` exceeds the 128 MiB payload limit", path.display()));
        }
        total_size = total_size.saturating_add(len);
        if total_size > engine::MAX_INLINE_PAYLOAD_BYTES {
            return Err("total image payload exceeds the 128 MiB inline limit".to_string());
        }
    }
    let mut items = Vec::with_capacity(files.len());
    let mut dims = Vec::new();
    if args.format.is_some() {
        dims.reserve(files.len());
    }
    for path in &files {
        let data = std::fs::read(path).map_err(|e| format!("cannot read image `{}`: {e}", path.display()))?;
        if data.len() as u64 > engine::MAX_ITEM_PAYLOAD_BYTES {
            return Err(format!("image `{}` exceeds the 128 MiB payload limit", path.display()));
        }
        if args.format.is_some() {
            dims.push(export::image_dims(path, &data));
        }
        items.push(pb::InferItem {
            frame: None,
            payload: Some(pb::PixelPayload {
                storage: Some(pb::pixel_payload::Storage::Encoded(pb::EncodedImage {
                    data: Bytes::from(data),
                    format: None,
                })),
            }),
        });
    }
    let req = std::sync::Arc::new(pb::InferRequest {
        model_id: MODEL_ID.to_string(),
        sha256: None,
        request_id: None,
        params: build_params(args),
        items,
        input_size: None,
    });

    let result = {
        let engine = engine.clone();
        let req = std::sync::Arc::clone(&req);
        tokio::task::spawn_blocking(move || {
            engine::execute_prepared(&engine, &req, "", false, false, Instant::now()).map(|(result, _lease)| result)
        })
        .await
        .map_err(|e| format!("task join error: {e}"))?
        .map_err(|e| describe_error(&e))?
    };
    let images = if args.render {
        let req = std::sync::Arc::try_unwrap(req)
            .map_err(|_| "internal error: inference request still shared".to_string())?;
        req.items
            .into_iter()
            .filter_map(|item| match item.payload {
                Some(pb::PixelPayload { storage: Some(pb::pixel_payload::Storage::Encoded(enc)) }) => Some(enc.data),
                _ => None,
            })
            .collect()
    } else {
        Vec::new()
    };
    Ok(InferOutcome { model, task, files, dims, images, result })
}

fn describe_error(e: &CErr) -> String {
    let mut msg = format!("{}: {}", e.code.proto().as_str_name(), e.message);
    if let Some(p) = &e.field_path {
        msg.push_str(&format!(" (field `{p}`)"));
    }
    msg
}

// ---------------- output ----------------

#[derive(Serialize)]
struct JsonOutput<'a> {
    model: JsonModel<'a>,
    results: Vec<JsonItem<'a>>,
    timing: JsonTiming,
}

#[derive(Serialize)]
struct JsonModel<'a> {
    family: &'a str,
    task: &'a str,
    sha256: &'a str,
    profile_version: &'a str,
}

#[derive(Serialize)]
struct JsonItem<'a> {
    source: String,
    width: u32,
    height: u32,
    detections: Vec<JsonDetection<'a>>,
    scores: Vec<JsonScore<'a>>,
}

#[derive(Serialize)]
struct JsonDetection<'a> {
    class_id: i32,
    label: &'a str,
    score: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    bbox: Option<[f32; 4]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    quad: Option<[f32; 8]>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    keypoints: Vec<JsonKeypoint<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    mask_rle: Option<String>,
}

#[derive(Serialize)]
struct JsonKeypoint<'a> {
    name: &'a str,
    x: f32,
    y: f32,
    visibility: f32,
}

#[derive(Serialize)]
struct JsonScore<'a> {
    class_id: i32,
    label: &'a str,
    score: f32,
}

#[derive(Serialize)]
struct JsonTiming {
    total_ns: u64,
    wait_ns: u64,
    preprocess_ns: u64,
    infer_ns: u64,
    postprocess_ns: u64,
}

fn json_item<'a>(file: &Path, item: &'a pb::ItemResult) -> JsonItem<'a> {
    JsonItem {
        source: file.to_string_lossy().into_owned(),
        width: item.width,
        height: item.height,
        detections: item
            .detections
            .iter()
            .map(|d| JsonDetection {
                class_id: d.class_id,
                label: &d.label,
                score: d.score,
                bbox: d.bbox.map(|b| [b.x1, b.y1, b.x2, b.y2]),
                quad: d.quad.map(|q| [q.x1, q.y1, q.x2, q.y2, q.x3, q.y3, q.x4, q.y4]),
                keypoints: d
                    .keypoints
                    .iter()
                    .map(|k| JsonKeypoint { name: &k.name, x: k.x, y: k.y, visibility: k.visibility })
                    .collect(),
                mask_rle: if d.mask_rle.is_empty() { None } else { Some(hex::encode(&d.mask_rle)) },
            })
            .collect(),
        scores: item
            .scores
            .iter()
            .map(|s| JsonScore { class_id: s.class_id, label: &s.label, score: s.score })
            .collect(),
    }
}

fn print_json(outcome: &InferOutcome) -> Result<(), String> {
    let timing = outcome.result.timing.as_ref();
    let doc = JsonOutput {
        model: JsonModel {
            family: &outcome.model.family,
            task: outcome.task.as_str(),
            sha256: &outcome.model.sha256,
            profile_version: &outcome.model.profile_version,
        },
        results: outcome.files.iter().zip(outcome.result.results.iter()).map(|(f, item)| json_item(f, item)).collect(),
        timing: JsonTiming {
            total_ns: timing.map_or(0, |t| t.total_ns),
            wait_ns: timing.map_or(0, |t| t.wait_ns),
            preprocess_ns: timing.map_or(0, |t| t.preprocess_ns),
            infer_ns: timing.map_or(0, |t| t.infer_ns),
            postprocess_ns: timing.map_or(0, |t| t.postprocess_ns),
        },
    };
    let s = serde_json::to_string_pretty(&doc).map_err(|e| format!("cannot serialize JSON output: {e}"))?;
    write_stdout(&format!("{s}\n"))
}

/// Write text to stdout, reporting write failures (e.g. closed pipe) instead of panicking.
fn write_stdout(s: &str) -> Result<(), String> {
    use std::io::Write;
    let stdout = std::io::stdout();
    let mut lock = stdout.lock();
    lock.write_all(s.as_bytes()).and_then(|()| lock.flush()).map_err(|e| format!("cannot write output: {e}"))
}

fn print_text(outcome: &InferOutcome) -> Result<(), String> {
    let mut out = String::new();
    out.push_str(&format!(
        "model: family={} task={} profile_version={} sha256={}\n",
        outcome.model.family,
        outcome.task.as_str(),
        outcome.model.profile_version,
        outcome.model.sha256
    ));
    for (file, item) in outcome.files.iter().zip(outcome.result.results.iter()) {
        out.push_str(&format!("{}:\n", file.display()));
        if outcome.task == Task::Classification {
            if item.scores.is_empty() {
                out.push_str("  (no classes above threshold)\n");
            }
            for s in &item.scores {
                out.push_str(&format!("  [{}] {} score={:.4}\n", s.class_id, s.label, s.score));
            }
            continue;
        }
        if item.detections.is_empty() {
            out.push_str("  (no detections)\n");
        }
        for d in &item.detections {
            let mut line = format!("  [{}] {} score={:.4}", d.class_id, d.label, d.score);
            if let Some(b) = &d.bbox {
                line.push_str(&format!(" bbox=[{:.2},{:.2},{:.2},{:.2}]", b.x1, b.y1, b.x2, b.y2));
            }
            if let Some(q) = &d.quad {
                line.push_str(&format!(
                    " quad=[{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2},{:.2}]",
                    q.x1, q.y1, q.x2, q.y2, q.x3, q.y3, q.x4, q.y4
                ));
            }
            if !d.keypoints.is_empty() {
                let kps: Vec<String> = d
                    .keypoints
                    .iter()
                    .map(|k| format!("{}:({:.2},{:.2},{:.2})", k.name, k.x, k.y, k.visibility))
                    .collect();
                line.push_str(&format!(" keypoints=[{}]", kps.join(", ")));
            }
            if !d.mask_rle.is_empty() {
                line.push_str(&format!(" mask_rle_bytes={}", d.mask_rle.len()));
            }
            out.push_str(&line);
            out.push('\n');
        }
    }
    if let Some(t) = &outcome.result.timing {
        out.push_str(&format!(
            "timing: total={:.2}ms preprocess={:.2}ms infer={:.2}ms postprocess={:.2}ms\n",
            t.total_ns as f64 / 1e6,
            t.preprocess_ns as f64 / 1e6,
            t.infer_ns as f64 / 1e6,
            t.postprocess_ns as f64 / 1e6
        ));
    }
    write_stdout(&out)
}

/// Export results in the selected `--format`, if any.
fn print_export(outcome: &InferOutcome, format: ExportFormat) -> Result<(), String> {
    let dims: Vec<export::ImageDims> = outcome.dims.iter().cloned().collect::<Result<_, _>>()?;
    match format {
        ExportFormat::Jsonl => {
            let mut out = String::new();
            for ((file, dim), item) in outcome.files.iter().zip(&dims).zip(&outcome.result.results) {
                out.push_str(&export::jsonl_line(file, *dim, item)?);
                out.push('\n');
            }
            write_stdout(&out)
        }
        ExportFormat::Coco => {
            let doc = export::coco_document(&outcome.files, &dims, &outcome.result.results, &outcome.model.labels);
            let s = serde_json::to_string_pretty(&doc).map_err(|e| format!("cannot serialize COCO output: {e}"))?;
            write_stdout(&format!("{s}\n"))
        }
        ExportFormat::Yolo => {
            let mut out = String::new();
            for ((file, dim), item) in outcome.files.iter().zip(&dims).zip(&outcome.result.results) {
                let lines = export::yolo_lines(outcome.task, *dim, item);
                out.push_str(&format!("# {}\n", file.display()));
                for line in lines {
                    out.push_str(&line);
                    out.push('\n');
                }
            }
            write_stdout(&out)
        }
    }
}

/// Render overlays for every input image, writing `<stem>.render.png` next to each source.
fn print_render(outcome: &InferOutcome) -> Result<(), String> {
    let mut out = String::new();
    for ((file, item), data) in outcome.files.iter().zip(&outcome.result.results).zip(&outcome.images) {
        let png = export::render_png(data, item).map_err(|e| format!("cannot render `{}`: {e}", file.display()))?;
        let path = export::render_output_path(file);
        std::fs::write(&path, &png).map_err(|e| format!("cannot write rendered image `{}`: {e}", path.display()))?;
        out.push_str(&format!("{}\n", path.display()));
    }
    write_stdout(&out)
}

/// Run the `predict` subcommand and return the process exit code.
pub fn run_predict(args: &PredictArgs) -> i32 {
    match run_predict_inner(args) {
        Ok(outcome) => {
            let res = if let Some(format) = args.format {
                print_export(&outcome, format)
            } else if args.render {
                print_render(&outcome)
            } else if args.json {
                print_json(&outcome)
            } else {
                print_text(&outcome)
            };
            match res {
                Ok(()) => 0,
                Err(e) => {
                    eprintln!("dlengine: {e}");
                    1
                }
            }
        }
        Err(e) => {
            eprintln!("dlengine: {e}");
            1
        }
    }
}
