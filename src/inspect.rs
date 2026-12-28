//! Offline model package inspection (`dlengine inspect`).

use crate::cli::InspectArgs;
use crate::engine;
use crate::err::{CErr, CResult};
use crate::manifest::{ParamValue, Precision};
use crate::onnx_check::{self, Dim, GraphInfo, TensorInfo};
use crate::manifest::Manifest;
use crate::vlenym;
use serde::Serialize;
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Debug, Serialize)]
pub struct InspectReport {
    pub ok: bool,
    pub path: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<ModelReport>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<ErrorReport>,
}

#[derive(Debug, Serialize)]
pub struct ModelReport {
    pub family: String,
    pub task_type: String,
    pub task: String,
    pub profile_version: String,
    pub precision: String,
    pub sha256: String,
    pub model_format: String,
    pub opset: i64,
    pub batchable: bool,
    pub inputs: Vec<TensorReport>,
    pub outputs: Vec<TensorReport>,
    pub labels: Vec<String>,
    pub keypoint_names: Vec<String>,
    pub params: BTreeMap<String, serde_json::Value>,
}

#[derive(Debug, Serialize)]
pub struct TensorReport {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<JsonDim>,
}

#[derive(Debug, Serialize)]
#[serde(untagged)]
pub enum JsonDim {
    Static(i64),
    Dynamic(&'static str),
}

#[derive(Debug, Serialize)]
pub struct ErrorReport {
    pub code: String,
    pub message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub field_path: Option<String>,
}

fn param_json(v: &ParamValue) -> serde_json::Value {
    match v {
        ParamValue::Number(n) => serde_json::json!(n),
        ParamValue::Integer(i) => serde_json::json!(i),
        ParamValue::Bool(b) => serde_json::json!(b),
        ParamValue::String(s) => serde_json::json!(s),
    }
}

fn tensor_report(t: &TensorInfo) -> TensorReport {
    TensorReport {
        name: t.name.clone(),
        dtype: onnx_check::dtype_name(t.elem_type),
        shape: t
            .dims
            .iter()
            .map(|d| match d {
                Dim::Static(v) => JsonDim::Static(*v),
                Dim::Dynamic => JsonDim::Dynamic("dynamic"),
            })
            .collect(),
    }
}

fn graph_reports(g: &GraphInfo) -> (Vec<TensorReport>, Vec<TensorReport>) {
    (g.inputs.iter().map(tensor_report).collect(), g.outputs.iter().map(tensor_report).collect())
}

fn model_report(m: &Manifest, graph: &GraphInfo, model_sha256: &str) -> ModelReport {
    let (inputs, outputs) = graph_reports(graph);
    ModelReport {
        family: m.family.clone(),
        task_type: m.task_type.clone(),
        task: m.task.as_str().to_string(),
        profile_version: m.profile_version.clone(),
        precision: graph
            .precision()
            .map(|p| p.as_str().to_string())
            .unwrap_or_else(|| Precision::Float32.as_str().to_string()),
        sha256: model_sha256.to_string(),
        model_format: m.model_format.clone(),
        opset: graph.opset,
        batchable: graph.batchable,
        inputs,
        outputs,
        labels: m.profile_data.labels.clone(),
        keypoint_names: m.profile_data.keypoint_names.clone(),
        params: m.inference_params.iter().map(|(k, v)| (k.clone(), param_json(v))).collect(),
    }
}

/// Validate a local `.vlenym` package completely offline using the same checks as `LoadModel`:
/// container rules, manifest and Profile, `model.onnx` SHA-256, compression/size limits and ONNX
/// graph constraints. No ONNX Runtime loading and no network access.
pub fn inspect_path(path: &Path) -> CResult<ModelReport> {
    let p = path
        .to_str()
        .ok_or_else(|| CErr::package("path", format!("model package path `{}` is not valid UTF-8", path.display())))?;
    let dir = tempfile::tempdir()
        .map_err(|e| CErr::new(crate::err::Code::EngineUnavailable, format!("cannot create temporary directory: {e}")))?;
    let f = engine::open_package_file(p)?;
    let loaded = vlenym::load_package_stream(f, &dir.path().join("model.onnx"))?;
    Ok(model_report(&loaded.manifest, &loaded.graph, &loaded.model_sha256))
}

fn error_report(e: &CErr) -> ErrorReport {
    ErrorReport {
        code: e.code.proto().as_str_name().to_string(),
        message: e.message.clone(),
        field_path: e.field_path.clone(),
    }
}

fn format_shape(shape: &[JsonDim]) -> String {
    let parts: Vec<String> = shape
        .iter()
        .map(|d| match d {
            JsonDim::Static(v) => v.to_string(),
            JsonDim::Dynamic(s) => (*s).to_string(),
        })
        .collect();
    format!("[{}]", parts.join(", "))
}

fn text_success(m: &ModelReport) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "model: family={} task={} profile_version={} precision={}\n",
        m.family, m.task, m.profile_version, m.precision
    ));
    out.push_str(&format!("sha256: {}\n", m.sha256));
    out.push_str(&format!("opset: {}\n", m.opset));
    out.push_str("inputs:\n");
    for t in &m.inputs {
        out.push_str(&format!("  {}: {} {}\n", t.name, t.dtype, format_shape(&t.shape)));
    }
    out.push_str("outputs:\n");
    for t in &m.outputs {
        out.push_str(&format!("  {}: {} {}\n", t.name, t.dtype, format_shape(&t.shape)));
    }
    out.push_str(&format!("labels: {}\n", m.labels.len()));
    if !m.keypoint_names.is_empty() {
        out.push_str(&format!("keypoints: {}\n", m.keypoint_names.len()));
    }
    out
}

fn text_failure(e: &ErrorReport) -> String {
    let mut msg = format!("{}: {}", e.code, e.message);
    if let Some(p) = &e.field_path {
        msg.push_str(&format!(" (field `{p}`)"));
    }
    format!("dlengine: {msg}\n")
}

fn write_stdout(s: &str) -> Result<(), String> {
    use std::io::Write;
    let stdout = std::io::stdout();
    let mut lock = stdout.lock();
    lock.write_all(s.as_bytes())
        .and_then(|()| lock.flush())
        .map_err(|e| format!("cannot write output: {e}"))
}

/// Run the `inspect` subcommand and return the process exit code: 0 when the package passes all
/// checks, 1 when validation fails or output cannot be written.
pub fn run(args: &InspectArgs) -> i32 {
    let path = args.model.display().to_string();
    let report = match inspect_path(&args.model) {
        Ok(model) => InspectReport { ok: true, path, model: Some(model), error: None },
        Err(e) => InspectReport { ok: false, path, model: None, error: Some(error_report(&e)) },
    };
    if args.json {
        match serde_json::to_string_pretty(&report) {
            Ok(s) => {
                if let Err(e) = write_stdout(&format!("{s}\n")) {
                    eprintln!("dlengine: {e}");
                    return 1;
                }
            }
            Err(e) => {
                eprintln!("dlengine: cannot serialize JSON output: {e}");
                return 1;
            }
        }
    } else if let Some(m) = &report.model {
        if let Err(e) = write_stdout(&text_success(m)) {
            eprintln!("dlengine: {e}");
            return 1;
        }
    } else if let Some(err) = &report.error {
        eprint!("{}", text_failure(err));
    }
    if report.ok {
        0
    } else {
        1
    }
}
