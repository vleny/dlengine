//! Protocol conformance adapter (inference-protocol §2/§3/§5).

use super::{as_str, enum_precision, enum_task, get_str, invalid, parse_engine_capabilities, ExecError};
use dlengine::endpoint::{ProtocolRange, ProtocolVersion};
use dlengine::err::CErr;
use dlengine::imaging;
use dlengine::manifest::{self, ColorFormat, EngineCapabilities, ParamValue, Precision, Task};
use dlengine::vlenym;
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};

const MAX_ITEMS: usize = 64;
const MAX_ITEM: u64 = 134_217_728;
const MAX_INLINE: u64 = 134_217_728;
const MAX_TOTAL: u64 = 536_870_912;
const MAX_CHUNK: u64 = 1_048_576;

struct ProtoErr {
    code: &'static str,
    field_path: String,
    message: String,
}

impl ProtoErr {
    fn new(code: &'static str, field_path: impl Into<String>, message: impl Into<String>) -> Self {
        ProtoErr { code, field_path: field_path.into(), message: message.into() }
    }

    fn into_exec(self) -> ExecError {
        ExecError::Spec { code: self.code.to_string(), field_path: self.field_path, message: self.message }
    }
}

fn proto_from_cerr(e: CErr) -> ProtoErr {
    ProtoErr { code: super::code_str(e.code), field_path: e.field_path.unwrap_or_default(), message: e.message }
}

fn non_compliant(field_path: &str) -> ExecError {
    ProtoErr::new("ENGINE_NON_COMPLIANT", field_path, "engine response is not compliant").into_exec()
}

fn protocol_version_unsupported() -> ExecError {
    ProtoErr::new(
        "ENDPOINT_PROTOCOL_VERSION_UNSUPPORTED",
        "protocol_version",
        "engine protocol version range does not support the caller",
    )
    .into_exec()
}

pub fn run_protocol(input: &Value) -> Result<Value, ExecError> {
    let obj = match input.as_object() {
        Some(o) => o,
        None => return Err(invalid("input must be an object")),
    };
    let op = as_str(obj.get("op").ok_or_else(|| invalid("missing `op`"))?, "op")?;
    match op {
        "infer" => run_infer(obj),
        "load_model" => run_load_model(obj),
        "inspect_model" => run_inspect_model(obj),
        "infer_stream" => run_infer_stream(obj),
        "collection" => run_collection(obj),
        "shm" => run_shm(obj),
        "execution" => run_execution(obj),
        "result_size" => run_result_size(obj),
        "first_rpc" => run_first_rpc(obj),
        "get_system_info" => run_get_system_info(obj),
        other => Err(ExecError::Unsupported(format!("unknown protocol op `{other}`"))),
    }
}

// ---------------- Shared helpers ----------------

fn json_u64(v: &Value) -> Option<u64> {
    if let Some(u) = v.as_u64() {
        return Some(u);
    }
    if let Some(i) = v.as_i64() {
        if i >= 0 {
            return Some(i as u64);
        }
    }
    None
}

fn is_lower_hex64(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn enum_color(v: &Value) -> Option<ColorFormat> {
    match v {
        Value::Number(n) => match n.as_u64() {
            Some(1) => Some(ColorFormat::Rgb),
            Some(2) => Some(ColorFormat::Bgr),
            Some(3) => Some(ColorFormat::Gray),
            _ => None,
        },
        Value::String(s) => match s.as_str() {
            "COLOR_FORMAT_RGB" => Some(ColorFormat::Rgb),
            "COLOR_FORMAT_BGR" => Some(ColorFormat::Bgr),
            "COLOR_FORMAT_GRAY" => Some(ColorFormat::Gray),
            _ => None,
        },
        _ => None,
    }
}

fn enum_image(v: &Value) -> Option<&'static str> {
    match v {
        Value::Number(n) => match n.as_u64() {
            Some(1) => Some("jpeg"),
            Some(2) => Some("png"),
            Some(3) => Some("webp"),
            Some(4) => Some("bmp"),
            Some(5) => Some("tiff"),
            Some(6) => Some("jpeg2000"),
            _ => None,
        },
        Value::String(s) => match s.as_str() {
            "IMAGE_FORMAT_JPEG" => Some("jpeg"),
            "IMAGE_FORMAT_PNG" => Some("png"),
            "IMAGE_FORMAT_WEBP" => Some("webp"),
            "IMAGE_FORMAT_BMP" => Some("bmp"),
            "IMAGE_FORMAT_TIFF" => Some("tiff"),
            "IMAGE_FORMAT_JPEG2000" => Some("jpeg2000"),
            _ => None,
        },
        _ => None,
    }
}

fn task_enum_name(task: Task) -> &'static str {
    match task {
        Task::Classification => "TASK_TYPE_CLASSIFICATION",
        Task::Detection => "TASK_TYPE_DETECTION",
        Task::Segmentation => "TASK_TYPE_SEGMENTATION",
        Task::Obb => "TASK_TYPE_OBB",
        Task::Pose => "TASK_TYPE_POSE",
    }
}

enum BytesVal {
    Real(Vec<u8>),
    Virtual(u64),
}

impl BytesVal {
    fn len(&self) -> u64 {
        match self {
            BytesVal::Real(b) => b.len() as u64,
            BytesVal::Virtual(n) => *n,
        }
    }
}

fn bytes_field(obj: &Map<String, Value>, base: &str) -> Result<BytesVal, ExecError> {
    let hk = format!("{base}_hex");
    let sk = format!("{base}_size");
    let has_h = obj.contains_key(&hk);
    let has_s = obj.contains_key(&sk);
    if has_h == has_s {
        return Err(invalid(format!("`{base}` needs exactly one of `{hk}`/`{sk}`")));
    }
    if has_s {
        let n = match json_u64(&obj[&sk]) {
            Some(n) => n,
            None => return Err(invalid(format!("`{sk}` must be a non-negative integer"))),
        };
        Ok(BytesVal::Virtual(n))
    } else {
        let h = as_str(&obj[&hk], &hk)?;
        let b = hex::decode(h).map_err(|_| invalid(format!("`{hk}` is not valid hex")))?;
        Ok(BytesVal::Real(b))
    }
}

// ---------------- Model state ----------------

#[derive(Clone)]
struct ActiveModel {
    sha256: String,
    task: Task,
    target_color: ColorFormat,
    input: manifest::InputSpec,
    params: BTreeMap<String, ParamValue>,
    sem: Value,
    family: String,
    profile_version: String,
}

#[derive(Clone)]
enum ModelInfo {
    Error,
    Active(ActiveModel),
}

fn active_from_manifest(loaded: vlenym::LoadedPackage) -> ActiveModel {
    let m = &loaded.manifest;
    ActiveModel {
        sha256: loaded.model_sha256,
        task: m.task,
        target_color: m.profile_data.input.color_format,
        input: m.profile_data.input.clone(),
        params: m.inference_params.clone(),
        sem: manifest::key_semantics(m),
        family: m.family.clone(),
        profile_version: m.profile_version.clone(),
    }
}

const MODEL_STATES: &[&str] =
    &["MODEL_STATE_READY", "MODEL_STATE_IDLE", "MODEL_STATE_LOADING", "MODEL_STATE_WARMING", "MODEL_STATE_ERROR"];

fn parse_models(
    v: Option<&Value>,
    caps: Option<&EngineCapabilities>,
) -> Result<BTreeMap<String, ModelInfo>, ExecError> {
    let mut models = BTreeMap::new();
    let raw = match v {
        None | Some(Value::Null) => return Ok(models),
        Some(v) => v,
    };
    let arr = match raw.as_array() {
        Some(a) => a,
        None => return Err(invalid("models must be an array")),
    };
    for (idx, ent_v) in arr.iter().enumerate() {
        let ent = match ent_v.as_object() {
            Some(o) => o,
            None => return Err(invalid(format!("models[{idx}] must be an object"))),
        };
        let mid = match ent.get("model_id") {
            Some(Value::String(s)) if !s.is_empty() && s.len() <= 256 => s.clone(),
            _ => return Err(invalid(format!("models[{idx}].model_id is invalid"))),
        };
        if models.contains_key(&mid) {
            return Err(invalid(format!("models[{idx}].model_id is duplicated")));
        }
        let state = match ent.get("state") {
            Some(Value::String(s)) if MODEL_STATES.contains(&s.as_str()) => s.as_str(),
            _ => return Err(invalid(format!("models[{idx}].state is invalid"))),
        };
        if state == "MODEL_STATE_ERROR" {
            models.insert(mid, ModelInfo::Error);
            continue;
        }
        let phex = match ent.get("package_hex") {
            Some(Value::String(s)) if !s.is_empty() => s,
            _ => return Err(invalid(format!("models[{idx}] non-ERROR state needs package_hex"))),
        };
        let pkg = hex::decode(phex).map_err(|_| invalid(format!("models[{idx}].package_hex is not valid hex")))?;
        let loaded = vlenym::load_package_with_caps(pkg, caps)
            .map_err(|e| invalid(format!("models[{idx}] invalid package: {}", e.message)))?;
        models.insert(mid, ModelInfo::Active(active_from_manifest(loaded)));
    }
    Ok(models)
}

fn apply_model_event(
    models: &mut BTreeMap<String, ModelInfo>,
    key: &str,
    val: &Value,
    caps: Option<&EngineCapabilities>,
) -> Result<(), ExecError> {
    if key == "unload" {
        let mid = match val.as_str() {
            Some(s) if !s.is_empty() && s.len() <= 256 => s,
            _ => return Err(invalid("unload requires a valid model_id")),
        };
        models.remove(mid);
        return Ok(());
    }
    let obj = val.as_object().ok_or_else(|| invalid("load must be an object"))?;
    let mid = match obj.get("model_id") {
        Some(Value::String(s)) if !s.is_empty() && s.len() <= 256 => s,
        _ => return Err(invalid("load requires a valid model_id")),
    };
    if models.contains_key(mid) {
        return Err(invalid("load requires an unregistered model_id"));
    }
    let phex = match obj.get("package_hex") {
        Some(Value::String(s)) if !s.is_empty() => s,
        _ => return Err(invalid("load requires package_hex")),
    };
    let pkg = hex::decode(phex).map_err(|_| invalid("load package_hex is not valid hex"))?;
    let loaded = vlenym::load_package_with_caps(pkg, caps)
        .map_err(|e| invalid(format!("load invalid package: {}", e.message)))?;
    models.insert(mid.clone(), ModelInfo::Active(active_from_manifest(loaded)));
    Ok(())
}

fn restart_models(
    models: &mut BTreeMap<String, ModelInfo>,
    sources: &Value,
    caps: Option<&EngineCapabilities>,
) -> Result<(), ExecError> {
    let src = sources
        .as_object()
        .ok_or_else(|| invalid("restart requires an object keyed by registered model_id"))?;
    for k in src.keys() {
        if !models.contains_key(k) {
            return Err(invalid("restart requires registered model_ids"));
        }
    }
    for (mid, pkg_v) in src {
        let ex = match models.get(mid) {
            Some(ModelInfo::Active(ex)) => ex.clone(),
            _ => continue,
        };
        let keep = match pkg_v {
            Value::Null => false,
            Value::String(hexs) => {
                let pkg = hex::decode(hexs).map_err(|_| invalid("restart package is not valid hex"))?;
                match vlenym::load_package_with_caps(pkg, caps) {
                    Ok(loaded) => {
                        let new = active_from_manifest(loaded);
                        new.sha256 == ex.sha256 && dlengine::engine::json_values_equal(&ex.sem, &new.sem)
                    }
                    Err(_) => false,
                }
            }
            _ => return Err(invalid("restart package must be a hex string or null")),
        };
        if !keep {
            models.insert(mid.clone(), ModelInfo::Error);
        }
    }
    Ok(())
}

// ---------------- Request validation ----------------

enum ReqCheck {
    Ok { request_id: String, results: Vec<Value> },
    Fail(ProtoErr),
}

fn dim_json(w: u32, h: u32) -> Value {
    json!({"width": w, "height": h})
}

fn check_params(params: Option<&Value>, task: Task) -> Result<Option<ProtoErr>, ExecError> {
    let Some(pv) = params else { return Ok(None) };
    if pv.is_null() {
        return Ok(None);
    }
    let arr = match pv.as_array() {
        Some(a) => a,
        None => return Err(invalid("params must be an array")),
    };
    if arr.len() > 64 {
        return Ok(Some(ProtoErr::new("BAD_INPUT", "params", "too many params")));
    }
    let allowed = |name: &str| {
        if task == Task::Classification {
            name == "conf_threshold"
        } else {
            matches!(name, "conf_threshold" | "iou_threshold" | "max_det" | "agnostic_nms")
        }
    };
    let mut seen: BTreeSet<String> = BTreeSet::new();
    for p in arr {
        let pobj = match p.as_object() {
            Some(o) => o,
            None => return Err(invalid("params item must be an object")),
        };
        let name = match pobj.get("name") {
            Some(Value::String(s)) if !s.is_empty() && s.len() <= 64 => s.as_str(),
            _ => return Ok(Some(ProtoErr::new("BAD_INPUT", "params", "invalid param name"))),
        };
        let path = format!("params.{name}");
        if seen.contains(name) {
            return Ok(Some(ProtoErr::new("BAD_INPUT", path, "duplicate param")));
        }
        if !allowed(name) {
            return Ok(Some(ProtoErr::new("BAD_INPUT", path, "undeclared param")));
        }
        let val = match pobj.get("value") {
            Some(Value::Object(m)) => m,
            _ => return Err(invalid("ParamValue must be an object")),
        };
        if val.is_empty() {
            return Ok(Some(ProtoErr::new("BAD_INPUT", path, "empty ParamValue")));
        }
        if val.len() != 1 {
            return Err(invalid("ParamValue must have exactly one kind branch"));
        }
        let Some((kind, v)) = val.iter().next() else {
            return Ok(Some(ProtoErr::new("BAD_INPUT", path, "empty ParamValue")));
        };
        if !matches!(kind.as_str(), "number" | "integer" | "boolean" | "string_value") {
            return Ok(Some(ProtoErr::new("BAD_INPUT", path, "unknown ParamValue kind")));
        }
        match name {
            "conf_threshold" | "iou_threshold" => {
                if kind != "number" || !v.is_number() {
                    return Ok(Some(ProtoErr::new("BAD_INPUT", path, "param type mismatch")));
                }
                let f = v.as_f64().unwrap_or(f64::NAN);
                if !f.is_finite() || !(0.0..=1.0).contains(&f) {
                    return Ok(Some(ProtoErr::new("BAD_INPUT", path, "number out of range")));
                }
            }
            "max_det" => {
                if kind != "integer" || json_u64(v).is_none_or(|n| n == 0) {
                    return Ok(Some(ProtoErr::new("BAD_INPUT", path, "integer must be positive")));
                }
            }
            "agnostic_nms" => {
                if kind != "boolean" || !v.is_boolean() {
                    return Ok(Some(ProtoErr::new("BAD_INPUT", path, "boolean expected")));
                }
            }
            _ => return Ok(Some(ProtoErr::new("BAD_INPUT", path, "undeclared param"))),
        }
        seen.insert(name.to_string());
    }
    Ok(None)
}

fn check_input_size(model: &ActiveModel, req: &Map<String, Value>) -> Result<Option<ProtoErr>, ExecError> {
    let Some(v) = req.get("input_size") else { return Ok(None) };
    if v.is_null() {
        return Ok(None);
    }
    let obj = match v.as_object() {
        Some(o) => o,
        None => return Err(invalid("input_size must be an object")),
    };
    let w = match obj.get("width").and_then(json_u64) {
        Some(n) if (1..=u32::MAX as u64).contains(&n) => n as u32,
        _ => return Ok(Some(ProtoErr::new("BAD_INPUT", "input_size.width", "invalid width"))),
    };
    let h = match obj.get("height").and_then(json_u64) {
        Some(n) if (1..=u32::MAX as u64).contains(&n) => n as u32,
        _ => return Ok(Some(ProtoErr::new("BAD_INPUT", "input_size.height", "invalid height"))),
    };
    match manifest::validate_input_size(&model.input, w, h) {
        Ok(_) => Ok(None),
        Err(e) => Ok(Some(proto_from_cerr(e))),
    }
}

struct FrameInfo {
    w: u64,
    h: u64,
    cf: ColorFormat,
    stride: u64,
}

fn check_frame(i: usize, frame_set: bool, frame: Option<&Value>) -> Result<Result<FrameInfo, ProtoErr>, ExecError> {
    let base = format!("items[{i}].frame");
    if !frame_set {
        return Ok(Err(ProtoErr::new("INPUT_MISMATCH", base, "missing frame")));
    }
    let obj = match frame {
        Some(Value::Object(o)) => o,
        Some(_) => return Err(invalid(format!("`{base}` must be an object"))),
        None => return Ok(Err(ProtoErr::new("INPUT_MISMATCH", base, "missing frame"))),
    };
    let w = match obj.get("width") {
        None => 0,
        Some(v) => match json_u64(v) {
            Some(n) => n,
            None => return Ok(Err(ProtoErr::new("INPUT_MISMATCH", format!("{base}.width"), "invalid width"))),
        },
    };
    if !(1..=65536).contains(&w) {
        return Ok(Err(ProtoErr::new("INPUT_MISMATCH", format!("{base}.width"), "width out of range")));
    }
    let h = match obj.get("height") {
        None => 0,
        Some(v) => match json_u64(v) {
            Some(n) => n,
            None => return Ok(Err(ProtoErr::new("INPUT_MISMATCH", format!("{base}.height"), "invalid height"))),
        },
    };
    if !(1..=65536).contains(&h) {
        return Ok(Err(ProtoErr::new("INPUT_MISMATCH", format!("{base}.height"), "height out of range")));
    }
    let cf = match obj.get("color_format").and_then(enum_color) {
        Some(c) => c,
        None => {
            return Ok(Err(ProtoErr::new("INPUT_MISMATCH", format!("{base}.color_format"), "invalid color_format")))
        }
    };
    let stride = match obj.get("stride") {
        None => 0,
        Some(v) => match json_u64(v) {
            Some(n) => n,
            None => return Ok(Err(ProtoErr::new("INPUT_MISMATCH", format!("{base}.stride"), "invalid stride"))),
        },
    };
    Ok(Ok(FrameInfo { w, h, cf, stride }))
}

fn check_layout(
    w: u64,
    h: u64,
    cf: ColorFormat,
    stride: u64,
    n: u64,
    path_len: String,
    path_stride: String,
) -> Option<ProtoErr> {
    let c = if cf == ColorFormat::Gray { 1u64 } else { 3u64 };
    let wc = w * c;
    if stride > 0 && stride < wc {
        return Some(ProtoErr::new("INPUT_MISMATCH", path_stride, "stride is smaller than row bytes"));
    }
    let s = if stride > 0 { stride } else { wc };
    let lower = (h - 1).checked_mul(s).and_then(|x| x.checked_add(wc));
    let upper = h.checked_mul(s);
    match (lower, upper) {
        (Some(lo), Some(hi)) if lo <= n && n <= hi => None,
        (Some(_), Some(_)) => Some(ProtoErr::new("INPUT_MISMATCH", path_len, "payload length mismatch")),
        _ => Some(ProtoErr::new("INPUT_MISMATCH", path_len, "layout overflow")),
    }
}

struct ShmSession {
    pool_name: String,
    slot_count: usize,
    slot_size: u64,
    expired: bool,
    committed: Vec<u64>,
    occupied: Vec<bool>,
}

struct ShmRef {
    item_idx: usize,
    session: String,
    slot_index: usize,
    seq: u64,
}

struct ValidationState {
    total: u64,
    inline: u64,
    decoded_sum: u64,
    seen_ident: BTreeSet<(String, String, u64)>,
    seen_phys: BTreeSet<(String, u64)>,
    shm_refs: Vec<ShmRef>,
}

fn validate_request(
    req: &Value,
    models: &BTreeMap<String, ModelInfo>,
    sessions: &mut BTreeMap<String, ShmSession>,
    local: bool,
) -> Result<ReqCheck, ExecError> {
    let req = match req.as_object() {
        Some(o) => o,
        None => return Err(invalid("request must be an object")),
    };
    let mid = match req.get("model_id") {
        None => "",
        Some(Value::String(s)) => s.as_str(),
        Some(_) => return Err(invalid("model_id must be a string")),
    };
    if mid.is_empty() || mid.len() > 256 {
        return Ok(ReqCheck::Fail(ProtoErr::new("BAD_INPUT", "model_id", "invalid model_id")));
    }
    let model = match models.get(mid) {
        Some(ModelInfo::Active(m)) => m,
        Some(ModelInfo::Error) => return Ok(ReqCheck::Fail(ProtoErr::new("MODEL_FAILED", "model_id", "model failed"))),
        None => return Ok(ReqCheck::Fail(ProtoErr::new("MODEL_NOT_LOADED", "model_id", "model not loaded"))),
    };
    if let Some(sha_v) = req.get("sha256") {
        if !sha_v.is_null() {
            let sha = match sha_v {
                Value::String(s) if is_lower_hex64(s) => s.as_str(),
                _ => return Ok(ReqCheck::Fail(ProtoErr::new("BAD_INPUT", "sha256", "invalid sha256"))),
            };
            if sha != model.sha256 {
                return Ok(ReqCheck::Fail(ProtoErr::new("SHA256_MISMATCH", "sha256", "sha256 mismatch")));
            }
        }
    }
    let items = match req.get("items") {
        Some(Value::Array(a)) if !a.is_empty() && a.len() <= MAX_ITEMS => a,
        _ => return Ok(ReqCheck::Fail(ProtoErr::new("BAD_INPUT", "items", "items must have 1..=64 entries"))),
    };
    if let Some(err) = check_params(req.get("params"), model.task)? {
        return Ok(ReqCheck::Fail(err));
    }
    if let Some(err) = check_input_size(model, req)? {
        return Ok(ReqCheck::Fail(err));
    }
    let request_id = match req.get("request_id") {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => {
            if s.len() > 256 {
                return Ok(ReqCheck::Fail(ProtoErr::new("BAD_INPUT", "request_id", "request_id too long")));
            }
            s.clone()
        }
        Some(_) => return Err(invalid("request_id must be a string")),
    };
    let target = model.target_color;
    let mut results: Vec<Value> = Vec::with_capacity(items.len());
    let mut state = ValidationState {
        total: 0,
        inline: 0,
        decoded_sum: 0,
        seen_ident: BTreeSet::new(),
        seen_phys: BTreeSet::new(),
        shm_refs: Vec::new(),
    };
    for (i, item) in items.iter().enumerate() {
        let item_obj = match item.as_object() {
            Some(o) => o,
            None => return Err(invalid(format!("items[{i}] must be an object"))),
        };
        let frame_set = item_obj.get("frame").is_some_and(|v| !v.is_null());
        let empty_payload = Map::new();
        let payload = match item_obj.get("payload") {
            None | Some(Value::Null) => &empty_payload,
            Some(Value::Object(m)) => m,
            Some(_) => return Err(invalid(format!("items[{i}].payload must be an object"))),
        };
        let branch = match (payload.len(), payload.keys().next()) {
            (0, _) => {
                return Ok(ReqCheck::Fail(ProtoErr::new(
                    "INPUT_MISMATCH",
                    format!("items[{i}].payload.storage"),
                    "payload storage is missing",
                )))
            }
            (1, Some(k)) => match k.as_str() {
                "shm" => "shm",
                "encoded" => "encoded",
                "pixels_hex" | "pixels_size" => "pixels",
                _ => {
                    return Ok(ReqCheck::Fail(ProtoErr::new(
                        "INPUT_MISMATCH",
                        format!("items[{i}].payload.storage"),
                        "unknown payload storage branch",
                    )))
                }
            },
            _ => return Err(invalid(format!("items[{i}].payload must have exactly one storage branch"))),
        };
        if branch == "encoded" {
            if frame_set {
                return Ok(ReqCheck::Fail(ProtoErr::new(
                    "INPUT_MISMATCH",
                    format!("items[{i}].frame"),
                    "encoded item must not set frame",
                )));
            }
            let empty_enc = Map::new();
            let enc = match payload.get("encoded") {
                None | Some(Value::Null) => &empty_enc,
                Some(Value::Object(m)) => m,
                Some(_) => return Err(invalid(format!("items[{i}].payload.encoded must be an object"))),
            };
            let data = bytes_field(enc, "data")?;
            let n = data.len();
            if n == 0 {
                return Ok(ReqCheck::Fail(ProtoErr::new(
                    "INPUT_MISMATCH",
                    format!("items[{i}].payload.encoded.data"),
                    "encoded data is empty",
                )));
            }
            let enc_fmt = match enc.get("format") {
                None | Some(Value::Null) => None,
                Some(v) => match enum_image(v) {
                    Some(f) => Some(f),
                    None => {
                        return Ok(ReqCheck::Fail(ProtoErr::new(
                            "INPUT_MISMATCH",
                            format!("items[{i}].payload.encoded.format"),
                            "invalid encoded format",
                        )))
                    }
                },
            };
            if n > MAX_ITEM {
                return Ok(ReqCheck::Fail(ProtoErr::new(
                    "PAYLOAD_TOO_LARGE",
                    format!("items[{i}].payload.encoded.data"),
                    "encoded data exceeds item payload limit",
                )));
            }
            let bytes = match data {
                BytesVal::Real(b) => b,
                BytesVal::Virtual(_) => {
                    return Ok(ReqCheck::Fail(ProtoErr::new(
                        "INPUT_MISMATCH",
                        format!("items[{i}].payload.encoded.data"),
                        "virtual encoded data cannot be decoded",
                    )))
                }
            };
            let detected = match imaging::detect_format(&bytes) {
                Some(f) => f,
                None => {
                    return Ok(ReqCheck::Fail(ProtoErr::new(
                        "INPUT_MISMATCH",
                        format!("items[{i}].payload.encoded.data"),
                        "unrecognized image data",
                    )))
                }
            };
            if let Some(fmt) = enc_fmt {
                if fmt != detected.as_str() {
                    return Ok(ReqCheck::Fail(ProtoErr::new(
                        "INPUT_MISMATCH",
                        format!("items[{i}].payload.encoded.format"),
                        "format does not match detected image",
                    )));
                }
            }
            let decoded = match imaging::decode_encoded(&bytes, Some(detected)) {
                Ok(d) => d,
                Err(e) => {
                    if matches!(e, imaging::ImgError::TooLarge(_)) {
                        return Ok(ReqCheck::Fail(ProtoErr::new(
                            "PAYLOAD_TOO_LARGE",
                            format!("items[{i}].payload.encoded"),
                            e.message().to_string(),
                        )));
                    }
                    return Ok(ReqCheck::Fail(ProtoErr::new(
                        "INPUT_MISMATCH",
                        format!("items[{i}].payload.encoded.data"),
                        e.message().to_string(),
                    )));
                }
            };
            if !(1..=65536).contains(&decoded.width) || !(1..=65536).contains(&decoded.height) {
                return Ok(ReqCheck::Fail(ProtoErr::new(
                    "INPUT_MISMATCH",
                    format!("items[{i}].payload.encoded.data"),
                    "decoded dimensions out of range",
                )));
            }
            let dec_bytes = decoded.width as u64 * decoded.height as u64 * decoded.color.channels() as u64;
            if dec_bytes > MAX_ITEM {
                return Ok(ReqCheck::Fail(ProtoErr::new(
                    "PAYLOAD_TOO_LARGE",
                    format!("items[{i}].payload.encoded"),
                    "decoded image exceeds item payload limit",
                )));
            }
            if matches!(decoded.color, ColorFormat::Rgb | ColorFormat::Bgr) && target == ColorFormat::Gray {
                return Ok(ReqCheck::Fail(ProtoErr::new(
                    "INPUT_MISMATCH",
                    format!("items[{i}].payload.encoded"),
                    "color reduction is not allowed",
                )));
            }
            state.total += n;
            state.inline += n;
            state.decoded_sum += dec_bytes;
            results.push(dim_json(decoded.width, decoded.height));
            continue;
        }
        let frame = match check_frame(i, frame_set, item_obj.get("frame"))? {
            Ok(f) => f,
            Err(e) => return Ok(ReqCheck::Fail(e)),
        };
        if branch == "pixels" {
            let data = bytes_field(payload, "pixels")?;
            let n = data.len();
            if n > MAX_ITEM {
                return Ok(ReqCheck::Fail(ProtoErr::new(
                    "PAYLOAD_TOO_LARGE",
                    format!("items[{i}].payload.pixels"),
                    "pixels exceed item payload limit",
                )));
            }
            if let Some(err) = check_layout(
                frame.w,
                frame.h,
                frame.cf,
                frame.stride,
                n,
                format!("items[{i}].payload.pixels"),
                format!("items[{i}].frame.stride"),
            ) {
                return Ok(ReqCheck::Fail(err));
            }
            if matches!(frame.cf, ColorFormat::Rgb | ColorFormat::Bgr) && target == ColorFormat::Gray {
                return Ok(ReqCheck::Fail(ProtoErr::new(
                    "INPUT_MISMATCH",
                    format!("items[{i}].frame.color_format"),
                    "color reduction is not allowed",
                )));
            }
            state.total += n;
            state.inline += n;
            results.push(dim_json(frame.w as u32, frame.h as u32));
            continue;
        }
        let slot = match payload.get("shm") {
            Some(Value::Object(m)) => m,
            _ => return Err(invalid(format!("items[{i}].payload.shm must be an object"))),
        };
        let ds = match slot.get("data_size") {
            None => 0,
            Some(v) => match json_u64(v) {
                Some(n) => n,
                None => {
                    return Ok(ReqCheck::Fail(ProtoErr::new(
                        "INPUT_MISMATCH",
                        format!("items[{i}].payload.shm.data_size"),
                        "invalid data_size",
                    )))
                }
            },
        };
        if ds > MAX_ITEM {
            return Ok(ReqCheck::Fail(ProtoErr::new(
                "PAYLOAD_TOO_LARGE",
                format!("items[{i}].payload.shm.data_size"),
                "shm data exceeds item payload limit",
            )));
        }
        if let Some(err) = check_layout(
            frame.w,
            frame.h,
            frame.cf,
            frame.stride,
            ds,
            format!("items[{i}].payload.shm.data_size"),
            format!("items[{i}].frame.stride"),
        ) {
            return Ok(ReqCheck::Fail(err));
        }
        if matches!(frame.cf, ColorFormat::Rgb | ColorFormat::Bgr) && target == ColorFormat::Gray {
            return Ok(ReqCheck::Fail(ProtoErr::new(
                "INPUT_MISMATCH",
                format!("items[{i}].frame.color_format"),
                "color reduction is not allowed",
            )));
        }
        if !local {
            return Ok(ReqCheck::Fail(ProtoErr::new(
                "INPUT_MISMATCH",
                format!("items[{i}].payload.shm"),
                "remote shm is not allowed",
            )));
        }
        let sid = match slot.get("session_id") {
            Some(Value::String(s)) => s.clone(),
            _ => String::new(),
        };
        let Some(sess) = sessions.get(&sid) else {
            return Ok(ReqCheck::Fail(ProtoErr::new(
                "INPUT_MISMATCH",
                format!("items[{i}].payload.shm.session_id"),
                "unknown shm session",
            )));
        };
        if sess.expired {
            return Ok(ReqCheck::Fail(ProtoErr::new(
                "INPUT_MISMATCH",
                format!("items[{i}].payload.shm.session_id"),
                "expired shm session",
            )));
        }
        let pname = match slot.get("pool_name") {
            Some(Value::String(s)) => s.as_str(),
            _ => "",
        };
        if pname != sess.pool_name {
            return Ok(ReqCheck::Fail(ProtoErr::new(
                "INPUT_MISMATCH",
                format!("items[{i}].payload.shm.pool_name"),
                "pool_name mismatch",
            )));
        }
        let sidx = match slot.get("slot_index") {
            None => 0,
            Some(v) => match json_u64(v) {
                Some(n) => n,
                None => {
                    return Ok(ReqCheck::Fail(ProtoErr::new(
                        "INPUT_MISMATCH",
                        format!("items[{i}].payload.shm.slot_index"),
                        "invalid slot_index",
                    )))
                }
            },
        };
        if sidx >= sess.slot_count as u64 {
            return Ok(ReqCheck::Fail(ProtoErr::new(
                "INPUT_MISMATCH",
                format!("items[{i}].payload.shm.slot_index"),
                "slot_index out of range",
            )));
        }
        if ds > sess.slot_size {
            return Ok(ReqCheck::Fail(ProtoErr::new(
                "INPUT_MISMATCH",
                format!("items[{i}].payload.shm.data_size"),
                "data_size exceeds slot_size",
            )));
        }
        let ident = (sid.clone(), pname.to_string(), sidx);
        let phys = (pname.to_string(), sidx);
        if state.seen_ident.contains(&ident) || state.seen_phys.contains(&phys) {
            return Ok(ReqCheck::Fail(ProtoErr::new(
                "INPUT_MISMATCH",
                format!("items[{i}].payload.shm"),
                "duplicate shm slot reference",
            )));
        }
        state.seen_ident.insert(ident);
        state.seen_phys.insert(phys);
        let seq = match slot.get("seq") {
            None => 0,
            Some(v) => match json_u64(v) {
                Some(n) => n,
                None => {
                    return Ok(ReqCheck::Fail(ProtoErr::new(
                        "INPUT_MISMATCH",
                        format!("items[{i}].payload.shm.seq"),
                        "invalid seq",
                    )))
                }
            },
        };
        state.shm_refs.push(ShmRef { item_idx: i, session: sid, slot_index: sidx as usize, seq });
        state.total += ds;
        results.push(dim_json(frame.w as u32, frame.h as u32));
    }
    if state.total > MAX_TOTAL || state.inline > MAX_INLINE || state.decoded_sum > MAX_TOTAL {
        return Ok(ReqCheck::Fail(ProtoErr::new("PAYLOAD_TOO_LARGE", "items", "request payload exceeds limits")));
    }
    for r in &state.shm_refs {
        let Some(sess) = sessions.get(&r.session) else { continue };
        if r.seq <= sess.committed[r.slot_index] {
            return Ok(ReqCheck::Fail(ProtoErr::new(
                "INPUT_MISMATCH",
                format!("items[{}].payload.shm.seq", r.item_idx),
                "seq must be monotonic",
            )));
        }
        if sess.occupied[r.slot_index] {
            return Ok(ReqCheck::Fail(ProtoErr::new(
                "ENGINE_UNAVAILABLE",
                format!("items[{}].payload.shm", r.item_idx),
                "shm slot is occupied",
            )));
        }
    }
    for r in &state.shm_refs {
        if let Some(sess) = sessions.get_mut(&r.session) {
            sess.committed[r.slot_index] = r.seq;
        }
    }
    Ok(ReqCheck::Ok { request_id, results })
}

// ---------------- infer ----------------

fn run_infer(obj: &Map<String, Value>) -> Result<Value, ExecError> {
    let caps = parse_engine_capabilities(obj.get("engine_capabilities"))?;
    let models = parse_models(obj.get("models"), caps.as_ref())?;
    let req = match obj.get("request") {
        Some(v) if v.is_object() => v,
        _ => return Err(invalid("request must be an object")),
    };
    let mut no_sessions = BTreeMap::new();
    match validate_request(req, &models, &mut no_sessions, true)? {
        ReqCheck::Fail(e) => Err(e.into_exec()),
        ReqCheck::Ok { request_id, results } => Ok(json!({"request_id": request_id, "results": results})),
    }
}

// ---------------- load_model / inspect_model ----------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum BranchKind {
    Path,
    PackageChunk,
}

fn source_branch(v: Option<&Value>) -> Result<Option<(BranchKind, Value)>, ExecError> {
    let Some(v) = v else { return Ok(None) };
    if v.is_null() {
        return Ok(None);
    }
    let obj = match v.as_object() {
        Some(o) => o,
        None => return Err(invalid("source must be an object")),
    };
    if obj.is_empty() {
        return Ok(None);
    }
    if obj.len() != 1 {
        return Err(invalid("source must have exactly one branch"));
    }
    let Some((k, val)) = obj.iter().next() else { return Ok(None) };
    match k.as_str() {
        "path" => Ok(Some((BranchKind::Path, val.clone()))),
        "package_chunk" => Ok(Some((BranchKind::PackageChunk, val.clone()))),
        _ => Ok(None),
    }
}

enum StreamOut {
    Load { model_id: String, active: ActiveModel },
    Inspect { family: String, task_type: String, profile_version: String },
}

fn validate_stream(
    messages: &Value,
    fs: &Value,
    models: &BTreeMap<String, ModelInfo>,
    op: &str,
    caps: Option<&EngineCapabilities>,
) -> Result<Result<StreamOut, ProtoErr>, ExecError> {
    let msgs = match messages.as_array() {
        Some(a) => a,
        None => return Err(invalid("messages must be an array")),
    };
    if msgs.is_empty() {
        return Ok(Err(ProtoErr::new("BAD_INPUT", "source", "empty stream")));
    }
    let first = match msgs[0].as_object() {
        Some(o) => o,
        None => return Err(invalid("messages[0] must be an object")),
    };
    let mid = if op == "load_model" {
        let m = match first.get("model_id") {
            None => "",
            Some(Value::String(s)) => s.as_str(),
            Some(_) => return Err(invalid("model_id must be a string")),
        };
        if m.is_empty() || m.len() > 256 {
            return Ok(Err(ProtoErr::new("BAD_INPUT", "model_id", "invalid model_id")));
        }
        Some(m.to_string())
    } else {
        None
    };
    let kind0 = match source_branch(first.get("source"))? {
        Some((k, _)) => k,
        None => return Ok(Err(ProtoErr::new("BAD_INPUT", "source", "source is unset"))),
    };
    if op == "load_model" {
        if let Some(mid) = &mid {
            if matches!(models.get(mid), Some(ModelInfo::Error)) {
                return Ok(Err(ProtoErr::new("MODEL_FAILED", "model_id", "model is in error state")));
            }
        }
    }
    let mut chunk_parts: Vec<Vec<u8>> = Vec::new();
    let mut path_count = 0usize;
    let mut path_value: Option<String> = None;
    for msg_v in msgs {
        let msg = match msg_v.as_object() {
            Some(o) => o,
            None => return Err(invalid("messages item must be an object")),
        };
        if op == "load_model" {
            let m = match msg.get("model_id") {
                None => "",
                Some(Value::String(s)) => s.as_str(),
                Some(_) => return Err(invalid("model_id must be a string")),
            };
            if m.is_empty() || m.len() > 256 || Some(m) != mid.as_deref() {
                return Ok(Err(ProtoErr::new("BAD_INPUT", "model_id", "inconsistent model_id")));
            }
        }
        match (source_branch(msg.get("source"))?, kind0) {
            (Some((BranchKind::Path, val)), BranchKind::Path) => {
                path_count += 1;
                if path_count > 1 {
                    return Ok(Err(ProtoErr::new("BAD_INPUT", "source.path", "multiple path messages")));
                }
                let s = match val {
                    Value::String(s) => s,
                    _ => return Err(invalid("source.path must be a string")),
                };
                if s.is_empty() {
                    return Ok(Err(ProtoErr::new("BAD_INPUT", "source.path", "empty source.path")));
                }
                path_value = Some(s);
            }
            (Some((BranchKind::PackageChunk, val)), BranchKind::PackageChunk) => {
                let empty = Map::new();
                let chunk_obj = match &val {
                    Value::Null => &empty,
                    Value::Object(m) => m,
                    _ => return Err(invalid("source.package_chunk must be an object")),
                };
                let data = bytes_field(chunk_obj, "data")?;
                let n = data.len();
                if n == 0 || n > MAX_CHUNK {
                    return Ok(Err(ProtoErr::new("BAD_INPUT", "source.package_chunk", "invalid chunk size")));
                }
                let bytes = match data {
                    BytesVal::Real(b) => b,
                    BytesVal::Virtual(n) => vec![0u8; n as usize],
                };
                chunk_parts.push(bytes);
            }
            _ => return Ok(Err(ProtoErr::new("BAD_INPUT", "source", "missing or mixed source branch"))),
        }
    }
    let pkg = match kind0 {
        BranchKind::Path => {
            let pv = path_value.unwrap_or_default();
            let val = fs.as_object().and_then(|m| m.get(&pv));
            let val = match val {
                Some(v) if !v.is_null() => v,
                _ => return Ok(Err(ProtoErr::new("PACKAGE_INVALID", "source.path", "cannot read source.path"))),
            };
            let h = match val {
                Value::String(s) => s,
                _ => return Err(invalid("fs value must be a hex string or null")),
            };
            hex::decode(h).map_err(|_| invalid("fs value is not valid hex"))?
        }
        BranchKind::PackageChunk => {
            let mut buf = Vec::new();
            for part in chunk_parts {
                buf.extend_from_slice(&part);
            }
            buf
        }
    };
    match op {
        "load_model" => match vlenym::load_package_with_caps(pkg, caps) {
            Err(e) => Ok(Err(proto_from_cerr(e))),
            Ok(p) => {
                let active = active_from_manifest(p);
                Ok(Ok(StreamOut::Load { model_id: mid.unwrap_or_default(), active }))
            }
        },
        "inspect_model" => match vlenym::inspect_package_with_caps(pkg, caps) {
            Err(e) => Ok(Err(proto_from_cerr(e))),
            Ok(p) => Ok(Ok(StreamOut::Inspect {
                family: p.family,
                task_type: task_enum_name(p.task).to_string(),
                profile_version: p.profile_version,
            })),
        },
        _ => Err(invalid(format!("unknown stream op `{op}`"))),
    }
}

fn param_response_obj(v: &ParamValue) -> Value {
    match v {
        ParamValue::Number(n) => json!({"number": n}),
        ParamValue::Integer(i) => json!({"integer": i}),
        ParamValue::Bool(b) => json!({"boolean": b}),
        ParamValue::String(s) => json!({"string_value": s}),
    }
}

fn run_load_model(obj: &Map<String, Value>) -> Result<Value, ExecError> {
    let caps = parse_engine_capabilities(obj.get("engine_capabilities"))?;
    let models = parse_models(obj.get("models"), caps.as_ref())?;
    let Some(messages) = obj.get("messages") else {
        return Err(invalid("missing `messages`"));
    };
    let fs = obj.get("fs").unwrap_or(&Value::Null);
    let out = match validate_stream(messages, fs, &models, "load_model", caps.as_ref())? {
        Ok(v) => v,
        Err(e) => return Err(e.into_exec()),
    };
    let StreamOut::Load { model_id, active } = out else {
        return Err(invalid("unexpected stream result"));
    };
    if let Some(existing) = models.get(&model_id) {
        match existing {
            ModelInfo::Active(ex) => {
                if ex.sha256 != active.sha256 || !dlengine::engine::json_values_equal(&ex.sem, &active.sem) {
                    return Err(ProtoErr::new(
                        "MODEL_ID_CONFLICT",
                        "model_id",
                        "model_id already registered with different content",
                    )
                    .into_exec());
                }
            }
            ModelInfo::Error => {
                return Err(ProtoErr::new("MODEL_FAILED", "model_id", "model is in error state").into_exec())
            }
        }
    }
    let mut params = Map::new();
    for (k, v) in &active.params {
        params.insert(k.clone(), param_response_obj(v));
    }
    Ok(json!({
        "model_id": model_id,
        "sha256": active.sha256,
        "family": active.family,
        "task_type": task_enum_name(active.task),
        "profile_version": active.profile_version,
        "params": Value::Object(params),
    }))
}

fn run_inspect_model(obj: &Map<String, Value>) -> Result<Value, ExecError> {
    let caps = parse_engine_capabilities(obj.get("engine_capabilities"))?;
    let Some(messages) = obj.get("messages") else {
        return Err(invalid("missing `messages`"));
    };
    let fs = obj.get("fs").unwrap_or(&Value::Null);
    let models = BTreeMap::new();
    let out = match validate_stream(messages, fs, &models, "inspect_model", caps.as_ref())? {
        Ok(v) => v,
        Err(e) => return Err(e.into_exec()),
    };
    let StreamOut::Inspect { family, task_type, profile_version } = out else {
        return Err(invalid("unexpected stream result"));
    };
    Ok(json!({
        "family": family,
        "task_type": task_type,
        "profile_version": profile_version,
    }))
}

// ---------------- infer_stream ----------------

fn run_infer_stream(obj: &Map<String, Value>) -> Result<Value, ExecError> {
    let caps = parse_engine_capabilities(obj.get("engine_capabilities"))?;
    let mut models = parse_models(obj.get("models"), caps.as_ref())?;
    let events = match obj.get("events") {
        Some(Value::Array(a)) => a,
        _ => return Err(invalid("events must be an array")),
    };
    let mut inflight: BTreeMap<String, ReqCheck> = BTreeMap::new();
    let mut responses: Vec<Value> = Vec::new();
    for ev in events {
        let ev_obj = match ev.as_object() {
            Some(o) if o.len() == 1 => o,
            _ => return Err(invalid("event must have exactly one key")),
        };
        let Some((key, val)) = ev_obj.iter().next() else {
            return Err(invalid("event must have exactly one key"));
        };
        match key.as_str() {
            "unload" | "load" => apply_model_event(&mut models, key.as_str(), val, caps.as_ref())?,
            "send" => {
                let req = match val.as_object() {
                    Some(o) => o,
                    None => return Err(invalid("send must be an InferRequest object")),
                };
                let raw_opt: Option<String> = match req.get("request_id") {
                    None | Some(Value::Null) => None,
                    Some(Value::String(s)) => Some(s.clone()),
                    Some(_) => return Err(invalid("request_id must be a string")),
                };
                let echo = raw_opt.clone().unwrap_or_default();
                let bad = match &raw_opt {
                    None => true,
                    Some(s) => s.is_empty() || s.len() > 256 || inflight.contains_key(s),
                };
                if bad {
                    responses.push(json!({
                        "request_id": echo,
                        "type": "error",
                        "error": {
                            "code": "BAD_INPUT",
                            "field_path": "request_id",
                            "request_id": echo,
                        },
                    }));
                    continue;
                }
                let raw = raw_opt.unwrap_or_default();
                let mut no_sessions = BTreeMap::new();
                let check = validate_request(val, &models, &mut no_sessions, true)?;
                inflight.insert(raw, check);
            }
            "complete" => {
                let rid = match val.as_str() {
                    Some(s) => s,
                    None => return Err(invalid("complete requires a request_id string")),
                };
                let Some(check) = inflight.remove(rid) else {
                    return Err(invalid(format!("complete references non-inflight request_id {rid}")));
                };
                match check {
                    ReqCheck::Fail(e) => {
                        responses.push(json!({
                            "request_id": rid,
                            "type": "error",
                            "error": {
                                "code": e.code,
                                "field_path": e.field_path,
                                "request_id": rid,
                            },
                        }));
                    }
                    ReqCheck::Ok { results, .. } => {
                        responses.push(json!({
                            "request_id": rid,
                            "type": "success",
                            "results": results,
                        }));
                    }
                }
            }
            _ => return Err(invalid("unknown infer_stream event")),
        }
    }
    if !inflight.is_empty() {
        return Err(invalid("script ended with inflight frames"));
    }
    Ok(json!({"responses": responses, "close_status": "OK"}))
}

// ---------------- collection ----------------

enum CollOutcome {
    Success(Vec<Value>),
    Error { code: String, field_path: String },
}

struct CollEntry {
    request_id: String,
    request: Value,
    models: BTreeMap<String, ModelInfo>,
    terminal: bool,
    outcome: Option<CollOutcome>,
}

struct ActiveCollect {
    event: usize,
    expected_count: u64,
}

struct Collection {
    sealed: bool,
    sealed_expected: Option<u64>,
    consumed: bool,
    accepted: Vec<CollEntry>,
    by_id: BTreeMap<String, usize>,
    active_collect: Option<ActiveCollect>,
}

fn new_collection() -> Collection {
    Collection {
        sealed: false,
        sealed_expected: None,
        consumed: false,
        accepted: Vec::new(),
        by_id: BTreeMap::new(),
        active_collect: None,
    }
}

fn maybe_complete(coll: &mut Collection, logs: &mut Vec<Value>) {
    let (event, exp) = match coll.active_collect.as_ref() {
        Some(ac) => (ac.event, ac.expected_count),
        None => return,
    };
    if !coll.sealed {
        return;
    }
    if coll.accepted.len() as u64 != exp || !coll.accepted.iter().all(|e| e.terminal) {
        return;
    }
    let mut responses = Vec::with_capacity(coll.accepted.len());
    for ent in &coll.accepted {
        match ent.outcome.as_ref() {
            Some(CollOutcome::Success(results)) => {
                responses.push(json!({
                    "request_id": ent.request_id,
                    "type": "success",
                    "results": results,
                }));
            }
            Some(CollOutcome::Error { code, field_path }) => {
                responses.push(json!({
                    "request_id": ent.request_id,
                    "type": "error",
                    "error": {"code": code, "field_path": field_path},
                }));
            }
            None => return,
        }
    }
    logs.push(json!({
        "event": event,
        "type": "collect",
        "responses": responses,
        "close_status": "OK",
    }));
    coll.consumed = true;
    coll.active_collect = None;
}

fn run_collection(obj: &Map<String, Value>) -> Result<Value, ExecError> {
    let caps = parse_engine_capabilities(obj.get("engine_capabilities"))?;
    let mut models = parse_models(obj.get("models"), caps.as_ref())?;
    let events = match obj.get("events") {
        Some(Value::Array(a)) => a,
        _ => return Err(invalid("events must be an array")),
    };
    let mut colls: BTreeMap<String, Collection> = BTreeMap::new();
    let mut logs: Vec<Value> = Vec::new();
    for (i, ev) in events.iter().enumerate() {
        let ev_obj = match ev.as_object() {
            Some(o) if o.len() == 1 => o,
            _ => return Err(invalid("event must have exactly one key")),
        };
        let Some((key, val)) = ev_obj.iter().next() else {
            return Err(invalid("event must have exactly one key"));
        };
        match key.as_str() {
            "unload" | "load" => apply_model_event(&mut models, key.as_str(), val, caps.as_ref())?,
            "restart" => {
                if colls.values().any(|c| c.active_collect.is_some()) {
                    return Err(invalid("restart script does not model an in-flight Collect transport error"));
                }
                restart_models(&mut models, val, caps.as_ref())?;
                colls.clear();
            }
            "submit" => {
                let obj = match val.as_object() {
                    Some(o) => o,
                    None => return Err(invalid("submit must be an object")),
                };
                let req_val = match obj.get("request") {
                    None | Some(Value::Null) => {
                        logs.push(json!({
                            "event": i,
                            "type": "error",
                            "code": "BAD_INPUT",
                            "field_path": "request",
                        }));
                        continue;
                    }
                    Some(v) => v,
                };
                if !req_val.is_object() {
                    return Err(invalid("submit.request must be an object"));
                }
                let cid = match obj.get("collection_id") {
                    None => "",
                    Some(Value::String(s)) => s.as_str(),
                    Some(_) => return Err(invalid("collection_id must be a string")),
                };
                if cid.is_empty() || cid.len() > 256 {
                    logs.push(json!({
                        "event": i,
                        "type": "error",
                        "code": "BAD_INPUT",
                        "field_path": "collection_id",
                    }));
                    continue;
                }
                let rid = match req_val.get("request_id") {
                    Some(Value::String(s)) if !s.is_empty() => s.as_str(),
                    _ => return Err(invalid("collection op requires explicit non-empty request.request_id")),
                };
                if rid.len() > 256 {
                    logs.push(json!({
                        "event": i,
                        "type": "error",
                        "code": "BAD_INPUT",
                        "field_path": "request.request_id",
                    }));
                    continue;
                }
                let coll = colls.entry(cid.to_string()).or_insert_with(new_collection);
                if coll.by_id.contains_key(rid) {
                    logs.push(json!({
                        "event": i,
                        "type": "submit",
                        "collection_id": cid,
                        "request_id": rid,
                    }));
                    continue;
                }
                if coll.sealed || coll.consumed {
                    logs.push(json!({
                        "event": i,
                        "type": "error",
                        "code": "COLLECTION_CONFLICT",
                        "field_path": "collection_id",
                    }));
                    continue;
                }
                let idx = coll.accepted.len();
                coll.accepted.push(CollEntry {
                    request_id: rid.to_string(),
                    request: req_val.clone(),
                    models: models.clone(),
                    terminal: false,
                    outcome: None,
                });
                coll.by_id.insert(rid.to_string(), idx);
                logs.push(json!({
                    "event": i,
                    "type": "submit",
                    "collection_id": cid,
                    "request_id": rid,
                }));
                if let Some(exp) = coll.active_collect.as_ref().map(|a| a.expected_count) {
                    if coll.accepted.len() as u64 == exp {
                        coll.sealed = true;
                        coll.sealed_expected = Some(exp);
                    }
                }
                maybe_complete(coll, &mut logs);
            }
            "finish" => {
                let obj = match val.as_object() {
                    Some(o) => o,
                    None => return Err(invalid("finish must be an object")),
                };
                let cid = match obj.get("collection_id") {
                    Some(Value::String(s)) => s,
                    _ => return Err(invalid("finish references a missing collection")),
                };
                let rid = match obj.get("request_id") {
                    Some(Value::String(s)) => s,
                    _ => return Err(invalid("finish references a missing collection")),
                };
                let Some(coll) = colls.get_mut(cid) else {
                    return Err(invalid("finish references a missing collection"));
                };
                let Some(idx) = coll.by_id.get(rid).copied() else {
                    return Err(invalid("finish references an unaccepted request_id"));
                };
                if coll.accepted[idx].terminal {
                    return Err(invalid("finish references an already terminal request_id"));
                }
                let request = coll.accepted[idx].request.clone();
                let snapshot = coll.accepted[idx].models.clone();
                let mut no_sessions = BTreeMap::new();
                let check = validate_request(&request, &snapshot, &mut no_sessions, true)?;
                let outcome = match check {
                    ReqCheck::Fail(e) => CollOutcome::Error { code: e.code.to_string(), field_path: e.field_path },
                    ReqCheck::Ok { results, .. } => CollOutcome::Success(results),
                };
                let ent = &mut coll.accepted[idx];
                ent.outcome = Some(outcome);
                ent.terminal = true;
                maybe_complete(coll, &mut logs);
            }
            "collect" => {
                let obj = match val.as_object() {
                    Some(o) => o,
                    None => return Err(invalid("collect must be an object")),
                };
                let cid = match obj.get("collection_id") {
                    None => "",
                    Some(Value::String(s)) => s.as_str(),
                    Some(_) => return Err(invalid("collection_id must be a string")),
                };
                if cid.is_empty() || cid.len() > 256 {
                    logs.push(json!({
                        "event": i,
                        "type": "error",
                        "code": "BAD_INPUT",
                        "field_path": "collection_id",
                    }));
                    continue;
                }
                let ec = match obj.get("expected_count").and_then(json_u64) {
                    Some(n) if n >= 1 => n,
                    _ => {
                        logs.push(json!({
                            "event": i,
                            "type": "error",
                            "code": "BAD_INPUT",
                            "field_path": "expected_count",
                        }));
                        continue;
                    }
                };
                let Some(coll) = colls.get_mut(cid) else {
                    logs.push(json!({
                        "event": i,
                        "type": "error",
                        "code": "COLLECTION_NOT_FOUND",
                        "field_path": "collection_id",
                    }));
                    continue;
                };
                if coll.consumed || coll.active_collect.is_some() {
                    logs.push(json!({
                        "event": i,
                        "type": "error",
                        "code": "COLLECTION_CONFLICT",
                        "field_path": "collection_id",
                    }));
                    continue;
                }
                if coll.sealed {
                    if coll.sealed_expected != Some(ec) {
                        logs.push(json!({
                            "event": i,
                            "type": "error",
                            "code": "BAD_INPUT",
                            "field_path": "expected_count",
                        }));
                        continue;
                    }
                    coll.active_collect = Some(ActiveCollect { event: i, expected_count: ec });
                    maybe_complete(coll, &mut logs);
                    continue;
                }
                let acc = coll.accepted.len() as u64;
                if acc > ec {
                    logs.push(json!({
                        "event": i,
                        "type": "error",
                        "code": "BAD_INPUT",
                        "field_path": "expected_count",
                    }));
                    continue;
                }
                coll.active_collect = Some(ActiveCollect { event: i, expected_count: ec });
                if acc == ec {
                    coll.sealed = true;
                    coll.sealed_expected = Some(ec);
                    maybe_complete(coll, &mut logs);
                }
            }
            "cancel_collect" => {
                let cid = match val.as_str() {
                    Some(s) => s,
                    None => return Err(invalid("cancel_collect must be a collection_id")),
                };
                let Some(coll) = colls.get_mut(cid) else {
                    return Err(invalid("cancel_collect needs an active Collect"));
                };
                if coll.active_collect.is_none() {
                    return Err(invalid("cancel_collect needs an active Collect"));
                }
                coll.active_collect = None;
            }
            "clear_collection" => {
                let cid = match val.as_str() {
                    Some(s) => s,
                    None => return Err(invalid("clear_collection must be a collection_id")),
                };
                let Some(coll) = colls.get(cid) else {
                    return Err(invalid("clear_collection needs an existing collection"));
                };
                if coll.active_collect.is_some() || coll.accepted.iter().any(|e| !e.terminal) {
                    return Err(invalid(
                        "collection cannot be cleared with an active Collect or non-terminal requests",
                    ));
                }
                colls.remove(cid);
            }
            _ => return Err(invalid("unknown collection event")),
        }
    }
    for coll in colls.values() {
        if coll.active_collect.is_some() {
            return Err(invalid("script ended with an active Collect"));
        }
        if coll.accepted.iter().any(|e| !e.terminal) {
            return Err(invalid("script ended with non-terminal accepted requests"));
        }
    }
    Ok(json!({"logs": logs}))
}

// ---------------- shm ----------------

fn run_shm(obj: &Map<String, Value>) -> Result<Value, ExecError> {
    let caps = parse_engine_capabilities(obj.get("engine_capabilities"))?;
    let mut models = parse_models(obj.get("models"), caps.as_ref())?;
    let events = match obj.get("events") {
        Some(Value::Array(a)) => a,
        _ => return Err(invalid("events must be an array")),
    };
    let mut sessions: BTreeMap<String, ShmSession> = BTreeMap::new();
    let mut retired_pools: BTreeSet<String> = BTreeSet::new();
    let mut logs: Vec<Value> = Vec::new();
    for (i, ev) in events.iter().enumerate() {
        let ev_obj = match ev.as_object() {
            Some(o) if o.len() == 1 => o,
            _ => return Err(invalid("event must have exactly one key")),
        };
        let Some((key, val)) = ev_obj.iter().next() else {
            return Err(invalid("event must have exactly one key"));
        };
        match key.as_str() {
            "restart" => {
                restart_models(&mut models, val, caps.as_ref())?;
                for sess in sessions.values_mut() {
                    sess.expired = true;
                }
            }
            "no_terminal" => {
                let aliases = match val.as_array() {
                    Some(a) if !a.is_empty() => a,
                    _ => return Err(invalid("no_terminal must list registered sessions")),
                };
                for a in aliases {
                    let Some(alias) = a.as_str() else {
                        return Err(invalid("no_terminal must list registered sessions"));
                    };
                    let Some(sess) = sessions.get(alias) else {
                        return Err(invalid("no_terminal must list registered sessions"));
                    };
                    retired_pools.insert(sess.pool_name.clone());
                }
            }
            "can_allocate" => {
                let Some(alias) = val.as_str() else {
                    return Err(invalid("can_allocate requires an active session"));
                };
                let Some(sess) = sessions.get(alias) else {
                    return Err(invalid("can_allocate requires an active session"));
                };
                if sess.expired {
                    return Err(invalid("can_allocate requires an active session"));
                }
                logs.push(json!({
                    "event": i,
                    "type": "can_allocate",
                    "allowed": !retired_pools.contains(&sess.pool_name),
                }));
            }
            "register" => {
                let reg = match val.as_object() {
                    Some(o) => o,
                    None => return Err(invalid("register must be an object")),
                };
                let pname_raw = match reg.get("pool_name") {
                    None => Some(""),
                    Some(Value::String(s)) => Some(s.as_str()),
                    Some(_) => None,
                };
                let pname_ok = matches!(pname_raw, Some(s) if !s.is_empty() && s.len() <= 256);
                let sc = reg.get("slot_count").and_then(json_u64);
                let ss = reg.get("slot_size").and_then(json_u64);
                let mut err: Option<(&'static str, &'static str)> = None;
                if !pname_ok {
                    err = Some(("BAD_INPUT", "pool_name"));
                } else if !matches!(sc, Some(n) if n >= 1) {
                    err = Some(("BAD_INPUT", "slot_count"));
                } else if !matches!(ss, Some(n) if n >= 1) {
                    err = Some(("BAD_INPUT", "slot_size"));
                } else if let (Some(a), Some(b)) = (sc, ss) {
                    if (a as u128) * (b as u128) > u64::MAX as u128 {
                        err = Some(("BAD_INPUT", "slot_count"));
                    }
                }
                if err.is_none() {
                    let conn_ok = match reg.get("connection") {
                        None => true,
                        Some(Value::String(s)) => s == "local",
                        Some(_) => false,
                    };
                    if !conn_ok {
                        err = Some(("BAD_INPUT", "connection"));
                    } else {
                        let mf = match reg.get("mapping_failed") {
                            None | Some(Value::Null) => Some(false),
                            Some(Value::Bool(b)) => Some(*b),
                            Some(_) => None,
                        };
                        let Some(mapping_failed) = mf else {
                            return Err(invalid("mapping_failed must be a boolean"));
                        };
                        let (a, b) = match (sc, ss) {
                            (Some(a), Some(b)) => (a, b),
                            _ => (0, 0),
                        };
                        let product = (a as u128 * b as u128) as u64;
                        let (exists_false, openable_false, osize) = match reg.get("object") {
                            None | Some(Value::Null) => (false, false, Some(product)),
                            Some(Value::Object(o)) => {
                                let exists_false = matches!(o.get("exists"), Some(Value::Bool(false)));
                                let openable_false = matches!(o.get("openable"), Some(Value::Bool(false)));
                                let osize = match o.get("size") {
                                    None => Some(product),
                                    Some(v) => json_u64(v),
                                };
                                (exists_false, openable_false, osize)
                            }
                            Some(_) => return Err(invalid("object must be an object")),
                        };
                        let object_ok = !exists_false && !openable_false && matches!(osize, Some(n) if n >= product);
                        if !object_ok {
                            err = Some(("BAD_INPUT", "pool_name"));
                        } else if mapping_failed {
                            err = Some(("ENGINE_UNAVAILABLE", "pool_name"));
                        }
                    }
                }
                if let Some((code, field_path)) = err {
                    logs.push(json!({
                        "event": i,
                        "type": "error",
                        "code": code,
                        "field_path": field_path,
                    }));
                    continue;
                }
                let alias = match reg.get("session") {
                    Some(Value::String(s)) if !s.is_empty() && !sessions.contains_key(s) => s.clone(),
                    _ => return Err(invalid("successful register needs a new non-empty session alias")),
                };
                let sc = sc.unwrap_or(0);
                let n = usize::try_from(sc).map_err(|_| invalid("slot_count is too large"))?;
                let sess = ShmSession {
                    pool_name: pname_raw.unwrap_or_default().to_string(),
                    slot_count: n,
                    slot_size: ss.unwrap_or(0),
                    expired: false,
                    committed: vec![0; n],
                    occupied: vec![false; n],
                };
                sessions.insert(alias.clone(), sess);
                logs.push(json!({"event": i, "type": "register_ok", "session": alias}));
            }
            "expire_session" => {
                let alias = match val.as_str() {
                    Some(s) => s,
                    None => return Err(invalid("expire_session references a missing session")),
                };
                let Some(sess) = sessions.get_mut(alias) else {
                    return Err(invalid("expire_session references a missing session"));
                };
                sess.expired = true;
            }
            "hold" | "release" => {
                let hold = key.as_str() == "hold";
                let obj = match val.as_object() {
                    Some(o) => o,
                    None => return Err(invalid("hold/release must be an object")),
                };
                let alias = match obj.get("session") {
                    Some(Value::String(s)) => s.as_str(),
                    _ => return Err(invalid("hold/release references a missing session")),
                };
                let Some(sess) = sessions.get_mut(alias) else {
                    return Err(invalid("hold/release references a missing session"));
                };
                let idx = match obj.get("slot_index").and_then(json_u64) {
                    Some(n) if n < sess.slot_count as u64 => n as usize,
                    _ => return Err(invalid("hold/release references an out-of-range slot")),
                };
                sess.occupied[idx] = hold;
            }
            "infer" => {
                let obj = match val.as_object() {
                    Some(o) => o,
                    None => return Err(invalid("infer must be an object")),
                };
                let req = match obj.get("request") {
                    Some(v) if v.is_object() => v,
                    _ => return Err(invalid("infer.request must be an object")),
                };
                let local = match obj.get("local") {
                    None => true,
                    Some(Value::Bool(b)) => *b,
                    Some(_) => return Err(invalid("local must be a boolean")),
                };
                match validate_request(req, &models, &mut sessions, local)? {
                    ReqCheck::Fail(e) => {
                        logs.push(json!({
                            "event": i,
                            "type": "error",
                            "code": e.code,
                            "field_path": e.field_path,
                        }));
                    }
                    ReqCheck::Ok { request_id, results } => {
                        logs.push(json!({
                            "event": i,
                            "type": "infer_ok",
                            "request_id": request_id,
                            "results": results,
                        }));
                    }
                }
            }
            _ => return Err(invalid("unknown shm event")),
        }
    }
    Ok(json!({"logs": logs}))
}

// ---------------- get_system_info ----------------

const LIMITS: &[(&str, u64)] = &[
    ("max_items", 64),
    ("max_model_id_bytes", 256),
    ("max_request_id_bytes", 256),
    ("max_package_chunk_bytes", 1_048_576),
    ("max_item_payload_bytes", 134_217_728),
    ("max_total_payload_bytes", 536_870_912),
    ("max_inline_payload_bytes", 134_217_728),
    ("max_message_bytes", 135_266_304),
];

fn get_system_info_check(obj: &Map<String, Value>) -> Result<Result<Value, ExecError>, ExecError> {
    let Some(resp) = obj.get("response").and_then(Value::as_object) else {
        return Err(invalid("response must be an object"));
    };
    let limits = match resp.get("limits").and_then(Value::as_object) {
        Some(l) => l,
        None => return Ok(Err(non_compliant("limits"))),
    };
    for (name, want) in LIMITS {
        let ok = matches!(limits.get(*name).and_then(json_u64), Some(v) if v != 0 && v == *want);
        if !ok {
            return Ok(Err(non_compliant(&format!("limits.{name}"))));
        }
    }
    let formats = match resp.get("supported_image_formats") {
        Some(Value::Array(a)) => a,
        _ => return Ok(Err(non_compliant("supported_image_formats"))),
    };
    let mut seen: BTreeSet<&str> = BTreeSet::new();
    for f in formats {
        let Some(fmt) = enum_image(f) else {
            return Ok(Err(non_compliant("supported_image_formats")));
        };
        if !seen.insert(fmt) {
            return Ok(Err(non_compliant("supported_image_formats")));
        }
    }
    let expected = ["jpeg", "png", "webp", "bmp", "tiff", "jpeg2000"];
    if seen.len() != expected.len() || !expected.iter().all(|f| seen.contains(f)) {
        return Ok(Err(non_compliant("supported_image_formats")));
    }
    let profiles = match resp.get("supported_profiles") {
        Some(Value::Array(a)) if !a.is_empty() => a,
        _ => return Ok(Err(non_compliant("supported_profiles"))),
    };
    let mut seen_profiles: BTreeSet<(&str, &str, u64)> = BTreeSet::new();
    for ent in profiles {
        let Some(eobj) = ent.as_object() else {
            return Ok(Err(non_compliant("supported_profiles")));
        };
        let family = match eobj.get("family") {
            Some(Value::String(s)) if !s.is_empty() => s.as_str(),
            _ => return Ok(Err(non_compliant("supported_profiles"))),
        };
        let Some(task) = eobj.get("task_type").and_then(enum_task) else {
            return Ok(Err(non_compliant("supported_profiles")));
        };
        let major = match eobj.get("profile_major").and_then(json_u64) {
            Some(m) if m > 0 => m,
            _ => return Ok(Err(non_compliant("supported_profiles"))),
        };
        if !seen_profiles.insert((family, task.as_str(), major)) {
            return Ok(Err(non_compliant("supported_profiles")));
        }
    }
    let op_lo = resp.get("min_onnx_opset").and_then(json_u64).filter(|&v| v > 0);
    let Some(op_lo) = op_lo else {
        return Ok(Err(non_compliant("min_onnx_opset")));
    };
    let op_hi = resp.get("max_onnx_opset").and_then(json_u64).filter(|&v| v > 0);
    let Some(op_hi) = op_hi else {
        return Ok(Err(non_compliant("max_onnx_opset")));
    };
    if op_lo > op_hi {
        return Ok(Err(non_compliant("max_onnx_opset")));
    }
    let precisions = match resp.get("supported_precisions") {
        Some(Value::Array(a)) if !a.is_empty() => a,
        _ => return Ok(Err(non_compliant("supported_precisions"))),
    };
    let mut seen_precisions: BTreeSet<&'static str> = BTreeSet::new();
    for ent in precisions {
        let Some(p) = enum_precision(ent) else {
            return Ok(Err(non_compliant("supported_precisions")));
        };
        if !seen_precisions.insert(p.enum_name()) {
            return Ok(Err(non_compliant("supported_precisions")));
        }
    }
    if !seen_precisions.contains(Precision::Float32.enum_name()) {
        return Ok(Err(non_compliant("supported_precisions")));
    }
    if let Some(models_v) = resp.get("models") {
        let arr = match models_v.as_array() {
            Some(a) => a,
            None => return Ok(Err(non_compliant("models"))),
        };
        for (i, ent) in arr.iter().enumerate() {
            let Some(m) = ent.as_object() else {
                return Ok(Err(non_compliant(&format!("models[{i}].precision"))));
            };
            let Some(p) = m.get("precision").and_then(enum_precision) else {
                return Ok(Err(non_compliant(&format!("models[{i}].precision"))));
            };
            if let Some(Value::String(phex)) = m.get("package_hex") {
                let Ok(bytes) = hex::decode(phex) else {
                    return Ok(Err(non_compliant(&format!("models[{i}].precision"))));
                };
                let Ok(loaded) = vlenym::load_package_with_caps(bytes, None) else {
                    return Ok(Err(non_compliant(&format!("models[{i}].precision"))));
                };
                if loaded.graph.precision() != Some(p) {
                    return Ok(Err(non_compliant(&format!("models[{i}].precision"))));
                }
            }
        }
    }
    let (Some(min), Some(max)) = (
        resp.get("min_protocol_version").and_then(Value::as_str),
        resp.get("max_protocol_version").and_then(Value::as_str),
    ) else {
        return Ok(Err(protocol_version_unsupported()));
    };
    let Some(engine_range) = ProtocolRange::parse(min, max) else {
        return Ok(Err(protocol_version_unsupported()));
    };
    match resp.get("protocol_version").and_then(Value::as_str) {
        Some(pv) if pv == max && ProtocolVersion::parse(pv).is_some() => {}
        _ => return Ok(Err(protocol_version_unsupported())),
    }
    let caller_range = super::caller_protocol_range(obj)?;
    if !engine_range.intersects(&caller_range) {
        return Ok(Err(protocol_version_unsupported()));
    }
    Ok(Ok(json!({"compliant": true})))
}

fn run_get_system_info(obj: &Map<String, Value>) -> Result<Value, ExecError> {
    get_system_info_check(obj)?
}

fn run_execution(obj: &Map<String, Value>) -> Result<Value, ExecError> {
    let rpc = get_str(obj, "rpc")?;
    if !matches!(rpc, "Infer" | "InferStream" | "Collect") {
        return Err(invalid("execution requires an inference result channel"));
    }
    let backend = get_str(obj, "backend")?;
    let (code, status) = match backend {
        "unsupported_size" => ("UNSUPPORTED_INPUT_SIZE", "FAILED_PRECONDITION"),
        "busy" => ("ENGINE_UNAVAILABLE", "UNAVAILABLE"),
        "ok" => {
            let size = obj
                .get("response_bytes")
                .and_then(json_u64)
                .filter(|&n| n > 0)
                .ok_or_else(|| invalid("response_bytes must be a positive integer"))?;
            let limit = obj
                .get("internal_limit")
                .and_then(json_u64)
                .filter(|&n| n > 0)
                .ok_or_else(|| invalid("internal_limit must be a positive integer"))?;
            let wire = LIMITS.iter().find(|(n, _)| *n == "max_message_bytes").map(|(_, v)| *v).unwrap_or(135_266_304);
            if size <= limit.min(wire) {
                return Ok(json!({"success": true}));
            }
            ("RESPONSE_TOO_LARGE", "RESOURCE_EXHAUSTED")
        }
        _ => return Err(invalid("unknown execution backend")),
    };
    Ok(json!({
        "code": code,
        "grpc_status": if rpc == "Infer" { status } else { "OK" },
        "retryable": code == "ENGINE_UNAVAILABLE",
        "item_index": Value::Null,
    }))
}

fn run_result_size(obj: &Map<String, Value>) -> Result<Value, ExecError> {
    let item = match obj.get("item").and_then(Value::as_object) {
        Some(i) => i,
        None => return Err(invalid("item must be an object")),
    };
    let mut out = Map::new();
    for axis in ["width", "height"] {
        let value = item.get(axis).and_then(json_u64);
        let valid = matches!(value, Some(v) if (1..=65536).contains(&v));
        let original_ok = match obj.get("original") {
            None => true,
            Some(orig) => value.is_some() && orig.get(axis).and_then(json_u64) == value,
        };
        if !valid || !original_ok {
            return Err(non_compliant(&format!("item.{axis}")));
        }
        out.insert(axis.to_string(), json!(value.unwrap_or(0)));
    }
    Ok(Value::Object(out))
}

fn run_first_rpc(obj: &Map<String, Value>) -> Result<Value, ExecError> {
    let conn = get_str(obj, "connection")?;
    match conn {
        "local" => Ok(json!({"calls": ["LoadModel"]})),
        "remote" => {
            let mut calls = vec![json!("GetSystemInfo")];
            let has_response = !matches!(obj.get("response"), None | Some(Value::Null));
            if has_response && get_system_info_check(obj)?.is_ok() {
                calls.push(json!("LoadModel"));
            }
            Ok(json!({"calls": calls}))
        }
        _ => Err(invalid("unknown first_rpc connection type")),
    }
}
