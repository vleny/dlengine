use crate::err::{CErr, CResult, Code};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Task {
    Classification,
    Detection,
    Segmentation,
    Obb,
    Pose,
}

impl Task {
    pub fn from_str(s: &str) -> Option<Self> {
        match s {
            "classification" => Some(Task::Classification),
            "detection" => Some(Task::Detection),
            "segmentation" => Some(Task::Segmentation),
            "obb" => Some(Task::Obb),
            "pose" => Some(Task::Pose),
            _ => None,
        }
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Task::Classification => "classification",
            Task::Detection => "detection",
            Task::Segmentation => "segmentation",
            Task::Obb => "obb",
            Task::Pose => "pose",
        }
    }
    pub fn proto(self) -> crate::pb::TaskType {
        match self {
            Task::Classification => crate::pb::TaskType::Classification,
            Task::Detection => crate::pb::TaskType::Detection,
            Task::Segmentation => crate::pb::TaskType::Segmentation,
            Task::Obb => crate::pb::TaskType::Obb,
            Task::Pose => crate::pb::TaskType::Pose,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColorFormat {
    Rgb,
    Bgr,
    Gray,
}

impl ColorFormat {
    pub fn as_str(self) -> &'static str {
        match self {
            ColorFormat::Rgb => "RGB",
            ColorFormat::Bgr => "BGR",
            ColorFormat::Gray => "GRAY",
        }
    }
    pub fn channels(self) -> usize {
        match self {
            ColorFormat::Gray => 1,
            _ => 3,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum ParamValue {
    Number(f64),
    Integer(i64),
    Bool(bool),
    String(String),
}

impl ParamValue {
    pub fn to_proto(&self, name: &str) -> crate::pb::Param {
        use crate::pb::param_value::Kind;
        let kind = match self {
            ParamValue::Number(n) => Kind::Number(*n),
            ParamValue::Integer(i) => Kind::Integer(*i),
            ParamValue::Bool(b) => Kind::Boolean(*b),
            ParamValue::String(s) => Kind::StringValue(s.clone()),
        };
        crate::pb::Param {
            name: name.to_string(),
            value: Some(crate::pb::ParamValue { kind: Some(kind) }),
        }
    }
}

#[derive(Debug, Clone)]
pub struct Binding {
    pub role: String,
    pub name: String,
}

#[derive(Debug, Clone)]
pub struct InputSpec {
    pub height: u32,
    pub width: u32,
    pub color_format: ColorFormat,
}

#[derive(Debug, Clone)]
pub struct ProfileData {
    pub input: InputSpec,
    pub labels: Vec<String>,
    pub keypoint_names: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct Manifest {
    pub manifest_version: String,
    pub family: String,
    pub task_type: String,
    pub task: Task,
    pub profile_version: String,
    pub model_file: String,
    pub model_format: String,
    pub model_sha256: String,
    pub inputs: Vec<Binding>,
    pub outputs: Vec<Binding>,
    pub profile_data: ProfileData,
    pub inference_params: BTreeMap<String, ParamValue>,
    pub inference_present: bool,
    pub created_at: Option<String>,
    /// Raw `profile_data` JSON object (kept for conformance `validate_manifest` output).
    pub raw_profile_data: Value,
}

#[derive(Debug, Clone)]
pub struct Shell {
    pub manifest_version: String,
    pub family: String,
    pub task_type: String,
    pub profile_version: String,
    pub model_file: String,
    pub model_format: String,
    pub model_sha256: String,
    pub inputs: Vec<Binding>,
    pub outputs: Vec<Binding>,
    pub profile_data: Value,
    pub inference_params_raw: Option<Value>,
    pub inference_present: bool,
    pub created_at: Option<String>,
}

pub fn is_version_str(s: &str) -> bool {
    fn part(p: &str) -> bool {
        if p.is_empty() {
            return false;
        }
        if p == "0" {
            return true;
        }
        let b = p.as_bytes();
        b[0] >= b'1' && b[0] <= b'9' && b[1..].iter().all(|c| c.is_ascii_digit())
    }
    match s.split_once('.') {
        Some((a, b)) => part(a) && part(b),
        None => false,
    }
}

fn version_major(s: &str) -> &str {
    s.split_once('.').map(|(a, _)| a).unwrap_or(s)
}

fn is_sha256(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn valid_rfc3339(s: &str) -> bool {
    // YYYY-MM-DDTHH:MM:SS(.frac)?(Z|±HH:MM)
    let b = s.as_bytes();
    if b.len() < 20 {
        return false;
    }
    let digit = |i: usize| b.get(i).is_some_and(|c| c.is_ascii_digit());
    for &i in &[0, 1, 2, 3, 5, 6, 8, 9, 11, 12, 14, 15, 17, 18] {
        if !digit(i) {
            return false;
        }
    }
    if b[4] != b'-' || b[7] != b'-' || b[10] != b'T' || b[13] != b':' || b[16] != b':' {
        return false;
    }
    let num = |a: usize, l: usize| -> u32 { s[a..a + l].parse().unwrap_or(999) };
    let (mo, d, h, mi, se) = (num(5, 2), num(8, 2), num(11, 2), num(14, 2), num(17, 2));
    if !(1..=12).contains(&mo) || !(1..=31).contains(&d) || h > 23 || mi > 59 || se > 60 {
        return false;
    }
    let mut i = 19;
    if i < b.len() && b[i] == b'.' {
        i += 1;
        let start = i;
        while i < b.len() && b[i].is_ascii_digit() {
            i += 1;
        }
        if i == start {
            return false;
        }
    }
    if i >= b.len() {
        return false;
    }
    match b[i] {
        b'Z' => i + 1 == b.len(),
        b'+' | b'-' => {
            i + 6 == b.len()
                && digit(i + 1)
                && digit(i + 2)
                && b[i + 3] == b':'
                && digit(i + 4)
                && digit(i + 5)
                && num(i + 1, 2) <= 23
                && num(i + 4, 2) <= 59
        }
        _ => false,
    }
}

fn unknown_fields(obj: &Map<String, Value>, allowed: &[&str], allow_x: bool, prefix: &str) -> CResult<()> {
    for k in obj.keys() {
        if allowed.contains(&k.as_str()) {
            continue;
        }
        if allow_x && k.starts_with("x_") {
            continue;
        }
        let p = if prefix.is_empty() { k.clone() } else { format!("{prefix}.{k}") };
        return Err(CErr::package(p, format!("undefined field `{k}`")));
    }
    Ok(())
}

fn as_obj<'a>(v: &'a Value, path: &str) -> CResult<&'a Map<String, Value>> {
    v.as_object().ok_or_else(|| CErr::package(path, format!("`{path}` must be an object")))
}

pub fn parse_shell(root: &Value) -> CResult<Shell> {
    let obj = root
        .as_object()
        .ok_or_else(|| CErr::package("manifest", "manifest must be a JSON object"))?;
    unknown_fields(
        obj,
        &[
            "manifest_version",
            "family",
            "task_type",
            "profile_version",
            "model",
            "bindings",
            "profile_data",
            "inference",
            "created_at",
        ],
        true,
        "",
    )?;

    let req_str = |key: &str| -> CResult<String> {
        match obj.get(key) {
            None => Err(CErr::package(key, format!("missing required field `{key}`"))),
            Some(Value::String(s)) => Ok(s.clone()),
            Some(_) => Err(CErr::package(key, format!("`{key}` must be a string"))),
        }
    };

    let manifest_version = req_str("manifest_version")?;
    if !is_version_str(&manifest_version) || version_major(&manifest_version) != "1" {
        return Err(CErr::package(
            "manifest_version",
            "manifest_version must match ^1\\.(0|[1-9][0-9]*)$",
        ));
    }
    let family = req_str("family")?;
    if family.is_empty() {
        return Err(CErr::package("family", "family must be non-empty"));
    }
    let task_type = req_str("task_type")?;
    if task_type.is_empty() {
        return Err(CErr::package("task_type", "task_type must be non-empty"));
    }
    let profile_version = req_str("profile_version")?;
    if !is_version_str(&profile_version) {
        return Err(CErr::package(
            "profile_version",
            "profile_version must match ^(0|[1-9][0-9]*)\\.(0|[1-9][0-9]*)$",
        ));
    }

    // model
    let model = obj
        .get("model")
        .ok_or_else(|| CErr::package("model", "missing required field `model`"))?;
    let mobj = as_obj(model, "model")?;
    unknown_fields(mobj, &["file", "format", "sha256"], false, "model")?;
    let model_file = match mobj.get("file") {
        Some(Value::String(s)) if s == "model.onnx" => s.clone(),
        Some(Value::String(s)) => {
            return Err(CErr::package("model.file", format!("model.file must be \"model.onnx\", got {s:?}")))
        }
        Some(_) => return Err(CErr::package("model.file", "model.file must be a string")),
        None => return Err(CErr::package("model.file", "missing model.file")),
    };
    let model_format = match mobj.get("format") {
        Some(Value::String(s)) if s == "onnx" => s.clone(),
        Some(Value::String(s)) => {
            return Err(CErr::package("model.format", format!("model.format must be \"onnx\", got {s:?}")))
        }
        Some(_) => return Err(CErr::package("model.format", "model.format must be a string")),
        None => return Err(CErr::package("model.format", "missing model.format")),
    };
    let model_sha256 = match mobj.get("sha256") {
        Some(Value::String(s)) if is_sha256(s) => s.clone(),
        Some(Value::String(_)) => {
            return Err(CErr::package("model.sha256", "model.sha256 must be 64 lowercase hex characters"))
        }
        Some(_) => return Err(CErr::package("model.sha256", "model.sha256 must be a string")),
        None => return Err(CErr::package("model.sha256", "missing model.sha256")),
    };

    // bindings (structure)
    let bindings = obj
        .get("bindings")
        .ok_or_else(|| CErr::package("bindings", "missing required field `bindings`"))?;
    let bobj = as_obj(bindings, "bindings")?;
    unknown_fields(bobj, &["inputs", "outputs"], false, "bindings")?;
    let parse_bindings = |key: &str| -> CResult<Vec<Binding>> {
        let base = format!("bindings.{key}");
        let arr = match bobj.get(key) {
            Some(Value::Array(a)) => a,
            Some(_) => return Err(CErr::package(&base, format!("`{base}` must be an array"))),
            None => return Err(CErr::package(&base, format!("missing `{base}`"))),
        };
        if arr.is_empty() {
            return Err(CErr::package(&base, format!("`{base}` must be non-empty")));
        }
        let mut out: Vec<Binding> = Vec::with_capacity(arr.len());
        let mut roles = BTreeSet::new();
        let mut names = BTreeSet::new();
        for (i, item) in arr.iter().enumerate() {
            let ip = format!("{base}[{i}]");
            let iobj = item
                .as_object()
                .ok_or_else(|| CErr::package(&ip, "binding must be an object"))?;
            unknown_fields(iobj, &["role", "name"], false, &ip)?;
            let role = match iobj.get("role") {
                Some(Value::String(s)) if !s.is_empty() => s.clone(),
                Some(_) => return Err(CErr::package(format!("{ip}.role"), "role must be a non-empty string")),
                None => return Err(CErr::package(format!("{ip}.role"), "missing role")),
            };
            let name = match iobj.get("name") {
                Some(Value::String(s)) if !s.is_empty() => s.clone(),
                Some(_) => return Err(CErr::package(format!("{ip}.name"), "name must be a non-empty string")),
                None => return Err(CErr::package(format!("{ip}.name"), "missing name")),
            };
            if !roles.insert(role.clone()) {
                return Err(CErr::package(format!("{ip}.role"), format!("duplicate role `{role}`")));
            }
            if !names.insert(name.clone()) {
                return Err(CErr::package(format!("{ip}.name"), format!("duplicate name `{name}`")));
            }
            out.push(Binding { role, name });
        }
        Ok(out)
    };
    let inputs = parse_bindings("inputs")?;
    let outputs = parse_bindings("outputs")?;

    // profile_data must be an object (internal schema is Profile-level)
    let profile_data = match obj.get("profile_data") {
        Some(v @ Value::Object(_)) => v.clone(),
        Some(_) => return Err(CErr::package("profile_data", "profile_data must be a JSON object")),
        None => return Err(CErr::package("profile_data", "missing required field `profile_data`")),
    };

    // inference (optional)
    let mut inference_present = false;
    let mut inference_params_raw = None;
    if let Some(inf) = obj.get("inference") {
        inference_present = true;
        let iobj = as_obj(inf, "inference")?;
        unknown_fields(iobj, &["params"], false, "inference")?;
        if let Some(p) = iobj.get("params") {
            let pobj = p
                .as_object()
                .ok_or_else(|| CErr::package("inference.params", "inference.params must be an object"))?;
            for (k, v) in pobj {
                match v {
                    Value::Number(_) | Value::Bool(_) | Value::String(_) => {}
                    _ => {
                        return Err(CErr::package(
                            format!("inference.params.{k}"),
                            "inference.params values must be JSON scalars",
                        ))
                    }
                }
            }
            inference_params_raw = Some(p.clone());
        }
    }

    // created_at (optional)
    let created_at = match obj.get("created_at") {
        None => None,
        Some(Value::String(s)) if valid_rfc3339(s) => Some(s.clone()),
        Some(_) => return Err(CErr::package("created_at", "created_at must be an RFC 3339 timestamp")),
    };

    Ok(Shell {
        manifest_version,
        family,
        task_type,
        profile_version,
        model_file,
        model_format,
        model_sha256,
        inputs,
        outputs,
        profile_data,
        inference_params_raw,
        inference_present,
        created_at,
    })
}

pub const SUPPORTED_FAMILIES: &[&str] = &["yolov8", "yolov11"];
pub const SUPPORTED_PROFILE_MAJOR: &str = "1";

pub fn resolve_profile(shell: &Shell) -> CResult<Task> {
    let task = Task::from_str(&shell.task_type);
    let known = SUPPORTED_FAMILIES.contains(&shell.family.as_str()) && task.is_some();
    if !known || version_major(&shell.profile_version) != SUPPORTED_PROFILE_MAJOR {
        return Err(CErr::path(
            Code::UnknownProfile,
            "profile_version",
            format!(
                "unknown profile {}-{} profile_version={}",
                shell.family, shell.task_type, shell.profile_version
            ),
        ));
    }
    Ok(task.unwrap())
}

/// Declared inference parameter kinds for a task.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParamKind {
    Number,
    Integer,
    Bool,
}

pub struct ParamDecl {
    pub name: &'static str,
    pub kind: ParamKind,
    pub default: Option<ParamValue>,
    pub overridable: bool,
    pub infer_passable: bool,
}

pub fn param_decl_list(task: Task) -> Vec<ParamDecl> {
    match task {
        Task::Classification => vec![ParamDecl {
            name: "conf_threshold",
            kind: ParamKind::Number,
            default: None,
            overridable: false,
            infer_passable: true,
        }],
        _ => vec![
            ParamDecl {
                name: "conf_threshold",
                kind: ParamKind::Number,
                default: Some(ParamValue::Number(0.25)),
                overridable: true,
                infer_passable: true,
            },
            ParamDecl {
                name: "iou_threshold",
                kind: ParamKind::Number,
                default: Some(ParamValue::Number(0.5)),
                overridable: true,
                infer_passable: true,
            },
            ParamDecl {
                name: "max_det",
                kind: ParamKind::Integer,
                default: Some(ParamValue::Integer(1000)),
                overridable: true,
                infer_passable: true,
            },
            ParamDecl {
                name: "agnostic_nms",
                kind: ParamKind::Bool,
                default: Some(ParamValue::Bool(false)),
                overridable: true,
                infer_passable: true,
            },
        ],
    }
}

pub fn param_decl(task: Task, name: &str) -> Option<ParamDecl> {
    param_decl_list(task).into_iter().find(|d| d.name == name)
}

pub fn check_param(d: &ParamDecl, v: &ParamValue) -> Result<(), String> {
    match (d.kind, v) {
        (ParamKind::Number, ParamValue::Number(n)) => {
            if !n.is_finite() || *n < 0.0 || *n > 1.0 {
                Err(format!("`{}` must be a finite number in [0, 1]", d.name))
            } else {
                Ok(())
            }
        }
        (ParamKind::Number, _) => Err(format!("`{}` must be a number", d.name)),
        (ParamKind::Integer, ParamValue::Integer(i)) => {
            if *i <= 0 {
                Err(format!("`{}` must be a positive integer", d.name))
            } else {
                Ok(())
            }
        }
        (ParamKind::Integer, _) => Err(format!("`{}` must be an integer", d.name)),
        (ParamKind::Bool, ParamValue::Bool(_)) => Ok(()),
        (ParamKind::Bool, _) => Err(format!("`{}` must be a boolean", d.name)),
    }
}

pub fn json_to_param(v: &Value) -> Option<ParamValue> {
    match v {
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                if n.is_f64() && n.as_f64().is_some_and(|f| f.fract() != 0.0) {
                    return Some(ParamValue::Number(n.as_f64().unwrap()));
                }
                // Exact integer representation in JSON. Integer params require an integer token;
                // number params accept any JSON number.
                Some(ParamValue::Integer(i))
            } else if let Some(u) = n.as_u64() {
                i64::try_from(u).ok().map(ParamValue::Integer).or_else(|| Some(ParamValue::Number(u as f64)))
            } else {
                n.as_f64().map(ParamValue::Number)
            }
        }
        Value::Bool(b) => Some(ParamValue::Bool(*b)),
        Value::String(s) => Some(ParamValue::String(s.clone())),
        _ => None,
    }
}

pub fn json_is_integer(v: &Value) -> bool {
    match v {
        Value::Number(n) => {
            if n.is_i64() || n.is_u64() {
                true
            } else {
                n.as_f64().is_some_and(|f| f.fract() == 0.0 && f.is_finite())
            }
        }
        _ => false,
    }
}

/// Validate a JSON value against a parameter declaration. The JSON token type matters
/// (integer vs fractional).
pub fn check_param_json(d: &ParamDecl, v: &Value) -> Result<ParamValue, String> {
    match (d.kind, v) {
        (ParamKind::Number, Value::Number(n)) => {
            let f = n.as_f64().ok_or_else(|| format!("`{}` must be a number", d.name))?;
            if !f.is_finite() || f < 0.0 || f > 1.0 {
                return Err(format!("`{}` must be a finite number in [0, 1]", d.name));
            }
            Ok(ParamValue::Number(f))
        }
        (ParamKind::Number, _) => Err(format!("`{}` must be a number", d.name)),
        (ParamKind::Integer, Value::Number(n)) => {
            if !json_is_integer(v) {
                return Err(format!("`{}` must be an integer", d.name));
            }
            let i = n
                .as_i64()
                .or_else(|| n.as_u64().and_then(|u| i64::try_from(u).ok()))
                .ok_or_else(|| format!("`{}` is out of range", d.name))?;
            if i <= 0 {
                return Err(format!("`{}` must be a positive integer", d.name));
            }
            Ok(ParamValue::Integer(i))
        }
        (ParamKind::Integer, _) => Err(format!("`{}` must be an integer", d.name)),
        (ParamKind::Bool, Value::Bool(b)) => Ok(ParamValue::Bool(*b)),
        (ParamKind::Bool, _) => Err(format!("`{}` must be a boolean", d.name)),
    }
}

fn check_input(obj: &Map<String, Value>, task: Task) -> CResult<InputSpec> {
    if let Some(Value::Object(iobj)) = obj.get("input") {
        unknown_fields(iobj, &["height", "width", "color_format"], false, "profile_data.input")?;
        let get_dim = |k: &str| -> CResult<u32> {
            let p = format!("profile_data.input.{k}");
            let v = iobj.get(k).ok_or_else(|| CErr::package(&p, format!("missing `{k}`")))?;
            let n = v
                .as_i64()
                .filter(|_| json_is_integer(v))
                .ok_or_else(|| CErr::package(&p, format!("`{k}` must be a positive integer")))?;
            if n <= 0 || n > 65536 {
                return Err(CErr::package(&p, format!("`{k}` must be in 1..65536")));
            }
            if task != Task::Classification && n % 32 != 0 {
                return Err(CErr::package(&p, format!("`{k}` must be a multiple of 32")));
            }
            Ok(n as u32)
        };
        let height = get_dim("height")?;
        let width = get_dim("width")?;
        let cf = match iobj.get("color_format") {
            Some(Value::String(s)) if s == "RGB" => ColorFormat::Rgb,
            Some(Value::String(s)) if s == "BGR" => ColorFormat::Bgr,
            Some(_) | None => {
                return Err(CErr::package(
                    "profile_data.input.color_format",
                    "color_format must be \"RGB\" or \"BGR\"",
                ))
            }
        };
        Ok(InputSpec { height, width, color_format: cf })
    } else {
        Err(CErr::package("profile_data.input", "profile_data.input must be an object"))
    }
}

fn check_string_list(obj: &Map<String, Value>, key: &str, required: bool) -> CResult<Vec<String>> {
    let path = format!("profile_data.{key}");
    match obj.get(key) {
        None => {
            if required {
                Err(CErr::package(&path, format!("missing `{key}`")))
            } else {
                Ok(Vec::new())
            }
        }
        Some(Value::Array(arr)) => {
            if arr.is_empty() {
                return Err(CErr::package(&path, format!("`{key}` must be non-empty")));
            }
            let mut out = Vec::with_capacity(arr.len());
            let mut seen = BTreeSet::new();
            for (i, v) in arr.iter().enumerate() {
                let ip = format!("{path}[{i}]");
                match v {
                    Value::String(s) if !s.is_empty() => {
                        if !seen.insert(s.clone()) {
                            return Err(CErr::package(&ip, format!("duplicate entry `{s}`")));
                        }
                        out.push(s.clone());
                    }
                    _ => return Err(CErr::package(&ip, "entry must be a non-empty string")),
                }
            }
            Ok(out)
        }
        Some(_) => Err(CErr::package(&path, format!("`{key}` must be an array of strings"))),
    }
}

fn check_profile_data(v: &Value, task: Task) -> CResult<ProfileData> {
    let obj = v
        .as_object()
        .ok_or_else(|| CErr::package("profile_data", "profile_data must be an object"))?;
    let allowed: &[&str] = if task == Task::Pose {
        &["input", "labels", "keypoint_names"]
    } else {
        &["input", "labels"]
    };
    unknown_fields(obj, allowed, false, "profile_data")?;
    if !obj.contains_key("input") {
        return Err(CErr::package("profile_data.input", "missing `input`"));
    }
    let input = check_input(obj, task)?;
    let labels = check_string_list(obj, "labels", true)?;
    let keypoint_names = if task == Task::Pose {
        check_string_list(obj, "keypoint_names", true)?
    } else {
        Vec::new()
    };
    Ok(ProfileData { input, labels, keypoint_names })
}

fn declared_roles(task: Task) -> &'static [&'static str] {
    match task {
        Task::Classification => &["scores"],
        Task::Detection => &["detections"],
        Task::Segmentation => &["detections", "prototypes"],
        Task::Obb => &["detections"],
        Task::Pose => &["pose_detections"],
    }
}

/// Full profile validation: profile_data schema, bindings roles, inference.params overrides.
pub fn validate_profile(shell: &Shell, task: Task) -> CResult<Manifest> {
    let profile_data = check_profile_data(&shell.profile_data, task)?;

    // bindings roles
    for (i, b) in shell.inputs.iter().enumerate() {
        if b.role != "image" {
            return Err(CErr::package(
                format!("bindings.inputs[{i}].role"),
                format!("undeclared input role `{}` for {} profile", b.role, task.as_str()),
            ));
        }
    }
    if shell.inputs.len() > 1 {
        return Err(CErr::package("bindings.inputs[1].role", "profile declares only one input role"));
    }
    let declared = declared_roles(task);
    for (i, b) in shell.outputs.iter().enumerate() {
        if !declared.contains(&b.role.as_str()) {
            return Err(CErr::package(
                format!("bindings.outputs[{i}].role"),
                format!("undeclared output role `{}` for {} profile", b.role, task.as_str()),
            ));
        }
    }
    let have: BTreeSet<&str> = shell.outputs.iter().map(|b| b.role.as_str()).collect();
    for r in declared {
        if !have.contains(r) {
            return Err(CErr::package("bindings.outputs", format!("missing required output role `{r}`")));
        }
    }

    // inference.params overrides
    let mut effective: BTreeMap<String, ParamValue> = BTreeMap::new();
    for d in param_decl_list(task) {
        if let Some(def) = d.default {
            effective.insert(d.name.to_string(), def);
        }
    }
    let mut explicit: BTreeMap<String, ParamValue> = BTreeMap::new();
    if let Some(Value::Object(pobj)) = &shell.inference_params_raw {
        for (k, v) in pobj {
            let path = format!("inference.params.{k}");
            let d = param_decl(task, k).ok_or_else(|| {
                CErr::package(&path, format!("undeclared parameter `{k}` for {} profile", task.as_str()))
            })?;
            if !d.overridable {
                return Err(CErr::package(&path, format!("parameter `{k}` cannot be overridden in package")));
            }
            let pv = check_param_json(&d, v).map_err(|e| CErr::package(&path, e))?;
            explicit.insert(k.clone(), pv.clone());
            effective.insert(k.clone(), pv);
        }
    }

    Ok(Manifest {
        manifest_version: shell.manifest_version.clone(),
        family: shell.family.clone(),
        task_type: shell.task_type.clone(),
        task,
        profile_version: shell.profile_version.clone(),
        model_file: shell.model_file.clone(),
        model_format: shell.model_format.clone(),
        model_sha256: shell.model_sha256.clone(),
        inputs: shell.inputs.clone(),
        outputs: shell.outputs.clone(),
        profile_data,
        inference_params: effective,
        inference_present: shell.inference_present,
        created_at: shell.created_at.clone(),
        raw_profile_data: shell.profile_data.clone(),
    })
}

/// Parse and fully validate a manifest JSON value (shell + profile resolution + profile validation).
pub fn validate_manifest_value(root: &Value) -> CResult<Manifest> {
    let shell = parse_shell(root)?;
    let task = resolve_profile(&shell)?;
    validate_profile(&shell, task)
}

/// Canonical representation of manifest key semantics for content identity comparison:
/// (family, task_type, profile_version, bindings, profile_data, inference) by parsed JSON value.
pub fn key_semantics(m: &Manifest) -> Value {
    serde_json::json!({
        "family": m.family,
        "task_type": m.task_type,
        "profile_version": m.profile_version,
        "bindings": {
            "inputs": m.inputs.iter().map(|b| serde_json::json!({"role": b.role, "name": b.name})).collect::<Vec<_>>(),
            "outputs": m.outputs.iter().map(|b| serde_json::json!({"role": b.role, "name": b.name})).collect::<Vec<_>>(),
        },
        "profile_data": m.raw_profile_data,
        "inference": if m.inference_present {
            serde_json::json!({"params": m.raw_inference_params()})
        } else {
            Value::Null
        },
    })
}

impl Manifest {
    pub fn raw_inference_params(&self) -> Value {
        // Effective explicit overrides only differ from defaults; we only need a stable value.
        let mut map = Map::new();
        for (k, v) in &self.inference_params {
            map.insert(
                k.clone(),
                match v {
                    ParamValue::Number(n) => serde_json::json!(n),
                    ParamValue::Integer(i) => serde_json::json!(i),
                    ParamValue::Bool(b) => serde_json::json!(b),
                    ParamValue::String(s) => serde_json::json!(s),
                },
            );
        }
        Value::Object(map)
    }
}

pub fn param_value_to_json(v: &ParamValue) -> Value {
    match v {
        ParamValue::Number(n) => serde_json::json!(n),
        ParamValue::Integer(i) => serde_json::json!(i),
        ParamValue::Bool(b) => serde_json::json!(b),
        ParamValue::String(s) => serde_json::json!(s),
    }
}

/// Validate only `profile_data` for direct decode (conformance decode op).
pub fn validate_profile_for_decode(shell: &Shell, task: Task) -> CResult<ProfileData> {
    check_profile_data(&shell.profile_data, task)
}
