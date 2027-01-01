//! `vleny-conformance`: pure-logic conformance runner (no ONNX Runtime, no network).
//!
//! Implements the CLI protocol in the upstream `conformance/README.md` §3 and runs the
//! vendored cases under `conformance/cases/` through the engine's pure-logic modules.

use dlengine::decode;
use dlengine::endpoint::{self, CaCertStat, DaclEntry, FileStat, Platform, ValidatedDescriptor};
use dlengine::err::{CErr, Code};
use dlengine::geom;
use dlengine::manifest::{self, ColorFormat, ParamValue, Task};
use dlengine::vlenym;
use serde::Serialize;
use serde_json::{json, Map, Value};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

const KNOWN_CATEGORIES: &[&str] = &[
    "manifest",
    "vlenym",
    "geometry",
    "quad-iou",
    "rle",
    "preprocess",
    "color-fallback",
    "decode",
    "endpoint",
    "imaging-export",
    "protocol",
];

#[path = "vleny-conformance/protocol.rs"]
mod protocol;

const USAGE: &str = "usage: vleny-conformance [--cases <dir>] [--json] [--filter <cat>]";

// ---------------- Runner errors and results ----------------

enum ExecError {
    /// Conformance error (`code` + `field_path`) reported by the engine logic.
    Spec { code: String, field_path: String, message: String },
    /// Case input does not have the shape required by the category contract.
    Invalid(String),
    /// Unknown category/op (runner cannot execute this case).
    Unsupported(String),
}

fn cerr_to_err(e: CErr) -> ExecError {
    ExecError::Spec {
        code: code_str(e.code).to_string(),
        field_path: e.field_path.unwrap_or_default(),
        message: e.message,
    }
}

fn code_str(code: Code) -> &'static str {
    match code {
        Code::ModelNotLoaded => "MODEL_NOT_LOADED",
        Code::Sha256Mismatch => "SHA256_MISMATCH",
        Code::ModelIdConflict => "MODEL_ID_CONFLICT",
        Code::UnknownProfile => "UNKNOWN_PROFILE",
        Code::PackageInvalid => "PACKAGE_INVALID",
        Code::PayloadTooLarge => "PAYLOAD_TOO_LARGE",
        Code::InputMismatch => "INPUT_MISMATCH",
        Code::BadInput => "BAD_INPUT",
        Code::EngineUnavailable => "ENGINE_UNAVAILABLE",
        Code::ModelFailed => "MODEL_FAILED",
        Code::CollectionNotFound => "COLLECTION_NOT_FOUND",
        Code::CollectionConflict => "COLLECTION_CONFLICT",
        Code::ResponseTooLarge => "RESPONSE_TOO_LARGE",
        Code::UnsupportedInputSize => "UNSUPPORTED_INPUT_SIZE",
        Code::UnsupportedProfile => "UNSUPPORTED_PROFILE",
        Code::UnsupportedOpset => "UNSUPPORTED_OPSET",
        Code::UnsupportedPrecision => "UNSUPPORTED_PRECISION",
    }
}

fn geom_err(e: geom::GeomError) -> ExecError {
    ExecError::Spec { code: e.code.to_string(), field_path: e.field_path, message: e.message }
}

fn rle_err(e: geom::RleError) -> ExecError {
    ExecError::Spec {
        code: e.code().to_string(),
        field_path: e.field_path().to_string(),
        message: e.message().to_string(),
    }
}

fn ep_err(e: endpoint::EndpointError) -> ExecError {
    ExecError::Spec { code: e.code.to_string(), field_path: e.field_path.to_string(), message: e.message }
}

// ---------------- JSON input helpers ----------------

fn invalid(msg: impl Into<String>) -> ExecError {
    ExecError::Invalid(msg.into())
}

fn as_object<'a>(v: &'a Value, what: &str) -> Result<&'a Map<String, Value>, ExecError> {
    v.as_object().ok_or_else(|| invalid(format!("`{what}` must be a JSON object")))
}

fn as_array<'a>(v: &'a Value, what: &str) -> Result<&'a Vec<Value>, ExecError> {
    v.as_array().ok_or_else(|| invalid(format!("`{what}` must be a JSON array")))
}

fn as_str<'a>(v: &'a Value, what: &str) -> Result<&'a str, ExecError> {
    v.as_str().ok_or_else(|| invalid(format!("`{what}` must be a string")))
}

fn as_f64(v: &Value, what: &str) -> Result<f64, ExecError> {
    v.as_f64().ok_or_else(|| invalid(format!("`{what}` must be a number")))
}

fn as_usize(v: &Value, what: &str) -> Result<usize, ExecError> {
    if let Some(u) = v.as_u64() {
        return usize::try_from(u).map_err(|_| invalid(format!("`{what}` is out of range")));
    }
    if let Some(f) = v.as_f64() {
        if f.is_finite() && f >= 0.0 && f.fract() == 0.0 && f <= usize::MAX as f64 {
            return Ok(f as usize);
        }
    }
    Err(invalid(format!("`{what}` must be a non-negative integer")))
}

fn as_u64(v: &Value, what: &str) -> Result<u64, ExecError> {
    as_usize(v, what).map(|u| u as u64)
}

fn as_u32(v: &Value, what: &str) -> Result<u32, ExecError> {
    u32::try_from(as_u64(v, what)?).map_err(|_| invalid(format!("`{what}` is out of range for u32")))
}

fn as_bool(v: &Value, what: &str) -> Result<bool, ExecError> {
    v.as_bool().ok_or_else(|| invalid(format!("`{what}` must be a boolean")))
}

fn get<'a>(obj: &'a Map<String, Value>, key: &str) -> Result<&'a Value, ExecError> {
    obj.get(key).ok_or_else(|| invalid(format!("missing field `{key}`")))
}

fn get_str<'a>(obj: &'a Map<String, Value>, key: &str) -> Result<&'a str, ExecError> {
    as_str(get(obj, key)?, key)
}

fn get_f64(obj: &Map<String, Value>, key: &str) -> Result<f64, ExecError> {
    as_f64(get(obj, key)?, key)
}

fn get_u32(obj: &Map<String, Value>, key: &str) -> Result<u32, ExecError> {
    as_u32(get(obj, key)?, key)
}

fn get_u64(obj: &Map<String, Value>, key: &str) -> Result<u64, ExecError> {
    as_u64(get(obj, key)?, key)
}

fn get_usize(obj: &Map<String, Value>, key: &str) -> Result<usize, ExecError> {
    as_usize(get(obj, key)?, key)
}

fn get_bool(obj: &Map<String, Value>, key: &str) -> Result<bool, ExecError> {
    as_bool(get(obj, key)?, key)
}

fn opt_u32(obj: &Map<String, Value>, key: &str) -> Result<Option<u32>, ExecError> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => Ok(Some(as_u32(v, key)?)),
    }
}

fn opt_u64(obj: &Map<String, Value>, key: &str) -> Result<Option<u64>, ExecError> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => Ok(Some(as_u64(v, key)?)),
    }
}

fn opt_bool(obj: &Map<String, Value>, key: &str) -> Result<Option<bool>, ExecError> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => Ok(Some(as_bool(v, key)?)),
    }
}

fn enum_task(v: &Value) -> Option<Task> {
    match v {
        Value::Number(n) => match n.as_u64() {
            Some(1) => Some(Task::Classification),
            Some(2) => Some(Task::Detection),
            Some(3) => Some(Task::Segmentation),
            Some(4) => Some(Task::Obb),
            Some(5) => Some(Task::Pose),
            _ => None,
        },
        Value::String(s) => match s.as_str() {
            "TASK_TYPE_CLASSIFICATION" => Some(Task::Classification),
            "TASK_TYPE_DETECTION" => Some(Task::Detection),
            "TASK_TYPE_SEGMENTATION" => Some(Task::Segmentation),
            "TASK_TYPE_OBB" => Some(Task::Obb),
            "TASK_TYPE_POSE" => Some(Task::Pose),
            _ => None,
        },
        _ => None,
    }
}

/// Parse a `Precision` proto value from a conformance JSON value (enum name or number).
pub(crate) fn enum_precision(v: &Value) -> Option<manifest::Precision> {
    match v {
        Value::Number(n) => match n.as_u64() {
            Some(1) => Some(manifest::Precision::Float32),
            Some(2) => Some(manifest::Precision::Float16),
            _ => None,
        },
        Value::String(s) => match s.as_str() {
            "PRECISION_FLOAT32" => Some(manifest::Precision::Float32),
            "PRECISION_FLOAT16" => Some(manifest::Precision::Float16),
            _ => None,
        },
        _ => None,
    }
}

/// Parse the optional `engine_capabilities` input used by protocol/vlenym conformance cases.
fn parse_engine_capabilities(
    v: Option<&Value>,
) -> Result<Option<manifest::EngineCapabilities>, ExecError> {
    let Some(v) = v else { return Ok(None) };
    if v.is_null() {
        return Ok(None);
    }
    let obj = as_object(v, "engine_capabilities")?;
    let profiles_val = obj
        .get("supported_profiles")
        .ok_or_else(|| invalid("engine_capabilities.supported_profiles is required"))?;
    let profiles = as_array(profiles_val, "engine_capabilities.supported_profiles")?;
    let mut supported_profiles = Vec::with_capacity(profiles.len());
    for (i, ent_v) in profiles.iter().enumerate() {
        let ent = as_object(ent_v, &format!("engine_capabilities.supported_profiles[{i}]"))?;
        let family = match ent.get("family") {
            Some(Value::String(s)) if !s.is_empty() => s.clone(),
            _ => return Err(invalid(format!("engine_capabilities.supported_profiles[{i}].family is invalid"))),
        };
        let task = ent
            .get("task_type")
            .and_then(enum_task)
            .ok_or_else(|| invalid(format!("engine_capabilities.supported_profiles[{i}].task_type is invalid")))?;
        let profile_major = ent
            .get("profile_major")
            .map(|v| as_u32(v, "engine_capabilities.supported_profiles[].profile_major"))
            .transpose()?
            .filter(|&m| m > 0)
            .ok_or_else(|| invalid(format!("engine_capabilities.supported_profiles[{i}].profile_major is invalid")))?;
        supported_profiles.push(manifest::SupportedProfile { family, task, profile_major });
    }
    let min_onnx_opset = obj
        .get("min_onnx_opset")
        .ok_or_else(|| invalid("engine_capabilities.min_onnx_opset is required"))
        .and_then(|v| as_u64(v, "engine_capabilities.min_onnx_opset"))
        .and_then(|n| i64::try_from(n).map_err(|_| invalid("engine_capabilities.min_onnx_opset is out of range")))?;
    let max_onnx_opset = obj
        .get("max_onnx_opset")
        .ok_or_else(|| invalid("engine_capabilities.max_onnx_opset is required"))
        .and_then(|v| as_u64(v, "engine_capabilities.max_onnx_opset"))
        .and_then(|n| i64::try_from(n).map_err(|_| invalid("engine_capabilities.max_onnx_opset is out of range")))?;
    let precisions_val = obj
        .get("supported_precisions")
        .ok_or_else(|| invalid("engine_capabilities.supported_precisions is required"))?;
    let precisions = as_array(precisions_val, "engine_capabilities.supported_precisions")?;
    let mut supported_precisions = Vec::with_capacity(precisions.len());
    for (i, p) in precisions.iter().enumerate() {
        let p = enum_precision(p).ok_or_else(|| {
            invalid(format!("engine_capabilities.supported_precisions[{i}] is invalid"))
        })?;
        if supported_precisions.contains(&p) {
            return Err(invalid(format!("engine_capabilities.supported_precisions[{i}] is duplicated")));
        }
        supported_precisions.push(p);
    }
    Ok(Some(manifest::EngineCapabilities {
        supported_profiles,
        min_onnx_opset,
        max_onnx_opset,
        supported_precisions,
    }))
}

// ---------------- Category adapters ----------------

fn run_case(category: &str, input: &Value) -> Result<Value, ExecError> {
    match category {
        "manifest" => run_manifest(input),
        "vlenym" => run_vlenym(input),
        "geometry" | "quad-iou" => run_geometry(input),
        "rle" => run_rle(input),
        "preprocess" | "color-fallback" => run_preprocess(input),
        "decode" => run_decode(input),
        "endpoint" => run_endpoint(input),
        "imaging-export" => run_imaging_export(input),
        "protocol" => protocol::run_protocol(input),
        other => Err(ExecError::Unsupported(format!("unknown category `{other}`"))),
    }
}

// ----- manifest -----

fn run_manifest(input: &Value) -> Result<Value, ExecError> {
    let obj = as_object(input, "input")?;
    let op = get_str(obj, "op")?;
    match op {
        "parse_shell" => {
            let manifest_val = get(obj, "manifest")?;
            let shell = manifest::parse_shell(manifest_val).map_err(cerr_to_err)?;
            Ok(json!({
                "family": shell.family,
                "task_type": shell.task_type,
                "profile_version": shell.profile_version,
                "input_roles": shell.inputs.iter().map(|b| b.role.clone()).collect::<Vec<_>>(),
                "output_roles": shell.outputs.iter().map(|b| b.role.clone()).collect::<Vec<_>>(),
                "inference_present": shell.inference_present,
            }))
        }
        "validate_manifest" => {
            let manifest_val = get(obj, "manifest")?;
            let caps = parse_engine_capabilities(obj.get("engine_capabilities"))?;
            let m = manifest::validate_manifest_value_with_caps(manifest_val, caps.as_ref())
                .map_err(cerr_to_err)?;
            let mut effective = Map::new();
            for (k, v) in &m.inference_params {
                effective.insert(k.clone(), manifest::param_value_to_json(v));
            }
            Ok(json!({
                "family": m.family,
                "task_type": m.task_type,
                "profile_version": m.profile_version,
                "input_roles": m.inputs.iter().map(|b| b.role.clone()).collect::<Vec<_>>(),
                "output_roles": m.outputs.iter().map(|b| b.role.clone()).collect::<Vec<_>>(),
                "inference_present": m.inference_present,
                "profile": format!("{}-{}", m.family, m.task_type),
                "effective_params": Value::Object(effective),
            }))
        }
        other => Err(ExecError::Unsupported(format!("unknown manifest op `{other}`"))),
    }
}

// ----- vlenym -----

fn run_vlenym(input: &Value) -> Result<Value, ExecError> {
    let obj = as_object(input, "input")?;
    let op = get_str(obj, "op")?;
    if op != "inspect_model" && op != "load_model" {
        return Err(ExecError::Unsupported(format!("unknown vlenym op `{op}`")));
    }
    let package_hex = get_str(obj, "package_hex")?;
    let bytes = hex::decode(package_hex)
        .map_err(|e| invalid(format!("`package_hex` is not valid hex: {e}")))?;
    let caps = parse_engine_capabilities(obj.get("engine_capabilities"))?;
    match op {
        "inspect_model" => {
            let p = vlenym::inspect_package_with_caps(bytes, caps.as_ref()).map_err(cerr_to_err)?;
            Ok(json!({
                "family": p.family,
                "task_type": p.task_type,
                "profile_version": p.profile_version,
            }))
        }
        "load_model" => {
            let p = vlenym::load_package_with_caps(bytes, caps.as_ref()).map_err(cerr_to_err)?;
            let m = &p.manifest;
            let mut effective = Map::new();
            for (k, v) in &m.inference_params {
                effective.insert(k.clone(), manifest::param_value_to_json(v));
            }
            Ok(json!({
                "family": m.family,
                "task_type": m.task_type,
                "profile_version": m.profile_version,
                "profile": format!("{}-{}", m.family, m.task_type),
                "effective_params": Value::Object(effective),
                "precision": p.graph.precision().unwrap_or(manifest::Precision::Float32).enum_name(),
                "model_sha256": p.model_sha256,
                "batchable": p.graph.batchable,
            }))
        }
        other => Err(ExecError::Unsupported(format!("unknown vlenym op `{other}`"))),
    }
}

// ----- geometry -----

fn parse_bbox_value(v: &Value) -> Result<[f64; 4], ExecError> {
    let arr = as_array(v, "bbox")?;
    if arr.len() != 4 {
        return Err(invalid(format!("`bbox` must have 4 numbers, got {}", arr.len())));
    }
    let mut out = [0.0; 4];
    for (i, item) in arr.iter().enumerate() {
        out[i] = as_f64(item, "bbox element")?;
    }
    Ok(out)
}

fn parse_point2(v: &Value) -> Result<[f64; 2], ExecError> {
    let arr = as_array(v, "point")?;
    if arr.len() != 2 {
        return Err(invalid("point must have 2 coordinates"));
    }
    Ok([as_f64(&arr[0], "x")?, as_f64(&arr[1], "y")?])
}

fn parse_polygon_value(v: &Value) -> Result<Vec<Vec<[f64; 2]>>, ExecError> {
    let arr = as_array(v, "polygon")?;
    let mut out = Vec::with_capacity(arr.len());
    for seg in arr {
        let sarr = as_array(seg, "polygon segment")?;
        let mut pts = Vec::with_capacity(sarr.len());
        for p in sarr {
            pts.push(parse_point2(p)?);
        }
        out.push(pts);
    }
    Ok(out)
}

fn parse_obb_value(v: &Value) -> Result<(f64, f64, f64, f64, f64), ExecError> {
    let o = as_object(v, "obb")?;
    Ok((
        get_f64(o, "cx")?,
        get_f64(o, "cy")?,
        get_f64(o, "w")?,
        get_f64(o, "h")?,
        get_f64(o, "angle")?,
    ))
}

fn parse_quad_value(v: &Value) -> Result<geom::Quad, ExecError> {
    let arr = as_array(v, "quad")?;
    if arr.len() != 4 {
        return Err(invalid("quad must have 4 points"));
    }
    let mut out = [(0.0, 0.0); 4];
    for (i, item) in arr.iter().enumerate() {
        let p = parse_point2(item)?;
        out[i] = (p[0], p[1]);
    }
    Ok(out)
}

fn run_geometry(input: &Value) -> Result<Value, ExecError> {
    let obj = as_object(input, "input")?;
    let op = get_str(obj, "op")?;
    match op {
        "bbox" => {
            let width = get_f64(obj, "width")?;
            let height = get_f64(obj, "height")?;
            let bbox = parse_bbox_value(get(obj, "bbox")?)?;
            geom::validate_bbox(width, height, bbox).map_err(geom_err)?;
            Ok(json!({"valid": true}))
        }
        "polygon" => {
            let width = get_f64(obj, "width")?;
            let height = get_f64(obj, "height")?;
            let polygon = parse_polygon_value(get(obj, "polygon")?)?;
            geom::validate_polygon(width, height, &polygon).map_err(geom_err)?;
            Ok(json!({"valid": true}))
        }
        "obb" => {
            let width = get_f64(obj, "width")?;
            let height = get_f64(obj, "height")?;
            let (cx, cy, w, h, angle) = parse_obb_value(get(obj, "obb")?)?;
            geom::validate_obb(width, height, cx, cy, w, h, angle).map_err(geom_err)?;
            Ok(json!({"valid": true}))
        }
        "obb_corners" => {
            let (cx, cy, w, h, angle) = parse_obb_value(get(obj, "obb")?)?;
            let corners = geom::obb_corners(cx, cy, w, h, angle);
            let arr: Vec<Value> = corners.iter().map(|(x, y)| json!([x, y])).collect();
            Ok(json!({"corners": arr}))
        }
        "keypoints" => {
            let width = get_f64(obj, "width")?;
            let height = get_f64(obj, "height")?;
            let kp_arr = as_array(get(obj, "keypoints")?, "keypoints")?;
            let mut keypoints = Vec::with_capacity(kp_arr.len());
            for kp in kp_arr {
                let arr = as_array(kp, "keypoint")?;
                if arr.len() != 3 {
                    return Err(invalid("keypoint must be [x, y, v]"));
                }
                keypoints.push([
                    as_f64(&arr[0], "x")?,
                    as_f64(&arr[1], "y")?,
                    as_f64(&arr[2], "v")?,
                ]);
            }
            let names_arr = as_array(get(obj, "keypoint_names")?, "keypoint_names")?;
            let mut names = Vec::with_capacity(names_arr.len());
            for n in names_arr {
                names.push(as_str(n, "keypoint name")?.to_string());
            }
            geom::validate_keypoints(width, height, &keypoints, &names).map_err(geom_err)?;
            Ok(json!({"valid": true}))
        }
        "bbox_contains_polygon" => {
            let bbox = parse_bbox_value(get(obj, "bbox")?)?;
            let polygon = parse_polygon_value(get(obj, "polygon")?)?;
            geom::bbox_contains_polygon(bbox, &polygon).map_err(geom_err)?;
            Ok(json!({"valid": true}))
        }
        "quad_iou" => {
            let a = parse_quad_value(get(obj, "a")?)?;
            let b = parse_quad_value(get(obj, "b")?)?;
            Ok(json!({"iou": geom::quad_iou(&a, &b)}))
        }
        other => Err(ExecError::Unsupported(format!("unknown geometry op `{other}`"))),
    }
}

// ----- rle -----

fn run_rle(input: &Value) -> Result<Value, ExecError> {
    let obj = as_object(input, "input")?;
    let op = get_str(obj, "op")?;
    if op != "encode" && op != "decode" {
        return Err(ExecError::Unsupported(format!("unknown rle op `{op}`")));
    }
    let width = get_usize(obj, "width")?;
    let height = get_usize(obj, "height")?;
    match op {
        "encode" => {
            let mask_arr = as_array(get(obj, "mask")?, "mask")?;
            let mask: Vec<u8> = mask_arr
                .iter()
                .map(|v| match v.as_u64() {
                    Some(0) => 0u8,
                    Some(1) => 1u8,
                    _ => 2u8,
                })
                .collect();
            let encoded = geom::rle_encode_checked(width, height, &mask).map_err(rle_err)?;
            Ok(json!({"mask_rle_hex": hex::encode(encoded)}))
        }
        "decode" => {
            let hex_str = get_str(obj, "mask_rle_hex")?;
            let data = hex::decode(hex_str)
                .map_err(|e| invalid(format!("`mask_rle_hex` is not valid hex: {e}")))?;
            let mask = geom::rle_decode(width, height, &data).map_err(rle_err)?;
            let mask_json: Vec<u64> = mask.iter().map(|&b| b as u64).collect();
            Ok(json!({"mask": mask_json}))
        }
        other => Err(ExecError::Unsupported(format!("unknown rle op `{other}`"))),
    }
}

// ----- preprocess -----

struct ImageInput {
    width: u32,
    height: u32,
    color: ColorFormat,
    pix: Vec<u8>,
}

fn parse_color_format(s: &str) -> Result<ColorFormat, ExecError> {
    match s {
        "RGB" => Ok(ColorFormat::Rgb),
        "BGR" => Ok(ColorFormat::Bgr),
        "GRAY" => Ok(ColorFormat::Gray),
        other => Err(invalid(format!("unknown color_format `{other}`"))),
    }
}

fn parse_image_input(obj: &Map<String, Value>) -> Result<ImageInput, ExecError> {
    let width = get_u32(obj, "width")?;
    let height = get_u32(obj, "height")?;
    let color = parse_color_format(get_str(obj, "color_format")?)?;
    let pix_hex = get_str(obj, "pixels_hex")?;
    let pix = hex::decode(pix_hex)
        .map_err(|e| invalid(format!("`pixels_hex` is not valid hex: {e}")))?;
    let expected = width as usize * height as usize * color.channels();
    if pix.len() != expected {
        return Err(invalid(format!(
            "`pixels_hex` has {} bytes, expected {expected} for {}x{} {:?}",
            pix.len(),
            width,
            height,
            color
        )));
    }
    Ok(ImageInput { width, height, color, pix })
}

fn image_to_map(img: &geom::Image) -> Map<String, Value> {
    let mut m = Map::new();
    m.insert("width".into(), json!(img.width));
    m.insert("height".into(), json!(img.height));
    m.insert("color_format".into(), json!(img.color.as_str()));
    m.insert("pixels_hex".into(), json!(hex::encode(&img.pix)));
    m
}

fn geom_alloc_err() -> ExecError {
    invalid("image resize failed")
}

fn color_reduction_err() -> ExecError {
    ExecError::Spec {
        code: "INPUT_MISMATCH".into(),
        field_path: "color_format".into(),
        message: "color reduction not allowed".into(),
    }
}

fn run_preprocess(input: &Value) -> Result<Value, ExecError> {
    let obj = as_object(input, "input")?;
    let op = get_str(obj, "op")?;
    if !matches!(
        op,
        "letterbox"
            | "resize_center_crop"
            | "resize_opencv"
            | "resize_pil"
            | "color_fallback"
            | "profile_preprocess"
    ) {
        return Err(ExecError::Unsupported(format!("unknown preprocess op `{op}`")));
    }
    let img = parse_image_input(obj)?;
    let src = geom::ImageRef::new(img.width, img.height, img.color, &img.pix);
    match op {
        "letterbox" => {
            let tw = get_u32(obj, "target_width")?;
            let th = get_u32(obj, "target_height")?;
            let (out, g) = geom::try_letterbox(src, tw, th).map_err(|e| match e {
                geom::PreprocessError::ColorReduction => color_reduction_err(),
                geom::PreprocessError::CanvasTooLarge => geom_alloc_err(),
            })?;
            let mut m = image_to_map(&out);
            m.insert("left".into(), json!(g.left));
            m.insert("top".into(), json!(g.top));
            m.insert("content_width".into(), json!(g.content_w));
            m.insert("content_height".into(), json!(g.content_h));
            Ok(Value::Object(m))
        }
        "resize_center_crop" => {
            let tw = get_u32(obj, "target_width")?;
            let th = get_u32(obj, "target_height")?;
            let out = geom::try_resize_center_crop_with_offset(src, tw, th)
                .map_err(|_| geom_alloc_err())?
                .image;
            Ok(Value::Object(image_to_map(&out)))
        }
        "resize_opencv" => {
            let tw = get_u32(obj, "target_width")?;
            let th = get_u32(obj, "target_height")?;
            let out = geom::try_resize_opencv(src, tw, th).map_err(|_| geom_alloc_err())?;
            Ok(Value::Object(image_to_map(&out)))
        }
        "resize_pil" => {
            let tw = get_u32(obj, "target_width")?;
            let th = get_u32(obj, "target_height")?;
            let out = geom::try_resize_pil(src, tw, th).map_err(|_| geom_alloc_err())?;
            Ok(Value::Object(image_to_map(&out)))
        }
        "color_fallback" => {
            let dst = parse_color_format(get_str(obj, "dst_color_format")?)?;
            let (pix, converted) = geom::convert_color(src, dst).map_err(|_| color_reduction_err())?;
            let mut m = Map::new();
            m.insert("width".into(), json!(img.width));
            m.insert("height".into(), json!(img.height));
            m.insert("color_format".into(), json!(dst.as_str()));
            m.insert("pixels_hex".into(), json!(hex::encode(pix.as_ref())));
            m.insert("converted".into(), json!(converted));
            Ok(Value::Object(m))
        }
        "profile_preprocess" => {
            let family = get_str(obj, "family")?;
            let task_type = get_str(obj, "task_type")?;
            if !manifest::SUPPORTED_FAMILIES.contains(&family) {
                return Err(ExecError::Spec {
                    code: "PACKAGE_INVALID".into(),
                    field_path: "family".into(),
                    message: format!("unknown profile family `{family}`"),
                });
            }
            let task = Task::parse(task_type).ok_or_else(|| ExecError::Spec {
                code: "PACKAGE_INVALID".into(),
                field_path: "task_type".into(),
                message: format!("unknown task_type `{task_type}`"),
            })?;
            let pd = manifest::check_profile_data(get(obj, "profile_data")?, task)
                .map_err(cerr_to_err)?;
            let input_size = parse_input_size(obj, &pd)?;
            let canvas = geom::preprocess_canvas(
                src,
                input_size.width,
                input_size.height,
                pd.input.color_format,
                task,
            )
            .map_err(|e| match e {
                geom::PreprocessError::ColorReduction => color_reduction_err(),
                geom::PreprocessError::CanvasTooLarge => {
                    invalid("profile input canvas exceeds the engine limit")
                }
            })?;
            let mut m = image_to_map(&canvas.image);
            m.insert("orig_width".into(), json!(img.width));
            m.insert("orig_height".into(), json!(img.height));
            m.insert("content_width".into(), json!(canvas.geom.content_w));
            m.insert("content_height".into(), json!(canvas.geom.content_h));
            m.insert("left".into(), json!(canvas.geom.left));
            m.insert("top".into(), json!(canvas.geom.top));
            Ok(Value::Object(m))
        }
        other => Err(ExecError::Unsupported(format!("unknown preprocess op `{other}`"))),
    }
}

// ----- decode -----

/// Resolve an optional case-level `input_size` object against the profile input declaration:
/// absent/null resolves to the model default size, otherwise the declared size is validated
/// (missing/null sides count as 0, per spec §3.1).
fn parse_input_size(obj: &Map<String, Value>, pd: &manifest::ProfileData) -> Result<manifest::InputSize, ExecError> {
    match obj.get("input_size") {
        None | Some(Value::Null) => Ok(pd.input.default_size()),
        Some(v) => {
            let sobj = as_object(v, "input_size")?;
            let w = opt_u32(sobj, "width")?.unwrap_or(0);
            let h = opt_u32(sobj, "height")?.unwrap_or(0);
            manifest::validate_input_size(&pd.input, w, h).map_err(cerr_to_err)
        }
    }
}

fn anchor_count(width: u64, height: u64) -> u64 {
    (width / 8) * (height / 8) + (width / 16) * (height / 16) + (width / 32) * (height / 32)
}

fn output_shape(outputs: &Map<String, Value>, role: &str) -> Result<Vec<usize>, ExecError> {
    let ov = outputs.get(role).ok_or_else(|| invalid(format!("missing output `{role}`")))?;
    let role_obj = as_object(ov, "output")?;
    let shape_arr = as_array(get(role_obj, "shape")?, "shape")?;
    let mut shape = Vec::with_capacity(shape_arr.len());
    for s in shape_arr {
        shape.push(as_usize(s, "shape dimension")?);
    }
    Ok(shape)
}

fn run_decode(input: &Value) -> Result<Value, ExecError> {
    let obj = as_object(input, "input")?;
    let family = get_str(obj, "family")?;
    let task_type = get_str(obj, "task_type")?;
    if !manifest::SUPPORTED_FAMILIES.contains(&family) {
        return Err(ExecError::Spec {
            code: "PACKAGE_INVALID".into(),
            field_path: "family".into(),
            message: format!("unsupported family `{family}`"),
        });
    }
    let task = Task::parse(task_type).ok_or_else(|| ExecError::Spec {
        code: "PACKAGE_INVALID".into(),
        field_path: "task_type".into(),
        message: format!("unsupported task_type `{task_type}`"),
    })?;
    let pd = manifest::check_profile_data(get(obj, "profile_data")?, task).map_err(cerr_to_err)?;
    let width = get_u32(obj, "width")?;
    let height = get_u32(obj, "height")?;
    let batch_index = match obj.get("batch_index") {
        None | Some(Value::Null) => 0,
        Some(v) => as_usize(v, "batch_index")?,
    };

    let mut request_params: BTreeMap<String, ParamValue> = BTreeMap::new();
    if let Some(pv) = obj.get("params") {
        if !pv.is_null() {
            let pobj = as_object(pv, "params")?;
            for (k, v) in pobj {
                let path = format!("params.{k}");
                let decl = manifest::param_decl(task, k).ok_or_else(|| ExecError::Spec {
                    code: "BAD_INPUT".into(),
                    field_path: path.clone(),
                    message: format!("undeclared parameter `{k}` for {} profile", task.as_str()),
                })?;
                let value = manifest::check_param_json(decl, v).map_err(|e| ExecError::Spec {
                    code: "BAD_INPUT".into(),
                    field_path: path.clone(),
                    message: e,
                })?;
                request_params.insert(k.clone(), value);
            }
        }
    }
    let mut defaults: BTreeMap<String, ParamValue> = BTreeMap::new();
    for decl in manifest::param_decl_list(task) {
        if let Some(def) = &decl.default {
            defaults.insert(decl.name.to_string(), def.clone());
        }
    }
    let params = decode::Params::from_effective(&defaults, &request_params);
    let input_size = parse_input_size(obj, &pd)?;

    let outputs_obj = as_object(get(obj, "outputs")?, "outputs")?;
    if task != Task::Classification {
        let role = if task == Task::Pose { "pose_detections" } else { "detections" };
        let shape = output_shape(outputs_obj, role)?;
        let nc = pd.labels.len();
        let extra = match task {
            Task::Obb => 4,
            Task::Segmentation => 32,
            Task::Pose => 3 * pd.keypoint_names.len(),
            _ => 0,
        };
        let anchors = anchor_count(input_size.width as u64, input_size.height as u64) as usize;
        if shape.len() != 3
            || shape[1] != 4 + nc + extra
            || shape[2] == 0
            || shape[2] > anchors
        {
            return Err(invalid(format!("`{role}` channels or anchor prefix length mismatch")));
        }
        if task == Task::Segmentation {
            let pshape = output_shape(outputs_obj, "prototypes")?;
            let want = [
                shape[0],
                32,
                input_size.height as usize / 4,
                input_size.width as usize / 4,
            ];
            if pshape != want {
                return Err(invalid("prototypes shape mismatch"));
            }
        }
    }
    let mut raw: decode::RawOutputs<'_> = BTreeMap::new();
    for (role, ov) in outputs_obj {
        let role_obj = as_object(ov, "output")?;
        let shape_arr = as_array(get(role_obj, "shape")?, "shape")?;
        let mut shape = Vec::with_capacity(shape_arr.len());
        for s in shape_arr {
            shape.push(as_usize(s, "shape dimension")?);
        }
        let data_arr = as_array(get(role_obj, "data")?, "data")?;
        let mut data = Vec::with_capacity(data_arr.len());
        for d in data_arr {
            data.push(as_f64(d, "data element")? as f32);
        }
        let expected: usize = shape.iter().product();
        if expected != data.len() {
            return Err(invalid(format!(
                "output `{role}` shape {shape:?} expects {expected} elements, got {}",
                data.len()
            )));
        }
        raw.insert(role.clone(), (shape, decode::TensorData::F32(Cow::Owned(data))));
    }

    let out = decode::decode(task, &pd, &params, &raw, batch_index, width, height, input_size)
        .map_err(cerr_to_err)?;

    if task == Task::Classification {
        let scores: Vec<Value> = out
            .scores
            .iter()
            .map(|s| json!({"class_id": s.class_id, "label": s.label, "score": s.score as f64}))
            .collect();
        return Ok(json!({"scores": scores}));
    }

    let mut detections = Vec::with_capacity(out.detections.len());
    for d in &out.detections {
        let mut m = Map::new();
        m.insert("class_id".into(), json!(d.class_id));
        m.insert("label".into(), json!(d.label));
        m.insert("score".into(), json!(d.score as f64));
        if let Some(b) = d.bbox {
            m.insert(
                "bbox".into(),
                json!({"x1": b[0] as f64, "y1": b[1] as f64, "x2": b[2] as f64, "y2": b[3] as f64}),
            );
        }
        if let Some(q) = d.quad {
            m.insert(
                "quad".into(),
                json!({
                    "x1": q[0] as f64, "y1": q[1] as f64,
                    "x2": q[2] as f64, "y2": q[3] as f64,
                    "x3": q[4] as f64, "y3": q[5] as f64,
                    "x4": q[6] as f64, "y4": q[7] as f64,
                }),
            );
        }
        if let Some(mask) = &d.mask_rle {
            m.insert("mask_rle_hex".into(), json!(hex::encode(mask)));
        }
        if !d.keypoints.is_empty() {
            let kps: Vec<Value> = d
                .keypoints
                .iter()
                .map(|k| {
                    json!({
                        "name": k.name,
                        "x": k.x as f64,
                        "y": k.y as f64,
                        "visibility": k.visibility as f64,
                    })
                })
                .collect();
            m.insert("keypoints".into(), Value::Array(kps));
        }
        detections.push(Value::Object(m));
    }
    Ok(json!({"detections": detections}))
}

// ----- imaging-export -----

fn img_info_json(info: &dlengine::imaging::ImageInfo) -> Value {
    json!({
        "format": info.format.as_str(),
        "width": info.width,
        "height": info.height,
        "color_format": info.color_format.as_str(),
        "bit_depth": info.bit_depth,
    })
}

fn img_err(e: dlengine::imaging::ImgError) -> ExecError {
    ExecError::Spec {
        code: e.code().to_string(),
        field_path: e.field_path().to_string(),
        message: e.message().to_string(),
    }
}

fn run_imaging_export(input: &Value) -> Result<Value, ExecError> {
    let obj = as_object(input, "input")?;
    let op = get_str(obj, "op")?;
    match op {
        "validate_export_image" => {
            let data = hex::decode(get_str(obj, "data_hex")?)
                .map_err(|e| invalid(format!("`data_hex` is not valid hex: {e}")))?;
            let ext = get_str(obj, "ext")?;
            let info = dlengine::imaging::validate_export_image(&data, ext).map_err(img_err)?;
            Ok(img_info_json(&info))
        }
        "read_orientation" => {
            let data = hex::decode(get_str(obj, "data_hex")?)
                .map_err(|e| invalid(format!("`data_hex` is not valid hex: {e}")))?;
            let o = dlengine::imaging::read_orientation(&data).map_err(img_err)?;
            Ok(json!({"orientation": o}))
        }
        "apply_orientation" => {
            let width = get_u32(obj, "width")?;
            let height = get_u32(obj, "height")?;
            let color = parse_color_format(get_str(obj, "color_format")?)?;
            let pixels = hex::decode(get_str(obj, "pixels_hex")?)
                .map_err(|e| invalid(format!("`pixels_hex` is not valid hex: {e}")))?;
            let orientation = get_u32(obj, "orientation")?;
            let orientation = u8::try_from(orientation).map_err(|_| invalid("orientation out of range"))?;
            let d = dlengine::imaging::apply_orientation(width, height, color, &pixels, orientation)
                .map_err(img_err)?;
            Ok(json!({
                "width": d.width,
                "height": d.height,
                "color_format": d.color.as_str(),
                "pixels_hex": hex::encode(&d.pixels),
            }))
        }
        other => Err(ExecError::Unsupported(format!("unknown imaging-export op `{other}`"))),
    }
}

// ----- endpoint -----

fn parse_platform(obj: &Map<String, Value>) -> Result<Platform, ExecError> {
    match get_str(obj, "platform")? {
        "posix" => Ok(Platform::Posix),
        "windows" => Ok(Platform::Windows),
        other => Err(invalid(format!("unknown platform `{other}`"))),
    }
}

fn opt_string(obj: &Map<String, Value>, key: &str) -> Result<Option<String>, ExecError> {
    match obj.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => Ok(Some(as_str(v, key)?.to_string())),
    }
}

fn parse_dacl(obj: &Map<String, Value>, key: &str) -> Result<Option<Vec<DaclEntry>>, ExecError> {
    let Some(v) = obj.get(key) else { return Ok(None) };
    if v.is_null() {
        return Ok(None);
    }
    let entries = as_array(v, key)?;
    let mut out = Vec::with_capacity(entries.len());
    for (i, entry) in entries.iter().enumerate() {
        let eobj = as_object(entry, &format!("{key}[{i}]"))?;
        let principal = get_str(eobj, "principal")?.to_string();
        let rights_arr = as_array(get(eobj, "rights")?, "rights")?;
        let mut rights = Vec::with_capacity(rights_arr.len());
        for (j, r) in rights_arr.iter().enumerate() {
            rights.push(as_str(r, &format!("{key}[{i}].rights[{j}]"))?.to_string());
        }
        out.push(DaclEntry { principal, rights });
    }
    Ok(Some(out))
}

fn caller_protocol_range(obj: &Map<String, Value>) -> Result<endpoint::ProtocolRange, ExecError> {
    let Some(v) = obj.get("caller_protocol_range") else {
        return Ok(endpoint::RUNTIME_PROTOCOL_RANGE);
    };
    let range = as_object(v, "caller_protocol_range")?;
    let min = get_str(range, "min_protocol_version")?;
    let max = get_str(range, "max_protocol_version")?;
    endpoint::ProtocolRange::parse(min, max)
        .ok_or_else(|| invalid("caller_protocol_range is invalid"))
}

fn run_endpoint(input: &Value) -> Result<Value, ExecError> {
    let obj = as_object(input, "input")?;
    let op = get_str(obj, "op")?;
    match op {
        "validate_descriptor" => {
            let platform = parse_platform(obj)?;
            let descriptor = get(obj, "descriptor")?;
            let caller_range = caller_protocol_range(obj)?;
            let validated =
                endpoint::validate_descriptor_with_caller_range(descriptor, platform, caller_range)
                    .map_err(ep_err)?;
            match validated {
                ValidatedDescriptor::Tcp { host, port, tls_enabled, server_name, ca_cert_path } => {
                    let mut m = Map::new();
                    m.insert("transport".into(), json!("tcp"));
                    m.insert("host".into(), json!(host));
                    m.insert("port".into(), json!(port));
                    m.insert("tls_enabled".into(), json!(tls_enabled));
                    if let Some(s) = server_name {
                        m.insert("server_name".into(), json!(s));
                    }
                    if let Some(c) = ca_cert_path {
                        m.insert("ca_cert_path".into(), json!(c));
                    }
                    Ok(Value::Object(m))
                }
                ValidatedDescriptor::Unix { socket_path } => {
                    Ok(json!({"transport": "unix", "socket_path": socket_path}))
                }
            }
        }
        "resolve_path" => {
            let platform = parse_platform(obj)?;
            let env_obj = as_object(get(obj, "env")?, "env")?;
            let mut env: BTreeMap<String, String> = BTreeMap::new();
            for (k, v) in env_obj {
                let s = as_str(v, k)?;
                env.insert(k.clone(), s.to_string());
            }
            let uid = opt_u32(obj, "uid")?;
            let path = endpoint::resolve_path(platform, &env, uid).map_err(ep_err)?;
            Ok(json!({"path": path}))
        }
        "validate_file_stat" => {
            let platform = parse_platform(obj)?;
            let stat_obj = as_object(get(obj, "stat")?, "stat")?;
            let mut stat = FileStat {
                is_regular: get_bool(stat_obj, "is_regular")?,
                is_symlink: get_bool(stat_obj, "is_symlink")?,
                is_dir: opt_bool(stat_obj, "is_dir")?.unwrap_or(false),
                mode: opt_u32(stat_obj, "mode")?,
                owner_uid: opt_u64(stat_obj, "owner_uid")?,
                parent_is_real_dir: opt_bool(stat_obj, "parent_is_real_dir")?,
                parent_owner_uid: opt_u64(stat_obj, "parent_owner_uid")?,
                parent_mode: opt_u32(stat_obj, "parent_mode")?,
                is_reparse_point: false,
                owner: None,
                dacl: None,
                parent_owner: None,
                parent_dacl: None,
            };
            let (expected_uid, expected_user) = match platform {
                Platform::Posix => (get_u64(obj, "expected_uid")?, String::new()),
                Platform::Windows => {
                    stat.is_reparse_point =
                        opt_bool(stat_obj, "is_reparse_point")?.unwrap_or(false);
                    stat.owner = opt_string(stat_obj, "owner")?;
                    stat.dacl = parse_dacl(stat_obj, "dacl")?;
                    stat.parent_owner = opt_string(stat_obj, "parent_owner")?;
                    stat.parent_dacl = parse_dacl(stat_obj, "parent_dacl")?;
                    (0, get_str(obj, "expected_user")?.to_string())
                }
            };
            endpoint::validate_file_stat(platform, expected_uid, &expected_user, &stat)
                .map_err(ep_err)?;
            Ok(json!({"ok": true}))
        }
        "validate_ca_cert_stat" => {
            let platform = parse_platform(obj)?;
            let ca_cert_path = get_str(obj, "ca_cert_path")?;
            let expected_uid = get_u64(obj, "expected_uid")?;
            let stat_obj = as_object(get(obj, "stat")?, "stat")?;
            let stat = CaCertStat {
                is_regular: get_bool(stat_obj, "is_regular")?,
                is_symlink: get_bool(stat_obj, "is_symlink")?,
                mode: opt_u32(stat_obj, "mode")?,
                owner_uid: opt_u64(stat_obj, "owner_uid")?,
            };
            endpoint::validate_ca_cert_stat(platform, ca_cert_path, expected_uid, &stat)
                .map_err(ep_err)?;
            Ok(json!({"ok": true}))
        }
        other => Err(ExecError::Unsupported(format!("unknown endpoint op `{other}`"))),
    }
}

// ---------------- Comparison ----------------

fn approx_eq(a: f64, b: f64) -> bool {
    if a == b {
        return true;
    }
    if !a.is_finite() || !b.is_finite() {
        return false;
    }
    (a - b).abs() <= 1e-4 * 1.0f64.max(a.abs()).max(b.abs())
}

fn type_name(v: &Value) -> &'static str {
    match v {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

fn compare_json(expected: &Value, actual: &Value, path: &str) -> Result<(), String> {
    match (expected, actual) {
        (Value::Number(e), Value::Number(a)) => {
            let ef = e.as_f64().ok_or_else(|| format!("{path}: expected number is not representable"))?;
            let af = a.as_f64().ok_or_else(|| format!("{path}: actual number is not representable"))?;
            if approx_eq(ef, af) {
                Ok(())
            } else {
                Err(format!("{path}: expected {e}, got {a}"))
            }
        }
        (Value::String(e), Value::String(a)) => {
            if e == a {
                Ok(())
            } else {
                Err(format!("{path}: expected {e:?}, got {a:?}"))
            }
        }
        (Value::Bool(e), Value::Bool(a)) => {
            if e == a {
                Ok(())
            } else {
                Err(format!("{path}: expected {e}, got {a}"))
            }
        }
        (Value::Null, Value::Null) => Ok(()),
        (Value::Array(e), Value::Array(a)) => {
            if e.len() != a.len() {
                return Err(format!("{path}: expected array of length {}, got {}", e.len(), a.len()));
            }
            for (i, (ev, av)) in e.iter().zip(a.iter()).enumerate() {
                compare_json(ev, av, &format!("{path}[{i}]"))?;
            }
            Ok(())
        }
        (Value::Object(e), Value::Object(a)) => {
            for k in e.keys() {
                if !a.contains_key(k) {
                    return Err(format!("{path}.{k}: missing key in actual result"));
                }
            }
            for k in a.keys() {
                if !e.contains_key(k) {
                    return Err(format!("{path}.{k}: unexpected key in actual result"));
                }
            }
            for (k, ev) in e {
                compare_json(ev, &a[k], &format!("{path}.{k}"))?;
            }
            Ok(())
        }
        _ => Err(format!(
            "{path}: expected {}, got {}",
            type_name(expected),
            type_name(actual)
        )),
    }
}

fn compact(v: &Value) -> String {
    let s = serde_json::to_string(v).unwrap_or_else(|_| "<unserializable>".to_string());
    if s.chars().count() > 200 {
        let mut t: String = s.chars().take(200).collect();
        t.push_str("...");
        t
    } else {
        s
    }
}

// ---------------- Case loading and evaluation ----------------

enum Expect {
    Result(Value),
    Error { code: String, field_path: String },
}

struct Case {
    id: String,
    category: String,
    input: Value,
    expect: Expect,
}

fn load_case(category: &str, path: &Path) -> Result<Case, String> {
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("<unknown>")
        .to_string();
    let text = std::fs::read_to_string(path).map_err(|e| format!("cannot read case file: {e}"))?;
    let v: Value = serde_json::from_str(&text).map_err(|e| format!("invalid JSON: {e}"))?;
    let obj = v
        .as_object()
        .ok_or_else(|| "case file must contain a JSON object".to_string())?;
    let id = obj
        .get("id")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "missing or non-string `id`".to_string())?;
    if id != stem {
        return Err(format!("`id` ({id}) does not match file name ({stem})"));
    }
    let cat = obj
        .get("category")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "missing or non-string `category`".to_string())?;
    if cat != category {
        return Err(format!("`category` ({cat}) does not match directory ({category})"));
    }
    match obj.get("spec_version") {
        Some(Value::String(_)) => {}
        _ => return Err("missing or non-string `spec_version`".to_string()),
    }
    let input = obj
        .get("input")
        .filter(|v| v.is_object())
        .ok_or_else(|| "missing or non-object `input`".to_string())?
        .clone();
    let expect_val = obj.get("expect").ok_or_else(|| "missing `expect`".to_string())?;
    let eobj = expect_val
        .as_object()
        .ok_or_else(|| "`expect` must be an object".to_string())?;
    let has_result = eobj.contains_key("result");
    let has_error = eobj.contains_key("error");
    if has_result == has_error {
        return Err("`expect` must contain exactly one of `result` or `error`".to_string());
    }
    let expect = if has_result {
        Expect::Result(eobj["result"].clone())
    } else {
        let err = eobj["error"]
            .as_object()
            .ok_or_else(|| "`expect.error` must be an object".to_string())?;
        let code = err
            .get("code")
            .and_then(|v| v.as_str())
            .ok_or_else(|| "`expect.error.code` must be a string".to_string())?;
        let field_path = err
            .get("field_path")
            .and_then(|v| v.as_str())
            .ok_or_else(|| "`expect.error.field_path` must be a string".to_string())?;
        Expect::Error { code: code.to_string(), field_path: field_path.to_string() }
    };
    Ok(Case { id: id.to_string(), category: category.to_string(), input, expect })
}

fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        s.to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "unknown panic".to_string()
    }
}

fn evaluate_case(case: &Case) -> Result<(), String> {
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        run_case(&case.category, &case.input)
    }));
    let exec = match outcome {
        Ok(r) => r,
        Err(payload) => return Err(format!("runner panicked: {}", panic_message(payload.as_ref()))),
    };
    match &case.expect {
        Expect::Result(expected) => match exec {
            Ok(actual) => {
                compare_json(expected, &actual, "$").map_err(|e| format!("result mismatch: {e}"))
            }
            Err(ExecError::Spec { code, field_path, message }) => Err(format!(
                "expected result, got error {code} at {field_path}: {message}"
            )),
            Err(ExecError::Invalid(m)) => Err(format!("invalid case input: {m}")),
            Err(ExecError::Unsupported(m)) => Err(m),
        },
        Expect::Error { code: ecode, field_path: efield } => match exec {
            Ok(actual) => Err(format!(
                "expected error {ecode} at {efield}, got result {}",
                compact(&actual)
            )),
            Err(ExecError::Spec { code, field_path, message }) => {
                if code == *ecode && field_path == *efield {
                    Ok(())
                } else {
                    Err(format!(
                        "expected error {ecode} at {efield}, got {code} at {field_path}: {message}"
                    ))
                }
            }
            Err(ExecError::Invalid(m)) => Err(format!("invalid case input: {m}")),
            Err(ExecError::Unsupported(m)) => Err(m),
        },
    }
}

// ---------------- CLI ----------------

struct Args {
    cases: Option<PathBuf>,
    json: bool,
    filter: Option<String>,
}

enum ParsedArgs {
    Run(Args),
    Help,
}

fn parse_args() -> Result<ParsedArgs, String> {
    let mut args = std::env::args_os().skip(1);
    let mut out = Args { cases: None, json: false, filter: None };
    while let Some(a) = args.next() {
        let s = a.to_str().ok_or_else(|| "arguments must be valid UTF-8".to_string())?;
        match s {
            "--json" => out.json = true,
            "--help" | "-h" => return Ok(ParsedArgs::Help),
            "--cases" => {
                let v = args.next().ok_or_else(|| "--cases requires a directory".to_string())?;
                out.cases = Some(PathBuf::from(v));
            }
            "--filter" => {
                let v = args.next().ok_or_else(|| "--filter requires a category".to_string())?;
                let v = v.to_str().ok_or_else(|| "--filter value must be valid UTF-8".to_string())?;
                out.filter = Some(v.to_string());
            }
            _ if s.starts_with("--cases=") => {
                out.cases = Some(PathBuf::from(&s["--cases=".len()..]));
            }
            _ if s.starts_with("--filter=") => {
                out.filter = Some(s["--filter=".len()..].to_string());
            }
            other => return Err(format!("unknown argument `{other}`")),
        }
    }
    Ok(ParsedArgs::Run(out))
}

#[derive(Serialize)]
struct CaseReport {
    id: String,
    category: String,
    status: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

#[derive(Serialize)]
struct Report {
    total: usize,
    passed: usize,
    failed: usize,
    cases: Vec<CaseReport>,
}

fn run() -> Result<ExitCode, String> {
    let args = match parse_args()? {
        ParsedArgs::Help => {
            println!("{USAGE}");
            return Ok(ExitCode::SUCCESS);
        }
        ParsedArgs::Run(a) => a,
    };
    let default_root = || {
        let rel = PathBuf::from("conformance/cases");
        if rel.is_dir() {
            rel
        } else {
            Path::new(env!("CARGO_MANIFEST_DIR")).join("conformance/cases")
        }
    };
    let cases_root = args.cases.clone().unwrap_or_else(default_root);
    if !cases_root.is_dir() {
        return Err(format!("cases directory not found: {}", cases_root.display()));
    }
    let selected: Vec<&str> = match &args.filter {
        Some(cat) => match KNOWN_CATEGORIES.iter().find(|c| **c == cat.as_str()) {
            Some(c) => vec![*c],
            None => {
                return Err(format!(
                    "unknown category filter `{cat}` (known categories: {})",
                    KNOWN_CATEGORIES.join(", ")
                ))
            }
        },
        None => KNOWN_CATEGORIES
            .iter()
            .copied()
            .filter(|c| cases_root.join(c).is_dir())
            .collect(),
    };

    let mut reports: Vec<CaseReport> = Vec::new();
    let mut seen: BTreeMap<String, String> = BTreeMap::new();
    for cat in &selected {
        let dir = cases_root.join(cat);
        let mut files: Vec<PathBuf> = match std::fs::read_dir(&dir) {
            Ok(rd) => rd
                .filter_map(|e| e.ok())
                .map(|e| e.path())
                .filter(|p| {
                    p.is_file() && p.extension().and_then(|s| s.to_str()) == Some("json")
                })
                .collect(),
            Err(_) => Vec::new(),
        };
        files.sort();
        for path in files {
            let stem = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("<unknown>")
                .to_string();
            let (id, category, error) = match load_case(cat, &path) {
                Ok(case) => {
                    if let Some(prev) = seen.get(&case.id) {
                        (
                            case.id.clone(),
                            case.category.clone(),
                            Some(format!("duplicate case id (already seen in category `{prev}`)")),
                        )
                    } else {
                        seen.insert(case.id.clone(), case.category.clone());
                        match evaluate_case(&case) {
                            Ok(()) => (case.id.clone(), case.category.clone(), None),
                            Err(e) => (case.id.clone(), case.category.clone(), Some(e)),
                        }
                    }
                }
                Err(reason) => (stem, cat.to_string(), Some(format!("invalid case file: {reason}"))),
            };
            reports.push(CaseReport {
                id,
                category,
                status: if error.is_none() { "pass" } else { "fail" },
                error,
            });
        }
    }
    if reports.is_empty() {
        return Err(format!("no cases selected under {}", cases_root.display()));
    }

    let total = reports.len();
    let failed = reports.iter().filter(|r| r.status == "fail").count();
    let passed = total - failed;
    if args.json {
        let report = Report { total, passed, failed, cases: reports };
        let text = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("cannot serialize report: {e}"))?;
        println!("{text}");
    } else {
        for r in &reports {
            match &r.error {
                None => println!("PASS {}", r.id),
                Some(e) => println!("FAIL {}: {}", r.id, e),
            }
        }
        println!("total: {total} passed: {passed} failed: {failed}");
    }
    Ok(if failed > 0 { ExitCode::from(1) } else { ExitCode::SUCCESS })
}

fn main() -> ExitCode {
    match run() {
        Ok(code) => code,
        Err(msg) => {
            eprintln!("vleny-conformance: {msg}");
            eprintln!("{USAGE}");
            ExitCode::from(2)
        }
    }
}
