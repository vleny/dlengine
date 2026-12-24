//! Self-contained runner for the vendored imaging conformance cases
//! (`conformance/cases/imaging`, compare rules per conformance README §2/§3/§4.3).

use dlengine::imaging::{self, ImgError, ImgFormat};
use dlengine::manifest::ColorFormat;
use serde_json::{json, Value};
use std::fs;
use std::path::PathBuf;

enum Outcome {
    Result(Value),
    Error { code: String, field_path: String },
}

fn to_outcome<T, F>(res: Result<T, ImgError>, f: F) -> Outcome
where
    F: FnOnce(T) -> Value,
{
    match res {
        Ok(v) => Outcome::Result(f(v)),
        Err(e) => Outcome::Error {
            code: e.code().to_string(),
            field_path: e.field_path().to_string(),
        },
    }
}

fn data_hex(input: &Value) -> Vec<u8> {
    let s = input["data_hex"].as_str().expect("data_hex");
    hex::decode(s).expect("valid hex")
}

fn parse_color(s: &str) -> ColorFormat {
    match s {
        "RGB" => ColorFormat::Rgb,
        "BGR" => ColorFormat::Bgr,
        "GRAY" => ColorFormat::Gray,
        other => panic!("unknown color_format {other}"),
    }
}

fn info_json(info: &imaging::ImageInfo) -> Value {
    json!({
        "format": info.format.as_str(),
        "width": info.width,
        "height": info.height,
        "color_format": info.color_format.as_str(),
        "bit_depth": info.bit_depth,
    })
}

fn run_op(input: &Value) -> Outcome {
    let op = input["op"].as_str().expect("op");
    match op {
        "detect_format" => {
            let data = data_hex(input);
            match imaging::detect_format(&data) {
                Some(f) => Outcome::Result(json!({ "format": f.as_str() })),
                None => Outcome::Error {
                    code: "IMAGE_UNRECOGNIZED".into(),
                    field_path: "data".into(),
                },
            }
        }
        "decode_encoded" => {
            let data = data_hex(input);
            let declared = input["declared_format"]
                .as_str()
                .and_then(ImgFormat::parse);
            to_outcome(imaging::decode_encoded(&data, declared), |d| {
                json!({
                    "format": imaging::detect_format(&data).map(|f| f.as_str()).unwrap_or(""),
                    "width": d.width,
                    "height": d.height,
                    "color_format": d.color.as_str(),
                    "bit_depth": 8,
                    "pixels_hex": hex::encode(&d.pixels),
                })
            })
        }
        "decode_info" => {
            let data = data_hex(input);
            let declared = input["declared_format"]
                .as_str()
                .and_then(ImgFormat::parse);
            to_outcome(imaging::decode_info(&data, declared), |i| info_json(&i))
        }
        "validate_export_image" => {
            let data = data_hex(input);
            let ext = input["ext"].as_str().expect("ext");
            to_outcome(imaging::validate_export_image(&data, ext), |i| info_json(&i))
        }
        "read_orientation" => {
            let data = data_hex(input);
            to_outcome(imaging::read_orientation(&data), |o| {
                json!({ "orientation": o })
            })
        }
        "apply_orientation" => {
            let w = input["width"].as_u64().expect("width") as u32;
            let h = input["height"].as_u64().expect("height") as u32;
            let color = parse_color(input["color_format"].as_str().expect("color_format"));
            let pixels = hex::decode(input["pixels_hex"].as_str().expect("pixels_hex")).expect("hex");
            let orientation = input["orientation"].as_u64().expect("orientation") as u8;
            to_outcome(
                imaging::apply_orientation(w, h, color, &pixels, orientation),
                |d| {
                    json!({
                        "width": d.width,
                        "height": d.height,
                        "color_format": d.color.as_str(),
                        "pixels_hex": hex::encode(&d.pixels),
                    })
                },
            )
        }
        other => panic!("unsupported op {other}"),
    }
}

fn compare_json(expected: &Value, actual: &Value, path: &str) -> Result<(), String> {
    match (expected, actual) {
        (Value::Null, Value::Null) => Ok(()),
        (Value::Bool(a), Value::Bool(b)) if a == b => Ok(()),
        (Value::String(a), Value::String(b)) if a == b => Ok(()),
        (Value::Number(a), Value::Number(b)) => {
            let (ai, bi) = (a.as_i64(), b.as_i64());
            if let (Some(x), Some(y)) = (ai, bi) {
                if x == y {
                    return Ok(());
                }
                return Err(format!("{path}: {expected} != {actual}"));
            }
            let (x, y) = (
                a.as_f64().ok_or_else(|| format!("{path}: bad number"))?,
                b.as_f64().ok_or_else(|| format!("{path}: bad number"))?,
            );
            let tol = 1e-4 * 1f64.max(x.abs()).max(y.abs());
            if (x - y).abs() <= tol {
                Ok(())
            } else {
                Err(format!("{path}: {expected} != {actual} (tol {tol})"))
            }
        }
        (Value::Array(a), Value::Array(b)) => {
            if a.len() != b.len() {
                return Err(format!("{path}: array length {} != {}", a.len(), b.len()));
            }
            for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
                compare_json(x, y, &format!("{path}[{i}]"))?;
            }
            Ok(())
        }
        (Value::Object(a), Value::Object(b)) => {
            if a.len() != b.len() {
                return Err(format!("{path}: object key count {} != {}", a.len(), b.len()));
            }
            for (k, v) in a {
                let Some(other) = b.get(k) else {
                    return Err(format!("{path}: missing key `{k}`"));
                };
                compare_json(v, other, &format!("{path}.{k}"))?;
            }
            if let Some(extra) = b.keys().find(|k| !a.contains_key(*k)) {
                return Err(format!("{path}: unexpected key `{extra}`"));
            }
            Ok(())
        }
        _ => Err(format!("{path}: {expected} != {actual}")),
    }
}

fn check_case(case: &Value) -> Result<(), String> {
    let input = &case["input"];
    let expect = &case["expect"];
    let actual = run_op(input);
    if let Some(err) = expect.get("error") {
        match actual {
            Outcome::Error { code, field_path } => {
                let want = json!({ "code": code, "field_path": field_path });
                if want == *err {
                    Ok(())
                } else {
                    Err(format!("error mismatch: expected {err}, got {want}"))
                }
            }
            Outcome::Result(v) => Err(format!("expected error {err}, got result {v}")),
        }
    } else if let Some(want) = expect.get("result") {
        match actual {
            Outcome::Result(v) => compare_json(want, &v, "result"),
            Outcome::Error { code, field_path } => {
                Err(format!("expected result, got error {code}/{field_path}"))
            }
        }
    } else {
        Err("case has neither result nor error".into())
    }
}

fn case_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("conformance")
        .join("cases")
        .join("imaging")
}

#[test]
fn imaging_conformance_cases() {
    let dir = case_dir();
    let mut files: Vec<PathBuf> = fs::read_dir(&dir)
        .expect("imaging cases directory")
        .map(|e| e.expect("dir entry").path())
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("json"))
        .collect();
    files.sort();
    assert!(!files.is_empty(), "no imaging cases found in {}", dir.display());

    let mut failures = Vec::new();
    let total = files.len();
    for path in &files {
        let raw = fs::read_to_string(path).expect("read case");
        let case: Value = serde_json::from_str(&raw).expect("parse case");
        let id = case["id"].as_str().unwrap_or("?").to_string();
        assert_eq!(
            case["category"].as_str(),
            Some("imaging"),
            "case {id} category"
        );
        match check_case(&case) {
            Ok(()) => {}
            Err(e) => failures.push(format!("FAIL {id}: {e}")),
        }
    }
    let passed = total - failures.len();
    for f in &failures {
        eprintln!("{f}");
    }
    assert!(
        failures.is_empty(),
        "imaging conformance: {passed}/{total} passed; failures:\n{}",
        failures.join("\n")
    );
    assert_eq!(passed, total);
}
