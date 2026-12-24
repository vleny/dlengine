mod support;

use std::process::Command;
use support::*;
use zip::CompressionMethod;

fn run_inspect(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_dlengine"))
        .arg("inspect")
        .args(args)
        .output()
        .expect("failed to run dlengine inspect")
}

#[test]
fn inspect_valid_package_json_and_text() {
    let dir = tempfile::tempdir().unwrap();
    let pkg = write_temp_file(dir.path(), "valid.vlenym", &valid_package());
    let path = pkg.to_str().unwrap();

    let out = run_inspect(&["-m", path, "--json"]);
    assert_eq!(out.status.code(), Some(0), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).expect("json output");
    assert_eq!(v["ok"], true);
    assert_eq!(v["model"]["family"], "yolov8");
    assert_eq!(v["model"]["task"], "detection");
    assert_eq!(v["model"]["profile_version"], "1.0");
    assert_eq!(v["model"]["sha256"], DET_SHA);
    assert_eq!(v["model"]["opset"], 12);
    assert_eq!(v["model"]["inputs"][0]["name"], "images");
    assert_eq!(v["model"]["inputs"][0]["dtype"], "float32");
    assert_eq!(v["model"]["inputs"][0]["shape"], serde_json::json!([1, 3, 64, 64]));
    assert_eq!(v["model"]["outputs"][0]["name"], "output0");
    assert_eq!(v["model"]["labels"], serde_json::json!(["cat", "dog"]));
    assert!(v.get("error").is_none());

    let out = run_inspect(&["-m", path]);
    assert_eq!(out.status.code(), Some(0));
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains("family=yolov8 task=detection profile_version=1.0"), "{text}");
    assert!(text.contains(DET_SHA), "{text}");
}

#[test]
fn inspect_reports_sha_mismatch() {
    let dir = tempfile::tempdir().unwrap();
    let wrong_sha = "0".repeat(64);
    let pkg = build_package(&det_onnx(), &det_manifest(&wrong_sha), CompressionMethod::Zstd);
    let path = write_temp_file(dir.path(), "bad-sha.vlenym", &pkg);
    let path = path.to_str().unwrap();

    let out = run_inspect(&["-m", path, "--json"]);
    assert_eq!(out.status.code(), Some(1));
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).expect("json output");
    assert_eq!(v["ok"], false);
    assert!(v.get("model").is_none());
    assert_eq!(v["error"]["code"], "PACKAGE_INVALID");
    assert_eq!(v["error"]["field_path"], "model.sha256");
    assert!(v["error"]["message"].as_str().unwrap().contains("model.sha256 mismatch"));

    let out = run_inspect(&["-m", path]);
    assert_eq!(out.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("PACKAGE_INVALID"), "{stderr}");
    assert!(stderr.contains("model.sha256 mismatch"), "{stderr}");
}

#[test]
fn inspect_rejects_invalid_container_and_missing_file() {
    let dir = tempfile::tempdir().unwrap();

    // model.onnx must be ZSTD compressed.
    let stored = build_package(&det_onnx(), &det_manifest(DET_SHA), CompressionMethod::Stored);
    let path = write_temp_file(dir.path(), "stored.vlenym", &stored);
    let out = run_inspect(&["-m", path.to_str().unwrap(), "--json"]);
    assert_eq!(out.status.code(), Some(1));
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).expect("json output");
    assert_eq!(v["ok"], false);
    assert_eq!(v["error"]["code"], "PACKAGE_INVALID");
    assert!(v["error"]["message"].as_str().unwrap().contains("ZSTD"));

    // Not a ZIP archive.
    let path = write_temp_file(dir.path(), "notzip.vlenym", b"not a zip");
    let out = run_inspect(&["-m", path.to_str().unwrap(), "--json"]);
    assert_eq!(out.status.code(), Some(1));
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).expect("json output");
    assert_eq!(v["ok"], false);
    assert_eq!(v["error"]["code"], "PACKAGE_INVALID");

    // Missing file.
    let missing = dir.path().join("missing.vlenym");
    let out = run_inspect(&["-m", missing.to_str().unwrap()]);
    assert_eq!(out.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("PACKAGE_INVALID"), "{stderr}");
}
