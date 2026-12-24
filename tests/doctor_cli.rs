mod support;

use std::process::Command;
use support::*;

fn doctor_cmd() -> Command {
    Command::new(env!("CARGO_BIN_EXE_dlengine"))
}

fn parse_checks(stdout: &[u8]) -> serde_json::Value {
    serde_json::from_slice(stdout).expect("doctor --json must be a JSON report")
}

fn find_check<'a>(report: &'a serde_json::Value, name: &str) -> &'a serde_json::Value {
    report["checks"]
        .as_array()
        .expect("checks array")
        .iter()
        .find(|c| c["name"] == name)
        .unwrap_or_else(|| panic!("check `{name}` missing from report: {report}"))
}

#[test]
fn doctor_json_reports_all_sections_read_only() {
    let dir = tempfile::tempdir().unwrap();
    let state = dir.path().join("state");
    let endpoint = dir.path().join("ep").join("engine-endpoint.json");
    std::fs::create_dir_all(&state).unwrap();

    let out = doctor_cmd()
        .arg("doctor")
        .arg("--json")
        .env("VLENY_ENGINE_STATE_DIR", &state)
        .env("VLENY_ENDPOINT_PATH", &endpoint)
        .env_remove("DEPLOY_CONFIG_PATH")
        .env_remove("VLENY_ORT_DYLIB_PATH")
        .env_remove("ORT_DYLIB_PATH")
        .env_remove("VLENY_ORT_DYLIB_SEARCH_PATH")
        .env("VLENY_MAX_RESIDENT_MODELS", "3")
        .env("VLENY_VRAM_BUDGET_FRACTION", "0.5")
        .output()
        .expect("run doctor");
    let report = parse_checks(&out.stdout);

    // Structure: ok flag + checks with status/detail, and advice on failures/warnings.
    assert!(report["ok"].is_boolean());
    let checks = report["checks"].as_array().unwrap();
    assert!(checks.len() >= 6);
    for c in checks {
        assert!(c["name"].is_string());
        assert!(["ok", "warn", "fail"].contains(&c["status"].as_str().unwrap()));
        assert!(c["detail"].is_string());
        if c["status"] != "ok" {
            assert!(c["advice"].is_string(), "non-ok check must carry advice: {c}");
        }
    }
    assert_eq!(find_check(&report, "env.VLENY_MAX_RESIDENT_MODELS")["status"], "ok");
    assert_eq!(find_check(&report, "env.VLENY_VRAM_BUDGET_FRACTION")["status"], "ok");
    assert_eq!(find_check(&report, "state_dir")["status"], "ok");
    assert_eq!(find_check(&report, "endpoint")["status"], "ok");
    assert_eq!(find_check(&report, "instance_lock")["status"], "ok");
    assert!(find_check(&report, "ort").is_object());
    assert!(find_check(&report, "cuda").is_object());

    // Read-only: no endpoint directory, descriptor or lock files were created.
    assert!(!dir.path().join("ep").exists(), "doctor must not create the endpoint directory");
    assert!(!state.join(".dlengine.lock").exists(), "doctor must not create lock files");
    assert!(!state.join(".dlengine.owner.json").exists(), "doctor must not write the owner file");
}

#[test]
fn doctor_flags_invalid_env_and_exits_nonzero() {
    let dir = tempfile::tempdir().unwrap();
    let state = dir.path().join("state");
    std::fs::create_dir_all(&state).unwrap();
    let out = doctor_cmd()
        .arg("doctor")
        .arg("--json")
        .env("VLENY_ENGINE_STATE_DIR", &state)
        .env("VLENY_ENDPOINT_PATH", dir.path().join("ep.json"))
        .env("VLENY_MODEL_REPLICAS", "abc")
        .env("VLENY_VRAM_BUDGET_FRACTION", "1.5")
        .env("VLENY_SHUTDOWN_GRACE_MS", "-1")
        .output()
        .expect("run doctor");
    assert_eq!(out.status.code(), Some(1), "invalid env must fail doctor");
    let report = parse_checks(&out.stdout);
    assert_eq!(report["ok"], false);
    for name in [
        "env.VLENY_MODEL_REPLICAS",
        "env.VLENY_VRAM_BUDGET_FRACTION",
        "env.VLENY_SHUTDOWN_GRACE_MS",
    ] {
        let c = find_check(&report, name);
        assert_eq!(c["status"], "fail", "{name}: {c}");
        assert!(c["advice"].is_string());
    }
}

#[test]
fn doctor_flags_relative_endpoint_and_held_lock() {
    let dir = tempfile::tempdir().unwrap();
    let state = dir.path().join("state");
    std::fs::create_dir_all(&state).unwrap();
    // Doctor requires the endpoint parent directory to be private (mode 0700 on Unix), matching
    // server startup; a tempdir itself is 0755 on Linux, so give the endpoint its own directory.
    let ep_dir = dir.path().join("ep");
    std::fs::create_dir_all(&ep_dir).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&ep_dir, std::fs::Permissions::from_mode(0o700)).unwrap();
    }
    let endpoint = ep_dir.join("engine-endpoint.json");

    // Relative endpoint path is rejected.
    let out = doctor_cmd()
        .arg("doctor")
        .arg("--json")
        .env("VLENY_ENGINE_STATE_DIR", &state)
        .env("VLENY_ENDPOINT_PATH", "relative/engine-endpoint.json")
        .output()
        .expect("run doctor");
    assert_eq!(out.status.code(), Some(1));
    let report = parse_checks(&out.stdout);
    assert_eq!(find_check(&report, "endpoint")["status"], "fail");
    assert_eq!(find_check(&report, "instance_lock")["status"], "fail");

    // Hold the state-directory lock from this process, as a running server would.
    let lock = dlengine::instance::acquire(&state, &endpoint).expect("acquire test lock");
    let out = doctor_cmd()
        .arg("doctor")
        .arg("--json")
        .env("VLENY_ENGINE_STATE_DIR", &state)
        .env("VLENY_ENDPOINT_PATH", &endpoint)
        .output()
        .expect("run doctor");
    drop(lock);
    assert_eq!(out.status.code(), Some(1));
    let report = parse_checks(&out.stdout);
    let lock_check = find_check(&report, "instance_lock");
    assert_eq!(lock_check["status"], "fail");
    assert!(lock_check["detail"].as_str().unwrap().contains("already using"), "{lock_check}");
    assert_eq!(find_check(&report, "endpoint")["status"], "ok");

    // After the lock is released the probe passes again.
    let out = doctor_cmd()
        .arg("doctor")
        .arg("--json")
        .env("VLENY_ENGINE_STATE_DIR", &state)
        .env("VLENY_ENDPOINT_PATH", &endpoint)
        .output()
        .expect("run doctor");
    let report = parse_checks(&out.stdout);
    assert_eq!(find_check(&report, "instance_lock")["status"], "ok");
}

#[test]
fn doctor_model_option_validates_package() {
    let dir = tempfile::tempdir().unwrap();
    let state = dir.path().join("state");
    std::fs::create_dir_all(&state).unwrap();
    let good = write_temp_file(dir.path(), "good.vlenym", &valid_package());
    let bad = build_package(&det_onnx(), &det_manifest(&"0".repeat(64)), zip::CompressionMethod::Zstd);
    let bad = write_temp_file(dir.path(), "bad.vlenym", &bad);

    let out = doctor_cmd()
        .arg("doctor")
        .arg("--json")
        .arg("--model")
        .arg(&good)
        .env("VLENY_ENGINE_STATE_DIR", &state)
        .env("VLENY_ENDPOINT_PATH", dir.path().join("engine-endpoint.json"))
        .output()
        .expect("run doctor");
    let report = parse_checks(&out.stdout);
    let model = find_check(&report, "model");
    assert_eq!(model["status"], "ok", "{model}");
    assert!(model["detail"].as_str().unwrap().contains("family=yolov8"));
    assert_eq!(model["data"]["sha256"], DET_SHA);

    let out = doctor_cmd()
        .arg("doctor")
        .arg("--json")
        .arg("--model")
        .arg(&bad)
        .env("VLENY_ENGINE_STATE_DIR", &state)
        .env("VLENY_ENDPOINT_PATH", dir.path().join("engine-endpoint.json"))
        .output()
        .expect("run doctor");
    assert_eq!(out.status.code(), Some(1));
    let report = parse_checks(&out.stdout);
    let model = find_check(&report, "model");
    assert_eq!(model["status"], "fail");
    assert!(model["detail"].as_str().unwrap().contains("PACKAGE_INVALID"), "{model}");
}
