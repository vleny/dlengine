use std::path::PathBuf;
use std::process::Command;

#[test]
fn all_vendored_cases_pass() {
    let cases = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("conformance")
        .join("cases");
    let output = Command::new(env!("CARGO_BIN_EXE_vleny-conformance"))
        .arg("--cases")
        .arg(&cases)
        .arg("--json")
        .output()
        .expect("failed to run vleny-conformance");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success(),
        "vleny-conformance exited with {:?}\nstdout:\n{stdout}\nstderr:\n{stderr}",
        output.status
    );
    let report: serde_json::Value =
        serde_json::from_str(&stdout).expect("stdout must be a JSON report");
    let total = report["total"].as_u64().expect("total must be a number");
    let passed = report["passed"].as_u64().expect("passed must be a number");
    let failed = report["failed"].as_u64().expect("failed must be a number");
    assert!(total > 0, "expected at least one vendored case");
    assert_eq!(failed, 0, "expected zero failures, got {failed}:\n{stdout}");
    assert_eq!(passed, total, "passed must equal total");
}
