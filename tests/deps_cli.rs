use std::process::Command;

fn run_deps(args: &[&str]) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_dlengine")).arg("deps").args(args).output().expect("failed to run dlengine deps")
}

#[test]
fn deps_json_and_text_outputs() {
    let out = run_deps(&["--json"]);
    assert_eq!(out.status.code(), Some(0), "stderr: {}", String::from_utf8_lossy(&out.stderr));
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).expect("json output");
    assert_eq!(v["onnx_runtime_version"], "1.32.0");
    assert_eq!(v["openvino_ep_version"], "1.9.0");
    let deps = v["dependencies"].as_array().expect("dependencies array");
    assert!(deps.iter().any(|d| d["id"] == "onnxruntime-gpu-cuda13"));
    assert!(deps.iter().any(|d| d["id"] == "openvino-ep"));
    for d in deps {
        assert!(d["url"].as_str().is_some_and(|u| u.starts_with("https://")));
        assert!(d["variants"].is_array());
    }

    let out = run_deps(&[]);
    assert_eq!(out.status.code(), Some(0));
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains("onnxruntime-gpu-cuda13"), "{text}");
    assert!(text.contains("https://developer.nvidia.com/cudnn"), "{text}");
}
