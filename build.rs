fn main() {
    let protoc = std::env::var_os("VLENY_PROTOC")
        .filter(|v| !v.is_empty())
        .map(std::path::PathBuf::from)
        .or_else(|| protoc_bin_vendored::protoc_bin_path().ok())
        .unwrap_or_else(|| std::path::PathBuf::from("protoc"));
    let protos = [
        "proto/google/protobuf/any.proto",
        "proto/google/rpc/status.proto",
        "proto/dl/engine/v1/inference.proto",
        "proto/onnx/onnx.proto",
    ];
    for p in &protos {
        println!("cargo:rerun-if-changed={p}");
    }
    println!("cargo:rerun-if-env-changed=VLENY_PROTOC");
    let mut config = tonic_prost_build::Config::new();
    config.protoc_executable(protoc);
    tonic_prost_build::configure()
        .build_server(true)
        .build_client(true)
        .compile_with_config(config, &protos, &["proto"])
        .expect("compile protos");
}
