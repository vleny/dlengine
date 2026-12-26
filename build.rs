fn main() {
    let protoc = ["VLENY_PROTOC", "PROTOC"]
        .iter()
        .find_map(|name| {
            std::env::var_os(name)
                .filter(|v| !v.is_empty())
                .map(std::path::PathBuf::from)
        })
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
    println!("cargo:rerun-if-env-changed=PROTOC");
    let mut config = tonic_prost_build::Config::new();
    config.protoc_executable(protoc);
    // Large byte payloads are generated as Bytes so prost/tonic can slice them out of the
    // decoded request buffer (BytesMut::copy_to_bytes) without an extra copy per field.
    config.bytes([
        ".onnx.TensorProto.raw_data",
        ".dl.engine.v1.ModelPackageChunk.data",
        ".dl.engine.v1.EncodedImage.data",
        ".dl.engine.v1.PixelPayload.pixels",
        ".dl.engine.v1.Detection.mask_rle",
    ]);
    tonic_prost_build::configure()
        .build_server(true)
        .build_client(true)
        .compile_with_config(config, &protos, &["proto"])
        .expect("compile protos");
}
