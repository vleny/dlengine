mod support;

use dlengine::pb;
use support::*;
use tonic::Code;

#[tokio::test]
async fn fp16_model_loads_on_cpu_and_reports_precision() {
    require_ort!();
    let case: serde_json::Value =
        serde_json::from_str(include_str!("../conformance/cases/vlenym/load-valid-detection-fp16.json")).unwrap();
    let pkg = hex::decode(case["input"]["package_hex"].as_str().expect("package_hex")).unwrap();
    let srv = TestServer::start().await;
    let mut c = srv.client().await;

    let resp = load_model_chunks(&mut c, "fp16", &pkg, 64).await.expect("load fp16 package");
    assert_eq!(resp.model_id, "fp16");
    wait_model_ready(&mut c, "fp16").await;

    let info = c.get_system_info(pb::GetSystemInfoRequest {}).await.unwrap().into_inner();
    assert!(info.supported_precisions.contains(&(pb::Precision::Float32 as i32)));
    assert!(info.supported_precisions.contains(&(pb::Precision::Float16 as i32)));
    let m = info.models.iter().find(|m| m.model_id == "fp16").expect("model listed");
    assert_eq!(m.precision, pb::Precision::Float16 as i32);
    assert_eq!(m.state, pb::ModelState::Ready as i32);

    let item = pixels_item(Some(frame(640, 640, pb::ColorFormat::Rgb, 640 * 3)), rgb_pixels(640, 640));
    let out = c.infer(infer_request("fp16", Some("req-fp16"), vec![item])).await.expect("infer fp16").into_inner();
    let r = unpack_ok(out);
    assert_eq!(r.results.len(), 1);

    srv.stop().await;
}

#[tokio::test]
async fn get_system_info_reports_fixed_fields() {
    require_ort!();
    let srv = TestServer::start().await;
    let mut c = srv.client().await;

    let info = c.get_system_info(pb::GetSystemInfoRequest {}).await.expect("get_system_info").into_inner();
    assert_eq!(info.engine_version, "dlengine-0.1.0");
    assert_eq!(info.protocol_version, "1.0");
    assert_eq!(info.backend, "ONNX Runtime");
    assert_eq!(info.device, "CPU");
    assert_eq!(info.vram_total_bytes, 0);
    assert_eq!(info.vram_used_bytes, 0);
    assert!(info.models.is_empty());
    assert_eq!(info.supported_image_formats, vec![1, 2, 3, 4, 5, 6]);

    let l = info.limits.expect("limits");
    assert_eq!(l.max_items, 64);
    assert_eq!(l.max_model_id_bytes, 256);
    assert_eq!(l.max_request_id_bytes, 256);
    assert_eq!(l.max_package_chunk_bytes, 1_048_576);
    assert_eq!(l.max_item_payload_bytes, 134_217_728);
    assert_eq!(l.max_total_payload_bytes, 536_870_912);
    assert_eq!(l.max_inline_payload_bytes, 134_217_728);
    assert_eq!(l.max_message_bytes, 135_266_304);

    srv.stop().await;
}

#[tokio::test]
async fn load_model_from_path_then_infer_and_unload() {
    require_ort!();
    let srv = TestServer::start().await;
    let mut c = srv.client().await;

    let pkgs = tempfile::tempdir().unwrap();
    let path = write_temp_file(pkgs.path(), "det.vlenym", &valid_package());
    let resp = load_model_path(&mut c, "det", path.to_str().unwrap()).await.expect("load path");
    assert_eq!(resp.model_id, "det");
    assert_eq!(resp.sha256, DET_SHA);
    assert_eq!(resp.family, "yolov8");
    assert_eq!(resp.task_type, pb::TaskType::Detection as i32);
    assert_eq!(resp.profile_version, "1.0");
    assert!(!resp.params.is_empty(), "detection profile declares params");

    wait_model_ready(&mut c, "det").await;

    let info = c.get_system_info(pb::GetSystemInfoRequest {}).await.unwrap().into_inner();
    let m = info.models.iter().find(|m| m.model_id == "det").expect("model listed");
    assert_eq!(m.sha256, DET_SHA);
    assert_eq!(m.state, pb::ModelState::Ready as i32);
    assert!(m.last_error.is_none());

    let req = infer_request("det", Some("req-1"), vec![valid_item()]);
    let out = c.infer(req).await.expect("infer").into_inner();
    assert_eq!(out.request_id, "req-1");
    let r = unpack_ok(out);
    assert_eq!(r.results.len(), 1);
    assert!(r.timing.is_some());
    assert_eq!(r.results[0].detections.len(), 2);

    unload(&mut c, "det").await.expect("unload");
    let info = c.get_system_info(pb::GetSystemInfoRequest {}).await.unwrap().into_inner();
    assert!(info.models.is_empty(), "unloaded model removed from list");

    let req = infer_request("det", Some("req-2"), vec![valid_item()]);
    let st = c.infer(req).await.expect_err("model not loaded");
    assert_engine_error(&st, pb::ErrorCode::ModelNotLoaded, Code::FailedPrecondition, "is not loaded");

    srv.stop().await;
}

#[tokio::test]
async fn load_model_from_chunks_multi_chunk() {
    require_ort!();
    let srv = TestServer::start().await;
    let mut c = srv.client().await;

    let pkg = valid_package();
    // Force multiple chunks by using a small chunk size.
    let resp = load_model_chunks(&mut c, "chunked", &pkg, 100).await.expect("load chunks");
    assert_eq!(resp.model_id, "chunked");
    assert_eq!(resp.sha256, DET_SHA);
    wait_model_ready(&mut c, "chunked").await;

    let out = c.infer(infer_request("chunked", None, vec![valid_item()])).await.expect("infer").into_inner();
    assert_eq!(out.request_id, "");
    let r = unpack_ok(out);
    assert_eq!(r.results[0].detections.len(), 2);

    srv.stop().await;
}

#[tokio::test]
async fn inspect_model_path_and_chunk() {
    require_ort!();
    let srv = TestServer::start().await;
    let mut c = srv.client().await;

    let pkgs = tempfile::tempdir().unwrap();
    let path = write_temp_file(pkgs.path(), "det.vlenym", &valid_package());

    let r = c
        .inspect_model(stream_of(vec![inspect_req_path(path.to_str().unwrap())]))
        .await
        .expect("inspect path")
        .into_inner();
    assert_eq!(r.family, "yolov8");
    assert_eq!(r.task_type, pb::TaskType::Detection as i32);
    assert_eq!(r.profile_version, "1.0");

    let pkg = valid_package();
    let chunks: Vec<pb::InspectModelRequest> = pkg.chunks(500).map(|s| inspect_req_chunk(s.to_vec())).collect();
    let r = c.inspect_model(stream_of(chunks)).await.expect("inspect chunks").into_inner();
    assert_eq!(r.family, "yolov8");
    assert_eq!(r.task_type, pb::TaskType::Detection as i32);
    assert_eq!(r.profile_version, "1.0");

    // Inspect must not register the model.
    let info = c.get_system_info(pb::GetSystemInfoRequest {}).await.unwrap().into_inner();
    assert!(info.models.is_empty());

    srv.stop().await;
}

#[tokio::test]
async fn load_model_rejects_invalid_packages_and_inputs() {
    require_ort!();
    let srv = TestServer::start().await;
    let mut c = srv.client().await;

    // Empty stream.
    let st = c.load_model(stream_of(Vec::<pb::LoadModelRequest>::new())).await.expect_err("empty stream");
    assert_engine_error(&st, pb::ErrorCode::BadInput, Code::InvalidArgument, "empty LoadModel stream");

    // Missing source.
    let st = c
        .load_model(stream_of(vec![pb::LoadModelRequest { model_id: "x".into(), source: None }]))
        .await
        .expect_err("missing source");
    assert_engine_error(&st, pb::ErrorCode::BadInput, Code::InvalidArgument, "source is not set");

    // Empty model_id.
    let st = c
        .load_model(stream_of(vec![pb::LoadModelRequest {
            model_id: String::new(),
            source: Some(pb::load_model_request::Source::Path("x.vlenym".into())),
        }]))
        .await
        .expect_err("empty model_id");
    assert_engine_error(&st, pb::ErrorCode::BadInput, Code::InvalidArgument, "model_id must be non-empty");

    // Empty path.
    let st = c
        .load_model(stream_of(vec![load_req_path("x", "")]))
        .await
        .expect_err("empty path");
    assert_engine_error(&st, pb::ErrorCode::BadInput, Code::InvalidArgument, "path must be non-empty");

    // Nonexistent path.
    let st = c
        .load_model(stream_of(vec![load_req_path("x", "Z:/no/such/file.vlenym")]))
        .await
        .expect_err("missing path");
    assert_engine_error(&st, pb::ErrorCode::PackageInvalid, Code::InvalidArgument, "cannot read path");

    // Multiple messages with path source.
    let st = c
        .load_model(stream_of(vec![load_req_path("x", "a.vlenym"), load_req_path("x", "b.vlenym")]))
        .await
        .expect_err("multiple path messages");
    assert_engine_error(&st, pb::ErrorCode::BadInput, Code::InvalidArgument, "multiple messages with path source");

    // Empty chunk.
    let st = c
        .load_model(stream_of(vec![load_req_chunk("x", Vec::new())]))
        .await
        .expect_err("empty chunk");
    assert_engine_error(
        &st,
        pb::ErrorCode::BadInput,
        Code::InvalidArgument,
        "package_chunk data must be 1..1MB",
    );

    // Oversized chunk.
    let big = vec![0u8; dlengine::engine::MAX_PACKAGE_CHUNK_BYTES + 1];
    let st = c
        .load_model(stream_of(vec![load_req_chunk("x", big)]))
        .await
        .expect_err("oversized chunk");
    assert_engine_error(
        &st,
        pb::ErrorCode::BadInput,
        Code::InvalidArgument,
        "package_chunk data must be 1..1MB",
    );

    // model_id differs between messages.
    let pkg = valid_package();
    let st = c
        .load_model(stream_of(vec![load_req_chunk("a", pkg[..10].to_vec()), load_req_chunk("b", pkg[10..].to_vec())]))
        .await
        .expect_err("model_id mismatch");
    assert_engine_error(
        &st,
        pb::ErrorCode::BadInput,
        Code::InvalidArgument,
        "model_id differs between stream messages",
    );

    // Mixed source branch (chunk then path).
    let st = c
        .load_model(stream_of(vec![load_req_path("m", "a.vlenym"), load_req_chunk("m", pkg.clone())]))
        .await
        .expect_err("mixed branches");
    assert_engine_error(&st, pb::ErrorCode::BadInput, Code::InvalidArgument, "multiple messages with path source");
    let st = c
        .load_model(stream_of(vec![load_req_chunk("m", pkg.clone()), load_req_path("m", "a.vlenym")]))
        .await
        .expect_err("mixed branches");
    assert_engine_error(
        &st,
        pb::ErrorCode::BadInput,
        Code::InvalidArgument,
        "mixed or missing source branch in stream",
    );

    // Not a ZIP.
    let st = load_model_bytes(&mut c, "badzip", b"this is not a zip archive").await.expect_err("not zip");
    assert_engine_error(&st, pb::ErrorCode::PackageInvalid, Code::InvalidArgument, "not a valid ZIP archive");

    // Malformed model.onnx inside a valid manifest.
    let malformed = build_package(b"not onnx", &det_manifest(&sha256_hex(b"not onnx")), zip::CompressionMethod::Zstd);
    let st = load_model_bytes(&mut c, "badonnx", &malformed).await.expect_err("malformed onnx");
    assert_engine_error(&st, pb::ErrorCode::PackageInvalid, Code::InvalidArgument, "");

    srv.stop().await;
}

#[tokio::test]
async fn load_model_same_id_idempotency_and_conflict() {
    require_ort!();
    let srv = TestServer::start().await;
    let mut c = srv.client().await;

    let pkgs = tempfile::tempdir().unwrap();
    let path = write_temp_file(pkgs.path(), "det.vlenym", &valid_package());
    let r1 = load_model_path(&mut c, "det", path.to_str().unwrap()).await.expect("first load");
    let r2 = load_model_path(&mut c, "det", path.to_str().unwrap()).await.expect("same id same package is idempotent");
    assert_eq!(r1.sha256, r2.sha256);
    wait_model_ready(&mut c, "det").await;

    // Different package (different sha) under the same id conflicts.
    // Keep the ONNX valid so the engine reaches the id conflict check rather than rejecting the package.
    let mut alt_onnx = det_onnx();
    let pos = alt_onnx.windows(9).position(|w| w == b"const_out").expect("fixture node name");
    alt_onnx[pos + 8] = b'x';
    let alt = build_package(&alt_onnx, &det_manifest(&sha256_hex(&alt_onnx)), zip::CompressionMethod::Zstd);
    let st = load_model_bytes(&mut c, "det", &alt).await.expect_err("conflict");
    assert_engine_error(&st, pb::ErrorCode::ModelIdConflict, Code::AlreadyExists, "already registered");

    // The original model remains usable.
    let out = c.infer(infer_request("det", None, vec![valid_item()])).await.expect("infer");
    assert_eq!(unpack_ok(out.into_inner()).results.len(), 1);

    srv.stop().await;
}
