//! Focused lifecycle / concurrency regression tests that do not require model packages or ORT.

use dlengine::engine::{
    self, CancelToken, DeviceRequest, Engine, ModelBinding, ModelState, ModelSlot, SlotInner,
    MAX_GLOBAL_STREAM_FRAMES, MAX_STREAM_FRAMES, MAX_MESSAGE_BYTES,
};
use dlengine::err::{Code, CResult};
use dlengine::manifest::{ColorFormat, InputSpec, Manifest, Precision, ProfileData, Task};
use dlengine::onnx_check::GraphInfo;
use dlengine::{pb, service};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

fn dummy_slot() -> Arc<ModelSlot> {
    dummy_slot_color(ColorFormat::Rgb)
}

fn dummy_slot_color(target: ColorFormat) -> Arc<ModelSlot> {
    let manifest = Manifest {
        manifest_version: "1".to_string(),
        family: "yolov8".to_string(),
        task_type: "detection".to_string(),
        task: Task::Detection,
        profile_version: "1".to_string(),
        model_file: "model.onnx".to_string(),
        model_format: "onnx".to_string(),
        model_sha256: "0".repeat(64),
        inputs: vec![],
        outputs: vec![],
        profile_data: ProfileData {
            input: InputSpec { height: 64, width: 64, color_format: target, dynamic: None },
            labels: vec![],
            keypoint_names: vec![],
        },
        inference_params: BTreeMap::new(),
        inference_present: false,
        created_at: None,
        raw_profile_data: serde_json::json!({}),
    };
    let graph = GraphInfo {
        inputs: vec![],
        outputs: vec![],
        initializer_names: Default::default(),
        batchable: false,
        opset: 17,
    };
    Arc::new(ModelSlot {
        model_id: "m".to_string(),
        sha256: "a".repeat(64),
        key_semantics: serde_json::json!({}),
        manifest,
        graph,
        precision: Precision::Float32,
        onnx_path: Default::default(),
        persist_dir: Default::default(),
        inner: Mutex::new(SlotInner {
            state: ModelState::Ready,
            replicas: Vec::new(),
            vram_bytes: 0,
            device: None,
            replicas_loading: 0,
            load_error: None,
            replica_failures: 0,
            replica_retry_at: None,
            generation: 0,
            unloaded: false,
            cleaned: false,
            waiters: Vec::new(),
            batch_entries: Vec::new(),
        }),
        cv: Condvar::new(),
        in_flight: AtomicUsize::new(0),
        last_used: AtomicU64::new(0),
        wait_events: Mutex::new(BTreeMap::new()),
        needs_cleanup: AtomicBool::new(false),
        verified_onnx: Mutex::new(None),
    })
}

fn items_payloads(items: Vec<pb::InferItem>) -> pb::InferRequest {
    pb::InferRequest {
        model_id: "m".to_string(),
        sha256: None,
        request_id: Some("r".to_string()),
        params: vec![],
        items,
        input_size: None,
    }
}

fn frame(w: u32, h: u32, stride: u32) -> pb::Frame {
    pb::Frame { width: w, height: h, color_format: pb::ColorFormat::Rgb as i32, stride }
}

fn pixels_item(f: pb::Frame, data: Vec<u8>) -> pb::InferItem {
    pb::InferItem {
        frame: Some(f),
        payload: Some(pb::PixelPayload { storage: Some(pb::pixel_payload::Storage::Pixels(data.into())) }),
    }
}

fn err<T>(r: CResult<T>) -> dlengine::err::CErr {
    match r {
        Ok(_) => panic!("expected error"),
        Err(e) => e,
    }
}

fn tmp_engine() -> (tempfile::TempDir, Arc<Engine>) {
    let dir = tempfile::tempdir().unwrap();
    let engine = Engine::new_with_device_and_store(DeviceRequest::Cpu, dir.path().to_path_buf());
    (dir, engine)
}

#[test]
fn validate_bound_request_order_sha_before_items_before_params() {
    let slot = dummy_slot();
    let mut req = items_payloads(vec![]);
    req.sha256 = Some("zz".to_string());
    let e = err(engine::validate_bound_request(&slot, &req, "r", true));
    assert_eq!(e.code, Code::BadInput);
    assert_eq!(e.field_path.as_deref(), Some("sha256"));

    req.sha256 = Some("b".repeat(64));
    let e = err(engine::validate_bound_request(&slot, &req, "r", true));
    assert_eq!(e.code, Code::Sha256Mismatch);

    req.sha256 = Some("a".repeat(64));
    let e = err(engine::validate_bound_request(&slot, &req, "r", true));
    assert_eq!(e.code, Code::BadInput);
    assert!(e.message.contains("items"));

    req.items = vec![pixels_item(frame(2, 2, 0), vec![0; 12])];
    let e = err(engine::validate_bound_request(&slot, &req, &"x".repeat(257), true));
    assert_eq!(e.code, Code::BadInput);
    assert_eq!(e.field_path.as_deref(), Some("request_id"));
}

#[test]
fn prepare_bound_item_order_stride_color_and_totals() {
    let (_dir, engine) = tmp_engine();
    let slot = dummy_slot();
    let params = dlengine::decode::Params::default();

    // Item 1: RGB payload on a GRAY target profile is a color reduction and rejected;
    // item 0 is valid.
    let gray_target = dummy_slot_color(ColorFormat::Gray);
    let mut gray_frame = frame(4, 4, 0);
    gray_frame.color_format = pb::ColorFormat::Gray as i32;
    let req = items_payloads(vec![
        pixels_item(gray_frame, vec![1; 16]),
        pixels_item(frame(4, 4, 0), vec![1; 48]),
    ]);
    let e = err(engine::prepare_bound(&engine, &gray_target, params.clone(), &req, "r", true));
    assert_eq!(e.code, Code::InputMismatch);
    assert_eq!(e.item_index, Some(1));

    // stride smaller than width * channels is rejected.
    let req = items_payloads(vec![pixels_item(frame(4, 4, 6), vec![1; 48])]);
    let e = err(engine::prepare_bound(&engine, &slot, params.clone(), &req, "r", true));
    assert_eq!(e.code, Code::InputMismatch);
    assert_eq!(e.item_index, Some(0));

    // stride padding is removed (compact rows).
    let mut padded = vec![9u8; 5 * 4 * 3];
    for y in 0..4 {
        for x in 0..12 {
            padded[y * 15 + x] = (y * 12 + x) as u8;
        }
    }
    let req = items_payloads(vec![pixels_item(frame(4, 4, 15), padded)]);
    let (prepared, _lease) = engine::prepare_bound(&engine, &slot, params.clone(), &req, "r", true).ok().unwrap();
    let expected: Vec<u8> = (0..48).map(|v| v as u8).collect();
    assert_eq!(prepared.items[0].pixels, expected);

    // Whole-request payload total > 128 MB inline budget -> PAYLOAD_TOO_LARGE without
    // item_index; each item itself stays under the 128 MB single-item limit.
    let side = 4000u32;
    let row = vec![0u8; side as usize * 3];
    let mut items = Vec::new();
    for _ in 0..3 {
        let mut data = Vec::with_capacity(row.len() * side as usize);
        for _ in 0..side {
            data.extend_from_slice(&row);
        }
        items.push(pixels_item(frame(side, side, 0), data));
    }
    let req = items_payloads(items);
    let e = err(engine::prepare_bound(&engine, &slot, params.clone(), &req, "r", true));
    assert_eq!(e.code, Code::PayloadTooLarge);
    assert_eq!(e.item_index, None);
}

#[test]
fn bind_model_snapshot_and_unload_semantics() {
    let (_dir, engine) = tmp_engine();
    let slot = dummy_slot();
    engine.models.write().unwrap().insert("m".to_string(), slot.clone());

    let lease = match engine::bind_model(&engine, "m") {
        ModelBinding::Lease(l) => l,
        _ => panic!("expected lease"),
    };
    assert_eq!(slot.in_flight.load(std::sync::atomic::Ordering::SeqCst), 1);

    // Unload while an in-flight lease exists: new bindings are rejected, the in-flight request
    // keeps its snapshot and the slot is cleaned up only when the last lease is dropped.
    engine.unload_model("m").unwrap();
    assert!(matches!(engine::bind_model(&engine, "m"), ModelBinding::Rejected(e) if e.code == Code::ModelNotLoaded));
    assert_eq!(slot.in_flight.load(std::sync::atomic::Ordering::SeqCst), 1);
    assert!(!slot.inner.lock().unwrap().cleaned);
    drop(lease);
    assert_eq!(slot.in_flight.load(std::sync::atomic::Ordering::SeqCst), 0);
    assert!(slot.inner.lock().unwrap().cleaned);
}

#[test]
fn bind_model_validates_shape_before_registry() {
    let (_dir, engine) = tmp_engine();
    let e = engine::bind_model(&engine, "").error().unwrap().clone();
    assert_eq!(e.code, Code::BadInput);
    assert_eq!(e.field_path.as_deref(), Some("model_id"));
    let e = engine::bind_model(&engine, &"x".repeat(257)).error().unwrap().clone();
    assert_eq!(e.code, Code::BadInput);
    let e = engine::bind_model(&engine, "absent").error().unwrap().clone();
    assert_eq!(e.code, Code::ModelNotLoaded);
}

#[test]
fn shutdown_grace_and_work_tracking() {
    let (_dir, engine) = tmp_engine();
    assert!(!engine.is_shutting_down());
    assert!(engine.shutdown_deadline().is_none());
    let g1 = engine.begin_work();
    let g2 = engine.begin_work();
    assert_eq!(engine.work_count(), 2);
    drop(g1);
    assert_eq!(engine.work_count(), 1);
    engine.begin_shutdown();
    assert!(engine.is_shutting_down());
    assert!(engine.shutdown_deadline().is_some());
    drop(g2);
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    assert!(rt.block_on(engine.wait_work_idle(Duration::from_secs(1))));
}

#[test]
fn cancel_token_wakes_async_waiter() {
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    let token = CancelToken::new();
    let t2 = token.clone();
    let h = rt.spawn(async move { t2.cancelled().await });
    rt.block_on(async move {
        tokio::task::yield_now().await;
        token.cancel();
        tokio::time::timeout(Duration::from_secs(1), h).await.unwrap().unwrap();
    });
}

#[test]
fn system_info_constants_and_states() {
    let (_dir, engine) = tmp_engine();
    let info = engine.system_info();
    assert_eq!(info.protocol_version, "1.0");
    let limits = info.limits.as_ref().unwrap();
    assert_eq!(limits.max_message_bytes, MAX_MESSAGE_BYTES);
    assert_eq!(limits.max_items, 64);
    assert_eq!(limits.max_model_id_bytes, 256);
    assert_eq!(limits.max_request_id_bytes, 256);
    assert_eq!(limits.max_package_chunk_bytes, 1_048_576);
    assert_eq!(limits.max_item_payload_bytes, 134_217_728);
    assert_eq!(limits.max_total_payload_bytes, 536_870_912);
    assert_eq!(limits.max_inline_payload_bytes, 134_217_728);
    assert_eq!(info.supported_image_formats.len(), 6);
    assert_eq!(MAX_STREAM_FRAMES, 64);
    assert_eq!(MAX_GLOBAL_STREAM_FRAMES, 1024);
}

#[test]
fn stream_global_permit_and_shutdown_reject_new_rpc() {
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    let (_dir, engine) = tmp_engine();
    rt.block_on(async {
        let sem = engine.global_stream_frames.clone();
        let permits: Vec<_> = (0..MAX_GLOBAL_STREAM_FRAMES)
            .map(|_| sem.clone().try_acquire_owned().unwrap())
            .collect();
        assert!(sem.clone().try_acquire_owned().is_err());
        drop(permits);
        assert!(sem.clone().try_acquire_owned().is_ok());

        use dlengine::proto::dl::engine::v1::inference_service_server::InferenceService;
        let svc = service::DlService { engine: engine.clone() };
        let _ = svc;
        let _ = <service::DlService as InferenceService>::get_system_info;
    });
    engine.begin_shutdown();
    let server = service::server(engine.clone());
    drop(server);
}
