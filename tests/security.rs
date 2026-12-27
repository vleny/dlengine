//! Offline boundary/security tests for the modules hardened in this change:
//! `err`, `onnx_check`, `shm`, `instance` and `cli`.

use dlengine::err::{CErr, Code};
use dlengine::manifest::validate_manifest_value;
use dlengine::onnx_check::parse_onnx;
use dlengine::proto::onnx as onnx_pb;
use dlengine::shm::{self, register_pool, ShmRegistry, MAX_SHM_SESSIONS};
use prost::Message;
use prost_types::Any;
use serde_json::json;
#[cfg(unix)]
use std::path::Path;

// ---------------- err.rs ----------------

#[test]
fn error_codes_map_to_expected_grpc_codes() {
    use tonic::Code as G;
    let cases = [
        (Code::ModelNotLoaded, G::FailedPrecondition),
        (Code::Sha256Mismatch, G::FailedPrecondition),
        (Code::ModelFailed, G::FailedPrecondition),
        (Code::ModelIdConflict, G::AlreadyExists),
        (Code::CollectionConflict, G::AlreadyExists),
        (Code::UnknownProfile, G::NotFound),
        (Code::UnsupportedProfile, G::FailedPrecondition),
        (Code::UnsupportedOpset, G::FailedPrecondition),
        (Code::CollectionNotFound, G::NotFound),
        (Code::PackageInvalid, G::InvalidArgument),
        (Code::InputMismatch, G::InvalidArgument),
        (Code::BadInput, G::InvalidArgument),
        (Code::PayloadTooLarge, G::ResourceExhausted),
        (Code::EngineUnavailable, G::Unavailable),
    ];
    for (code, grpc) in cases {
        let err = CErr::new(code, "boom");
        let status = err.to_status("req-1");
        assert_eq!(status.code(), grpc, "{code:?}");
        let details = status.details();
        let rpc: dlengine::proto::google::rpc::Status =
            <dlengine::proto::google::rpc::Status as Message>::decode(details).expect("rpc status decodes");
        assert_eq!(rpc.code, grpc as i32, "{code:?}");
        assert_eq!(rpc.message, "boom");
        assert_eq!(rpc.details.len(), 1);
        let any = &rpc.details[0];
        assert_eq!(any.type_url, "type.googleapis.com/dl.engine.v1.EngineError");
        let ee = dlengine::pb::EngineError::decode(any.value.as_slice()).expect("EngineError decodes");
        assert_eq!(ee.code, code.proto() as i32, "{code:?}");
        assert_eq!(ee.message, "boom");
        assert_eq!(ee.request_id, "req-1");
        assert_eq!(ee.item_index, None);
    }
}

#[test]
fn error_item_index_and_request_id_roundtrip() {
    let err = CErr::input_item(7, "bad item");
    let status = err.to_status("");
    let rpc = <dlengine::proto::google::rpc::Status as Message>::decode(status.details()).unwrap();
    let any = &rpc.details[0];
    let ee = dlengine::pb::EngineError::decode(any.value.as_slice()).unwrap();
    assert_eq!(ee.item_index, Some(7));
    assert_eq!(ee.request_id, "");
    assert_eq!(ee.code, dlengine::pb::ErrorCode::InputMismatch as i32);
    assert_eq!(status.code(), tonic::Code::InvalidArgument);
    // `Any` packing keeps type_url and value length consistent.
    let any: Any = rpc.details[0].clone();
    assert_eq!(any.value.len(), ee.encoded_len());
}

// ---------------- onnx_check.rs ----------------

const H: i64 = 640;
const W: i64 = 640;

fn vi_tensor(name: &str, dims: &[i64], dynamic_batch: bool) -> onnx_pb::ValueInfoProto {
    use onnx_pb::tensor_shape_proto::{dimension::Value, Dimension};
    let dims_iter = std::iter::once(if dynamic_batch { None } else { Some(1) })
        .chain(dims.iter().copied().map(Some));
    let dim = dims_iter
        .map(|d| Dimension {
            denotation: None,
            value: match d {
                Some(v) => Some(Value::DimValue(v)),
                None => Some(Value::DimParam("batch".to_string())),
            },
        })
        .collect();
    onnx_pb::ValueInfoProto {
        name: Some(name.to_string()),
        r#type: Some(onnx_pb::TypeProto {
            denotation: None,
            value: Some(onnx_pb::type_proto::Value::TensorType(onnx_pb::type_proto::Tensor {
                elem_type: Some(1),
                shape: Some(onnx_pb::TensorShapeProto { dim }),
            })),
        }),
        doc_string: None,
        metadata_props: Vec::new(),
    }
}

fn tensor(
    name: &str,
    data_location: Option<i32>,
    external_data: Vec<onnx_pb::StringStringEntryProto>,
) -> onnx_pb::TensorProto {
    onnx_pb::TensorProto {
        dims: vec![1],
        data_type: Some(1),
        segment: None,
        float_data: vec![0.0],
        int32_data: Vec::new(),
        string_data: Vec::new(),
        int64_data: Vec::new(),
        name: Some(name.to_string()),
        doc_string: None,
        raw_data: None,
        external_data,
        data_location,
        double_data: Vec::new(),
        uint64_data: Vec::new(),
        metadata_props: Vec::new(),
    }
}

fn base_model() -> onnx_pb::ModelProto {
    let graph = onnx_pb::GraphProto {
        node: Vec::new(),
        name: Some("g".to_string()),
        initializer: Vec::new(),
        sparse_initializer: Vec::new(),
        doc_string: None,
        input: vec![vi_tensor("images", &[3, H, W], true)],
        output: vec![vi_tensor("output0", &[4 + 2, 8400], true)],
        value_info: Vec::new(),
        quantization_annotation: Vec::new(),
        metadata_props: Vec::new(),
    };
    onnx_pb::ModelProto {
        ir_version: Some(7),
        opset_import: vec![onnx_pb::OperatorSetIdProto { domain: Some(String::new()), version: Some(17) }],
        producer_name: None,
        producer_version: None,
        domain: None,
        model_version: None,
        doc_string: None,
        graph: Some(graph),
        metadata_props: Vec::new(),
        training_info: Vec::new(),
        functions: Vec::new(),
    }
}

fn detection_manifest() -> dlengine::manifest::Manifest {
    let root = json!({
        "manifest_version": "1.0",
        "family": "yolov8",
        "task_type": "detection",
        "profile_version": "1.0",
        "model": {"file": "model.onnx", "format": "onnx", "sha256": "0".repeat(64)},
        "bindings": {
            "inputs": [{"role": "image", "name": "images"}],
            "outputs": [{"role": "detections", "name": "output0"}]
        },
        "profile_data": {
            "input": {"height": H, "width": W, "color_format": "RGB"},
            "labels": ["a", "b"]
        }
    });
    validate_manifest_value(&root).expect("test manifest must be valid")
}

fn encode(model: &onnx_pb::ModelProto) -> Vec<u8> {
    let mut buf = Vec::new();
    model.encode(&mut buf).unwrap();
    buf
}

fn parse_err(model: &onnx_pb::ModelProto, manifest: &dlengine::manifest::Manifest) -> CErr {
    parse_onnx(&encode(model), manifest).expect_err("model must be rejected")
}

#[test]
fn default_opset_accepts_1_through_21_and_rejects_outside() {
    let manifest = detection_manifest();
    for v in [1i64, 17, 21] {
        let mut m = base_model();
        m.opset_import[0].version = Some(v);
        let g = parse_onnx(&encode(&m), &manifest).expect("opset in range must be accepted");
        assert_eq!(g.opset, v);
    }
    for v in [0i64, -1] {
        let mut m = base_model();
        m.opset_import[0].version = Some(v);
        let err = parse_err(&m, &manifest);
        assert_eq!(err.code, Code::PackageInvalid, "opset {v}");
        assert_eq!(err.field_path.as_deref(), Some("model.onnx"), "opset {v}");
    }
    for v in [22i64, 23, 99] {
        let mut m = base_model();
        m.opset_import[0].version = Some(v);
        let err = parse_err(&m, &manifest);
        assert_eq!(err.code, Code::UnsupportedOpset, "opset {v}");
        assert_eq!(err.field_path.as_deref(), Some("model.onnx"), "opset {v}");
    }
}

#[test]
fn default_opset_missing_or_duplicate_rejected_and_ai_onnx_domain_accepted() {
    let manifest = detection_manifest();
    let mut m = base_model();
    m.opset_import.clear();
    assert_eq!(parse_err(&m, &manifest).code, Code::PackageInvalid);

    let mut m = base_model();
    m.opset_import.push(onnx_pb::OperatorSetIdProto { domain: Some("ai.onnx".into()), version: Some(13) });
    assert_eq!(parse_err(&m, &manifest).code, Code::PackageInvalid);

    // ai.onnx alone is the default domain.
    let mut m = base_model();
    m.opset_import = vec![onnx_pb::OperatorSetIdProto { domain: Some("ai.onnx".into()), version: Some(13) }];
    assert_eq!(parse_onnx(&encode(&m), &manifest).unwrap().opset, 13);

    // Custom domains do not affect default-domain validation.
    let mut m = base_model();
    m.opset_import.push(onnx_pb::OperatorSetIdProto { domain: Some("com.example".into()), version: Some(99) });
    assert_eq!(parse_onnx(&encode(&m), &manifest).unwrap().opset, 17);

    // Domain omitted entirely (None) counts as the default domain.
    let mut m = base_model();
    m.opset_import = vec![onnx_pb::OperatorSetIdProto { domain: None, version: Some(11) }];
    assert_eq!(parse_onnx(&encode(&m), &manifest).unwrap().opset, 11);
}

#[test]
fn external_data_rejected_in_main_graph_attributes_subgraphs_functions_and_training() {
    let manifest = detection_manifest();

    // Main graph initializer with data_location EXTERNAL.
    let mut m = base_model();
    m.graph.as_mut().unwrap().initializer.push(tensor("w", Some(1), Vec::new()));
    assert!(is_external_reject(parse_err(&m, &manifest)));

    // External data list present while data_location is default/unset.
    let mut m = base_model();
    m.graph.as_mut().unwrap().initializer.push(tensor("w", None, ondnn_entry()));
    assert!(is_external_reject(parse_err(&m, &manifest)));

    let mut m = base_model();
    m.graph.as_mut().unwrap().initializer.push(tensor("w", Some(0), ondnn_entry()));
    assert!(is_external_reject(parse_err(&m, &manifest)));

    // Unknown data_location value is also rejected.
    let mut m = base_model();
    m.graph.as_mut().unwrap().initializer.push(tensor("w", Some(7), Vec::new()));
    assert!(is_external_reject(parse_err(&m, &manifest)));

    // Sparse initializer values.
    let mut m = base_model();
    m.graph.as_mut().unwrap().sparse_initializer.push(onnx_pb::SparseTensorProto {
        values: Some(tensor("v", Some(1), Vec::new())),
        indices: None,
        dims: vec![1],
    });
    assert!(is_external_reject(parse_err(&m, &manifest)));

    // Node attribute tensor.
    let mut m = base_model();
    m.graph.as_mut().unwrap().node.push(node_with_attr(onnx_pb::AttributeProto {
        t: Some(tensor("t", Some(1), Vec::new())),
        ..Default::default()
    }));
    assert!(is_external_reject(parse_err(&m, &manifest)));

    // Nested subgraph inside a node attribute.
    let mut m = base_model();
    let mut sub = onnx_pb::GraphProto::default();
    sub.initializer.push(tensor("s", Some(1), Vec::new()));
    m.graph.as_mut().unwrap().node.push(node_with_attr(onnx_pb::AttributeProto {
        g: Some(sub),
        ..Default::default()
    }));
    assert!(is_external_reject(parse_err(&m, &manifest)));

    // Training info graph.
    let mut m = base_model();
    let mut tg = onnx_pb::GraphProto::default();
    tg.initializer.push(tensor("t", Some(1), Vec::new()));
    m.training_info.push(onnx_pb::TrainingInfoProto {
        initialization: Some(tg),
        ..Default::default()
    });
    assert!(is_external_reject(parse_err(&m, &manifest)));

    // Function attribute proto.
    let mut m = base_model();
    m.functions.push(onnx_pb::FunctionProto {
        attribute_proto: vec![onnx_pb::AttributeProto {
            t: Some(tensor("ft", Some(1), Vec::new())),
            ..Default::default()
        }],
        ..Default::default()
    });
    assert!(is_external_reject(parse_err(&m, &manifest)));
}

fn ondnn_entry() -> Vec<onnx_pb::StringStringEntryProto> {
    vec![onnx_pb::StringStringEntryProto {
        key: Some("location".to_string()),
        value: Some("weights.bin".to_string()),
    }]
}

fn node_with_attr(attr: onnx_pb::AttributeProto) -> onnx_pb::NodeProto {
    onnx_pb::NodeProto {
        attribute: vec![attr],
        op_type: Some("Constant".to_string()),
        ..Default::default()
    }
}

fn is_external_reject(err: CErr) -> bool {
    err.code == Code::PackageInvalid
        && err.field_path.as_deref() == Some("model.onnx")
        && err.message.contains("external data")
}

#[test]
fn malformed_or_truncated_onnx_is_package_invalid_without_panic() {
    let manifest = detection_manifest();
    for bytes in [vec![], vec![0xff, 0xff, 0xff], vec![0x08], vec![0x0a, 0x7f, 0x00]] {
        let err = parse_onnx(&bytes, &manifest).expect_err("malformed input must be rejected");
        assert_eq!(err.code, Code::PackageInvalid);
        assert_eq!(err.field_path.as_deref(), Some("model.onnx"));
    }
    // A model with no graph.
    let mut m = base_model();
    m.graph = None;
    assert_eq!(parse_err(&m, &manifest).code, Code::PackageInvalid);
}

#[test]
fn initializer_shadowing_input_is_not_treated_as_graph_input() {
    let manifest = detection_manifest();
    let mut m = base_model();
    let graph = m.graph.as_mut().unwrap();
    graph.input.push(vi_tensor("const_w", &[1], false));
    graph.initializer.push(tensor("const_w", None, Vec::new()));
    let g = parse_onnx(&encode(&m), &manifest).expect("initializer input must be excluded");
    assert_eq!(g.inputs.len(), 1);
    assert_eq!(g.inputs[0].name, "images");
    assert!(g.batchable);
    assert!(g.initializer_names.contains("const_w"));
}

// ---------------- shm.rs ----------------

#[test]
fn shm_register_pool_argument_validation() {
    let mut reg = ShmRegistry::new();
    let cases = [
        ("", 1u32, 1u64, true, "non-empty"),
        (&"x".repeat(257)[..], 1, 1, true, "pool_name"),
        ("pool", 0, 1, true, "slot_count"),
        ("pool", 65, 1, true, "slot_count"),
        ("pool", 1, 0, true, "slot_size"),
        ("pool", 1, 134_217_729, true, "slot_size"),
        ("bad\0name", 1, 1, true, "invalid pool name"),
        ("dlengine-no-such-pool-xyz", 1, 1, true, "failed"),
    ];
    for (name, count, size, same_machine, needle) in cases {
        let err = register_pool(&mut reg, name, count, size, same_machine).expect_err("must reject");
        assert_eq!(err.code, Code::BadInput, "case {needle}");
        assert!(err.message.contains(needle), "message `{}` lacks `{needle}`", err.message);
    }
    // Non-same-machine rejection is also BAD_INPUT and checked before opening any object.
    let err = register_pool(&mut reg, "dlengine-no-such-pool-xyz", 1, 1, false).expect_err("must reject");
    assert_eq!(err.code, Code::BadInput);
    assert!(err.message.contains("same-machine"), "{}", err.message);
    assert!(reg.sessions.is_empty());
}

#[test]
fn shm_capacity_limit_is_bad_input_and_does_not_create_a_session() {
    let mut reg = ShmRegistry::new();
    for i in 0..MAX_SHM_SESSIONS {
        let id = format!("s{i}");
        reg.sessions.insert(
            id.clone(),
            shm::ShmSession {
                session_id: id,
                pools: Default::default(),
                idle_since: std::time::Instant::now(),
                in_use: std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            },
        );
    }
    let err = register_pool(&mut reg, "does-not-matter", 1, 1, true).expect_err("capacity must reject");
    assert_eq!(err.code, Code::BadInput);
    assert_eq!(reg.sessions.len(), MAX_SHM_SESSIONS);
}

#[test]
fn shm_expire_keeps_in_use_sessions_and_expires_idle_ones() {
    let mut reg = ShmRegistry::new();
    reg.session_timeout = std::time::Duration::from_millis(1);
    let make = |id: &str, in_use: bool| shm::ShmSession {
        session_id: id.to_string(),
        pools: Default::default(),
        idle_since: std::time::Instant::now() - std::time::Duration::from_millis(50),
        in_use: std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(usize::from(in_use))),
    };
    reg.sessions.insert("idle".into(), make("idle", false));
    reg.sessions.insert("busy".into(), make("busy", true));
    reg.expire();
    assert!(!reg.sessions.contains_key("idle"));
    assert!(reg.sessions.contains_key("busy"));
}

#[test]
fn shm_new_session_id_is_128_bit_hex_and_unique() {
    let a = ShmRegistry::new_session_id();
    let b = ShmRegistry::new_session_id();
    assert_eq!(a.len(), 32);
    assert!(a.bytes().all(|c| c.is_ascii_hexdigit()));
    assert_ne!(a, b);
}

fn unique_pool_name(tag: &str) -> String {
    format!("dlengine-sec-{tag}-{}-{}", std::process::id(), ShmRegistry::new_session_id())
}

#[cfg(unix)]
mod shm_os {
    use std::ffi::CString;

    pub struct Object {
        cname: CString,
    }

    impl Object {
        pub fn create(name: &str, size: usize, fill: &[u8]) -> Object {
            let cname = CString::new(name).unwrap();
            let fd = unsafe { libc::shm_open(cname.as_ptr(), libc::O_CREAT | libc::O_EXCL | libc::O_RDWR, 0o600) };
            assert!(fd >= 0, "shm_open failed: {}", std::io::Error::last_os_error());
            assert_eq!(unsafe { libc::ftruncate(fd, size as libc::off_t) }, 0);
            let mut done = 0usize;
            while done < fill.len() {
                let n = unsafe { libc::write(fd, fill[done..].as_ptr() as *const _, fill.len() - done) };
                assert!(n > 0, "write failed: {}", std::io::Error::last_os_error());
                done += n as usize;
            }
            unsafe { libc::close(fd) };
            Object { cname }
        }
    }

    impl Drop for Object {
        fn drop(&mut self) {
            unsafe { libc::shm_unlink(self.cname.as_ptr()) };
        }
    }
}

#[cfg(windows)]
mod shm_os {
    use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::System::Memory::{CreateFileMappingW, PAGE_READWRITE};

    pub struct Object {
        handle: *mut core::ffi::c_void,
    }

    unsafe impl Send for Object {}

    impl Object {
        pub fn create(name: &str, size: usize, fill: &[u8]) -> Object {
            let wide: Vec<u16> = name.encode_utf16().chain(std::iter::once(0)).collect();
            let handle = unsafe {
                CreateFileMappingW(
                    INVALID_HANDLE_VALUE,
                    std::ptr::null(),
                    PAGE_READWRITE,
                    (size >> 32) as u32,
                    (size & 0xffff_ffff) as u32,
                    wide.as_ptr(),
                )
            };
            assert!(!handle.is_null(), "CreateFileMappingW failed: {}", std::io::Error::last_os_error());
            if !fill.is_empty() {
                let view = unsafe {
                    windows_sys::Win32::System::Memory::MapViewOfFile(
                        handle,
                        windows_sys::Win32::System::Memory::FILE_MAP_WRITE,
                        0,
                        0,
                        fill.len(),
                    )
                };
                assert!(!view.Value.is_null(), "MapViewOfFile failed: {}", std::io::Error::last_os_error());
                unsafe {
                    std::ptr::copy_nonoverlapping(fill.as_ptr(), view.Value as *mut u8, fill.len());
                    windows_sys::Win32::System::Memory::UnmapViewOfFile(view);
                }
            }
            Object { handle }
        }
    }

    impl Drop for Object {
        fn drop(&mut self) {
            unsafe { CloseHandle(self.handle) };
        }
    }
}

#[test]
fn shm_register_pool_maps_and_reads_existing_object() {
    let payload: Vec<u8> = (0u8..64).collect();
    let name = unique_pool_name("ok");
    let obj = shm_os::Object::create(&name, 64, &payload);
    let mut reg = ShmRegistry::new();
    let sid = register_pool(&mut reg, &name, 1, 64, true).expect("pool must register");
    let session = reg.sessions.get(&sid).expect("session must exist");
    let pool = session.pools.get(&name).expect("pool must be recorded");
    assert_eq!(pool.slot_count, 1);
    assert_eq!(pool.slot_size, 64);
    let mut out = Vec::new();
    assert_eq!(pool.mapped.read_into(0, 64, &mut out), Some(()));
    assert_eq!(out, payload);
    // Out-of-range reads fail instead of reading past the mapping.
    assert!(pool.mapped.read_into(usize::MAX, 1, &mut out).is_none());
    drop(obj);
    // Unlinking/removing the backing object while registered does not panic.
    let mut after = Vec::new();
    let _ = pool.mapped.read_into(0, 64, &mut after);
}

#[test]
fn shm_register_pool_rejects_object_smaller_than_requested() {
    let name = unique_pool_name("small");
    // 64-byte object; ask for 4097 bytes (beyond the smallest page-sized mapping on Windows).
    let _obj = shm_os::Object::create(&name, 64, &[0u8; 64]);
    let mut reg = ShmRegistry::new();
    let err = register_pool(&mut reg, &name, 1, 4097, true).expect_err("small object must be rejected");
    assert_eq!(err.code, Code::BadInput);
    assert!(err.message.contains("smaller"), "{}", err.message);
    assert!(reg.sessions.is_empty());
}

// ---------------- instance.rs ----------------

#[test]
fn instance_lock_is_exclusive_and_released_on_drop() {
    let dir = tempfile::tempdir().unwrap();
    let state = dir.path().join("state");
    let endpoint = dir.path().join("ep").join("engine-endpoint.json");
    let first = dlengine::instance::acquire(&state, &endpoint).expect("first acquire");
    let err = match dlengine::instance::acquire(&state, &endpoint) {
        Ok(_) => panic!("second acquire must fail"),
        Err(e) => e,
    };
    assert!(err.contains("state directory"), "{err}");
    drop(first);
    let again = dlengine::instance::acquire(&state, &endpoint).expect("acquire after release");
    drop(again);
}

#[test]
fn instance_lock_reports_endpoint_holder_address() {
    let dir = tempfile::tempdir().unwrap();
    let state1 = dir.path().join("s1");
    let state2 = dir.path().join("s2");
    let endpoint = dir.path().join("engine-endpoint.json");
    std::fs::write(&endpoint, r#"{"address":"127.0.0.1:5555"}"#).unwrap();
    let lock = dlengine::instance::acquire(&state1, &endpoint).unwrap();
    // Different state dir, same endpoint: endpoint lock is held.
    let err = match dlengine::instance::acquire(&state2, &endpoint) {
        Ok(_) => panic!("endpoint lock must reject a second instance"),
        Err(e) => e,
    };
    assert!(err.contains("endpoint") && err.contains("127.0.0.1:5555"), "{err}");
    drop(lock);
}

#[test]
fn instance_state_holder_reads_owner_info_and_tolerates_corrupt_files() {
    let dir = tempfile::tempdir().unwrap();
    let state = dir.path().join("state");
    let endpoint = dir.path().join("engine-endpoint.json");
    let lock = dlengine::instance::acquire(&state, &endpoint).unwrap();
    let owner = state.join(".dlengine.owner.json");
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(&owner).unwrap()).unwrap();
    assert_eq!(v["pid"].as_u64(), Some(std::process::id() as u64));
    assert!(v["endpoint"].as_str().unwrap().ends_with("engine-endpoint.json"));
    drop(lock);
    // Corrupt owner file must not break the lock diagnosis.
    std::fs::write(&owner, b"not json").unwrap();
    let lock = dlengine::instance::acquire(&state, &endpoint).unwrap();
    let err = match dlengine::instance::acquire(&state, &endpoint) {
        Ok(_) => panic!("state lock must reject a second instance"),
        Err(e) => e,
    };
    assert!(err.contains("already using state directory"), "{err}");
    drop(lock);
}

#[cfg(unix)]
#[test]
fn instance_lock_path_validation_and_permissions() {
    use std::os::unix::fs::PermissionsExt;
    let dir = tempfile::tempdir().unwrap();
    let state = dir.path().join("state");
    let endpoint = dir.path().join("engine-endpoint.json");
    let lock = dlengine::instance::acquire(&state, &endpoint).unwrap();
    assert_eq!(std::fs::metadata(&state).unwrap().permissions().mode() & 0o777, 0o700);
    assert_eq!(std::fs::metadata(state.join(".dlengine.lock")).unwrap().permissions().mode() & 0o777, 0o600);
    assert_eq!(
        std::fs::metadata(state.join(".dlengine.owner.json")).unwrap().permissions().mode() & 0o777,
        0o600
    );
    assert_eq!(
        std::fs::metadata(dir.path().join("engine-endpoint.json.lock")).unwrap().permissions().mode() & 0o777,
        0o600
    );
    drop(lock);

    // A path without a file name is rejected instead of falling back to a shared lock file.
    let err = match dlengine::instance::acquire(&dir.path().join("state2"), Path::new("/")) {
        Ok(_) => panic!("path without file name must be rejected"),
        Err(e) => e,
    };
    assert!(err.contains("invalid endpoint path"), "{err}");

    // A symlinked lock file is not followed.
    let state3 = dir.path().join("state3");
    std::fs::create_dir_all(&state3).unwrap();
    let target = dir.path().join("target-file");
    std::fs::write(&target, b"").unwrap();
    std::os::unix::fs::symlink(&target, state3.join(".dlengine.lock")).unwrap();
    let err = match dlengine::instance::acquire(&state3, &dir.path().join("ep3.json")) {
        Ok(_) => panic!("symlinked lock file must be rejected"),
        Err(e) => e,
    };
    assert!(err.contains("cannot open lock file"), "{err}");
}

// ---------------- cli.rs ----------------

#[test]
fn cli_parses_listen_addresses_strictly() {
    let ok = |s: &str| {
        use clap::Parser;
        dlengine::cli::Cli::try_parse_from(["dlengine", "--listen", s]).map(|c| c.listen).map_err(|e| e.to_string())
    };
    assert_eq!(ok("127.0.0.1:8080").unwrap(), ("127.0.0.1".to_string(), 8080));
    assert_eq!(ok("[::1]:8080").unwrap(), ("::1".to_string(), 8080));
    assert_eq!(ok("::1:8080").unwrap(), ("::1".to_string(), 8080));
    assert_eq!(ok("127.0.0.1:0").unwrap(), ("127.0.0.1".to_string(), 0));
    for bad in [
        "127.0.0.1",
        "127.0.0.1:",
        "127.0.0.1:+80",
        "127.0.0.1: 80",
        "127.0.0.1:65536",
        "localhost:80",
        "[[::1]]:80",
        "[::1:80",
        "::1]:80",
        "1]:80",
        "[127.0.0.1]:80",
        "127.0.0.1:80:90",
    ] {
        assert!(ok(bad).is_err(), "`{bad}` must be rejected");
    }
}

#[test]
fn cli_predict_threshold_and_max_det_validation() {
    use clap::Parser;
    let parse = |extra: &[&str]| {
        let mut args = vec!["dlengine", "predict", "-m", "m.vlenym", "-s", "a.png"];
        args.extend_from_slice(extra);
        dlengine::cli::Cli::try_parse_from(args)
            .map(|_| ())
            .map_err(|e| e.to_string())
    };
    assert!(parse(&["--conf", "0"]).is_ok());
    assert!(parse(&["--conf", "1", "--iou", "0.5"]).is_ok());
    for bad in [
        &["--conf", "nan"][..],
        &["--conf", "-0.1"][..],
        &["--conf", "1.1"][..],
        &["--iou", "inf"][..],
        &["--max-det", "0"][..],
        &["--max-det", "-5"][..],
        &["--max-det", "abc"][..],
    ] {
        assert!(parse(bad).is_err(), "{bad:?} must be rejected");
    }
    assert!(parse(&["--agnostic-nms"]).is_ok());
}

#[test]
fn cli_predict_rejects_missing_model_before_touching_sources() {
    use clap::Parser;
    let dir = tempfile::tempdir().unwrap();
    let cli = dlengine::cli::Cli::try_parse_from([
        "dlengine",
        "predict",
        "-m",
        dir.path().join("missing.vlenym").to_str().unwrap(),
        "-s",
        dir.path().join("missing.png").to_str().unwrap(),
    ])
    .unwrap();
    match cli.command {
        Some(dlengine::cli::Command::Predict(args)) => {
            assert_eq!(dlengine::cli::run_predict(&args), 1);
        }
        _ => panic!("expected predict subcommand"),
    }
}
