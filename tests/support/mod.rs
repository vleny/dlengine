#![allow(dead_code)]

use dlengine::engine::{self, Engine};
use dlengine::pb;
use dlengine::proto::google::rpc;
use dlengine::runtime::DeviceRequest;
use dlengine::service;
use prost::Message as _;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};
use tokio::net::TcpListener;
use tokio::sync::mpsc;
use tokio_stream::wrappers::{ReceiverStream, TcpListenerStream};
use tonic::transport::{Channel, Endpoint};
use tonic::{Code, Status};
use zip::write::SimpleFileOptions;
use zip::{CompressionMethod, ZipWriter};

// ---------------------------------------------------------------------------
// ORT discovery (offline: local file only, no download)
// ---------------------------------------------------------------------------

static ORT: OnceLock<bool> = OnceLock::new();

fn non_empty_env(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.is_empty())
}

fn find_cache_dylib() -> Option<PathBuf> {
    let mut roots: Vec<PathBuf> = Vec::new();
    if let Some(dir) = non_empty_env("VLENY_ORT_CACHE") {
        roots.push(PathBuf::from(dir));
    } else {
        let base = non_empty_env("XDG_CACHE_HOME").map(PathBuf::from).or_else(|| {
            let home = if cfg!(windows) {
                non_empty_env("USERPROFILE").or_else(|| non_empty_env("HOME"))
            } else {
                non_empty_env("HOME").or_else(|| non_empty_env("USERPROFILE"))
            };
            home.map(|h| PathBuf::from(h).join(".cache"))
        })?;
        roots.push(base.join("dlengine").join("ort"));
    }
    for root in roots {
        if let Some(d) = scan_cuda_dir(&root) {
            return Some(d);
        }
    }
    None
}

fn ort_library_name() -> &'static str {
    if cfg!(windows) {
        "onnxruntime.dll"
    } else if cfg!(target_os = "macos") {
        "libonnxruntime.dylib"
    } else {
        "libonnxruntime.so"
    }
}

fn scan_cuda_dir(root: &Path) -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = std::fs::read_dir(root)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect();
    candidates.sort();
    for dir in candidates {
        let dll = dir.join(ort_library_name());
        if dll.is_file() {
            return Some(dll);
        }
    }
    None
}

/// Resolve the ONNX Runtime library once per test binary and expose it to the
/// engine through `VLENY_ORT_DYLIB_PATH`. Returns false when no local ORT
/// library is available; tests must then print a skip reason and return early.
pub fn ort_available() -> bool {
    *ORT.get_or_init(|| {
        if let Some(p) = non_empty_env("VLENY_ORT_DYLIB_PATH").or_else(|| non_empty_env("ORT_DYLIB_PATH")) {
            return Path::new(&p).is_file();
        }
        if let Some(search) = non_empty_env("VLENY_ORT_DYLIB_SEARCH_PATH") {
            // Explicit search path: honour it and do not fall back to the local cache.
            for dir in std::env::split_paths(&search).filter(|s| !s.as_os_str().is_empty()) {
                let dll = dir.join(ort_library_name());
                if dll.is_file() {
                    std::env::set_var("VLENY_ORT_DYLIB_PATH", &dll);
                    return true;
                }
            }
            return false;
        }
        match find_cache_dylib() {
            Some(dll) => {
                std::env::set_var("VLENY_ORT_DYLIB_PATH", &dll);
                true
            }
            None => false,
        }
    })
}

/// Skip the test (returning from it) when no ORT library is available.
#[macro_export]
macro_rules! require_ort {
    () => {
        if !$crate::support::ort_available() {
            eprintln!(
                "SKIP: ONNX Runtime library not found (set VLENY_ORT_DYLIB_PATH or populate the local ORT cache)"
            );
            return;
        }
    };
}

// ---------------------------------------------------------------------------
// In-process gRPC server
// ---------------------------------------------------------------------------

pub type Client = pb::inference_service_client::InferenceServiceClient<Channel>;

pub struct TestServer {
    pub engine: Arc<Engine>,
    pub addr: std::net::SocketAddr,
    pub store: PathBuf,
    _guard: Option<tempfile::TempDir>,
    shutdown: Option<tokio::sync::oneshot::Sender<()>>,
    task: tokio::task::JoinHandle<()>,
}

impl TestServer {
    pub async fn start() -> Self {
        let tmp = tempfile::tempdir().expect("tempdir");
        let store = tmp.path().to_path_buf();
        let mut s = Self::start_with_guard(store, Some(tmp)).await;
        s._guard = s._guard.take();
        s
    }

    pub async fn start_at(store: &Path) -> Self {
        Self::start_with_guard(store.to_path_buf(), None).await
    }

    async fn start_with_guard(store: PathBuf, guard: Option<tempfile::TempDir>) -> Self {
        let engine = Engine::new_with_device_and_store(DeviceRequest::Cpu, store.clone());
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind loopback");
        let addr = listener.local_addr().expect("local addr");
        let svc = service::server(engine.clone());
        let (tx, rx) = tokio::sync::oneshot::channel::<()>();
        let eng = engine.clone();
        let task = tokio::spawn(async move {
            let incoming = TcpListenerStream::new(listener);
            let _ = tonic::transport::Server::builder()
                .add_service(svc)
                .serve_with_incoming_shutdown(incoming, async move {
                    let _ = rx.await;
                    eng.begin_shutdown();
                })
                .await;
        });
        Self { engine, addr, store, _guard: guard, shutdown: Some(tx), task }
    }

    pub async fn client(&self) -> Client {
        let endpoint = Endpoint::from_shared(format!("http://{}", self.addr))
            .expect("endpoint")
            .connect()
            .await
            .expect("connect");
        Client::new(endpoint)
            .max_decoding_message_size(engine::MAX_MESSAGE_BYTES as usize)
            .max_encoding_message_size(engine::MAX_MESSAGE_BYTES as usize)
    }

    pub fn in_flight(&self, model_id: &str) -> usize {
        let models = self.engine.models.read().unwrap();
        models
            .get(model_id)
            .map(|m| m.in_flight.load(Ordering::SeqCst))
            .unwrap_or(0)
    }

    pub async fn stop(mut self) {
        self.shutdown_inner().await;
    }

    async fn shutdown_inner(&mut self) {
        if let Some(tx) = self.shutdown.take() {
            let _ = tx.send(());
        }
        let handle = std::mem::replace(&mut self.task, tokio::spawn(async {}));
        let _ = tokio::time::timeout(Duration::from_secs(5), handle).await;
    }
}

impl Drop for TestServer {
    fn drop(&mut self) {
        self.engine.begin_shutdown();
        if let Some(tx) = self.shutdown.take() {
            let _ = tx.send(());
        }
        self.task.abort();
    }
}

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

/// sha256 of the constant detection ONNX fixture (see `det_onnx`).
pub const DET_SHA: &str = "30f2c168c1ed8a25d214c797f74f9d8d7f9f8bbbc1d18b64f41adef90c031172";

/// A tiny valid ONNX detection model: a Constant node emitting output0 of
/// shape [1, 6, A] with a symbolic anchor axis (two populated anchors with 4 box coords and
/// 2 class scores each). Input `images` is float32 [1, 3, 64, 64]. For a 64x64 input it decodes
/// to "cat" (score 0.9, bbox around 12..20) and "dog" (score 0.8, bbox around 44..52).
pub fn det_onnx() -> Vec<u8> {
    let hex_str = concat!(
        "08073ab0010a6612076f7574707574302208436f6e7374616e742a510a0576616c75652a450801080608021001223000",
        "008041000040420000804100004042000000410000004100000041000000416666663fcdcccc3dcdcccc3dcdcc4c3f42",
        "09636f6e73745f6f7574a001045a200a06696d6167657312160a14080112100a0208010a0208030a0208400a02084062",
        "240a076f75747075743012190a17080112130a0208010a0208060a091207616e63686f727342040a00100c"
    );
    (0..hex_str.len()).step_by(2).map(|i| u8::from_str_radix(&hex_str[i..i + 2], 16).unwrap()).collect()
}

/// A dynamic-batch ONNX detection fixture: input `images` float32 `[N,3,64,64]`, output
/// `output0` float32 `[N,6,A]` with a symbolic anchor axis (two populated anchors with 4 box
/// coords and 2 class scores each). The output varies with each sample's mean pixel value
/// (ReduceMean -> Reshape -> Mul/Add), so batched and solo
/// results can be compared per sample. For a 64x64 input with mean pixel value `m` (0..1):
/// `cx = 16 + m`, `cy = 16 + m`, `w = h = 8`, `cat = 0.5 + 0.1*m`, `dog = 0.5 + 0.2*m`.
pub fn dyn_det_onnx() -> Vec<u8> {
    use dlengine::proto::onnx as onnx_pb;
    use onnx_pb::tensor_shape_proto::{dimension::Value as DimValue, Dimension};
    use prost::Message as _;

    fn vi(name: &str, dims: &[Option<i64>]) -> onnx_pb::ValueInfoProto {
        let dim = dims
            .iter()
            .map(|d| Dimension {
                denotation: None,
                value: Some(match d {
                    Some(v) => DimValue::DimValue(*v),
                    None => DimValue::DimParam("batch".to_string()),
                }),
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

    fn f32_tensor(name: &str, dims: Vec<i64>, data: &[f32]) -> onnx_pb::TensorProto {
        let mut raw = Vec::with_capacity(data.len() * 4);
        for v in data {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        onnx_pb::TensorProto {
            dims,
            data_type: Some(onnx_pb::tensor_proto::DataType::Float as i32),
            segment: None,
            float_data: Vec::new(),
            int32_data: Vec::new(),
            string_data: Vec::new(),
            int64_data: Vec::new(),
            name: Some(name.to_string()),
            doc_string: None,
            raw_data: Some(bytes::Bytes::from(raw)),
            external_data: Vec::new(),
            data_location: None,
            double_data: Vec::new(),
            uint64_data: Vec::new(),
            metadata_props: Vec::new(),
        }
    }

    fn i64_tensor(name: &str, dims: Vec<i64>, data: &[i64]) -> onnx_pb::TensorProto {
        let mut raw = Vec::with_capacity(data.len() * 8);
        for v in data {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        onnx_pb::TensorProto {
            dims,
            data_type: Some(onnx_pb::tensor_proto::DataType::Int64 as i32),
            segment: None,
            float_data: Vec::new(),
            int32_data: Vec::new(),
            string_data: Vec::new(),
            int64_data: Vec::new(),
            name: Some(name.to_string()),
            doc_string: None,
            raw_data: Some(bytes::Bytes::from(raw)),
            external_data: Vec::new(),
            data_location: None,
            double_data: Vec::new(),
            uint64_data: Vec::new(),
            metadata_props: Vec::new(),
        }
    }

    fn attr_int(name: &str, v: i64) -> onnx_pb::AttributeProto {
        onnx_pb::AttributeProto {
            name: Some(name.to_string()),
            ref_attr_name: None,
            doc_string: None,
            r#type: Some(onnx_pb::attribute_proto::AttributeType::Int as i32),
            f: None,
            i: Some(v),
            s: None,
            t: None,
            g: None,
            sparse_tensor: None,
            tp: None,
            floats: Vec::new(),
            ints: Vec::new(),
            strings: Vec::new(),
            tensors: Vec::new(),
            graphs: Vec::new(),
            sparse_tensors: Vec::new(),
            type_protos: Vec::new(),
        }
    }

    fn attr_ints(name: &str, vals: &[i64]) -> onnx_pb::AttributeProto {
        onnx_pb::AttributeProto {
            name: Some(name.to_string()),
            ref_attr_name: None,
            doc_string: None,
            r#type: Some(onnx_pb::attribute_proto::AttributeType::Ints as i32),
            f: None,
            i: None,
            s: None,
            t: None,
            g: None,
            sparse_tensor: None,
            tp: None,
            floats: Vec::new(),
            ints: vals.to_vec(),
            strings: Vec::new(),
            tensors: Vec::new(),
            graphs: Vec::new(),
            sparse_tensors: Vec::new(),
            type_protos: Vec::new(),
        }
    }

    fn node(
        op: &str,
        inputs: &[&str],
        outputs: &[&str],
        attributes: Vec<onnx_pb::AttributeProto>,
    ) -> onnx_pb::NodeProto {
        onnx_pb::NodeProto {
            input: inputs.iter().map(|s| s.to_string()).collect(),
            output: outputs.iter().map(|s| s.to_string()).collect(),
            name: Some(format!("{op}_node")),
            op_type: Some(op.to_string()),
            domain: Some(String::new()),
            overload: None,
            attribute: attributes,
            doc_string: None,
            metadata_props: Vec::new(),
        }
    }

    // scale/base are [1, 6, 2]: channels are cx, cy, w, h, cat, dog; 2 anchors.
    let scale = f32_tensor(
        "scale",
        vec![1, 6, 2],
        &[1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.1, 0.1, 0.2, 0.2],
    );
    let base = f32_tensor(
        "base",
        vec![1, 6, 2],
        &[16.0, 16.0, 16.0, 16.0, 8.0, 8.0, 8.0, 8.0, 0.5, 0.5, 0.5, 0.5],
    );
    let shape = i64_tensor("shape", vec![3], &[-1, 1, 1]);

    let graph = onnx_pb::GraphProto {
        node: vec![
            node("ReduceMean", &["images"], &["mean"], vec![attr_ints("axes", &[1, 2, 3]), attr_int("keepdims", 0)]),
            node("Reshape", &["mean", "shape"], &["mean3"], Vec::new()),
            node("Mul", &["mean3", "scale"], &["scaled"], Vec::new()),
            node("Add", &["scaled", "base"], &["output0"], Vec::new()),
        ],
        name: Some("dyn_det".to_string()),
        initializer: vec![shape, scale, base],
        sparse_initializer: Vec::new(),
        doc_string: None,
        input: vec![vi("images", &[None, Some(3), Some(64), Some(64)])],
        output: vec![vi("output0", &[None, Some(6), None])],
        value_info: Vec::new(),
        quantization_annotation: Vec::new(),
        metadata_props: Vec::new(),
    };
    let model = onnx_pb::ModelProto {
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
    };
    let mut buf = Vec::new();
    model.encode(&mut buf).expect("encode dyn_det onnx");
    buf
}

pub fn dyn_det_package() -> Vec<u8> {
    let onnx = dyn_det_onnx();
    let sha = sha256_hex(&onnx);
    build_package(&onnx, &det_manifest(&sha), CompressionMethod::Zstd)
}

pub fn sha256_hex(data: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    hex::encode(Sha256::digest(data))
}

pub fn det_manifest(sha: &str) -> String {
    format!(
        concat!(
            r#"{{"bindings":{{"inputs":[{{"name":"images","role":"image"}}],"outputs":[{{"name":"output0","role":"d"#,
            r#"etections"}}]}},"family":"yolov8","manifest_version":"1.0","model":{{"file":"model.onnx","format":"o"#,
            r#"nnx","sha256":""#,
            "{sha}\"",
            r#"}},"profile_data":{{"input":{{"color_format":"RGB","height":64,"width":64}},"labels":["cat","dog"]}}"#,
            r#","profile_version":"1.0","task_type":"detection"}}"#
        ),
        sha = sha
    )
}

/// Build a `.vlenym` ZIP from a model.onnx and a manifest.json.
/// `onnx_method` controls the compression method of `model.onnx`; manifest is stored.
pub fn build_package(onnx: &[u8], manifest: &str, onnx_method: CompressionMethod) -> Vec<u8> {
    build_package_entries(&[
        ("model.onnx", onnx, onnx_method),
        ("manifest.json", manifest.as_bytes(), CompressionMethod::Stored),
    ])
}

pub fn build_package_entries(entries: &[(&str, &[u8], CompressionMethod)]) -> Vec<u8> {
    let mut w = ZipWriter::new(std::io::Cursor::new(Vec::new()));
    for (name, data, method) in entries {
        let opts = SimpleFileOptions::default().compression_method(*method);
        w.start_file(*name, opts).expect("start_file");
        w.write_all(data).expect("write entry");
    }
    w.finish().expect("finish zip").into_inner()
}

pub fn valid_package() -> Vec<u8> {
    let onnx = det_onnx();
    build_package(&onnx, &det_manifest(DET_SHA), CompressionMethod::Zstd)
}

pub fn write_temp_file(dir: &Path, name: &str, data: &[u8]) -> PathBuf {
    let p = dir.join(name);
    std::fs::write(&p, data).expect("write fixture");
    p
}

pub fn rgb_pixels(w: u32, h: u32) -> Vec<u8> {
    let mut v = Vec::with_capacity((w * h * 3) as usize);
    for y in 0..h {
        for x in 0..w {
            v.push(((x * 4) % 256) as u8);
            v.push(((y * 4) % 256) as u8);
            v.push(((x + y) % 256) as u8);
        }
    }
    v
}

pub fn gray_pixels(w: u32, h: u32) -> Vec<u8> {
    (0..(w * h)).map(|i| (i % 256) as u8).collect()
}

pub fn png_bytes(w: u32, h: u32, gray: bool) -> Vec<u8> {
    let mut out = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut out, w, h);
        enc.set_color(if gray { png::ColorType::Grayscale } else { png::ColorType::Rgb });
        enc.set_depth(png::BitDepth::Eight);
        let mut writer = enc.write_header().expect("png header");
        let data = if gray { gray_pixels(w, h) } else { rgb_pixels(w, h) };
        writer.write_image_data(&data).expect("png data");
    }
    out
}

pub fn jpeg_bytes(w: u32, h: u32) -> Vec<u8> {
    let mut out = Vec::new();
    let rgb = rgb_pixels(w, h);
    let img = image::RgbImage::from_raw(w, h, rgb).expect("rgb image");
    let mut enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, 90);
    enc.encode_image(&img).expect("jpeg encode");
    out
}

// ---------------------------------------------------------------------------
// Request builders
// ---------------------------------------------------------------------------

pub fn frame(w: u32, h: u32, color: pb::ColorFormat, stride: u32) -> pb::Frame {
    pb::Frame { width: w, height: h, color_format: color as i32, stride }
}

pub fn pixels_item(frame: Option<pb::Frame>, data: Vec<u8>) -> pb::InferItem {
    pb::InferItem {
        frame,
        payload: Some(pb::PixelPayload { storage: Some(pb::pixel_payload::Storage::Pixels(data.into())) }),
    }
}

pub fn encoded_item(data: Vec<u8>, format: Option<pb::ImageFormat>) -> pb::InferItem {
    pb::InferItem {
        frame: None,
        payload: Some(pb::PixelPayload {
            storage: Some(pb::pixel_payload::Storage::Encoded(pb::EncodedImage {
                data: data.into(),
                format: format.map(|f| f as i32),
            })),
        }),
    }
}

pub fn valid_item() -> pb::InferItem {
    pixels_item(Some(frame(64, 64, pb::ColorFormat::Rgb, 64 * 3)), rgb_pixels(64, 64))
}

pub fn infer_request(model_id: &str, request_id: Option<&str>, items: Vec<pb::InferItem>) -> pb::InferRequest {
    pb::InferRequest {
        model_id: model_id.to_string(),
        sha256: None,
        request_id: request_id.map(|s| s.to_string()),
        params: Vec::new(),
        items,
        input_size: None,
    }
}

pub fn param_number(name: &str, v: f64) -> pb::Param {
    pb::Param { name: name.to_string(), value: Some(pb::ParamValue { kind: Some(pb::param_value::Kind::Number(v)) }) }
}

pub fn param_integer(name: &str, v: i64) -> pb::Param {
    pb::Param { name: name.to_string(), value: Some(pb::ParamValue { kind: Some(pb::param_value::Kind::Integer(v)) }) }
}

pub fn param_bool(name: &str, v: bool) -> pb::Param {
    pb::Param { name: name.to_string(), value: Some(pb::ParamValue { kind: Some(pb::param_value::Kind::Boolean(v)) }) }
}

pub fn param_string(name: &str, v: &str) -> pb::Param {
    pb::Param {
        name: name.to_string(),
        value: Some(pb::ParamValue { kind: Some(pb::param_value::Kind::StringValue(v.to_string())) }),
    }
}

pub fn load_req_path(model_id: &str, path: &str) -> pb::LoadModelRequest {
    pb::LoadModelRequest {
        model_id: model_id.to_string(),
        source: Some(pb::load_model_request::Source::Path(path.to_string())),
    }
}

pub fn load_req_chunk(model_id: &str, data: Vec<u8>) -> pb::LoadModelRequest {
    pb::LoadModelRequest {
        model_id: model_id.to_string(),
        source: Some(pb::load_model_request::Source::PackageChunk(pb::ModelPackageChunk { data: data.into() })),
    }
}

pub fn inspect_req_path(path: &str) -> pb::InspectModelRequest {
    pb::InspectModelRequest { source: Some(pb::inspect_model_request::Source::Path(path.to_string())) }
}

pub fn inspect_req_chunk(data: Vec<u8>) -> pb::InspectModelRequest {
    pb::InspectModelRequest {
        source: Some(pb::inspect_model_request::Source::PackageChunk(pb::ModelPackageChunk { data: data.into() })),
    }
}

pub fn stream_of<T: Send + 'static>(items: Vec<T>) -> ReceiverStream<T> {
    let (tx, rx) = mpsc::channel(items.len().clamp(1, 64));
    tokio::spawn(async move {
        for it in items {
            if tx.send(it).await.is_err() {
                break;
            }
        }
    });
    ReceiverStream::new(rx)
}

// ---------------------------------------------------------------------------
// RPC helpers
// ---------------------------------------------------------------------------

pub fn parse_engine_error(status: &Status) -> (Code, pb::EngineError) {
    let rpc_status = rpc::Status::decode(status.details()).expect("decode google.rpc.Status");
    assert_eq!(rpc_status.details.len(), 1, "expected exactly one error detail");
    let any = &rpc_status.details[0];
    assert_eq!(any.type_url, "type.googleapis.com/dl.engine.v1.EngineError");
    let ee = pb::EngineError::decode(any.value.as_slice()).expect("decode EngineError");
    (status.code(), ee)
}

#[track_caller]
pub fn assert_engine_error(status: &Status, code: pb::ErrorCode, grpc: Code, msg_contains: &str) -> pb::EngineError {
    let (g, ee) = parse_engine_error(status);
    assert_eq!(g, grpc, "grpc code for {:?}: {}", code, status.message());
    assert_eq!(ee.code, code as i32, "engine error code, message: {}", ee.message);
    assert!(ee.message.contains(msg_contains), "message {:?} should contain {:?}", ee.message, msg_contains);
    ee
}

pub async fn load_model_path(client: &mut Client, model_id: &str, path: &str) -> Result<pb::LoadModelResponse, Status> {
    client.load_model(stream_of(vec![load_req_path(model_id, path)])).await.map(|r| r.into_inner())
}

pub async fn load_model_bytes(
    client: &mut Client,
    model_id: &str,
    data: &[u8],
) -> Result<pb::LoadModelResponse, Status> {
    load_model_chunks(client, model_id, data, engine::MAX_PACKAGE_CHUNK_BYTES).await
}

pub async fn load_model_chunks(
    client: &mut Client,
    model_id: &str,
    data: &[u8],
    chunk_size: usize,
) -> Result<pb::LoadModelResponse, Status> {
    let chunk_size = chunk_size.max(1);
    let msgs: Vec<pb::LoadModelRequest> =
        data.chunks(chunk_size).map(|c| load_req_chunk(model_id, c.to_vec())).collect();
    client.load_model(stream_of(msgs)).await.map(|r| r.into_inner())
}

/// Poll until `pred` returns true or the timeout elapses.
pub async fn wait_until<F: FnMut() -> bool>(timeout: Duration, mut pred: F) -> bool {
    let start = Instant::now();
    loop {
        if pred() {
            return true;
        }
        if start.elapsed() >= timeout {
            return false;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

pub async fn wait_model_ready(client: &mut Client, model_id: &str) {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let info = client.get_system_info(pb::GetSystemInfoRequest {}).await.expect("get_system_info").into_inner();
        if let Some(m) = info.models.iter().find(|m| m.model_id == model_id) {
            if m.state == pb::ModelState::Ready as i32 {
                return;
            }
            if m.state == pb::ModelState::Error as i32 {
                panic!("model `{model_id}` entered Error state: {:?}", m.last_error);
            }
        }
        if Instant::now() >= deadline {
            panic!("model `{model_id}` did not become Ready in time");
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

/// Poll GetSystemInfo until the model reports the terminal Error state; returns last_error.
pub async fn wait_model_error(client: &mut Client, model_id: &str) -> pb::ModelFailure {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let info = client.get_system_info(pb::GetSystemInfoRequest {}).await.expect("get_system_info").into_inner();
        if let Some(m) = info.models.iter().find(|m| m.model_id == model_id) {
            if m.state == pb::ModelState::Error as i32 {
                return m.last_error.clone().expect("last_error on Error state");
            }
        }
        if Instant::now() >= deadline {
            panic!("model `{model_id}` did not enter Error state in time");
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

pub async fn unload(client: &mut Client, model_id: &str) -> Result<pb::UnloadModelResponse, Status> {
    client.unload_model(pb::UnloadModelRequest { model_id: model_id.to_string() }).await.map(|r| r.into_inner())
}

pub fn unpack_ok(resp: pb::InferResponse) -> pb::InferResult {
    match resp.result {
        Some(pb::infer_response::Result::Success(r)) => r,
        Some(pb::infer_response::Result::Error(e)) => panic!("expected success, got error: {:?}", e),
        None => panic!("InferResponse.result is not set"),
    }
}

pub fn unpack_err(resp: &pb::InferResponse) -> &pb::EngineError {
    match &resp.result {
        Some(pb::infer_response::Result::Error(e)) => e,
        other => panic!("expected error, got {:?}", other),
    }
}
