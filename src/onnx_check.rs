use crate::err::{CErr, CResult};
use crate::manifest::{Manifest, Task};
use crate::proto::onnx as onnx_pb;
use bytes::{Buf, Bytes};
use prost::Message;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

pub const FLOAT32: i32 = 1;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Dim {
    Static(i64),
    Dynamic,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorInfo {
    pub name: String,
    pub elem_type: i32,
    pub dims: Vec<Dim>,
}

impl TensorInfo {
    pub fn rank(&self) -> usize {
        self.dims.len()
    }
    pub fn batch_dynamic(&self) -> bool {
        matches!(self.dims.first(), Some(Dim::Dynamic))
    }
    pub fn static_dim(&self, i: usize) -> Option<i64> {
        match self.dims.get(i) {
            Some(Dim::Static(v)) => Some(*v),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphInfo {
    pub inputs: Vec<TensorInfo>,
    pub outputs: Vec<TensorInfo>,
    pub initializer_names: BTreeSet<String>,
    pub batchable: bool,
    pub opset: i64,
}

fn dim_from(d: &onnx_pb::tensor_shape_proto::Dimension) -> Dim {
    use onnx_pb::tensor_shape_proto::dimension::Value;
    match &d.value {
        Some(Value::DimValue(v)) if *v > 0 => Dim::Static(*v),
        _ => Dim::Dynamic,
    }
}

fn tensor_from_vi(vi: &onnx_pb::ValueInfoProto) -> (String, Option<TensorInfo>) {
    let name = vi.name.clone().unwrap_or_default();
    let Some(tp) = &vi.r#type else {
        return (name, None);
    };
    let Some(onnx_pb::type_proto::Value::TensorType(t)) = &tp.value else {
        return (name, None);
    };
    let elem_type = t.elem_type.unwrap_or(0);
    let dims = match &t.shape {
        Some(shape) => shape.dim.iter().map(dim_from).collect(),
        None => Vec::new(),
    };
    (name.clone(), Some(TensorInfo { name, elem_type, dims }))
}

fn collect_graph(g: &onnx_pb::GraphProto, init: &mut BTreeSet<String>) {
    // Only the main graph's initializers shadow graph inputs; subgraph initializers are
    // scoped to their subgraph and must not filter top-level input names.
    for i in &g.initializer {
        if let Some(n) = &i.name {
            init.insert(n.clone());
        }
    }
    for s in &g.sparse_initializer {
        if let Some(v) = &s.values {
            if let Some(n) = &v.name {
                init.insert(n.clone());
            }
        }
    }
}

fn has_external(t: &onnx_pb::TensorProto) -> bool {
    // Reject both explicit EXTERNAL location and any non-default location value; a non-empty
    // external_data list is rejected even when data_location was left unset.
    t.data_location.is_some_and(|loc| loc != 0) || !t.external_data.is_empty()
}

fn sparse_external(s: &onnx_pb::SparseTensorProto) -> bool {
    s.values.as_ref().is_some_and(has_external) || s.indices.as_ref().is_some_and(has_external)
}

fn attributes_external(attrs: &[onnx_pb::AttributeProto]) -> bool {
    for a in attrs {
        if let Some(t) = &a.t {
            if has_external(t) {
                return true;
            }
        }
        for t in &a.tensors {
            if has_external(t) {
                return true;
            }
        }
        if let Some(s) = &a.sparse_tensor {
            if sparse_external(s) {
                return true;
            }
        }
        for s in &a.sparse_tensors {
            if sparse_external(s) {
                return true;
            }
        }
        if let Some(sub) = &a.g {
            if graph_external(sub) {
                return true;
            }
        }
        for sub in &a.graphs {
            if graph_external(sub) {
                return true;
            }
        }
    }
    false
}

fn graph_external(g: &onnx_pb::GraphProto) -> bool {
    if g.initializer.iter().any(has_external) {
        return true;
    }
    if g.sparse_initializer.iter().any(sparse_external) {
        return true;
    }
    g.node.iter().any(|n| attributes_external(&n.attribute))
}

/// Scan the whole model for tensors carrying `data_location = EXTERNAL`: main graph, nested
/// subgraphs, sparse initializers, node attributes, local functions and training graphs.
fn model_external(model: &onnx_pb::ModelProto) -> bool {
    if let Some(g) = &model.graph {
        if graph_external(g) {
            return true;
        }
    }
    for ti in &model.training_info {
        if let Some(g) = &ti.initialization {
            if graph_external(g) {
                return true;
            }
        }
        if let Some(g) = &ti.algorithm {
            if graph_external(g) {
                return true;
            }
        }
    }
    for f in &model.functions {
        if attributes_external(&f.attribute_proto) {
            return true;
        }
        if f.node.iter().any(|n| attributes_external(&n.attribute)) {
            return true;
        }
    }
    false
}

/// `Buf` adapter for decoding `ModelProto`: payloads requested through `copy_to_bytes` (only
/// `TensorProto.raw_data`, generated as `Bytes`) are consumed without materializing their bytes.
/// Graph validation never inspects weight payloads, so they are skipped instead of copied into
/// the decoded model.
struct SkipPayloads<B> {
    inner: B,
}

impl<B: Buf> Buf for SkipPayloads<B> {
    fn remaining(&self) -> usize {
        self.inner.remaining()
    }

    fn chunk(&self) -> &[u8] {
        self.inner.chunk()
    }

    fn advance(&mut self, cnt: usize) {
        self.inner.advance(cnt);
    }

    fn copy_to_bytes(&mut self, len: usize) -> Bytes {
        self.inner.advance(len);
        Bytes::new()
    }
}

fn parse_onnx_buf<B: Buf>(buf: B, manifest: &Manifest) -> CResult<GraphInfo> {
    let model = onnx_pb::ModelProto::decode(SkipPayloads { inner: buf })
        .map_err(|e| CErr::package("model.onnx", format!("invalid ONNX model: {e}")))?;
    let graph = model
        .graph
        .as_ref()
        .ok_or_else(|| CErr::package("model.onnx", "ONNX model has no graph"))?;

    // opset: default domain must be present and supported
    let mut default_opset: Option<i64> = None;
    for op in &model.opset_import {
        let domain = op.domain.as_deref().unwrap_or("");
        if domain.is_empty() || domain == "ai.onnx" {
            if default_opset.is_some() {
                return Err(CErr::package(
                    "model.onnx",
                    "ONNX model has multiple default-domain opset_import entries",
                ));
            }
            default_opset = Some(op.version.unwrap_or(0));
        }
    }
    let opset = default_opset
        .ok_or_else(|| CErr::package("model.onnx", "ONNX model has no default opset_import"))?;
    if !(1..=21).contains(&opset) {
        return Err(CErr::package("model.onnx", format!("unsupported ONNX opset {opset}")));
    }

    if model_external(&model) {
        return Err(CErr::package(
            "model.onnx",
            "ONNX model references external data, which is not allowed",
        ));
    }

    let mut init = BTreeSet::new();
    collect_graph(graph, &mut init);

    let mut inputs = Vec::new();
    for vi in &graph.input {
        let (name, info) = tensor_from_vi(vi);
        if init.contains(&name) {
            continue;
        }
        let info = info.ok_or_else(|| {
            CErr::package("model.onnx", format!("graph input `{name}` is not a tensor"))
        })?;
        inputs.push(info);
    }
    let mut outputs = Vec::new();
    for vi in &graph.output {
        let (name, info) = tensor_from_vi(vi);
        let info = info.ok_or_else(|| {
            CErr::package("model.onnx", format!("graph output `{name}` is not a tensor"))
        })?;
        outputs.push(info);
    }

    // Cross-validate bindings names against graph tensors
    let input_names: BTreeSet<&str> = inputs.iter().map(|i| i.name.as_str()).collect();
    let output_names: BTreeSet<&str> = outputs.iter().map(|o| o.name.as_str()).collect();
    for (i, b) in manifest.inputs.iter().enumerate() {
        if !input_names.contains(b.name.as_str()) {
            return Err(CErr::package(
                format!("bindings.inputs[{i}].name"),
                format!("graph input `{}` not found", b.name),
            ));
        }
    }
    for (i, b) in manifest.outputs.iter().enumerate() {
        if !output_names.contains(b.name.as_str()) {
            return Err(CErr::package(
                format!("bindings.outputs[{i}].name"),
                format!("graph output `{}` not found", b.name),
            ));
        }
    }

    // ------- Profile-specific tensor validation -------
    validate_profile_tensors(manifest, &inputs, &outputs)?;

    let batchable = is_batchable(manifest, &inputs, &outputs);
    Ok(GraphInfo { inputs, outputs, initializer_names: init, batchable, opset })
}

/// batchability: all bound inputs and all required outputs have dynamic batch dim
fn is_batchable(manifest: &Manifest, inputs: &[TensorInfo], outputs: &[TensorInfo]) -> bool {
    let mut batchable = true;
    for b in &manifest.inputs {
        let t = inputs.iter().find(|i| i.name == b.name).unwrap();
        if !t.batch_dynamic() {
            batchable = false;
        }
    }
    for b in &manifest.outputs {
        let t = outputs.iter().find(|o| o.name == b.name).unwrap();
        if !t.batch_dynamic() {
            batchable = false;
        }
    }
    batchable
}

/// Re-run the manifest/graph cross-validation on persisted graph metadata, so restoring a
/// persisted model yields the same conclusions as decoding the ONNX model again.
pub fn validate_graph_info(g: &GraphInfo, manifest: &Manifest) -> CResult<()> {
    if !(1..=21).contains(&g.opset) {
        return Err(CErr::package("model.onnx", format!("unsupported ONNX opset {}", g.opset)));
    }
    let input_names: BTreeSet<&str> = g.inputs.iter().map(|i| i.name.as_str()).collect();
    let output_names: BTreeSet<&str> = g.outputs.iter().map(|o| o.name.as_str()).collect();
    for (i, b) in manifest.inputs.iter().enumerate() {
        if !input_names.contains(b.name.as_str()) {
            return Err(CErr::package(
                format!("bindings.inputs[{i}].name"),
                format!("graph input `{}` not found", b.name),
            ));
        }
    }
    for (i, b) in manifest.outputs.iter().enumerate() {
        if !output_names.contains(b.name.as_str()) {
            return Err(CErr::package(
                format!("bindings.outputs[{i}].name"),
                format!("graph output `{}` not found", b.name),
            ));
        }
    }
    validate_profile_tensors(manifest, &g.inputs, &g.outputs)?;
    if is_batchable(manifest, &g.inputs, &g.outputs) != g.batchable {
        return Err(CErr::package("model.onnx", "persisted graph metadata batchability mismatch"));
    }
    Ok(())
}

/// Decode and validate a model from an in-memory buffer. Initializer `raw_data` payloads are
/// skipped instead of being copied into the decoded model object.
pub fn parse_onnx(data: &[u8], manifest: &Manifest) -> CResult<GraphInfo> {
    parse_onnx_buf(data, manifest)
}

const STREAM_CHUNK_BYTES: usize = 64 * 1024;

/// Sequential `Buf` over a file that hashes every consumed byte (including payloads skipped via
/// `advance`) and keeps only one chunk in memory.
struct HashingFileBuf {
    file: File,
    total: u64,
    pos: u64,
    buf: Vec<u8>,
    start: usize,
    end: usize,
    hasher: Sha256,
    error: Option<io::Error>,
}

impl HashingFileBuf {
    fn open(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        let total = file.metadata()?.len();
        let mut me = Self {
            file,
            total,
            pos: 0,
            buf: vec![0u8; STREAM_CHUNK_BYTES],
            start: 0,
            end: 0,
            hasher: Sha256::new(),
            error: None,
        };
        me.refill()?;
        Ok(me)
    }

    fn refill(&mut self) -> io::Result<()> {
        if self.start < self.end {
            return Ok(());
        }
        self.start = 0;
        self.end = 0;
        if self.pos >= self.total {
            return Ok(());
        }
        let want = (self.total - self.pos).min(self.buf.len() as u64) as usize;
        let mut filled = 0;
        while filled < want {
            let n = self.file.read(&mut self.buf[filled..want])?;
            if n == 0 {
                // File shrank since metadata was read: behave like reading the current file
                // contents (short buffer), not as an I/O error.
                self.total = self.pos + filled as u64;
                break;
            }
            filled += n;
        }
        self.end = filled;
        Ok(())
    }

    fn consume(&mut self, mut cnt: usize) -> io::Result<()> {
        while cnt > 0 {
            if self.start == self.end {
                self.refill()?;
                if self.start == self.end {
                    return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "model.onnx is truncated"));
                }
            }
            let n = cnt.min(self.end - self.start);
            self.hasher.update(&self.buf[self.start..self.start + n]);
            self.start += n;
            self.pos += n as u64;
            cnt -= n;
        }
        if self.start == self.end && self.pos < self.total {
            self.refill()?;
        }
        Ok(())
    }
}

impl Buf for HashingFileBuf {
    fn remaining(&self) -> usize {
        if self.error.is_some() {
            0
        } else {
            usize::try_from(self.total - self.pos).unwrap_or(usize::MAX)
        }
    }

    fn chunk(&self) -> &[u8] {
        if self.error.is_some() {
            &[]
        } else {
            &self.buf[self.start..self.end]
        }
    }

    fn advance(&mut self, cnt: usize) {
        if self.error.is_some() || cnt == 0 {
            return;
        }
        assert!(cnt as u64 <= self.total - self.pos, "advance past end of model.onnx");
        if let Err(e) = self.consume(cnt) {
            self.error = Some(e);
        }
    }
}

pub struct ParsedOnnxFile {
    pub graph: CResult<GraphInfo>,
    pub sha256: String,
}

/// Stream `model.onnx` from `path` once: compute its SHA-256 while decoding the graph metadata.
/// Initializer `raw_data` payloads are hashed but never copied into memory. I/O failures are
/// returned as `Err`; graph validation failures are returned in `ParsedOnnxFile::graph`.
pub fn parse_onnx_file_with_sha256(path: &Path, manifest: &Manifest) -> io::Result<ParsedOnnxFile> {
    let mut reader = HashingFileBuf::open(path)?;
    let graph = parse_onnx_buf(&mut reader, manifest);
    if let Some(e) = reader.error.take() {
        return Err(e);
    }
    // If decoding stopped early (parse error), consume the rest so the digest covers the file.
    let remaining = reader.remaining();
    if remaining > 0 {
        reader.advance(remaining);
        if let Some(e) = reader.error.take() {
            return Err(e);
        }
    }
    let sha256 = hex::encode(reader.hasher.finalize());
    Ok(ParsedOnnxFile { graph, sha256 })
}

/// Stream a file through SHA-256 in fixed-size chunks (constant memory).
pub fn sha256_file(path: &Path) -> io::Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; STREAM_CHUNK_BYTES];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

fn input_indices(manifest: &Manifest) -> Vec<usize> {
    manifest
        .inputs
        .iter()
        .enumerate()
        .filter(|(_, b)| b.role == "image")
        .map(|(i, _)| i)
        .collect()
}

fn validate_profile_tensors(
    manifest: &Manifest,
    inputs: &[TensorInfo],
    outputs: &[TensorInfo],
) -> CResult<()> {
    // exactly one graph input tensor equals the bound input
    if inputs.len() != 1 {
        return Err(CErr::package(
            "bindings.inputs",
            format!("graph must have exactly one input tensor (excluding initializers), got {}", inputs.len()),
        ));
    }
    let in_binding_idx = *input_indices(manifest)
        .first()
        .ok_or_else(|| CErr::package("bindings.inputs", "manifest has no image input binding"))?;
    let in_binding = &manifest.inputs[in_binding_idx];

    let pd = &manifest.profile_data;
    let (h, w) = (pd.input.height as i64, pd.input.width as i64);

    // input tensor: rank 4 [N,3,H,W], float32, N static 1 or dynamic, static C/H/W match
    let t = &inputs[0];
    let in_path = format!("bindings.inputs[{in_binding_idx}]");
    if t.name != in_binding.name {
        return Err(CErr::package(format!("{in_path}.name"), "graph input name mismatch"));
    }
    if t.elem_type != FLOAT32 {
        return Err(CErr::package(&in_path, "input tensor dtype must be float32"));
    }
    if t.rank() != 4 {
        return Err(CErr::package(&in_path, format!("input tensor rank must be 4, got {}", t.rank())));
    }
    match &t.dims[0] {
        Dim::Static(v) if *v != 1 => {
            return Err(CErr::package(&in_path, format!("input batch dim must be 1 or dynamic, got {v}")))
        }
        _ => {}
    }
    match t.static_dim(1) {
        Some(3) => {}
        _ => return Err(CErr::package(&in_path, "input tensor channel dim must be 3")),
    }
    // Static dims must equal the profile input size; dynamic dims must accept it.
    // A symbolic dim (dim_param) is treated as accepting the size (dynamic axis).
    match t.dims.get(2) {
        Some(Dim::Static(v)) if *v != h => {
            return Err(CErr::package(&in_path, format!("input tensor height must be {h}")))
        }
        _ => {}
    }
    match t.dims.get(3) {
        Some(Dim::Static(v)) if *v != w => {
            return Err(CErr::package(&in_path, format!("input tensor width must be {w}")))
        }
        _ => {}
    }

    // output tensors
    let nc = pd.labels.len() as i64;
    let nk = pd.keypoint_names.len() as i64;
    for (bi, b) in manifest.outputs.iter().enumerate() {
        let out_idx = outputs.iter().position(|o| o.name == b.name).ok_or_else(|| {
            CErr::package(format!("bindings.outputs[{bi}].name"), format!("graph output `{}` not found", b.name))
        })?;
        let t = &outputs[out_idx];
        let path = format!("bindings.outputs[{bi}]");
        if t.elem_type != FLOAT32 {
            return Err(CErr::package(&path, "output tensor dtype must be float32"));
        }
        match &t.dims.first() {
            Some(Dim::Static(v)) if *v != 1 => {
                return Err(CErr::package(&path, format!("output batch dim must be 1 or dynamic, got {v}")))
            }
            _ => {}
        }
        match (manifest.task, b.role.as_str()) {
            (Task::Classification, "scores") => {
                if t.rank() != 2 {
                    return Err(CErr::package(&path, format!("scores tensor rank must be 2, got {}", t.rank())));
                }
                match t.static_dim(1) {
                    Some(v) if v == nc => {}
                    _ => return Err(CErr::package(&path, format!("scores tensor channels must be {nc}"))),
                }
            }
            (Task::Detection, "detections") => {
                if t.rank() != 3 {
                    return Err(CErr::package(&path, format!("detections tensor rank must be 3, got {}", t.rank())));
                }
                match t.static_dim(1) {
                    Some(v) if v == 4 + nc => {}
                    _ => {
                        return Err(CErr::package(
                            &path,
                            format!("detections tensor channels must be {} (4+nc)", 4 + nc),
                        ))
                    }
                }
            }
            (Task::Segmentation, "detections") => {
                if t.rank() != 3 {
                    return Err(CErr::package(&path, format!("detections tensor rank must be 3, got {}", t.rank())));
                }
                match t.static_dim(1) {
                    Some(v) if v == 4 + nc + 32 => {}
                    _ => {
                        return Err(CErr::package(
                            &path,
                            format!("detections tensor channels must be {} (4+nc+32)", 4 + nc + 32),
                        ))
                    }
                }
            }
            (Task::Segmentation, "prototypes") => {
                if t.rank() != 4 {
                    return Err(CErr::package(&path, format!("prototypes tensor rank must be 4, got {}", t.rank())));
                }
                match t.static_dim(1) {
                    Some(32) => {}
                    _ => return Err(CErr::package(&path, "prototypes tensor channels must be 32")),
                }
                let (hm, wm) = (h / 4, w / 4);
                if let Some(v) = t.static_dim(2) {
                    if v != hm {
                        return Err(CErr::package(&path, format!("prototypes spatial height must be {hm}")));
                    }
                }
                if let Some(v) = t.static_dim(3) {
                    if v != wm {
                        return Err(CErr::package(&path, format!("prototypes spatial width must be {wm}")));
                    }
                }
            }
            (Task::Obb, "detections") => {
                if t.rank() != 3 {
                    return Err(CErr::package(&path, format!("detections tensor rank must be 3, got {}", t.rank())));
                }
                match t.static_dim(1) {
                    Some(v) if v == 8 + nc => {}
                    _ => {
                        return Err(CErr::package(
                            &path,
                            format!("detections tensor channels must be {} (8+nc)", 8 + nc),
                        ))
                    }
                }
            }
            (Task::Pose, "pose_detections") => {
                if t.rank() != 3 {
                    return Err(CErr::package(
                        &path,
                        format!("pose_detections tensor rank must be 3, got {}", t.rank()),
                    ));
                }
                match t.static_dim(1) {
                    Some(v) if v == 4 + nc + 3 * nk => {}
                    _ => {
                        return Err(CErr::package(
                            &path,
                            format!("pose_detections tensor channels must be {} (4+nc+3*nk)", 4 + nc + 3 * nk),
                        ))
                    }
                }
            }
            _ => {}
        }
    }
    Ok(())
}

