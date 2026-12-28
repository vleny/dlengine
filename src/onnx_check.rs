use crate::err::{CErr, CResult, Code};
use crate::manifest::{Binding, EngineCapabilities, Manifest, Precision, Task, engine_capabilities};
use crate::proto::onnx as onnx_pb;
use bytes::Buf;
use prost::encoding::{DecodeContext, WireType, decode_key, decode_varint, skip_field};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

pub const FLOAT32: i32 = 1;
pub const FLOAT16: i32 = 10;

/// Human-readable ONNX tensor dtype name for diagnostics.
pub fn dtype_name(elem_type: i32) -> String {
    match elem_type {
        1 => "float32".to_string(),
        2 => "uint8".to_string(),
        3 => "int8".to_string(),
        4 => "uint16".to_string(),
        5 => "int16".to_string(),
        6 => "int32".to_string(),
        7 => "int64".to_string(),
        8 => "string".to_string(),
        9 => "bool".to_string(),
        10 => "float16".to_string(),
        11 => "float64".to_string(),
        12 => "uint32".to_string(),
        13 => "uint64".to_string(),
        16 => "bfloat16".to_string(),
        other => format!("elem_type_{other}"),
    }
}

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

impl GraphInfo {
    /// Model precision determined by the graph input dtype (validated to match all required
    /// outputs). Empty or unvalidated graphs return `None`.
    pub fn precision(&self) -> Option<Precision> {
        self.inputs.first().and_then(|t| Precision::from_elem_type(t.elem_type))
    }

    /// True when every input and output dimension is static, so ORT may safely reuse a
    /// memory pattern across runs. Empty graphs (metadata unavailable) return false.
    pub fn all_static(&self) -> bool {
        let static_tensor =
            |t: &TensorInfo| !t.dims.is_empty() && t.dims.iter().all(|d| matches!(d, Dim::Static(_)));
        !self.inputs.is_empty() && !self.outputs.is_empty()
            && self.inputs.iter().all(static_tensor)
            && self.outputs.iter().all(static_tensor)
    }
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

// ---------------------------------------------------------------------------
// Fallible ONNX protobuf decoder
//
// Graph validation only needs a small subset of the ONNX protobuf schema (opset imports, graph
// inputs/outputs/initializers, tensor external-data markers and nested subgraphs). Decoding the
// generated structs would copy large repeated fields and grow vectors infallibly; this decoder
// walks the wire format once, skips fields that validation ignores (including `raw_data`
// payloads) without copying, and reserves every vector fallibly.
// ---------------------------------------------------------------------------

const MAX_DECODE_DEPTH: u32 = 100;

enum OnnxDecodeError {
    Invalid(String),
    OutOfMemory,
}

impl std::fmt::Display for OnnxDecodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            OnnxDecodeError::Invalid(m) => f.write_str(m),
            OnnxDecodeError::OutOfMemory => f.write_str("out of memory decoding ONNX model"),
        }
    }
}

fn dec_err(msg: impl Into<String>) -> OnnxDecodeError {
    OnnxDecodeError::Invalid(msg.into())
}

fn wire_type_name(w: WireType) -> &'static str {
    match w {
        WireType::Varint => "varint",
        WireType::SixtyFourBit => "64-bit",
        WireType::LengthDelimited => "length-delimited",
        WireType::StartGroup => "start-group",
        WireType::EndGroup => "end-group",
        WireType::ThirtyTwoBit => "32-bit",
    }
}

fn check_wire(tag: u32, actual: WireType, expected: WireType) -> Result<(), OnnxDecodeError> {
    if actual == expected {
        Ok(())
    } else {
        Err(dec_err(format!("invalid wire type {} for field {tag}", wire_type_name(actual))))
    }
}

/// Decode a length-delimited submessage of `len` bytes into a fallible-owned value. The buffer
/// must contain the whole submessage; trailing bytes inside the delimiter are rejected.
fn decode_submessage<T: Default>(
    buf: &mut BufView<'_>,
    wire: WireType,
    depth: u32,
    f: impl FnOnce(&mut BufView<'_>, u32, &mut T) -> Result<(), OnnxDecodeError>,
) -> Result<T, OnnxDecodeError> {
    check_wire(0, wire, WireType::LengthDelimited)?;
    let len = decode_varint(buf).map_err(|e| dec_err(e.to_string()))?;
    if len > buf.remaining() as u64 {
        return Err(dec_err("buffer underflow"));
    }
    let len = len as usize;
    if depth == 0 {
        return Err(dec_err("recursion limit reached"));
    }
    // Work on a bounded view so a submessage cannot read past its declared length.
    let mut view = BufView { inner: buf, remaining: len };
    let mut value = T::default();
    let res = f(&mut view, depth - 1, &mut value);
    if res.is_err() {
        // Consume nothing further; the caller aborts decoding on error.
        return res.map(|_| value);
    }
    if view.remaining > 0 {
        return Err(dec_err("delimited length exceeded"));
    }
    Ok(value)
}

/// Bounded cursor over another `Buf`. Deliberately non-generic: a generic
/// `impl<B: Buf> Buf for BufView<'_, B>` makes trait resolution recurse through the blanket
/// `impl<T: Buf + ?Sized> Buf for &mut T` and overflow.
struct BufView<'a> {
    inner: &'a mut dyn Buf,
    remaining: usize,
}

impl Buf for BufView<'_> {
    fn remaining(&self) -> usize {
        // A failed refill can shorten the stream beneath any number of nested views.
        self.remaining.min(self.inner.remaining())
    }
    fn chunk(&self) -> &[u8] {
        let c = self.inner.chunk();
        &c[..c.len().min(self.remaining)]
    }
    fn advance(&mut self, cnt: usize) {
        assert!(cnt <= self.remaining);
        self.inner.advance(cnt);
        self.remaining -= cnt;
    }
}

fn skip_value(tag: u32, wire: WireType, buf: &mut BufView<'_>, depth: u32) -> Result<(), OnnxDecodeError> {
    if depth == 0 {
        return Err(dec_err("recursion limit reached"));
    }
    match wire {
        WireType::StartGroup => skip_group(tag, buf, depth),
        WireType::EndGroup => Err(dec_err("unexpected end group tag")),
        _ => skip_field(wire, tag, buf, DecodeContext::default()).map_err(|e| dec_err(e.to_string())),
    }
}

fn skip_group(tag: u32, buf: &mut BufView<'_>, depth: u32) -> Result<(), OnnxDecodeError> {
    if depth == 0 {
        return Err(dec_err("recursion limit reached"));
    }
    loop {
        if buf.remaining() == 0 {
            return Err(dec_err("buffer underflow"));
        }
        let (inner_tag, inner_wire) = decode_key(buf).map_err(|e| dec_err(e.to_string()))?;
        match inner_wire {
            WireType::EndGroup => {
                if inner_tag != tag {
                    return Err(dec_err("unexpected end group tag"));
                }
                return Ok(());
            }
            _ => skip_value(inner_tag, inner_wire, buf, depth - 1)?,
        }
    }
}

/// Decode a protobuf `string` field into a fallible-owned `String`. Invalid UTF-8 is rejected.
fn decode_string(wire: WireType, buf: &mut BufView<'_>) -> Result<String, OnnxDecodeError> {
    check_wire(0, wire, WireType::LengthDelimited)?;
    let len = decode_varint(buf).map_err(|e| dec_err(e.to_string()))?;
    if len > buf.remaining() as u64 {
        return Err(dec_err("buffer underflow"));
    }
    let len = len as usize;
    let mut bytes = crate::alloc::with_capacity::<u8>(len).map_err(|_| OnnxDecodeError::OutOfMemory)?;
    while bytes.len() < len {
        let chunk = buf.chunk();
        let n = chunk.len().min(len - bytes.len());
        if n == 0 {
            return Err(dec_err("buffer underflow"));
        }
        bytes.extend_from_slice(&chunk[..n]);
        buf.advance(n);
    }
    String::from_utf8(bytes).map_err(|_| dec_err("invalid string value: data is not UTF-8 encoded"))
}

fn skip_length_delimited(wire: WireType, buf: &mut BufView<'_>) -> Result<(), OnnxDecodeError> {
    check_wire(0, wire, WireType::LengthDelimited)?;
    let len = decode_varint(buf).map_err(|e| dec_err(e.to_string()))?;
    if len > buf.remaining() as u64 {
        return Err(dec_err("buffer underflow"));
    }
    buf.advance(len as usize);
    Ok(())
}

fn decode_varint_field(wire: WireType, buf: &mut BufView<'_>) -> Result<u64, OnnxDecodeError> {
    check_wire(0, wire, WireType::Varint)?;
    decode_varint(buf).map_err(|e| dec_err(e.to_string()))
}

fn push_fallible<T>(v: &mut Vec<T>, item: T) -> Result<(), OnnxDecodeError> {
    v.try_reserve(1).map_err(|_| OnnxDecodeError::OutOfMemory)?;
    v.push(item);
    Ok(())
}

fn decode_model(buf: &mut BufView<'_>, depth: u32, m: &mut onnx_pb::ModelProto) -> Result<(), OnnxDecodeError> {
    while buf.remaining() > 0 {
        let (tag, wire) = decode_key(buf).map_err(|e| dec_err(e.to_string()))?;
        match tag {
            7 => {
                let sub = decode_submessage::<onnx_pb::GraphProto>(buf, wire, depth, decode_graph)?;
                match &mut m.graph {
                    Some(g) => merge_graph(sub, g)?,
                    None => m.graph = Some(sub),
                }
            }
            8 => push_fallible(
                &mut m.opset_import,
                decode_submessage::<onnx_pb::OperatorSetIdProto>(buf, wire, depth, decode_opset_id)?,
            )?,
            20 => push_fallible(
                &mut m.training_info,
                decode_submessage::<onnx_pb::TrainingInfoProto>(buf, wire, depth, decode_training_info)?,
            )?,
            25 => push_fallible(
                &mut m.functions,
                decode_submessage::<onnx_pb::FunctionProto>(buf, wire, depth, decode_function)?,
            )?,
            _ => skip_value(tag, wire, buf, depth)?,
        }
    }
    Ok(())
}

fn merge_graph(src: onnx_pb::GraphProto, dst: &mut onnx_pb::GraphProto) -> Result<(), OnnxDecodeError> {
    for n in src.node {
        push_fallible(&mut dst.node, n)?;
    }
    if src.name.is_some() {
        dst.name = src.name;
    }
    for t in src.initializer {
        push_fallible(&mut dst.initializer, t)?;
    }
    for s in src.sparse_initializer {
        push_fallible(&mut dst.sparse_initializer, s)?;
    }
    for i in src.input {
        push_fallible(&mut dst.input, i)?;
    }
    for o in src.output {
        push_fallible(&mut dst.output, o)?;
    }
    for v in src.value_info {
        push_fallible(&mut dst.value_info, v)?;
    }
    Ok(())
}

fn decode_opset_id(
    buf: &mut BufView<'_>,
    depth: u32,
    m: &mut onnx_pb::OperatorSetIdProto,
) -> Result<(), OnnxDecodeError> {
    while buf.remaining() > 0 {
        let (tag, wire) = decode_key(buf).map_err(|e| dec_err(e.to_string()))?;
        match tag {
            1 => m.domain = Some(decode_string(wire, buf)?),
            2 => m.version = Some(decode_varint_field(wire, buf)? as i64),
            _ => skip_value(tag, wire, buf, depth)?,
        }
    }
    Ok(())
}

fn decode_training_info(
    buf: &mut BufView<'_>,
    depth: u32,
    m: &mut onnx_pb::TrainingInfoProto,
) -> Result<(), OnnxDecodeError> {
    while buf.remaining() > 0 {
        let (tag, wire) = decode_key(buf).map_err(|e| dec_err(e.to_string()))?;
        match tag {
            1 => {
                let sub = decode_submessage::<onnx_pb::GraphProto>(buf, wire, depth, decode_graph)?;
                match &mut m.initialization {
                    Some(g) => merge_graph(sub, g)?,
                    None => m.initialization = Some(sub),
                }
            }
            2 => {
                let sub = decode_submessage::<onnx_pb::GraphProto>(buf, wire, depth, decode_graph)?;
                match &mut m.algorithm {
                    Some(g) => merge_graph(sub, g)?,
                    None => m.algorithm = Some(sub),
                }
            }
            _ => skip_value(tag, wire, buf, depth)?,
        }
    }
    Ok(())
}

fn decode_function(buf: &mut BufView<'_>, depth: u32, m: &mut onnx_pb::FunctionProto) -> Result<(), OnnxDecodeError> {
    while buf.remaining() > 0 {
        let (tag, wire) = decode_key(buf).map_err(|e| dec_err(e.to_string()))?;
        match tag {
            7 => push_fallible(&mut m.node, decode_submessage::<onnx_pb::NodeProto>(buf, wire, depth, decode_node)?)?,
            11 => push_fallible(
                &mut m.attribute_proto,
                decode_submessage::<onnx_pb::AttributeProto>(buf, wire, depth, decode_attribute)?,
            )?,
            _ => skip_value(tag, wire, buf, depth)?,
        }
    }
    Ok(())
}

fn decode_graph(buf: &mut BufView<'_>, depth: u32, g: &mut onnx_pb::GraphProto) -> Result<(), OnnxDecodeError> {
    while buf.remaining() > 0 {
        let (tag, wire) = decode_key(buf).map_err(|e| dec_err(e.to_string()))?;
        match tag {
            1 => push_fallible(&mut g.node, decode_submessage::<onnx_pb::NodeProto>(buf, wire, depth, decode_node)?)?,
            5 => push_fallible(
                &mut g.initializer,
                decode_submessage::<onnx_pb::TensorProto>(buf, wire, depth, decode_tensor)?,
            )?,
            11 => push_fallible(
                &mut g.input,
                decode_submessage::<onnx_pb::ValueInfoProto>(buf, wire, depth, decode_value_info)?,
            )?,
            12 => push_fallible(
                &mut g.output,
                decode_submessage::<onnx_pb::ValueInfoProto>(buf, wire, depth, decode_value_info)?,
            )?,
            13 => push_fallible(
                &mut g.value_info,
                decode_submessage::<onnx_pb::ValueInfoProto>(buf, wire, depth, decode_value_info)?,
            )?,
            15 => push_fallible(
                &mut g.sparse_initializer,
                decode_submessage::<onnx_pb::SparseTensorProto>(buf, wire, depth, decode_sparse_tensor)?,
            )?,
            _ => skip_value(tag, wire, buf, depth)?,
        }
    }
    Ok(())
}

fn decode_node(buf: &mut BufView<'_>, depth: u32, n: &mut onnx_pb::NodeProto) -> Result<(), OnnxDecodeError> {
    while buf.remaining() > 0 {
        let (tag, wire) = decode_key(buf).map_err(|e| dec_err(e.to_string()))?;
        match tag {
            5 => push_fallible(
                &mut n.attribute,
                decode_submessage::<onnx_pb::AttributeProto>(buf, wire, depth, decode_attribute)?,
            )?,
            _ => skip_value(tag, wire, buf, depth)?,
        }
    }
    Ok(())
}

fn decode_attribute(buf: &mut BufView<'_>, depth: u32, a: &mut onnx_pb::AttributeProto) -> Result<(), OnnxDecodeError> {
    while buf.remaining() > 0 {
        let (tag, wire) = decode_key(buf).map_err(|e| dec_err(e.to_string()))?;
        match tag {
            5 => {
                let sub = decode_submessage::<onnx_pb::TensorProto>(buf, wire, depth, decode_tensor)?;
                match &mut a.t {
                    Some(d) => merge_tensor(sub, d)?,
                    None => a.t = Some(sub),
                }
            }
            6 => {
                let sub = decode_submessage::<onnx_pb::GraphProto>(buf, wire, depth, decode_graph)?;
                match &mut a.g {
                    Some(d) => merge_graph(sub, d)?,
                    None => a.g = Some(sub),
                }
            }
            10 => push_fallible(
                &mut a.tensors,
                decode_submessage::<onnx_pb::TensorProto>(buf, wire, depth, decode_tensor)?,
            )?,
            11 => {
                push_fallible(&mut a.graphs, decode_submessage::<onnx_pb::GraphProto>(buf, wire, depth, decode_graph)?)?
            }
            22 => {
                let sub = decode_submessage::<onnx_pb::SparseTensorProto>(buf, wire, depth, decode_sparse_tensor)?;
                match &mut a.sparse_tensor {
                    Some(d) => merge_sparse_tensor(sub, d)?,
                    None => a.sparse_tensor = Some(sub),
                }
            }
            23 => push_fallible(
                &mut a.sparse_tensors,
                decode_submessage::<onnx_pb::SparseTensorProto>(buf, wire, depth, decode_sparse_tensor)?,
            )?,
            _ => skip_value(tag, wire, buf, depth)?,
        }
    }
    Ok(())
}

fn merge_tensor(src: onnx_pb::TensorProto, dst: &mut onnx_pb::TensorProto) -> Result<(), OnnxDecodeError> {
    if src.name.is_some() {
        dst.name = src.name;
    }
    for e in src.external_data {
        push_fallible(&mut dst.external_data, e)?;
    }
    if src.data_location.is_some() {
        dst.data_location = src.data_location;
    }
    Ok(())
}

fn merge_sparse_tensor(
    src: onnx_pb::SparseTensorProto,
    dst: &mut onnx_pb::SparseTensorProto,
) -> Result<(), OnnxDecodeError> {
    if let Some(v) = src.values {
        match &mut dst.values {
            Some(d) => merge_tensor(v, d)?,
            None => dst.values = Some(v),
        }
    }
    if let Some(i) = src.indices {
        match &mut dst.indices {
            Some(d) => merge_tensor(i, d)?,
            None => dst.indices = Some(i),
        }
    }
    Ok(())
}

fn decode_tensor(buf: &mut BufView<'_>, depth: u32, t: &mut onnx_pb::TensorProto) -> Result<(), OnnxDecodeError> {
    while buf.remaining() > 0 {
        let (tag, wire) = decode_key(buf).map_err(|e| dec_err(e.to_string()))?;
        match tag {
            8 => t.name = Some(decode_string(wire, buf)?),
            9 => skip_length_delimited(wire, buf)?,
            13 => push_fallible(
                &mut t.external_data,
                decode_submessage::<onnx_pb::StringStringEntryProto>(buf, wire, depth, decode_string_entry)?,
            )?,
            14 => t.data_location = Some(decode_varint_field(wire, buf)? as i32),
            _ => skip_value(tag, wire, buf, depth)?,
        }
    }
    Ok(())
}

fn decode_string_entry(
    buf: &mut BufView<'_>,
    depth: u32,
    m: &mut onnx_pb::StringStringEntryProto,
) -> Result<(), OnnxDecodeError> {
    while buf.remaining() > 0 {
        let (tag, wire) = decode_key(buf).map_err(|e| dec_err(e.to_string()))?;
        match tag {
            1 => m.key = Some(decode_string(wire, buf)?),
            2 => m.value = Some(decode_string(wire, buf)?),
            _ => skip_value(tag, wire, buf, depth)?,
        }
    }
    Ok(())
}

fn decode_sparse_tensor(
    buf: &mut BufView<'_>,
    depth: u32,
    s: &mut onnx_pb::SparseTensorProto,
) -> Result<(), OnnxDecodeError> {
    while buf.remaining() > 0 {
        let (tag, wire) = decode_key(buf).map_err(|e| dec_err(e.to_string()))?;
        match tag {
            1 => {
                let sub = decode_submessage::<onnx_pb::TensorProto>(buf, wire, depth, decode_tensor)?;
                match &mut s.values {
                    Some(d) => merge_tensor(sub, d)?,
                    None => s.values = Some(sub),
                }
            }
            2 => {
                let sub = decode_submessage::<onnx_pb::TensorProto>(buf, wire, depth, decode_tensor)?;
                match &mut s.indices {
                    Some(d) => merge_tensor(sub, d)?,
                    None => s.indices = Some(sub),
                }
            }
            _ => skip_value(tag, wire, buf, depth)?,
        }
    }
    Ok(())
}

fn decode_value_info(
    buf: &mut BufView<'_>,
    depth: u32,
    v: &mut onnx_pb::ValueInfoProto,
) -> Result<(), OnnxDecodeError> {
    while buf.remaining() > 0 {
        let (tag, wire) = decode_key(buf).map_err(|e| dec_err(e.to_string()))?;
        match tag {
            1 => v.name = Some(decode_string(wire, buf)?),
            2 => {
                let sub = decode_submessage::<onnx_pb::TypeProto>(buf, wire, depth, decode_type)?;
                match &mut v.r#type {
                    Some(d) => merge_type(sub, d)?,
                    None => v.r#type = Some(sub),
                }
            }
            _ => skip_value(tag, wire, buf, depth)?,
        }
    }
    Ok(())
}

fn merge_type(src: onnx_pb::TypeProto, dst: &mut onnx_pb::TypeProto) -> Result<(), OnnxDecodeError> {
    if src.denotation.is_some() {
        dst.denotation = src.denotation;
    }
    match (src.value, &mut dst.value) {
        (Some(onnx_pb::type_proto::Value::TensorType(t)), Some(onnx_pb::type_proto::Value::TensorType(d))) => {
            merge_type_tensor(t, d)?;
        }
        (Some(v), _) => dst.value = Some(v),
        (None, _) => {}
    }
    Ok(())
}

fn merge_type_tensor(
    src: onnx_pb::type_proto::Tensor,
    dst: &mut onnx_pb::type_proto::Tensor,
) -> Result<(), OnnxDecodeError> {
    if src.elem_type.is_some() {
        dst.elem_type = src.elem_type;
    }
    if let Some(shape) = src.shape {
        match &mut dst.shape {
            Some(d) => merge_shape(shape, d)?,
            None => dst.shape = Some(shape),
        }
    }
    Ok(())
}

fn merge_shape(src: onnx_pb::TensorShapeProto, dst: &mut onnx_pb::TensorShapeProto) -> Result<(), OnnxDecodeError> {
    for d in src.dim {
        push_fallible(&mut dst.dim, d)?;
    }
    Ok(())
}

fn decode_type(buf: &mut BufView<'_>, depth: u32, t: &mut onnx_pb::TypeProto) -> Result<(), OnnxDecodeError> {
    while buf.remaining() > 0 {
        let (tag, wire) = decode_key(buf).map_err(|e| dec_err(e.to_string()))?;
        match tag {
            1 => {
                let sub = decode_submessage::<onnx_pb::type_proto::Tensor>(buf, wire, depth, decode_type_tensor)?;
                match &mut t.value {
                    Some(onnx_pb::type_proto::Value::TensorType(d)) => merge_type_tensor(sub, d)?,
                    _ => t.value = Some(onnx_pb::type_proto::Value::TensorType(sub)),
                }
            }
            4 | 5 | 8 | 9 => {
                // Non-tensor value types: keep the oneof last-wins semantics without materializing
                // their nested type trees (validation rejects them as non-tensor inputs/outputs).
                skip_length_delimited(wire, buf)?;
                t.value = None;
            }
            _ => skip_value(tag, wire, buf, depth)?,
        }
    }
    Ok(())
}

fn decode_type_tensor(
    buf: &mut BufView<'_>,
    depth: u32,
    t: &mut onnx_pb::type_proto::Tensor,
) -> Result<(), OnnxDecodeError> {
    while buf.remaining() > 0 {
        let (tag, wire) = decode_key(buf).map_err(|e| dec_err(e.to_string()))?;
        match tag {
            1 => t.elem_type = Some(decode_varint_field(wire, buf)? as i32),
            2 => {
                let sub = decode_submessage::<onnx_pb::TensorShapeProto>(buf, wire, depth, decode_shape)?;
                match &mut t.shape {
                    Some(d) => merge_shape(sub, d)?,
                    None => t.shape = Some(sub),
                }
            }
            _ => skip_value(tag, wire, buf, depth)?,
        }
    }
    Ok(())
}

fn decode_shape(buf: &mut BufView<'_>, depth: u32, s: &mut onnx_pb::TensorShapeProto) -> Result<(), OnnxDecodeError> {
    while buf.remaining() > 0 {
        let (tag, wire) = decode_key(buf).map_err(|e| dec_err(e.to_string()))?;
        match tag {
            1 => push_fallible(
                &mut s.dim,
                decode_submessage::<onnx_pb::tensor_shape_proto::Dimension>(buf, wire, depth, decode_dimension)?,
            )?,
            _ => skip_value(tag, wire, buf, depth)?,
        }
    }
    Ok(())
}

fn decode_dimension(
    buf: &mut BufView<'_>,
    depth: u32,
    d: &mut onnx_pb::tensor_shape_proto::Dimension,
) -> Result<(), OnnxDecodeError> {
    use onnx_pb::tensor_shape_proto::dimension::Value;
    while buf.remaining() > 0 {
        let (tag, wire) = decode_key(buf).map_err(|e| dec_err(e.to_string()))?;
        match tag {
            1 => d.value = Some(Value::DimValue(decode_varint_field(wire, buf)? as i64)),
            2 => {
                let _ = decode_string(wire, buf)?;
                d.value = Some(Value::DimParam(String::new()));
            }
            _ => skip_value(tag, wire, buf, depth)?,
        }
    }
    Ok(())
}

/// Graph metadata decoded from `model.onnx` before Profile-specific validation.
pub(crate) struct RawGraph {
    pub inputs: Vec<TensorInfo>,
    pub outputs: Vec<TensorInfo>,
    pub initializer_names: BTreeSet<String>,
    pub opset: i64,
}

/// Decode graph metadata and run the generic graph checks (default opset positive, no external
/// data, bindings names, engine-declared opset range) without Profile-specific validation.
pub(crate) fn parse_onnx_raw(
    data: &[u8],
    input_bindings: &[Binding],
    output_bindings: &[Binding],
    caps: Option<&EngineCapabilities>,
) -> CResult<RawGraph> {
    parse_onnx_raw_buf(data, input_bindings, output_bindings, caps)
}

fn parse_onnx_raw_buf(
    mut buf: impl Buf,
    input_bindings: &[Binding],
    output_bindings: &[Binding],
    caps: Option<&EngineCapabilities>,
) -> CResult<RawGraph> {
    let remaining = buf.remaining();
    let mut buf = BufView { inner: &mut buf, remaining };
    let mut model = onnx_pb::ModelProto::default();
    decode_model(&mut buf, MAX_DECODE_DEPTH, &mut model).map_err(|e| match e {
        OnnxDecodeError::OutOfMemory => {
            CErr::path(crate::err::Code::EngineUnavailable, "model.onnx", "out of memory decoding ONNX model")
        }
        OnnxDecodeError::Invalid(m) => CErr::package("model.onnx", format!("invalid ONNX model: {m}")),
    })?;
    let graph = model.graph.as_ref().ok_or_else(|| CErr::package("model.onnx", "ONNX model has no graph"))?;

    // opset: default domain must be present and supported
    let mut default_opset: Option<i64> = None;
    for op in &model.opset_import {
        let domain = op.domain.as_deref().unwrap_or("");
        if domain.is_empty() || domain == "ai.onnx" {
            if default_opset.is_some() {
                return Err(CErr::package("model.onnx", "ONNX model has multiple default-domain opset_import entries"));
            }
            default_opset = Some(op.version.unwrap_or(0));
        }
    }
    let opset = default_opset.ok_or_else(|| CErr::package("model.onnx", "ONNX model has no default opset_import"))?;
    if opset <= 0 {
        return Err(CErr::package("model.onnx", format!("invalid ONNX opset {opset}")));
    }

    if model_external(&model) {
        return Err(CErr::package("model.onnx", "ONNX model references external data, which is not allowed"));
    }

    let mut init = BTreeSet::new();
    collect_graph(graph, &mut init);

    let mut inputs = Vec::new();
    for vi in &graph.input {
        let (name, info) = tensor_from_vi(vi);
        if init.contains(&name) {
            continue;
        }
        let info = info.ok_or_else(|| CErr::package("model.onnx", format!("graph input `{name}` is not a tensor")))?;
        inputs.push(info);
    }
    let mut outputs = Vec::new();
    for vi in &graph.output {
        let (name, info) = tensor_from_vi(vi);
        let info = info.ok_or_else(|| CErr::package("model.onnx", format!("graph output `{name}` is not a tensor")))?;
        outputs.push(info);
    }

    // Cross-validate bindings names against graph tensors
    let input_names: BTreeSet<&str> = inputs.iter().map(|i| i.name.as_str()).collect();
    let output_names: BTreeSet<&str> = outputs.iter().map(|o| o.name.as_str()).collect();
    for (i, b) in input_bindings.iter().enumerate() {
        if !input_names.contains(b.name.as_str()) {
            return Err(CErr::package(
                format!("bindings.inputs[{i}].name"),
                format!("graph input `{}` not found", b.name),
            ));
        }
    }
    for (i, b) in output_bindings.iter().enumerate() {
        if !output_names.contains(b.name.as_str()) {
            return Err(CErr::package(
                format!("bindings.outputs[{i}].name"),
                format!("graph output `{}` not found", b.name),
            ));
        }
    }

    // Engine-declared default-domain opset range (model-package §6 / inference-protocol §2.1).
    if let Some(caps) = caps {
        if !caps.supports_opset(opset) {
            return Err(CErr::path(Code::UnsupportedOpset, "model.onnx", format!("unsupported ONNX opset {opset}")));
        }
    }

    Ok(RawGraph { inputs, outputs, initializer_names: init, opset })
}

/// Complete Profile-specific validation on decoded graph metadata.
pub(crate) fn finish_graph(raw: RawGraph, manifest: &Manifest) -> CResult<GraphInfo> {
    validate_profile_tensors(manifest, &raw.inputs, &raw.outputs)?;
    let batchable = is_batchable(manifest, &raw.inputs, &raw.outputs);
    Ok(GraphInfo {
        inputs: raw.inputs,
        outputs: raw.outputs,
        initializer_names: raw.initializer_names,
        batchable,
        opset: raw.opset,
    })
}

fn parse_onnx_buf(
    buf: impl Buf,
    manifest: &Manifest,
    caps: Option<&EngineCapabilities>,
) -> CResult<GraphInfo> {
    let raw = parse_onnx_raw_buf(buf, &manifest.inputs, &manifest.outputs, caps)?;
    let graph = finish_graph(raw, manifest)?;
    check_precision_supported(&graph, caps)?;
    Ok(graph)
}

/// Reject a valid same-precision model whose precision the engine does not declare after
/// Profile data contract and tensor validation have passed (inference-protocol §2.1).
pub(crate) fn check_precision_supported(graph: &GraphInfo, caps: Option<&EngineCapabilities>) -> CResult<()> {
    let Some(caps) = caps else { return Ok(()) };
    let Some(precision) = graph.precision() else { return Ok(()) };
    if !caps.supports_precision(precision) {
        return Err(CErr::path(
            Code::UnsupportedPrecision,
            "model.onnx",
            format!("unsupported model precision {}", precision.as_str()),
        ));
    }
    Ok(())
}

/// batchability: all bound inputs and all required outputs have dynamic batch dim
fn is_batchable(manifest: &Manifest, inputs: &[TensorInfo], outputs: &[TensorInfo]) -> bool {
    let mut batchable = true;
    for b in &manifest.inputs {
        match inputs.iter().find(|i| i.name == b.name) {
            Some(t) if t.batch_dynamic() => {}
            _ => batchable = false,
        }
    }
    for b in &manifest.outputs {
        match outputs.iter().find(|o| o.name == b.name) {
            Some(t) if t.batch_dynamic() => {}
            _ => batchable = false,
        }
    }
    batchable
}

/// Re-run the manifest/graph cross-validation on persisted graph metadata, so restoring a
/// persisted model yields the same conclusions as decoding the ONNX model again.
pub fn validate_graph_info(g: &GraphInfo, manifest: &Manifest) -> CResult<()> {
    if g.opset <= 0 {
        return Err(CErr::package("model.onnx", format!("invalid ONNX opset {}", g.opset)));
    }
    if !engine_capabilities().supports_opset(g.opset) {
        return Err(CErr::path(Code::UnsupportedOpset, "model.onnx", format!("unsupported ONNX opset {}", g.opset)));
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
    parse_onnx_with_caps(data, manifest, Some(engine_capabilities()))
}

/// Like [`parse_onnx`], but validates the default-domain opset against `caps` when provided.
/// `None` skips the engine-declared opset range (the conformance runner only enforces a range
/// when the case supplies `engine_capabilities`).
pub fn parse_onnx_with_caps(
    data: &[u8],
    manifest: &Manifest,
    caps: Option<&EngineCapabilities>,
) -> CResult<GraphInfo> {
    parse_onnx_buf(data, manifest, caps)
}

/// Decode and validate a model from a file without loading it into memory. Initializer
/// `raw_data` payloads are skipped, not copied. I/O failures are returned as `Err`.
pub fn parse_onnx_file(path: &Path, manifest: &Manifest) -> io::Result<CResult<GraphInfo>> {
    Ok(parse_onnx_file_with_sha256(path, manifest)?.graph)
}

/// Metadata extracted from an ONNX model without decoding weight payloads or validating against
/// a manifest. Used by `dlengine pack` to preset manifest fields from the model itself.
#[derive(Debug, Clone, Default)]
pub struct ExtractedOnnx {
    pub producer_name: Option<String>,
    pub producer_version: Option<String>,
    pub doc_string: Option<String>,
    pub metadata_props: Vec<(String, String)>,
    pub graph_name: Option<String>,
    pub graph_doc_string: Option<String>,
    pub graph_metadata_props: Vec<(String, String)>,
    pub opset: Option<i64>,
    /// Non-initializer graph input tensors.
    pub inputs: Vec<TensorInfo>,
    pub outputs: Vec<TensorInfo>,
}

#[derive(Default)]
struct ExtractAcc {
    ex: ExtractedOnnx,
    initializer_names: BTreeSet<String>,
    default_opset: Option<i64>,
}

fn decode_metadata_entry(
    buf: &mut BufView<'_>,
    wire: WireType,
    depth: u32,
    out: &mut Vec<(String, String)>,
) -> Result<(), OnnxDecodeError> {
    let entry = decode_submessage::<onnx_pb::StringStringEntryProto>(buf, wire, depth, decode_string_entry)?;
    if let (Some(k), Some(v)) = (entry.key, entry.value) {
        push_fallible(out, (k, v))?;
    }
    Ok(())
}

fn decode_extract_tensor_name(
    buf: &mut BufView<'_>,
    depth: u32,
    name: &mut Option<String>,
) -> Result<(), OnnxDecodeError> {
    while buf.remaining() > 0 {
        let (tag, wire) = decode_key(buf).map_err(|e| dec_err(e.to_string()))?;
        match tag {
            8 => *name = Some(decode_string(wire, buf)?),
            _ => skip_value(tag, wire, buf, depth)?,
        }
    }
    Ok(())
}

fn decode_extract_sparse_name(
    buf: &mut BufView<'_>,
    depth: u32,
    name: &mut Option<String>,
) -> Result<(), OnnxDecodeError> {
    while buf.remaining() > 0 {
        let (tag, wire) = decode_key(buf).map_err(|e| dec_err(e.to_string()))?;
        match tag {
            1 => decode_submessage::<()>(buf, wire, depth, |b, d, _| decode_extract_tensor_name(b, d, name))?,
            _ => skip_value(tag, wire, buf, depth)?,
        }
    }
    Ok(())
}

fn decode_extract_graph(buf: &mut BufView<'_>, depth: u32, acc: &mut ExtractAcc) -> Result<(), OnnxDecodeError> {
    while buf.remaining() > 0 {
        let (tag, wire) = decode_key(buf).map_err(|e| dec_err(e.to_string()))?;
        match tag {
            1 => skip_value(tag, wire, buf, depth)?,
            2 => acc.ex.graph_name = Some(decode_string(wire, buf)?),
            5 => {
                let mut name: Option<String> = None;
                decode_submessage::<()>(buf, wire, depth, |b, d, _| decode_extract_tensor_name(b, d, &mut name))?;
                if let Some(n) = name {
                    acc.initializer_names.insert(n);
                }
            }
            10 => acc.ex.graph_doc_string = Some(decode_string(wire, buf)?),
            11 => {
                let vi = decode_submessage::<onnx_pb::ValueInfoProto>(buf, wire, depth, decode_value_info)?;
                if let (_, Some(info)) = tensor_from_vi(&vi) {
                    push_fallible(&mut acc.ex.inputs, info)?;
                }
            }
            12 => {
                let vi = decode_submessage::<onnx_pb::ValueInfoProto>(buf, wire, depth, decode_value_info)?;
                if let (_, Some(info)) = tensor_from_vi(&vi) {
                    push_fallible(&mut acc.ex.outputs, info)?;
                }
            }
            15 => {
                let mut name: Option<String> = None;
                decode_submessage::<()>(buf, wire, depth, |b, d, _| decode_extract_sparse_name(b, d, &mut name))?;
                if let Some(n) = name {
                    acc.initializer_names.insert(n);
                }
            }
            16 => decode_metadata_entry(buf, wire, depth, &mut acc.ex.graph_metadata_props)?,
            _ => skip_value(tag, wire, buf, depth)?,
        }
    }
    Ok(())
}

fn decode_extract_model(buf: &mut BufView<'_>, depth: u32, acc: &mut ExtractAcc) -> Result<(), OnnxDecodeError> {
    while buf.remaining() > 0 {
        let (tag, wire) = decode_key(buf).map_err(|e| dec_err(e.to_string()))?;
        match tag {
            2 => acc.ex.producer_name = Some(decode_string(wire, buf)?),
            3 => acc.ex.producer_version = Some(decode_string(wire, buf)?),
            6 => acc.ex.doc_string = Some(decode_string(wire, buf)?),
            7 => decode_submessage::<()>(buf, wire, depth, |b, d, _| decode_extract_graph(b, d, acc))?,
            8 => {
                let op = decode_submessage::<onnx_pb::OperatorSetIdProto>(buf, wire, depth, decode_opset_id)?;
                let domain = op.domain.as_deref().unwrap_or("");
                if (domain.is_empty() || domain == "ai.onnx") && acc.default_opset.is_none() {
                    acc.default_opset = op.version;
                }
            }
            14 => decode_metadata_entry(buf, wire, depth, &mut acc.ex.metadata_props)?,
            _ => skip_value(tag, wire, buf, depth)?,
        }
    }
    Ok(())
}

/// Extract model metadata, graph tensor shapes and node names from ONNX bytes without copying
/// initializer payloads. This is a best-effort pre-scan for `dlengine pack`; the produced package
/// is still fully validated by [`parse_onnx`] before packing succeeds.
pub fn extract_onnx_metadata(data: &[u8]) -> CResult<ExtractedOnnx> {
    let remaining = data.len();
    let mut slice: &[u8] = data;
    let mut view = BufView { inner: &mut slice, remaining };
    let mut acc = ExtractAcc::default();
    decode_extract_model(&mut view, MAX_DECODE_DEPTH, &mut acc).map_err(|e| match e {
        OnnxDecodeError::OutOfMemory => {
            CErr::path(crate::err::Code::EngineUnavailable, "model.onnx", "out of memory decoding ONNX model")
        }
        OnnxDecodeError::Invalid(m) => CErr::package("model.onnx", format!("invalid ONNX model: {m}")),
    })?;
    let mut ex = acc.ex;
    let mut inputs = std::mem::take(&mut ex.inputs);
    inputs.retain(|t| !acc.initializer_names.contains(&t.name));
    ex.inputs = inputs;
    ex.opset = acc.default_opset;
    Ok(ex)
}

const STREAM_CHUNK_BYTES: usize = 64 * 1024;

/// `prost`'s slow varint path fixes its get_u8 count before the first advance. Keep that
/// many bytes available even if the next read fails, including through nested BufViews.
const VARINT_LOOKAHEAD: usize = 10;

struct StreamBuf<F, E> {
    read: F,
    unread: usize,
    buf: Vec<u8>,
    start: usize,
    end: usize,
    error: Option<E>,
}

impl<F, E> StreamBuf<F, E>
where
    F: FnMut(&mut [u8]) -> Result<usize, E>,
{
    fn refill(&mut self) {
        if self.unread == 0 || self.end - self.start >= VARINT_LOOKAHEAD {
            return;
        }
        // Keep at least one varint lookahead while unread data remains; otherwise fill the
        // fixed-size chunk so typical decoding reads and callbacks are chunked, not per-byte.
        // Carry only the short tail. Never write or hash these bytes a second time.
        self.buf.copy_within(self.start..self.end, 0);
        self.end -= self.start;
        self.start = 0;
        while self.unread > 0 && self.end < self.buf.len() {
            let want = self.unread.min(self.buf.len() - self.end);
            match (self.read)(&mut self.buf[self.end..self.end + want]) {
                Ok(0) => self.unread = 0,
                Ok(n) => {
                    self.end += n;
                    self.unread -= n;
                }
                Err(e) => {
                    self.error = Some(e);
                    self.unread = 0;
                }
            }
        }
    }
}

impl<F, E> Buf for StreamBuf<F, E>
where
    F: FnMut(&mut [u8]) -> Result<usize, E>,
{
    fn remaining(&self) -> usize {
        self.unread + (self.end - self.start)
    }

    fn chunk(&self) -> &[u8] {
        &self.buf[self.start..self.end]
    }

    fn advance(&mut self, mut cnt: usize) {
        // Skipped weights must pass through the same read path as decoded metadata.
        while cnt > 0 && self.start < self.end {
            let n = cnt.min(self.end - self.start);
            self.start += n;
            cnt -= n;
            self.refill();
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
    let file = File::open(path)?;
    let len = file.metadata()?.len();
    let parsed = parse_onnx_raw_stream(
        file,
        len,
        &manifest.inputs,
        &manifest.outputs,
        Some(engine_capabilities()),
        std::convert::identity,
        |_| Ok(()),
    )?;
    let caps = Some(engine_capabilities());
    let graph = parsed.graph.and_then(|raw| {
        let g = finish_graph(raw, manifest)?;
        check_precision_supported(&g, caps)?;
        Ok(g)
    });
    Ok(ParsedOnnxFile { graph, sha256: parsed.sha256 })
}

pub(crate) struct ParsedRawOnnxFile {
    pub graph: CResult<RawGraph>,
    pub sha256: String,
}

/// Decode at most `len` bytes. Each new chunk is delivered once, even if decoding fails
/// early. The caller can distinguish source errors from failures persisting the chunk.
pub(crate) fn parse_onnx_raw_stream<E>(
    mut source: impl Read,
    len: u64,
    input_bindings: &[Binding],
    output_bindings: &[Binding],
    caps: Option<&EngineCapabilities>,
    read_err: impl Fn(io::Error) -> E,
    mut on_chunk: impl FnMut(&[u8]) -> Result<(), E>,
) -> Result<ParsedRawOnnxFile, E> {
    let unread = usize::try_from(len)
        .map_err(|_| read_err(io::Error::new(io::ErrorKind::InvalidData, "model.onnx is too large")))?;
    let buf = crate::alloc::zeroed::<u8>(STREAM_CHUNK_BYTES)
        .map_err(|_| read_err(io::Error::new(io::ErrorKind::OutOfMemory, "out of memory allocating stream buffer")))?;
    let mut hasher = Sha256::new();
    let read = |dst: &mut [u8]| {
        let n = source.read(dst).map_err(&read_err)?;
        if n > 0 {
            on_chunk(&dst[..n])?;
            hasher.update(&dst[..n]);
        }
        Ok(n)
    };
    let mut reader = StreamBuf { read, unread, buf, start: 0, end: 0, error: None };
    reader.refill();
    let graph = parse_onnx_raw_buf(&mut reader, input_bindings, output_bindings, caps);
    // A graph error must not hide an I/O failure or leave the digest incomplete.
    reader.advance(reader.remaining());
    if let Some(e) = reader.error {
        return Err(e);
    }
    Ok(ParsedRawOnnxFile { graph, sha256: hex::encode(hasher.finalize()) })
}

/// Stream a file through SHA-256 in fixed-size chunks (constant memory).
pub fn sha256_file(path: &Path) -> io::Result<String> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = crate::alloc::zeroed::<u8>(STREAM_CHUNK_BYTES)
        .map_err(|_| io::Error::new(io::ErrorKind::OutOfMemory, "out of memory allocating stream buffer"))?;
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
    manifest.inputs.iter().enumerate().filter(|(_, b)| b.role == "image").map(|(i, _)| i).collect()
}

fn anchor_count(width: i64, height: i64) -> i64 {
    (width / 8) * (height / 8) + (width / 16) * (height / 16) + (width / 32) * (height / 32)
}

fn validate_profile_tensors(manifest: &Manifest, inputs: &[TensorInfo], outputs: &[TensorInfo]) -> CResult<()> {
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
    let in_precision = match Precision::from_elem_type(t.elem_type) {
        Some(p) => p,
        None => {
            return Err(CErr::package(
                &in_path,
                format!(
                    "input tensor dtype must be float32 or float16, got {}",
                    dtype_name(t.elem_type)
                ),
            ));
        }
    };
    if t.rank() != 4 {
        return Err(CErr::package(&in_path, format!("input tensor rank must be 4, got {}", t.rank())));
    }
    match &t.dims[0] {
        Dim::Static(v) if *v != 1 => {
            return Err(CErr::package(&in_path, format!("input batch dim must be 1 or dynamic, got {v}")));
        }
        _ => {}
    }
    match t.static_dim(1) {
        Some(3) => {}
        _ => return Err(CErr::package(&in_path, "input tensor channel dim must be 3")),
    }
    // Static dims must equal the profile input size; dynamic dims must accept it.
    // A symbolic dim (dim_param) is treated as accepting the size (dynamic axis).
    // Dynamic packages require both spatial axes to be dynamic axes.
    let is_dynamic_pkg = pd.input.dynamic.is_some();
    if is_dynamic_pkg {
        if !matches!(t.dims.get(2), Some(Dim::Dynamic)) {
            return Err(CErr::package(&in_path, "input tensor height must be dynamic for a dynamic model"));
        }
        if !matches!(t.dims.get(3), Some(Dim::Dynamic)) {
            return Err(CErr::package(&in_path, "input tensor width must be dynamic for a dynamic model"));
        }
    } else {
        match t.dims.get(2) {
            Some(Dim::Static(v)) if *v != h => {
                return Err(CErr::package(&in_path, format!("input tensor height must be {h}")));
            }
            _ => {}
        }
        match t.dims.get(3) {
            Some(Dim::Static(v)) if *v != w => {
                return Err(CErr::package(&in_path, format!("input tensor width must be {w}")));
            }
            _ => {}
        }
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
        match Precision::from_elem_type(t.elem_type) {
            None => {
                return Err(CErr::package(
                    &path,
                    format!(
                        "output tensor dtype must be float32 or float16, got {}",
                        dtype_name(t.elem_type)
                    ),
                ));
            }
            Some(p) if p != in_precision => {
                return Err(CErr::package(
                    &path,
                    format!(
                        "output tensor dtype {} must match input dtype {}",
                        dtype_name(t.elem_type),
                        dtype_name(in_precision.elem_type())
                    ),
                ));
            }
            Some(_) => {}
        }
        match &t.dims.first() {
            Some(Dim::Static(v)) if *v != 1 => {
                return Err(CErr::package(&path, format!("output batch dim must be 1 or dynamic, got {v}")));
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
                        ));
                    }
                }
                if is_dynamic_pkg && !matches!(t.dims.get(2), Some(Dim::Dynamic)) {
                    return Err(CErr::package(&path, "detections tensor anchors must be dynamic for a dynamic model"));
                }
                if let Some(v) = t.static_dim(2) {
                    if !is_dynamic_pkg && v != anchor_count(w, h) {
                        return Err(CErr::package(
                            &path,
                            format!("detections tensor anchors must be {} for the default input size", anchor_count(w, h)),
                        ));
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
                        ));
                    }
                }
                if is_dynamic_pkg && !matches!(t.dims.get(2), Some(Dim::Dynamic)) {
                    return Err(CErr::package(&path, "detections tensor anchors must be dynamic for a dynamic model"));
                }
                if let Some(v) = t.static_dim(2) {
                    if !is_dynamic_pkg && v != anchor_count(w, h) {
                        return Err(CErr::package(
                            &path,
                            format!("detections tensor anchors must be {} for the default input size", anchor_count(w, h)),
                        ));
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
                if is_dynamic_pkg {
                    if !matches!(t.dims.get(2), Some(Dim::Dynamic)) {
                        return Err(CErr::package(
                            &path,
                            "prototypes spatial height must be dynamic for a dynamic model",
                        ));
                    }
                    if !matches!(t.dims.get(3), Some(Dim::Dynamic)) {
                        return Err(CErr::package(
                            &path,
                            "prototypes spatial width must be dynamic for a dynamic model",
                        ));
                    }
                } else {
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
                        ));
                    }
                }
                if is_dynamic_pkg && !matches!(t.dims.get(2), Some(Dim::Dynamic)) {
                    return Err(CErr::package(&path, "detections tensor anchors must be dynamic for a dynamic model"));
                }
                if let Some(v) = t.static_dim(2) {
                    if !is_dynamic_pkg && v != anchor_count(w, h) {
                        return Err(CErr::package(
                            &path,
                            format!("detections tensor anchors must be {} for the default input size", anchor_count(w, h)),
                        ));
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
                        ));
                    }
                }
                if is_dynamic_pkg && !matches!(t.dims.get(2), Some(Dim::Dynamic)) {
                    return Err(CErr::package(
                        &path,
                        "pose_detections tensor anchors must be dynamic for a dynamic model",
                    ));
                }
                if let Some(v) = t.static_dim(2) {
                    if !is_dynamic_pkg && v != anchor_count(w, h) {
                        return Err(CErr::package(
                            &path,
                            format!(
                                "pose_detections tensor anchors must be {} for the default input size",
                                anchor_count(w, h)
                            ),
                        ));
                    }
                }
            }
            _ => {}
        }
    }
    Ok(())
}
