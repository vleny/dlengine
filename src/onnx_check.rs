use crate::err::{CErr, CResult};
use crate::manifest::{Binding, ColorFormat, Manifest, Task};
use crate::proto::onnx as onnx_pb;
use prost::Message;
use std::collections::{BTreeMap, BTreeSet};

pub const FLOAT32: i32 = 1;

#[derive(Debug, Clone)]
pub enum Dim {
    Static(i64),
    Dynamic,
}

#[derive(Debug, Clone)]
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

#[derive(Debug, Clone)]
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
    for n in &g.node {
        for a in &n.attribute {
            if let Some(sub) = &a.g {
                collect_graph(sub, init);
            }
            for sub in &a.graphs {
                collect_graph(sub, init);
            }
        }
    }
}

pub fn parse_onnx(data: &[u8], manifest: &Manifest) -> CResult<GraphInfo> {
    let model = onnx_pb::ModelProto::decode(data)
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
            default_opset = Some(op.version.unwrap_or(0));
        }
    }
    let opset = default_opset
        .ok_or_else(|| CErr::package("model.onnx", "ONNX model has no default opset_import"))?;
    if !(1..=23).contains(&opset) {
        return Err(CErr::package("model.onnx", format!("unsupported ONNX opset {opset}")));
    }

    // external data check: any tensor in initializers or attributes referencing external data
    fn has_external(t: &onnx_pb::TensorProto) -> bool {
        t.data_location == Some(1)
    }
    fn graph_external(g: &onnx_pb::GraphProto) -> bool {
        for t in &g.initializer {
            if has_external(t) {
                return true;
            }
        }
        for n in &g.node {
            for a in &n.attribute {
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
        }
        false
    }
    if graph_external(graph) {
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

    // batchability: all bound inputs and all required outputs have dynamic batch dim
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

    Ok(GraphInfo { inputs, outputs, initializer_names: init, batchable, opset })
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
    let in_binding_idx = input_indices(manifest)[0];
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

/// Find the graph output name bound to the given role.
pub fn bound_name<'a>(b: &'a [Binding], role: &str) -> &'a str {
    b.iter().find(|x| x.role == role).map(|x| x.name.as_str()).unwrap_or("")
}

pub fn color_proto(c: ColorFormat) -> crate::pb::ColorFormat {
    match c {
        ColorFormat::Rgb => crate::pb::ColorFormat::Rgb,
        ColorFormat::Bgr => crate::pb::ColorFormat::Bgr,
        ColorFormat::Gray => crate::pb::ColorFormat::Gray,
    }
}

/// Parse a manifest JSON string into a validated Manifest and raw JSON.
pub fn parse_manifest_bytes(bytes: &[u8]) -> CResult<(serde_json::Value, Manifest)> {
    let v: serde_json::Value = serde_json::from_slice(bytes)
        .map_err(|e| CErr::package("manifest", format!("manifest.json is not valid JSON: {e}")))?;
    let m = crate::manifest::validate_manifest_value(&v)
        .map_err(|e| if e.field_path.as_deref() == Some("manifest") { e } else { e })?;
    Ok((v, m))
}

/// Helper: map param overrides from manifest for LoadModelResponse.
pub fn effective_params_map(m: &Manifest) -> BTreeMap<String, crate::manifest::ParamValue> {
    m.inference_params.clone()
}
