//! Result export (`--format jsonl|coco|yolo`) and overlay rendering (`--render`) for `predict`.

use crate::imaging;
use crate::manifest::Task;
use crate::pb;
use crate::vlenym;
use crate::geom;
use serde::Serialize;
use std::path::{Path, PathBuf};

/// Annotation export formats for `predict --format`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum ExportFormat {
    Jsonl,
    Coco,
    Yolo,
}

impl ExportFormat {
    pub fn as_str(self) -> &'static str {
        match self {
            ExportFormat::Jsonl => "jsonl",
            ExportFormat::Coco => "coco",
            ExportFormat::Yolo => "yolo",
        }
    }
}

/// Original image dimensions used for COCO records and YOLO normalization.
#[derive(Debug, Clone, Copy)]
pub struct ImageDims {
    pub width: u32,
    pub height: u32,
}

/// Read the model's class label list from the `.vlenym` manifest (`profile_data.labels`).
/// Returns an empty list when the manifest cannot be read; callers fall back to labels seen
/// in detections.
pub fn read_labels(model_path: &Path) -> Vec<String> {
    let Ok(data) = std::fs::read(model_path) else { return Vec::new() };
    let Ok(mut c) = vlenym::Container::open_inspect(data) else { return Vec::new() };
    let Ok(bytes) = c.read_entry_limited("manifest.json", Some(vlenym::MAX_MANIFEST_BYTES)) else {
        return Vec::new();
    };
    let Ok(v) = serde_json::from_slice::<serde_json::Value>(&bytes) else { return Vec::new() };
    v.get("profile_data")
        .and_then(|p| p.get("labels"))
        .and_then(|l| l.as_array())
        .map(|arr| arr.iter().filter_map(|x| x.as_str().map(str::to_string)).collect())
        .unwrap_or_default()
}

/// Read original image dimensions without decoding pixels.
pub fn image_dims(path: &Path) -> Result<ImageDims, String> {
    let data = std::fs::read(path).map_err(|e| format!("cannot read image `{}`: {e}", path.display()))?;
    let info = imaging::decode_info(&data, None)
        .map_err(|e| format!("cannot inspect image `{}`: {}: {}", path.display(), e.code(), e.message()))?;
    Ok(ImageDims { width: info.width, height: info.height })
}

// ---------------- JSONL ----------------

#[derive(Serialize)]
struct JsonlLine<'a> {
    source: String,
    width: u32,
    height: u32,
    detections: Vec<JsonlDetection<'a>>,
    scores: Vec<JsonlScore<'a>>,
}

#[derive(Serialize)]
struct JsonlDetection<'a> {
    class_id: i32,
    label: &'a str,
    score: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    bbox: Option<[f32; 4]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    quad: Option<[f32; 8]>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    keypoints: Vec<JsonlKeypoint<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    mask_rle: Option<String>,
}

#[derive(Serialize)]
struct JsonlKeypoint<'a> {
    name: &'a str,
    x: f32,
    y: f32,
    visibility: f32,
}

#[derive(Serialize)]
struct JsonlScore<'a> {
    class_id: i32,
    label: &'a str,
    score: f32,
}

/// Serialize one image result as a single JSONL line (no trailing newline).
pub fn jsonl_line(source: &Path, dims: ImageDims, item: &pb::ItemResult) -> Result<String, String> {
    let line = JsonlLine {
        source: source.to_string_lossy().into_owned(),
        width: dims.width,
        height: dims.height,
        detections: item
            .detections
            .iter()
            .map(|d| JsonlDetection {
                class_id: d.class_id,
                label: &d.label,
                score: d.score,
                bbox: d.bbox.map(|b| [b.x1, b.y1, b.x2, b.y2]),
                quad: d.quad.map(|q| [q.x1, q.y1, q.x2, q.y2, q.x3, q.y3, q.x4, q.y4]),
                keypoints: d
                    .keypoints
                    .iter()
                    .map(|k| JsonlKeypoint { name: &k.name, x: k.x, y: k.y, visibility: k.visibility })
                    .collect(),
                mask_rle: if d.mask_rle.is_empty() { None } else { Some(hex::encode(&d.mask_rle)) },
            })
            .collect(),
        scores: item
            .scores
            .iter()
            .map(|s| JsonlScore { class_id: s.class_id, label: &s.label, score: s.score })
            .collect(),
    };
    serde_json::to_string(&line).map_err(|e| format!("cannot serialize JSONL output: {e}"))
}

// ---------------- COCO ----------------

fn bbox_of(d: &pb::Detection) -> Option<[f32; 4]> {
    if let Some(b) = &d.bbox {
        return Some([b.x1, b.y1, b.x2, b.y2]);
    }
    let q = d.quad.as_ref()?;
    let xs = [q.x1, q.x2, q.x3, q.x4];
    let ys = [q.y1, q.y2, q.y3, q.y4];
    let min_x = xs.iter().cloned().fold(f32::INFINITY, f32::min);
    let max_x = xs.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let min_y = ys.iter().cloned().fold(f32::INFINITY, f32::min);
    let max_y = ys.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    Some([min_x, min_y, max_x, max_y])
}

/// Build a COCO detection document (images / annotations / categories) from per-image results.
pub fn coco_document(
    files: &[PathBuf],
    dims: &[ImageDims],
    items: &[pb::ItemResult],
    labels: &[String],
) -> serde_json::Value {
    let mut images = Vec::new();
    let mut annotations = Vec::new();
    let mut ann_id = 0u64;
    let mut max_class = -1i32;
    for (i, ((file, dim), item)) in files.iter().zip(dims).zip(items).enumerate() {
        let image_id = (i + 1) as u64;
        images.push(serde_json::json!({
            "id": image_id,
            "file_name": file.to_string_lossy(),
            "width": dim.width,
            "height": dim.height,
        }));
        for d in &item.detections {
            max_class = max_class.max(d.class_id);
            ann_id += 1;
            let mut ann = serde_json::Map::new();
            ann.insert("id".into(), serde_json::json!(ann_id));
            ann.insert("image_id".into(), serde_json::json!(image_id));
            ann.insert("category_id".into(), serde_json::json!(d.class_id + 1));
            ann.insert("score".into(), serde_json::json!(d.score));
            ann.insert("iscrowd".into(), serde_json::json!(0));
            if let Some([x1, y1, x2, y2]) = bbox_of(d) {
                let w = (x2 - x1).max(0.0);
                let h = (y2 - y1).max(0.0);
                ann.insert("bbox".into(), serde_json::json!([x1, y1, w, h]));
                ann.insert("area".into(), serde_json::json!(w * h));
            }
            if let Some(q) = &d.quad {
                ann.insert(
                    "quad".into(),
                    serde_json::json!([q.x1, q.y1, q.x2, q.y2, q.x3, q.y3, q.x4, q.y4]),
                );
            }
            if !d.keypoints.is_empty() {
                let mut kp = Vec::with_capacity(d.keypoints.len() * 3);
                for k in &d.keypoints {
                    kp.push(serde_json::json!(k.x));
                    kp.push(serde_json::json!(k.y));
                    kp.push(serde_json::json!(k.visibility));
                }
                ann.insert("keypoints".into(), serde_json::Value::Array(kp));
                ann.insert("num_keypoints".into(), serde_json::json!(d.keypoints.len()));
            }
            if !d.mask_rle.is_empty() {
                ann.insert(
                    "segmentation".into(),
                    serde_json::json!({
                        "size": [dim.height, dim.width],
                        "counts": hex::encode(&d.mask_rle),
                    }),
                );
            }
            annotations.push(serde_json::Value::Object(ann));
        }
    }
    let count = labels.len().max((max_class + 1).max(0) as usize);
    let categories: Vec<serde_json::Value> = (0..count)
        .map(|i| {
            let name = labels
                .get(i)
                .cloned()
                .unwrap_or_else(|| format!("class_{i}"));
            serde_json::json!({ "id": i + 1, "name": name })
        })
        .collect();
    serde_json::json!({
        "images": images,
        "annotations": annotations,
        "categories": categories,
    })
}

// ---------------- YOLO ----------------

fn norm(v: f32, size: u32) -> f32 {
    if size == 0 {
        return 0.0;
    }
    (v / size as f32).clamp(0.0, 1.0)
}

/// Format one image's YOLO annotation lines (normalized `[0, 1]` coordinates, original image
/// size). Task layout:
/// - classification: `<class_id> <score>` for each score;
/// - detection/segmentation: `<class_id> cx cy w h`;
/// - obb: `<class_id> x1 y1 x2 y2 x3 y3 x4 y4`;
/// - pose: `<class_id> cx cy w h kx ky kv ...` (`kv` is 0/1/2 from visibility).
pub fn yolo_lines(task: Task, dims: ImageDims, item: &pb::ItemResult) -> Vec<String> {
    let mut out = Vec::new();
    if task == Task::Classification {
        for s in &item.scores {
            out.push(format!("{} {:.6}", s.class_id, s.score));
        }
        return out;
    }
    for d in &item.detections {
        match task {
            Task::Obb => {
                if let Some(q) = &d.quad {
                    let pts = [
                        (q.x1, q.y1),
                        (q.x2, q.y2),
                        (q.x3, q.y3),
                        (q.x4, q.y4),
                    ];
                    let coords: Vec<String> = pts
                        .iter()
                        .flat_map(|(x, y)| [format!("{:.6}", norm(*x, dims.width)), format!("{:.6}", norm(*y, dims.height))])
                        .collect();
                    out.push(format!("{} {}", d.class_id, coords.join(" ")));
                } else if let Some([x1, y1, x2, y2]) = bbox_of(d) {
                    out.push(format!(
                        "{} {:.6} {:.6} {:.6} {:.6}",
                        d.class_id,
                        norm(x1, dims.width),
                        norm(y1, dims.height),
                        norm(x2, dims.width),
                        norm(y2, dims.height),
                    ));
                }
            }
            Task::Pose => {
                let Some([x1, y1, x2, y2]) = bbox_of(d) else { continue };
                let mut parts = vec![format!(
                    "{} {:.6} {:.6} {:.6} {:.6}",
                    d.class_id,
                    norm((x1 + x2) / 2.0, dims.width),
                    norm((y1 + y2) / 2.0, dims.height),
                    norm((x2 - x1).max(0.0), dims.width),
                    norm((y2 - y1).max(0.0), dims.height),
                )];
                for k in &d.keypoints {
                    let v = if k.visibility >= 0.5 {
                        2
                    } else if k.visibility > 0.0 {
                        1
                    } else {
                        0
                    };
                    parts.push(format!("{:.6} {:.6} {}", norm(k.x, dims.width), norm(k.y, dims.height), v));
                }
                out.push(parts.join(" "));
            }
            _ => {
                let Some([x1, y1, x2, y2]) = bbox_of(d) else { continue };
                out.push(format!(
                    "{} {:.6} {:.6} {:.6} {:.6}",
                    d.class_id,
                    norm((x1 + x2) / 2.0, dims.width),
                    norm((y1 + y2) / 2.0, dims.height),
                    norm((x2 - x1).max(0.0), dims.width),
                    norm((y2 - y1).max(0.0), dims.height),
                ));
            }
        }
    }
    out
}

// ---------------- Render ----------------

/// Deterministic class color from a fixed palette (indexed by class id).
pub fn class_color(class_id: i32) -> [u8; 3] {
    const PALETTE: [[u8; 3]; 12] = [
        [255, 56, 56],
        [255, 157, 151],
        [255, 112, 31],
        [255, 178, 29],
        [207, 210, 49],
        [72, 249, 10],
        [146, 204, 23],
        [61, 219, 134],
        [26, 147, 52],
        [0, 212, 187],
        [44, 153, 168],
        [0, 194, 255],
    ];
    let n = PALETTE.len() as i32;
    PALETTE[class_id.rem_euclid(n) as usize]
}

/// COCO-17 skeleton edges (0-based indices) used when a pose detection has 17 keypoints.
const COCO17_EDGES: &[(usize, usize)] = &[
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
];

struct Canvas {
    width: i32,
    height: i32,
    rgb: Vec<u8>,
}

impl Canvas {
    fn set_blend(&mut self, x: i32, y: i32, c: [u8; 3], alpha: f32) {
        if x < 0 || y < 0 || x >= self.width || y >= self.height {
            return;
        }
        let i = ((y * self.width + x) * 3) as usize;
        let inv = 1.0 - alpha;
        for k in 0..3 {
            self.rgb[i + k] = (self.rgb[i + k] as f32 * inv + c[k] as f32 * alpha).round().clamp(0.0, 255.0) as u8;
        }
    }

    fn dot(&mut self, x: i32, y: i32, c: [u8; 3]) {
        self.set_blend(x, y, c, 1.0);
    }

    fn line(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, c: [u8; 3], thickness: i32) {
        let (mut x, mut y) = (x0.round() as i32, y0.round() as i32);
        let (ex, ey) = (x1.round() as i32, y1.round() as i32);
        let dx = (ex - x).abs();
        let dy = -(ey - y).abs();
        let sx = if x < ex { 1 } else { -1 };
        let sy = if y < ey { 1 } else { -1 };
        let mut err = dx + dy;
        let r = thickness / 2;
        loop {
            for oy in -r..=r {
                for ox in -r..=r {
                    self.dot(x + ox, y + oy, c);
                }
            }
            if x == ex && y == ey {
                break;
            }
            let e2 = 2 * err;
            if e2 >= dy {
                err += dy;
                x += sx;
            }
            if e2 <= dx {
                err += dx;
                y += sy;
            }
        }
    }

    fn rect(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, c: [u8; 3], thickness: i32) {
        self.line(x1, y1, x2, y1, c, thickness);
        self.line(x2, y1, x2, y2, c, thickness);
        self.line(x2, y2, x1, y2, c, thickness);
        self.line(x1, y2, x1, y1, c, thickness);
    }

    fn disc(&mut self, cx: f32, cy: f32, radius: i32, c: [u8; 3]) {
        let (cx, cy) = (cx.round() as i32, cy.round() as i32);
        for dy in -radius..=radius {
            for dx in -radius..=radius {
                if dx * dx + dy * dy <= radius * radius {
                    self.dot(cx + dx, cy + dy, c);
                }
            }
        }
    }
}

/// Render detections onto an RGB copy of the decoded source image and return PNG bytes.
/// Draws mask overlays (from `mask_rle`), bounding boxes, OBB quads and pose keypoints
/// (with COCO-17 skeleton edges when there are exactly 17 keypoints).
pub fn render_png(image_bytes: &[u8], item: &pb::ItemResult) -> Result<Vec<u8>, String> {
    let decoded = imaging::decode_encoded(image_bytes, None)
        .map_err(|e| format!("cannot decode image for rendering: {}: {}", e.code(), e.message()))?;
    let w = decoded.width as i32;
    let h = decoded.height as i32;
    let rgb = match decoded.color {
        crate::manifest::ColorFormat::Rgb => decoded.pixels,
        crate::manifest::ColorFormat::Gray => decoded
            .pixels
            .iter()
            .flat_map(|&g| [g, g, g])
            .collect(),
        crate::manifest::ColorFormat::Bgr => {
            let mut out = Vec::with_capacity(decoded.pixels.len());
            for px in decoded.pixels.as_chunks::<3>().0 {
                out.extend_from_slice(&[px[2], px[1], px[0]]);
            }
            out
        }
    };
    let mut canvas = Canvas { width: w, height: h, rgb };

    for d in &item.detections {
        let color = class_color(d.class_id);
        if !d.mask_rle.is_empty() {
            let mask = geom::rle_decode(decoded.width as usize, decoded.height as usize, &d.mask_rle)
                .map_err(|e| format!("cannot decode mask RLE: {}", e.message()))?;
            for y in 0..h {
                for x in 0..w {
                    if mask[(y * w + x) as usize] != 0 {
                        canvas.set_blend(x, y, color, 0.45);
                    }
                }
            }
        }
        if let Some(b) = &d.bbox {
            canvas.rect(b.x1, b.y1, b.x2, b.y2, color, 2);
        }
        if let Some(q) = &d.quad {
            let pts = [(q.x1, q.y1), (q.x2, q.y2), (q.x3, q.y3), (q.x4, q.y4)];
            for i in 0..4 {
                let (ax, ay) = pts[i];
                let (bx, by) = pts[(i + 1) % 4];
                canvas.line(ax, ay, bx, by, color, 2);
            }
        }
        if !d.keypoints.is_empty() {
            let visible = |k: &pb::Keypoint| k.visibility > 0.2 && k.x.is_finite() && k.y.is_finite();
            if d.keypoints.len() == 17 {
                for &(a, b) in COCO17_EDGES {
                    let (ka, kb) = (&d.keypoints[a], &d.keypoints[b]);
                    if visible(ka) && visible(kb) {
                        canvas.line(ka.x, ka.y, kb.x, kb.y, color, 1);
                    }
                }
            }
            for k in &d.keypoints {
                if !k.x.is_finite() || !k.y.is_finite() {
                    continue;
                }
                let c = if visible(k) { color } else { [128, 128, 128] };
                canvas.disc(k.x, k.y, 3, c);
            }
        }
    }

    let mut out = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut out, decoded.width, decoded.height);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        let mut writer = enc.write_header().map_err(|e| format!("cannot encode PNG: {e}"))?;
        writer.write_image_data(&canvas.rgb).map_err(|e| format!("cannot encode PNG: {e}"))?;
        writer.finish().map_err(|e| format!("cannot encode PNG: {e}"))?;
    }
    Ok(out)
}

/// Output path for a rendered overlay: `<stem>.render.png` next to the source image.
pub fn render_output_path(source: &Path) -> PathBuf {
    let stem = source.file_stem().and_then(|s| s.to_str()).unwrap_or("image");
    let name = format!("{stem}.render.png");
    match source.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.join(name),
        _ => PathBuf::from(name),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pb::{BBox, ClassScore, Detection, Keypoint, Quad};

    fn dims(w: u32, h: u32) -> ImageDims {
        ImageDims { width: w, height: h }
    }

    #[test]
    fn yolo_detection_normalizes_bbox() {
        let item = pb::ItemResult {
            detections: vec![Detection {
                class_id: 1,
                label: "dog".into(),
                score: 0.9,
                bbox: Some(BBox { x1: 10.0, y1: 20.0, x2: 110.0, y2: 220.0 }),
                ..Default::default()
            }],
            scores: vec![],
        };
        let lines = yolo_lines(Task::Detection, dims(200, 400), &item);
        assert_eq!(lines, vec!["1 0.300000 0.300000 0.500000 0.500000".to_string()]);
    }

    #[test]
    fn yolo_obb_uses_quad_corners() {
        let item = pb::ItemResult {
            detections: vec![Detection {
                class_id: 0,
                label: "ship".into(),
                score: 0.8,
                quad: Some(Quad { x1: 0.0, y1: 0.0, x2: 100.0, y2: 0.0, x3: 100.0, y3: 50.0, x4: 0.0, y4: 50.0 }),
                ..Default::default()
            }],
            scores: vec![],
        };
        let lines = yolo_lines(Task::Obb, dims(100, 100), &item);
        assert_eq!(lines, vec!["0 0.000000 0.000000 1.000000 0.000000 1.000000 0.500000 0.000000 0.500000".to_string()]);
    }

    #[test]
    fn yolo_pose_and_classification() {
        let item = pb::ItemResult {
            detections: vec![Detection {
                class_id: 0,
                label: "person".into(),
                score: 0.7,
                bbox: Some(BBox { x1: 0.0, y1: 0.0, x2: 50.0, y2: 100.0 }),
                keypoints: vec![
                    Keypoint { name: "nose".into(), x: 25.0, y: 10.0, visibility: 0.9 },
                    Keypoint { name: "eye".into(), x: 10.0, y: 20.0, visibility: 0.3 },
                ],
                ..Default::default()
            }],
            scores: vec![],
        };
        let lines = yolo_lines(Task::Pose, dims(100, 200), &item);
        assert_eq!(
            lines,
            vec!["0 0.250000 0.250000 0.500000 0.500000 0.250000 0.050000 2 0.100000 0.100000 1".to_string()]
        );
        let cls = pb::ItemResult {
            detections: vec![],
            scores: vec![ClassScore { class_id: 2, label: "cat".into(), score: 0.5 }],
        };
        assert_eq!(yolo_lines(Task::Classification, dims(10, 10), &cls), vec!["2 0.500000".to_string()]);
    }

    #[test]
    fn coco_document_contains_images_annotations_categories() {
        let files = vec![PathBuf::from("a.jpg")];
        let item = pb::ItemResult {
            detections: vec![Detection {
                class_id: 1,
                label: "dog".into(),
                score: 0.9,
                bbox: Some(BBox { x1: 10.0, y1: 20.0, x2: 110.0, y2: 220.0 }),
                ..Default::default()
            }],
            scores: vec![],
        };
        let doc = coco_document(&files, &[dims(200, 400)], &[item], &["cat".into(), "dog".into()]);
        assert_eq!(doc["images"][0]["id"], 1);
        assert_eq!(doc["images"][0]["width"], 200);
        assert_eq!(doc["annotations"][0]["category_id"], 2);
        assert_eq!(doc["annotations"][0]["bbox"], serde_json::json!([10.0, 20.0, 100.0, 200.0]));
        assert_eq!(doc["annotations"][0]["area"], 20000.0);
        assert_eq!(doc["categories"][0]["name"], "cat");
        assert_eq!(doc["categories"][1]["id"], 2);
    }

    #[test]
    fn jsonl_line_has_one_line_per_image() {
        let item = pb::ItemResult {
            detections: vec![Detection {
                class_id: 0,
                label: "cat".into(),
                score: 0.6,
                bbox: Some(BBox { x1: 1.0, y1: 2.0, x2: 3.0, y2: 4.0 }),
                mask_rle: vec![1, 2],
                ..Default::default()
            }],
            scores: vec![],
        };
        let line = jsonl_line(Path::new("a.jpg"), dims(10, 20), &item).unwrap();
        assert!(!line.contains('\n'));
        let v: serde_json::Value = serde_json::from_str(&line).unwrap();
        assert_eq!(v["source"], "a.jpg");
        assert_eq!(v["width"], 10);
        assert_eq!(v["detections"][0]["mask_rle"], "0102");
    }

    #[test]
    fn render_output_path_is_next_to_source() {
        assert_eq!(render_output_path(Path::new("/tmp/x/a.jpg")), PathBuf::from("/tmp/x/a.render.png"));
        assert_eq!(render_output_path(Path::new("a.jpg")), PathBuf::from("a.render.png"));
    }

    #[test]
    fn render_png_produces_rgb_png_and_draws_bbox() {
        // 4x4 white PNG built via the same encoder.
        let mut src = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut src, 4, 4);
            enc.set_color(png::ColorType::Rgb);
            enc.set_depth(png::BitDepth::Eight);
            let mut w = enc.write_header().unwrap();
            w.write_image_data(&[255u8; 4 * 4 * 3]).unwrap();
            w.finish().unwrap();
        }
        let item = pb::ItemResult {
            detections: vec![Detection {
                class_id: 0,
                label: "cat".into(),
                score: 0.9,
                bbox: Some(BBox { x1: 0.0, y1: 0.0, x2: 3.0, y2: 3.0 }),
                ..Default::default()
            }],
            scores: vec![],
        };
        let out = render_png(&src, &item).unwrap();
        let dec = imaging::decode_encoded(&out, None).unwrap();
        assert_eq!((dec.width, dec.height), (4, 4));
        // Corner pixel was white and is now tinted by the class color.
        assert_ne!(&dec.pixels[0..3], &[255, 255, 255]);
        assert_eq!(class_color(0), [255, 56, 56]);
    }
}
