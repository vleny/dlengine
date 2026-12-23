//! Geometry validation for annotation-export channels (annotation-export.md §4.4).

use serde_json::Value;

#[derive(Debug, Clone)]
pub struct GeoErr {
    pub code: &'static str,
    pub field_path: String,
    pub message: String,
}

impl GeoErr {
    fn new(code: &'static str, field: impl Into<String>, msg: impl Into<String>) -> Self {
        Self { code, field_path: field.into(), message: msg.into() }
    }
}

type GResult<T> = Result<T, GeoErr>;

fn num_array(v: &Value, len: usize) -> Option<Vec<f64>> {
    let a = v.as_array()?;
    if a.len() != len {
        return None;
    }
    let mut out = Vec::with_capacity(len);
    for x in a {
        let n = x.as_f64()?;
        if !n.is_finite() {
            return None;
        }
        out.push(n);
    }
    Some(out)
}

/// Validate bbox `[x1,y1,x2,y2]` within image width/height.
pub fn validate_bbox(width: f64, height: f64, bbox: &Value) -> GResult<[f64; 4]> {
    let b = num_array(bbox, 4).ok_or_else(|| GeoErr::new("GEOMETRY_INVALID", "bbox", "bbox must be 4 finite numbers"))?;
    let [x1, y1, x2, y2] = [b[0], b[1], b[2], b[3]];
    if x1 < 0.0 || y1 < 0.0 || x2 > width || y2 > height {
        return Err(GeoErr::new("COORDINATE_OUT_OF_BOUNDS", "bbox", "bbox out of image bounds"));
    }
    if !(x1 < x2 && y1 < y2) {
        return Err(GeoErr::new("GEOMETRY_INVALID", "bbox", "bbox must have positive width and height"));
    }
    Ok([x1, y1, x2, y2])
}

fn parse_ring(v: &Value) -> Option<Vec<(f64, f64)>> {
    let a = v.as_array()?;
    let mut out = Vec::with_capacity(a.len());
    for p in a {
        let xy = num_array(p, 2)?;
        out.push((xy[0], xy[1]));
    }
    Some(out)
}

fn orient(a: (f64, f64), b: (f64, f64), c: (f64, f64)) -> f64 {
    (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)
}

fn on_segment(a: (f64, f64), b: (f64, f64), p: (f64, f64)) -> bool {
    p.0 <= a.0.max(b.0) && p.0 >= a.0.min(b.0) && p.1 <= a.1.max(b.1) && p.1 >= a.1.min(b.1)
}

fn seg_intersect(a: (f64, f64), b: (f64, f64), c: (f64, f64), d: (f64, f64)) -> bool {
    let o1 = orient(a, b, c);
    let o2 = orient(a, b, d);
    let o3 = orient(c, d, a);
    let o4 = orient(c, d, b);
    let eps = 1e-12;
    if ((o1 > eps && o2 < -eps) || (o1 < -eps && o2 > eps)) && ((o3 > eps && o4 < -eps) || (o3 < -eps && o4 > eps)) {
        return true;
    }
    (o1.abs() <= eps && on_segment(a, b, c))
        || (o2.abs() <= eps && on_segment(a, b, d))
        || (o3.abs() <= eps && on_segment(c, d, a))
        || (o4.abs() <= eps && on_segment(c, d, b))
}

fn ring_area(pts: &[(f64, f64)]) -> f64 {
    let n = pts.len();
    let mut s = 0.0;
    for i in 0..n {
        let p = pts[i];
        let q = pts[(i + 1) % n];
        s += p.0 * q.1 - q.0 * p.1;
    }
    s / 2.0
}

fn point_in_ring(p: (f64, f64), ring: &[(f64, f64)]) -> bool {
    let n = ring.len();
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let (xi, yi) = ring[i];
        let (xj, yj) = ring[j];
        if ((yi > p.1) != (yj > p.1)) && (p.0 < (xj - xi) * (p.1 - yi) / (yj - yi) + xi) {
            inside = !inside;
        }
        j = i;
    }
    inside
}

fn point_on_ring(p: (f64, f64), ring: &[(f64, f64)]) -> bool {
    let n = ring.len();
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        if orient(a, b, p).abs() <= 1e-12 && on_segment(a, b, p) {
            return true;
        }
    }
    false
}

fn validate_ring_simple(ring: &[(f64, f64)], field: &str, width: f64, height: f64) -> GResult<()> {
    if ring.len() < 3 {
        return Err(GeoErr::new("POLYGON_INVALID", field, "polygon ring needs at least 3 vertices"));
    }
    for &(x, y) in ring {
        if x < 0.0 || y < 0.0 || x > width || y > height {
            return Err(GeoErr::new("COORDINATE_OUT_OF_BOUNDS", field, "polygon vertex out of bounds"));
        }
    }
    let n = ring.len();
    if ring[0] == ring[n - 1] {
        return Err(GeoErr::new("POLYGON_INVALID", field, "polygon must not repeat first/last vertex"));
    }
    for i in 0..n {
        for j in (i + 1)..n {
            if ring[i] == ring[j] {
                return Err(GeoErr::new("POLYGON_INVALID", field, "duplicate polygon vertex"));
            }
        }
    }
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        for j in (i + 1)..n {
            if j == i || (j + 1) % n == i || j == (i + 1) % n {
                continue;
            }
            let c = ring[j];
            let d = ring[(j + 1) % n];
            if seg_intersect(a, b, c, d) {
                return Err(GeoErr::new("POLYGON_INVALID", field, "polygon self-intersects"));
            }
        }
    }
    if ring_area(ring).abs() <= 1e-12 {
        return Err(GeoErr::new("POLYGON_INVALID", field, "polygon has zero area"));
    }
    Ok(())
}

fn rings_intersect(a: &[(f64, f64)], b: &[(f64, f64)]) -> bool {
    let na = a.len();
    let nb = b.len();
    for i in 0..na {
        let p1 = a[i];
        let p2 = a[(i + 1) % na];
        for j in 0..nb {
            let q1 = b[j];
            let q2 = b[(j + 1) % nb];
            if seg_intersect(p1, p2, q1, q2) {
                return true;
            }
        }
    }
    false
}

/// Validate a polygon as a list of rings (outer + holes).
pub fn validate_polygon(width: f64, height: f64, polygon: &Value) -> GResult<Vec<Vec<(f64, f64)>>> {
    let segs = polygon
        .as_array()
        .ok_or_else(|| GeoErr::new("POLYGON_INVALID", "polygon", "polygon must be an array of rings"))?;
    if segs.is_empty() {
        return Err(GeoErr::new("POLYGON_INVALID", "polygon", "polygon must not be empty"));
    }
    let mut rings = Vec::with_capacity(segs.len());
    for (i, seg) in segs.iter().enumerate() {
        let field = format!("polygon[{i}]");
        let ring = parse_ring(seg).ok_or_else(|| GeoErr::new("POLYGON_INVALID", &field, "ring must be an array of [x,y]"))?;
        validate_ring_simple(&ring, &field, width, height)?;
        rings.push(ring);
    }
    let outer = &rings[0];
    for i in 1..rings.len() {
        let field = format!("polygon[{i}]");
        let hole = &rings[i];
        for &p in hole {
            if !point_in_ring(p, outer) || point_on_ring(p, outer) {
                return Err(GeoErr::new("POLYGON_INVALID", &field, "hole must lie strictly inside outer ring"));
            }
        }
        if rings_intersect(outer, hole) {
            return Err(GeoErr::new("POLYGON_INVALID", &field, "hole touches or intersects outer ring"));
        }
        for j in 1..i {
            let other = &rings[j];
            if rings_intersect(hole, other) {
                return Err(GeoErr::new("POLYGON_INVALID", &field, "holes intersect or touch"));
            }
            if point_in_ring(hole[0], other) {
                return Err(GeoErr::new("POLYGON_INVALID", &field, "hole nested inside another hole"));
            }
            if point_in_ring(other[0], hole) {
                return Err(GeoErr::new("POLYGON_INVALID", &field, "hole encloses another hole"));
            }
        }
    }
    Ok(rings)
}

pub fn validate_bbox_contains_polygon(bbox: &Value, polygon: &Value) -> GResult<()> {
    let b = num_array(bbox, 4).ok_or_else(|| GeoErr::new("GEOMETRY_INVALID", "bbox", "bbox must be 4 finite numbers"))?;
    let (x1, y1, x2, y2) = (b[0], b[1], b[2], b[3]);
    if !(x1 < x2 && y1 < y2) {
        return Err(GeoErr::new("GEOMETRY_INVALID", "bbox", "bbox must have positive width and height"));
    }
    let segs = polygon
        .as_array()
        .ok_or_else(|| GeoErr::new("GEOMETRY_INVALID", "bbox", "polygon must be an array of rings"))?;
    for seg in segs {
        let ring = parse_ring(seg).ok_or_else(|| GeoErr::new("GEOMETRY_INVALID", "bbox", "invalid polygon ring"))?;
        for (x, y) in ring {
            if x < x1 || x > x2 || y < y1 || y > y2 {
                return Err(GeoErr::new("GEOMETRY_INVALID", "bbox", "bbox does not contain polygon"));
            }
        }
    }
    Ok(())
}

/// OBB corners in TL→TR→BR→BL order.
pub fn obb_corners(cx: f64, cy: f64, w: f64, h: f64, angle_deg: f64) -> [[f64; 2]; 4] {
    let th = angle_deg.to_radians();
    let (s, c) = (th.sin(), th.cos());
    let local = [(-w / 2.0, -h / 2.0), (w / 2.0, -h / 2.0), (w / 2.0, h / 2.0), (-w / 2.0, h / 2.0)];
    let mut pts = [[0.0f64; 2]; 4];
    for (i, (lx, ly)) in local.iter().enumerate() {
        pts[i] = [cx + lx * c - ly * s, cy + lx * s + ly * c];
    }
    // Rotate cyclic order so it starts at the min-y (tie: min-x) corner.
    let mut start = 0;
    for i in 1..4 {
        if pts[i][1] < pts[start][1] - 1e-9 || ((pts[i][1] - pts[start][1]).abs() <= 1e-9 && pts[i][0] < pts[start][0]) {
            start = i;
        }
    }
    let mut out = [[0.0f64; 2]; 4];
    for i in 0..4 {
        out[i] = pts[(start + i) % 4];
    }
    out
}

fn parse_obb(v: &Value) -> Option<(f64, f64, f64, f64, f64)> {
    let o = v.as_object()?;
    let cx = o.get("cx")?.as_f64()?;
    let cy = o.get("cy")?.as_f64()?;
    let w = o.get("w")?.as_f64()?;
    let h = o.get("h")?.as_f64()?;
    let a = o.get("angle")?.as_f64()?;
    if [cx, cy, w, h, a].iter().any(|x| !x.is_finite()) {
        return None;
    }
    Some((cx, cy, w, h, a))
}

pub fn validate_obb(width: f64, height: f64, obb: &Value) -> GResult<[[f64; 2]; 4]> {
    let (cx, cy, w, h, angle) = parse_obb(obb).ok_or_else(|| GeoErr::new("OBB_INVALID", "obb", "obb must have finite cx, cy, w, h, angle"))?;
    if w <= 0.0 || h <= 0.0 {
        return Err(GeoErr::new("OBB_INVALID", "obb", "obb w and h must be positive"));
    }
    if w < h {
        return Err(GeoErr::new("OBB_INVALID", "obb", "obb w must be >= h"));
    }
    if angle < -45.0 || angle >= 135.0 {
        return Err(GeoErr::new("OBB_INVALID", "obb", "obb angle must be in [-45, 135)"));
    }
    if (w - h).abs() <= 1e-12 && !(angle >= -45.0 && angle < 45.0) {
        return Err(GeoErr::new("OBB_INVALID", "obb", "square obb angle must be in [-45, 45)"));
    }
    let corners = obb_corners(cx, cy, w, h, angle);
    let eps = 1e-9;
    for c in &corners {
        if c[0] < -eps || c[1] < -eps || c[0] > width + eps || c[1] > height + eps {
            return Err(GeoErr::new("COORDINATE_OUT_OF_BOUNDS", "obb", "obb corners out of bounds"));
        }
    }
    Ok(corners)
}

pub fn validate_keypoints(width: f64, height: f64, keypoints: &Value, names: &Value) -> GResult<()> {
    let kps = keypoints
        .as_array()
        .ok_or_else(|| GeoErr::new("KEYPOINT_INVALID", "keypoints", "keypoints must be an array"))?;
    let nm = names
        .as_array()
        .ok_or_else(|| GeoErr::new("KEYPOINT_INVALID", "keypoint_names", "keypoint_names must be an array"))?;
    let mut seen = std::collections::BTreeSet::new();
    for n in nm {
        let s = n
            .as_str()
            .ok_or_else(|| GeoErr::new("KEYPOINT_INVALID", "keypoint_names", "keypoint name must be a string"))?;
        if s.is_empty() {
            return Err(GeoErr::new("KEYPOINT_INVALID", "keypoint_names", "keypoint name must be non-empty"));
        }
        if !seen.insert(s.to_string()) {
            return Err(GeoErr::new("KEYPOINT_INVALID", "keypoint_names", "duplicate keypoint name"));
        }
    }
    if kps.len() != nm.len() {
        return Err(GeoErr::new("KEYPOINT_INVALID", "keypoint_names", "keypoint_names length must match keypoints"));
    }
    let mut any_annotated = false;
    for kp in kps {
        let p = num_array(kp, 3).ok_or_else(|| GeoErr::new("KEYPOINT_INVALID", "keypoints", "keypoint must be [x,y,v]"))?;
        let v = p[2];
        if v != 0.0 && v != 1.0 && v != 2.0 {
            return Err(GeoErr::new("KEYPOINT_INVALID", "keypoints", "keypoint visibility must be 0, 1 or 2"));
        }
        if v == 0.0 {
            continue;
        }
        any_annotated = true;
        if p[0] < 0.0 || p[1] < 0.0 || p[0] > width || p[1] > height {
            return Err(GeoErr::new("COORDINATE_OUT_OF_BOUNDS", "keypoints", "keypoint out of bounds"));
        }
    }
    if !kps.is_empty() && !any_annotated {
        return Err(GeoErr::new("KEYPOINT_INVALID", "keypoints", "keypoints channel needs at least one point with v=1 or 2"));
    }
    Ok(())
}
