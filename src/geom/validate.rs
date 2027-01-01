//! Geometry channel validation (annotation-export §4.4).

use super::quad::{Quad, polygon_signed_area};

// ---------------- Geometry channel validation (annotation-export §4.4) ----------------

/// Geometry validation error (conformance error code + field path).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GeomError {
    pub code: &'static str,
    pub field_path: String,
    pub message: String,
}

impl GeomError {
    fn new(code: &'static str, field_path: impl Into<String>, message: impl Into<String>) -> Self {
        Self { code, field_path: field_path.into(), message: message.into() }
    }
}

fn geom_err(code: &'static str, field_path: &str, message: &str) -> GeomError {
    GeomError::new(code, field_path, message)
}

/// Validate a bbox `[x1, y1, x2, y2]` against image bounds (annotation-export §4.4).
pub fn validate_bbox(width: f64, height: f64, bbox: [f64; 4]) -> Result<(), GeomError> {
    let [x1, y1, x2, y2] = bbox;
    if !bbox.iter().all(|v| v.is_finite()) || x1 >= x2 || y1 >= y2 {
        return Err(geom_err("GEOMETRY_INVALID", "bbox", "bbox must be finite and non-degenerate"));
    }
    if x1 < 0.0 || y1 < 0.0 || x2 > width || y2 > height {
        return Err(geom_err("COORDINATE_OUT_OF_BOUNDS", "bbox", "bbox is outside the image bounds"));
    }
    Ok(())
}

fn orient(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

fn on_segment(a: [f64; 2], b: [f64; 2], p: [f64; 2]) -> bool {
    let min_x = a[0].min(b[0]);
    let max_x = a[0].max(b[0]);
    let min_y = a[1].min(b[1]);
    let max_y = a[1].max(b[1]);
    orient(a, b, p) == 0.0
        && p[0] >= min_x
        && p[0] <= max_x
        && p[1] >= min_y
        && p[1] <= max_y
}

fn sign(v: f64) -> i32 {
    if v > 0.0 {
        1
    } else if v < 0.0 {
        -1
    } else {
        0
    }
}

/// Whether closed segments `ab` and `cd` intersect or touch (including collinear overlap).
fn segments_intersect(a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2]) -> bool {
    let s1 = sign(orient(a, b, c));
    let s2 = sign(orient(a, b, d));
    let s3 = sign(orient(c, d, a));
    let s4 = sign(orient(c, d, b));
    if s1 * s2 < 0 && s3 * s4 < 0 {
        return true;
    }
    if s1 == 0 && on_segment(a, b, c) {
        return true;
    }
    if s2 == 0 && on_segment(a, b, d) {
        return true;
    }
    if s3 == 0 && on_segment(c, d, a) {
        return true;
    }
    if s4 == 0 && on_segment(c, d, b) {
        return true;
    }
    false
}

/// Two adjacent edges `prev -> shared` and `shared -> next` fold back over each other.
fn adjacent_fold(prev: [f64; 2], shared: [f64; 2], next: [f64; 2]) -> bool {
    let u = [shared[0] - prev[0], shared[1] - prev[1]];
    let v = [next[0] - shared[0], next[1] - shared[1]];
    let cross = u[0] * v[1] - u[1] * v[0];
    let dot = u[0] * v[0] + u[1] * v[1];
    cross == 0.0 && dot < 0.0
}

fn polygon_edges_intersect(a: &[[f64; 2]], b: &[[f64; 2]]) -> bool {
    let na = a.len();
    let nb = b.len();
    for i in 0..na {
        let a1 = a[i];
        let a2 = a[(i + 1) % na];
        for j in 0..nb {
            let b1 = b[j];
            let b2 = b[(j + 1) % nb];
            if segments_intersect(a1, a2, b1, b2) {
                return true;
            }
        }
    }
    false
}

fn point_on_boundary(p: [f64; 2], poly: &[[f64; 2]]) -> bool {
    let n = poly.len();
    for i in 0..n {
        if on_segment(poly[i], poly[(i + 1) % n], p) {
            return true;
        }
    }
    false
}

fn point_in_polygon_strict(p: [f64; 2], poly: &[[f64; 2]]) -> bool {
    if point_on_boundary(p, poly) {
        return false;
    }
    let n = poly.len();
    let mut inside = false;
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        if (a[1] > p[1]) != (b[1] > p[1]) {
            let x = a[0] + (p[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]);
            if p[0] < x {
                inside = !inside;
            }
        }
    }
    inside
}

fn validate_polygon_segment(seg: &[[f64; 2]], path: &str, width: f64, height: f64) -> Result<(), GeomError> {
    let n = seg.len();
    if n < 3 {
        return Err(geom_err("POLYGON_INVALID", path, "polygon segment needs at least 3 vertices"));
    }
    if !seg.iter().all(|p| p[0].is_finite() && p[1].is_finite()) {
        return Err(geom_err("POLYGON_INVALID", path, "polygon vertex must be finite"));
    }
    if seg[0] == seg[n - 1] {
        return Err(geom_err("POLYGON_INVALID", path, "first and last vertex must not repeat"));
    }
    for i in 0..n {
        if seg[i] == seg[(i + 1) % n] {
            return Err(geom_err("POLYGON_INVALID", path, "duplicate consecutive vertices"));
        }
    }
    for i in 0..n {
        let a1 = seg[i];
        let a2 = seg[(i + 1) % n];
        for j in (i + 1)..n {
            let b1 = seg[j];
            let b2 = seg[(j + 1) % n];
            if j == i + 1 {
                let next = seg[(j + 1) % n];
                if adjacent_fold(a1, a2, next) {
                    return Err(geom_err("POLYGON_INVALID", path, "polygon edges overlap"));
                }
                continue;
            }
            if i == 0 && j == n - 1 {
                // edges (seg[0], seg[1]) and (seg[n-1], seg[0]) share seg[0]
                if adjacent_fold(b1, a1, a2) {
                    return Err(geom_err("POLYGON_INVALID", path, "polygon edges overlap"));
                }
                continue;
            }
            if segments_intersect(a1, a2, b1, b2) {
                return Err(geom_err("POLYGON_INVALID", path, "polygon edges self-intersect"));
            }
        }
    }
    let pts: Vec<(f64, f64)> = seg.iter().map(|p| (p[0], p[1])).collect();
    if polygon_signed_area(&pts) == 0.0 {
        return Err(geom_err("POLYGON_INVALID", path, "polygon area must be positive"));
    }
    if seg.iter().any(|p| p[0] < 0.0 || p[1] < 0.0 || p[0] > width || p[1] > height) {
        return Err(geom_err("COORDINATE_OUT_OF_BOUNDS", path, "polygon vertex is outside the image bounds"));
    }
    Ok(())
}

/// Validate a polygon channel (list of segments: outer contour first, then holes).
pub fn validate_polygon(width: f64, height: f64, polygon: &[Vec<[f64; 2]>]) -> Result<(), GeomError> {
    let mut segs: Vec<&[[f64; 2]]> = Vec::with_capacity(polygon.len());
    for (i, seg) in polygon.iter().enumerate() {
        let path = format!("polygon[{i}]");
        validate_polygon_segment(seg, &path, width, height)?;
        segs.push(seg.as_slice());
    }
    let Some(outer) = segs.first().copied() else {
        return Ok(());
    };
    for (j, hole) in segs.iter().enumerate().skip(1) {
        let path = format!("polygon[{j}]");
        if polygon_edges_intersect(hole, outer) {
            return Err(geom_err("POLYGON_INVALID", &path, "hole touches or intersects the outer contour"));
        }
        if !hole.iter().all(|&p| point_in_polygon_strict(p, outer)) {
            return Err(geom_err("POLYGON_INVALID", &path, "hole is not inside the outer contour"));
        }
        if outer.iter().any(|&p| point_on_boundary(p, hole) || point_in_polygon_strict(p, hole)) {
            return Err(geom_err("POLYGON_INVALID", &path, "hole contains the outer contour"));
        }
        for other in segs.iter().take(j).skip(1) {
            if polygon_edges_intersect(hole, other)
                || hole.iter().any(|&p| point_on_boundary(p, other) || point_in_polygon_strict(p, other))
                || other.iter().any(|&p| point_on_boundary(p, hole) || point_in_polygon_strict(p, hole))
            {
                return Err(geom_err("POLYGON_INVALID", &path, "holes intersect, overlap, or are nested"));
            }
        }
    }
    Ok(())
}

/// Four corners of an OBB in TL→TR→BR→BL order (min-y corner first, clockwise in y-down coords).
pub fn obb_corners(cx: f64, cy: f64, w: f64, h: f64, angle_deg: f64) -> Quad {
    let rad = angle_deg.to_radians();
    let (sin, cos) = rad.sin_cos();
    let hw = w / 2.0;
    let hh = h / 2.0;
    // Long axis direction (cos, sin), short axis perpendicular (-sin, cos).
    let signs = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)];
    let mut pts: Quad = [(0.0, 0.0); 4];
    for (i, (a, b)) in signs.iter().enumerate() {
        let dx = a * hw * cos - b * hh * sin;
        let dy = a * hw * sin + b * hh * cos;
        pts[i] = (cx + dx, cy + dy);
    }
    let eps = 1e-9 * (1.0 + cx.abs().max(cy.abs()) + w.abs() + h.abs());
    let mut best = 0usize;
    for i in 1..4 {
        let (xi, yi) = pts[i];
        let (xb, yb) = pts[best];
        if yi < yb - eps || ((yi - yb).abs() <= eps && xi < xb) {
            best = i;
        }
    }
    let mut out: Quad = [(0.0, 0.0); 4];
    for k in 0..4 {
        out[k] = pts[(best + k) % 4];
    }
    out
}

/// Validate OBB parameters and that all four derived corners are inside the image bounds.
pub fn validate_obb(width: f64, height: f64, cx: f64, cy: f64, w: f64, h: f64, angle: f64) -> Result<(), GeomError> {
    let finite = cx.is_finite() && cy.is_finite() && w.is_finite() && h.is_finite() && angle.is_finite();
    if !finite
        || w <= 0.0
        || h <= 0.0
        || w < h
        || angle < -45.0
        || angle >= 135.0
        || (w == h && angle >= 45.0)
    {
        return Err(geom_err("OBB_INVALID", "obb", "invalid OBB parameters"));
    }
    let corners = obb_corners(cx, cy, w, h, angle);
    let eps = 1e-9 * (1.0 + width.abs().max(height.abs()));
    for (x, y) in corners {
        if x < -eps || y < -eps || x > width + eps || y > height + eps {
            return Err(geom_err("COORDINATE_OUT_OF_BOUNDS", "obb", "OBB corner is outside the image bounds"));
        }
    }
    Ok(())
}

/// Validate keypoints `[x, y, v]` and their names against image bounds.
pub fn validate_keypoints(
    width: f64,
    height: f64,
    keypoints: &[[f64; 3]],
    keypoint_names: &[String],
) -> Result<(), GeomError> {
    if keypoint_names.len() != keypoints.len() {
        return Err(geom_err("KEYPOINT_INVALID", "keypoint_names", "keypoint_names must match keypoints length"));
    }
    if keypoints.is_empty() {
        return Ok(());
    }
    let mut seen = std::collections::BTreeSet::new();
    for name in keypoint_names {
        if name.is_empty() || !seen.insert(name.as_str()) {
            return Err(geom_err(
                "KEYPOINT_INVALID",
                "keypoint_names",
                "keypoint_names must be non-empty and unique",
            ));
        }
    }
    let mut any_visible = false;
    for &[x, y, v] in keypoints {
        if !x.is_finite() || !y.is_finite() || !v.is_finite() || (v != 0.0 && v != 1.0 && v != 2.0) {
            return Err(geom_err("KEYPOINT_INVALID", "keypoints", "keypoint visibility must be 0, 1, or 2"));
        }
        if v != 0.0 {
            any_visible = true;
        }
    }
    if !any_visible {
        return Err(geom_err("KEYPOINT_INVALID", "keypoints", "keypoints must contain at least one v=1/2 point"));
    }
    for &[x, y, v] in keypoints {
        if v != 0.0 && (x < 0.0 || y < 0.0 || x > width || y > height) {
            return Err(geom_err("COORDINATE_OUT_OF_BOUNDS", "keypoints", "keypoint is outside the image bounds"));
        }
    }
    Ok(())
}

/// Validate that `bbox` contains every polygon vertex (holes included; boundary counts as inside).
pub fn bbox_contains_polygon(bbox: [f64; 4], polygon: &[Vec<[f64; 2]>]) -> Result<(), GeomError> {
    let [x1, y1, x2, y2] = bbox;
    if !bbox.iter().all(|v| v.is_finite()) || x1 >= x2 || y1 >= y2 {
        return Err(geom_err("GEOMETRY_INVALID", "bbox", "bbox must be finite and non-degenerate"));
    }
    for seg in polygon {
        for p in seg {
            if !p[0].is_finite()
                || !p[1].is_finite()
                || p[0] < x1
                || p[0] > x2
                || p[1] < y1
                || p[1] > y2
            {
                return Err(geom_err("GEOMETRY_INVALID", "bbox", "bbox does not contain every polygon vertex"));
            }
        }
    }
    Ok(())
}
