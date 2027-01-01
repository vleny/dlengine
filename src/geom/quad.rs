//! Quad geometry helpers and IoU metrics.

/// Quad in TL→TR→BR→BL order.
pub type Quad = [(f64, f64); 4];

pub(super) fn polygon_signed_area(pts: &[(f64, f64)]) -> f64 {
    let n = pts.len();
    if n < 3 {
        return 0.0;
    }
    let mut sum = 0.0;
    let mut prev = pts[0];
    for p in &pts[1..] {
        sum += prev.0 * p.1 - p.0 * prev.1;
        prev = *p;
    }
    sum += prev.0 * pts[0].1 - pts[0].0 * prev.1;
    sum / 2.0
}

/// Precomputed per-quad metrics for repeated IoU comparisons (signed area and axis-aligned bounds).
#[derive(Debug, Clone, Copy)]
pub struct QuadMetrics {
    pub signed_area: f64,
    pub min_x: f64,
    pub min_y: f64,
    pub max_x: f64,
    pub max_y: f64,
}

pub fn quad_metrics(q: &Quad) -> QuadMetrics {
    let signed_area = polygon_signed_area(q);
    let (min_x, min_y, max_x, max_y) = quad_bounds(q);
    QuadMetrics { signed_area, min_x, min_y, max_x, max_y }
}

/// Exact polygon IoU between two quads (orientation-insensitive), union <= 0 -> 0.
pub fn quad_iou(a: &Quad, b: &Quad) -> f64 {
    quad_iou_metrics(a, &quad_metrics(a), b, &quad_metrics(b))
}

/// `quad_iou` using metrics precomputed by [`quad_metrics`]; same fp64 arithmetic and order.
pub fn quad_iou_metrics(a: &Quad, ma: &QuadMetrics, b: &Quad, mb: &QuadMetrics) -> f64 {
    if ma.max_x < mb.min_x || mb.max_x < ma.min_x || ma.max_y < mb.min_y || mb.max_y < ma.min_y {
        return 0.0;
    }
    let area_a = ma.signed_area.abs();
    let signed_b = mb.signed_area;
    let area_b = signed_b.abs();
    let inter = convex_intersection_area(a, b, signed_b >= 0.0).abs();
    let union = area_a + area_b - inter;
    if union <= 0.0 || union.is_nan() || union.is_infinite() {
        0.0
    } else {
        inter / union
    }
}

fn quad_bounds(q: &Quad) -> (f64, f64, f64, f64) {
    let mut min_x = q[0].0;
    let mut max_x = q[0].0;
    let mut min_y = q[0].1;
    let mut max_y = q[0].1;
    for p in &q[1..] {
        min_x = min_x.min(p.0);
        max_x = max_x.max(p.0);
        min_y = min_y.min(p.1);
        max_y = max_y.max(p.1);
    }
    (min_x, min_y, max_x, max_y)
}

fn line_intersection(p1: (f64, f64), p2: (f64, f64), q1: (f64, f64), q2: (f64, f64)) -> Option<(f64, f64)> {
    let (rx, ry) = (p2.0 - p1.0, p2.1 - p1.1);
    let (sx, sy) = (q2.0 - q1.0, q2.1 - q1.1);
    let denom = rx * sy - ry * sx;
    if denom.abs() < 1e-15 {
        return None;
    }
    let t = ((q1.0 - p1.0) * sy - (q1.1 - p1.1) * sx) / denom;
    Some((p1.0 + t * rx, p1.1 + t * ry))
}

/// Sutherland–Hodgman clip of a quad against a quad using fixed-size stack buffers (at most 8
/// vertices at any step). Same arithmetic and vertex order as the Vec-based version.
fn convex_intersection_area(subject: &Quad, clip: &Quad, clip_positive: bool) -> f64 {
    const MAX_VERTS: usize = 8;
    let n = clip.len();
    let mut cur = [(0.0f64, 0.0f64); MAX_VERTS];
    let mut next = [(0.0f64, 0.0f64); MAX_VERTS];
    let mut cur_len = subject.len();
    cur[..cur_len].copy_from_slice(subject);
    for i in 0..n {
        if cur_len == 0 {
            break;
        }
        let (a, b) = if clip_positive {
            (clip[i], clip[(i + 1) % n])
        } else if i + 1 < n {
            (clip[n - 1 - i], clip[n - 2 - i])
        } else {
            (clip[n - 1 - i], clip[n - 1])
        };
        let (ax, ay) = a;
        let (ex, ey) = (b.0 - a.0, b.1 - a.1);
        let mut next_len = 0usize;
        let mut prev = cur[cur_len - 1];
        let mut prev_in = ex * (prev.1 - ay) - ey * (prev.0 - ax) >= 0.0;
        for &p in &cur[..cur_len] {
            let p_in = ex * (p.1 - ay) - ey * (p.0 - ax) >= 0.0;
            if p_in {
                if !prev_in {
                    if let Some(pt) = line_intersection(prev, p, a, b) {
                        if next_len < MAX_VERTS {
                            next[next_len] = pt;
                            next_len += 1;
                        }
                    }
                }
                if next_len < MAX_VERTS {
                    next[next_len] = p;
                    next_len += 1;
                }
            } else if prev_in {
                if let Some(pt) = line_intersection(prev, p, a, b) {
                    if next_len < MAX_VERTS {
                        next[next_len] = pt;
                        next_len += 1;
                    }
                }
            }
            prev = p;
            prev_in = p_in;
        }
        std::mem::swap(&mut cur, &mut next);
        cur_len = next_len;
    }
    polygon_signed_area(&cur[..cur_len]).abs()
}
