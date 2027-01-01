//! Shared geometry, RLE and preprocessing primitives (inference-protocol / profile semantics).

use crate::err::{CErr, CResult};
use crate::manifest::{ColorFormat, Task};
use std::cell::RefCell;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pt {
    pub x: f64,
    pub y: f64,
}

pub fn finite(v: f32) -> bool {
    v.is_finite()
}

/// Column-major mask RLE encode (inference-protocol §4.2).
pub fn rle_encode(width: usize, height: usize, mask: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(16);
    let total = width * height;
    if total == 0 {
        return out;
    }
    let mut current: u8 = 0;
    let mut run: u64 = 0;
    for c in 0..width {
        let mut idx = c;
        for _ in 0..height {
            let v = mask[idx];
            if v != current {
                append_varint(&mut out, run);
                run = 0;
                current = v;
            }
            run += 1;
            idx += width;
        }
    }
    append_varint(&mut out, run);
    out
}

fn append_varint(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out.push(b);
            break;
        }
        out.push(b | 0x80);
    }
}

/// Column-major RLE stream. Gaps between submitted column fragments are background;
/// the pending run spans fragments, columns and stripes until the value changes.
pub(crate) struct WindowRle {
    height: u64,
    total: u64,
    pos: u64,
    current: u8,
    run: u64,
    out: Vec<u8>,
}

impl WindowRle {
    pub(crate) fn new(width: usize, height: usize) -> Self {
        let height = height as u64;
        Self { height, total: width as u64 * height, pos: 0, current: 0, run: 0, out: Vec::new() }
    }

    fn flush(&mut self) -> Result<(), std::collections::TryReserveError> {
        // A u64 varint needs at most ten bytes. Reserve before append_varint's infallible pushes;
        // the first reservation sizes the buffer for a typical mask so it grows fewer times.
        if self.out.capacity() == 0 {
            self.out.try_reserve(64)?;
        } else {
            self.out.try_reserve(10)?;
        }
        append_varint(&mut self.out, self.run);
        self.run = 0;
        Ok(())
    }

    #[inline]
    fn push_run(&mut self, v: u8, n: u64) -> Result<(), std::collections::TryReserveError> {
        if n != 0 {
            if v != self.current {
                self.flush()?;
                self.current = v;
            }
            self.run += n;
        }
        Ok(())
    }

    /// Fragments must be disjoint and supplied in increasing column-major order.
    pub(crate) fn push_column(
        &mut self,
        x: usize,
        y: usize,
        pixels: impl ExactSizeIterator<Item = u8>,
    ) -> Result<(), std::collections::TryReserveError> {
        let start = x as u64 * self.height + y as u64;
        self.push_run(0, start - self.pos)?;
        self.pos = start + pixels.len() as u64;
        for v in pixels {
            self.push_run(v, 1)?;
        }
        Ok(())
    }

    pub(crate) fn finish(mut self) -> Result<Vec<u8>, std::collections::TryReserveError> {
        if self.total != 0 {
            self.push_run(0, self.total - self.pos)?;
            self.flush()?;
        }
        Ok(self.out)
    }
}

/// Column-major RLE encode where only the window `[x_lo, x_hi) x [y_lo, y_hi)` of the
/// `width x height` mask may be non-zero; everything outside the window is zero. `window` is the
/// row-major window mask of size `(x_hi - x_lo) * (y_hi - y_lo)`. The output is bit-identical to
/// `rle_encode` on the equivalent full mask.
pub fn rle_encode_window(
    width: usize,
    height: usize,
    x_lo: usize,
    x_hi: usize,
    y_lo: usize,
    y_hi: usize,
    window: &[u8],
) -> Vec<u8> {
    let mut rle = WindowRle::new(width, height);
    let x_hi = x_hi.min(width);
    let y_hi = y_hi.min(height);
    if x_lo < x_hi && y_lo < y_hi {
        let win_w = x_hi - x_lo;
        for x in x_lo..x_hi {
            let pixels = (0..y_hi - y_lo).map(|r| window[r * win_w + (x - x_lo)]);
            rle.push_column(x, y_lo, pixels).expect("mask RLE allocation failed");
        }
    }
    rle.finish().expect("mask RLE allocation failed")
}

/// Maximum mask elements the decoder will materialize (resource guard; the protocol allows
/// dimensions up to 65536 x 65536, which cannot be allocated in memory).
pub const MAX_RLE_PIXELS: u64 = 134_217_728;

/// Structured mask RLE errors (inference-protocol §4.2 conformance taxonomy).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RleError {
    /// `width`/`height` outside `1..=65536` (field path `width/height`).
    InvalidDims,
    /// Encode mask contains a value other than `0`/`1` (field path `mask`).
    InvalidMaskValue,
    /// Encode mask length differs from `width * height` (field path `mask`).
    InvalidMaskLength,
    /// Valid dimensions whose pixel count exceeds the decoder's resource guard.
    TooLarge,
    Empty,
    TruncatedVarint,
    OverlongVarint,
    VarintOverflow,
    ZeroRun,
    LengthMismatch,
}

impl RleError {
    pub fn code(self) -> &'static str {
        match self {
            RleError::InvalidDims | RleError::InvalidMaskValue | RleError::TooLarge => "RLE_INVALID_INPUT",
            RleError::InvalidMaskLength | RleError::LengthMismatch => "RLE_LENGTH_MISMATCH",
            RleError::Empty => "RLE_EMPTY",
            RleError::TruncatedVarint => "RLE_TRUNCATED_VARINT",
            RleError::OverlongVarint => "RLE_OVERLONG_VARINT",
            RleError::VarintOverflow => "RLE_VARINT_OVERFLOW",
            RleError::ZeroRun => "RLE_ZERO_RUN",
        }
    }

    pub fn field_path(self) -> &'static str {
        match self {
            RleError::InvalidDims | RleError::TooLarge => "width/height",
            RleError::InvalidMaskValue | RleError::InvalidMaskLength => "mask",
            RleError::Empty
            | RleError::TruncatedVarint
            | RleError::OverlongVarint
            | RleError::VarintOverflow
            | RleError::ZeroRun
            | RleError::LengthMismatch => "mask_rle",
        }
    }

    pub fn message(self) -> &'static str {
        match self {
            RleError::InvalidDims => "width and height must be in 1..65536",
            RleError::InvalidMaskValue => "mask values must be 0 or 1",
            RleError::InvalidMaskLength => "mask length does not match width * height",
            RleError::TooLarge => "mask dimensions exceed the decoder resource limit",
            RleError::Empty => "mask_rle is empty",
            RleError::TruncatedVarint => "truncated varint in mask_rle",
            RleError::OverlongVarint => "overlong varint in mask_rle",
            RleError::VarintOverflow => "varint in mask_rle exceeds uint64",
            RleError::ZeroRun => "zero run in the middle of mask_rle",
            RleError::LengthMismatch => "mask_rle run sum does not match width * height",
        }
    }
}

fn check_rle_dims(width: usize, height: usize) -> Result<(), RleError> {
    if width == 0 || height == 0 || width > 65536 || height > 65536 {
        return Err(RleError::InvalidDims);
    }
    Ok(())
}

/// Validate encode input (dimensions, mask values, mask length) and encode column-major RLE.
/// Check order: dimensions, mask values, mask length (inference-protocol §4.2).
pub fn rle_encode_checked(width: usize, height: usize, mask: &[u8]) -> Result<Vec<u8>, RleError> {
    check_rle_dims(width, height)?;
    if mask.iter().any(|&v| v > 1) {
        return Err(RleError::InvalidMaskValue);
    }
    let total = width as u64 * height as u64;
    if mask.len() as u64 != total {
        return Err(RleError::InvalidMaskLength);
    }
    Ok(rle_encode(width, height, mask))
}

/// Column-major mask RLE decode returning row-major 0/1 mask.
/// Check order: dimensions, empty input, varints (overlong/overflow/truncated), zero runs, sum.
pub fn rle_decode(width: usize, height: usize, data: &[u8]) -> Result<Vec<u8>, RleError> {
    check_rle_dims(width, height)?;
    let total = width as u64 * height as u64;
    if data.is_empty() {
        return Err(RleError::Empty);
    }
    let mut sum: u64 = 0;
    let mut pos = 0usize;
    let mut run_index = 0usize;
    while pos < data.len() {
        let (value, n) = read_varint(&data[pos..])?;
        pos += n;
        if run_index > 0 && value == 0 {
            return Err(RleError::ZeroRun);
        }
        if value > total - sum {
            return Err(RleError::LengthMismatch);
        }
        sum += value;
        run_index += 1;
    }
    if sum != total {
        return Err(RleError::LengthMismatch);
    }
    if total > MAX_RLE_PIXELS {
        return Err(RleError::TooLarge);
    }
    let mut mask = crate::alloc::zeroed::<u8>(total as usize).map_err(|_| RleError::TooLarge)?;
    pos = 0;
    let mut idx = 0usize;
    let mut bit: u8 = 0;
    while pos < data.len() {
        let (run, n) = read_varint(&data[pos..])?;
        pos += n;
        if bit == 1 && run > 0 {
            fill_column_major(&mut mask, width, height, idx, idx + run as usize);
        }
        idx += run as usize;
        bit ^= 1;
    }
    Ok(mask)
}

fn fill_column_major(mask: &mut [u8], width: usize, height: usize, start: usize, end: usize) {
    let mut c = start / height;
    let mut r = start - c * height;
    let mut idx = start;
    while idx < end {
        let mut n = height - r;
        if end - idx < n {
            n = end - idx;
        }
        let mut p = r * width + c;
        for _ in 0..n {
            mask[p] = 1;
            p += width;
        }
        idx += n;
        c += 1;
        r = 0;
    }
}

fn read_varint(data: &[u8]) -> Result<(u64, usize), RleError> {
    if data.is_empty() {
        return Err(RleError::TruncatedVarint);
    }
    if data[0] < 0x80 {
        return Ok((data[0] as u64, 1));
    }
    let mut value = 0u64;
    let mut shift = 0u32;
    let mut i = 0usize;
    loop {
        if i >= data.len() {
            return Err(RleError::TruncatedVarint);
        }
        let b = data[i];
        i += 1;
        if i > 10 || (i == 10 && b > 1) {
            return Err(RleError::VarintOverflow);
        }
        value |= ((b & 0x7f) as u64) << shift;
        if b & 0x80 == 0 {
            if i > 1 && b == 0 {
                return Err(RleError::OverlongVarint);
            }
            return Ok((value, i));
        }
        shift += 7;
    }
}

/// Quad in TL→TR→BR→BL order.
pub type Quad = [(f64, f64); 4];
pub type BBoxF = [f64; 4];

fn polygon_signed_area(pts: &[(f64, f64)]) -> f64 {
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

// ---------------- Preprocessing primitives ----------------

#[derive(Debug, Clone)]
pub struct Image {
    pub width: u32,
    pub height: u32,
    pub color: ColorFormat,
    pub pix: Vec<u8>,
}

impl Image {
    #[cfg(test)]
    pub fn new(width: u32, height: u32, color: ColorFormat) -> Self {
        Self::try_new(width, height, color).expect("image buffer allocation failed")
    }

    fn try_new(width: u32, height: u32, color: ColorFormat) -> Result<Self, ()> {
        let n = (width as usize)
            .checked_mul(height as usize)
            .and_then(|v| v.checked_mul(color.channels()))
            .ok_or(())?;
        let pix = crate::alloc::zeroed::<u8>(n).map_err(|_| ())?;
        Ok(Self { width, height, color, pix })
    }
}

pub fn round_half_even(v: f64) -> i64 {
    // Rust's round_ties_even matches Python's round half-to-even.
    v.round_ties_even() as i64
}

#[derive(Debug, Clone, Copy)]
pub struct LetterboxGeom {
    pub content_w: u32,
    pub content_h: u32,
    pub left: u32,
    pub top: u32,
}

pub fn letterbox_geom(w: u32, h: u32, target_w: u32, target_h: u32) -> LetterboxGeom {
    let s = (target_w as f64 / w as f64).min(target_h as f64 / h as f64);
    let cw = (round_half_even(w as f64 * s) as u32).clamp(1, target_w);
    let ch = (round_half_even(h as f64 * s) as u32).clamp(1, target_h);
    LetterboxGeom {
        content_w: cw,
        content_h: ch,
        left: (target_w - cw) / 2,
        top: (target_h - ch) / 2,
    }
}

/// OpenCV INTER_LINEAR resize (half-pixel center, clamped edges).
#[cfg(test)]
pub fn resize_opencv(src: ImageRef<'_>, dst_w: u32, dst_h: u32) -> Image {
    try_resize_opencv(src, dst_w, dst_h).expect("image resize failed")
}

#[allow(clippy::result_unit_err)]
pub fn try_resize_opencv(src: ImageRef<'_>, dst_w: u32, dst_h: u32) -> Result<Image, ()> {
    let mut out = Image::try_new(dst_w, dst_h, src.color)?;
    let stride = dst_w as usize * src.color.channels();
    try_resize_opencv_into(src, dst_w, dst_h, &mut out.pix, stride, 0)?;
    Ok(out)
}

/// Resize `src` into a `dst_w`×`dst_h` region of `dst` starting at byte offset `dst_off`, using
/// `dst_stride` bytes between destination rows. Produces the same pixels as the OpenCV
/// `INTER_LINEAR` resize (`resize_opencv` in tests) without allocating an intermediate image.
pub fn resize_opencv_into(
    src: ImageRef<'_>,
    dst_w: u32,
    dst_h: u32,
    dst: &mut [u8],
    dst_stride: usize,
    dst_off: usize,
) {
    let _ = try_resize_opencv_into(src, dst_w, dst_h, dst, dst_stride, dst_off);
}

fn try_resize_opencv_into(
    src: ImageRef<'_>,
    dst_w: u32,
    dst_h: u32,
    dst: &mut [u8],
    dst_stride: usize,
    dst_off: usize,
) -> Result<(), ()> {
    let ch = src.color.channels();
    let row_bytes = dst_w as usize * ch;
    if dst_w == src.width && dst_h == src.height {
        for j in 0..dst_h as usize {
            let d = dst_off + j * dst_stride;
            let s = j * src.width as usize * ch;
            dst[d..d + row_bytes].copy_from_slice(&src.pix[s..s + row_bytes]);
        }
        return Ok(());
    }
    with_opencv_samples(src.width as usize, src.height as usize, dst_w as usize, dst_h as usize, ch, |xs, ys| {
        if ch != 3 {
            for (j, yj) in ys.iter().enumerate() {
                let row = dst_off + j * dst_stride;
                for (i, s) in xs.iter().enumerate() {
                    let d = row + i * ch;
                    for c in 0..ch {
                        let p00 = src.pix[yj.i0 + s.i0 + c] as f64;
                        let p10 = src.pix[yj.i0 + s.i1 + c] as f64;
                        let p01 = src.pix[yj.i1 + s.i0 + c] as f64;
                        let p11 = src.pix[yj.i1 + s.i1 + c] as f64;
                        let top = p00 * s.omf + p10 * s.f;
                        let bot = p01 * s.omf + p11 * s.f;
                        let v = top * yj.omf + bot * yj.f;
                        dst[d + c] = clamp_u8(v);
                    }
                }
            }
            return;
        }
        for (j, yj) in ys.iter().enumerate() {
            let row = dst_off + j * dst_stride;
            let yi0 = yj.i0;
            let yi1 = yj.i1;
            let yomf = yj.omf;
            let yf = yj.f;
            for (i, s) in xs.iter().enumerate() {
                let d = row + i * 3;
                let si0 = s.i0;
                let si1 = s.i1;
                let sf = s.f;
                let somf = s.omf;
                let r0 = yi0 + si0;
                let r1 = yi0 + si1;
                let r2 = yi1 + si0;
                let r3 = yi1 + si1;
                let p00 = src.pix[r0] as f64;
                let p10 = src.pix[r1] as f64;
                let p01 = src.pix[r2] as f64;
                let p11 = src.pix[r3] as f64;
                let top = p00 * somf + p10 * sf;
                let bot = p01 * somf + p11 * sf;
                let v0 = top * yomf + bot * yf;
                let p00 = src.pix[r0 + 1] as f64;
                let p10 = src.pix[r1 + 1] as f64;
                let p01 = src.pix[r2 + 1] as f64;
                let p11 = src.pix[r3 + 1] as f64;
                let top = p00 * somf + p10 * sf;
                let bot = p01 * somf + p11 * sf;
                let v1 = top * yomf + bot * yf;
                let p00 = src.pix[r0 + 2] as f64;
                let p10 = src.pix[r1 + 2] as f64;
                let p01 = src.pix[r2 + 2] as f64;
                let p11 = src.pix[r3 + 2] as f64;
                let top = p00 * somf + p10 * sf;
                let bot = p01 * somf + p11 * sf;
                let v2 = top * yomf + bot * yf;
                dst[d] = clamp_u8(v0);
                dst[d + 1] = clamp_u8(v1);
                dst[d + 2] = clamp_u8(v2);
            }
        }
    })
}

struct AxisSample {
    i0: usize,
    i1: usize,
    f: f64,
    omf: f64,
}

#[derive(Default)]
struct SampleScratch {
    xs: Vec<AxisSample>,
    ys: Vec<AxisSample>,
}

thread_local! {
    /// Per-thread scratch buffers reused across resizes so per-image sampling tables do not
    /// reallocate each time. Capacity is bounded by the largest table seen on the thread.
    static SAMPLE_SCRATCH: RefCell<SampleScratch> = RefCell::new(SampleScratch::default());
}

/// Run `f` with the OpenCV bilinear sample tables for `(src_w, src_h)` → `(dst_w, dst_h)` at
/// channel count `ch`, reusing thread-local buffers. `f` must not call back into this helper.
fn with_opencv_samples<R>(
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
    ch: usize,
    f: impl FnOnce(&[AxisSample], &[AxisSample]) -> R,
) -> Result<R, ()> {
    SAMPLE_SCRATCH.with(|cell| match cell.try_borrow_mut() {
        Ok(mut scratch) => {
            let SampleScratch { xs, ys } = &mut *scratch;
            fill_opencv_samples(xs, src_w, dst_w, ch)?;
            fill_opencv_samples(ys, src_h, dst_h, src_w * ch)?;
            Ok(f(xs, ys))
        }
        Err(_) => {
            let mut xs = Vec::new();
            let mut ys = Vec::new();
            fill_opencv_samples(&mut xs, src_w, dst_w, ch)?;
            fill_opencv_samples(&mut ys, src_h, dst_h, src_w * ch)?;
            Ok(f(&xs, &ys))
        }
    })
}

fn fill_opencv_samples(
    out: &mut Vec<AxisSample>,
    src_len: usize,
    dst_len: usize,
    stride: usize,
) -> Result<(), ()> {
    out.clear();
    crate::alloc::reserve_exact(out, dst_len).map_err(|_| ())?;
    let sl = src_len as f64;
    let dl = dst_len as f64;
    for i in 0..dst_len {
        let u = ((i as f64 + 0.5) * sl / dl - 0.5).clamp(0.0, sl - 1.0);
        let i0 = u.floor() as usize;
        let i1 = (i0 + 1).min(src_len - 1);
        let f = u - i0 as f64;
        out.push(AxisSample { i0: i0 * stride, i1: i1 * stride, f, omf: 1.0 - f });
    }
    Ok(())
}

/// Rounds a positive finite value in `(0, 255)` to the nearest integer, ties away from zero,
/// bit-identical to `f64::round` for that range. Uses the `2^52` exponent shift so the
/// round-to-nearest-even add runs inline instead of a `round` libm call per channel per pixel;
/// an exact tie that landed on the even lower integer is corrected by `+1`.
#[inline]
fn round_half_away_pos(v: f64) -> f64 {
    const MAGIC: f64 = 4503599627370496.0;
    let r = (v + MAGIC) - MAGIC;
    if v - r == 0.5 {
        r + 1.0
    } else {
        r
    }
}

fn clamp_u8(v: f64) -> u8 {
    if v <= 0.0 {
        0
    } else if v >= 255.0 {
        255
    } else {
        round_half_away_pos(v) as u8
    }
}

/// Whether `src` can be mapped to `dst` by the color fallback (same format, RGB↔BGR swap,
/// or Gray broadcast to RGB/BGR). RGB/BGR → GRAY reduction is rejected.
pub(crate) fn color_fallback_allowed(src: ColorFormat, dst: ColorFormat) -> bool {
    use ColorFormat::*;
    src == dst || matches!((src, dst), (Gray, Rgb) | (Gray, Bgr) | (Rgb, Bgr) | (Bgr, Rgb))
}

/// Source channel index that provides destination channel `dst_c` after the color fallback.
#[inline]
pub(crate) fn map_src_channel(src: ColorFormat, dst: ColorFormat, dst_c: usize) -> usize {
    match (src, dst) {
        (ColorFormat::Gray, _) => 0,
        (ColorFormat::Rgb, ColorFormat::Bgr) | (ColorFormat::Bgr, ColorFormat::Rgb) => 2 - dst_c,
        _ => dst_c,
    }
}

/// Resize `src` into a `dst_w`×`dst_h` region of `dst` while mapping channels from
/// `src.color` to `dst_color` on read (no intermediate converted image). The arithmetic is the
/// same as converting first and then calling [`resize_opencv_into`], so results are
/// bit-identical.
fn try_resize_mapped_into(
    src: ImageRef<'_>,
    dst_w: u32,
    dst_h: u32,
    dst_color: ColorFormat,
    dst: &mut [u8],
    dst_stride: usize,
    dst_off: usize,
) -> Result<(), ()> {
    if src.color == dst_color {
        return try_resize_opencv_into(src, dst_w, dst_h, dst, dst_stride, dst_off);
    }
    let sch = src.color.channels();
    let dch = dst_color.channels();
    if dst_w == src.width && dst_h == src.height {
        for j in 0..dst_h as usize {
            let d = dst_off + j * dst_stride;
            let s = j * src.width as usize * sch;
            for i in 0..dst_w as usize {
                for c in 0..dch {
                    dst[d + i * dch + c] = src.pix[s + i * sch + map_src_channel(src.color, dst_color, c)];
                }
            }
        }
        return Ok(());
    }
    with_opencv_samples(src.width as usize, src.height as usize, dst_w as usize, dst_h as usize, sch, |xs, ys| {
        if dch != 3 {
            for (j, yj) in ys.iter().enumerate() {
                let row = dst_off + j * dst_stride;
                for (i, s) in xs.iter().enumerate() {
                    let d = row + i * dch;
                    for c in 0..dch {
                        let sc = map_src_channel(src.color, dst_color, c);
                        let p00 = src.pix[yj.i0 + s.i0 + sc] as f64;
                        let p10 = src.pix[yj.i0 + s.i1 + sc] as f64;
                        let p01 = src.pix[yj.i1 + s.i0 + sc] as f64;
                        let p11 = src.pix[yj.i1 + s.i1 + sc] as f64;
                        let top = p00 * s.omf + p10 * s.f;
                        let bot = p01 * s.omf + p11 * s.f;
                        let v = top * yj.omf + bot * yj.f;
                        dst[d + c] = clamp_u8(v);
                    }
                }
            }
            return;
        }
        let [m0, m1, m2] = [
            map_src_channel(src.color, dst_color, 0),
            map_src_channel(src.color, dst_color, 1),
            map_src_channel(src.color, dst_color, 2),
        ];
        for (j, yj) in ys.iter().enumerate() {
            let row = dst_off + j * dst_stride;
            let yi0 = yj.i0;
            let yi1 = yj.i1;
            let yomf = yj.omf;
            let yf = yj.f;
            for (i, s) in xs.iter().enumerate() {
                let d = row + i * 3;
                let si0 = s.i0;
                let si1 = s.i1;
                let sf = s.f;
                let somf = s.omf;
                let r0 = yi0 + si0;
                let r1 = yi0 + si1;
                let r2 = yi1 + si0;
                let r3 = yi1 + si1;
                let p00 = src.pix[r0 + m0] as f64;
                let p10 = src.pix[r1 + m0] as f64;
                let p01 = src.pix[r2 + m0] as f64;
                let p11 = src.pix[r3 + m0] as f64;
                let top = p00 * somf + p10 * sf;
                let bot = p01 * somf + p11 * sf;
                let v0 = top * yomf + bot * yf;
                let p00 = src.pix[r0 + m1] as f64;
                let p10 = src.pix[r1 + m1] as f64;
                let p01 = src.pix[r2 + m1] as f64;
                let p11 = src.pix[r3 + m1] as f64;
                let top = p00 * somf + p10 * sf;
                let bot = p01 * somf + p11 * sf;
                let v1 = top * yomf + bot * yf;
                let p00 = src.pix[r0 + m2] as f64;
                let p10 = src.pix[r1 + m2] as f64;
                let p01 = src.pix[r2 + m2] as f64;
                let p11 = src.pix[r3 + m2] as f64;
                let top = p00 * somf + p10 * sf;
                let bot = p01 * somf + p11 * sf;
                let v2 = top * yomf + bot * yf;
                dst[d] = clamp_u8(v0);
                dst[d + 1] = clamp_u8(v1);
                dst[d + 2] = clamp_u8(v2);
            }
        }
    })
}

/// Letterbox to `dst_color` with the color fallback fused into the resize sampling, so no
/// full-size converted copy is allocated. Returns `ColorReduction` when the mapping is not
/// allowed.
fn letterbox_with_color(
    src: ImageRef<'_>,
    target_w: u32,
    target_h: u32,
    dst_color: ColorFormat,
) -> Result<(Image, LetterboxGeom), PreprocessError> {
    try_letterbox_with_color(src, target_w, target_h, dst_color).map_err(|e| match e {
        LetterboxError::ColorReduction => PreprocessError::ColorReduction,
        LetterboxError::Alloc => PreprocessError::CanvasTooLarge,
    })
}

enum LetterboxError {
    ColorReduction,
    Alloc,
}

fn try_letterbox_with_color(
    src: ImageRef<'_>,
    target_w: u32,
    target_h: u32,
    dst_color: ColorFormat,
) -> Result<(Image, LetterboxGeom), LetterboxError> {
    if !color_fallback_allowed(src.color, dst_color) {
        return Err(LetterboxError::ColorReduction);
    }
    let geom = letterbox_geom(src.width, src.height, target_w, target_h);
    let dch = dst_color.channels();
    let tw = target_w as usize;
    let stride = tw * dch;
    let mut out = Image::try_new(target_w, target_h, dst_color).map_err(|_| LetterboxError::Alloc)?;
    let top = geom.top as usize;
    let left = geom.left as usize;
    let cw = geom.content_w as usize;
    let chh = geom.content_h as usize;
    // Fill only the padding border; the content region is written directly by the resize.
    out.pix[..top * stride].fill(114);
    let bottom_start = (top + chh) * stride;
    out.pix[bottom_start..].fill(114);
    let left_bytes = left * dch;
    let right_start = (left + cw) * dch;
    for y in top..top + chh {
        let row = y * stride;
        out.pix[row..row + left_bytes].fill(114);
        out.pix[row + right_start..row + stride].fill(114);
    }
    try_resize_mapped_into(
        src,
        geom.content_w,
        geom.content_h,
        dst_color,
        &mut out.pix,
        stride,
        top * stride + left_bytes,
    )
    .map_err(|_| LetterboxError::Alloc)?;
    Ok((out, geom))
}

/// Fallible letterbox to target canvas: resized content centered, fill 114 on the padding border only.
pub fn try_letterbox(
    src: ImageRef<'_>,
    target_w: u32,
    target_h: u32,
) -> Result<(Image, LetterboxGeom), PreprocessError> {
    letterbox_with_color(src, target_w, target_h, src.color)
}

/// Letterbox to target canvas: resized content centered, fill 114 on the padding border only.
#[cfg(test)]
pub fn letterbox(src: ImageRef<'_>, target_w: u32, target_h: u32) -> (Image, LetterboxGeom) {
    try_letterbox(src, target_w, target_h).expect("same-color letterbox is always allowed")
}

// ---------- PIL-style bilinear resize (torchvision T.Resize BILINEAR) ----------

pub(crate) struct PilTap {
    pub(crate) off: usize,
    pub(crate) w: i32,
}

#[derive(Default)]
pub(crate) struct PilPlan {
    pub(crate) taps: Vec<PilTap>,
    pub(crate) offsets: Vec<usize>,
}

/// Bounded cache of PIL sample plans per thread. Keys are `(in_size, out_size, stride)`;
/// `in_size`/`out_size` are axis extents (bounded by the 65536 profile/manifest limit) and
/// `stride` is either a channel count or a row stride in bytes (bounded by practical canvas
/// widths), so the key space is bounded. The number of cached plans is capped.
#[derive(Default)]
struct PilPlanCache {
    entries: Vec<(usize, usize, usize, Arc<PilPlan>)>,
}

const PIL_PLAN_CACHE_MAX: usize = 32;
const PIL_PLAN_CACHE_MAX_BYTES: usize = 4 * 1024 * 1024;

thread_local! {
    /// Per-thread cache of PIL sample plans keyed by `(in_size, out_size, stride)`, so repeated
    /// resizes with the same dimensions reuse the computed taps instead of reallocating them.
    static PIL_PLAN_CACHE: RefCell<PilPlanCache> = RefCell::new(PilPlanCache::default());
}

fn pil_plan_size(plan: &PilPlan) -> usize {
    plan.taps.len() * std::mem::size_of::<PilTap>() + plan.offsets.len() * std::mem::size_of::<usize>()
}

impl PilPlanCache {
    fn get(&self, in_size: usize, out_size: usize, stride: usize) -> Option<Arc<PilPlan>> {
        self.entries
            .iter()
            .find(|e| e.0 == in_size && e.1 == out_size && e.2 == stride)
            .map(|e| Arc::clone(&e.3))
    }
    fn insert(&mut self, in_size: usize, out_size: usize, stride: usize, plan: Arc<PilPlan>) {
        if self.entries.iter().any(|e| e.0 == in_size && e.1 == out_size && e.2 == stride) {
            return;
        }
        let size = pil_plan_size(&plan);
        if size > PIL_PLAN_CACHE_MAX_BYTES {
            return;
        }
        while !self.entries.is_empty() {
            let total: usize = self.entries.iter().map(|e| pil_plan_size(&e.3)).sum();
            if self.entries.len() < PIL_PLAN_CACHE_MAX && total + size <= PIL_PLAN_CACHE_MAX_BYTES {
                break;
            }
            self.entries.remove(0);
        }
        self.entries.push((in_size, out_size, stride, plan));
    }
}

/// Sample plan for `in_size` → `out_size` at `stride`, shared from the thread-local bounded
/// cache when present; a cache miss computes it once and stores it.
pub(crate) fn cached_pil_plan(in_size: usize, out_size: usize, stride: usize) -> Result<Arc<PilPlan>, ()> {
    PIL_PLAN_CACHE.with(|cell| match cell.try_borrow_mut() {
        Ok(mut cache) => {
            if let Some(plan) = cache.get(in_size, out_size, stride) {
                return Ok(plan);
            }
            let plan = Arc::new(compute_pil_plan(in_size, out_size, stride)?);
            cache.insert(in_size, out_size, stride, Arc::clone(&plan));
            Ok(plan)
        }
        Err(_) => Ok(Arc::new(compute_pil_plan(in_size, out_size, stride)?)),
    })
}

fn compute_pil_plan(in_size: usize, out_size: usize, stride: usize) -> Result<PilPlan, ()> {
    let scale = in_size as f64 / out_size as f64;
    let filter_scale = scale.max(1.0);
    let support = filter_scale;
    let mut offsets = crate::alloc::zeroed::<usize>(out_size + 1).map_err(|_| ())?;
    let max_taps_per_out = (2.0 * support + 0.5).ceil() as usize + 1;
    let mut taps = crate::alloc::with_capacity::<PilTap>(out_size.saturating_mul(max_taps_per_out))
        .map_err(|_| ())?;
    for (xx, offset) in offsets.iter_mut().enumerate().take(out_size) {
        *offset = taps.len();
        let center = (xx as f64 + 0.5) * scale;
        let xmin = ((center - support + 0.5) as isize).max(0) as usize;
        let xmax = ((center + support + 0.5) as isize).min(in_size as isize) as usize;
        let mut ww = 0.0f64;
        for x in xmin..xmax {
            let t = ((x as f64 - center + 0.5) / filter_scale).abs();
            if t < 1.0 {
                ww += 1.0 - t;
            }
        }
        let start = taps.len();
        for x in xmin..xmax {
            let t = ((x as f64 - center + 0.5) / filter_scale).abs();
            let mut w = if t < 1.0 { 1.0 - t } else { 0.0 };
            if ww != 0.0 {
                w /= ww;
            }
            let q = if w < 0.0 {
                (-0.5 + w * ((1u64 << 22) as f64)) as i64
            } else {
                (0.5 + w * ((1u64 << 22) as f64)) as i64
            };
            if q != 0 {
                taps.push(PilTap { off: x * stride, w: q as i32 });
            }
        }
        if taps.len() == start {
            taps.push(PilTap { off: xmin * stride, w: 1 << 22 });
        }
    }
    offsets[out_size] = taps.len();
    Ok(PilPlan { taps, offsets })
}

fn clip8_fixed(v: i64) -> u8 {
    let v = v >> 22;
    if v < 0 {
        0
    } else if v > 255 {
        255
    } else {
        v as u8
    }
}

/// PIL bilinear resize (two-pass, 8-bit intermediate).
#[cfg(test)]
pub fn resize_pil(src: ImageRef<'_>, dst_w: u32, dst_h: u32) -> Image {
    try_resize_pil(src, dst_w, dst_h).expect("image resize failed")
}

#[allow(clippy::result_unit_err)]
pub fn try_resize_pil(src: ImageRef<'_>, dst_w: u32, dst_h: u32) -> Result<Image, ()> {
    try_resize_pil_mapped(src, dst_w, dst_h, src.color)
}

/// Two-pass PIL bilinear resize with the color fallback fused into the sampling: source pixels
/// are read through the channel mapping to `dst_color`, producing an image in `dst_color`
/// without an intermediate full-size converted copy. Same arithmetic as converting first and
/// then calling [`try_resize_pil`], so results are bit-identical.
fn try_resize_pil_mapped(
    src: ImageRef<'_>,
    dst_w: u32,
    dst_h: u32,
    dst_color: ColorFormat,
) -> Result<Image, ()> {
    let sch = src.color.channels();
    let dch = dst_color.channels();
    let map: [usize; 3] = [
        map_src_channel(src.color, dst_color, 0),
        map_src_channel(src.color, dst_color, 1),
        map_src_channel(src.color, dst_color, 2),
    ];
    if dst_w == src.width && dst_h == src.height {
        if src.color == dst_color {
            let mut pix = crate::alloc::with_capacity::<u8>(src.pix.len()).map_err(|_| ())?;
            pix.extend_from_slice(src.pix);
            return Ok(Image { width: src.width, height: src.height, color: src.color, pix });
        }
        let mut out = Image::try_new(dst_w, dst_h, dst_color)?;
        for y in 0..dst_h as usize {
            let s = y * src.width as usize * sch;
            let d = y * dst_w as usize * dch;
            for x in 0..dst_w as usize {
                for c in 0..dch {
                    out.pix[d + x * dch + c] = src.pix[s + x * sch + map[c]];
                }
            }
        }
        return Ok(out);
    }
    if dst_w == src.width {
        // Height-only resize: the vertical pass reads the source directly, mapping channels
        // from `src.color` to `dst_color`.
        let w = src.width as usize;
        let row_stride = w * sch;
        let plan = cached_pil_plan(src.height as usize, dst_h as usize, row_stride)?;
        let out_stride = w * dch;
        let mut out = Image::try_new(src.width, dst_h, dst_color)?;
        for y in 0..dst_h as usize {
            let dst_row = &mut out.pix[y * out_stride..(y + 1) * out_stride];
            for x in 0..w {
                let mut sums = [1i64 << 21; 3];
                for t in &plan.taps[plan.offsets[y]..plan.offsets[y + 1]] {
                    let p = t.off + x * sch;
                    for c in 0..dch {
                        sums[c] += src.pix[p + map[c]] as i64 * t.w as i64;
                    }
                }
                for c in 0..dch {
                    dst_row[x * dch + c] = clip8_fixed(sums[c]);
                }
            }
        }
        return Ok(out);
    }
    let plan = cached_pil_plan(src.width as usize, dst_w as usize, sch)?;
    let sw = src.width as usize;
    let dw = dst_w as usize;
    let mut inter = Image::try_new(dst_w, src.height, dst_color)?;
    for y in 0..src.height as usize {
        let src_row = &src.pix[y * sw * sch..(y + 1) * sw * sch];
        let dst_row = &mut inter.pix[y * dw * dch..(y + 1) * dw * dch];
        for x in 0..dw {
            let mut sums = [1i64 << 21; 3];
            for t in &plan.taps[plan.offsets[x]..plan.offsets[x + 1]] {
                for c in 0..dch {
                    sums[c] += src_row[t.off + map[c]] as i64 * t.w as i64;
                }
            }
            for c in 0..dch {
                dst_row[x * dch + c] = clip8_fixed(sums[c]);
            }
        }
    }
    if dst_h == src.height {
        return Ok(inter);
    }
    // Vertical pass: the horizontal intermediate is already in `dst_color`.
    let cur_w = dw;
    let out_stride = cur_w * dch;
    let plan = cached_pil_plan(src.height as usize, dst_h as usize, out_stride)?;
    let mut out = Image::try_new(dst_w, dst_h, dst_color)?;
    for y in 0..dst_h as usize {
        let dst_row = &mut out.pix[y * out_stride..(y + 1) * out_stride];
        for x in 0..cur_w {
            let mut sums = [1i64 << 21; 3];
            for t in &plan.taps[plan.offsets[y]..plan.offsets[y + 1]] {
                let p = t.off + x * dch;
                for c in 0..dch {
                    sums[c] += inter.pix[p + c] as i64 * t.w as i64;
                }
            }
            for c in 0..dch {
                dst_row[x * dch + c] = clip8_fixed(sums[c]);
            }
        }
    }
    Ok(out)
}

/// Result of classification Resize + CenterCrop, including the crop offsets.
pub struct CenterCrop {
    pub image: Image,
    pub crop_left: u32,
    pub crop_top: u32,
}

/// Two-pass PIL bilinear resize producing only the crop window `[left, left + target_w)` ×
/// `[top, top + target_h)` of the `dst_w`×`dst_h` resized image. Same arithmetic and sample
/// plans as [`resize_pil`]; out-of-range crop pixels stay zero.
fn try_resize_pil_crop(
    src: ImageRef<'_>,
    dst_w: u32,
    dst_h: u32,
    left: u32,
    top: u32,
    target_w: u32,
    target_h: u32,
) -> Result<Image, ()> {
    let ch = src.color.channels();
    let mut out = Image::try_new(target_w, target_h, src.color)?;
    if dst_w == src.width && dst_h == src.height {
        for y in 0..target_h {
            let sy = top + y;
            if sy >= src.height {
                continue;
            }
            for x in 0..target_w {
                let sx = left + x;
                if sx >= src.width {
                    continue;
                }
                let di = ((y * target_w + x) as usize) * ch;
                let si = ((sy * src.width + sx) as usize) * ch;
                out.pix[di..di + ch].copy_from_slice(&src.pix[si..si + ch]);
            }
        }
        return Ok(out);
    }
    // Horizontal pass: only the crop columns are produced when the width changes.
    let inter: Option<Image> = if dst_w != src.width {
        let plan = cached_pil_plan(src.width as usize, dst_w as usize, ch)?;
        let sw = src.width as usize;
        let dw = dst_w as usize;
        let tw = target_w as usize;
        let mut inter = Image::try_new(target_w, src.height, src.color)?;
        for y in 0..src.height as usize {
            let src_row = &src.pix[y * sw * ch..(y + 1) * sw * ch];
            let dst_row = &mut inter.pix[y * tw * ch..(y + 1) * tw * ch];
            for i in 0..tw {
                let x = left as usize + i;
                if x >= dw {
                    break;
                }
                let mut sums = [1i64 << 21; 3];
                for t in &plan.taps[plan.offsets[x]..plan.offsets[x + 1]] {
                    for c in 0..ch {
                        sums[c] += src_row[t.off + c] as i64 * t.w as i64;
                    }
                }
                for c in 0..ch {
                    dst_row[i * ch + c] = clip8_fixed(sums[c]);
                }
            }
        }
        Some(inter)
    } else {
        None
    };
    if dst_h != src.height {
        let (cur_w, cur_pix): (u32, &[u8]) = match &inter {
            Some(im) => (im.width, im.pix.as_slice()),
            None => (src.width, src.pix),
        };
        let cur_w = cur_w as usize;
        let tw = target_w as usize;
        let row_stride = cur_w * ch;
        let plan = cached_pil_plan(src.height as usize, dst_h as usize, row_stride)?;
        for y in 0..target_h as usize {
            let sy = top as usize + y;
            if sy >= dst_h as usize {
                continue;
            }
            let dst_row = &mut out.pix[y * tw * ch..(y + 1) * tw * ch];
            for i in 0..tw {
                // With a horizontal intermediate its columns are already the crop columns;
                // otherwise the source is full-width and the crop offset applies here.
                let x = if inter.is_some() { i } else { left as usize + i };
                if x >= cur_w {
                    break;
                }
                let mut sums = [1i64 << 21; 3];
                for t in &plan.taps[plan.offsets[sy]..plan.offsets[sy + 1]] {
                    let p = t.off + x * ch;
                    for c in 0..ch {
                        sums[c] += cur_pix[p + c] as i64 * t.w as i64;
                    }
                }
                for c in 0..ch {
                    dst_row[i * ch + c] = clip8_fixed(sums[c]);
                }
            }
        }
        return Ok(out);
    }
    // Height unchanged: the horizontal intermediate already has the crop columns; copy the
    // crop rows.
    let inter = inter.ok_or(())?;
    let row_stride = target_w as usize * ch;
    for y in 0..target_h {
        let sy = top + y;
        if sy >= inter.height {
            continue;
        }
        let d = y as usize * row_stride;
        let s = sy as usize * row_stride;
        out.pix[d..d + row_stride].copy_from_slice(&inter.pix[s..s + row_stride]);
    }
    Ok(out)
}

pub(crate) fn center_crop_plan(src: ImageRef<'_>, target_w: u32, target_h: u32) -> (u32, u32, u32, u32) {
    if target_w != target_h {
        return (target_w, target_h, 0, 0);
    }
    let s = target_w;
    let (mut rw, mut rh);
    if src.width <= src.height {
        rw = s;
        rh = ((s as u64 * src.height as u64) / src.width as u64) as u32;
    } else {
        rh = s;
        rw = ((s as u64 * src.width as u64) / src.height as u64) as u32;
    }
    rw = rw.max(s);
    rh = rh.max(s);
    let left = round_half_even((rw - s) as f64 / 2.0) as u32;
    let top = round_half_even((rh - s) as f64 / 2.0) as u32;
    (rw, rh, left, top)
}

#[allow(clippy::result_unit_err)]
pub fn try_resize_center_crop_with_offset(
    src: ImageRef<'_>,
    target_w: u32,
    target_h: u32,
) -> Result<CenterCrop, ()> {
    let (rw, rh, left, top) = center_crop_plan(src, target_w, target_h);
    if target_w != target_h {
        return Ok(CenterCrop { image: try_resize_pil(src, target_w, target_h)?, crop_left: 0, crop_top: 0 });
    }
    let image = try_resize_pil_crop(src, rw, rh, left, top, target_w, target_h)?;
    Ok(CenterCrop { image, crop_left: left, crop_top: top })
}

/// Classification Resize + CenterCrop with the applied crop offsets (half-to-even rounding).
#[cfg(test)]
pub fn resize_center_crop_with_offset(src: ImageRef<'_>, target_w: u32, target_h: u32) -> CenterCrop {
    try_resize_center_crop_with_offset(src, target_w, target_h).expect("image resize failed")
}

/// Classification Resize + CenterCrop.
#[cfg(test)]
pub fn resize_center_crop(src: ImageRef<'_>, target_w: u32, target_h: u32) -> Image {
    resize_center_crop_with_offset(src, target_w, target_h).image
}

/// Borrowed view of a pixel buffer; lets preprocessing avoid cloning large inputs.
#[derive(Debug, Clone, Copy)]
pub struct ImageRef<'a> {
    pub width: u32,
    pub height: u32,
    pub color: ColorFormat,
    pub pix: &'a [u8],
}

impl<'a> ImageRef<'a> {
    pub fn new(width: u32, height: u32, color: ColorFormat, pix: &'a [u8]) -> Self {
        Self { width, height, color, pix }
    }
}

enum ColorConvertError {
    Reduction,
    Alloc,
}

fn try_convert_color(
    src: ImageRef<'_>,
    dst: ColorFormat,
) -> Result<(std::borrow::Cow<'_, [u8]>, bool), ColorConvertError> {
    if src.color == dst {
        return Ok((std::borrow::Cow::Borrowed(src.pix), false));
    }
    let n = (src.width as usize)
        .checked_mul(src.height as usize)
        .ok_or(ColorConvertError::Alloc)?;
    match (src.color, dst) {
        (ColorFormat::Gray, ColorFormat::Rgb) | (ColorFormat::Gray, ColorFormat::Bgr) => {
            let mut out = crate::alloc::zeroed::<u8>(n * 3).map_err(|_| ColorConvertError::Alloc)?;
            for i in 0..n {
                let v = src.pix[i];
                out[i * 3] = v;
                out[i * 3 + 1] = v;
                out[i * 3 + 2] = v;
            }
            Ok((std::borrow::Cow::Owned(out), true))
        }
        (ColorFormat::Rgb, ColorFormat::Bgr) | (ColorFormat::Bgr, ColorFormat::Rgb) => {
            let mut out = crate::alloc::zeroed::<u8>(n * 3).map_err(|_| ColorConvertError::Alloc)?;
            for i in 0..n {
                out[i * 3] = src.pix[i * 3 + 2];
                out[i * 3 + 1] = src.pix[i * 3 + 1];
                out[i * 3 + 2] = src.pix[i * 3];
            }
            Ok((std::borrow::Cow::Owned(out), true))
        }
        _ => Err(ColorConvertError::Reduction),
    }
}

/// Color conversion. Returns `Err` for RGB/BGR -> GRAY (rejected) and for invalid inputs.
pub fn convert_color(src: ImageRef<'_>, dst: ColorFormat) -> Result<(std::borrow::Cow<'_, [u8]>, bool), &'static str> {
    try_convert_color(src, dst).map_err(|e| match e {
        ColorConvertError::Reduction => "color reduction not allowed",
        ColorConvertError::Alloc => "out of memory converting color",
    })
}

/// Preprocessing failure categories.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PreprocessError {
    /// RGB/BGR -> GRAY reduction is not allowed (`INPUT_MISMATCH`, field `color_format`).
    ColorReduction,
    /// Target canvas exceeds the engine tensor guard.
    CanvasTooLarge,
}

/// Target canvas after color fallback and task-specific resize/crop/letterbox.
pub struct Canvas {
    pub image: Image,
    pub geom: LetterboxGeom,
    pub converted: bool,
}

/// Color fallback + Profile resize/crop/letterbox to the target canvas (no tensor wrapping).
/// For letterbox tasks the color fallback is fused into the resize sampling, so no full-size
/// converted copy is allocated; classification keeps the explicit conversion path.
/// Element type of the NCHW input tensor written by preprocessing: `f32` for float32 models
/// and `half::f16` for float16 models. Preprocessing computes at float32 precision and converts
/// only when writing the final tensor element (`from_f32`).
pub trait TensorElem: Copy + Default + Send + Sync + 'static {
    const SIZE: usize = std::mem::size_of::<Self>();
    fn from_f32(v: f32) -> Self;
}

impl TensorElem for f32 {
    #[inline]
    fn from_f32(v: f32) -> Self {
        v
    }
}

impl TensorElem for half::f16 {
    #[inline]
    fn from_f32(v: f32) -> Self {
        half::f16::from_f32(v)
    }
}

pub fn preprocess_canvas(
    src: ImageRef<'_>,
    target_w: u32,
    target_h: u32,
    dst_color: ColorFormat,
    task: Task,
) -> Result<Canvas, PreprocessError> {
    // Color reduction is rejected before any canvas size check, matching the conversion-first
    // error precedence.
    if !color_fallback_allowed(src.color, dst_color) {
        return Err(PreprocessError::ColorReduction);
    }
    // Validate the profile canvas before allocating: a manifest may declare up to 65536x65536,
    // which would otherwise try to allocate tens of GiB for one tensor.
    let canvas_bytes = (target_w as u64)
        .checked_mul(target_h as u64)
        .and_then(|v| v.checked_mul(12))
        .ok_or(PreprocessError::CanvasTooLarge)?;
    if canvas_bytes > 512 * 1024 * 1024 {
        return Err(PreprocessError::CanvasTooLarge);
    }
    let changed = src.color != dst_color;
    if task == Task::Classification {
        let (converted, _) = try_convert_color(src, dst_color).map_err(|e| match e {
            ColorConvertError::Reduction => PreprocessError::ColorReduction,
            ColorConvertError::Alloc => PreprocessError::CanvasTooLarge,
        })?;
        let converted_ref = ImageRef::new(src.width, src.height, dst_color, &converted);
        let cc = try_resize_center_crop_with_offset(converted_ref, target_w, target_h)
            .map_err(|_| PreprocessError::CanvasTooLarge)?;
        let geom = LetterboxGeom { content_w: target_w, content_h: target_h, left: cc.crop_left, top: cc.crop_top };
        Ok(Canvas { image: cc.image, geom, converted: changed })
    } else {
        let (image, geom) = try_letterbox_with_color(src, target_w, target_h, dst_color).map_err(|e| match e {
            LetterboxError::ColorReduction => PreprocessError::ColorReduction,
            LetterboxError::Alloc => PreprocessError::CanvasTooLarge,
        })?;
        Ok(Canvas { image, geom, converted: changed })
    }
}

/// Geometry info produced by profile preprocessing.
pub struct Prepared {
    pub h: usize,
    pub w: usize,
    pub orig_w: u32,
    pub orig_h: u32,
    pub geom: LetterboxGeom,
}

/// 256-entry lookup table for `v as f32 / 255.0`; bit-identical to the division.
pub(crate) fn norm_lut() -> &'static [f32; 256] {
    static LUT: std::sync::OnceLock<[f32; 256]> = std::sync::OnceLock::new();
    LUT.get_or_init(|| {
        let mut lut = [0f32; 256];
        for (i, v) in lut.iter_mut().enumerate() {
            *v = i as f32 / 255.0;
        }
        lut
    })
}

/// OpenCV resize of `src` directly into the NCHW f32 planes at row-major offset `dst_off`,
/// normalizing each u8 sample through `norm_lut()`. Produces the same values as resizing to a
/// u8 canvas and then dividing every channel by 255.0. The color fallback from `src.color` to
/// `dst_color` is fused into the sampling: source pixels are read through the channel mapping,
/// so no full-size converted intermediate is allocated and the result is bit-identical.
fn resize_opencv_into_planes<T: TensorElem>(
    src: ImageRef<'_>,
    dst_w: u32,
    dst_h: u32,
    dst_color: ColorFormat,
    planes: &mut [T],
    dst_row_stride: usize,
    dst_off: usize,
) -> Result<(), ()> {
    let lut = norm_lut();
    let sch = src.color.channels();
    let dch = dst_color.channels();
    debug_assert_eq!(dch, 3);
    let map: [usize; 3] = [
        map_src_channel(src.color, dst_color, 0),
        map_src_channel(src.color, dst_color, 1),
        map_src_channel(src.color, dst_color, 2),
    ];
    let hw = planes.len() / 3;
    let (r_plane, rest) = planes.split_at_mut(hw);
    let (g_plane, b_plane) = rest.split_at_mut(hw);
    if dst_w == src.width && dst_h == src.height {
        for j in 0..dst_h as usize {
            let d = dst_off + j * dst_row_stride;
            let s = j * src.width as usize * sch;
            for i in 0..dst_w as usize {
                let si = s + i * sch;
                let di = d + i;
                r_plane[di] = T::from_f32(lut[src.pix[si + map[0]] as usize]);
                g_plane[di] = T::from_f32(lut[src.pix[si + map[1]] as usize]);
                b_plane[di] = T::from_f32(lut[src.pix[si + map[2]] as usize]);
            }
        }
        return Ok(());
    }
    with_opencv_samples(src.width as usize, src.height as usize, dst_w as usize, dst_h as usize, sch, |xs, ys| {
        if dch != 3 {
            for (j, yj) in ys.iter().enumerate() {
                let row = dst_off + j * dst_row_stride;
                for (i, s) in xs.iter().enumerate() {
                    let d = row + i;
                    let mut out = [0f32; 3];
                    for (c, o) in out.iter_mut().enumerate() {
                        let sc = map[c];
                        let p00 = src.pix[yj.i0 + s.i0 + sc] as f64;
                        let p10 = src.pix[yj.i0 + s.i1 + sc] as f64;
                        let p01 = src.pix[yj.i1 + s.i0 + sc] as f64;
                        let p11 = src.pix[yj.i1 + s.i1 + sc] as f64;
                        let top = p00 * s.omf + p10 * s.f;
                        let bot = p01 * s.omf + p11 * s.f;
                        let v = top * yj.omf + bot * yj.f;
                        *o = lut[clamp_u8(v) as usize];
                    }
                    r_plane[d] = T::from_f32(out[0]);
                    g_plane[d] = T::from_f32(out[1]);
                    b_plane[d] = T::from_f32(out[2]);
                }
            }
            return;
        }
        let [m0, m1, m2] = map;
        for (j, yj) in ys.iter().enumerate() {
            let row = dst_off + j * dst_row_stride;
            let yi0 = yj.i0;
            let yi1 = yj.i1;
            let yomf = yj.omf;
            let yf = yj.f;
            for (i, s) in xs.iter().enumerate() {
                let d = row + i;
                let si0 = s.i0;
                let si1 = s.i1;
                let sf = s.f;
                let somf = s.omf;
                let r0 = yi0 + si0;
                let r1 = yi0 + si1;
                let r2 = yi1 + si0;
                let r3 = yi1 + si1;
                let p00 = src.pix[r0 + m0] as f64;
                let p10 = src.pix[r1 + m0] as f64;
                let p01 = src.pix[r2 + m0] as f64;
                let p11 = src.pix[r3 + m0] as f64;
                let top = p00 * somf + p10 * sf;
                let bot = p01 * somf + p11 * sf;
                let v0 = top * yomf + bot * yf;
                let p00 = src.pix[r0 + m1] as f64;
                let p10 = src.pix[r1 + m1] as f64;
                let p01 = src.pix[r2 + m1] as f64;
                let p11 = src.pix[r3 + m1] as f64;
                let top = p00 * somf + p10 * sf;
                let bot = p01 * somf + p11 * sf;
                let v1 = top * yomf + bot * yf;
                let p00 = src.pix[r0 + m2] as f64;
                let p10 = src.pix[r1 + m2] as f64;
                let p01 = src.pix[r2 + m2] as f64;
                let p11 = src.pix[r3 + m2] as f64;
                let top = p00 * somf + p10 * sf;
                let bot = p01 * somf + p11 * sf;
                let v2 = top * yomf + bot * yf;
                r_plane[d] = T::from_f32(lut[clamp_u8(v0) as usize]);
                g_plane[d] = T::from_f32(lut[clamp_u8(v1) as usize]);
                b_plane[d] = T::from_f32(lut[clamp_u8(v2) as usize]);
            }
        }
    })
}

/// Letterbox directly into the NCHW f32 planes: resized content centered, fill 114 on the
/// padding border only. Same pixels as [`letterbox`] followed by `/255.0`; the color fallback
/// to `dst_color` is fused into the resize sampling.
fn letterbox_to_planes<T: TensorElem>(
    src: ImageRef<'_>,
    target_w: u32,
    target_h: u32,
    dst_color: ColorFormat,
    planes: &mut [T],
) -> Result<LetterboxGeom, ()> {
    let geom = letterbox_geom(src.width, src.height, target_w, target_h);
    let tw = target_w as usize;
    let th = target_h as usize;
    let hw = tw * th;
    let (r_plane, rest) = planes.split_at_mut(hw);
    let (g_plane, b_plane) = rest.split_at_mut(hw);
    let top = geom.top as usize;
    let left = geom.left as usize;
    let cw = geom.content_w as usize;
    let chh = geom.content_h as usize;
    let fill = T::from_f32(norm_lut()[114]);
    // Fill only the padding border; the content region is written directly by the resize.
    let top_end = top * tw;
    r_plane[..top_end].fill(fill);
    g_plane[..top_end].fill(fill);
    b_plane[..top_end].fill(fill);
    let bottom_start = (top + chh) * tw;
    r_plane[bottom_start..th * tw].fill(fill);
    g_plane[bottom_start..th * tw].fill(fill);
    b_plane[bottom_start..th * tw].fill(fill);
    let right_start = left + cw;
    for y in top..top + chh {
        let row = y * tw;
        r_plane[row..row + left].fill(fill);
        g_plane[row..row + left].fill(fill);
        b_plane[row..row + left].fill(fill);
        r_plane[row + right_start..row + tw].fill(fill);
        g_plane[row + right_start..row + tw].fill(fill);
        b_plane[row + right_start..row + tw].fill(fill);
    }
    resize_opencv_into_planes(
        src,
        geom.content_w,
        geom.content_h,
        dst_color,
        planes,
        tw,
        top * tw + left,
    )?;
    Ok(geom)
}

/// Classification Resize + CenterCrop directly into the NCHW f32 planes: the crop window is
/// sampled without materializing the full resized image, each sample is mapped to `dst_color`
/// through the color fallback, and normalized through `norm_lut()`. Out-of-range crop pixels
/// stay 0 (as in the zero-initialized u8 canvas).
fn resize_center_crop_to_planes<T: TensorElem>(
    src: ImageRef<'_>,
    target_w: u32,
    target_h: u32,
    dst_color: ColorFormat,
    planes: &mut [T],
) -> Result<LetterboxGeom, ()> {
    let lut = norm_lut();
    let hw = target_w as usize * target_h as usize;
    let (r_plane, rest) = planes.split_at_mut(hw);
    let (g_plane, b_plane) = rest.split_at_mut(hw);
    if target_w != target_h {
        write_resize_pil_crop_planes(
            src, target_w, target_h, 0, 0, target_w, target_h, dst_color, r_plane, g_plane, b_plane, lut,
        )?;
        return Ok(LetterboxGeom { content_w: target_w, content_h: target_h, left: 0, top: 0 });
    }
    let (rw, rh, left, top) = center_crop_plan(src, target_w, target_h);
    // The crop window always lies inside the resized bounds, so every output pixel is
    // overwritten below and the planes need no prior zero fill.
    write_resize_pil_crop_planes(
        src, rw, rh, left, top, target_w, target_h, dst_color, r_plane, g_plane, b_plane, lut,
    )?;
    Ok(LetterboxGeom { content_w: target_w, content_h: target_h, left, top })
}

/// Two-pass PIL bilinear resize producing only the crop window `[left, left + target_w)` ×
/// `[top, top + target_h)` of the `dst_w`×`dst_h` resized image, normalized directly into the
/// NCHW planes. The color fallback to `dst_color` is fused into the sampling (same channel
/// mapping as [`try_resize_pil_mapped`]); sample plans and arithmetic match
/// [`try_resize_pil_crop`]. Out-of-range crop pixels are left untouched (callers pre-fill them
/// with 0).
#[allow(clippy::too_many_arguments)]
fn write_resize_pil_crop_planes<T: TensorElem>(
    src: ImageRef<'_>,
    dst_w: u32,
    dst_h: u32,
    left: u32,
    top: u32,
    target_w: u32,
    target_h: u32,
    dst_color: ColorFormat,
    r_plane: &mut [T],
    g_plane: &mut [T],
    b_plane: &mut [T],
    lut: &[f32; 256],
) -> Result<(), ()> {
    let sch = src.color.channels();
    let dch = dst_color.channels();
    debug_assert_eq!(dch, 3);
    let map: [usize; 3] = [
        map_src_channel(src.color, dst_color, 0),
        map_src_channel(src.color, dst_color, 1),
        map_src_channel(src.color, dst_color, 2),
    ];
    // Clamp broadcast channels (Gray source: sch = 1) to the last valid source byte so the
    // horizontal/vertical tap loops never index past a row.
    let map: [usize; 3] = [map[0].min(sch - 1), map[1].min(sch - 1), map[2].min(sch - 1)];
    let tw = target_w as usize;
    let mut put = |di: usize, pix: &[u8], si: usize| {
        r_plane[di] = T::from_f32(lut[pix[si + map[0]] as usize]);
        g_plane[di] = T::from_f32(lut[pix[si + map[1]] as usize]);
        b_plane[di] = T::from_f32(lut[pix[si + map[2]] as usize]);
    };
    if dst_w == src.width && dst_h == src.height {
        for y in 0..target_h {
            let sy = top + y;
            if sy >= src.height {
                continue;
            }
            for x in 0..target_w {
                let sx = left + x;
                if sx >= src.width {
                    continue;
                }
                put((y * target_w + x) as usize, src.pix, ((sy * src.width + sx) as usize) * sch);
            }
        }
        return Ok(());
    }
    // Horizontal pass: only the crop columns are produced when the width changes, mapped to
    // `dst_color`.
    if dst_w != src.width {
        let plan = cached_pil_plan(src.width as usize, dst_w as usize, sch)?;
        let inter_bytes = tw
            .checked_mul(src.height as usize)
            .and_then(|v| v.checked_mul(dch))
            .ok_or(())?;
        let mut fill_inter = |inter: &mut [u8]| -> Result<(), ()> {
            let sw = src.width as usize;
            let dw = dst_w as usize;
            let crop_left = left as usize;
            let written = tw.min(dw.saturating_sub(crop_left));
            for y in 0..src.height as usize {
                let src_row = &src.pix[y * sw * sch..(y + 1) * sw * sch];
                let dst_row = &mut inter[y * tw * dch..(y + 1) * tw * dch];
                for i in 0..written {
                    let x = crop_left + i;
                    let mut sums = [1i64 << 21; 3];
                    for t in &plan.taps[plan.offsets[x]..plan.offsets[x + 1]] {
                        sums[0] += src_row[t.off + map[0]] as i64 * t.w as i64;
                        sums[1] += src_row[t.off + map[1]] as i64 * t.w as i64;
                        sums[2] += src_row[t.off + map[2]] as i64 * t.w as i64;
                    }
                    dst_row[i * dch] = clip8_fixed(sums[0]);
                    dst_row[i * dch + 1] = clip8_fixed(sums[1]);
                    dst_row[i * dch + 2] = clip8_fixed(sums[2]);
                }
                // Out-of-range crop columns keep the zero-filled intermediate semantics even when
                // the scratch buffer is reused.
                if written < tw {
                    dst_row[written * dch..].fill(0);
                }
            }
            pil_crop_vertical_planes(
                src, dst_h, left, top, target_w, target_h, &map, Some(inter), r_plane, g_plane, b_plane, lut,
            )
        };
        return with_pil_inter(inter_bytes, &mut fill_inter);
    }
    pil_crop_vertical_planes(src, dst_h, left, top, target_w, target_h, &map, None, r_plane, g_plane, b_plane, lut)
}

/// Stack-storable bytes in the inline horizontal intermediate for PIL crop preprocessing.
const PIL_INTER_INLINE: usize = 24 * 1024;
/// Maximum reusable heap capacity for the thread-local horizontal intermediate; larger
/// intermediates are allocated per call.
const PIL_INTER_HEAP_MAX: usize = 4 * 1024 * 1024;

struct PilInterScratch {
    inline: [u8; PIL_INTER_INLINE],
    heap: Vec<u8>,
}

impl Default for PilInterScratch {
    fn default() -> Self {
        Self { inline: [0; PIL_INTER_INLINE], heap: Vec::new() }
    }
}

thread_local! {
    /// Per-thread reusable horizontal intermediate for PIL crop preprocessing, avoiding a fresh
    /// zeroed allocation per image while staying bounded.
    static PIL_INTER_SCRATCH: RefCell<PilInterScratch> = RefCell::new(PilInterScratch::default());
}

/// Run `f` with a scratch buffer of `len` bytes for the horizontal intermediate. Newly grown
/// bytes are zeroed once; callers overwrite the columns they read. `f` must not call back into
/// this helper.
fn with_pil_inter<R>(
    len: usize,
    f: &mut impl FnMut(&mut [u8]) -> Result<R, ()>,
) -> Result<R, ()> {
    if len <= PIL_INTER_INLINE {
        let slot = PIL_INTER_SCRATCH.try_with(|cell| match cell.try_borrow_mut() {
            Ok(mut scratch) => Some(f(&mut scratch.inline[..len])),
            Err(_) => None,
        });
        if let Ok(Some(res)) = slot {
            return res;
        }
        let mut buf = crate::alloc::zeroed::<u8>(len).map_err(|_| ())?;
        return f(&mut buf);
    }
    if len > PIL_INTER_HEAP_MAX {
        let mut buf = crate::alloc::zeroed::<u8>(len).map_err(|_| ())?;
        return f(&mut buf);
    }
    // `Err(())` from the slot closure means the scratch could not be borrowed or grown, in which
    // case a one-off allocation still serves the request.
    let res = PIL_INTER_SCRATCH.try_with(|cell| {
        let Ok(mut scratch) = cell.try_borrow_mut() else {
            return Err(());
        };
        let heap = &mut scratch.heap;
        if heap.len() < len {
            crate::alloc::reserve_exact(heap, len - heap.len()).map_err(|_| ())?;
            heap.resize(len, 0);
        }
        f(&mut heap[..len])
    });
    match res {
        Ok(r) => r,
        Err(_) => {
            let mut buf = crate::alloc::zeroed::<u8>(len).map_err(|_| ())?;
            f(&mut buf)
        }
    }
}

/// Vertical pass (and height-unchanged crop copy) of [`write_resize_pil_crop_planes`]. `inter` is
/// the horizontal intermediate in `dst_color` with the crop columns, or `None` when the width is
/// unchanged and the source is sampled directly.
#[allow(clippy::too_many_arguments)]
fn pil_crop_vertical_planes<T: TensorElem>(
    src: ImageRef<'_>,
    dst_h: u32,
    left: u32,
    top: u32,
    target_w: u32,
    target_h: u32,
    map: &[usize; 3],
    inter: Option<&[u8]>,
    r_plane: &mut [T],
    g_plane: &mut [T],
    b_plane: &mut [T],
    lut: &[f32; 256],
) -> Result<(), ()> {
    let sch = src.color.channels();
    let dch = 3usize;
    let tw = target_w as usize;
    let inter_w = target_w;
    if dst_h != src.height {
        // The vertical pass reads the horizontal intermediate (already in `dst_color`) when the
        // width changed, otherwise the source directly (in `src.color`, mapped via `map`).
        let (cur_w, cur_pix, cur_ch): (u32, &[u8], usize) = match inter {
            Some(pix) => (inter_w, pix, dch),
            None => (src.width, src.pix, sch),
        };
        let cur_w = cur_w as usize;
        let row_stride = cur_w * cur_ch;
        let plan = cached_pil_plan(src.height as usize, dst_h as usize, row_stride)?;
        // Intermediate pixels are already in `dst_color` (channels 0,1,2); direct source
        // sampling uses the src-order channel map.
        let ch_map: [usize; 3] = if inter.is_some() { [0, 1, 2] } else { *map };
        // With a horizontal intermediate its columns are already the crop columns; otherwise the
        // source is full-width and the crop offset applies here.
        let x_base = if inter.is_some() { 0 } else { left as usize };
        for y in 0..target_h as usize {
            let sy = top as usize + y;
            if sy >= dst_h as usize {
                continue;
            }
            let di_row = y * tw;
            for i in 0..tw {
                let x = x_base + i;
                if x >= cur_w {
                    break;
                }
                let mut sums = [1i64 << 21; 3];
                for t in &plan.taps[plan.offsets[sy]..plan.offsets[sy + 1]] {
                    let p = t.off + x * cur_ch;
                    sums[0] += cur_pix[p + ch_map[0]] as i64 * t.w as i64;
                    sums[1] += cur_pix[p + ch_map[1]] as i64 * t.w as i64;
                    sums[2] += cur_pix[p + ch_map[2]] as i64 * t.w as i64;
                }
                let di = di_row + i;
                r_plane[di] = T::from_f32(lut[clip8_fixed(sums[0]) as usize]);
                g_plane[di] = T::from_f32(lut[clip8_fixed(sums[1]) as usize]);
                b_plane[di] = T::from_f32(lut[clip8_fixed(sums[2]) as usize]);
            }
        }
        return Ok(());
    }
    // Height unchanged: the horizontal intermediate is already in `dst_color` and has the crop
    // columns; copy the crop rows.
    let inter = inter.ok_or(())?;
    let row_stride = tw * dch;
    for y in 0..target_h {
        let sy = top + y;
        if sy >= src.height {
            continue;
        }
        let s = sy as usize * row_stride;
        let di_row = y as usize * tw;
        for i in 0..tw {
            let si = s + i * dch;
            let di = di_row + i;
            r_plane[di] = T::from_f32(lut[inter[si] as usize]);
            g_plane[di] = T::from_f32(lut[inter[si + 1] as usize]);
            b_plane[di] = T::from_f32(lut[inter[si + 2] as usize]);
        }
    }
    Ok(())
}

/// Full profile preprocessing into a caller-provided NCHW f32 buffer (1,3,H,W), which must
/// have exactly `3 * target_w * target_h` elements. Every element is overwritten, so the
/// buffer needs no prior initialization. Normalization and canvas writing are fused, avoiding
/// an intermediate u8 canvas and a separate division pass.
pub fn preprocess_for_profile_into<T: TensorElem>(
    src: ImageRef<'_>,
    target_w: u32,
    target_h: u32,
    dst_color: ColorFormat,
    task: Task,
    log_path: Option<(&str, usize)>,
    tensor: &mut [T],
) -> CResult<Prepared> {
    let orig_w = src.width;
    let orig_h = src.height;
    // The color fallback is fused into the resize sampling; only reduction is rejected first,
    // preserving the conversion-first error precedence.
    if !color_fallback_allowed(src.color, dst_color) {
        return Err(CErr::input_item(log_path.map(|x| x.1 as u32).unwrap_or(0), "color reduction not allowed"));
    }
    let canvas_bytes = (target_w as u64)
        .checked_mul(target_h as u64)
        .and_then(|v| v.checked_mul(3))
        .and_then(|v| v.checked_mul(T::SIZE as u64));
    if canvas_bytes.is_none_or(|b| b > 512 * 1024 * 1024) {
        return Err(CErr::new(crate::err::Code::UnsupportedInputSize, "profile input tensor exceeds 512 MiB"));
    }
    let hw = target_h as usize * target_w as usize;
    if tensor.len() != 3 * hw {
        return Err(CErr::new(
            crate::err::Code::EngineUnavailable,
            "profile input tensor buffer size mismatch",
        ));
    }
    let geom = if task == Task::Classification {
        resize_center_crop_to_planes(src, target_w, target_h, dst_color, tensor)
    } else {
        letterbox_to_planes(src, target_w, target_h, dst_color, tensor)
    }
    .map_err(|_| CErr::new(crate::err::Code::EngineUnavailable, "out of memory preprocessing input image"))?;
    Ok(Prepared {
        h: target_h as usize,
        w: target_w as usize,
        orig_w,
        orig_h,
        geom,
    })
}

#[cfg(test)]
mod letterbox_tests {
    use super::*;

    fn reference_letterbox(src: ImageRef<'_>, target_w: u32, target_h: u32) -> (Image, LetterboxGeom) {
        let geom = letterbox_geom(src.width, src.height, target_w, target_h);
        let resized = resize_opencv(src, geom.content_w, geom.content_h);
        let ch = src.color.channels();
        let mut out = Image::new(target_w, target_h, src.color);
        out.pix.fill(114);
        for y in 0..geom.content_h as usize {
            let dst_start = ((geom.top as usize + y) * target_w as usize + geom.left as usize) * ch;
            let src_start = y * geom.content_w as usize * ch;
            let len = geom.content_w as usize * ch;
            out.pix[dst_start..dst_start + len].copy_from_slice(&resized.pix[src_start..src_start + len]);
        }
        (out, geom)
    }

    #[test]
    fn letterbox_direct_matches_reference_bit_exact() {
        for (w, h, tw, th) in [(13, 7, 16, 16), (7, 13, 16, 16), (16, 16, 16, 16), (1, 1, 5, 3), (33, 21, 24, 24)] {
            let pix: Vec<u8> = (0..w * h * 3).map(|i| ((i * 37 + 11) % 256) as u8).collect();
            let src = ImageRef { width: w, height: h, color: ColorFormat::Rgb, pix: &pix };
            let (a, ga) = letterbox(src, tw, th);
            let (b, gb) = reference_letterbox(src, tw, th);
            assert_eq!(ga.content_w, gb.content_w);
            assert_eq!(ga.content_h, gb.content_h);
            assert_eq!(ga.left, gb.left);
            assert_eq!(ga.top, gb.top);
            assert_eq!(a.pix, b.pix, "mismatch for {w}x{h} -> {tw}x{th}");
        }
    }

    #[test]
    fn letterbox_color_fallback_matches_convert_then_letterbox_bit_exact() {
        let cases: [(ColorFormat, ColorFormat); 4] = [
            (ColorFormat::Rgb, ColorFormat::Bgr),
            (ColorFormat::Bgr, ColorFormat::Rgb),
            (ColorFormat::Gray, ColorFormat::Rgb),
            (ColorFormat::Gray, ColorFormat::Bgr),
        ];
        for (src_color, dst_color) in cases {
            for (w, h, tw, th) in [(13, 7, 16, 16), (7, 13, 16, 16), (16, 16, 16, 16), (1, 1, 5, 3), (33, 21, 24, 24)] {
                let n = (w * h) as usize * src_color.channels();
                let pix: Vec<u8> = (0..n).map(|i| ((i * 37 + 11) % 256) as u8).collect();
                let src = ImageRef { width: w, height: h, color: src_color, pix: &pix };
                let (converted, changed) = convert_color(src, dst_color).unwrap();
                assert!(changed);
                let converted_ref = ImageRef { width: w, height: h, color: dst_color, pix: &converted };
                let (expected, g_expected) = letterbox(converted_ref, tw, th);
                let (got, g_got) = letterbox_with_color(src, tw, th, dst_color).unwrap();
                assert_eq!(g_got.content_w, g_expected.content_w);
                assert_eq!(g_got.content_h, g_expected.content_h);
                assert_eq!(g_got.left, g_expected.left);
                assert_eq!(g_got.top, g_expected.top);
                assert_eq!(
                    got.pix, expected.pix,
                    "mismatch for {src_color:?}->{dst_color:?} {w}x{h} -> {tw}x{th}"
                );
            }
        }
    }

    #[test]
    fn letterbox_color_reduction_is_rejected() {
        for src_color in [ColorFormat::Rgb, ColorFormat::Bgr] {
            let pix = vec![1u8; 4 * 4 * 3];
            let src = ImageRef { width: 4, height: 4, color: src_color, pix: &pix };
            assert!(matches!(
                letterbox_with_color(src, 8, 8, ColorFormat::Gray),
                Err(PreprocessError::ColorReduction)
            ));
        }
    }
}

/// Full profile preprocessing: returns a freshly allocated NCHW f32 tensor (1,3,H,W).
pub fn preprocess_for_profile(
    src: ImageRef<'_>,
    target_w: u32,
    target_h: u32,
    dst_color: ColorFormat,
    task: Task,
    log_path: Option<(&str, usize)>,
) -> CResult<PreparedTensor> {
    let elems = (target_w as usize)
        .checked_mul(target_h as usize)
        .and_then(|v| v.checked_mul(3))
        .ok_or_else(|| CErr::new(crate::err::Code::UnsupportedInputSize, "profile input tensor exceeds 512 MiB"))?;
    let mut tensor: Vec<f32> = crate::alloc::zeroed(elems)
        .map_err(|_| CErr::new(crate::err::Code::EngineUnavailable, "out of memory allocating input tensor"))?;
    let prepared = preprocess_for_profile_into(src, target_w, target_h, dst_color, task, log_path, &mut tensor)?;
    Ok(PreparedTensor { tensor, prepared })
}

/// Tensor plus geometry returned by [`preprocess_for_profile`].
pub struct PreparedTensor {
    pub tensor: Vec<f32>,
    pub prepared: Prepared,
}

#[cfg(test)]
mod preprocess_into_tests {
    use super::*;

    #[test]
    fn fp16_buffer_matches_fp32_rounded_to_fp16() {
        let w = 13u32;
        let h = 7u32;
        let pix: Vec<u8> = (0..(w * h * 3) as usize).map(|i| (i * 53 % 251) as u8).collect();
        let img = ImageRef::new(w, h, ColorFormat::Rgb, &pix);
        for (task, tw, th) in [(Task::Detection, 16u32, 16u32), (Task::Classification, 8, 8)] {
            let mut f32_buf = vec![0f32; 3 * (tw * th) as usize];
            preprocess_for_profile_into(img, tw, th, ColorFormat::Bgr, task, None, &mut f32_buf).unwrap();
            let mut f16_buf = vec![half::f16::from_f32(0.0); 3 * (tw * th) as usize];
            preprocess_for_profile_into(img, tw, th, ColorFormat::Bgr, task, None, &mut f16_buf).unwrap();
            for (i, (&a, &b)) in f32_buf.iter().zip(&f16_buf).enumerate() {
                assert_eq!(b.to_bits(), half::f16::from_f32(a).to_bits(), "element {i} differs");
            }
        }
    }

    #[test]
    fn into_buffer_matches_allocating_entry_bitwise() {
        let w = 6u32;
        let h = 4u32;
        let pix: Vec<u8> = (0..(w * h * 3) as usize).map(|i| (i * 37 % 251) as u8).collect();
        let img = ImageRef::new(w, h, ColorFormat::Rgb, &pix);
        for (task, tw, th) in [(Task::Detection, 16u32, 16u32), (Task::Classification, 8, 8)] {
            let alloc = preprocess_for_profile(img, tw, th, ColorFormat::Bgr, task, None).unwrap();
            let mut buf = vec![f32::NAN; 3 * (tw * th) as usize];
            let prep =
                preprocess_for_profile_into(img, tw, th, ColorFormat::Bgr, task, None, &mut buf).unwrap();
            assert_eq!(buf.len(), alloc.tensor.len());
            assert_eq!(
                buf.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                alloc.tensor.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!((prep.w, prep.h, prep.orig_w, prep.orig_h), (tw as usize, th as usize, w, h));
        }
    }
}
