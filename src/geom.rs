//! Shared geometry, RLE and preprocessing primitives (inference-protocol / profile semantics).

use crate::err::{CErr, CResult};
use crate::manifest::{ColorFormat, Task};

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

/// Column-major mask RLE decode returning row-major 0/1 mask.
pub fn rle_decode(width: usize, height: usize, data: &[u8]) -> Result<Vec<u8>, &'static str> {
    if width == 0 || height == 0 {
        return Err("invalid dims");
    }
    let total = (width as u64).checked_mul(height as u64).ok_or("overflow")?;
    if total > 134_217_728 {
        return Err("too large");
    }
    if data.is_empty() {
        return Err("empty");
    }
    let mut sum: u64 = 0;
    let mut pos = 0usize;
    let mut run_index = 0usize;
    while pos < data.len() {
        let (value, n) = read_varint(&data[pos..])?;
        pos += n;
        if run_index > 0 && value == 0 {
            return Err("zero run");
        }
        if value > total - sum {
            return Err("length mismatch");
        }
        sum += value;
        run_index += 1;
    }
    if sum != total {
        return Err("length mismatch");
    }
    let mut mask = vec![0u8; total as usize];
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

fn read_varint(data: &[u8]) -> Result<(u64, usize), &'static str> {
    if data.is_empty() {
        return Err("truncated");
    }
    if data[0] < 0x80 {
        return Ok((data[0] as u64, 1));
    }
    let mut value = 0u64;
    let mut shift = 0u32;
    let mut i = 0usize;
    loop {
        if i >= data.len() {
            return Err("truncated");
        }
        let b = data[i];
        i += 1;
        if i > 10 || (i == 10 && b > 1) {
            return Err("overflow");
        }
        value |= ((b & 0x7f) as u64) << shift;
        if b & 0x80 == 0 {
            if i > 1 && b == 0 {
                return Err("overlong");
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

/// Exact polygon IoU between two quads (orientation-insensitive), union <= 0 -> 0.
pub fn quad_iou(a: &Quad, b: &Quad) -> f64 {
    let (amin_x, amin_y, amax_x, amax_y) = quad_bounds(a);
    let (bmin_x, bmin_y, bmax_x, bmax_y) = quad_bounds(b);
    if amax_x < bmin_x || bmax_x < amin_x || amax_y < bmin_y || bmax_y < amin_y {
        return 0.0;
    }
    let pa: Vec<(f64, f64)> = a.to_vec();
    let pb: Vec<(f64, f64)> = b.to_vec();
    let area_a = polygon_signed_area(&pa).abs();
    let signed_b = polygon_signed_area(&pb);
    let area_b = signed_b.abs();
    let inter = convex_intersection_area(&pa, &pb, signed_b >= 0.0).abs();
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

fn convex_intersection_area(subject: &[(f64, f64)], clip: &[(f64, f64)], clip_positive: bool) -> f64 {
    let n = clip.len();
    let mut cur: Vec<(f64, f64)> = subject.to_vec();
    let mut next: Vec<(f64, f64)> = Vec::new();
    for i in 0..n {
        if cur.is_empty() {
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
        next.clear();
        let mut prev = cur[cur.len() - 1];
        let mut prev_in = ex * (prev.1 - ay) - ey * (prev.0 - ax) >= 0.0;
        for &p in &cur {
            let p_in = ex * (p.1 - ay) - ey * (p.0 - ax) >= 0.0;
            if p_in {
                if !prev_in {
                    if let Some(pt) = line_intersection(prev, p, a, b) {
                        next.push(pt);
                    }
                }
                next.push(p);
            } else if prev_in {
                if let Some(pt) = line_intersection(prev, p, a, b) {
                    next.push(pt);
                }
            }
            prev = p;
            prev_in = p_in;
        }
        std::mem::swap(&mut cur, &mut next);
    }
    polygon_signed_area(&cur).abs()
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
    pub fn new(width: u32, height: u32, color: ColorFormat) -> Self {
        let n = width as usize * height as usize * color.channels();
        Self { width, height, color, pix: vec![0u8; n] }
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
pub fn resize_opencv(src: ImageRef<'_>, dst_w: u32, dst_h: u32) -> Image {
    if dst_w == src.width && dst_h == src.height {
        return Image { width: src.width, height: src.height, color: src.color, pix: src.pix.to_vec() };
    }
    let ch = src.color.channels();
    let mut out = Image::new(dst_w, dst_h, src.color);
    let xs = opencv_samples(src.width as usize, dst_w as usize, ch);
    let ys = opencv_samples(src.height as usize, dst_h as usize, src.width as usize * ch);
    for j in 0..dst_h as usize {
        let yj = &ys[j];
        for i in 0..dst_w as usize {
            let s = &xs[i];
            for c in 0..ch {
                let p00 = src.pix[yj.i0 + s.i0 + c] as f64;
                let p10 = src.pix[yj.i0 + s.i1 + c] as f64;
                let p01 = src.pix[yj.i1 + s.i0 + c] as f64;
                let p11 = src.pix[yj.i1 + s.i1 + c] as f64;
                let top = p00 * s.omf + p10 * s.f;
                let bot = p01 * s.omf + p11 * s.f;
                let v = top * yj.omf + bot * yj.f;
                out.pix[(j * dst_w as usize + i) * ch + c] = clamp_u8(v);
            }
        }
    }
    out
}

struct AxisSample {
    i0: usize,
    i1: usize,
    f: f64,
    omf: f64,
}

fn opencv_samples(src_len: usize, dst_len: usize, stride: usize) -> Vec<AxisSample> {
    let sl = src_len as f64;
    let dl = dst_len as f64;
    (0..dst_len)
        .map(|i| {
            let u = ((i as f64 + 0.5) * sl / dl - 0.5).clamp(0.0, sl - 1.0);
            let i0 = u.floor() as usize;
            let i1 = (i0 + 1).min(src_len - 1);
            let f = u - i0 as f64;
            AxisSample { i0: i0 * stride, i1: i1 * stride, f, omf: 1.0 - f }
        })
        .collect()
}

fn clamp_u8(v: f64) -> u8 {
    if v <= 0.0 {
        0
    } else if v >= 255.0 {
        255
    } else {
        v.round() as u8
    }
}

/// Letterbox to target canvas: resized content centered, fill 114.
pub fn letterbox(src: ImageRef<'_>, target_w: u32, target_h: u32) -> (Image, LetterboxGeom) {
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

// ---------- PIL-style bilinear resize (torchvision T.Resize BILINEAR) ----------

struct PilTap {
    off: usize,
    w: i32,
}

struct PilPlan {
    taps: Vec<PilTap>,
    offsets: Vec<usize>,
}

fn pil_plan(in_size: usize, out_size: usize, stride: usize) -> PilPlan {
    let scale = in_size as f64 / out_size as f64;
    let filter_scale = scale.max(1.0);
    let support = filter_scale;
    let mut offsets = vec![0usize; out_size + 1];
    let mut taps = Vec::with_capacity(out_size * 2 + 16);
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
    PilPlan { taps, offsets }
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
pub fn resize_pil(src: ImageRef<'_>, dst_w: u32, dst_h: u32) -> Image {
    if dst_w == src.width && dst_h == src.height {
        return Image { width: src.width, height: src.height, color: src.color, pix: src.pix.to_vec() };
    }
    let ch = src.color.channels();
    let mut cur = Image { width: src.width, height: src.height, color: src.color, pix: src.pix.to_vec() };
    if dst_w != src.width {
        let plan = pil_plan(src.width as usize, dst_w as usize, ch);
        let mut inter = Image::new(dst_w, src.height, src.color);
        let sw = src.width as usize;
        let dw = dst_w as usize;
        for y in 0..src.height as usize {
            let src_row = &src.pix[y * sw * ch..(y + 1) * sw * ch];
            let dst_row = &mut inter.pix[y * dw * ch..(y + 1) * dw * ch];
            for x in 0..dw {
                let mut sums = [1i64 << 21; 3];
                for t in &plan.taps[plan.offsets[x]..plan.offsets[x + 1]] {
                    for c in 0..ch {
                        sums[c] += src_row[t.off + c] as i64 * t.w as i64;
                    }
                }
                for c in 0..ch {
                    dst_row[x * ch + c] = clip8_fixed(sums[c]);
                }
            }
        }
        cur = inter;
    }
    if dst_h != src.height {
        let w = cur.width as usize;
        let row_stride = w * ch;
        let plan = pil_plan(cur.height as usize, dst_h as usize, row_stride);
        let mut out = Image::new(cur.width, dst_h, src.color);
        for y in 0..dst_h as usize {
            let dst_row = &mut out.pix[y * row_stride..(y + 1) * row_stride];
            for x in 0..w {
                let mut sums = [1i64 << 21; 3];
                for t in &plan.taps[plan.offsets[y]..plan.offsets[y + 1]] {
                    let p = t.off + x * ch;
                    for c in 0..ch {
                        sums[c] += cur.pix[p + c] as i64 * t.w as i64;
                    }
                }
                for c in 0..ch {
                    dst_row[x * ch + c] = clip8_fixed(sums[c]);
                }
            }
        }
        cur = out;
    }
    cur
}

/// Classification Resize + CenterCrop.
pub fn resize_center_crop(src: ImageRef<'_>, target_w: u32, target_h: u32) -> Image {
    if target_w != target_h {
        return resize_pil(src, target_w, target_h);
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
    let resized = resize_pil(src, rw, rh);
    let left = round_half_even((rw - s) as f64 / 2.0) as u32;
    let top = round_half_even((rh - s) as f64 / 2.0) as u32;
    let ch = src.color.channels();
    let mut out = Image::new(target_w, target_h, src.color);
    for y in 0..target_h {
        let sy = top + y;
        if sy >= resized.height {
            continue;
        }
        for x in 0..target_w {
            let sx = left + x;
            if sx >= resized.width {
                continue;
            }
            let di = ((y * target_w + x) as usize) * ch;
            let si = ((sy * resized.width + sx) as usize) * ch;
            out.pix[di..di + ch].copy_from_slice(&resized.pix[si..si + ch]);
        }
    }
    out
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

/// Color conversion. Returns `Err` for RGB/BGR -> GRAY (rejected) and for invalid inputs.
pub fn convert_color(src: ImageRef<'_>, dst: ColorFormat) -> Result<(std::borrow::Cow<'_, [u8]>, bool), &'static str> {
    if src.color == dst {
        return Ok((std::borrow::Cow::Borrowed(src.pix), false));
    }
    let n = src.width as usize * src.height as usize;
    match (src.color, dst) {
        (ColorFormat::Gray, ColorFormat::Rgb) | (ColorFormat::Gray, ColorFormat::Bgr) => {
            let mut out = vec![0u8; n * 3];
            for i in 0..n {
                let v = src.pix[i];
                out[i * 3] = v;
                out[i * 3 + 1] = v;
                out[i * 3 + 2] = v;
            }
            Ok((std::borrow::Cow::Owned(out), true))
        }
        (ColorFormat::Rgb, ColorFormat::Bgr) | (ColorFormat::Bgr, ColorFormat::Rgb) => {
            let mut out = vec![0u8; n * 3];
            for i in 0..n {
                out[i * 3] = src.pix[i * 3 + 2];
                out[i * 3 + 1] = src.pix[i * 3 + 1];
                out[i * 3 + 2] = src.pix[i * 3];
            }
            Ok((std::borrow::Cow::Owned(out), true))
        }
        _ => Err("color reduction not allowed"),
    }
}

/// Full profile preprocessing: returns NCHW f32 tensor data (1,3,H,W), plus geometry info.
pub struct Prepared {
    pub tensor: Vec<f32>,
    pub h: usize,
    pub w: usize,
    pub orig_w: u32,
    pub orig_h: u32,
    pub geom: LetterboxGeom,
}

pub fn preprocess_for_profile(
    src: ImageRef<'_>,
    target_w: u32,
    target_h: u32,
    dst_color: ColorFormat,
    task: Task,
    log_path: Option<(&str, usize)>,
) -> CResult<Prepared> {
    let (converted, changed) = convert_color(src, dst_color).map_err(|e| {
        CErr::input_item(log_path.map(|x| x.1 as u32).unwrap_or(0), e)
    })?;
    if changed {
        if let Some((rid, idx)) = log_path {
            eprintln!(
                "dlengine: color fallback {} -> {} request_id={:?} item_index={}",
                src.color.as_str(),
                dst_color.as_str(),
                rid,
                idx
            );
        }
    }
    let orig_w = src.width;
    let orig_h = src.height;
    // Validate the profile canvas before allocating: a manifest may declare up to 65536x65536,
    // which would otherwise try to allocate tens of GiB for one tensor.
    let canvas_bytes = (target_w as u64)
        .checked_mul(target_h as u64)
        .and_then(|v| v.checked_mul(12))
        .ok_or_else(|| CErr::new(crate::err::Code::EngineUnavailable, "profile input tensor size overflow"))?;
    if canvas_bytes > 512 * 1024 * 1024 {
        return Err(CErr::new(crate::err::Code::EngineUnavailable, "profile input tensor exceeds 512 MiB"));
    }
    let converted = ImageRef::new(orig_w, orig_h, dst_color, &converted);
    let (canvas, geom) = if task == Task::Classification {
        let img = resize_center_crop(converted, target_w, target_h);
        (img, LetterboxGeom { content_w: target_w, content_h: target_h, left: 0, top: 0 })
    } else {
        letterbox(converted, target_w, target_h)
    };
    // Convert to NCHW f32 normalized /255. Canvas is always 3-channel at this point.
    let hw = target_h as usize * target_w as usize;
    let mut tensor = vec![0f32; 3 * hw];
    debug_assert_eq!(canvas.pix.len(), hw * 3);
    for i in 0..hw {
        let r = canvas.pix[i * 3];
        let g = canvas.pix[i * 3 + 1];
        let b = canvas.pix[i * 3 + 2];
        tensor[i] = r as f32 / 255.0;
        tensor[hw + i] = g as f32 / 255.0;
        tensor[2 * hw + i] = b as f32 / 255.0;
    }
    Ok(Prepared {
        tensor,
        h: target_h as usize,
        w: target_w as usize,
        orig_w,
        orig_h,
        geom,
    })
}
