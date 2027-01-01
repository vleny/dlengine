//! PIL-style bilinear resize (torchvision T.Resize BILINEAR) and classification
//! Resize + CenterCrop.

use crate::manifest::ColorFormat;
use super::color::map_src_channel;
use super::image::{Image, ImageRef, round_half_even};
use std::cell::RefCell;
use std::sync::Arc;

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

pub(super) fn clip8_fixed(v: i64) -> u8 {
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
pub(super) fn try_resize_pil_mapped(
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
pub(super) fn try_resize_pil_crop(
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
