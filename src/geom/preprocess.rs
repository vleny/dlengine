//! Profile preprocessing: color fallback, resize/crop/letterbox and NCHW tensor filling.

use crate::err::{CErr, CResult};
use crate::manifest::{ColorFormat, Task};
use super::color::{ColorConvertError, color_fallback_allowed, map_src_channel, try_convert_color};
use super::image::{Image, ImageRef, LetterboxGeom, letterbox_geom};
use super::opencv::{LetterboxError, clamp_u8, try_letterbox_with_color, with_opencv_samples};
use super::pil::{cached_pil_plan, center_crop_plan, clip8_fixed, try_resize_center_crop_with_offset};
use std::cell::RefCell;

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
/// padding border only. Same pixels as `letterbox` followed by `/255.0`; the color fallback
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
/// mapping as `super::pil::try_resize_pil_mapped`); sample plans and arithmetic match
/// `super::pil::try_resize_pil_crop`. Out-of-range crop pixels are left untouched (callers pre-fill them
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
