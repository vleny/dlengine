//! OpenCV-style bilinear resize and letterbox on 8-bit images.

use crate::manifest::ColorFormat;
use super::color::{color_fallback_allowed, map_src_channel};
use super::image::{LetterboxGeom, Image, ImageRef, letterbox_geom};
use super::preprocess::PreprocessError;
use std::cell::RefCell;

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

pub(super) struct AxisSample {
    pub(super) i0: usize,
    pub(super) i1: usize,
    pub(super) f: f64,
    pub(super) omf: f64,
}

#[derive(Default)]
pub(super) struct SampleScratch {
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
pub(super) fn with_opencv_samples<R>(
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

pub(super) fn clamp_u8(v: f64) -> u8 {
    if v <= 0.0 {
        0
    } else if v >= 255.0 {
        255
    } else {
        round_half_away_pos(v) as u8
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

pub(super) enum LetterboxError {
    ColorReduction,
    Alloc,
}

pub(super) fn try_letterbox_with_color(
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

#[cfg(test)]
mod letterbox_tests {
    use super::*;
    use crate::geom::color::convert_color;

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
