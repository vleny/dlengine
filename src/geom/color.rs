//! Color fallback mapping and format conversion.

use crate::manifest::ColorFormat;
use super::image::ImageRef;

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

pub(super) enum ColorConvertError {
    Reduction,
    Alloc,
}

pub(super) fn try_convert_color(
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
