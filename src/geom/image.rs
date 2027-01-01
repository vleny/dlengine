//! Image buffers, borrowed pixel views and letterbox geometry.

use crate::manifest::ColorFormat;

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

    pub(super) fn try_new(width: u32, height: u32, color: ColorFormat) -> Result<Self, ()> {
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
