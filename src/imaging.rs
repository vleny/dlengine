//! Encoded image detection, validation and 8-bit pixel decoding (inference-protocol §3.2).

use crate::manifest::ColorFormat;
use std::io::Cursor;
use tiff::tags::Tag;
use tiff::TiffError;

/// Maximum decoded image dimension per axis (matches the protocol frame limit).
pub const MAX_DECODED_DIM: u32 = 65_536;
/// Maximum decoded pixel bytes (8-bit, compact) per image (matches the item payload limit).
pub const MAX_DECODED_BYTES: u64 = 134_217_728;
/// Loose upper bound for a decoder's internal frame buffer before the final alpha/color
/// conversion strips it down to the protocol pixel payload.
const MAX_DECODER_BUFFER_BYTES: u64 = 512 * 1024 * 1024;

const JP2_SIGNATURE: &[u8] = &[0x00, 0x00, 0x00, 0x0C, 0x6A, 0x50, 0x20, 0x20, 0x0D, 0x0A, 0x87, 0x0A];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImgFormat {
    Jpeg,
    Png,
    Webp,
    Bmp,
    Tiff,
    Jpeg2000,
}

impl ImgFormat {
    pub fn as_str(self) -> &'static str {
        match self {
            ImgFormat::Jpeg => "jpeg",
            ImgFormat::Png => "png",
            ImgFormat::Webp => "webp",
            ImgFormat::Bmp => "bmp",
            ImgFormat::Tiff => "tiff",
            ImgFormat::Jpeg2000 => "jpeg2000",
        }
    }

    pub fn parse(s: &str) -> Option<ImgFormat> {
        match s {
            "jpeg" => Some(ImgFormat::Jpeg),
            "png" => Some(ImgFormat::Png),
            "webp" => Some(ImgFormat::Webp),
            "bmp" => Some(ImgFormat::Bmp),
            "tiff" => Some(ImgFormat::Tiff),
            "jpeg2000" => Some(ImgFormat::Jpeg2000),
            _ => None,
        }
    }
}

pub fn detect_format(data: &[u8]) -> Option<ImgFormat> {
    const JPEG: &[u8] = &[0xFF, 0xD8, 0xFF];
    const PNG: &[u8] = &[0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A];
    if data.starts_with(JPEG) {
        return Some(ImgFormat::Jpeg);
    }
    if data.starts_with(PNG) {
        return Some(ImgFormat::Png);
    }
    if data.len() >= 12 && &data[0..4] == b"RIFF" && &data[8..12] == b"WEBP" {
        return Some(ImgFormat::Webp);
    }
    if data.len() >= 2 && data[0] == b'B' && data[1] == b'M' {
        return Some(ImgFormat::Bmp);
    }
    if data.len() >= 4
        && matches!(
            [data[0], data[1], data[2], data[3]],
            [b'I', b'I', 0x2A, 0x00] | [b'M', b'M', 0x00, 0x2A] | [b'I', b'I', 0x2B, 0x00] | [b'M', b'M', 0x00, 0x2B]
        )
    {
        return Some(ImgFormat::Tiff);
    }
    if data.starts_with(JP2_SIGNATURE) {
        return Some(ImgFormat::Jpeg2000);
    }
    None
}

#[derive(Debug)]
pub struct DecodedImage {
    pub width: u32,
    pub height: u32,
    pub color: ColorFormat,
    pub pixels: Vec<u8>,
    /// Decode-budget reservation held for as long as the pixel buffer lives.
    pub(crate) permit: crate::alloc::BudgetPermit,
}

/// Metadata-only image description returned by `decode_info` and `validate_export_image`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageInfo {
    pub format: ImgFormat,
    pub width: u32,
    pub height: u32,
    pub color_format: ColorFormat,
    pub bit_depth: u8,
}

/// Errors from the image layer carry a code and field path, mapped to the wire error later.
#[derive(Debug, Clone)]
pub enum ImgError {
    Unrecognized(String),
    FormatMismatch(String),
    DecodeFailed(String),
    Unsupported(String),
    FormatInvalid(String),
    /// Decoded pixel buffer would exceed the protocol payload limit.
    TooLarge(String),
}

impl ImgError {
    pub fn code(&self) -> &'static str {
        match self {
            ImgError::Unrecognized(_) => "IMAGE_UNRECOGNIZED",
            ImgError::FormatMismatch(_) => "IMAGE_FORMAT_MISMATCH",
            ImgError::DecodeFailed(_) => "IMAGE_DECODE_FAILED",
            ImgError::Unsupported(_) => "IMAGE_UNSUPPORTED",
            ImgError::FormatInvalid(_) => "IMAGE_FORMAT_INVALID",
            ImgError::TooLarge(_) => "PAYLOAD_TOO_LARGE",
        }
    }
    pub fn field_path(&self) -> &'static str {
        match self {
            ImgError::FormatMismatch(_) => "format",
            ImgError::FormatInvalid(_) => "file",
            _ => "data",
        }
    }
    pub fn message(&self) -> &str {
        match self {
            ImgError::Unrecognized(s)
            | ImgError::FormatMismatch(s)
            | ImgError::DecodeFailed(s)
            | ImgError::Unsupported(s)
            | ImgError::FormatInvalid(s)
            | ImgError::TooLarge(s) => s,
        }
    }
}

fn unsupported(msg: &str) -> ImgError {
    ImgError::Unsupported(msg.to_string())
}

fn decode_failed(msg: &str) -> ImgError {
    ImgError::DecodeFailed(msg.to_string())
}

fn format_invalid(msg: String) -> ImgError {
    ImgError::FormatInvalid(msg)
}

fn expected_len(width: u32, height: u32, channels: usize) -> Result<usize, ImgError> {
    let pixels = (width as u64)
        .checked_mul(height as u64)
        .ok_or_else(|| ImgError::TooLarge("decoded image size overflow".into()))?;
    let bytes = pixels
        .checked_mul(channels as u64)
        .ok_or_else(|| ImgError::TooLarge("decoded image size overflow".into()))?;
    usize::try_from(bytes).map_err(|_| ImgError::TooLarge("decoded image size overflow".into()))
}

/// Validate dimensions and decoder/payload buffer sizes before allocating.
fn check_alloc(width: u32, height: u32, buffer_channels: usize, pixel_channels: usize) -> Result<(), ImgError> {
    if width == 0 || height == 0 || width > MAX_DECODED_DIM || height > MAX_DECODED_DIM {
        return Err(ImgError::DecodeFailed("decoded image dimensions out of range".into()));
    }
    let pixels = (width as u64)
        .checked_mul(height as u64)
        .ok_or_else(|| ImgError::TooLarge("decoded image size overflow".into()))?;
    let buffer_bytes = pixels
        .checked_mul(buffer_channels as u64)
        .ok_or_else(|| ImgError::TooLarge("decoded image size overflow".into()))?;
    if buffer_bytes > MAX_DECODER_BUFFER_BYTES {
        return Err(ImgError::TooLarge("decoded image exceeds decoder memory limit".into()));
    }
    let pixel_bytes = pixels
        .checked_mul(pixel_channels as u64)
        .ok_or_else(|| ImgError::TooLarge("decoded image size overflow".into()))?;
    if pixel_bytes > MAX_DECODED_BYTES {
        return Err(ImgError::TooLarge("decoded image exceeds 128 MB".into()));
    }
    Ok(())
}

fn check_declared(actual: ImgFormat, declared: Option<ImgFormat>) -> Result<(), ImgError> {
    if let Some(d) = declared {
        if d != actual {
            return Err(ImgError::FormatMismatch(format!(
                "declared format {} does not match actual {}",
                d.as_str(),
                actual.as_str()
            )));
        }
    }
    Ok(())
}

/// Reserve `bytes` from the process-wide decode budget, rejecting when it is exhausted.
fn decode_permit(bytes: usize) -> Result<crate::alloc::BudgetPermit, ImgError> {
    crate::alloc::decode_budget()
        .try_acquire(bytes)
        .ok_or_else(|| ImgError::TooLarge("decode memory budget exhausted".into()))
}

fn alloc_zeroed(bytes: usize) -> Result<Vec<u8>, ImgError> {
    crate::alloc::zeroed_bytes(bytes).ok_or_else(|| ImgError::TooLarge("out of memory allocating image buffer".into()))
}

/// Allocate a zero-filled image buffer while holding a decode-budget reservation for it.
fn budgeted_zeroed(bytes: usize) -> Result<(Vec<u8>, crate::alloc::BudgetPermit), ImgError> {
    let permit = decode_permit(bytes)?;
    let buf = alloc_zeroed(bytes)?;
    Ok((buf, permit))
}

fn budgeted_image(
    width: u32,
    height: u32,
    color: ColorFormat,
    pixels: Vec<u8>,
    permit: crate::alloc::BudgetPermit,
) -> DecodedImage {
    DecodedImage { width, height, color, pixels, permit }
}

/// Decode an encoded image for inference: 8-bit per channel, no orientation applied, alpha dropped.
/// `declared`: optional format name ("jpeg", "png", ...). If present it must match the actual format.
pub fn decode_encoded(data: &[u8], declared: Option<ImgFormat>) -> Result<DecodedImage, ImgError> {
    let actual = detect_format(data).ok_or_else(|| ImgError::Unrecognized("unrecognized image format".into()))?;
    check_declared(actual, declared)?;
    match actual {
        ImgFormat::Jpeg => decode_jpeg(data),
        ImgFormat::Png => decode_png(data),
        ImgFormat::Webp => decode_webp(data),
        ImgFormat::Bmp => decode_bmp(data),
        ImgFormat::Tiff => decode_tiff(data),
        ImgFormat::Jpeg2000 => decode_jp2(data),
    }
}

/// Inspect an encoded image for inference without decoding pixels (metadata only).
pub fn decode_info(data: &[u8], declared: Option<ImgFormat>) -> Result<ImageInfo, ImgError> {
    let actual = detect_format(data).ok_or_else(|| ImgError::Unrecognized("unrecognized image format".into()))?;
    check_declared(actual, declared)?;
    match actual {
        ImgFormat::Jpeg => jpeg_info(data),
        ImgFormat::Png => png_info(data),
        ImgFormat::Webp => webp_info(data),
        ImgFormat::Bmp => bmp_info(data),
        ImgFormat::Tiff => tiff_info(data),
        ImgFormat::Jpeg2000 => jp2_info(data),
    }
}

/// Validate an image against the strict annotation export rules (annotation-export §3.2).
/// `ext` is the lowercase file extension without the dot.
pub fn validate_export_image(data: &[u8], ext: &str) -> Result<ImageInfo, ImgError> {
    let actual = detect_format(data).ok_or_else(|| ImgError::Unrecognized("unrecognized image format".into()))?;
    let expected = match ext {
        "png" => ImgFormat::Png,
        "jpg" | "jpeg" => ImgFormat::Jpeg,
        "webp" => ImgFormat::Webp,
        "bmp" => ImgFormat::Bmp,
        "tif" | "tiff" => ImgFormat::Tiff,
        "jp2" => ImgFormat::Jpeg2000,
        _ => return Err(format_invalid(format!("invalid image extension `{ext}`"))),
    };
    if actual != expected {
        return Err(format_invalid(format!(
            "extension .{ext} does not match content format {}",
            actual.as_str()
        )));
    }
    match actual {
        ImgFormat::Jpeg => validate_jpeg_export(data),
        ImgFormat::Png => validate_png_export(data),
        ImgFormat::Webp => validate_webp_export(data),
        ImgFormat::Bmp => validate_bmp_export(data),
        ImgFormat::Tiff => validate_tiff_export(data),
        ImgFormat::Jpeg2000 => validate_jp2_export(data),
    }
}

/// Read the EXIF / TIFF Orientation tag value (1..=8); absent tag means 1.
pub fn read_orientation(data: &[u8]) -> Result<u8, ImgError> {
    let format = detect_format(data).ok_or_else(|| ImgError::Unrecognized("unrecognized image format".into()))?;
    let raw = match format {
        ImgFormat::Jpeg => jpeg_exif_orientation(data)?,
        ImgFormat::Png => png_exif_orientation(data)?,
        ImgFormat::Webp => webp_exif_orientation(data)?,
        ImgFormat::Tiff => parse_tiff_orientation(data)?,
        ImgFormat::Bmp | ImgFormat::Jpeg2000 => None,
    };
    let value = raw.unwrap_or(1);
    if (1..=8).contains(&value) {
        Ok(value as u8)
    } else {
        Err(unsupported("orientation tag value out of range"))
    }
}

/// Apply an EXIF / TIFF Orientation transform to raw pixels, returning the viewer-oriented image.
pub fn apply_orientation(
    width: u32,
    height: u32,
    color: ColorFormat,
    pixels: &[u8],
    orientation: u8,
) -> Result<DecodedImage, ImgError> {
    if !(1..=8).contains(&orientation) {
        return Err(unsupported("orientation must be in 1..=8"));
    }
    let channels = color.channels();
    let expected = expected_len(width, height, channels)?;
    if pixels.len() != expected {
        return Err(decode_failed("pixel buffer length does not match dimensions"));
    }
    let swap = orientation >= 5;
    let (dst_w, dst_h) = if swap { (height, width) } else { (width, height) };
    check_alloc(dst_w, dst_h, channels, channels)?;
    let out_len = expected_len(dst_w, dst_h, channels)?;
    let (mut out, permit) = budgeted_zeroed(out_len)?;
    let w = width as usize;
    let h = height as usize;
    let dw = dst_w as usize;
    let dh = dst_h as usize;
    for y in 0..dh {
        for x in 0..dw {
            let (sx, sy) = match orientation {
                1 => (x, y),
                2 => (w - 1 - x, y),
                3 => (w - 1 - x, h - 1 - y),
                4 => (x, h - 1 - y),
                5 => (y, x),
                6 => (y, h - 1 - x),
                7 => (w - 1 - y, h - 1 - x),
                8 => (w - 1 - y, x),
                _ => unreachable!(),
            };
            let src = (sy * w + sx) * channels;
            let dst = (y * dw + x) * channels;
            out[dst..dst + channels].copy_from_slice(&pixels[src..src + channels]);
        }
    }
    Ok(budgeted_image(dst_w, dst_h, color, out, permit))
}

// ---------- Shared pixel helpers ----------

/// Keep the colour channels of `data` and drop alpha. `data` is the zeroed decoder buffer that
/// is always discarded afterwards, so the kept channels are compacted in place instead of
/// allocating a second full-size buffer, then truncated to its logical length.
fn strip_alpha_in_place(
    data: &mut Vec<u8>,
    channels_in: usize,
    channels_out: usize,
    width: u32,
    height: u32,
) -> Result<(), ImgError> {
    let expected_in = expected_len(width, height, channels_in)?;
    if data.len() != expected_in {
        return Err(decode_failed("decoder pixel buffer size mismatch"));
    }
    let expected_out = expected_len(width, height, channels_out)?;
    let _permit = decode_permit(expected_out)?;
    if channels_out == channels_in {
        data.truncate(expected_out);
        return Ok(());
    }
    if channels_out > channels_in {
        return Err(decode_failed("decoder pixel buffer size mismatch"));
    }
    // Compact forward: `dst <= src` for every byte, so each read happens before it is overwritten.
    // For the common alpha layouts, a block of pixels starting far enough from the front has all
    // its source bytes beyond the already-written prefix, so the block is copied between two
    // disjoint slices without per-byte bounds checks.
    let pixels = expected_out / channels_out;
    let buf = data.as_mut_slice();
    const BLOCK: usize = 128;
    match (channels_in, channels_out) {
        (4, 3) => {
            // A block of `n` pixels at `start` is disjoint once `3 * n <= start`.
            let prefix = pixels.min(3 * BLOCK);
            for i in 0..prefix {
                let src = i * 4;
                let dst = i * 3;
                buf[dst] = buf[src];
                buf[dst + 1] = buf[src + 1];
                buf[dst + 2] = buf[src + 2];
            }
            let mut start = prefix;
            while start < pixels {
                let n = (pixels - start).min(BLOCK);
                let (head, tail) = buf.split_at_mut(start * 4);
                let dst = &mut head[start * 3..(start + n) * 3];
                let src = &tail[..n * 4];
                for (d, s) in dst.as_chunks_mut::<3>().0.iter_mut().zip(src.as_chunks::<4>().0) {
                    d[0] = s[0];
                    d[1] = s[1];
                    d[2] = s[2];
                }
                start += n;
            }
        }
        (2, 1) => {
            // A block of `n` pixels at `start` is disjoint once `n <= start`.
            let prefix = pixels.min(BLOCK);
            for i in 0..prefix {
                buf[i] = buf[i * 2];
            }
            let mut start = prefix;
            while start < pixels {
                let n = (pixels - start).min(BLOCK);
                let (head, tail) = buf.split_at_mut(start * 2);
                let dst = &mut head[start..start + n];
                let src = &tail[..n * 2];
                for (d, s) in dst.iter_mut().zip(src.as_chunks::<2>().0) {
                    *d = s[0];
                }
                start += n;
            }
        }
        _ => {
            for i in 0..pixels {
                let src = i * channels_in;
                let dst = i * channels_out;
                for c in 0..channels_out {
                    buf[dst + c] = buf[src + c];
                }
            }
        }
    }
    data.truncate(expected_out);
    Ok(())
}

// ---------- Orientation metadata ----------

struct TiffReader<'a> {
    data: &'a [u8],
    le: bool,
}

impl TiffReader<'_> {
    fn u16(&self, off: usize) -> Option<u16> {
        let end = off.checked_add(2)?;
        let b = self.data.get(off..end)?;
        Some(if self.le {
            u16::from_le_bytes([b[0], b[1]])
        } else {
            u16::from_be_bytes([b[0], b[1]])
        })
    }
    fn u32(&self, off: usize) -> Option<u32> {
        let end = off.checked_add(4)?;
        let b = self.data.get(off..end)?;
        Some(if self.le {
            u32::from_le_bytes([b[0], b[1], b[2], b[3]])
        } else {
            u32::from_be_bytes([b[0], b[1], b[2], b[3]])
        })
    }
    fn u64(&self, off: usize) -> Option<u64> {
        let end = off.checked_add(8)?;
        let b = self.data.get(off..end)?;
        let arr = [b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]];
        Some(if self.le { u64::from_le_bytes(arr) } else { u64::from_be_bytes(arr) })
    }
}

fn parse_tiff_orientation(tiff: &[u8]) -> Result<Option<u32>, ImgError> {
    if tiff.len() < 8 {
        return Err(decode_failed("truncated TIFF header"));
    }
    let le = match (tiff[0], tiff[1]) {
        (b'I', b'I') => true,
        (b'M', b'M') => false,
        _ => return Err(decode_failed("invalid TIFF byte order")),
    };
    let r = TiffReader { data: tiff, le };
    let magic = r.u16(2).ok_or_else(|| decode_failed("truncated TIFF header"))?;
    let (ifd_off, bigtiff) = match magic {
        42 => (r.u32(4).ok_or_else(|| decode_failed("truncated TIFF header"))? as u64, false),
        43 => {
            if tiff.len() < 16 {
                return Err(decode_failed("truncated BigTIFF header"));
            }
            if r.u16(4) != Some(8) || r.u16(6) != Some(0) {
                return Err(decode_failed("invalid BigTIFF header"));
            }
            (r.u64(8).ok_or_else(|| decode_failed("truncated BigTIFF header"))?, true)
        }
        _ => return Err(decode_failed("invalid TIFF magic")),
    };
    let ifd = usize::try_from(ifd_off).map_err(|_| decode_failed("TIFF IFD offset out of range"))?;
    let (count, entry_size, value_off) = if bigtiff {
        let c = r.u64(ifd).ok_or_else(|| decode_failed("truncated BigTIFF IFD"))?;
        (c, 20usize, 12usize)
    } else {
        let c = r.u16(ifd).ok_or_else(|| decode_failed("truncated TIFF IFD"))? as u64;
        (c, 12usize, 8usize)
    };
    let count_usize = usize::try_from(count).map_err(|_| decode_failed("TIFF IFD entry count out of range"))?;
    let entries_start = ifd
        .checked_add(if bigtiff { 8 } else { 2 })
        .ok_or_else(|| decode_failed("TIFF IFD offset overflow"))?;
    let entries_bytes = count_usize
        .checked_mul(entry_size)
        .ok_or_else(|| decode_failed("TIFF IFD entry count out of range"))?;
    let entries_end = entries_start
        .checked_add(entries_bytes)
        .ok_or_else(|| decode_failed("TIFF IFD entry count out of range"))?;
    if entries_end > tiff.len() {
        return Err(decode_failed("truncated TIFF IFD entries"));
    }
    for i in 0..count_usize {
        let entry = entries_start + i * entry_size;
        let tag = r.u16(entry).ok_or_else(|| decode_failed("truncated TIFF IFD entry"))?;
        if tag != 0x0112 {
            continue;
        }
        let typ = r.u16(entry + 2).ok_or_else(|| decode_failed("truncated TIFF IFD entry"))?;
        let cnt = if bigtiff {
            r.u64(entry + 4).ok_or_else(|| decode_failed("truncated TIFF IFD entry"))?
        } else {
            r.u32(entry + 4).ok_or_else(|| decode_failed("truncated TIFF IFD entry"))? as u64
        };
        if cnt == 0 {
            return Ok(None);
        }
        let value_pos = entry + value_off;
        let value = match typ {
            3 => r.u16(value_pos).ok_or_else(|| decode_failed("truncated TIFF orientation value"))? as u64,
            4 => r.u32(value_pos).ok_or_else(|| decode_failed("truncated TIFF orientation value"))? as u64,
            16 if bigtiff => r.u64(value_pos).ok_or_else(|| decode_failed("truncated TIFF orientation value"))?,
            _ => return Err(unsupported("invalid TIFF orientation tag type")),
        };
        let value = u32::try_from(value).map_err(|_| unsupported("TIFF orientation tag value out of range"))?;
        return Ok(Some(value));
    }
    Ok(None)
}

fn parse_exif_orientation(blob: &[u8]) -> Result<Option<u32>, ImgError> {
    let tiff = blob.strip_prefix(b"Exif\0\0").unwrap_or(blob);
    parse_tiff_orientation(tiff)
}

fn jpeg_exif_orientation(data: &[u8]) -> Result<Option<u32>, ImgError> {
    if data.len() < 2 || data[0] != 0xFF || data[1] != 0xD8 {
        return Err(decode_failed("invalid JPEG signature"));
    }
    let mut pos = 2usize;
    while pos + 1 < data.len() {
        if data[pos] != 0xFF {
            pos += 1;
            continue;
        }
        while pos < data.len() && data[pos] == 0xFF {
            pos += 1;
        }
        if pos >= data.len() {
            break;
        }
        let marker = data[pos];
        pos += 1;
        if marker == 0xD9 || marker == 0xDA {
            break;
        }
        if marker == 0x01 || marker == 0xD8 || (0xD0..=0xD7).contains(&marker) {
            continue;
        }
        if pos + 2 > data.len() {
            return Err(decode_failed("truncated JPEG segment"));
        }
        let len = u16::from_be_bytes([data[pos], data[pos + 1]]) as usize;
        if len < 2 || pos + len > data.len() {
            return Err(decode_failed("truncated JPEG segment"));
        }
        if marker == 0xE1 {
            let payload = &data[pos + 2..pos + len];
            if let Some(exif) = payload.strip_prefix(b"Exif\0\0") {
                return parse_tiff_orientation(exif);
            }
        }
        pos += len;
    }
    Ok(None)
}

fn png_exif_orientation(data: &[u8]) -> Result<Option<u32>, ImgError> {
    const SIG: &[u8] = &[0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A];
    if !data.starts_with(SIG) {
        return Err(decode_failed("invalid PNG signature"));
    }
    let mut pos = 8usize;
    while pos + 12 <= data.len() {
        let len = u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
        let typ = &data[pos + 4..pos + 8];
        let payload_start = pos + 8;
        let payload_end = payload_start.checked_add(len).ok_or_else(|| decode_failed("PNG chunk overflow"))?;
        let Some(chunk_end) = payload_end.checked_add(4) else {
            return Err(decode_failed("PNG chunk overflow"));
        };
        if chunk_end > data.len() {
            return Err(decode_failed("truncated PNG chunk"));
        }
        let payload = &data[payload_start..payload_end];
        if typ == b"eXIf" {
            return parse_exif_orientation(payload);
        }
        if typ == b"IEND" {
            break;
        }
        pos = chunk_end;
    }
    Ok(None)
}

fn webp_exif_orientation(data: &[u8]) -> Result<Option<u32>, ImgError> {
    let scan = scan_webp(data)?;
    match scan.exif {
        Some(exif) => parse_exif_orientation(exif),
        None => Ok(None),
    }
}

fn reject_non_identity_orientation(orientation: Option<u32>, label: &str) -> Result<(), ImgError> {
    if orientation.is_some_and(|v| v != 1) {
        return Err(unsupported(&format!("{label} orientation tag must be 1 or absent")));
    }
    Ok(())
}

// ---------- JPEG ----------

struct JpegHeader {
    width: u32,
    height: u32,
    components: u8,
}

fn parse_jpeg_header(data: &[u8]) -> Result<JpegHeader, ImgError> {
    if data.len() < 3 || data[0] != 0xFF || data[1] != 0xD8 || data[2] != 0xFF {
        return Err(decode_failed("invalid JPEG signature"));
    }
    let mut pos = 2usize;
    while pos + 1 < data.len() {
        if data[pos] != 0xFF {
            pos += 1;
            continue;
        }
        while pos < data.len() && data[pos] == 0xFF {
            pos += 1;
        }
        if pos >= data.len() {
            break;
        }
        let marker = data[pos];
        pos += 1;
        if marker == 0xD9 || marker == 0xDA {
            break;
        }
        if marker == 0x01 || marker == 0xD8 || (0xD0..=0xD7).contains(&marker) {
            continue;
        }
        if pos + 2 > data.len() {
            return Err(decode_failed("truncated JPEG segment"));
        }
        let len = u16::from_be_bytes([data[pos], data[pos + 1]]) as usize;
        if len < 2 || pos + len > data.len() {
            return Err(decode_failed("truncated JPEG segment"));
        }
        if matches!(marker, 0xC0..=0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF) {
            let payload = &data[pos + 2..pos + len];
            if payload.len() < 6 {
                return Err(decode_failed("short JPEG SOF"));
            }
            let precision = payload[0];
            let height = u16::from_be_bytes([payload[1], payload[2]]) as u32;
            let width = u16::from_be_bytes([payload[3], payload[4]]) as u32;
            let components = payload[5];
            if precision != 8 {
                return Err(unsupported("only 8-bit JPEG is supported"));
            }
            // Baseline (C0) and progressive (C2) only; extended sequential, differential,
            // arithmetic and lossless variants are rejected as unsupported.
            if marker != 0xC0 && marker != 0xC2 {
                return Err(unsupported("unsupported JPEG variant"));
            }
            if components == 4 {
                return Err(unsupported("CMYK JPEG is not supported"));
            }
            if components != 1 && components != 3 {
                return Err(unsupported("unsupported JPEG component count"));
            }
            if width == 0 || height == 0 {
                return Err(decode_failed("invalid JPEG dimensions"));
            }
            if width > MAX_DECODED_DIM || height > MAX_DECODED_DIM {
                return Err(decode_failed("JPEG dimensions out of range"));
            }
            return Ok(JpegHeader {
                width,
                height,
                components,
            });
        }
        pos += len;
    }
    Err(decode_failed("JPEG SOF marker missing"))
}

fn jpeg_info(data: &[u8]) -> Result<ImageInfo, ImgError> {
    let header = parse_jpeg_header(data)?;
    let color = if header.components == 1 {
        ColorFormat::Gray
    } else {
        ColorFormat::Rgb
    };
    let channels = color.channels();
    check_alloc(header.width, header.height, channels, channels)?;
    Ok(ImageInfo {
        format: ImgFormat::Jpeg,
        width: header.width,
        height: header.height,
        color_format: color,
        bit_depth: 8,
    })
}

fn decode_jpeg(data: &[u8]) -> Result<DecodedImage, ImgError> {
    use zune_jpeg::zune_core::colorspace::ColorSpace;
    use zune_jpeg::zune_core::options::DecoderOptions;
    let header = parse_jpeg_header(data)?;
    let is_gray = header.components == 1;
    let color = if is_gray { ColorFormat::Gray } else { ColorFormat::Rgb };
    let channels = color.channels();
    check_alloc(header.width, header.height, channels, channels)?;
    let out_cs = if is_gray { ColorSpace::Luma } else { ColorSpace::RGB };
    let options = DecoderOptions::default()
        .set_strict_mode(true)
        .set_max_width(MAX_DECODED_DIM as usize)
        .set_max_height(MAX_DECODED_DIM as usize)
        .jpeg_set_out_colorspace(out_cs);
    let mut dec = zune_jpeg::JpegDecoder::new_with_options(
        zune_jpeg::zune_core::bytestream::ZCursor::new(data),
        options,
    );
    dec.decode_headers()
        .map_err(|e| ImgError::DecodeFailed(format!("jpeg header: {e}")))?;
    let (w, h) = dec
        .dimensions()
        .ok_or_else(|| decode_failed("jpeg dimensions missing"))?;
    if w as u32 != header.width || h as u32 != header.height {
        return Err(decode_failed("jpeg dimensions mismatch"));
    }
    let expected = expected_len(w as u32, h as u32, channels)?;
    let (mut pixels, permit) = budgeted_zeroed(expected)?;
    dec.decode_into(&mut pixels)
        .map_err(|e| ImgError::DecodeFailed(format!("jpeg decode: {e}")))?;
    if pixels.len() < expected {
        return Err(decode_failed("jpeg pixel buffer too short"));
    }
    if pixels.len() > expected {
        return Err(decode_failed("jpeg pixel buffer size mismatch"));
    }
    Ok(budgeted_image(w as u32, h as u32, color, pixels, permit))
}

fn validate_jpeg_export(data: &[u8]) -> Result<ImageInfo, ImgError> {
    let decoded = decode_jpeg(data)?;
    let orientation = jpeg_exif_orientation(data)?;
    reject_non_identity_orientation(orientation, "JPEG")?;
    Ok(ImageInfo {
        format: ImgFormat::Jpeg,
        width: decoded.width,
        height: decoded.height,
        color_format: decoded.color,
        bit_depth: 8,
    })
}

// ---------- PNG ----------

fn png_limits() -> png::Limits {
    png::Limits {
        bytes: usize::try_from(MAX_DECODER_BUFFER_BYTES).unwrap_or(usize::MAX),
    }
}

fn map_png_error(e: png::DecodingError, context: &str) -> ImgError {
    match e {
        png::DecodingError::LimitsExceeded => ImgError::TooLarge("png decoder limits exceeded".into()),
        other => ImgError::DecodeFailed(format!("{context}: {other}")),
    }
}

fn png_logical_color(src_color: png::ColorType) -> ColorFormat {
    match src_color {
        png::ColorType::Grayscale | png::ColorType::GrayscaleAlpha => ColorFormat::Gray,
        png::ColorType::Rgb | png::ColorType::Rgba | png::ColorType::Indexed => ColorFormat::Rgb,
    }
}

fn png_output_channels(color: png::ColorType) -> usize {
    match color {
        png::ColorType::Grayscale => 1,
        png::ColorType::GrayscaleAlpha => 2,
        png::ColorType::Rgb => 3,
        png::ColorType::Rgba => 4,
        png::ColorType::Indexed => 1,
    }
}

fn decode_png(data: &[u8]) -> Result<DecodedImage, ImgError> {
    let mut dec = png::Decoder::new_with_limits(Cursor::new(data), png_limits());
    dec.set_transformations(png::Transformations::normalize_to_color8());
    let mut reader = dec.read_info().map_err(|e| map_png_error(e, "png"))?;
    let info = reader.info();
    let (w, h) = info.size();
    if info.bit_depth != png::BitDepth::Eight {
        if info.bit_depth == png::BitDepth::Sixteen {
            return Err(unsupported("16-bit PNG is not supported"));
        }
        return Err(unsupported("unsupported PNG bit depth"));
    }
    if info.animation_control.is_some() {
        return Err(unsupported("APNG is not supported"));
    }
    let logical = png_logical_color(info.color_type);
    let (out_color, out_depth) = reader.output_color_type();
    if out_depth != png::BitDepth::Eight {
        return Err(unsupported("unsupported PNG output bit depth"));
    }
    let out_channels = png_output_channels(out_color);
    check_alloc(w, h, out_channels, logical.channels())?;
    let buf_size = reader
        .output_buffer_size()
        .ok_or_else(|| ImgError::TooLarge("png output buffer size overflow".into()))?;
    if buf_size as u64 > MAX_DECODER_BUFFER_BYTES {
        return Err(ImgError::TooLarge("decoded image exceeds decoder memory limit".into()));
    }
    let (mut buf, permit) = budgeted_zeroed(buf_size)?;
    let out = reader
        .next_frame(&mut buf)
        .map_err(|e| map_png_error(e, "png decode"))?;
    if out.color_type != out_color || out.bit_depth != png::BitDepth::Eight {
        return Err(decode_failed("png output format mismatch"));
    }
    let len = out.buffer_size();
    if len > buf.len() {
        return Err(decode_failed("png pixel buffer overflow"));
    }
    match out.color_type {
        png::ColorType::Rgb | png::ColorType::Grayscale => {
            let channels = if out.color_type == png::ColorType::Rgb { 3 } else { 1 };
            if len != expected_len(w, h, channels)? {
                return Err(decode_failed("png pixel buffer size mismatch"));
            }
            buf.truncate(len);
            Ok(budgeted_image(w, h, logical, buf, permit))
        }
        png::ColorType::Rgba => {
            buf.truncate(len);
            strip_alpha_in_place(&mut buf, 4, 3, w, h)?;
            Ok(budgeted_image(w, h, logical, buf, permit))
        }
        png::ColorType::GrayscaleAlpha => {
            buf.truncate(len);
            strip_alpha_in_place(&mut buf, 2, 1, w, h)?;
            Ok(budgeted_image(w, h, logical, buf, permit))
        }
        png::ColorType::Indexed => Err(decode_failed("indexed png not expanded")),
    }
}

fn png_info(data: &[u8]) -> Result<ImageInfo, ImgError> {
    let mut dec = png::Decoder::new_with_limits(Cursor::new(data), png_limits());
    dec.set_transformations(png::Transformations::normalize_to_color8());
    let reader = dec.read_info().map_err(|e| map_png_error(e, "png"))?;
    let info = reader.info();
    let (w, h) = info.size();
    if info.bit_depth != png::BitDepth::Eight {
        if info.bit_depth == png::BitDepth::Sixteen {
            return Err(unsupported("16-bit PNG is not supported"));
        }
        return Err(unsupported("unsupported PNG bit depth"));
    }
    if info.animation_control.is_some() {
        return Err(unsupported("APNG is not supported"));
    }
    let logical = png_logical_color(info.color_type);
    let (out_color, _) = reader.output_color_type();
    check_alloc(w, h, png_output_channels(out_color), logical.channels())?;
    Ok(ImageInfo {
        format: ImgFormat::Png,
        width: w,
        height: h,
        color_format: logical,
        bit_depth: 8,
    })
}

fn validate_png_export(data: &[u8]) -> Result<ImageInfo, ImgError> {
    let orientation = {
        let mut dec = png::Decoder::new_with_limits(Cursor::new(data), png_limits());
        dec.set_transformations(png::Transformations::normalize_to_color8());
        let reader = dec.read_info().map_err(|e| map_png_error(e, "png"))?;
        let info = reader.info();
        if info.animation_control.is_some() {
            return Err(unsupported("APNG is not supported"));
        }
        if info.bit_depth != png::BitDepth::Eight {
            return Err(unsupported("PNG export must be 8-bit"));
        }
        match info.color_type {
            png::ColorType::Grayscale | png::ColorType::Rgb => {}
            png::ColorType::GrayscaleAlpha | png::ColorType::Rgba => {
                return Err(unsupported("PNG alpha is not supported"));
            }
            png::ColorType::Indexed => return Err(unsupported("PNG palette is not supported")),
        }
        if info.trns.is_some() {
            return Err(unsupported("PNG transparency is not supported"));
        }
        match &info.exif_metadata {
            Some(blob) => parse_exif_orientation(blob)?,
            None => None,
        }
    };
    reject_non_identity_orientation(orientation, "PNG")?;
    let decoded = decode_png(data)?;
    Ok(ImageInfo {
        format: ImgFormat::Png,
        width: decoded.width,
        height: decoded.height,
        color_format: decoded.color,
        bit_depth: 8,
    })
}

// ---------- WebP ----------

struct WebpScan<'a> {
    animated: bool,
    has_alpha: bool,
    exif: Option<&'a [u8]>,
}

fn scan_webp(data: &[u8]) -> Result<WebpScan<'_>, ImgError> {
    if data.len() < 12 || &data[0..4] != b"RIFF" || &data[8..12] != b"WEBP" {
        return Err(decode_failed("invalid webp container"));
    }
    let riff_size = u32::from_le_bytes([data[4], data[5], data[6], data[7]]) as u64;
    let file_size = riff_size
        .checked_add(8)
        .ok_or_else(|| decode_failed("invalid webp RIFF size"))?;
    if riff_size < 4 || file_size > data.len() as u64 {
        return Err(decode_failed("truncated webp"));
    }
    let end = file_size as usize;
    let mut animated = false;
    let mut has_alpha = false;
    let mut exif = None;
    let mut pos = 12usize;
    while pos + 8 <= end {
        let fourcc = &data[pos..pos + 4];
        let size = u32::from_le_bytes([data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]]) as usize;
        let payload_start = pos + 8;
        let payload_end = payload_start
            .checked_add(size)
            .ok_or_else(|| decode_failed("webp chunk size overflow"))?;
        if payload_end > end {
            return Err(decode_failed("truncated webp chunk"));
        }
        let payload = &data[payload_start..payload_end];
        match fourcc {
            b"VP8X" => {
                if payload.len() < 10 {
                    return Err(decode_failed("short webp VP8X chunk"));
                }
                let flags = payload[0];
                if flags & 0x02 != 0 {
                    animated = true;
                }
                if flags & 0x10 != 0 {
                    has_alpha = true;
                }
            }
            b"ANIM" | b"ANMF" => animated = true,
            b"ALPH" => has_alpha = true,
            b"VP8L" => {
                if payload.len() < 5 {
                    return Err(decode_failed("short webp VP8L chunk"));
                }
                if payload[0] != 0x2f {
                    return Err(decode_failed("bad VP8L signature"));
                }
                let header = u32::from_le_bytes([payload[1], payload[2], payload[3], payload[4]]);
                if header >> 29 != 0 {
                    return Err(decode_failed("unsupported VP8L version"));
                }
                if (header >> 28) & 1 != 0 {
                    has_alpha = true;
                }
            }
            b"VP8 " => {
                if payload.len() < 10 {
                    return Err(decode_failed("short webp VP8 chunk"));
                }
                if payload[3..6] != [0x9d, 0x01, 0x2a] {
                    return Err(decode_failed("bad VP8 signature"));
                }
            }
            b"EXIF" if exif.is_none() => {
                exif = Some(payload);
            }
            b"EXIF" => {}
            _ => {}
        }
        if payload_end == end {
            break;
        }
        pos = payload_end + (size & 1);
        if pos > end {
            return Err(decode_failed("truncated webp chunk padding"));
        }
    }
    Ok(WebpScan {
        animated,
        has_alpha,
        exif,
    })
}

fn map_webp_error(e: image::ImageError) -> ImgError {
    match e {
        image::ImageError::Unsupported(_) => unsupported("unsupported WebP variant"),
        other => ImgError::DecodeFailed(format!("webp: {other}")),
    }
}

fn decode_webp_with(data: &[u8], reject_alpha: bool) -> Result<DecodedImage, ImgError> {
    let scan = scan_webp(data)?;
    if scan.animated {
        return Err(unsupported("animated WebP is not supported"));
    }
    if reject_alpha && scan.has_alpha {
        return Err(unsupported("WebP alpha is not supported"));
    }
    let dec = image::codecs::webp::WebPDecoder::new(Cursor::new(data)).map_err(map_webp_error)?;
    if dec.has_animation() {
        return Err(unsupported("animated WebP is not supported"));
    }
    let (w, h) = image::ImageDecoder::dimensions(&dec);
    let color_type = image::ImageDecoder::color_type(&dec);
    let alpha = color_type != image::ColorType::Rgb8;
    if reject_alpha && alpha {
        return Err(unsupported("WebP alpha is not supported"));
    }
    check_alloc(w, h, 4, 3)?;
    let expected = if alpha {
        expected_len(w, h, 4)?
    } else {
        expected_len(w, h, 3)?
    };
    let total = image::ImageDecoder::total_bytes(&dec);
    if total != expected as u64 {
        return Err(decode_failed("webp buffer size mismatch"));
    }
    let (mut buf, permit) = budgeted_zeroed(expected)?;
    image::ImageDecoder::read_image(dec, &mut buf).map_err(|e| ImgError::DecodeFailed(format!("webp decode: {e}")))?;
    if alpha {
        strip_alpha_in_place(&mut buf, 4, 3, w, h)?;
        Ok(budgeted_image(w, h, ColorFormat::Rgb, buf, permit))
    } else {
        Ok(budgeted_image(w, h, ColorFormat::Rgb, buf, permit))
    }
}

fn decode_webp(data: &[u8]) -> Result<DecodedImage, ImgError> {
    decode_webp_with(data, false)
}

fn webp_info(data: &[u8]) -> Result<ImageInfo, ImgError> {
    let scan = scan_webp(data)?;
    if scan.animated {
        return Err(unsupported("animated WebP is not supported"));
    }
    let dec = image::codecs::webp::WebPDecoder::new(Cursor::new(data)).map_err(map_webp_error)?;
    if dec.has_animation() {
        return Err(unsupported("animated WebP is not supported"));
    }
    let (w, h) = image::ImageDecoder::dimensions(&dec);
    let color_type = image::ImageDecoder::color_type(&dec);
    let buffer_channels = if color_type == image::ColorType::Rgb8 { 3 } else { 4 };
    check_alloc(w, h, buffer_channels, 3)?;
    Ok(ImageInfo {
        format: ImgFormat::Webp,
        width: w,
        height: h,
        color_format: ColorFormat::Rgb,
        bit_depth: 8,
    })
}

fn validate_webp_export(data: &[u8]) -> Result<ImageInfo, ImgError> {
    let orientation = {
        let scan = scan_webp(data)?;
        if scan.animated {
            return Err(unsupported("animated WebP is not supported"));
        }
        if scan.has_alpha {
            return Err(unsupported("WebP alpha is not supported"));
        }
        match scan.exif {
            Some(exif) => parse_exif_orientation(exif)?,
            None => None,
        }
    };
    reject_non_identity_orientation(orientation, "WebP")?;
    let decoded = decode_webp_with(data, true)?;
    Ok(ImageInfo {
        format: ImgFormat::Webp,
        width: decoded.width,
        height: decoded.height,
        color_format: ColorFormat::Rgb,
        bit_depth: 8,
    })
}

// ---------- BMP ----------

struct BmpHeader {
    width: u32,
    height: u32,
    top_down: bool,
    bpp: u16,
    is_gray: bool,
    palette_offset: usize,
    palette_entries: usize,
    pixel_offset: usize,
    row_bytes: usize,
    stride: usize,
}

fn parse_bmp_header(data: &[u8]) -> Result<BmpHeader, ImgError> {
    if data.len() < 54 {
        return Err(decode_failed("short BMP"));
    }
    if data[0] != b'B' || data[1] != b'M' {
        return Err(decode_failed("invalid BMP signature"));
    }
    let dib_size = u32::from_le_bytes([data[14], data[15], data[16], data[17]]);
    if dib_size < 40 {
        return Err(unsupported("unsupported BMP header variant"));
    }
    let width_i = i32::from_le_bytes([data[18], data[19], data[20], data[21]]);
    let height_raw = i32::from_le_bytes([data[22], data[23], data[24], data[25]]);
    let bpp = u16::from_le_bytes([data[28], data[29]]);
    let compression = u32::from_le_bytes([data[30], data[31], data[32], data[33]]);
    if width_i <= 0 || height_raw == 0 {
        return Err(decode_failed("invalid BMP dimensions"));
    }
    if compression != 0 {
        return Err(unsupported("compressed BMP is not supported"));
    }
    let width = width_i as u32;
    let height = height_raw.unsigned_abs();
    let top_down = height_raw < 0;
    if !matches!(bpp, 8 | 24 | 32) {
        return Err(unsupported("unsupported BMP bit depth"));
    }
    let palette_offset = 14usize
        .checked_add(dib_size as usize)
        .ok_or_else(|| decode_failed("BMP header size overflow"))?;
    let palette_entries = if bpp == 8 {
        let colors_used = u32::from_le_bytes([data[46], data[47], data[48], data[49]]);
        if colors_used == 0 {
            256
        } else if colors_used > 256 {
            return Err(decode_failed("BMP palette too large"));
        } else {
            colors_used as usize
        }
    } else {
        0
    };
    let is_gray = if bpp == 8 {
        let pal_bytes = palette_entries
            .checked_mul(4)
            .ok_or_else(|| decode_failed("BMP palette size overflow"))?;
        let pal_end = palette_offset
            .checked_add(pal_bytes)
            .ok_or_else(|| decode_failed("BMP palette size overflow"))?;
        if pal_end > data.len() {
            return Err(decode_failed("BMP palette truncated"));
        }
        let mut gray = true;
        for i in 0..palette_entries {
            let o = palette_offset + i * 4;
            let (b, g, r) = (data[o], data[o + 1], data[o + 2]);
            if r != g || g != b {
                gray = false;
                break;
            }
        }
        gray
    } else {
        false
    };
    let pixel_offset = u32::from_le_bytes([data[10], data[11], data[12], data[13]]) as usize;
    if pixel_offset > data.len() {
        return Err(decode_failed("BMP pixel offset out of range"));
    }
    let w = width as usize;
    let h = height as usize;
    let ch_in = match bpp {
        8 => 1usize,
        24 => 3,
        32 => 4,
        _ => unreachable!(),
    };
    let row_bytes = w
        .checked_mul(ch_in)
        .ok_or_else(|| decode_failed("BMP row size overflow"))?;
    let stride = row_bytes
        .checked_add(3)
        .map(|v| v & !3)
        .ok_or_else(|| decode_failed("BMP row size overflow"))?;
    let need = stride
        .checked_mul(h)
        .ok_or_else(|| decode_failed("BMP size overflow"))?;
    let pixel_end = pixel_offset
        .checked_add(need)
        .ok_or_else(|| decode_failed("BMP size overflow"))?;
    if pixel_end > data.len() {
        return Err(decode_failed("BMP pixel data truncated"));
    }
    Ok(BmpHeader {
        width,
        height,
        top_down,
        bpp,
        is_gray,
        palette_offset,
        palette_entries,
        pixel_offset,
        row_bytes,
        stride,
    })
}

fn bmp_color(hdr: &BmpHeader) -> ColorFormat {
    if hdr.bpp == 8 && hdr.is_gray {
        ColorFormat::Gray
    } else {
        ColorFormat::Rgb
    }
}

fn bmp_buffer_channels(bpp: u16) -> usize {
    match bpp {
        8 => 1,
        24 => 3,
        32 => 4,
        _ => 1,
    }
}

fn decode_bmp(data: &[u8]) -> Result<DecodedImage, ImgError> {
    let hdr = parse_bmp_header(data)?;
    let color = bmp_color(&hdr);
    check_alloc(hdr.width, hdr.height, bmp_buffer_channels(hdr.bpp), color.channels())?;
    let w = hdr.width as usize;
    let h = hdr.height as usize;
    let out_len = expected_len(hdr.width, hdr.height, color.channels())?;
    let (mut out, permit) = budgeted_zeroed(out_len)?;
    for y in 0..h {
        let src_y = if hdr.top_down { y } else { h - 1 - y };
        let row_start = hdr.pixel_offset + src_y * hdr.stride;
        let row = &data[row_start..row_start + hdr.row_bytes];
        match hdr.bpp {
            8 => {
                if color == ColorFormat::Gray {
                    let dst_row = &mut out[y * w..(y + 1) * w];
                    for (d, &idx) in dst_row.iter_mut().zip(row.iter()) {
                        let idx = idx as usize;
                        if idx >= hdr.palette_entries {
                            return Err(decode_failed("BMP palette index out of range"));
                        }
                        *d = data[hdr.palette_offset + idx * 4];
                    }
                } else {
                    let dst_row = &mut out[y * w * 3..(y + 1) * w * 3];
                    for (d, &idx) in dst_row.as_chunks_mut::<3>().0.iter_mut().zip(row.iter()) {
                        let idx = idx as usize;
                        if idx >= hdr.palette_entries {
                            return Err(decode_failed("BMP palette index out of range"));
                        }
                        let o = hdr.palette_offset + idx * 4;
                        d[0] = data[o + 2];
                        d[1] = data[o + 1];
                        d[2] = data[o];
                    }
                }
            }
            24 => {
                let dst_row = &mut out[y * w * 3..(y + 1) * w * 3];
                for (d, s) in dst_row.as_chunks_mut::<3>().0.iter_mut().zip(row.as_chunks::<3>().0) {
                    d[0] = s[2];
                    d[1] = s[1];
                    d[2] = s[0];
                }
            }
            32 => {
                let dst_row = &mut out[y * w * 3..(y + 1) * w * 3];
                for (d, s) in dst_row.as_chunks_mut::<3>().0.iter_mut().zip(row.as_chunks::<4>().0) {
                    d[0] = s[2];
                    d[1] = s[1];
                    d[2] = s[0];
                }
            }
            _ => unreachable!(),
        }
    }
    Ok(budgeted_image(hdr.width, hdr.height, color, out, permit))
}

fn bmp_info(data: &[u8]) -> Result<ImageInfo, ImgError> {
    let hdr = parse_bmp_header(data)?;
    let color = bmp_color(&hdr);
    check_alloc(hdr.width, hdr.height, bmp_buffer_channels(hdr.bpp), color.channels())?;
    Ok(ImageInfo {
        format: ImgFormat::Bmp,
        width: hdr.width,
        height: hdr.height,
        color_format: color,
        bit_depth: 8,
    })
}

fn validate_bmp_export(data: &[u8]) -> Result<ImageInfo, ImgError> {
    let hdr = parse_bmp_header(data)?;
    match hdr.bpp {
        8 if hdr.is_gray => {}
        8 => return Err(unsupported("BMP color palette is not supported")),
        24 => {}
        32 => return Err(unsupported("32-bit BMP is not supported")),
        _ => return Err(unsupported("unsupported BMP bit depth")),
    }
    let decoded = decode_bmp(data)?;
    Ok(ImageInfo {
        format: ImgFormat::Bmp,
        width: decoded.width,
        height: decoded.height,
        color_format: decoded.color,
        bit_depth: 8,
    })
}

// ---------- TIFF ----------

fn map_tiff_error(e: TiffError, context: &str) -> ImgError {
    match e {
        TiffError::UnsupportedError(_) => unsupported("unsupported TIFF variant"),
        TiffError::LimitsExceeded => ImgError::TooLarge("TIFF decoder limits exceeded".into()),
        TiffError::IntSizeError => ImgError::TooLarge("TIFF size overflow".into()),
        other => ImgError::DecodeFailed(format!("{context}: {other}")),
    }
}

fn tiff_decoder(data: &[u8]) -> Result<tiff::decoder::Decoder<Cursor<&[u8]>>, ImgError> {
    let mut limits = tiff::decoder::Limits::default();
    limits.decoding_buffer_size = usize::try_from(MAX_DECODER_BUFFER_BYTES).unwrap_or(usize::MAX);
    let dec = tiff::decoder::Decoder::new(Cursor::new(data)).map_err(|e| map_tiff_error(e, "tiff"))?;
    Ok(dec.with_limits(limits))
}

fn tiff_compression(dec: &mut tiff::decoder::Decoder<Cursor<&[u8]>>) -> Result<u16, ImgError> {
    let comp = dec
        .find_tag_unsigned::<u16>(Tag::Compression)
        .map_err(|e| map_tiff_error(e, "tiff compression"))?
        .unwrap_or(1);
    if !matches!(comp, 1 | 5 | 8 | 0x8005) {
        return Err(unsupported("unsupported TIFF compression"));
    }
    Ok(comp)
}

fn tiff_planar_config(dec: &mut tiff::decoder::Decoder<Cursor<&[u8]>>) -> Result<(), ImgError> {
    let planar = dec
        .find_tag_unsigned::<u16>(Tag::PlanarConfiguration)
        .map_err(|e| map_tiff_error(e, "tiff planar configuration"))?
        .unwrap_or(1);
    if planar != 1 {
        return Err(unsupported("planar TIFF is not supported"));
    }
    Ok(())
}

fn tiff_inference_prepare(
    dec: &mut tiff::decoder::Decoder<Cursor<&[u8]>>,
) -> Result<(u32, u32, ColorFormat), ImgError> {
    if dec.more_images() {
        return Err(unsupported("multi-page TIFF is not supported"));
    }
    let (w, h) = dec
        .dimensions()
        .map_err(|e| map_tiff_error(e, "tiff dimensions"))?;
    let ct = dec.colortype().map_err(|e| map_tiff_error(e, "tiff color type"))?;
    use tiff::ColorType as T;
    let color = match ct {
        T::Gray(8) => ColorFormat::Gray,
        T::Gray(16) => return Err(unsupported("16-bit TIFF is not supported")),
        T::RGB(8) => ColorFormat::Rgb,
        T::Gray(_) | T::RGB(_) => return Err(unsupported("unsupported TIFF bit depth")),
        T::RGBA(_) | T::GrayA(_) => return Err(unsupported("TIFF alpha is not supported")),
        T::Palette(_) => return Err(unsupported("TIFF palette is not supported")),
        _ => return Err(unsupported("unsupported TIFF color type")),
    };
    tiff_compression(dec)?;
    tiff_planar_config(dec)?;
    check_alloc(w, h, color.channels(), color.channels())?;
    Ok((w, h, color))
}

fn decode_tiff(data: &[u8]) -> Result<DecodedImage, ImgError> {
    let mut dec = tiff_decoder(data)?;
    let (w, h, color) = tiff_inference_prepare(&mut dec)?;
    let layout = dec.image_buffer_layout().map_err(|e| map_tiff_error(e, "tiff decode"))?;
    if layout.sample_format != tiff::tags::SampleFormat::Uint
        || layout.sample_type != Some(tiff::decoder::DecodingSampleType::U8)
    {
        return Err(unsupported("unsupported TIFF sample type"));
    }
    let (mut pixels, permit) = budgeted_zeroed(layout.complete_len)?;
    dec.read_image_bytes(&mut pixels).map_err(|e| map_tiff_error(e, "tiff decode"))?;
    let need = expected_len(w, h, color.channels())?;
    if pixels.len() < need {
        return Err(decode_failed("TIFF pixel buffer too short"));
    }
    if pixels.len() > need {
        return Err(decode_failed("TIFF pixel buffer size mismatch"));
    }
    pixels.truncate(need);
    Ok(budgeted_image(w, h, color, pixels, permit))
}

fn tiff_info(data: &[u8]) -> Result<ImageInfo, ImgError> {
    let mut dec = tiff_decoder(data)?;
    let (w, h, color) = tiff_inference_prepare(&mut dec)?;
    Ok(ImageInfo {
        format: ImgFormat::Tiff,
        width: w,
        height: h,
        color_format: color,
        bit_depth: 8,
    })
}

fn validate_tiff_export(data: &[u8]) -> Result<ImageInfo, ImgError> {
    let mut dec = tiff_decoder(data)?;
    if dec.more_images() {
        return Err(unsupported("multi-page TIFF is not supported"));
    }
    let (w, h) = dec
        .dimensions()
        .map_err(|e| map_tiff_error(e, "tiff dimensions"))?;
    let ct = dec.colortype().map_err(|e| map_tiff_error(e, "tiff color type"))?;
    let photometric = dec
        .find_tag_unsigned::<u16>(Tag::PhotometricInterpretation)
        .map_err(|e| map_tiff_error(e, "tiff photometric"))?;
    tiff_compression(&mut dec)?;
    tiff_planar_config(&mut dec)?;
    if dec
        .find_tag(Tag::ExtraSamples)
        .map_err(|e| map_tiff_error(e, "tiff extra samples"))?
        .is_some()
    {
        return Err(unsupported("TIFF alpha is not supported"));
    }
    if let Some(formats) = dec
        .find_tag_unsigned_vec::<u16>(Tag::SampleFormat)
        .map_err(|e| map_tiff_error(e, "tiff sample format"))?
    {
        if formats.iter().any(|&f| f != 1) {
            return Err(unsupported("unsupported TIFF sample format"));
        }
    }
    let orientation = parse_tiff_orientation(data)?;
    reject_non_identity_orientation(orientation, "TIFF")?;
    use tiff::ColorType as T;
    let (color, bit_depth, buffer_channels) = match ct {
        T::Gray(8) => {
            if photometric != Some(1) {
                return Err(unsupported("TIFF grayscale must be MinIsBlack"));
            }
            (ColorFormat::Gray, 8u8, 1usize)
        }
        T::Gray(16) => {
            if photometric != Some(1) {
                return Err(unsupported("TIFF grayscale must be MinIsBlack"));
            }
            (ColorFormat::Gray, 16u8, 2usize)
        }
        T::RGB(8) => {
            if photometric != Some(2) {
                return Err(unsupported("TIFF RGB photometric interpretation required"));
            }
            (ColorFormat::Rgb, 8u8, 3usize)
        }
        T::RGB(_) => return Err(unsupported("16-bit RGB TIFF is not supported")),
        T::Gray(_) => return Err(unsupported("unsupported TIFF bit depth")),
        T::RGBA(_) | T::GrayA(_) => return Err(unsupported("TIFF alpha is not supported")),
        T::Palette(_) => return Err(unsupported("TIFF palette is not supported")),
        _ => return Err(unsupported("unsupported TIFF color type")),
    };
    check_alloc(w, h, buffer_channels, color.channels())?;
    let layout = dec.image_buffer_layout().map_err(|e| map_tiff_error(e, "tiff decode"))?;
    let expected_type = if bit_depth == 8 {
        tiff::decoder::DecodingSampleType::U8
    } else {
        tiff::decoder::DecodingSampleType::U16
    };
    if layout.sample_format != tiff::tags::SampleFormat::Uint || layout.sample_type != Some(expected_type) {
        return Err(decode_failed("TIFF sample type mismatch"));
    }
    let samples = expected_len(w, h, color.channels())?;
    let needed_bytes = samples
        .checked_mul(bit_depth as usize / 8)
        .ok_or_else(|| ImgError::TooLarge("decoded image size overflow".into()))?;
    let mut buf = alloc_zeroed(layout.complete_len)?;
    dec.read_image_bytes(&mut buf).map_err(|e| map_tiff_error(e, "tiff decode"))?;
    if buf.len() != needed_bytes {
        return Err(decode_failed("TIFF pixel buffer size mismatch"));
    }
    Ok(ImageInfo {
        format: ImgFormat::Tiff,
        width: w,
        height: h,
        color_format: color,
        bit_depth,
    })
}

// ---------- JPEG 2000 ----------

struct Jp2Box<'a> {
    typ: [u8; 4],
    payload: &'a [u8],
}

fn parse_jp2_boxes(mut data: &[u8]) -> Result<Vec<Jp2Box<'_>>, ImgError> {
    let mut boxes = Vec::new();
    while !data.is_empty() {
        if data.len() < 8 {
            return Err(decode_failed("truncated JP2 box header"));
        }
        let l = u32::from_be_bytes([data[0], data[1], data[2], data[3]]) as u64;
        let typ = [data[4], data[5], data[6], data[7]];
        let (header_len, box_len) = match l {
            0 => (8u64, data.len() as u64),
            1 => {
                if data.len() < 16 {
                    return Err(decode_failed("truncated JP2 box header"));
                }
                let xl = u64::from_be_bytes([
                    data[8], data[9], data[10], data[11], data[12], data[13], data[14], data[15],
                ]);
                if xl < 16 {
                    return Err(decode_failed("invalid JP2 box length"));
                }
                (16u64, xl)
            }
            n => {
                if n < 8 {
                    return Err(decode_failed("invalid JP2 box length"));
                }
                (8u64, n)
            }
        };
        if box_len > data.len() as u64 {
            return Err(decode_failed("truncated JP2 box"));
        }
        let box_len_usize = box_len as usize;
        let payload_start = header_len as usize;
        boxes.push(Jp2Box {
            typ,
            payload: &data[payload_start..box_len_usize],
        });
        data = &data[box_len_usize..];
    }
    Ok(boxes)
}

fn jp2_cod_transform(payload: &[u8]) -> Result<u8, ImgError> {
    if payload.len() < 10 {
        return Err(decode_failed("short JPEG 2000 COD marker"));
    }
    Ok(payload[9])
}

fn jp2_cod_transforms(codestream: &[u8]) -> Result<Vec<u8>, ImgError> {
    if codestream.len() < 2 || codestream[0] != 0xFF || codestream[1] != 0x4F {
        return Err(decode_failed("JPEG 2000 codestream missing SOC"));
    }
    let mut transforms = Vec::new();
    let mut pos = 2usize;
    while pos + 2 <= codestream.len() {
        if codestream[pos] != 0xFF {
            return Err(decode_failed("malformed JPEG 2000 marker"));
        }
        let marker = codestream[pos + 1];
        pos += 2;
        match marker {
            0xD9 => break,
            0x4F => continue,
            0x30..=0x3F => continue,
            0x93 => return Err(decode_failed("unexpected JPEG 2000 SOD marker")),
            0x90 => {
                if pos + 2 > codestream.len() {
                    return Err(decode_failed("truncated JPEG 2000 SOT"));
                }
                let lsot = u16::from_be_bytes([codestream[pos], codestream[pos + 1]]) as usize;
                if lsot < 10 || pos + lsot > codestream.len() {
                    return Err(decode_failed("invalid JPEG 2000 SOT"));
                }
                let psot = u32::from_be_bytes([
                    codestream[pos + 4],
                    codestream[pos + 5],
                    codestream[pos + 6],
                    codestream[pos + 7],
                ]) as usize;
                let tile_start = pos - 2;
                pos += lsot;
                loop {
                    if pos + 2 > codestream.len() {
                        return Err(decode_failed("truncated JPEG 2000 tile header"));
                    }
                    if codestream[pos] != 0xFF {
                        return Err(decode_failed("malformed JPEG 2000 tile header"));
                    }
                    let m = codestream[pos + 1];
                    pos += 2;
                    if m == 0x93 {
                        break;
                    }
                    if m == 0x4F || m == 0xD9 || m == 0x90 {
                        return Err(decode_failed("unexpected JPEG 2000 marker in tile header"));
                    }
                    if matches!(m, 0x30..=0x3F) {
                        continue;
                    }
                    if pos + 2 > codestream.len() {
                        return Err(decode_failed("truncated JPEG 2000 marker segment"));
                    }
                    let len = u16::from_be_bytes([codestream[pos], codestream[pos + 1]]) as usize;
                    if len < 2 || pos + len > codestream.len() {
                        return Err(decode_failed("invalid JPEG 2000 marker length"));
                    }
                    let payload = &codestream[pos + 2..pos + len];
                    if m == 0x52 {
                        transforms.push(jp2_cod_transform(payload)?);
                    }
                    pos += len;
                }
                let end = if psot == 0 {
                    codestream.len()
                } else {
                    tile_start
                        .checked_add(psot)
                        .ok_or_else(|| decode_failed("JPEG 2000 SOT length overflow"))?
                };
                if end > codestream.len() || end < pos {
                    return Err(decode_failed("invalid JPEG 2000 tile-part length"));
                }
                pos = end;
            }
            _ => {
                if pos + 2 > codestream.len() {
                    return Err(decode_failed("truncated JPEG 2000 marker segment"));
                }
                let len = u16::from_be_bytes([codestream[pos], codestream[pos + 1]]) as usize;
                if len < 2 || pos + len > codestream.len() {
                    return Err(decode_failed("invalid JPEG 2000 marker length"));
                }
                let payload = &codestream[pos + 2..pos + len];
                if marker == 0x52 {
                    transforms.push(jp2_cod_transform(payload)?);
                }
                pos += len;
            }
        }
    }
    Ok(transforms)
}

struct Jp2Meta {
    width: u32,
    height: u32,
    color_format: ColorFormat,
    bit_depth: u8,
    cod_transforms: Vec<u8>,
}

fn map_jp2_error(e: hayro_jpeg2000::DecodeError) -> ImgError {
    use hayro_jpeg2000::{DecodeError, FormatError, MarkerError};
    match e {
        DecodeError::Format(FormatError::Unsupported) | DecodeError::Marker(MarkerError::Unsupported) => {
            unsupported("unsupported JPEG 2000 variant")
        }
        other => ImgError::DecodeFailed(format!("jp2: {other}")),
    }
}

fn parse_jp2_meta(data: &[u8]) -> Result<Jp2Meta, ImgError> {
    if !data.starts_with(JP2_SIGNATURE) {
        return Err(unsupported("only JP2 container is supported"));
    }
    let boxes = parse_jp2_boxes(data)?;
    let mut brand: Option<[u8; 4]> = None;
    let mut has_palette = false;
    let mut codestream: Option<&[u8]> = None;
    for b in &boxes {
        match &b.typ {
            b"ftyp" => {
                if b.payload.len() < 4 {
                    return Err(decode_failed("short JP2 ftyp box"));
                }
                brand = Some([b.payload[0], b.payload[1], b.payload[2], b.payload[3]]);
            }
            b"jp2h" => {
                for child in parse_jp2_boxes(b.payload)? {
                    if &child.typ == b"pclr" {
                        has_palette = true;
                    }
                }
            }
            b"jp2c" if codestream.is_none() => {
                codestream = Some(b.payload);
            }
            b"jp2c" => {}
            _ => {}
        }
    }
    match brand {
        Some(b) if &b == b"jp2 " => {}
        Some(_) => return Err(unsupported("JPX or non-JP2 JPEG 2000 is not supported")),
        None => return Err(decode_failed("JP2 missing ftyp box")),
    }
    if has_palette {
        return Err(unsupported("JPEG 2000 palette is not supported"));
    }
    let cod_transforms = match codestream {
        Some(cs) => jp2_cod_transforms(cs)?,
        None => Vec::new(),
    };
    let img = hayro_jpeg2000::Image::new(data, &hayro_jpeg2000::DecodeSettings::default()).map_err(map_jp2_error)?;
    let width = img.width();
    let height = img.height();
    let bit_depth = img.original_bit_depth();
    if bit_depth != 8 && bit_depth != 16 {
        return Err(unsupported("unsupported JPEG 2000 bit depth"));
    }
    use hayro_jpeg2000::ColorSpace as CS;
    let color_format = match img.color_space() {
        CS::Gray => ColorFormat::Gray,
        CS::RGB => ColorFormat::Rgb,
        CS::Icc { num_channels, .. } => match num_channels {
            1 => ColorFormat::Gray,
            3 => ColorFormat::Rgb,
            _ => return Err(unsupported("unsupported JPEG 2000 color space")),
        },
        _ => return Err(unsupported("unsupported JPEG 2000 color space")),
    };
    if img.has_alpha() {
        return Err(unsupported("JPEG 2000 alpha is not supported"));
    }
    Ok(Jp2Meta {
        width,
        height,
        color_format,
        bit_depth,
        cod_transforms,
    })
}

fn jp2_info(data: &[u8]) -> Result<ImageInfo, ImgError> {
    let meta = parse_jp2_meta(data)?;
    if meta.bit_depth != 8 {
        return Err(unsupported("only 8-bit JPEG 2000 is supported for inference"));
    }
    let channels = meta.color_format.channels();
    check_alloc(meta.width, meta.height, channels, channels)?;
    Ok(ImageInfo {
        format: ImgFormat::Jpeg2000,
        width: meta.width,
        height: meta.height,
        color_format: meta.color_format,
        bit_depth: 8,
    })
}

fn decode_jp2(data: &[u8]) -> Result<DecodedImage, ImgError> {
    let meta = parse_jp2_meta(data)?;
    if meta.bit_depth != 8 {
        return Err(unsupported("only 8-bit JPEG 2000 is supported for inference"));
    }
    let channels = meta.color_format.channels();
    // hayro-jpeg2000 decodes each component to an f32 plane before interleaving to u8.
    check_alloc(meta.width, meta.height, channels * 4, channels)?;
    let img = hayro_jpeg2000::Image::new(data, &hayro_jpeg2000::DecodeSettings::default()).map_err(map_jp2_error)?;
    let mut ctx = hayro_jpeg2000::DecoderContext::default();
    let decoded = img.decode(&mut ctx).map_err(map_jp2_error)?;
    let expected = expected_len(meta.width, meta.height, channels)?;
    let components = decoded.components();
    if components.is_empty() || components.len() != channels {
        return Err(decode_failed("jp2 component count mismatch"));
    }
    let sample_count = (meta.width as u64)
        .checked_mul(meta.height as u64)
        .ok_or_else(|| ImgError::TooLarge("decoded image size overflow".into()))?;
    if components.iter().any(|c| c.samples().len() as u64 != sample_count) {
        return Err(decode_failed("jp2 component size mismatch"));
    }
    let (mut pixels, permit) = budgeted_zeroed(expected)?;
    decoded.store_u8_into(&mut pixels).map_err(|_| decode_failed("jp2 decode cancelled"))?;
    Ok(budgeted_image(meta.width, meta.height, meta.color_format, pixels, permit))
}

fn validate_jp2_export(data: &[u8]) -> Result<ImageInfo, ImgError> {
    let meta = parse_jp2_meta(data)?;
    let channels = meta.color_format.channels();
    match (meta.bit_depth, meta.color_format) {
        (8, ColorFormat::Rgb) | (8, ColorFormat::Gray) => {}
        (16, ColorFormat::Gray) => {
            if meta.cod_transforms.is_empty() || meta.cod_transforms.iter().any(|&t| t != 1) {
                return Err(unsupported("16-bit JPEG 2000 must be lossless"));
            }
        }
        (16, _) => return Err(unsupported("16-bit JPEG 2000 must be GRAY")),
        _ => return Err(unsupported("unsupported JPEG 2000 bit depth")),
    }
    check_alloc(meta.width, meta.height, channels * 4, channels)?;
    let img = hayro_jpeg2000::Image::new(data, &hayro_jpeg2000::DecodeSettings::default()).map_err(map_jp2_error)?;
    let mut ctx = hayro_jpeg2000::DecoderContext::default();
    let decoded = img.decode(&mut ctx).map_err(map_jp2_error)?;
    let samples = (meta.width as u64)
        .checked_mul(meta.height as u64)
        .ok_or_else(|| decode_failed("jp2 size overflow"))?;
    for comp in decoded.components() {
        if comp.samples().len() as u64 != samples {
            return Err(decode_failed("jp2 component size mismatch"));
        }
    }
    Ok(ImageInfo {
        format: ImgFormat::Jpeg2000,
        width: meta.width,
        height: meta.height,
        color_format: meta.color_format,
        bit_depth: meta.bit_depth,
    })
}
