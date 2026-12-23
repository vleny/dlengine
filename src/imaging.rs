//! Encoded image detection, validation and 8-bit pixel decoding (inference-protocol §3.2).

use crate::err::{CErr, CResult};
use crate::manifest::ColorFormat;
use std::io::{Cursor, Read};
use tiff::tags::Tag;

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
}

pub fn detect_format(data: &[u8]) -> Option<ImgFormat> {
    const JPEG: &[u8] = &[0xFF, 0xD8, 0xFF];
    const PNG: &[u8] = &[0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A];
    const JP2: &[u8] = &[0x00, 0x00, 0x00, 0x0C, 0x6A, 0x50, 0x20, 0x20, 0x0D, 0x0A, 0x87, 0x0A];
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
    if data.starts_with(JP2) {
        return Some(ImgFormat::Jpeg2000);
    }
    None
}

#[derive(Debug, Clone)]
pub struct DecodedImage {
    pub width: u32,
    pub height: u32,
    pub color: ColorFormat,
    pub pixels: Vec<u8>,
}

/// Errors from the image layer carry a code and field path, mapped to the wire error later.
#[derive(Debug, Clone)]
pub enum ImgError {
    Unrecognized(String),
    FormatMismatch(String),
    DecodeFailed(String),
    Unsupported(String),
    FormatInvalid(String),
}

impl ImgError {
    pub fn code(&self) -> &'static str {
        match self {
            ImgError::Unrecognized(_) => "IMAGE_UNRECOGNIZED",
            ImgError::FormatMismatch(_) => "IMAGE_FORMAT_MISMATCH",
            ImgError::DecodeFailed(_) => "IMAGE_DECODE_FAILED",
            ImgError::Unsupported(_) => "IMAGE_UNSUPPORTED",
            ImgError::FormatInvalid(_) => "IMAGE_FORMAT_INVALID",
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
            | ImgError::FormatInvalid(s) => s,
        }
    }
}

fn unsupported(msg: &str) -> ImgError {
    ImgError::Unsupported(msg.to_string())
}

/// Decode an encoded image for inference: 8-bit per channel, no orientation applied, alpha dropped.
/// `declared`: optional format name ("jpeg", "png", ...). If present it must match the actual format.
pub fn decode_encoded(data: &[u8], declared: Option<ImgFormat>) -> Result<DecodedImage, ImgError> {
    let actual = detect_format(data).ok_or_else(|| ImgError::Unrecognized("unrecognized image format".into()))?;
    if let Some(d) = declared {
        if d != actual {
            return Err(ImgError::FormatMismatch(format!(
                "declared format {} does not match actual {}",
                d.as_str(),
                actual.as_str()
            )));
        }
    }
    match actual {
        ImgFormat::Jpeg => decode_jpeg(data, false),
        ImgFormat::Png => decode_png(data, false),
        ImgFormat::Webp => decode_webp(data, false),
        ImgFormat::Bmp => decode_bmp(data, false),
        ImgFormat::Tiff => decode_tiff(data, false),
        ImgFormat::Jpeg2000 => decode_jp2(data, false),
    }
}

/// Decode info only (metadata) for `decode_info` and `validate_export_image` operations.
#[derive(Debug, Clone)]
pub struct ImageInfo {
    pub format: ImgFormat,
    pub width: u32,
    pub height: u32,
    pub color_format: ColorFormat,
    pub bit_depth: u8,
}

pub fn decode_info(data: &[u8], declared: Option<ImgFormat>) -> Result<ImageInfo, ImgError> {
    let actual = detect_format(data).ok_or_else(|| ImgError::Unrecognized("unrecognized image format".into()))?;
    if let Some(d) = declared {
        if d != actual {
            return Err(ImgError::FormatMismatch("declared format mismatch".into()));
        }
    }
    match actual {
        ImgFormat::Jpeg => decode_jpeg(data, true).map(|d| ImageInfo {
            format: actual,
            width: d.width,
            height: d.height,
            color_format: d.color,
            bit_depth: 8,
        }),
        ImgFormat::Png => decode_png(data, true).map(|d| ImageInfo {
            format: actual,
            width: d.width,
            height: d.height,
            color_format: d.color,
            bit_depth: 8,
        }),
        ImgFormat::Webp => decode_webp(data, true).map(|d| ImageInfo {
            format: actual,
            width: d.width,
            height: d.height,
            color_format: d.color,
            bit_depth: 8,
        }),
        ImgFormat::Bmp => decode_bmp(data, true).map(|d| ImageInfo {
            format: actual,
            width: d.width,
            height: d.height,
            color_format: d.color,
            bit_depth: 8,
        }),
        ImgFormat::Tiff => decode_tiff(data, true).map(|d| ImageInfo {
            format: actual,
            width: d.width,
            height: d.height,
            color_format: d.color,
            bit_depth: 8,
        }),
        ImgFormat::Jpeg2000 => decode_jp2_info(data).map(|i| ImageInfo { format: actual, ..i }),
    }
}

// ---------- JPEG ----------

fn decode_jpeg(data: &[u8], info_only: bool) -> Result<DecodedImage, ImgError> {
    use zune_jpeg::zune_core::options::DecoderOptions;
    // Parse SOF header for component count/depth to reject CMYK / 12-bit / lossless.
    let components = check_jpeg_sof(data)?;
    let is_gray = components == 1;
    use zune_jpeg::zune_core::colorspace::ColorSpace;
    let out_cs = if is_gray { ColorSpace::Luma } else { ColorSpace::RGB };
    let options = DecoderOptions::default().set_strict_mode(false).jpeg_set_out_colorspace(out_cs);
    let mut dec = zune_jpeg::JpegDecoder::new_with_options(zune_jpeg::zune_core::bytestream::ZCursor::new(data), options);
    dec.decode_headers().map_err(|e| ImgError::DecodeFailed(format!("jpeg header: {e}")))?;
    let (w, h) = dec.dimensions().ok_or_else(|| ImgError::DecodeFailed("jpeg dimensions missing".into()))?;
    if info_only {
        return Ok(DecodedImage {
            width: w as u32,
            height: h as u32,
            color: if is_gray { ColorFormat::Gray } else { ColorFormat::Rgb },
            pixels: Vec::new(),
        });
    }
    let pixels = dec.decode().map_err(|e| ImgError::DecodeFailed(format!("jpeg decode: {e}")))?;
    let color = if is_gray { ColorFormat::Gray } else { ColorFormat::Rgb };
    let expected = w * h * color.channels();
    if pixels.len() < expected {
        return Err(ImgError::DecodeFailed("jpeg pixel buffer too short".into()));
    }
    Ok(DecodedImage { width: w as u32, height: h as u32, color, pixels: pixels[..expected].to_vec() })
}

fn check_jpeg_sof(data: &[u8]) -> Result<u8, ImgError> {
    // Walk markers until SOF; reject unsupported precision/components/process.
    let mut pos = 2usize;
    while pos + 4 <= data.len() {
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
        if marker == 0x01 || (0xD0..=0xD7).contains(&marker) {
            continue;
        }
        if pos + 2 > data.len() {
            break;
        }
        let len = u16::from_be_bytes([data[pos], data[pos + 1]]) as usize;
        if len < 2 || len > data.len() - pos {
            break;
        }
        let payload = &data[pos + 2..pos + len];
        match marker {
            // SOF0..SOF3, SOF5..SOF7, SOF9..SOF11, SOF13..SOF15 (all SOF except DHT C4, JPG C8, DAC CC)
            0xC0..=0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF => {
                if payload.len() < 6 {
                    return Err(ImgError::DecodeFailed("short SOF".into()));
                }
                let precision = payload[0];
                let components = payload[5];
                if precision != 8 {
                    return Err(unsupported("only 8-bit JPEG is supported"));
                }
                // Lossless (C3, C7, CB, CF) not supported
                if matches!(marker, 0xC3 | 0xC7 | 0xCB | 0xCF) {
                    return Err(unsupported("lossless JPEG is not supported"));
                }
                // Baseline (C0) and progressive (C2) only; arithmetic (C9..CB) is rejected as unsupported variant.
                if matches!(marker, 0xC9 | 0xCA | 0xCB) {
                    return Err(unsupported("arithmetic JPEG is not supported"));
                }
                if components == 4 {
                    return Err(unsupported("CMYK JPEG is not supported"));
                }
                if components != 1 && components != 3 {
                    return Err(unsupported("unsupported JPEG component count"));
                }
                // soff payload includes precision, height(2), width(1..), components
                return Ok(components);
            }
            _ => {}
        }
        pos += len;
    }
    Err(ImgError::DecodeFailed("no SOF marker".into()))
}

// ---------- PNG ----------

fn decode_png(data: &[u8], info_only: bool) -> Result<DecodedImage, ImgError> {
    let mut dec = png::Decoder::new(Cursor::new(data));
    dec.set_transformations(png::Transformations::normalize_to_color8());
    let mut reader = dec.read_info().map_err(|e| ImgError::DecodeFailed(format!("png: {e}")))?;
    let info = reader.info();
    if info.bit_depth != png::BitDepth::Eight && info.bit_depth != png::BitDepth::Sixteen {
        return Err(unsupported("unsupported PNG bit depth"));
    }
    if info.bit_depth == png::BitDepth::Sixteen {
        return Err(unsupported("16-bit PNG is not supported"));
    }
    if info.animation_control.is_some() {
        return Err(unsupported("APNG is not supported"));
    }
    let src_color = info.color_type;
    let (w, h) = info.size();
    let logical = match src_color {
        png::ColorType::Grayscale | png::ColorType::GrayscaleAlpha => ColorFormat::Gray,
        png::ColorType::Rgb | png::ColorType::Rgba | png::ColorType::Indexed => ColorFormat::Rgb,
    };
    if info_only {
        return Ok(DecodedImage { width: w, height: h, color: logical, pixels: Vec::new() });
    }
    let buf_size = reader.output_buffer_size().ok_or_else(|| ImgError::DecodeFailed("png buffer size".into()))?;
    let mut buf = vec![0u8; buf_size];
    let out = reader.next_frame(&mut buf).map_err(|e| ImgError::DecodeFailed(format!("png decode: {e}")))?;
    let pixels = match out.color_type {
        png::ColorType::Rgb => buf[..out.buffer_size()].to_vec(),
        png::ColorType::Rgba => {
            let mut v = Vec::with_capacity(w as usize * h as usize * 3);
            for px in buf[..out.buffer_size()].chunks_exact(4) {
                v.extend_from_slice(&px[..3]);
            }
            v
        }
        png::ColorType::Grayscale => buf[..out.buffer_size()].to_vec(),
        png::ColorType::GrayscaleAlpha => {
            let mut v = Vec::with_capacity(w as usize * h as usize);
            for px in buf[..out.buffer_size()].chunks_exact(2) {
                v.push(px[0]);
            }
            v
        }
        png::ColorType::Indexed => return Err(ImgError::DecodeFailed("indexed png not expanded".into())),
    };
    Ok(DecodedImage { width: w, height: h, color: logical, pixels })
}

// ---------- WebP ----------

fn decode_webp(data: &[u8], info_only: bool) -> Result<DecodedImage, ImgError> {
    // Reject animated WebP (VP8X with animation flag or ANIM/ANMF chunks).
    if data.len() < 12 || &data[0..4] != b"RIFF" || &data[8..12] != b"WEBP" {
        return Err(ImgError::DecodeFailed("invalid webp".into()));
    }
    let mut pos = 12usize;
    let mut has_alpha = false;
    while pos + 8 <= data.len() {
        let fourcc = &data[pos..pos + 4];
        let size = u32::from_le_bytes([data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]]) as usize;
        let payload_start = pos + 8;
        if payload_start + size > data.len() {
            return Err(ImgError::DecodeFailed("truncated webp chunk".into()));
        }
        let payload = &data[payload_start..payload_start + size];
        if fourcc == b"VP8X" && payload.len() >= 4 {
            let flags = payload[0];
            if flags & 0x02 != 0 {
                return Err(unsupported("animated WebP is not supported"));
            }
            if flags & 0x10 != 0 {
                has_alpha = true;
            }
        }
        if fourcc == b"ANIM" || fourcc == b"ANMF" {
            return Err(unsupported("animated WebP is not supported"));
        }
        if fourcc == b"ALPH" {
            has_alpha = true;
        }
        if fourcc == b"VP8L" && payload.len() >= 5 {
            if payload[0] != 0x2f {
                return Err(ImgError::DecodeFailed("bad VP8L signature".into()));
            }
        }
        pos = payload_start + size;
        if size % 2 == 1 {
            pos += 1;
        }
    }
    let _ = has_alpha;
    let dec = image::codecs::webp::WebPDecoder::new(Cursor::new(data))
        .map_err(|e| ImgError::DecodeFailed(format!("webp: {e}")))?;
    if dec.has_animation() {
        return Err(unsupported("animated WebP is not supported"));
    }
    let (w, h) = image::ImageDecoder::dimensions(&dec);
    let has_alpha = image::ImageDecoder::color_type(&dec) != image::ColorType::Rgb8;
    if info_only {
        return Ok(DecodedImage { width: w, height: h, color: ColorFormat::Rgb, pixels: Vec::new() });
    }
    if has_alpha {
        let mut buf = vec![0u8; w as usize * h as usize * 4];
        image::ImageDecoder::read_image(dec, &mut buf).map_err(|e| ImgError::DecodeFailed(format!("webp decode: {e}")))?;
        let mut rgb = Vec::with_capacity(w as usize * h as usize * 3);
        for px in buf.chunks_exact(4) {
            rgb.extend_from_slice(&px[..3]);
        }
        return Ok(DecodedImage { width: w, height: h, color: ColorFormat::Rgb, pixels: rgb });
    }
    let mut buf = vec![0u8; w as usize * h as usize * 3];
    image::ImageDecoder::read_image(dec, &mut buf).map_err(|e| ImgError::DecodeFailed(format!("webp decode: {e}")))?;
    Ok(DecodedImage { width: w, height: h, color: ColorFormat::Rgb, pixels: buf })
}

// ---------- BMP ----------

fn decode_bmp(data: &[u8], info_only: bool) -> Result<DecodedImage, ImgError> {
    if data.len() < 54 {
        return Err(ImgError::DecodeFailed("short BMP".into()));
    }
    let dib_size = u32::from_le_bytes([data[14], data[15], data[16], data[17]]);
    if dib_size < 40 {
        return Err(unsupported("unsupported BMP header variant"));
    }
    let width = i32::from_le_bytes([data[18], data[19], data[20], data[21]]);
    let height_raw = i32::from_le_bytes([data[22], data[23], data[24], data[25]]);
    let bpp = u16::from_le_bytes([data[28], data[29]]);
    let compression = u32::from_le_bytes([data[30], data[31], data[32], data[33]]);
    if width <= 0 || height_raw == 0 {
        return Err(ImgError::DecodeFailed("invalid BMP dimensions".into()));
    }
    if compression != 0 {
        return Err(unsupported("compressed BMP is not supported"));
    }
    let height = height_raw.unsigned_abs();
    let top_down = height_raw < 0;
    if !matches!(bpp, 8 | 24 | 32) {
        return Err(unsupported("unsupported BMP bit depth"));
    }
    let palette_offset = 14 + dib_size as usize;
    let palette_entries = if bpp == 8 {
        let colors_used = u32::from_le_bytes([data[46], data[47], data[48], data[49]]);
        if colors_used == 0 { 256usize } else { colors_used as usize }
    } else {
        0
    };
    let is_gray_palette = if bpp == 8 {
        let mut gray = true;
        for i in 0..palette_entries {
            let o = palette_offset + i * 4;
            if o + 3 > data.len() {
                return Err(ImgError::DecodeFailed("BMP palette truncated".into()));
            }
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
    let color = if bpp == 8 && is_gray_palette { ColorFormat::Gray } else { ColorFormat::Rgb };
    if info_only {
        return Ok(DecodedImage { width: width as u32, height, color, pixels: Vec::new() });
    }
    let pixel_offset = u32::from_le_bytes([data[10], data[11], data[12], data[13]]) as usize;
    if pixel_offset > data.len() {
        return Err(ImgError::DecodeFailed("BMP pixel offset out of range".into()));
    }
    let w = width as usize;
    let h = height as usize;
    let (row_bytes, ch_in) = match bpp {
        8 => (w, 1),
        24 => (w * 3, 3),
        32 => (w * 4, 4),
        _ => unreachable!(),
    };
    let stride = (row_bytes + 3) & !3;
    let need = stride.checked_mul(h).ok_or_else(|| ImgError::DecodeFailed("BMP size overflow".into()))?;
    if pixel_offset + need > data.len() {
        return Err(ImgError::DecodeFailed("BMP pixel data truncated".into()));
    }
    let mut out = vec![0u8; w * h * color.channels()];
    for y in 0..h {
        let src_y = if top_down { y } else { h - 1 - y };
        let row = &data[pixel_offset + src_y * stride..pixel_offset + src_y * stride + row_bytes];
        match bpp {
            8 => {
                for x in 0..w {
                    let idx = row[x] as usize;
                    let o = palette_offset + idx * 4;
                    if o + 3 > data.len() {
                        return Err(ImgError::DecodeFailed("BMP palette index out of range".into()));
                    }
                    if color == ColorFormat::Gray {
                        out[y * w + x] = data[o];
                    } else {
                        let d = (y * w + x) * 3;
                        out[d] = data[o + 2];
                        out[d + 1] = data[o + 1];
                        out[d + 2] = data[o];
                    }
                }
            }
            24 => {
                for x in 0..w {
                    let s = x * 3;
                    let d = (y * w + x) * 3;
                    out[d] = row[s + 2];
                    out[d + 1] = row[s + 1];
                    out[d + 2] = row[s];
                }
            }
            32 => {
                for x in 0..w {
                    let s = x * 4;
                    let d = (y * w + x) * 3;
                    out[d] = row[s + 2];
                    out[d + 1] = row[s + 1];
                    out[d + 2] = row[s];
                }
            }
            _ => unreachable!(),
        }
    }
    let _ = ch_in;
    Ok(DecodedImage { width: width as u32, height, color, pixels: out })
}

// ---------- TIFF ----------

fn tiff_decode(data: &[u8], export: bool) -> Result<(Option<DecodedImage>, Option<ImageInfo>), ImgError> {
    let mut dec = tiff::decoder::Decoder::new(Cursor::new(data))
        .map_err(|e| ImgError::DecodeFailed(format!("tiff: {e}")))?;
    if dec.more_images() {
        return Err(unsupported("multi-page TIFF is not supported"));
    }
    let (w, h) = dec.dimensions().map_err(|e| ImgError::DecodeFailed(format!("tiff dims: {e}")))?;
    let ct = dec.colortype().map_err(|e| {
        let msg = e.to_string();
        if msg.contains("unsupported") || msg.contains("Unsupported") {
            ImgError::Unsupported("unsupported TIFF pixel format".into())
        } else {
            ImgError::DecodeFailed(format!("tiff color: {e}"))
        }
    })?;
    use tiff::ColorType as T;
    let is16_gray = matches!(ct, T::Gray(16));
    let (color, bit_depth) = match ct {
        T::Gray(8) => (ColorFormat::Gray, 8u8),
        T::Gray(16) => (ColorFormat::Gray, 16u8),
        T::RGB(8) => (ColorFormat::Rgb, 8u8),
        T::Gray(_) | T::RGB(_) => return Err(unsupported("unsupported TIFF bit depth")),
        T::RGBA(8) | T::GrayA(8) | T::RGBA(_) | T::GrayA(_) => return Err(unsupported("TIFF alpha is not supported")),
        T::Palette(8) | T::Palette(_) => return Err(unsupported("TIFF palette is not supported")),
        _ => return Err(unsupported("unsupported TIFF color type")),
    };
    if export && is16_gray {
        // For export validation, 16-bit gray needs lossless compression.
        let comp = dec.find_tag_unsigned::<u16>(Tag::Compression).ok().flatten().unwrap_or(1);
        // 1=None, 5=LZW, 8=Deflate, 0x8005=PackBits; others lossy/unsupported
        if !matches!(comp, 1 | 5 | 8 | 0x8005) {
            return Err(unsupported("16-bit TIFF gray must be lossless"));
        }
    }
    let comp = dec.find_tag_unsigned::<u16>(Tag::Compression).ok().flatten().unwrap_or(1);
    if !matches!(comp, 1 | 5 | 8 | 0x8005) {
        return Err(unsupported("unsupported TIFF compression"));
    }
    if export {
        return Ok((
            None,
            Some(ImageInfo { format: ImgFormat::Tiff, width: w, height: h, color_format: color, bit_depth }),
        ));
    }
    if is16_gray {
        return Err(unsupported("16-bit TIFF is not supported for inference"));
    }
    let res = dec.read_image().map_err(|e| ImgError::DecodeFailed(format!("tiff decode: {e}")))?;
    let pixels = match res {
        tiff::decoder::DecodingResult::U8(v) => v,
        _ => return Err(unsupported("unsupported TIFF sample type")),
    };
    if pixels.len() < w as usize * h as usize * color.channels() {
        return Err(ImgError::DecodeFailed("TIFF pixel buffer too short".into()));
    }
    Ok((
        Some(DecodedImage { width: w, height: h, color, pixels: pixels[..w as usize * h as usize * color.channels()].to_vec() }),
        None,
    ))
}

fn decode_tiff(data: &[u8], info_only: bool) -> Result<DecodedImage, ImgError> {
    if info_only {
        let mut dec = tiff::decoder::Decoder::new(Cursor::new(data))
            .map_err(|e| ImgError::DecodeFailed(format!("tiff: {e}")))?;
        if dec.more_images() {
            return Err(unsupported("multi-page TIFF is not supported"));
        }
        let (w, h) = dec.dimensions().map_err(|e| ImgError::DecodeFailed(format!("tiff dims: {e}")))?;
        let ct = dec.colortype().map_err(|e| ImgError::DecodeFailed(format!("tiff color: {e}")))?;
        use tiff::ColorType as T;
        let color = match ct {
            T::Gray(8) => ColorFormat::Gray,
            T::Gray(16) => return Err(unsupported("16-bit TIFF is not supported for inference")),
            T::RGB(8) => ColorFormat::Rgb,
            T::Gray(_) | T::RGB(_) => return Err(unsupported("unsupported TIFF bit depth")),
            T::RGBA(8) | T::GrayA(8) | T::RGBA(_) | T::GrayA(_) => return Err(unsupported("TIFF alpha is not supported")),
            T::Palette(8) | T::Palette(_) => return Err(unsupported("TIFF palette is not supported")),
            _ => return Err(unsupported("unsupported TIFF color type")),
        };
        return Ok(DecodedImage { width: w, height: h, color, pixels: Vec::new() });
    }
    let (img, _) = tiff_decode(data, false)?;
    Ok(img.unwrap())
}

// ---------- JPEG 2000 ----------

fn decode_jp2_info(data: &[u8]) -> Result<ImageInfo, ImgError> {
    // Must be JP2 container, not raw codestream.
    if !data.starts_with(&[0x00, 0x00, 0x00, 0x0C, 0x6A, 0x50, 0x20, 0x20, 0x0D, 0x0A, 0x87, 0x0A]) {
        return Err(unsupported("only JP2 container is supported"));
    }
    let img = hayro_jpeg2000::Image::new(data, &hayro_jpeg2000::DecodeSettings::default())
        .map_err(|e| ImgError::DecodeFailed(format!("jp2: {e}")))?;
    let w = img.width();
    let h = img.height();
    let depth = img.original_bit_depth();
    if depth != 8 && depth != 16 {
        return Err(unsupported("unsupported JPEG 2000 bit depth"));
    }
    use hayro_jpeg2000::ColorSpace as CS;
    let color = match img.color_space() {
        CS::Gray => ColorFormat::Gray,
        CS::RGB => ColorFormat::Rgb,
        _ => return Err(unsupported("unsupported JPEG 2000 color space")),
    };
    if img.has_alpha() {
        return Err(unsupported("JPEG 2000 alpha is not supported"));
    }
    Ok(ImageInfo { format: ImgFormat::Jpeg2000, width: w, height: h, color_format: color, bit_depth: depth })
}

fn decode_jp2(data: &[u8], _info_only: bool) -> Result<DecodedImage, ImgError> {
    let info = decode_jp2_info(data)?;
    if info.bit_depth != 8 {
        return Err(unsupported("only 8-bit JPEG 2000 is supported for inference"));
    }
    let img = hayro_jpeg2000::Image::new(data, &hayro_jpeg2000::DecodeSettings::default())
        .map_err(|e| ImgError::DecodeFailed(format!("jp2: {e}")))?;
    let mut ctx = hayro_jpeg2000::DecoderContext::default();
    let decoded = img.decode(&mut ctx).map_err(|e| ImgError::DecodeFailed(format!("jp2 decode: {e}")))?;
    let pixels = decoded.data_u8().map_err(|_| ImgError::DecodeFailed("jp2 cancelled".into()))?;
    let expected = info.width as usize * info.height as usize * info.color_format.channels();
    if pixels.len() < expected {
        return Err(ImgError::DecodeFailed("jp2 pixel buffer too short".into()));
    }
    Ok(DecodedImage {
        width: info.width,
        height: info.height,
        color: info.color_format,
        pixels: pixels[..expected].to_vec(),
    })
}

// ---------- Export image validation (annotation-export §3.2) ----------

pub fn validate_export_image(data: &[u8], ext: &str) -> Result<ImageInfo, ImgError> {
    let actual = detect_format(data).ok_or_else(|| ImgError::Unrecognized("unrecognized".into()))?;
    let allowed_exts: &[&str] = match actual {
        ImgFormat::Png => &["png"],
        ImgFormat::Jpeg => &["jpg", "jpeg"],
        ImgFormat::Webp => &["webp"],
        ImgFormat::Bmp => &["bmp"],
        ImgFormat::Tiff => &["tif", "tiff"],
        ImgFormat::Jpeg2000 => &["jp2"],
    };
    if !allowed_exts.contains(&ext) {
        return Err(ImgError::FormatInvalid(format!(
            "extension `{ext}` does not match content format {}",
            actual.as_str()
        )));
    }
    match actual {
        ImgFormat::Png => {
            let mut dec = png::Decoder::new(Cursor::new(data));
            dec.set_transformations(png::Transformations::normalize_to_color8());
            let reader = dec.read_info().map_err(|e| ImgError::DecodeFailed(format!("png: {e}")))?;
            let info = reader.info();
            if info.bit_depth == png::BitDepth::Sixteen {
                return Err(unsupported("16-bit PNG is not supported"));
            }
            if info.animation_control.is_some() {
                return Err(unsupported("APNG is not supported"));
            }
            match info.color_type {
                png::ColorType::Rgb => {}
                png::ColorType::Grayscale => {}
                png::ColorType::Indexed => return Err(unsupported("PNG palette is not supported")),
                png::ColorType::Rgba | png::ColorType::GrayscaleAlpha => {
                    return Err(unsupported("PNG alpha is not supported"))
                }
            }
            let (w, h) = info.size();
            Ok(ImageInfo {
                format: actual,
                width: w,
                height: h,
                color_format: if info.color_type == png::ColorType::Grayscale { ColorFormat::Gray } else { ColorFormat::Rgb },
                bit_depth: 8,
            })
        }
        ImgFormat::Jpeg => {
            let img = decode_jpeg(data, true)?;
            // Reject EXIF/TIFF orientation tag != 1 for export.
            if let Some(o) = read_jpeg_orientation(data) {
                if o != 1 {
                    return Err(unsupported("JPEG orientation tag is not supported for export"));
                }
            }
            Ok(ImageInfo { format: actual, width: img.width, height: img.height, color_format: img.color, bit_depth: 8 })
        }
        ImgFormat::Webp => {
            // export: alpha must be rejected
            check_webp_no_alpha(data)?;
            let img = decode_webp(data, true)?;
            Ok(ImageInfo { format: actual, width: img.width, height: img.height, color_format: ColorFormat::Rgb, bit_depth: 8 })
        }
        ImgFormat::Bmp => {
            // Export allows 8-bit gray palette or RGB 24; 32-bit and color palette rejected.
            if data.len() < 54 {
                return Err(ImgError::DecodeFailed("short BMP".into()));
            }
            let bpp = u16::from_le_bytes([data[28], data[29]]);
            let dib_size = u32::from_le_bytes([data[14], data[15], data[16], data[17]]) as usize;
            if bpp == 32 {
                return Err(unsupported("32-bit BMP is not supported for export"));
            }
            if bpp == 8 {
                let colors_used = u32::from_le_bytes([data[46], data[47], data[48], data[49]]);
                let n = if colors_used == 0 { 256usize } else { colors_used as usize };
                let po = 14 + dib_size;
                let mut gray = true;
                for i in 0..n {
                    let o = po + i * 4;
                    if o + 3 > data.len() {
                        return Err(ImgError::DecodeFailed("BMP palette truncated".into()));
                    }
                    if data[o] != data[o + 1] || data[o + 1] != data[o + 2] {
                        gray = false;
                        break;
                    }
                }
                if !gray {
                    return Err(unsupported("BMP color palette is not supported for export"));
                }
            }
            let img = decode_bmp(data, true)?;
            Ok(ImageInfo { format: actual, width: img.width, height: img.height, color_format: img.color, bit_depth: 8 })
        }
        ImgFormat::Tiff => {
            let mut dec = tiff::decoder::Decoder::new(Cursor::new(data))
                .map_err(|e| ImgError::DecodeFailed(format!("tiff: {e}")))?;
            if dec.more_images() {
                return Err(unsupported("multi-page TIFF is not supported"));
            }
            let comp = dec.find_tag_unsigned::<u16>(Tag::Compression).ok().flatten().unwrap_or(1);
            if !matches!(comp, 1 | 5 | 8 | 0x8005) {
                return Err(unsupported("unsupported TIFF compression"));
            }
            let (w, h) = dec.dimensions().map_err(|e| ImgError::DecodeFailed(format!("tiff dims: {e}")))?;
            let ct = dec.colortype().map_err(|e| ImgError::DecodeFailed(format!("tiff color: {e}")))?;
            use tiff::ColorType as T;
            let (color, bit_depth) = match ct {
                T::Gray(8) => (ColorFormat::Gray, 8),
                T::Gray(16) => (ColorFormat::Gray, 16),
                T::RGB(8) => (ColorFormat::Rgb, 8),
                T::Gray(_) | T::RGB(_) => return Err(unsupported("unsupported TIFF bit depth")),
                T::RGBA(_) | T::GrayA(_) => return Err(unsupported("TIFF alpha is not supported")),
                T::Palette(_) => return Err(unsupported("TIFF palette is not supported")),
                _ => return Err(unsupported("unsupported TIFF color type")),
            };
            // WhiteIsZero 16-bit gray is rejected for export; for 8-bit, must be MinIsBlack.
            let photo = dec.find_tag_unsigned::<u16>(Tag::PhotometricInterpretation).ok().flatten().unwrap_or(1);
            if color == ColorFormat::Gray && photo == 0 {
                return Err(unsupported("TIFF WhiteIsZero is not supported for export"));
            }
            let orientation = dec.find_tag_unsigned::<u16>(Tag::Orientation).ok().flatten().unwrap_or(1);
            if orientation != 1 {
                return Err(unsupported("TIFF orientation tag is not supported for export"));
            }
            if color == ColorFormat::Gray && bit_depth == 16 && photo != 1 {
                return Err(unsupported("TIFF WhiteIsZero is not supported for export"));
            }
            Ok(ImageInfo { format: actual, width: w, height: h, color_format: color, bit_depth })
        }
        ImgFormat::Jpeg2000 => {
            let info = decode_jp2_info_for_export(data)?;
            Ok(info)
        }
    }
}

fn decode_jp2_info_for_export(data: &[u8]) -> Result<ImageInfo, ImgError> {
    // Reject alpha via JP2 header inspection and 16-bit lossy via codestream markers.
    if has_jp2_alpha(data) {
        return Err(unsupported("JPEG 2000 alpha is not supported"));
    }
    let info = decode_jp2_info(data)?;
    // Palette check
    if jp2_has_palette(data) {
        return Err(unsupported("JPEG 2000 palette is not supported"));
    }
    if info.bit_depth == 16 {
        // 16-bit must be lossless (reversible 5-3 wavelet): check COD transform byte (bit 0 of decomposition levels byte: 0=9-7 irreversible, 1=5-3 reversible)
        if !jp2_is_reversible(data) {
            return Err(unsupported("16-bit JPEG 2000 must be lossless"));
        }
    }
    Ok(info)
}

fn jp2_boxes(data: &[u8]) -> Vec<(&[u8], &[u8])> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos + 8 <= data.len() {
        let len = u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
        let typ = &data[pos + 4..pos + 8];
        let (header, box_len) = if len == 0 {
            (8usize, data.len() - pos)
        } else if len == 1 {
            if pos + 16 > data.len() {
                break;
            }
            let l = u64::from_be_bytes(data[pos + 8..pos + 16].try_into().unwrap()) as usize;
            (16usize, l)
        } else {
            (8usize, len)
        };
        if box_len < header || pos + box_len > data.len() {
            break;
        }
        out.push((typ, &data[pos + header..pos + box_len]));
        pos += box_len;
    }
    out
}

fn jp2_ihdr(data: &[u8]) -> Option<&[u8]> {
    for (typ, payload) in jp2_boxes(data) {
        if typ == b"jp2h" {
            for (t2, p2) in jp2_boxes(payload) {
                if t2 == b"ihdr" && p2.len() >= 14 {
                    return Some(p2);
                }
            }
        }
    }
    None
}

fn jp2_has_palette(data: &[u8]) -> bool {
    for (typ, payload) in jp2_boxes(data) {
        if typ == b"jp2h" {
            for (t2, _) in jp2_boxes(payload) {
                if t2 == b"pclr" {
                    return true;
                }
            }
        }
    }
    false
}

fn has_jp2_alpha(data: &[u8]) -> bool {
    if let Some(ihdr) = jp2_ihdr(data) {
        let nc = u16::from_be_bytes([ihdr[8], ihdr[9]]);
        // Check colr box + cdef for alpha, but simpler heuristic: nc==4 with RGB = alpha or CMYK; nc==2 with gray.
        if nc == 2 || nc == 4 {
            // 4 could be CMYK (no alpha); check colr enumerated color space
        }
    }
    // Check cdef channel definitions for opacity (type 1 or 2)
    for (typ, payload) in jp2_boxes(data) {
        if typ == b"jp2h" {
            for (t2, p2) in jp2_boxes(payload) {
                if t2 == b"cdef" && p2.len() >= 2 {
                    let n = u16::from_be_bytes([p2[0], p2[1]]) as usize;
                    for i in 0..n {
                        let o = 2 + i * 6;
                        if o + 6 <= p2.len() {
                            let ctyp = u16::from_be_bytes([p2[o + 4], p2[o + 5]]);
                            if ctyp == 1 || ctyp == 2 {
                                return true;
                            }
                        }
                    }
                }
            }
        }
    }
    false
}

fn jp2_is_reversible(data: &[u8]) -> bool {
    // Find jp2c box -> codestream -> COD marker (0xFF52) -> SGcod (2 bytes) + SPcod: first byte = numdecomp, next byte bit0 = transformation (1=5-3 reversible).
    let mut codestream: Option<&[u8]> = None;
    for (typ, payload) in jp2_boxes(data) {
        if typ == b"jp2c" {
            codestream = Some(payload);
            break;
        }
    }
    let Some(cs) = codestream else { return false };
    let mut pos = 2usize; // skip SOC FF4F
    while pos + 4 <= cs.len() {
        if cs[pos] != 0xFF {
            pos += 1;
            continue;
        }
        let marker = u16::from_be_bytes([cs[pos], cs[pos + 1]]);
        if marker == 0xFF52 {
            // Lcod(2) at pos+2, Scod at +4, progression at +5 (1), numlayers 2 bytes (+6,+7), mct (+8), then SPcod: ndeco (+9), cbw(+10), cbh(+11), style(+12), transform(+13)
            let base = pos + 2;
            if base + 14 <= cs.len() {
                let transform = cs[base + 11];
                return transform & 0x01 == 1;
            }
            return false;
        }
        if marker == 0xFF90 || marker == 0xFF93 || marker == 0xFFD9 {
            break;
        }
        if pos + 4 > cs.len() {
            break;
        }
        let len = u16::from_be_bytes([cs[pos + 2], cs[pos + 3]]) as usize;
        if len < 2 {
            break;
        }
        pos += 2 + len;
    }
    false
}

// ---------- Orientation reading (for export validation and public helpers) ----------

pub fn read_orientation(data: &[u8]) -> u8 {
    match detect_format(data) {
        Some(ImgFormat::Jpeg) => read_jpeg_orientation(data).unwrap_or(1),
        Some(ImgFormat::Tiff) => read_tiff_orientation(data).unwrap_or(1),
        Some(ImgFormat::Png) => read_png_orientation(data).unwrap_or(1),
        Some(ImgFormat::Webp) => read_webp_orientation(data).unwrap_or(1),
        _ => 1,
    }
}

fn read_jpeg_orientation(data: &[u8]) -> Option<u8> {
    let mut pos = 2usize;
    while pos + 4 <= data.len() {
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
        if marker == 0x01 || (0xD0..=0xD7).contains(&marker) {
            continue;
        }
        if pos + 2 > data.len() {
            break;
        }
        let seg_len = u16::from_be_bytes([data[pos], data[pos + 1]]) as usize;
        if seg_len < 2 || seg_len > data.len() - pos {
            break;
        }
        let payload = &data[pos + 2..pos + seg_len];
        if marker == 0xE1 && payload.len() >= 6 && &payload[..6] == b"Exif\0\0" {
            return read_tiff_orientation(&payload[6..]);
        }
        pos += seg_len;
    }
    None
}

fn read_tiff_orientation(data: &[u8]) -> Option<u8> {
    if data.len() < 8 {
        return None;
    }
    let le = data[0] == b'I' && data[1] == b'I';
    let be = data[0] == b'M' && data[1] == b'M';
    if !le && !be {
        return None;
    }
    let u16_at = |o: usize| -> Option<u16> {
        if o + 2 > data.len() {
            return None;
        }
        Some(if le { u16::from_le_bytes([data[o], data[o + 1]]) } else { u16::from_be_bytes([data[o], data[o + 1]]) })
    };
    let u32_at = |o: usize| -> Option<u32> {
        if o + 4 > data.len() {
            return None;
        }
        Some(if le {
            u32::from_le_bytes([data[o], data[o + 1], data[o + 2], data[o + 3]])
        } else {
            u32::from_be_bytes([data[o], data[o + 1], data[o + 2], data[o + 3]])
        })
    };
    let u64_at = |o: usize| -> Option<u64> {
        if o + 8 > data.len() {
            return None;
        }
        let mut b = [0u8; 8];
        b.copy_from_slice(&data[o..o + 8]);
        Some(if le { u64::from_le_bytes(b) } else { u64::from_be_bytes(b) })
    };
    match u16_at(2)? {
        42 => {
            let off = u32_at(4)? as usize;
            if off + 2 > data.len() {
                return None;
            }
            let count = u16_at(off)? as usize;
            let mut pos = off + 2;
            for _ in 0..count {
                if pos + 12 > data.len() {
                    return None;
                }
                if u16_at(pos)? == 274 {
                    let typ = u16_at(pos + 2)?;
                    let cnt = u32_at(pos + 4)?;
                    if cnt == 0 {
                        return None;
                    }
                    let val = match typ {
                        3 => u16_at(pos + 8)? as u32,
                        4 => u32_at(pos + 8)?,
                        _ => return None,
                    };
                    return u8::try_from(val).ok();
                }
                pos += 12;
            }
            None
        }
        43 => {
            if data.len() < 16 || u16_at(4)? != 8 || u16_at(6)? != 0 {
                return None;
            }
            let off = u64_at(8)? as usize;
            if off + 8 > data.len() {
                return None;
            }
            let count = u64_at(off)? as usize;
            let mut pos = off + 8;
            for _ in 0..count {
                if pos + 20 > data.len() {
                    return None;
                }
                if u16_at(pos)? == 274 {
                    let typ = u16_at(pos + 2)?;
                    let val = match typ {
                        3 => u16_at(pos + 12)? as u32,
                        4 => u32_at(pos + 12)?,
                        _ => return None,
                    };
                    return u8::try_from(val).ok();
                }
                pos += 20;
            }
            None
        }
        _ => None,
    }
}

fn read_png_orientation(data: &[u8]) -> Option<u8> {
    let mut pos = 8usize;
    while pos + 12 <= data.len() {
        let len = u32::from_be_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]) as usize;
        if len > data.len() - pos - 12 {
            return None;
        }
        let chunk = &data[pos + 4..pos + 8];
        if chunk == b"eXIf" {
            let mut payload = &data[pos + 8..pos + 8 + len];
            if payload.len() >= 6 && &payload[..6] == b"Exif\0\0" {
                payload = &payload[6..];
            }
            return read_tiff_orientation(payload);
        }
        if chunk == b"IEND" {
            break;
        }
        pos += 12 + len;
    }
    None
}

fn read_webp_orientation(data: &[u8]) -> Option<u8> {
    if data.len() < 12 || &data[0..4] != b"RIFF" || &data[8..12] != b"WEBP" {
        return None;
    }
    let riff_size = u32::from_le_bytes([data[4], data[5], data[6], data[7]]) as usize;
    if riff_size < 4 || riff_size > data.len() - 8 {
        return None;
    }
    let limit = 8 + riff_size;
    let mut pos = 12usize;
    while pos + 8 <= limit {
        let kind = &data[pos..pos + 4];
        let size = u32::from_le_bytes([data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]]) as usize;
        pos += 8;
        if size > limit - pos {
            return None;
        }
        let mut payload = &data[pos..pos + size];
        pos += size;
        if size % 2 == 1 {
            pos += 1;
        }
        if kind == b"EXIF" {
            if payload.len() >= 6 && &payload[..6] == b"Exif\0\0" {
                payload = &payload[6..];
            }
            return read_tiff_orientation(payload);
        }
    }
    None
}

/// Apply EXIF orientation transform to pixels (for export-side use / conformance).
pub fn apply_orientation(img: &DecodedImage, orientation: u8) -> DecodedImage {
    if !(2..=8).contains(&orientation) {
        return img.clone();
    }
    let sw = img.width as usize;
    let sh = img.height as usize;
    let ch = img.color.channels();
    let (dw, dh) = if orientation >= 5 { (sh, sw) } else { (sw, sh) };
    let mut out = vec![0u8; dw * dh * ch];
    let reverse_first = matches!(orientation, 2 | 3 | 7 | 8);
    let reverse_second = matches!(orientation, 3 | 4 | 6 | 7);
    if orientation < 5 {
        for y in 0..dh {
            let sy = if reverse_second { sh - 1 - y } else { y };
            for x in 0..dw {
                let sx = if reverse_first { sw - 1 - x } else { x };
                let di = (y * dw + x) * ch;
                let si = (sy * sw + sx) * ch;
                out[di..di + ch].copy_from_slice(&img.pixels[si..si + ch]);
            }
        }
    } else {
        for y in 0..dh {
            for x in 0..dw {
                let mut r = x;
                if reverse_second {
                    r = sh - 1 - x;
                }
                let c = if reverse_first { sw - 1 - y } else { y };
                let di = (y * dw + x) * ch;
                let si = (r * sw + c) * ch;
                out[di..di + ch].copy_from_slice(&img.pixels[si..si + ch]);
            }
        }
    }
    DecodedImage { width: dw as u32, height: dh as u32, color: img.color, pixels: out }
}

pub fn check_encoded_for_infer(data: &[u8], declared: Option<ImgFormat>) -> CResult<DecodedImage> {
    decode_encoded(data, declared).map_err(|e| {
        CErr::new(crate::err::Code::InputMismatch, format!("encoded image: {}", e.message()))
    })
}

// silence unused trait import warning for Read
#[allow(dead_code)]
fn _read_use<R: Read>(_r: R) {}

fn check_webp_no_alpha(data: &[u8]) -> Result<(), ImgError> {
    if data.len() < 12 || &data[0..4] != b"RIFF" || &data[8..12] != b"WEBP" {
        return Err(ImgError::DecodeFailed("invalid webp".into()));
    }
    let mut pos = 12usize;
    while pos + 8 <= data.len() {
        let fourcc = &data[pos..pos + 4];
        let size = u32::from_le_bytes([data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]]) as usize;
        let payload_start = pos + 8;
        if payload_start + size > data.len() {
            return Err(ImgError::DecodeFailed("truncated webp chunk".into()));
        }
        let payload = &data[payload_start..payload_start + size];
        if fourcc == b"VP8X" && payload.len() >= 4 {
            let flags = payload[0];
            if flags & 0x02 != 0 {
                return Err(unsupported("animated WebP is not supported"));
            }
            if flags & 0x10 != 0 {
                return Err(unsupported("WebP alpha is not supported for export"));
            }
        }
        if fourcc == b"ANIM" || fourcc == b"ANMF" {
            return Err(unsupported("animated WebP is not supported"));
        }
        if fourcc == b"ALPH" {
            return Err(unsupported("WebP alpha is not supported for export"));
        }
        if fourcc == b"VP8L" && payload.len() >= 5 {
            if payload[0] != 0x2f {
                return Err(ImgError::DecodeFailed("bad VP8L signature".into()));
            }
            let bits = u32::from_le_bytes([payload[1], payload[2], payload[3], payload[4]]);
            if (bits >> 28) & 1 == 1 {
                return Err(unsupported("WebP alpha is not supported for export"));
            }
        }
        pos = payload_start + size;
        if size % 2 == 1 {
            pos += 1;
        }
    }
    Ok(())
}
