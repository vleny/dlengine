//! Encoded image detection, validation and 8-bit pixel decoding (inference-protocol §3.2).

use crate::manifest::ColorFormat;
use std::io::Cursor;
use tiff::tags::Tag;

/// Maximum decoded image dimension per axis (matches the protocol frame limit).
pub const MAX_DECODED_DIM: u32 = 65_536;
/// Maximum decoded pixel bytes (8-bit, compact) per image (matches the item payload limit).
pub const MAX_DECODED_BYTES: u64 = 134_217_728;
/// Loose upper bound for a decoder's internal frame buffer before the final alpha/color
/// conversion strips it down to the protocol pixel payload.
const MAX_DECODER_BUFFER_BYTES: u64 = 512 * 1024 * 1024;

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

/// Loose upper bound for a decoder's internal frame buffer before the final alpha/color
/// conversion strips it down to the protocol pixel payload.
fn check_alloc(width: u32, height: u32, buffer_channels: usize, pixel_channels: usize) -> Result<(), ImgError> {
    if width == 0 || height == 0 || width > MAX_DECODED_DIM || height > MAX_DECODED_DIM {
        return Err(ImgError::DecodeFailed("decoded image dimensions out of range".into()));
    }
    let pixels = width as u64 * height as u64;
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
        ImgFormat::Jpeg => decode_jpeg(data),
        ImgFormat::Png => decode_png(data),
        ImgFormat::Webp => decode_webp(data),
        ImgFormat::Bmp => decode_bmp(data),
        ImgFormat::Tiff => decode_tiff(data),
        ImgFormat::Jpeg2000 => decode_jp2(data),
    }
}

// ---------- JPEG ----------

fn decode_jpeg(data: &[u8]) -> Result<DecodedImage, ImgError> {
    use zune_jpeg::zune_core::options::DecoderOptions;
    // Parse SOF header for component count/depth to reject CMYK / 12-bit / lossless.
    let components = check_jpeg_sof(data)?;
    let is_gray = components == 1;
    use zune_jpeg::zune_core::colorspace::ColorSpace;
    let out_cs = if is_gray { ColorSpace::Luma } else { ColorSpace::RGB };
    let options = DecoderOptions::default()
        .set_strict_mode(false)
        .set_max_width(MAX_DECODED_DIM as usize)
        .set_max_height(MAX_DECODED_DIM as usize)
        .jpeg_set_out_colorspace(out_cs);
    let mut dec = zune_jpeg::JpegDecoder::new_with_options(zune_jpeg::zune_core::bytestream::ZCursor::new(data), options);
    dec.decode_headers().map_err(|e| ImgError::DecodeFailed(format!("jpeg header: {e}")))?;
    let (w, h) = dec.dimensions().ok_or_else(|| ImgError::DecodeFailed("jpeg dimensions missing".into()))?;
    let color = if is_gray { ColorFormat::Gray } else { ColorFormat::Rgb };
    check_alloc(w as u32, h as u32, color.channels(), color.channels())?;
    let pixels = dec.decode().map_err(|e| ImgError::DecodeFailed(format!("jpeg decode: {e}")))?;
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
                // Baseline (C0) and progressive (C2) only; extended sequential (C1), arithmetic
                // (C9..CB) and lossless variants are rejected as unsupported.
                if matches!(marker, 0xC1 | 0xC9 | 0xCA | 0xCB) {
                    return Err(unsupported("unsupported JPEG variant"));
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

fn decode_png(data: &[u8]) -> Result<DecodedImage, ImgError> {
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
    let buf_size = reader.output_buffer_size().ok_or_else(|| ImgError::DecodeFailed("png buffer size".into()))?;
    // Validate dimensions and the full decoder output buffer before allocating it.
    check_alloc(w, h, logical.channels(), logical.channels())?;
    if buf_size as u64 > MAX_DECODER_BUFFER_BYTES {
        return Err(ImgError::TooLarge("decoded image exceeds decoder memory limit".into()));
    }
    let mut buf = vec![0u8; buf_size];
    let out = reader.next_frame(&mut buf).map_err(|e| ImgError::DecodeFailed(format!("png decode: {e}")))?;
    let pixels = match out.color_type {
        png::ColorType::Rgb => buf[..out.buffer_size()].to_vec(),
        png::ColorType::Rgba => {
            let mut v = Vec::with_capacity(w as usize * h as usize * 3);
            let (chunks, _) = buf[..out.buffer_size()].as_chunks::<4>();
            for px in chunks {
                v.extend_from_slice(&px[..3]);
            }
            v
        }
        png::ColorType::Grayscale => buf[..out.buffer_size()].to_vec(),
        png::ColorType::GrayscaleAlpha => {
            let mut v = Vec::with_capacity(w as usize * h as usize);
            let (chunks, _) = buf[..out.buffer_size()].as_chunks::<2>();
            for px in chunks {
                v.push(px[0]);
            }
            v
        }
        png::ColorType::Indexed => return Err(ImgError::DecodeFailed("indexed png not expanded".into())),
    };
    Ok(DecodedImage { width: w, height: h, color: logical, pixels })
}

// ---------- WebP ----------

fn decode_webp(data: &[u8]) -> Result<DecodedImage, ImgError> {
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
        if fourcc == b"VP8L" && payload.len() >= 5 && payload[0] != 0x2f {
            return Err(ImgError::DecodeFailed("bad VP8L signature".into()));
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
    // The lossless path may internally buffer RGBA; validate dimensions and that buffer before
    // the decoder allocates it.
    check_alloc(w, h, 4, 3)?;
    if has_alpha {
        let mut buf = vec![0u8; w as usize * h as usize * 4];
        image::ImageDecoder::read_image(dec, &mut buf).map_err(|e| ImgError::DecodeFailed(format!("webp decode: {e}")))?;
        let mut rgb = Vec::with_capacity(w as usize * h as usize * 3);
        let (chunks, _) = buf.as_chunks::<4>();
        for px in chunks {
            rgb.extend_from_slice(&px[..3]);
        }
        return Ok(DecodedImage { width: w, height: h, color: ColorFormat::Rgb, pixels: rgb });
    }
    let mut buf = vec![0u8; w as usize * h as usize * 3];
    image::ImageDecoder::read_image(dec, &mut buf).map_err(|e| ImgError::DecodeFailed(format!("webp decode: {e}")))?;
    Ok(DecodedImage { width: w, height: h, color: ColorFormat::Rgb, pixels: buf })
}

// ---------- BMP ----------

fn decode_bmp(data: &[u8]) -> Result<DecodedImage, ImgError> {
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
    check_alloc(width as u32, height, color.channels(), color.channels())?;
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

fn tiff_decoder(data: &[u8]) -> Result<tiff::decoder::Decoder<Cursor<&[u8]>>, ImgError> {
    let mut limits = tiff::decoder::Limits::default();
    limits.decoding_buffer_size = MAX_DECODED_BYTES as usize;
    let dec = tiff::decoder::Decoder::new(Cursor::new(data))
        .map_err(|e| ImgError::DecodeFailed(format!("tiff: {e}")))?
        .with_limits(limits);
    Ok(dec)
}

fn decode_tiff(data: &[u8]) -> Result<DecodedImage, ImgError> {
    let mut dec = tiff_decoder(data)?;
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
    let color = match ct {
        T::Gray(8) => ColorFormat::Gray,
        T::Gray(16) => return Err(unsupported("16-bit TIFF is not supported")),
        T::RGB(8) => ColorFormat::Rgb,
        T::Gray(_) | T::RGB(_) => return Err(unsupported("unsupported TIFF bit depth")),
        T::RGBA(8) | T::GrayA(8) | T::RGBA(_) | T::GrayA(_) => return Err(unsupported("TIFF alpha is not supported")),
        T::Palette(8) | T::Palette(_) => return Err(unsupported("TIFF palette is not supported")),
        _ => return Err(unsupported("unsupported TIFF color type")),
    };
    let comp = dec.find_tag_unsigned::<u16>(Tag::Compression).ok().flatten().unwrap_or(1);
    // 1=None, 5=LZW, 8=Deflate, 0x8005=PackBits; others unsupported.
    if !matches!(comp, 1 | 5 | 8 | 0x8005) {
        return Err(unsupported("unsupported TIFF compression"));
    }
    check_alloc(w, h, color.channels(), color.channels())?;
    let res = dec.read_image().map_err(|e| ImgError::DecodeFailed(format!("tiff decode: {e}")))?;
    let mut pixels = match res {
        tiff::decoder::DecodingResult::U8(v) => v,
        _ => return Err(unsupported("unsupported TIFF sample type")),
    };
    let need = w as usize * h as usize * color.channels();
    if pixels.len() < need {
        return Err(ImgError::DecodeFailed("TIFF pixel buffer too short".into()));
    }
    pixels.truncate(need);
    Ok(DecodedImage { width: w, height: h, color, pixels })
}

// ---------- JPEG 2000 ----------

fn decode_jp2_info(data: &[u8]) -> Result<Jp2Info, ImgError> {
    // Must be JP2 container, not raw codestream.
    if !data.starts_with(&[0x00, 0x00, 0x00, 0x0C, 0x6A, 0x50, 0x20, 0x20, 0x0D, 0x0A, 0x87, 0x0A]) {
        return Err(unsupported("only JP2 container is supported"));
    }
    let img = hayro_jpeg2000::Image::new(data, &hayro_jpeg2000::DecodeSettings::default())
        .map_err(|e| ImgError::DecodeFailed(format!("jp2: {e}")))?;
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
        _ => return Err(unsupported("unsupported JPEG 2000 color space")),
    };
    if img.has_alpha() {
        return Err(unsupported("JPEG 2000 alpha is not supported"));
    }
    Ok(Jp2Info { width, height, color_format, bit_depth })
}

struct Jp2Info {
    width: u32,
    height: u32,
    color_format: ColorFormat,
    bit_depth: u8,
}

fn decode_jp2(data: &[u8]) -> Result<DecodedImage, ImgError> {
    let info = decode_jp2_info(data)?;
    if info.bit_depth != 8 {
        return Err(unsupported("only 8-bit JPEG 2000 is supported for inference"));
    }
    let channels = info.color_format.channels();
    // hayro-jpeg2000 decodes each component to an f32 plane before interleaving to u8.
    check_alloc(info.width, info.height, channels * 4, channels)?;
    let img = hayro_jpeg2000::Image::new(data, &hayro_jpeg2000::DecodeSettings::default())
        .map_err(|e| ImgError::DecodeFailed(format!("jp2: {e}")))?;
    let mut ctx = hayro_jpeg2000::DecoderContext::default();
    let decoded = img.decode(&mut ctx).map_err(|e| ImgError::DecodeFailed(format!("jp2 decode: {e}")))?;
    let expected = info.width as usize * info.height as usize * channels;
    let mut pixels = decoded.data_u8().map_err(|_| ImgError::DecodeFailed("jp2 cancelled".into()))?;
    if pixels.len() < expected {
        return Err(ImgError::DecodeFailed("jp2 pixel buffer too short".into()));
    }
    pixels.truncate(expected);
    Ok(DecodedImage {
        width: info.width,
        height: info.height,
        color: info.color_format,
        pixels,
    })
}
