//! Column-major mask RLE encode/decode (inference-protocol §4.2).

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
