//! Profile decoding: yolov8/yolov11 × detection/classification/segmentation/obb/pose.

use crate::err::{CErr, CResult};
use crate::geom::{self, quad_iou_metrics, quad_metrics, LetterboxGeom, Quad, QuadMetrics};
use crate::manifest::{param_decl, ParamValue, ProfileData, Task};
use crate::manifest::InputSize;
use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, TryReserveError};

#[derive(Debug, Clone, Default)]
pub struct Params {
    pub conf_threshold: Option<f64>,
    pub iou_threshold: f64,
    pub max_det: usize,
    pub agnostic_nms: bool,
}

impl Params {
    pub fn from_effective(m: &BTreeMap<String, ParamValue>, request: &BTreeMap<String, ParamValue>) -> Self {
        let mut p = Params { conf_threshold: None, iou_threshold: 0.5, max_det: 1000, agnostic_nms: false };
        let get = |name: &str| request.get(name).or_else(|| m.get(name));
        if let Some(ParamValue::Number(n)) = get("conf_threshold") {
            p.conf_threshold = Some(*n);
        }
        if let Some(ParamValue::Number(n)) = get("iou_threshold") {
            p.iou_threshold = *n;
        }
        if let Some(ParamValue::Integer(i)) = get("max_det") {
            p.max_det = (*i).max(0) as usize;
        }
        if let Some(ParamValue::Bool(b)) = get("agnostic_nms") {
            p.agnostic_nms = *b;
        }
        p
    }
}

#[derive(Debug, Clone, Default)]
pub struct Kpt {
    pub name: String,
    pub x: f32,
    pub y: f32,
    pub visibility: f32,
}

#[derive(Debug, Clone, Default)]
pub struct Detection {
    pub class_id: i32,
    pub label: String,
    pub score: f32,
    pub bbox: Option<[f32; 4]>,
    pub quad: Option<[f32; 8]>,
    pub mask_rle: Option<Vec<u8>>,
    pub keypoints: Vec<Kpt>,
}

#[derive(Debug, Clone)]
pub struct ClassScore {
    pub class_id: i32,
    pub label: String,
    pub score: f32,
}

#[derive(Debug, Clone, Default)]
pub struct ItemOutput {
    pub detections: Vec<Detection>,
    pub scores: Vec<ClassScore>,
}

/// Tensor data borrowed from a session output, in the model's input/output precision.
/// Decoding converts elements to `f32` on access so FP16 outputs are never copied wholesale.
#[derive(Debug, Clone)]
pub enum TensorData<'a> {
    F32(Cow<'a, [f32]>),
    F16(Cow<'a, [half::f16]>),
}

impl<'a> TensorData<'a> {
    pub fn len(&self) -> usize {
        match self {
            TensorData::F32(d) => d.len(),
            TensorData::F16(d) => d.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn get(&self, index: usize) -> f32 {
        match self {
            TensorData::F32(d) => d[index],
            TensorData::F16(d) => d[index].to_f32(),
        }
    }
}

impl<'a> From<Cow<'a, [f32]>> for TensorData<'a> {
    fn from(data: Cow<'a, [f32]>) -> Self {
        TensorData::F32(data)
    }
}

/// Element read access for the hot detection/OBB scans, which dispatch once on the tensor
/// precision and then run monomorphized slice loops instead of matching the enum per element.
trait Sample: Copy {
    fn to_f32(self) -> f32;
}

impl Sample for f32 {
    #[inline]
    fn to_f32(self) -> f32 {
        self
    }
}

impl Sample for half::f16 {
    #[inline]
    fn to_f32(self) -> f32 {
        half::f16::to_f32(self)
    }
}

/// `best_score`/`best_cls` storage for one anchor per slot, reused per thread up to a bounded
/// number of anchors (8 MiB total) instead of allocating and clearing fresh vectors per item.
#[derive(Default)]
struct DetScratch {
    best_score: Vec<f32>,
    best_cls: Vec<u32>,
}

const DET_SCRATCH_MAX_ANCHORS: usize = 1 << 20;

thread_local! {
    static DET_SCRATCH: std::cell::RefCell<DetScratch> = std::cell::RefCell::new(DetScratch::default());
}

/// Run `f` with `anchors`-long best score/class buffers, borrowed from the bounded thread-local
/// scratch when possible. Reentrant calls and oversized anchor counts use one-off buffers.
fn with_det_scratch<R>(anchors: usize, f: impl FnOnce(&mut [f32], &mut [u32]) -> CResult<R>) -> CResult<R> {
    let mut f = Some(f);
    if anchors <= DET_SCRATCH_MAX_ANCHORS {
        let cached = DET_SCRATCH.with(|cell| {
            let mut scratch = cell.try_borrow_mut().ok()?;
            let DetScratch { best_score, best_cls } = &mut *scratch;
            if best_score.len() < anchors {
                grow_scratch(best_score, anchors).ok()?;
            }
            if best_cls.len() < anchors {
                grow_scratch(best_cls, anchors).ok()?;
            }
            Some(f.take()?(&mut best_score[..anchors], &mut best_cls[..anchors]))
        });
        if let Some(res) = cached {
            return res;
        }
    }
    let mut best_score: Vec<f32> = crate::alloc::with_capacity(anchors).map_err(|_| oom())?;
    best_score.resize(anchors, f32::NEG_INFINITY);
    let mut best_cls: Vec<u32> = crate::alloc::zeroed(anchors).map_err(|_| oom())?;
    f.expect("closure used once")(&mut best_score, &mut best_cls)
}

/// Per-anchor best class scan over the class rows `channels[class_off .. class_off + nc]` of a
/// `[C, A]` channel-major output, matching the original per-anchor class visit order.
/// `best_cls` entries are only meaningful where this call wrote a finite score.
fn scan_best_class<E: Sample>(
    data: &[E],
    base: usize,
    anchors: usize,
    classes: usize,
    class_off: usize,
    best_score: &mut [f32],
    best_cls: &mut [u32],
) {
    best_score.fill(f32::NEG_INFINITY);
    for cl in 0..classes {
        let start = base + (class_off + cl) * anchors;
        let row = &data[start..start + anchors];
        // Anchor-major zipping keeps the per-element best-class update bounds-check free.
        for ((score, cls), &raw) in best_score.iter_mut().zip(best_cls.iter_mut()).zip(row) {
            let s = raw.to_f32();
            if s.is_nan() {
                continue;
            }
            if s > *score {
                *score = s;
                *cls = cl as u32;
            }
        }
    }
}

/// Role -> (shape, tensor data). Data borrows the session output so batched results can be
/// decoded per item without cloning the whole batch tensor.
pub type RawOutputs<'a> = BTreeMap<String, (Vec<usize>, TensorData<'a>)>;

/// Output rank kept inline so the engine's borrowed output view allocates no shape storage.
pub(crate) const INLINE_RANK: usize = 8;

/// Tensor shape with inline storage for ranks up to [`INLINE_RANK`] and a heap fallback beyond.
pub(crate) enum ShapeBuf {
    Inline { dims: [usize; INLINE_RANK], len: u8 },
    Heap(Vec<usize>),
}

impl ShapeBuf {
    pub(crate) fn from_dims(dims: impl ExactSizeIterator<Item = usize>) -> Self {
        if dims.len() <= INLINE_RANK {
            let mut inline = [0usize; INLINE_RANK];
            let mut len = 0usize;
            for (slot, d) in inline.iter_mut().zip(dims) {
                *slot = d;
                len += 1;
            }
            ShapeBuf::Inline { dims: inline, len: len as u8 }
        } else {
            ShapeBuf::Heap(dims.collect())
        }
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[usize] {
        match self {
            ShapeBuf::Inline { dims, len } => &dims[..*len as usize],
            ShapeBuf::Heap(v) => v.as_slice(),
        }
    }
}

/// Borrowed view of one graph output: role borrowed from the manifest binding, data borrowed
/// from the still-alive session outputs, shape stored inline.
pub(crate) struct OutputRef<'r, 'a> {
    pub(crate) role: &'r str,
    pub(crate) data: TensorData<'a>,
    shape: ShapeBuf,
}

impl<'r, 'a> OutputRef<'r, 'a> {
    /// Placeholder for inline array initialization; never visible to lookups.
    pub(crate) const EMPTY: OutputRef<'static, 'static> = OutputRef {
        role: "",
        data: TensorData::F32(Cow::Borrowed(&[])),
        shape: ShapeBuf::Inline { dims: [0; INLINE_RANK], len: 0 },
    };

    pub(crate) fn new(role: &'r str, shape: ShapeBuf, data: TensorData<'a>) -> Self {
        Self { role, data, shape }
    }

    #[inline]
    pub(crate) fn shape(&self) -> &[usize] {
        self.shape.as_slice()
    }
}

struct Cand {
    score: f32,
    class_id: usize,
    anchor: usize,
    bbox: [f32; 4],
    quad: Option<Quad>,
    quad_metrics: Option<QuadMetrics>,
}

fn is_finite_f32(v: f32) -> bool {
    v.is_finite()
}

fn scale_xy(x: f32, y: f32, orig_w: f32, orig_h: f32, g: &LetterboxGeom) -> (f32, f32) {
    let xo = (x - g.left as f32) * orig_w / g.content_w as f32;
    let yo = (y - g.top as f32) * orig_h / g.content_h as f32;
    (xo.clamp(0.0, orig_w), yo.clamp(0.0, orig_h))
}

fn scale_box(b: &[f32; 4], ow: f32, oh: f32, g: &LetterboxGeom) -> [f32; 4] {
    let (x1, y1) = scale_xy(b[0], b[1], ow, oh, g);
    let (x2, y2) = scale_xy(b[2], b[3], ow, oh, g);
    [x1, y1, x2, y2]
}

fn quad_area(q: &Quad) -> f64 {
    let mut s = 0.0;
    for i in 0..4 {
        let a = q[i];
        let b = q[(i + 1) % 4];
        s += a.0 * b.1 - b.0 * a.1;
    }
    s.abs() / 2.0
}

fn iou_xyxy(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let ix1 = a[0].max(b[0]);
    let iy1 = a[1].max(b[1]);
    let ix2 = a[2].min(b[2]);
    let iy2 = a[3].min(b[3]);
    let iw = (ix2 - ix1).max(0.0);
    let ih = (iy2 - iy1).max(0.0);
    let inter = iw * ih;
    let aa = ((a[2] - a[0]) * (a[3] - a[1])).max(0.0);
    let ab = ((b[2] - b[0]) * (b[3] - b[1])).max(0.0);
    let union = aa + ab - inter;
    if union <= 0.0 || !union.is_finite() {
        0.0
    } else {
        inter / union
    }
}

fn oom() -> CErr {
    CErr::new(crate::err::Code::EngineUnavailable, "out of memory decoding model output")
}

/// Element count implied by a tensor shape, or `None` when the product overflows `usize`.
fn shape_len(shape: &[usize]) -> Option<usize> {
    shape.iter().try_fold(1usize, |acc, &d| acc.checked_mul(d))
}

/// Greedy NMS over candidates sorted in final priority order (score desc, anchor asc).
#[cfg(test)]
fn nms(cands: &[Cand], iou_threshold: f32, max_det: usize, agnostic: bool, is_obb: bool) -> Vec<usize> {
    try_nms(cands, iou_threshold, max_det, agnostic, is_obb).expect("nms allocation failed")
}

// Delay hashing for small or heavily suppressed inputs. Bound the auxiliary index independently
// of max_det: each indexed box contributes at most NMS_MAX_CELLS entries, or one overflow entry.
const NMS_BUCKET_AT: usize = 32;
const NMS_GRID_AT: usize = 64;
const NMS_INDEX_LIMIT: usize = 8192;
const NMS_MAX_CELLS: u64 = 16;

fn nms_bounds(c: &Cand) -> [f64; 4] {
    match &c.quad_metrics {
        Some(m) => [m.min_x, m.min_y, m.max_x, m.max_y],
        None => c.bbox.map(f64::from),
    }
}

#[derive(Default)]
struct NmsGrid {
    scale: [f64; 2],
    cells: HashMap<(u16, u16), Vec<usize>>,
    overflow: Vec<usize>,
}

impl NmsGrid {
    // Estimate the two image extents independently from the retained prefix. Later boxes can
    // extend beyond this initial 16 x 16 region; never scan the tail just to size the grid.
    fn new(cands: &[Cand], kept: &[(usize, usize)]) -> Self {
        let (mut width, mut height) = (1.0_f64, 1.0_f64);
        for &(i, _) in kept {
            let [_, _, x, y] = nms_bounds(&cands[i]);
            width = width.max(x);
            height = height.max(y);
        }
        Self { scale: [16.0 / width, 16.0 / height], ..Self::default() }
    }

    fn coverage(&self, cand: &Cand) -> Option<impl Iterator<Item = (u16, u16)>> {
        let [x1, y1, x2, y2] = nms_bounds(cand);
        let [sx, sy] = self.scale;
        let coords = [x1 * sx, y1 * sy, x2 * sx, y2 * sy];
        if x1 > x2 || y1 > y2 || !coords.iter().all(|v| (0.0..=f64::from(u16::MAX)).contains(v)) {
            return None;
        }
        // The same monotone projection on both closed endpoints includes even boundary contacts.
        let [left, top, right, bottom] = coords.map(|v| v as u16);
        if (u64::from(right - left) + 1) * (u64::from(bottom - top) + 1) > NMS_MAX_CELLS {
            return None;
        }
        Some((top..=bottom).flat_map(move |y| (left..=right).map(move |x| (x, y))))
    }

    fn insert(&mut self, cand: &Cand, slot: usize) -> Result<(), TryReserveError> {
        let Some(cells) = self.coverage(cand) else {
            self.overflow.try_reserve(1)?;
            self.overflow.push(slot);
            return Ok(());
        };
        for cell in cells {
            self.cells.try_reserve(1)?;
            let slots = self.cells.entry(cell).or_default();
            slots.try_reserve(1)?;
            slots.push(slot);
        }
        Ok(())
    }
}

#[derive(Default)]
struct NmsBucket {
    // Candidate index and last query index, for deduplication across cells.
    kept: Vec<(usize, usize)>,
    grid: Option<NmsGrid>,
}

impl NmsBucket {
    fn insert(&mut self, cands: &[Cand], i: usize) -> Result<(), TryReserveError> {
        self.kept.try_reserve(1)?;
        self.kept.push((i, 0));
        if let Some(grid) = &mut self.grid {
            grid.insert(&cands[i], self.kept.len() - 1)?;
        } else if self.kept.len() == NMS_GRID_AT && cands.len() - i > NMS_BUCKET_AT {
            let mut grid = NmsGrid::new(cands, &self.kept);
            for (slot, &(j, _)) in self.kept.iter().enumerate() {
                grid.insert(&cands[j], slot)?;
            }
            self.grid = Some(grid);
        }
        Ok(())
    }

    fn suppressed(&mut self, cand: &Cand, query: usize, suppresses: impl Fn(usize) -> bool) -> bool {
        let covered = self.grid.as_ref().and_then(|grid| grid.coverage(cand).map(|cells| (grid, cells)));
        let Some((grid, cells)) = covered else {
            return self.kept.iter().any(|&(j, _)| suppresses(j));
        };
        let hits = cells.filter_map(|cell| grid.cells.get(&cell)).flatten();
        for &slot in grid.overflow.iter().chain(hits) {
            let (j, seen) = &mut self.kept[slot];
            if *seen != query {
                *seen = query;
                if suppresses(*j) {
                    return true;
                }
            }
        }
        false
    }
}

fn try_nms(cands: &[Cand], iou_threshold: f32, max_det: usize, agnostic: bool, is_obb: bool) -> CResult<Vec<usize>> {
    let mut keep = Vec::<usize>::new();
    // keep holds at most max_det entries (plus the single push when max_det is 0), so reserve
    // up front instead of growing one by one; push still keeps a fallible guard.
    keep.try_reserve(cands.len().min(max_det)).map_err(|_| oom())?;
    let mut buckets = HashMap::<usize, NmsBucket>::new();
    let class = |c: &Cand| if agnostic { 0 } else { c.class_id };
    // Only earlier survivors can suppress this candidate. Preserve the argument order of
    // polygon clipping, which is not necessarily symmetric in floating-point arithmetic.
    for (i, cand) in cands.iter().enumerate() {
        let suppresses = |j: usize| {
            let prev = &cands[j];
            let iou = if is_obb {
                match (&prev.quad, &prev.quad_metrics, &cand.quad, &cand.quad_metrics) {
                    (Some(a), Some(ma), Some(b), Some(mb)) => quad_iou_metrics(a, ma, b, mb) as f32,
                    _ => 0.0,
                }
            } else {
                iou_xyxy(&prev.bbox, &cand.bbox)
            };
            iou > iou_threshold
        };
        let suppressed = if buckets.is_empty() {
            keep.iter().any(|&j| class(&cands[j]) == class(cand) && suppresses(j))
        } else {
            buckets.get_mut(&class(cand)).is_some_and(|bucket| bucket.suppressed(cand, i, suppresses))
        };
        if suppressed {
            continue;
        }
        keep.try_reserve(1).map_err(|_| oom())?;
        keep.push(i);
        if keep.len() >= max_det || i + 1 == cands.len() {
            break;
        }

        // A negative threshold can suppress even disjoint boxes. On allocation failure discard
        // the whole optional index, including any partial insertion; keep is always complete.
        let added = if !buckets.is_empty() {
            std::slice::from_ref(&i)
        } else if keep.len() == NMS_BUCKET_AT && iou_threshold >= 0.0 && cands.len() - i > NMS_BUCKET_AT {
            keep.as_slice()
        } else {
            continue;
        };
        for &j in added {
            if keep.len() > NMS_INDEX_LIMIT
                || buckets.try_reserve(1).is_err()
                || buckets.entry(class(&cands[j])).or_default().insert(cands, j).is_err()
            {
                buckets = HashMap::new();
                break;
            }
        }
    }
    Ok(keep)
}


struct DecodeCtx<'a> {
    pd: &'a ProfileData,
    ow: f32,
    oh: f32,
    geom: LetterboxGeom,
    params: &'a Params,
    input_size: InputSize,
}

fn decode_boxes(
    ctx: &DecodeCtx<'_>,
    out: &TensorData<'_>,
    shape: &[usize],
    batch_index: usize,
    nc: usize,
    extra: usize,
) -> CResult<Vec<Cand>> {
    match out {
        TensorData::F32(d) => decode_boxes_typed(ctx, d.as_ref(), shape, batch_index, nc, extra),
        TensorData::F16(d) => decode_boxes_typed(ctx, d.as_ref(), shape, batch_index, nc, extra),
    }
}

fn decode_boxes_typed<E: Sample>(
    ctx: &DecodeCtx<'_>,
    data: &[E],
    shape: &[usize],
    batch_index: usize,
    nc: usize,
    extra: usize,
) -> CResult<Vec<Cand>> {
    // Rank 3: [N, C, A]; C = 4 + nc + extra
    if shape.len() != 3 {
        return Err(CErr::package("outputs", "detections output must be rank 3"));
    }
    let c = 4 + nc + extra;
    if shape[1] != c {
        return Err(CErr::package("outputs", "detections output channels mismatch"));
    }
    let n = shape[0];
    let a = shape[2];
    if batch_index >= n {
        return Err(CErr::bad("batch_index out of range"));
    }
    if shape_len(shape) != Some(data.len()) {
        return Err(CErr::package("outputs", "detections output data length mismatch"));
    }
    let conf = ctx.params.conf_threshold.unwrap_or(0.25) as f32;
    let base = batch_index * c * a;
    // Output is channel-major [C, A]: scan each class row sequentially to find the
    // per-anchor best score, then scan the four box rows sequentially to emit candidates.
    // The per-anchor class visit order is unchanged, so results are bit-identical.
    let mut cands = Vec::new();
    with_det_scratch(a, |best_score, best_cls| {
        scan_best_class(data, base, a, nc, 4, best_score, best_cls);
        let rows = [
            &data[base..base + a],
            &data[base + a..base + 2 * a],
            &data[base + 2 * a..base + 3 * a],
            &data[base + 3 * a..base + 4 * a],
        ];
        for anchor in 0..a {
            // Skip below-threshold anchors before touching the four box rows.
            let best = best_score[anchor];
            if !best.is_finite() || best <= conf {
                continue;
            }
            let cx = rows[0][anchor].to_f32();
            let cy = rows[1][anchor].to_f32();
            let w = rows[2][anchor].to_f32();
            let h = rows[3][anchor].to_f32();
            if !is_finite_f32(cx) || !is_finite_f32(cy) || !is_finite_f32(w) || !is_finite_f32(h) {
                continue;
            }
            if w <= 0.0 || h <= 0.0 {
                continue;
            }
            let best_cls = best_cls[anchor] as usize;
            // xywh -> xyxy in canvas, then restore to original
            let x1 = cx - w / 2.0;
            let y1 = cy - h / 2.0;
            let x2 = cx + w / 2.0;
            let y2 = cy + h / 2.0;
            if !is_finite_f32(x1) || !is_finite_f32(y1) || !is_finite_f32(x2) || !is_finite_f32(y2) {
                continue;
            }
            let restored = scale_box(&[x1, y1, x2, y2], ctx.ow, ctx.oh, &ctx.geom);
            cands.push(Cand {
                score: best,
                class_id: best_cls,
                anchor,
                bbox: restored,
                quad: None,
                quad_metrics: None,
            });
        }
        Ok(())
    })?;
    // sort: score desc, anchor asc
    cands.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.anchor.cmp(&b.anchor)));
    Ok(cands)
}

fn output<'x, 'r, 'a>(outs: &'x [OutputRef<'r, 'a>], role: &str) -> CResult<&'x OutputRef<'r, 'a>> {
    outs.iter()
        .find(|o| o.role == role)
        .ok_or_else(|| CErr::package("bindings", format!("required output role `{role}` missing from graph outputs")))
}

#[allow(clippy::too_many_arguments)]
pub fn decode(
    task: Task,
    pd: &ProfileData,
    params: &Params,
    outs: &RawOutputs<'_>,
    batch_index: usize,
    orig_w: u32,
    orig_h: u32,
    input_size: InputSize,
) -> CResult<ItemOutput> {
    let refs: Vec<OutputRef<'_, '_>> = outs
        .iter()
        .map(|(role, (shape, data))| {
            OutputRef::new(role.as_str(), ShapeBuf::from_dims(shape.iter().copied()), data.clone())
        })
        .collect();
    decode_refs(task, pd, params, &refs, batch_index, orig_w, orig_h, input_size)
}

/// Decode from a borrowed, allocation-free output view (engine hot path).
#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_refs(
    task: Task,
    pd: &ProfileData,
    params: &Params,
    outs: &[OutputRef<'_, '_>],
    batch_index: usize,
    orig_w: u32,
    orig_h: u32,
    input_size: InputSize,
) -> CResult<ItemOutput> {
    let ow = orig_w as f32;
    let oh = orig_h as f32;
    let geom = geom::letterbox_geom(orig_w, orig_h, input_size.width, input_size.height);
    let ctx = DecodeCtx { pd, ow, oh, geom, params, input_size };

    match task {
        Task::Classification => decode_classification(&ctx, outs, batch_index),
        Task::Detection => decode_detection(&ctx, outs, batch_index),
        Task::Segmentation => decode_segmentation(&ctx, outs, batch_index),
        Task::Obb => decode_obb(&ctx, outs, batch_index),
        Task::Pose => decode_pose(&ctx, outs, batch_index),
    }
}

fn decode_classification(
    ctx: &DecodeCtx<'_>,
    outs: &[OutputRef<'_, '_>],
    batch_index: usize,
) -> CResult<ItemOutput> {
    let o = output(outs, "scores")?;
    let (shape, data) = (o.shape(), &o.data);
    match data {
        TensorData::F32(d) => decode_classification_typed(ctx, d.as_ref(), shape, batch_index),
        TensorData::F16(d) => decode_classification_typed(ctx, d.as_ref(), shape, batch_index),
    }
}

fn decode_classification_typed<E: Sample>(
    ctx: &DecodeCtx<'_>,
    data: &[E],
    shape: &[usize],
    batch_index: usize,
) -> CResult<ItemOutput> {
    if shape.len() != 2 {
        return Err(CErr::package("outputs", "scores output must be rank 2"));
    }
    let nc = ctx.pd.labels.len();
    let n = shape[0];
    if shape[1] != nc {
        return Err(CErr::package("outputs", "scores output channels mismatch"));
    }
    if batch_index >= n {
        return Err(CErr::bad("batch_index out of range"));
    }
    if shape_len(shape) != Some(data.len()) {
        return Err(CErr::package("outputs", "scores output data length mismatch"));
    }
    let row_start = batch_index * nc;
    let row = &data[row_start..row_start + nc];
    let label = |i: usize| ctx.pd.labels.get(i).cloned().unwrap_or_default();
    let scores: Vec<ClassScore> = match ctx.params.conf_threshold {
        None => {
            // top-1, tie -> smaller class_id, non-finite scores never win
            let mut best = f32::NEG_INFINITY;
            let mut best_i = 0usize;
            let mut any = false;
            for (i, &raw) in row.iter().enumerate() {
                let s = raw.to_f32();
                if !s.is_finite() {
                    continue;
                }
                if !any || s > best {
                    best = s;
                    best_i = i;
                    any = true;
                }
            }
            if any {
                let mut scores: Vec<ClassScore> = crate::alloc::with_capacity(1).map_err(|_| oom())?;
                scores.push(ClassScore { class_id: best_i as i32, label: label(best_i), score: best });
                scores
            } else {
                Vec::new()
            }
        }
        Some(t) => {
            let t = t as f32;
            // Build the final score list directly with an exact fallible reservation instead of
            // collecting an intermediate `(class_id, score)` vector and growing `scores` by push.
            let passing = row
                .iter()
                .filter(|&&raw| {
                    let s = raw.to_f32();
                    s.is_finite() && s > t
                })
                .count();
            let mut scores: Vec<ClassScore> = crate::alloc::with_capacity(passing).map_err(|_| oom())?;
            for (i, &raw) in row.iter().enumerate() {
                let s = raw.to_f32();
                if s.is_finite() && s > t {
                    scores.push(ClassScore { class_id: i as i32, label: label(i), score: s });
                }
            }
            // score desc, class_id asc; class ids are unique, so the unstable sort keeps the
            // exact order of the former stable sort without a temporary merge buffer.
            scores.sort_unstable_by(|a, b| b.score.total_cmp(&a.score).then(a.class_id.cmp(&b.class_id)));
            scores
        }
    };
    Ok(ItemOutput { detections: vec![], scores })
}

fn decode_detection(
    ctx: &DecodeCtx<'_>,
    outs: &[OutputRef<'_, '_>],
    batch_index: usize,
) -> CResult<ItemOutput> {
    let o = output(outs, "detections")?;
    let (shape, data) = (o.shape(), &o.data);
    let nc = ctx.pd.labels.len();
    let cands = decode_boxes(ctx, data, shape, batch_index, nc, 0)?;
    let keep = try_nms(&cands, ctx.params.iou_threshold as f32, ctx.params.max_det, ctx.params.agnostic_nms, false)?;
    let mut detections = crate::alloc::with_capacity(keep.len()).map_err(|_| oom())?;
    for &i in &keep {
        let c = &cands[i];
        detections.push(Detection {
            class_id: c.class_id as i32,
            label: ctx.pd.labels[c.class_id].clone(),
            score: c.score,
            bbox: Some(c.bbox),
            ..Default::default()
        });
    }
    Ok(ItemOutput { detections, scores: vec![] })
}

fn decode_obb(ctx: &DecodeCtx<'_>, outs: &[OutputRef<'_, '_>], batch_index: usize) -> CResult<ItemOutput> {
    let o = output(outs, "detections")?;
    let (shape, data) = (o.shape(), &o.data);
    match data {
        TensorData::F32(d) => decode_obb_typed(ctx, d.as_ref(), shape, batch_index),
        TensorData::F16(d) => decode_obb_typed(ctx, d.as_ref(), shape, batch_index),
    }
}

fn decode_obb_typed<E: Sample>(
    ctx: &DecodeCtx<'_>,
    data: &[E],
    shape: &[usize],
    batch_index: usize,
) -> CResult<ItemOutput> {
    let nc = ctx.pd.labels.len();
    let c = 8 + nc;
    if shape.len() != 3 || shape[1] != c {
        return Err(CErr::package("outputs", "obb detections output shape mismatch"));
    }
    let n = shape[0];
    let a = shape[2];
    if batch_index >= n {
        return Err(CErr::bad("batch_index out of range"));
    }
    if shape_len(shape) != Some(data.len()) {
        return Err(CErr::package("outputs", "obb detections output data length mismatch"));
    }
    let conf = ctx.params.conf_threshold.unwrap_or(0.25) as f32;
    let base = batch_index * c * a;
    let rows: [&[E]; 8] = std::array::from_fn(|k| &data[base + k * a..base + (k + 1) * a]);
    // Scan class rows sequentially to get each anchor's best score, matching the original
    // per-anchor class visit order.
    let mut cands = Vec::new();
    with_det_scratch(a, |best_score, best_cls| {
        scan_best_class(data, base, a, nc, 8, best_score, best_cls);
        for anchor in 0..a {
            // Skip below-threshold anchors before reading corners or computing the area.
            let best = best_score[anchor];
            if !best.is_finite() || best <= conf {
                continue;
            }
            // corners in canvas
            let mut q: Quad = [(0.0, 0.0); 4];
            let mut ok = true;
            for (k, corner) in q.iter_mut().enumerate() {
                let x = rows[2 * k][anchor].to_f32();
                let y = rows[2 * k + 1][anchor].to_f32();
                if !is_finite_f32(x) || !is_finite_f32(y) {
                    ok = false;
                    break;
                }
                *corner = (x as f64, y as f64);
            }
            if !ok {
                continue;
            }
            if quad_area(&q) <= 0.0 {
                continue;
            }
            let best_cls = best_cls[anchor] as usize;
            // restore each corner + clamp; fill bbox as enclosing box for NMS bookkeeping (unused for OBB)
            let mut rq: Quad = [(0.0, 0.0); 4];
            for (k, corner) in rq.iter_mut().enumerate() {
                let (xo, yo) = scale_xy(q[k].0 as f32, q[k].1 as f32, ctx.ow, ctx.oh, &ctx.geom);
                *corner = (xo as f64, yo as f64);
            }
            let mut bbox = [f32::MAX, f32::MAX, f32::MIN, f32::MIN];
            for p in rq {
                bbox[0] = bbox[0].min(p.0 as f32);
                bbox[1] = bbox[1].min(p.1 as f32);
                bbox[2] = bbox[2].max(p.0 as f32);
                bbox[3] = bbox[3].max(p.1 as f32);
            }
            cands.push(Cand {
                score: best,
                class_id: best_cls,
                anchor,
                bbox,
                quad: Some(rq),
                quad_metrics: Some(quad_metrics(&rq)),
            });
        }
        Ok(())
    })?;
    cands.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.anchor.cmp(&b.anchor)));
    let keep = try_nms(&cands, ctx.params.iou_threshold as f32, ctx.params.max_det, ctx.params.agnostic_nms, true)?;
    let mut detections = crate::alloc::with_capacity(keep.len()).map_err(|_| oom())?;
    for &i in &keep {
        let c = &cands[i];
        let Some(q) = c.quad else { continue };
        detections.push(Detection {
            class_id: c.class_id as i32,
            label: ctx.pd.labels[c.class_id].clone(),
            score: c.score,
            quad: Some([
                q[0].0 as f32, q[0].1 as f32, q[1].0 as f32, q[1].1 as f32, q[2].0 as f32, q[2].1 as f32,
                q[3].0 as f32, q[3].1 as f32,
            ]),
            ..Default::default()
        });
    }
    Ok(ItemOutput { detections, scores: vec![] })
}

fn decode_pose(ctx: &DecodeCtx<'_>, outs: &[OutputRef<'_, '_>], batch_index: usize) -> CResult<ItemOutput> {
    let o = output(outs, "pose_detections")?;
    let (shape, data) = (o.shape(), &o.data);
    let nc = ctx.pd.labels.len();
    let nk = ctx.pd.keypoint_names.len();
    let extra = 3 * nk;
    let cands = decode_boxes(ctx, data, shape, batch_index, nc, extra)?;
    let keep = try_nms(&cands, ctx.params.iou_threshold as f32, ctx.params.max_det, ctx.params.agnostic_nms, false)?;
    // read keypoint channels for kept anchors
    let c = 4 + nc + extra;
    let a = shape[2];
    let base = batch_index * c * a;
    let detections = match data {
        TensorData::F32(d) => pose_detections(ctx, d.as_ref(), base, a, nc, nk, &cands, &keep)?,
        TensorData::F16(d) => pose_detections(ctx, d.as_ref(), base, a, nc, nk, &cands, &keep)?,
    };
    Ok(ItemOutput { detections, scores: vec![] })
}

#[allow(clippy::too_many_arguments)]
fn pose_detections<E: Sample>(
    ctx: &DecodeCtx<'_>,
    data: &[E],
    base: usize,
    a: usize,
    nc: usize,
    nk: usize,
    cands: &[Cand],
    keep: &[usize],
) -> CResult<Vec<Detection>> {
    let at = |ch: usize, anchor: usize| data[base + ch * a + anchor].to_f32();
    let mut detections = crate::alloc::with_capacity(keep.len()).map_err(|_| oom())?;
    for &i in keep {
        let c0 = &cands[i];
        let mut kpts = crate::alloc::with_capacity(nk).map_err(|_| oom())?;
        for k in 0..nk {
            let kx = at(4 + nc + 3 * k, c0.anchor);
            let ky = at(4 + nc + 3 * k + 1, c0.anchor);
            let kv = at(4 + nc + 3 * k + 2, c0.anchor);
            // non-finite coordinates make the keypoint invisible; non-finite visibility -> 0
            let (x, y, visibility) = if kx.is_finite() && ky.is_finite() {
                let (x, y) = scale_xy(kx, ky, ctx.ow, ctx.oh, &ctx.geom);
                (x, y, if kv.is_finite() { kv } else { 0.0 })
            } else {
                (0.0, 0.0, 0.0)
            };
            kpts.push(Kpt { name: ctx.pd.keypoint_names[k].clone(), x, y, visibility });
        }
        detections.push(Detection {
            class_id: c0.class_id as i32,
            label: ctx.pd.labels[c0.class_id].clone(),
            score: c0.score,
            bbox: Some(c0.bbox),
            keypoints: kpts,
            ..Default::default()
        });
    }
    Ok(detections)
}

type BilinearSample = (usize, usize, f32, f32);
type BilinearKey = (usize, usize, usize, usize, Option<(usize, usize, usize, usize)>);

/// Bilinear resize of a f32 grid (half-pixel center, clamp edges) — matches
/// torch.nn.functional.interpolate(align_corners=False) / OpenCV-style center mapping.
/// Sampling tables are keyed by geometry and reused across detections and items.
struct BilinearTable {
    key: BilinearKey,
    xs: Vec<BilinearSample>,
    ys: Vec<BilinearSample>,
}

impl BilinearTable {
    /// `crop = (left, top, cw, ch)` region of the source resampled into `dw x dh`.
    fn new(sw: usize, sh: usize, dw: usize, dh: usize, crop: Option<(usize, usize, usize, usize)>) -> CResult<Self> {
        let (left, top, cw, ch) = crop.unwrap_or((0, 0, sw, sh));
        if dw == 0 || dh == 0 || cw == 0 || ch == 0 {
            return Err(CErr::package("outputs", "invalid spatial dimensions for mask resampling"));
        }
        let mut xs = crate::alloc::with_capacity(dw).map_err(|_| oom())?;
        for i in 0..dw {
            let u = ((i as f64 + 0.5) * cw as f64 / dw as f64 - 0.5)
                .clamp(0.0, (cw as f64 - 1.0).max(0.0));
            let x0 = u.floor() as usize;
            let x1 = (x0 + 1).min(cw - 1);
            let f = (u - x0 as f64) as f32;
            xs.push((x0 + left, x1 + left, f, 1.0 - f));
        }
        let mut ys = crate::alloc::with_capacity(dh).map_err(|_| oom())?;
        for j in 0..dh {
            let v = ((j as f64 + 0.5) * ch as f64 / dh as f64 - 0.5).clamp(0.0, (ch as f64 - 1.0).max(0.0));
            let y0 = v.floor() as usize;
            let y1 = (y0 + 1).min(ch - 1);
            let fy = (v - y0 as f64) as f32;
            ys.push((y0 + top, y1 + top, fy, 1.0 - fy));
        }
        Ok(Self { key: (sw, sh, dw, dh, crop), xs, ys })
    }

    /// Sample row `j` at global columns starting at `left`, writing a local interval.
    #[inline]
    fn row(&self, src: &[f32], sw: usize, j: usize, left: usize, dst: &mut [f32]) {
        let (y0, y1, fy, omy) = self.ys[j];
        let row0 = y0 * sw;
        let row1 = y1 * sw;
        for (i, &(x0, x1, fx, omx)) in self.xs[left..left + dst.len()].iter().enumerate() {
            let p00 = src[row0 + x0];
            let p10 = src[row0 + x1];
            let p01 = src[row1 + x0];
            let p11 = src[row1 + x1];
            let t = p00 * omx + p10 * fx;
            let b = p01 * omx + p11 * fx;
            dst[i] = t * omy + b * fy;
        }
    }
}

/// Bounded per-thread cache of bilinear sampling tables, keyed by geometry.
#[derive(Default)]
struct BilinearCache {
    entries: Vec<BilinearTable>,
}

const BILINEAR_CACHE_MAX_ENTRIES: usize = 8;
const BILINEAR_CACHE_MAX_BYTES: usize = 1 << 20;

thread_local! {
    static BILINEAR_CACHE: std::cell::RefCell<BilinearCache> = std::cell::RefCell::new(BilinearCache::default());
}

/// Approximate bytes held by the cached table for `key`.
fn bilinear_table_bytes(key: BilinearKey) -> usize {
    std::mem::size_of::<BilinearTable>() + (key.2 + key.3) * std::mem::size_of::<BilinearSample>()
}

impl BilinearCache {
    /// Return cached indices for `key_a` and optional `key_b` (the same index when equal),
    /// computing missing tables and evicting oldest entries (never the requested keys) to stay
    /// within the entry/byte bounds. Returns `None` when the requested tables cannot fit
    /// together in the cache budget.
    fn get_or_compute_pair(
        &mut self,
        key_a: BilinearKey,
        key_b: Option<BilinearKey>,
    ) -> CResult<Option<(usize, Option<usize>)>> {
        let same = key_b == Some(key_a);
        let distinct_b = match key_b {
            Some(k) if k != key_a => Some(k),
            _ => None,
        };
        let has_a = self.entries.iter().any(|t| t.key == key_a);
        let has_b = distinct_b.is_some_and(|k| self.entries.iter().any(|t| t.key == k));
        let size_a = if has_a { 0 } else { bilinear_table_bytes(key_a) };
        let size_b = match distinct_b {
            Some(k) if !has_b => bilinear_table_bytes(k),
            _ => 0,
        };
        if size_a + size_b > BILINEAR_CACHE_MAX_BYTES {
            return Ok(None);
        }
        let new_a = if has_a { None } else { Some(BilinearTable::new(key_a.0, key_a.1, key_a.2, key_a.3, key_a.4)?) };
        let new_b = match distinct_b {
            Some(k) if !has_b => Some(BilinearTable::new(k.0, k.1, k.2, k.3, k.4)?),
            _ => None,
        };
        let new_count = usize::from(new_a.is_some()) + usize::from(new_b.is_some());
        let mut total: usize = self.entries.iter().map(|t| bilinear_table_bytes(t.key)).sum();
        while self.entries.len() + new_count > BILINEAR_CACHE_MAX_ENTRIES
            || total + size_a + size_b > BILINEAR_CACHE_MAX_BYTES
        {
            let Some(pos) = self
                .entries
                .iter()
                .position(|t| t.key != key_a && Some(t.key) != distinct_b)
            else {
                break;
            };
            let old = self.entries.remove(pos);
            total -= bilinear_table_bytes(old.key);
        }
        if let Some(t) = new_a {
            self.entries.push(t);
        }
        if let Some(t) = new_b {
            self.entries.push(t);
        }
        let Some(ia) = self.entries.iter().position(|t| t.key == key_a) else { return Ok(None) };
        let ib = match key_b {
            None => None,
            Some(_) if same => Some(ia),
            Some(_) => match self.entries.iter().position(|t| Some(t.key) == distinct_b) {
                Some(i) => Some(i),
                None => return Ok(None),
            },
        };
        Ok(Some((ia, ib)))
    }
}

/// Run `f` with the sampling tables for `key_a` and optional `key_b` (when equal to `key_a`
/// the same table is passed). Tables are cached per thread; oversized tables and reentrant
/// calls compute local tables instead. `f` must not call this function.
fn with_bilinear_tables<R>(
    key_a: BilinearKey,
    key_b: Option<BilinearKey>,
    f: impl FnOnce(&BilinearTable, Option<&BilinearTable>) -> CResult<R>,
) -> CResult<R> {
    let same = key_b == Some(key_a);
    let mut f = Some(f);
    let cached = BILINEAR_CACHE.with(|cell| {
        let mut cache = cell.try_borrow_mut().ok()?;
        let (ia, ib) = match cache.get_or_compute_pair(key_a, key_b) {
            Ok(Some(pair)) => pair,
            Ok(None) => return None,
            Err(e) => return Some(Err(e)),
        };
        let a = &cache.entries[ia];
        let b = ib.map(|i| &cache.entries[i]);
        Some(f.take().expect("closure used once")(a, b))
    });
    if let Some(res) = cached {
        return res;
    }
    let f = f.expect("closure used once");
    let a = BilinearTable::new(key_a.0, key_a.1, key_a.2, key_a.3, key_a.4)?;
    let b = match key_b {
        Some(_) if same => None,
        Some(k) => Some(BilinearTable::new(k.0, k.1, k.2, k.3, k.4)?),
        None => None,
    };
    let b_ref = match key_b {
        None => None,
        Some(_) => Some(b.as_ref().unwrap_or(&a)),
    };
    f(&a, b_ref)
}

/// Reusable segmentation decode buffers, retained per thread up to a bounded size and reused
/// across items and detections instead of being zero-allocated per item.
#[derive(Default)]
struct SegScratch {
    logits: Vec<f32>,
    canvas_rows: [Vec<f32>; 2],
    stripe: Vec<u8>,
}

const SEG_SCRATCH_MAX_BYTES: usize = 16 << 20;
const SEG_STRIPE_MAX_COLS: usize = 64;
const SEG_STRIPE_MAX_BYTES: usize = 256 << 10;

thread_local! {
    static SEG_SCRATCH: std::cell::RefCell<SegScratch> = std::cell::RefCell::new(SegScratch::default());
}

/// Keep the high-water length: each used interval is overwritten before it is read.
fn grow_scratch<T: Clone + Default>(buf: &mut Vec<T>, len: usize) -> CResult<()> {
    if buf.len() < len {
        buf.try_reserve_exact(len - buf.len()).map_err(|_| oom())?;
        buf.resize(len, T::default());
    }
    Ok(())
}

impl SegScratch {
    fn prepare(&mut self, span: usize, cols: usize, rows: usize) -> CResult<()> {
        let pixels = cols.checked_mul(rows).filter(|&n| n <= SEG_STRIPE_MAX_BYTES).ok_or_else(oom)?;
        grow_scratch(&mut self.stripe, pixels)?;
        for row in &mut self.canvas_rows {
            grow_scratch(row, span)?;
        }
        Ok(())
    }

    fn retained_bytes(&self) -> usize {
        let floats = self.logits.capacity() + self.canvas_rows[0].capacity() + self.canvas_rows[1].capacity();
        floats * std::mem::size_of::<f32>() + self.stripe.capacity()
    }
}

/// Inputs for decoding the kept segmentation detections into RLE masks.
struct SegDecode<'a, 'b> {
    ctx: &'a DecodeCtx<'b>,
    data: &'a TensorData<'b>,
    nc: usize,
    nm: usize,
    hm: usize,
    wm: usize,
    ow: usize,
    oh: usize,
    base: usize,
    a: usize,
    cands: &'a [Cand],
    keep: &'a [usize],
    to_canvas: &'a BilinearTable,
    to_orig: &'a BilinearTable,
}

impl SegDecode<'_, '_> {
    fn encode_window(
        &self,
        scratch: &mut SegScratch,
        b: [f32; 4],
        xs: std::ops::Range<usize>,
        ys: std::ops::Range<usize>,
    ) -> CResult<Vec<u8>> {
        let mut rle = geom::WindowRle::new(self.ow, self.oh);
        // A stripe contains complete columns. If even one column exceeds the cap, emit
        // consecutive fragments of that column before moving on to the next one.
        let rows = ys.len().min(SEG_STRIPE_MAX_BYTES);
        let cols = (SEG_STRIPE_MAX_BYTES / rows).min(SEG_STRIPE_MAX_COLS);
        for start in (xs.start..xs.end).step_by(cols) {
            let width = cols.min(xs.end - start);
            let samples = &self.to_orig.xs[start..start + width];
            // Both sample indices are monotone, including the clamped endpoints.
            let left = samples[0].0;
            let span = samples[width - 1].1 - left + 1;
            scratch.prepare(span, width, rows)?;
            let SegScratch { logits, canvas_rows, stripe } = scratch;
            let mut cached = [None; 2];
            for top in (ys.start..ys.end).step_by(rows) {
                let height = rows.min(ys.end - top);
                for y in top..top + height {
                    let (y0, y1, fy, omy) = self.to_orig.ys[y];
                    // Neighbours are equal or adjacent, so distinct rows never share a slot.
                    for r in [y0, y1] {
                        let slot = r % 2;
                        if cached[slot] != Some(r) {
                            self.to_canvas.row(logits, self.wm, r, left, &mut canvas_rows[slot][..span]);
                            cached[slot] = Some(r);
                        }
                    }
                    let row0 = &canvas_rows[y0 % 2];
                    let row1 = &canvas_rows[y1 % 2];
                    let cy = y as f32 + 0.5;
                    for (col, &(x0, x1, fx, omx)) in samples.iter().enumerate() {
                        let p00 = row0[x0 - left];
                        let p10 = row0[x1 - left];
                        let p01 = row1[x0 - left];
                        let p11 = row1[x1 - left];
                        let t = p00 * omx + p10 * fx;
                        let bb = p01 * omx + p11 * fx;
                        let v = t * omy + bb * fy;
                        let cx = (start + col) as f32 + 0.5;
                        // Sigmoid > 0.5 shortcuts: v <= 0 gives exp(-v) >= 1 so the ratio is <= 0.5;
                        // v >= 1e-3 gives a ratio of at least ~0.50025. NaN keeps the original path.
                        let fg = if v <= 0.0 {
                            false
                        } else if v >= 1e-3 {
                            true
                        } else {
                            1.0 / (1.0 + (-v).exp()) > 0.5
                        };
                        stripe[col * height + (y - top)] =
                            u8::from(fg && cx >= b[0] && cx <= b[2] && cy >= b[1] && cy <= b[3]);
                    }
                }
                for (col, pixels) in stripe[..width * height].chunks_exact(height).enumerate() {
                    rle.push_column(start + col, top, pixels.iter().copied()).map_err(|_| oom())?;
                }
            }
        }
        rle.finish().map_err(|_| oom())
    }

    fn run(&self, scratch: &mut SegScratch, proto: &TensorData<'_>) -> CResult<ItemOutput> {
        match (self.data, proto) {
            (TensorData::F32(d), TensorData::F32(p)) => self.run_typed(scratch, d.as_ref(), p.as_ref()),
            (TensorData::F32(d), TensorData::F16(p)) => self.run_typed(scratch, d.as_ref(), p.as_ref()),
            (TensorData::F16(d), TensorData::F32(p)) => self.run_typed(scratch, d.as_ref(), p.as_ref()),
            (TensorData::F16(d), TensorData::F16(p)) => self.run_typed(scratch, d.as_ref(), p.as_ref()),
        }
    }

    fn run_typed<D: Sample, E: Sample>(
        &self,
        scratch: &mut SegScratch,
        data: &[D],
        proto: &[E],
    ) -> CResult<ItemOutput> {
        let SegDecode {
            ctx,
            nc,
            nm,
            hm,
            wm,
            ow,
            oh,
            base,
            a,
            cands,
            keep,
            to_canvas,
            to_orig,
            ..
        } = *self;
        let at = |ch: usize, anchor: usize| data[base + ch * a + anchor].to_f32();
        let mut detections = crate::alloc::with_capacity(keep.len()).map_err(|_| oom())?;
        for &i in keep {
            let cd = &cands[i];
            // Step 5 & 6: sigmoid > 0.5 and restrict to bbox [x1,x2]x[y1,y2] by pixel center.
            // Only pixels whose center lies in the bbox can be foreground; everything else stays 0.
            // Each original pixel is independent, so restricting to that window is bit-identical.
            // A one-pixel margin absorbs f32 rounding in the window bounds; the exact condition is
            // still applied per pixel below.
            let b = cd.bbox;
            let x_lo = (((b[0] - 0.5).floor() as i64).saturating_sub(1)).clamp(0, ow as i64) as usize;
            let x_hi = (((b[2] - 0.5).ceil() as i64).saturating_add(2)).clamp(0, ow as i64) as usize;
            let y_lo = (((b[1] - 0.5).floor() as i64).saturating_sub(1)).clamp(0, oh as i64) as usize;
            let y_hi = (((b[3] - 0.5).ceil() as i64).saturating_add(2)).clamp(0, oh as i64) as usize;
            if x_lo >= x_hi || y_lo >= y_hi {
                let rle = geom::WindowRle::new(ow, oh).finish().map_err(|_| oom())?;
                detections.push(Detection {
                    class_id: cd.class_id as i32,
                    label: ctx.pd.labels[cd.class_id].clone(),
                    score: cd.score,
                    bbox: Some(b),
                    mask_rle: Some(rle),
                    ..Default::default()
                });
                continue;
            }
            // Proto grid cells needed by the window: map the window's original pixels to canvas
            // coordinates and those to proto cells; only this sub-rectangle is combined with the
            // detection coefficients. Same per-cell addition order, so results are bit-identical.
            let (mut px_lo, mut px_hi, mut py_lo, mut py_hi) = (wm, 0usize, hm, 0usize);
            for &(cx0, cx1, _, _) in &to_orig.xs[x_lo..x_hi] {
                for c in [cx0, cx1] {
                    let (p0, p1, _, _) = to_canvas.xs[c];
                    px_lo = px_lo.min(p0).min(p1);
                    px_hi = px_hi.max(p0).max(p1);
                }
            }
            for &(cy0, cy1, _, _) in &to_orig.ys[y_lo..y_hi] {
                for r in [cy0, cy1] {
                    let (p0, p1, _, _) = to_canvas.ys[r];
                    py_lo = py_lo.min(p0).min(p1);
                    py_hi = py_hi.max(p0).max(p1);
                }
            }
            let logits = &mut scratch.logits;
            for py in py_lo..=py_hi {
                logits[py * wm + px_lo..py * wm + px_hi + 1].fill(0.0);
            }
            let width = px_hi - px_lo + 1;
            for j in 0..nm {
                let coef = at(4 + nc + j, cd.anchor);
                let plane_base = j * hm * wm;
                for py in py_lo..=py_hi {
                    let row = py * wm;
                    let src_off = plane_base + row + px_lo;
                    let src = &proto[src_off..src_off + width];
                    let dst = &mut logits[row + px_lo..row + px_hi + 1];
                    for (d, &raw) in dst.iter_mut().zip(src) {
                        *d += coef * raw.to_f32();
                    }
                }
            }
            let rle = self.encode_window(scratch, b, x_lo..x_hi, y_lo..y_hi)?;
            detections.push(Detection {
                class_id: cd.class_id as i32,
                label: ctx.pd.labels[cd.class_id].clone(),
                score: cd.score,
                bbox: Some(b),
                mask_rle: Some(rle),
                ..Default::default()
            });
        }
        Ok(ItemOutput { detections, scores: vec![] })
    }
}

fn decode_segmentation(
    ctx: &DecodeCtx<'_>,
    outs: &[OutputRef<'_, '_>],
    batch_index: usize,
) -> CResult<ItemOutput> {
    let o = output(outs, "detections")?;
    let po = output(outs, "prototypes")?;
    let (shape, data) = (o.shape(), &o.data);
    let (pshape, pdata) = (po.shape(), &po.data);
    let nc = ctx.pd.labels.len();
    let nm = 32usize;
    let cands = decode_boxes(ctx, data, shape, batch_index, nc, nm)?;
    let keep = try_nms(&cands, ctx.params.iou_threshold as f32, ctx.params.max_det, ctx.params.agnostic_nms, false)?;
    if pshape.len() != 4 || pshape[1] != nm {
        return Err(CErr::package("outputs", "prototypes output shape mismatch"));
    }
    let (hm, wm) = (pshape[2], pshape[3]);
    let n = pshape[0];
    if batch_index >= n {
        return Err(CErr::bad("batch_index out of range"));
    }
    if hm == 0 || wm == 0 {
        return Err(CErr::package("outputs", "prototypes output spatial dimensions must be positive"));
    }
    if shape_len(pshape) != Some(pdata.len()) {
        return Err(CErr::package("outputs", "prototypes output data length mismatch"));
    }
    let proto = pdata;
    // detections layout [C, A]
    let c = 4 + nc + nm;
    let a = shape[2];
    let base = batch_index * c * a;
    let canvas_w = ctx.input_size.width as usize;
    let canvas_h = ctx.input_size.height as usize;
    let g = &ctx.geom;
    let ow = ctx.ow as usize;
    let oh = ctx.oh as usize;
    let crop = Some((g.left as usize, g.top as usize, g.content_w as usize, g.content_h as usize));

    // Validate sampling dimensions even when there is nothing to decode, matching the error
    // behaviour of sampling-table construction.
    if canvas_w == 0 || canvas_h == 0 || ow == 0 || oh == 0 || g.content_w == 0 || g.content_h == 0 {
        return Err(CErr::package("outputs", "invalid spatial dimensions for mask resampling"));
    }
    // No detections: skip canvas/logits allocation and sampling-table setup entirely.
    if keep.is_empty() {
        return Ok(ItemOutput { detections: Vec::new(), scores: vec![] });
    }
    let proto_cells = hm.checked_mul(wm).ok_or_else(oom)?;
    let proto_bytes = proto_cells.checked_mul(std::mem::size_of::<f32>()).ok_or_else(oom)?;
    let key_canvas = (wm, hm, canvas_w, canvas_h, None);
    let key_orig = (canvas_w, canvas_h, ow, oh, crop);
    with_bilinear_tables(key_canvas, Some(key_orig), |to_canvas, to_orig| {
        let to_orig = to_orig.expect("to_orig table requested");
        let seg = SegDecode {
            ctx,
            data,
            nc,
            nm,
            hm,
            wm,
            ow,
            oh,
            base,
            a,
            cands: &cands,
            keep: &keep,
            to_canvas,
            to_orig,
        };
        let decode_with = |scratch: &mut SegScratch| -> CResult<ItemOutput> {
            grow_scratch(&mut scratch.logits, proto_cells)?;
            seg.run(scratch, proto)
        };
        if proto_bytes <= SEG_SCRATCH_MAX_BYTES {
            if let Some(res) = SEG_SCRATCH.with(|cell| {
                let mut scratch = cell.try_borrow_mut().ok()?;
                let result = decode_with(&mut scratch);
                // Stripe and row capacities depend on the actual boxes, not just the canvas.
                if scratch.retained_bytes() > SEG_SCRATCH_MAX_BYTES {
                    *scratch = SegScratch::default();
                }
                Some(result)
            }) {
                return res;
            }
        }
        decode_with(&mut SegScratch::default())
    })
}

/// Validate `params` and resolve them over `defaults` directly into [`Params`], avoiding the
/// intermediate request map and its per-parameter name allocations. Validation order and
/// messages match [`validate_infer_params`] followed by [`Params::from_effective`].
pub fn validate_effective_params(
    task: Task,
    defaults: &BTreeMap<String, ParamValue>,
    params: &[crate::pb::Param],
) -> CResult<Params> {
    use crate::pb::param_value::Kind;
    if params.len() > 64 {
        return Err(CErr::bad_path("params", "too many params (max 64)"));
    }
    let mut p = Params { conf_threshold: None, iou_threshold: 0.5, max_det: 1000, agnostic_nms: false };
    let get = |name: &str| defaults.get(name);
    if let Some(ParamValue::Number(n)) = get("conf_threshold") {
        p.conf_threshold = Some(*n);
    }
    if let Some(ParamValue::Number(n)) = get("iou_threshold") {
        p.iou_threshold = *n;
    }
    if let Some(ParamValue::Integer(i)) = get("max_det") {
        p.max_det = (*i).max(0) as usize;
    }
    if let Some(ParamValue::Bool(b)) = get("agnostic_nms") {
        p.agnostic_nms = *b;
    }
    let mut seen: [&str; 64] = [""; 64];
    for (n_seen, req) in params.iter().enumerate() {
        let bad = |message: String| {
            let path = format!("params.{}", req.name);
            CErr::bad_path(&path, message)
        };
        if req.name.is_empty() {
            return Err(CErr::bad_path("params", "param name must be non-empty"));
        }
        if req.name.len() > 64 {
            return Err(CErr::bad_path("params", "param name exceeds 64 bytes"));
        }
        let d = param_decl(task, &req.name)
            .ok_or_else(|| bad(format!("undeclared parameter `{}`", req.name)))?;
        if !d.infer_passable {
            return Err(bad(format!("parameter `{}` cannot be passed in Infer", req.name)));
        }
        if seen[..n_seen].contains(&req.name.as_str()) {
            return Err(bad(format!("duplicate parameter `{}`", req.name)));
        }
        let Some(val) = &req.value else {
            return Err(bad("param value is not set".to_string()));
        };
        let Some(kind) = &val.kind else {
            return Err(bad("param value kind is not set".to_string()));
        };
        let pv = match kind {
            Kind::Number(n) => ParamValue::Number(*n),
            Kind::Integer(i) => ParamValue::Integer(*i),
            Kind::Boolean(b) => ParamValue::Bool(*b),
            Kind::StringValue(s) => {
                if s.len() > 1024 {
                    return Err(bad("string_value exceeds 1024 bytes".to_string()));
                }
                ParamValue::String(s.clone())
            }
        };
        crate::manifest::check_param(d, &pv).map_err(bad)?;
        seen[n_seen] = &req.name;
        match req.name.as_str() {
            "conf_threshold" => {
                if let ParamValue::Number(n) = pv {
                    p.conf_threshold = Some(n);
                }
            }
            "iou_threshold" => {
                if let ParamValue::Number(n) = pv {
                    p.iou_threshold = n;
                }
            }
            "max_det" => {
                if let ParamValue::Integer(i) = pv {
                    p.max_det = i.max(0) as usize;
                }
            }
            "agnostic_nms" => {
                if let ParamValue::Bool(b) = pv {
                    p.agnostic_nms = b;
                }
            }
            _ => {}
        }
    }
    Ok(p)
}

/// Validate infer params (name declared, passable, type/range, count<=64, name<=64B, string<=1024B).
pub fn validate_infer_params(task: Task, params: &[crate::pb::Param]) -> CResult<BTreeMap<String, ParamValue>> {
    use crate::pb::param_value::Kind;
    let mut out = BTreeMap::new();
    if params.len() > 64 {
        return Err(CErr::bad_path("params", "too many params (max 64)"));
    }
    for p in params {
        // Build the `params.<name>` path only on error; valid requests allocate no path string.
        let bad = |message: String| {
            let path = format!("params.{}", p.name);
            CErr::bad_path(&path, message)
        };
        if p.name.is_empty() {
            return Err(CErr::bad_path("params", "param name must be non-empty"));
        }
        if p.name.len() > 64 {
            return Err(CErr::bad_path("params", "param name exceeds 64 bytes"));
        }
        let d = param_decl(task, &p.name)
            .ok_or_else(|| bad(format!("undeclared parameter `{}`", p.name)))?;
        if !d.infer_passable {
            return Err(bad(format!("parameter `{}` cannot be passed in Infer", p.name)));
        }
        if out.contains_key(&p.name) {
            return Err(bad(format!("duplicate parameter `{}`", p.name)));
        }
        let Some(val) = &p.value else {
            return Err(bad("param value is not set".to_string()));
        };
        let Some(kind) = &val.kind else {
            return Err(bad("param value kind is not set".to_string()));
        };
        let pv = match kind {
            Kind::Number(n) => ParamValue::Number(*n),
            Kind::Integer(i) => ParamValue::Integer(*i),
            Kind::Boolean(b) => ParamValue::Bool(*b),
            Kind::StringValue(s) => {
                if s.len() > 1024 {
                    return Err(bad("string_value exceeds 1024 bytes".to_string()));
                }
                ParamValue::String(s.clone())
            }
        };
        crate::manifest::check_param(d, &pv).map_err(bad)?;
        out.insert(p.name.clone(), pv);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::manifest::{ColorFormat, InputSpec};

    fn profile(task_labels: &[&str], kpts: &[&str]) -> ProfileData {
        ProfileData {
            input: InputSpec { height: 64, width: 64, color_format: ColorFormat::Rgb, dynamic: None },
            labels: task_labels.iter().map(|s| s.to_string()).collect(),
            keypoint_names: kpts.iter().map(|s| s.to_string()).collect(),
        }
    }

    fn params(conf_threshold: Option<f64>) -> Params {
        Params { conf_threshold, iou_threshold: 0.5, max_det: 1000, agnostic_nms: false }
    }

    fn outputs(role: &str, shape: &[usize], data: Vec<f32>) -> RawOutputs<'static> {
        let mut m = RawOutputs::new();
        m.insert(role.to_string(), (shape.to_vec(), TensorData::F32(Cow::Owned(data))));
        m
    }

    fn outputs_f16(role: &str, shape: &[usize], data: &[f32]) -> RawOutputs<'static> {
        let data: Vec<half::f16> = data.iter().map(|&v| half::f16::from_f32(v)).collect();
        let mut m = RawOutputs::new();
        m.insert(role.to_string(), (shape.to_vec(), TensorData::F16(Cow::Owned(data))));
        m
    }

    #[test]
    fn fp16_outputs_decode_same_as_fp32_for_all_tasks() {
        let size = InputSize { width: 64, height: 64 };
        let p = params(None);
        let close = |a: f32, b: f32| (a - b).abs() <= 1e-3;

        // classification
        let pd = profile(&["a", "b", "c"], &[]);
        let raw = [0.25f32, 0.875, 0.5];
        let o32 = outputs("scores", &[1, 3], raw.to_vec());
        let o16 = outputs_f16("scores", &[1, 3], &raw);
        let r32 = decode(Task::Classification, &pd, &p, &o32, 0, 64, 64, size).unwrap();
        let r16 = decode(Task::Classification, &pd, &p, &o16, 0, 64, 64, size).unwrap();
        assert_eq!(r16.scores.len(), r32.scores.len());
        for (a, b) in r16.scores.iter().zip(&r32.scores) {
            assert_eq!((a.class_id, &a.label), (b.class_id, &b.label));
            assert!(close(a.score, b.score));
        }

        // detection
        let pd = profile(&["a", "b"], &[]);
        let raw = [32f32, 32.0, 16.0, 16.0, 0.75, 0.125];
        let o32 = outputs("detections", &[1, 6, 1], raw.to_vec());
        let o16 = outputs_f16("detections", &[1, 6, 1], &raw);
        let r32 = decode(Task::Detection, &pd, &p, &o32, 0, 64, 64, size).unwrap();
        let r16 = decode(Task::Detection, &pd, &p, &o16, 0, 64, 64, size).unwrap();
        assert_eq!(r16.detections.len(), 1);
        assert_eq!(r16.detections.len(), r32.detections.len());
        for (a, b) in r16.detections.iter().zip(&r32.detections) {
            assert_eq!((a.class_id, &a.label), (b.class_id, &b.label));
            assert!(close(a.score, b.score));
            let (ba, bb) = (a.bbox.unwrap(), b.bbox.unwrap());
            assert!(ba.iter().zip(bb.iter()).all(|(x, y)| close(*x, *y)));
        }

        // obb
        let pd = profile(&["a"], &[]);
        let raw = [16f32, 16.0, 32.0, 16.0, 32.0, 32.0, 16.0, 32.0, 0.75];
        let o32 = outputs("detections", &[1, 9, 1], raw.to_vec());
        let o16 = outputs_f16("detections", &[1, 9, 1], &raw);
        let r32 = decode(Task::Obb, &pd, &p, &o32, 0, 64, 64, size).unwrap();
        let r16 = decode(Task::Obb, &pd, &p, &o16, 0, 64, 64, size).unwrap();
        assert_eq!(r16.detections.len(), 1);
        assert_eq!(r16.detections.len(), r32.detections.len());
        for (a, b) in r16.detections.iter().zip(&r32.detections) {
            assert_eq!((a.class_id, &a.label), (b.class_id, &b.label));
            assert!(close(a.score, b.score));
            let (qa, qb) = (a.quad.unwrap(), b.quad.unwrap());
            assert!(qa.iter().zip(qb.iter()).all(|(x, y)| close(*x, *y)));
        }

        // pose
        let pd = profile(&["person"], &["k0", "k1"]);
        let raw = [32f32, 32.0, 16.0, 16.0, 0.75, 16.0, 24.0, 0.875, 48.0, 40.0, 0.5];
        let o32 = outputs("pose_detections", &[1, 11, 1], raw.to_vec());
        let o16 = outputs_f16("pose_detections", &[1, 11, 1], &raw);
        let r32 = decode(Task::Pose, &pd, &p, &o32, 0, 64, 64, size).unwrap();
        let r16 = decode(Task::Pose, &pd, &p, &o16, 0, 64, 64, size).unwrap();
        assert_eq!(r16.detections.len(), 1);
        assert_eq!(r16.detections.len(), r32.detections.len());
        for (a, b) in r16.detections.iter().zip(&r32.detections) {
            assert_eq!((a.class_id, &a.label), (b.class_id, &b.label));
            assert!(close(a.score, b.score));
            let (ba, bb) = (a.bbox.unwrap(), b.bbox.unwrap());
            assert!(ba.iter().zip(bb.iter()).all(|(x, y)| close(*x, *y)));
            assert_eq!(a.keypoints.len(), b.keypoints.len());
            for (ka, kb) in a.keypoints.iter().zip(&b.keypoints) {
                assert_eq!(ka.name, kb.name);
                assert!(close(ka.x, kb.x) && close(ka.y, kb.y) && close(ka.visibility, kb.visibility));
            }
        }

        // segmentation
        let pd = profile(&["a"], &[]);
        let mut raw = vec![0f32; 37];
        raw[0..5].copy_from_slice(&[32.0, 32.0, 16.0, 16.0, 0.75]);
        raw[5] = 1.0;
        let mut protos = vec![0f32; 32 * 4 * 4];
        protos[..16].fill(2.0);
        let mut o32 = outputs("detections", &[1, 37, 1], raw.clone());
        o32.insert("prototypes".to_string(), (vec![1, 32, 4, 4], TensorData::F32(Cow::Owned(protos.clone()))));
        let mut o16 = outputs_f16("detections", &[1, 37, 1], &raw);
        protos.iter_mut().for_each(|v| *v = half::f16::from_f32(*v).to_f32());
        let protos16: Vec<half::f16> = protos.iter().map(|&v| half::f16::from_f32(v)).collect();
        o16.insert("prototypes".to_string(), (vec![1, 32, 4, 4], TensorData::F16(Cow::Owned(protos16))));
        let r32 = decode(Task::Segmentation, &pd, &p, &o32, 0, 64, 64, size).unwrap();
        let r16 = decode(Task::Segmentation, &pd, &p, &o16, 0, 64, 64, size).unwrap();
        assert_eq!(r16.detections.len(), 1);
        assert_eq!(r16.detections.len(), r32.detections.len());
        for (a, b) in r16.detections.iter().zip(&r32.detections) {
            assert_eq!((a.class_id, &a.label), (b.class_id, &b.label));
            assert!(close(a.score, b.score));
            assert_eq!(a.mask_rle, b.mask_rle);
        }
    }

    #[test]
    fn classification_excludes_non_finite_scores() {
        let pd = profile(&["a", "b"], &[]);
        let outs = outputs("scores", &[1, 2], vec![f32::INFINITY, 0.5]);
        let r = decode(Task::Classification, &pd, &params(None), &outs, 0, 64, 64, pd.input.default_size()).unwrap();
        assert_eq!(r.scores.len(), 1);
        assert_eq!(r.scores[0].class_id, 1);
        assert_eq!(r.scores[0].score, 0.5);
        assert!(r.scores[0].score.is_finite());

        // threshold mode: +Inf is above any threshold but must still be rejected
        let r = decode(
            Task::Classification,
            &pd,
            &params(Some(0.25)),
            &outs,
            0,
            64,
            64,
            pd.input.default_size(),
        )
        .unwrap();
        assert_eq!(r.scores.len(), 1);
        assert_eq!(r.scores[0].class_id, 1);
        assert!(r.scores.iter().all(|s| s.score.is_finite()));

        // all non-finite -> empty result, no panic
        let outs = outputs("scores", &[1, 2], vec![f32::INFINITY, f32::NAN]);
        let r = decode(Task::Classification, &pd, &params(None), &outs, 0, 64, 64, pd.input.default_size()).unwrap();
        assert!(r.scores.is_empty());
        let r = decode(
            Task::Classification,
            &pd,
            &params(Some(0.25)),
            &outs,
            0,
            64,
            64,
            pd.input.default_size(),
        )
        .unwrap();
        assert!(r.scores.is_empty());
    }

    #[test]
    fn pose_keypoints_with_non_finite_values_are_sanitized() {
        let pd = profile(&["person"], &["k0", "k1", "k2"]);
        let nk = 3;
        let c = 4 + 1 + 3 * nk;
        let mut data = vec![0f32; c];
        data[0] = 32.0; // cx
        data[1] = 32.0; // cy
        data[2] = 16.0; // w
        data[3] = 16.0; // h
        data[4] = 0.9; // score
        let base = 4 + 1;
        // k0: NaN x/y, finite visibility -> invisible
        data[base] = f32::NAN;
        data[base + 1] = f32::NAN;
        data[base + 2] = 0.8;
        // k1: finite x/y, +Inf visibility -> visibility 0
        data[base + 3] = 10.0;
        data[base + 4] = 20.0;
        data[base + 5] = f32::INFINITY;
        // k2: finite x/y and visibility -> unchanged
        data[base + 6] = 10.0;
        data[base + 7] = 20.0;
        data[base + 8] = 0.7;

        let outs = outputs("pose_detections", &[1, c, 1], data);
        let r = decode(Task::Pose, &pd, &params(None), &outs, 0, 64, 64, pd.input.default_size()).unwrap();
        assert_eq!(r.detections.len(), 1);
        let d = &r.detections[0];
        assert_eq!(d.keypoints.len(), nk);
        for (k, kpt) in d.keypoints.iter().enumerate() {
            assert_eq!(kpt.name, pd.keypoint_names[k]);
            assert!(kpt.x.is_finite() && kpt.y.is_finite() && kpt.visibility.is_finite());
        }
        assert!(d.score.is_finite());
        assert!(d.bbox.unwrap().iter().all(|v| v.is_finite()));

        let k0 = &d.keypoints[0];
        assert_eq!((k0.x, k0.y, k0.visibility), (0.0, 0.0, 0.0));
        let k1 = &d.keypoints[1];
        assert_eq!(k1.visibility, 0.0);
        assert!(k1.x.is_finite() && k1.y.is_finite());
        let k2 = &d.keypoints[2];
        assert_eq!(k2.visibility, 0.7);
    }

    /// Reference implementation of the original per-detection full-image segmentation path,
    /// used to verify the windowed/resampled path is byte-identical.
    struct RefCase<'a> {
        pd: &'a ProfileData,
        params: &'a Params,
        dets: &'a [f32],
        protos: &'a [f32],
        nc: usize,
        n_anchors: usize,
        hm: usize,
        wm: usize,
    }

    fn reference_mask_rle(case: &RefCase<'_>, ow: usize, oh: usize) -> Vec<Vec<u8>> {
        let RefCase { pd, params, dets, protos, nc, n_anchors, hm, wm } = *case;
        let g = geom::letterbox_geom(ow as u32, oh as u32, pd.input.width, pd.input.height);
        let canvas_w = pd.input.width as usize;
        let canvas_h = pd.input.height as usize;
        let nm = 32usize;
        let c = 4 + nc + nm;
        let at = |ch: usize, anchor: usize| dets[ch * n_anchors + anchor];
        let ctx = DecodeCtx { pd, ow: ow as f32, oh: oh as f32, geom: g, params, input_size: pd.input.default_size() };
        let dets = TensorData::F32(Cow::Borrowed(dets));
        let cands = decode_boxes(&ctx, &dets, &[1, c, n_anchors], 0, nc, nm).unwrap();
        let keep = nms(&cands, params.iou_threshold as f32, params.max_det, params.agnostic_nms, false);
        let mut out = Vec::new();
        for &i in &keep {
            let cd = &cands[i];
            let mut logits = vec![0f32; hm * wm];
            for j in 0..nm {
                let coef = at(4 + nc + j, cd.anchor);
                let plane = &protos[j * hm * wm..(j + 1) * hm * wm];
                for p in 0..hm * wm {
                    logits[p] += coef * plane[p];
                }
            }
            // Original full-image bilinear loop, kept verbatim as an independent reference.
            let mut canvas_logits = vec![0f32; canvas_w * canvas_h];
            {
                let xs: Vec<(usize, usize, f32, f32)> = (0..canvas_w)
                    .map(|i| {
                        let u = ((i as f64 + 0.5) * wm as f64 / canvas_w as f64 - 0.5)
                            .clamp(0.0, (wm as f64 - 1.0).max(0.0));
                        let x0 = u.floor() as usize;
                        let x1 = (x0 + 1).min(wm - 1);
                        let f = (u - x0 as f64) as f32;
                        (x0, x1, f, 1.0 - f)
                    })
                    .collect();
                for j in 0..canvas_h {
                    let v = ((j as f64 + 0.5) * hm as f64 / canvas_h as f64 - 0.5)
                        .clamp(0.0, (hm as f64 - 1.0).max(0.0));
                    let y0 = v.floor() as usize;
                    let y1 = (y0 + 1).min(hm - 1);
                    let fy = (v - y0 as f64) as f32;
                    let omy = 1.0 - fy;
                    let row0 = y0 * wm;
                    let row1 = y1 * wm;
                    for (i, &(x0, x1, fx, omx)) in xs.iter().enumerate() {
                        let p00 = logits[row0 + x0];
                        let p10 = logits[row0 + x1];
                        let p01 = logits[row1 + x0];
                        let p11 = logits[row1 + x1];
                        let t = p00 * omx + p10 * fx;
                        let b = p01 * omx + p11 * fx;
                        canvas_logits[j * canvas_w + i] = t * omy + b * fy;
                    }
                }
            }
            let (left, top, cw, ch) = (g.left as usize, g.top as usize, g.content_w as usize, g.content_h as usize);
            let mut cropped = vec![0f32; ow * oh];
            {
                let xs: Vec<(usize, usize, f32, f32)> = (0..ow)
                    .map(|i| {
                        let u = ((i as f64 + 0.5) * cw as f64 / ow as f64 - 0.5)
                            .clamp(0.0, (cw as f64 - 1.0).max(0.0));
                        let x0 = u.floor() as usize;
                        let x1 = (x0 + 1).min(cw - 1);
                        let f = (u - x0 as f64) as f32;
                        (x0 + left, x1 + left, f, 1.0 - f)
                    })
                    .collect();
                for j in 0..oh {
                    let v = ((j as f64 + 0.5) * ch as f64 / oh as f64 - 0.5).clamp(0.0, (ch as f64 - 1.0).max(0.0));
                    let y0 = v.floor() as usize;
                    let y1 = (y0 + 1).min(ch - 1);
                    let fy = (v - y0 as f64) as f32;
                    let omy = 1.0 - fy;
                    let row0 = (y0 + top) * canvas_w;
                    let row1 = (y1 + top) * canvas_w;
                    for (i, &(x0, x1, fx, omx)) in xs.iter().enumerate() {
                        let p00 = canvas_logits[row0 + x0];
                        let p10 = canvas_logits[row0 + x1];
                        let p01 = canvas_logits[row1 + x0];
                        let p11 = canvas_logits[row1 + x1];
                        let t = p00 * omx + p10 * fx;
                        let b = p01 * omx + p11 * fx;
                        cropped[j * ow + i] = t * omy + b * fy;
                    }
                }
            }
            let b = cd.bbox;
            let mut mask = vec![0u8; ow * oh];
            for y in 0..oh {
                let cy = y as f32 + 0.5;
                for x in 0..ow {
                    let cx = x as f32 + 0.5;
                    let v = cropped[y * ow + x];
                    let fg = 1.0 / (1.0 + (-v).exp()) > 0.5;
                    if fg && cx >= b[0] && cx <= b[2] && cy >= b[1] && cy <= b[3] {
                        mask[y * ow + x] = 1;
                    }
                }
            }
            out.push(geom::rle_encode(ow, oh, &mask));
        }
        out
    }

    fn seg_inputs(
        labels: &[&str],
        canvas: (u32, u32),
        anchors: &[[f32; 4]],
        scores: &[f32],
        protos: &[f32],
        hm: usize,
        wm: usize,
    ) -> (ProfileData, Vec<f32>, Vec<f32>) {
        let pd = ProfileData {
            input: InputSpec { height: canvas.1, width: canvas.0, color_format: ColorFormat::Rgb, dynamic: None },
            labels: labels.iter().map(|s| s.to_string()).collect(),
            keypoint_names: vec![],
        };
        let nc = labels.len();
        let nm = 32usize;
        let a = anchors.len();
        let c = 4 + nc + nm;
        let mut dets = vec![0f32; c * a];
        for (ai, b) in anchors.iter().enumerate() {
            dets[ai] = b[0];
            dets[a + ai] = b[1];
            dets[2 * a + ai] = b[2];
            dets[3 * a + ai] = b[3];
            dets[4 * a + ai] = scores[ai];
            for j in 0..nm {
                dets[(4 + nc + j) * a + ai] = ((ai * 7 + j * 3) as f32 % 11.0 - 5.0) / 3.0;
            }
        }
        (pd, dets, protos[..nm * hm * wm].to_vec())
    }

    #[test]
    fn segmentation_window_matches_full_resample_bit_exact() {
        // Deterministic pseudo-random prototypes.
        let (hm, wm) = (8usize, 8usize);
        let nm = 32usize;
        let mut protos = vec![0f32; nm * hm * wm];
        let mut seed = 0x12345678u32;
        for p in protos.iter_mut() {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *p = ((seed >> 8) as f32 / 16_777_216.0 - 0.5) * 6.0;
        }
        let anchors = [
            [16.0, 16.0, 20.0, 14.0],  // interior
            [0.0, 0.0, 8.0, 8.0],      // touches top-left edge
            [60.0, 60.0, 12.0, 12.0],  // touches bottom-right edge (clamped)
            [30.5, 30.25, 6.5, 6.5],   // non-integer geometry
        ];
        let scores = [0.9, 0.8, 0.7, 0.6];
        let (pd, dets, protos) = seg_inputs(&["a"], (64, 64), &anchors, &scores, &protos, hm, wm);
        let params = params(Some(0.25));
        let mut outs = RawOutputs::new();
        outs.insert("detections".to_string(), (vec![1, 4 + 1 + 32, 4], TensorData::F32(Cow::Owned(dets.clone()))));
        outs.insert("prototypes".to_string(), (vec![1, 32, hm, wm], TensorData::F32(Cow::Owned(protos.clone()))));
        for (ow, oh) in [(64usize, 64usize), (97, 53), (128, 72), (31, 17)] {
            let r = decode(
                Task::Segmentation,
                &pd,
                &params,
                &outs,
                0,
                ow as u32,
                oh as u32,
                pd.input.default_size(),
            )
            .unwrap();
            let expected = reference_mask_rle(
                &RefCase { pd: &pd, params: &params, dets: &dets, protos: &protos, nc: 1, n_anchors: 4, hm, wm },
                ow,
                oh,
            );
            assert_eq!(r.detections.len(), expected.len());
            for (d, exp) in r.detections.iter().zip(&expected) {
                assert_eq!(d.mask_rle.as_ref().unwrap(), exp, "mismatch at {ow}x{oh}");
            }
        }
    }

    #[test]
    fn segmentation_extreme_bbox_windows_do_not_panic() {
        let (hm, wm) = (8usize, 8usize);
        let mut protos = vec![0f32; 32 * hm * wm];
        for (i, p) in protos.iter_mut().enumerate() {
            *p = if i % 5 == 0 { 2.0 } else { -1.0 };
        }
        // Degenerate / inverted / out-of-range anchors after restore.
        let anchors = [
            [1.0, 1.0, 0.5, 0.5],      // tiny box, valid
            [64.0, 64.0, 2.0, 2.0],    // far corner, mostly outside
            [0.0, 0.0, 0.01, 0.01],    // rounds to degenerate window
            [32.0, 32.0, 100.0, 100.0],// huge, exceeds canvas
        ];
        let scores = [0.9, 0.8, 0.7, 0.6];
        let (pd, dets, protos) = seg_inputs(&["a"], (64, 64), &anchors, &scores, &protos, hm, wm);
        let params = params(Some(0.25));
        let mut outs = RawOutputs::new();
        outs.insert("detections".to_string(), (vec![1, 4 + 1 + 32, 4], TensorData::F32(Cow::Owned(dets.clone()))));
        outs.insert("prototypes".to_string(), (vec![1, 32, hm, wm], TensorData::F32(Cow::Owned(protos.clone()))));
        let r = decode(Task::Segmentation, &pd, &params, &outs, 0, 40, 30, pd.input.default_size()).unwrap();
        let expected = reference_mask_rle(
            &RefCase { pd: &pd, params: &params, dets: &dets, protos: &protos, nc: 1, n_anchors: 4, hm, wm },
            40,
            30,
        );
        assert_eq!(r.detections.len(), expected.len());
        for (d, exp) in r.detections.iter().zip(&expected) {
            assert_eq!(d.mask_rle.as_ref().unwrap(), exp);
        }
    }
}
