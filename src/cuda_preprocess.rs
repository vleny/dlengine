//! CUDA preprocessing for GPU sessions.
//!
//! GPU sessions (CUDA / TensorRT execution providers) run the whole preprocessing pipeline
//! (letterbox or PIL center-crop, color mapping, `/255` normalization and HWC -> CHW layout)
//! in a fused kernel on the same CUDA stream as the session, writing directly into an
//! ORT-owned device-resident `[N, 3, H, W]` input tensor bound through ORT `IoBinding`. The
//! host only uploads the raw pixel bytes once, so no host tensor is allocated or copied back to
//! the GPU. Owning the tensor through ORT keeps `IoBinding::bind_input` alias-only (no
//! per-run copy, no internal `Identity` session clone).
//!
//! The kernel is precompiled to PTX (`src/cuda/preprocess.ptx`) and embedded into the binary;
//! it is loaded through the CUDA driver API already used for device queries, so neither the
//! build nor the runtime depends on NVRTC or the CUDA Toolkit. Any failure (missing driver
//! symbols, module load error, device allocation/launch error) falls back to CPU preprocessing
//! with a visible `dlengine: CUDA preprocessing unavailable (...); falling back to CPU` warning.
//!
//! Result tolerance relative to the CPU path (`src/geom.rs`):
//! - letterbox: sample coordinates are computed in f64 from host-precomputed axis scales (the
//!   CPU sample tables are f64 too), the bilinear weights are applied in f32 and normalization
//!   uses a host-uploaded 256-entry table bit-identical to `q as f32 / 255.0`, so elements
//!   differ by at most one 8-bit step (`1/255`) and only where the f32 interpolation lands on
//!   the opposite side of a `.5` rounding boundary from the CPU's f64 weights.
//! - classification (PIL two-pass resize + center crop): the host computes the same fixed-point
//!   sample plans and the kernel performs the identical accumulation in i32 (the worst-case sum
//!   stays below 2^31), so the output is bit-identical to the CPU path.
//!
//! Setting `VLENY_CUDA_PREPROCESS=0` disables the GPU path; `VLENY_TENSOR_SCRATCH_MAX_BYTES`
//! bounds the reusable per-replica device scratch (source upload + PIL intermediate + plans)
//! and, together with the per-run input tensor bytes, the request's device memory footprint.
//! Requests that would exceed the cap use the CPU path for that request.

use crate::manifest::{ColorFormat, Task};
use std::ffi::c_void;

/// Precompiled PTX (NUL-terminated for `cuModuleLoadData`).
#[cfg(windows)]
const PREPROCESS_PTX: &[u8] = concat!(include_str!("cuda/preprocess.ptx"), "\0").as_bytes();

/// Bytes of the 256-entry f32 normalization table uploaded to each preprocessor.
const NORM_LUT_BYTES: usize = 256 * std::mem::size_of::<f32>();

/// Upper bound of device memory held outside ONNX Runtime by one replica's CUDA preprocessing
/// scratch (normalization table plus the configurable scratch cap), for VRAM accounting.
/// Zero when CUDA preprocessing is disabled or not implemented on this platform.
pub(crate) fn device_scratch_reserve_bytes() -> u64 {
    if cfg!(windows) && cuda_preprocess_enabled() {
        let cap = crate::engine::scheduler::tensor_scratch_max_bytes();
        if cap == 0 {
            return 0;
        }
        (cap as u64).saturating_add(NORM_LUT_BYTES as u64)
    } else {
        0
    }
}

/// Environment variable toggling CUDA preprocessing (disabled only when set to `0`).
pub(crate) const ENV_CUDA_PREPROCESS: &str = "VLENY_CUDA_PREPROCESS";

/// True unless `VLENY_CUDA_PREPROCESS=0`.
pub(crate) fn cuda_preprocess_enabled() -> bool {
    !matches!(std::env::var(ENV_CUDA_PREPROCESS).as_deref(), Ok("0"))
}

/// Per-request preprocessing parameters shared by every item in the batch.
#[cfg_attr(not(windows), allow(dead_code))]
#[derive(Debug, Clone, Copy)]
pub(crate) struct CudaPreprocessParams {
    pub(crate) target_w: u32,
    pub(crate) target_h: u32,
    pub(crate) dst_color: ColorFormat,
    pub(crate) task: Task,
    pub(crate) f16: bool,
}

/// One source image for GPU preprocessing.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) struct CudaImage<'a> {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) color: ColorFormat,
    pub(crate) pixels: &'a [u8],
}

/// Device-side preprocessing state owned by one [`crate::runtime::Backend`].
pub(crate) struct CudaPreprocessor {
    #[cfg(windows)]
    inner: win::Inner,
}

impl CudaPreprocessor {
    /// Load the embedded PTX module and create the shared stream on `ordinal`.
    /// `max_bytes` caps the total reusable device scratch held by this preprocessor.
    pub(crate) fn new(ordinal: usize, max_bytes: usize) -> Result<Self, String> {
        #[cfg(windows)]
        {
            Ok(Self { inner: win::Inner::new(ordinal, max_bytes)? })
        }
        #[cfg(not(windows))]
        {
            let _ = (ordinal, max_bytes);
            Err("CUDA preprocessing is only implemented for the Windows CUDA driver API".to_string())
        }
    }

    /// Raw `CUstream` handle shared with the ORT CUDA/TensorRT EPs.
    pub(crate) fn stream(&self) -> *mut c_void {
        #[cfg(windows)]
        {
            self.inner.stream.raw()
        }
        #[cfg(not(windows))]
        {
            std::ptr::null_mut()
        }
    }

    /// CUDA device ordinal this preprocessor belongs to.
    #[cfg(windows)]
    pub(crate) fn device_id(&self) -> i32 {
        self.inner.device_id
    }

    /// CUDA device ordinal this preprocessor belongs to (never constructed off Windows).
    #[cfg(not(windows))]
    pub(crate) fn device_id(&self) -> i32 {
        0
    }

    /// Preprocess `images` into the device input tensor at `dest` (slots `0..images.len()`,
    /// `dest_bytes` bytes total). Returns `true` when the tensor is ready for inference.
    /// Returns `false` when the CPU path must be used (not applicable, over the scratch cap,
    /// or a runtime failure after logging a visible fallback warning).
    pub(crate) fn preprocess(
        &mut self,
        images: &[CudaImage<'_>],
        params: &CudaPreprocessParams,
        dest: *mut c_void,
        dest_bytes: usize,
    ) -> bool {
        #[cfg(windows)]
        {
            self.inner.preprocess(images, params, dest, dest_bytes)
        }
        #[cfg(not(windows))]
        {
            let _ = (images, params, dest, dest_bytes);
            false
        }
    }

    /// Disable device preprocessing after a runtime failure, logging the visible fallback
    /// warning once. The shared stream is synchronized before returning.
    pub(crate) fn disable(&mut self, reason: String) {
        #[cfg(windows)]
        {
            let _ = self.inner.fail(reason);
        }
        #[cfg(not(windows))]
        {
            let _ = reason;
        }
    }

    /// Synchronize the shared CUDA stream (used to drain work after ORT errors).
    pub(crate) fn synchronize(&self) -> bool {
        #[cfg(windows)]
        {
            self.inner.stream.synchronize().is_ok()
        }
        #[cfg(not(windows))]
        {
            true
        }
    }

    /// True until a runtime driver/launch failure has disabled device preprocessing.
    pub(crate) fn is_available(&self) -> bool {
        #[cfg(windows)]
        {
            !self.inner.disabled
        }
        #[cfg(not(windows))]
        {
            false
        }
    }
}

#[cfg(windows)]
mod win {
    use super::{CudaImage, CudaPreprocessParams, NORM_LUT_BYTES, PREPROCESS_PTX};
    use crate::geom::{self, PilPlan};
    use crate::manifest::Task;
    use crate::runtime::cuda_driver::{self, Function, Module, Stream};
    use std::ffi::c_void;

    pub(super) struct Inner {
        ordinal: usize,
        pub(super) device_id: i32,
        _module: Module,
        pub(super) stream: Stream,
        funcs: Funcs,
        lut: DeviceBuf,
        src: DeviceBuf,
        inter: DeviceBuf,
        plan: DeviceBuf,
        /// Host copy of the plan data currently resident in `plan`; reused when the next request
        /// produces the same plan (same task, target and image sizes) to skip the H2D copy.
        plan_cached: Vec<i64>,
        max_bytes: usize,
        pub(super) disabled: bool,
        #[cfg(test)]
        pub(super) disabled_reason: Option<String>,
    }

    struct Funcs {
        letterbox_f32: Function,
        letterbox_f16: Function,
        pil_h: Function,
        pil_v_f32: Function,
        pil_v_f16: Function,
        pil_crop_f32: Function,
        pil_crop_f16: Function,
    }

    /// Maximum host-side plan copy kept for reuse across requests.
    const PLAN_CACHE_MAX_BYTES: usize = 8 * 1024 * 1024;

    enum EnsureError {
        /// Stream synchronization before reallocating failed (fatal; disables the GPU path).
        Sync(String),
        /// Device allocation failed (transient; only declines this request).
        Alloc(String),
    }

    #[derive(Default)]
    struct DeviceBuf {
        ptr: u64,
        cap: usize,
    }

    impl DeviceBuf {
        /// Allocate a fresh buffer of exactly `bytes` (empty buffer for zero bytes).
        fn alloc(bytes: usize) -> Result<Self, String> {
            if bytes == 0 {
                return Ok(Self::default());
            }
            let ptr = cuda_driver::mem_alloc(bytes)?;
            Ok(Self { ptr, cap: bytes })
        }

        fn free(&mut self) {
            if self.ptr != 0 {
                cuda_driver::mem_free(self.ptr);
                self.ptr = 0;
                self.cap = 0;
            }
        }
    }

    impl Drop for Inner {
        fn drop(&mut self) {
            let _ = cuda_driver::try_set_current_device(self.ordinal);
            let _ = self.stream.synchronize();
            self.lut.free();
            self.src.free();
            self.inter.free();
            self.plan.free();
        }
    }

    #[derive(Clone, Copy)]
    struct PlanRef {
        offs: usize,
        taps: usize,
    }

    struct ClassifyPlan {
        dst_w_resized: u32,
        dst_h_resized: u32,
        left: u32,
        top: u32,
        inter_off: usize,
        width_changed: bool,
        height_changed: bool,
        h_plan: Option<PlanRef>,
        v_plan: Option<PlanRef>,
    }

    struct CommonPlan {
        src_off: usize,
        src_bytes: usize,
    }

    /// Host-side planning scratch reused across preprocessing calls on the same thread.
    #[derive(Default)]
    struct HostPlans {
        common: Vec<CommonPlan>,
        geoms: Vec<geom::LetterboxGeom>,
        classify: Vec<ClassifyPlan>,
    }

    thread_local! {
        static HOST_PLANS: std::cell::RefCell<HostPlans> = std::cell::RefCell::new(HostPlans::default());
    }

    impl Inner {
        pub(super) fn new(ordinal: usize, max_bytes: usize) -> Result<Self, String> {
            if ordinal > i32::MAX as usize {
                return Err("CUDA device ordinal is out of range".to_string());
            }
            let module = Module::load(ordinal, PREPROCESS_PTX)?;
            let funcs = Funcs {
                letterbox_f32: module.function(b"letterbox_f32\0")?,
                letterbox_f16: module.function(b"letterbox_f16\0")?,
                pil_h: module.function(b"pil_h\0")?,
                pil_v_f32: module.function(b"pil_v_f32\0")?,
                pil_v_f16: module.function(b"pil_v_f16\0")?,
                pil_crop_f32: module.function(b"pil_crop_f32\0")?,
                pil_crop_f16: module.function(b"pil_crop_f16\0")?,
            };
            let stream = Stream::create(ordinal)?;
            let mut lut = DeviceBuf::alloc(NORM_LUT_BYTES)?;
            let upload = cuda_driver::memcpy_htod_async(
                lut.ptr,
                geom::norm_lut().as_ptr().cast(),
                NORM_LUT_BYTES,
                stream.raw(),
            )
            .and_then(|()| stream.synchronize());
            if let Err(e) = upload {
                lut.free();
                return Err(e);
            }
            Ok(Self {
                ordinal,
                device_id: ordinal as i32,
                _module: module,
                stream,
                funcs,
                lut,
                src: DeviceBuf::default(),
                inter: DeviceBuf::default(),
                plan: DeviceBuf::default(),
                plan_cached: Vec::new(),
                max_bytes,
                disabled: false,
                #[cfg(test)]
                disabled_reason: None,
            })
        }

        pub(super) fn fail(&mut self, reason: String) -> bool {
            // Drain any queued work so a failed launch cannot outlive this call.
            let _ = self.stream.synchronize();
            if !self.disabled {
                self.disabled = true;
                #[cfg(test)]
                {
                    self.disabled_reason = Some(reason.clone());
                }
                tracing::warn!(reason = %reason, "CUDA preprocessing unavailable ({reason}); falling back to CPU");
            }
            false
        }

        pub(super) fn preprocess(
            &mut self,
            images: &[CudaImage<'_>],
            params: &CudaPreprocessParams,
            dest: *mut c_void,
            dest_bytes: usize,
        ) -> bool {
            if self.disabled || images.is_empty() || dest.is_null() {
                return false;
            }
            if let Err(code) = cuda_driver::try_set_current_device(self.ordinal) {
                return self.fail(format!("failed to set current CUDA device (driver error {code})"));
            }
            // Validation failures (color reduction, >512 MiB tensor, zero-sized image, mismatched
            // pixel buffer) are left to the CPU path so it produces the exact error and item index.
            let elem_size = if params.f16 { 2usize } else { 4usize };
            let slot_elems = match 3usize
                .checked_mul(params.target_h as usize)
                .and_then(|v| v.checked_mul(params.target_w as usize))
            {
                Some(v) if v > 0 => v,
                _ => return false,
            };
            let slot_bytes = match slot_elems.checked_mul(elem_size) {
                Some(v) => v,
                None => return false,
            };
            // Same per-image canvas limit as before (`target_w * target_h * 3 * elem`).
            if slot_bytes > 512 * 1024 * 1024 {
                return false;
            }
            let n = images.len();
            let tensor_bytes = match n.checked_mul(slot_bytes) {
                Some(v) => v,
                None => return false,
            };
            // The destination tensor is owned by ORT and must cover every slot.
            if dest_bytes < tensor_bytes {
                return false;
            }

            // Build per-item geometry / PIL sample plans on the host, reusing thread-local
            // scratch vectors so steady-state requests do not allocate fresh planning buffers.
            HOST_PLANS.with(|cell| match cell.try_borrow_mut() {
                Ok(mut plans) => self.preprocess_planned(&mut plans, images, params, dest, slot_bytes),
                Err(_) => {
                    let mut fallback = HostPlans::default();
                    self.preprocess_planned(&mut fallback, images, params, dest, slot_bytes)
                }
            })
        }

        #[allow(clippy::too_many_arguments)]
        fn preprocess_planned(
            &mut self,
            plans: &mut HostPlans,
            images: &[CudaImage<'_>],
            params: &CudaPreprocessParams,
            dest: *mut c_void,
            slot_bytes: usize,
        ) -> bool {
            let n = images.len();
            let tensor_bytes = match n.checked_mul(slot_bytes) {
                Some(v) => v,
                None => return false,
            };
            plans.common.clear();
            plans.geoms.clear();
            plans.classify.clear();
            plans.common.reserve(n);
            let mut src_total = 0usize;
            for img in images {
                if !geom::color_fallback_allowed(img.color, params.dst_color) {
                    return false;
                }
                if img.width == 0 || img.height == 0 {
                    return false;
                }
                let bytes = match (img.width as usize)
                    .checked_mul(img.height as usize)
                    .and_then(|v| v.checked_mul(img.color.channels()))
                {
                    Some(v) if v == img.pixels.len() => v,
                    _ => return false,
                };
                // Keep each uploaded image 16-byte aligned inside the shared source buffer.
                let src_off = match src_total.checked_add(15) {
                    Some(v) => v & !15,
                    None => return false,
                };
                plans.common.push(CommonPlan { src_off, src_bytes: bytes });
                src_total = match src_off.checked_add(bytes) {
                    Some(v) => v,
                    None => return false,
                };
            }

            let mut plan_data: Vec<i64> = Vec::new();
            let mut inter_total = 0usize;

            if params.task == Task::Classification {
                for img in images {
                    let ch = img.color.channels();
                    let (dw, dh, left, top) = if params.target_w != params.target_h {
                        (params.target_w, params.target_h, 0, 0)
                    } else {
                        let img_ref = geom::ImageRef::new(img.width, img.height, img.color, img.pixels);
                        geom::center_crop_plan(img_ref, params.target_w, params.target_h)
                    };
                    let width_changed = dw != img.width;
                    let height_changed = dh != img.height;
                    let h_plan = if width_changed {
                        match geom::cached_pil_plan(img.width as usize, dw as usize, ch) {
                            Ok(plan) => Some(append_plan(&mut plan_data, &plan)),
                            Err(()) => return false,
                        }
                    } else {
                        None
                    };
                    let v_plan = if height_changed {
                        let row_stride = if width_changed {
                            params.target_w as usize * 3
                        } else {
                            img.width as usize * ch
                        };
                        match geom::cached_pil_plan(img.height as usize, dh as usize, row_stride) {
                            Ok(plan) => Some(append_plan(&mut plan_data, &plan)),
                            Err(()) => return false,
                        }
                    } else {
                        None
                    };
                    let inter_off = inter_total;
                    if width_changed {
                        let inter_bytes = match (params.target_w as usize)
                            .checked_mul(img.height as usize)
                            .and_then(|v| v.checked_mul(3))
                        {
                            Some(v) => v,
                            None => return false,
                        };
                        inter_total = match inter_total.checked_add(inter_bytes) {
                            Some(v) => v,
                            None => return false,
                        };
                    }
                    plans.classify.push(ClassifyPlan {
                        dst_w_resized: dw,
                        dst_h_resized: dh,
                        left,
                        top,
                        inter_off,
                        width_changed,
                        height_changed,
                        h_plan,
                        v_plan,
                    });
                }
            } else {
                plans.geoms.reserve_exact(n);
                for img in images {
                    plans
                        .geoms
                        .push(geom::letterbox_geom(img.width, img.height, params.target_w, params.target_h));
                }
            }
            let plan_bytes = match plan_data.len().checked_mul(8) {
                Some(v) => v,
                None => return false,
            };
            let total = match src_total
                .checked_add(tensor_bytes)
                .and_then(|v| v.checked_add(inter_total))
                .and_then(|v| v.checked_add(plan_bytes))
                .and_then(|v| v.checked_add(NORM_LUT_BYTES))
            {
                Some(v) => v,
                None => return false,
            };
            if total > self.max_bytes {
                tracing::debug!(
                    required_bytes = total,
                    max_bytes = self.max_bytes,
                    "CUDA preprocessing skipped: device scratch requirement exceeds the configured cap"
                );
                return false;
            }
            if let Err(e) = self.ensure_buffers(src_total, inter_total, plan_bytes) {
                return match e {
                    EnsureError::Alloc(e) => {
                        // Transient allocation failure: decline this request only and keep the
                        // existing buffers so later requests can retry the GPU path.
                        tracing::debug!(
                            error = %e,
                            "CUDA preprocessing declined request: device scratch allocation failed"
                        );
                        false
                    }
                    EnsureError::Sync(e) => self.fail(e),
                };
            }

            let stream = self.stream.raw();
            if let Err(e) = self.upload(&plans.common, images, &plan_data, plan_bytes, stream) {
                return self.fail(e);
            }

            let dest = dest as u64;
            let launch = if params.task == Task::Classification {
                self.launch_classification(&plans.classify, &plans.common, images, params, dest, slot_bytes, stream)
            } else {
                self.launch_letterbox(&plans.geoms, &plans.common, images, params, dest, slot_bytes, stream)
            };
            if let Err(e) = launch {
                return self.fail(e);
            }
            // The host pixel buffers and plan data live until this call returns; wait for the
            // uploads and kernels so they can be dropped safely and preprocess timing is real.
            if let Err(e) = self.stream.synchronize() {
                return self.fail(e);
            }
            true
        }

        fn ensure_buffers(&mut self, src: usize, inter: usize, plan: usize) -> Result<(), EnsureError> {
            let wants = [src, inter, plan];
            let old_caps = [self.src.cap, self.inter.cap, self.plan.cap];
            if wants.iter().zip(old_caps).all(|(want, cap)| *want <= cap) {
                return Ok(());
            }
            // Growing must not leave in-flight kernels pointing at freed memory.
            self.stream.synchronize().map_err(EnsureError::Sync)?;
            let mut retained = 0usize;
            for (want, cap) in wants.iter().zip(old_caps) {
                retained = retained.saturating_add((*want).max(cap));
            }
            // Retaining every capacity is fine within the cap; otherwise shrink to exactly what
            // this request needs so the sum of retained capacities stays within the cap.
            let budget = self.max_bytes.saturating_sub(NORM_LUT_BYTES);
            let targets = if retained > budget {
                wants
            } else {
                [
                    wants[0].max(old_caps[0]),
                    wants[1].max(old_caps[1]),
                    wants[2].max(old_caps[2]),
                ]
            };
            // Allocate the replacement buffers before releasing the old ones so a failed
            // allocation leaves the preprocessor's buffers intact for the next request.
            let replace = [
                targets[0] != old_caps[0],
                targets[1] != old_caps[1],
                targets[2] != old_caps[2],
            ];
            let mut staged = [DeviceBuf::default(), DeviceBuf::default(), DeviceBuf::default()];
            for i in 0..3 {
                if replace[i] {
                    match DeviceBuf::alloc(targets[i]) {
                        Ok(buf) => staged[i] = buf,
                        Err(e) => {
                            for buf in &mut staged {
                                buf.free();
                            }
                            return Err(EnsureError::Alloc(e));
                        }
                    }
                }
            }
            let [new_src, new_inter, new_plan] = staged;
            if replace[0] {
                self.src.free();
                self.src = new_src;
            }
            if replace[1] {
                self.inter.free();
                self.inter = new_inter;
            }
            if replace[2] {
                self.plan.free();
                self.plan = new_plan;
                self.plan_cached.clear();
            }
            Ok(())
        }

        fn upload(
            &mut self,
            common: &[CommonPlan],
            images: &[CudaImage<'_>],
            plan_data: &[i64],
            plan_bytes: usize,
            stream: *mut c_void,
        ) -> Result<(), String> {
            if plan_bytes > 0 && self.plan_cached.as_slice() != plan_data {
                cuda_driver::memcpy_htod_async(
                    self.plan.ptr,
                    plan_data.as_ptr().cast(),
                    plan_bytes,
                    stream,
                )?;
                self.plan_cached.clear();
                if plan_bytes <= PLAN_CACHE_MAX_BYTES {
                    self.plan_cached.extend_from_slice(plan_data);
                }
            }
            for (cm, img) in common.iter().zip(images) {
                if cm.src_bytes == 0 {
                    continue;
                }
                cuda_driver::memcpy_htod_async(
                    self.src.ptr + cm.src_off as u64,
                    img.pixels.as_ptr().cast(),
                    cm.src_bytes,
                    stream,
                )?;
            }
            Ok(())
        }

        #[allow(clippy::too_many_arguments)]
        fn launch_letterbox(
            &self,
            geoms: &[geom::LetterboxGeom],
            common: &[CommonPlan],
            images: &[CudaImage<'_>],
            params: &CudaPreprocessParams,
            dest_ptr: u64,
            slot_bytes: usize,
            stream: *mut c_void,
        ) -> Result<(), String> {
            let func = if params.f16 { self.funcs.letterbox_f16 } else { self.funcs.letterbox_f32 };
            let grid = (
                params.target_w.div_ceil(32).max(1),
                params.target_h.div_ceil(8).max(1),
                1,
            );
            let block = (32, 8, 1);
            for (i, (img, (geom, cm))) in images
                .iter()
                .zip(geoms.iter().zip(common.iter()))
                .enumerate()
            {
                let ch = img.color.channels();
                let map = [
                    geom::map_src_channel(img.color, params.dst_color, 0) as i32,
                    geom::map_src_channel(img.color, params.dst_color, 1) as i32,
                    geom::map_src_channel(img.color, params.dst_color, 2) as i32,
                ];
                let src_ptr = self
                    .src_ptr_at(cm.src_off, cm.src_bytes)
                    .ok_or_else(|| "CUDA preprocessing source buffer is not allocated".to_string())?;
                let dst_ptr = (dest_ptr + (i * slot_bytes) as u64) as *mut c_void;
                let mut a_src = src_ptr;
                let mut a_dst = dst_ptr;
                let mut a_src_w = img.width as i32;
                let mut a_src_h = img.height as i32;
                let mut a_src_ch = ch as i32;
                let mut a_m0 = map[0];
                let mut a_m1 = map[1];
                let mut a_m2 = map[2];
                let mut a_dst_w = params.target_w as i32;
                let mut a_dst_h = params.target_h as i32;
                let mut a_cw = geom.content_w as i32;
                let mut a_ch = geom.content_h as i32;
                let mut a_left = geom.left as i32;
                let mut a_top = geom.top as i32;
                // CPU OpenCV sampling uses `(i + 0.5) * src_len / dst_len - 0.5`; the kernel
                // evaluates the same expression in f64 from these host-precomputed scales.
                let mut a_scale_x = img.width as f64 / geom.content_w as f64;
                let mut a_scale_y = img.height as f64 / geom.content_h as f64;
                let mut a_lut = self.lut.ptr as *mut c_void;
                let mut args: [*mut c_void; 17] = [
                    std::ptr::addr_of_mut!(a_src).cast(),
                    std::ptr::addr_of_mut!(a_dst).cast(),
                    std::ptr::addr_of_mut!(a_src_w).cast(),
                    std::ptr::addr_of_mut!(a_src_h).cast(),
                    std::ptr::addr_of_mut!(a_src_ch).cast(),
                    std::ptr::addr_of_mut!(a_m0).cast(),
                    std::ptr::addr_of_mut!(a_m1).cast(),
                    std::ptr::addr_of_mut!(a_m2).cast(),
                    std::ptr::addr_of_mut!(a_dst_w).cast(),
                    std::ptr::addr_of_mut!(a_dst_h).cast(),
                    std::ptr::addr_of_mut!(a_cw).cast(),
                    std::ptr::addr_of_mut!(a_ch).cast(),
                    std::ptr::addr_of_mut!(a_left).cast(),
                    std::ptr::addr_of_mut!(a_top).cast(),
                    std::ptr::addr_of_mut!(a_scale_x).cast(),
                    std::ptr::addr_of_mut!(a_scale_y).cast(),
                    std::ptr::addr_of_mut!(a_lut).cast(),
                ];
                cuda_driver::launch_kernel(func, grid, block, stream, &mut args)?;
            }
            Ok(())
        }

        #[allow(clippy::too_many_arguments)]
        fn launch_classification(
            &self,
            plans: &[ClassifyPlan],
            common: &[CommonPlan],
            images: &[CudaImage<'_>],
            params: &CudaPreprocessParams,
            dest_ptr: u64,
            slot_bytes: usize,
            stream: *mut c_void,
        ) -> Result<(), String> {
            for (i, (img, (plan, cm))) in images
                .iter()
                .zip(plans.iter().zip(common.iter()))
                .enumerate()
            {
                let ch = img.color.channels();
                let map = [
                    geom::map_src_channel(img.color, params.dst_color, 0) as i32,
                    geom::map_src_channel(img.color, params.dst_color, 1) as i32,
                    geom::map_src_channel(img.color, params.dst_color, 2) as i32,
                ];
                let src_ptr = self
                    .src_ptr_at(cm.src_off, cm.src_bytes)
                    .ok_or_else(|| "CUDA preprocessing source buffer is not allocated".to_string())?;
                let dst_ptr = (dest_ptr + (i * slot_bytes) as u64) as *mut c_void;
                let inter_ptr = (self.inter.ptr + plan.inter_off as u64) as *mut c_void;
                if plan.width_changed {
                    let h = plan
                        .h_plan
                        .ok_or_else(|| "missing horizontal PIL plan".to_string())?;
                    let h_offs = (self.plan.ptr + (h.offs * 8) as u64) as *const i64;
                    let h_taps = (self.plan.ptr + (h.taps * 8) as u64) as *const i64;
                    let mut a_src = src_ptr;
                    let mut a_inter = inter_ptr;
                    let mut a_src_w = img.width as i32;
                    let mut a_src_h = img.height as i32;
                    let mut a_src_ch = ch as i32;
                    let mut a_m0 = map[0];
                    let mut a_m1 = map[1];
                    let mut a_m2 = map[2];
                    let mut a_dw = plan.dst_w_resized as i32;
                    let mut a_left = plan.left as i32;
                    let mut a_tw = params.target_w as i32;
                    let mut a_offs = h_offs as *mut c_void;
                    let mut a_taps = h_taps as *mut c_void;
                    let mut args: [*mut c_void; 13] = [
                        std::ptr::addr_of_mut!(a_src).cast(),
                        std::ptr::addr_of_mut!(a_inter).cast(),
                        std::ptr::addr_of_mut!(a_src_w).cast(),
                        std::ptr::addr_of_mut!(a_src_h).cast(),
                        std::ptr::addr_of_mut!(a_src_ch).cast(),
                        std::ptr::addr_of_mut!(a_m0).cast(),
                        std::ptr::addr_of_mut!(a_m1).cast(),
                        std::ptr::addr_of_mut!(a_m2).cast(),
                        std::ptr::addr_of_mut!(a_dw).cast(),
                        std::ptr::addr_of_mut!(a_left).cast(),
                        std::ptr::addr_of_mut!(a_tw).cast(),
                        std::ptr::addr_of_mut!(a_offs).cast(),
                        std::ptr::addr_of_mut!(a_taps).cast(),
                    ];
                    let grid = (
                        params.target_w.div_ceil(32).max(1),
                        img.height.div_ceil(8).max(1),
                        1,
                    );
                    cuda_driver::launch_kernel(self.funcs.pil_h, grid, (32, 8, 1), stream, &mut args)?;
                }
                if plan.height_changed {
                    let v = plan
                        .v_plan
                        .ok_or_else(|| "missing vertical PIL plan".to_string())?;
                    let v_offs = (self.plan.ptr + (v.offs * 8) as u64) as *const i64;
                    let v_taps = (self.plan.ptr + (v.taps * 8) as u64) as *const i64;
                    let (base_ptr, base_w, base_ch, use_map, x_off) = if plan.width_changed {
                        (inter_ptr, params.target_w, 3i32, 0i32, 0i32)
                    } else {
                        (src_ptr, img.width, ch as i32, 1i32, plan.left as i32)
                    };
                    let (mm0, mm1, mm2) = if use_map != 0 { (map[0], map[1], map[2]) } else { (0, 0, 0) };
                    let mut a_base = base_ptr;
                    let mut a_base_w = base_w as i32;
                    let mut a_base_ch = base_ch;
                    let mut a_use_map = use_map;
                    let mut a_m0 = mm0;
                    let mut a_m1 = mm1;
                    let mut a_m2 = mm2;
                    let mut a_dst = dst_ptr;
                    let mut a_tw = params.target_w as i32;
                    let mut a_th = params.target_h as i32;
                    let mut a_xoff = x_off;
                    let mut a_yoff = plan.top as i32;
                    let mut a_dh = plan.dst_h_resized as i32;
                    let mut a_offs = v_offs as *mut c_void;
                    let mut a_taps = v_taps as *mut c_void;
                    let mut a_lut = self.lut.ptr as *mut c_void;
                    let mut args: [*mut c_void; 16] = [
                        std::ptr::addr_of_mut!(a_base).cast(),
                        std::ptr::addr_of_mut!(a_base_w).cast(),
                        std::ptr::addr_of_mut!(a_base_ch).cast(),
                        std::ptr::addr_of_mut!(a_use_map).cast(),
                        std::ptr::addr_of_mut!(a_m0).cast(),
                        std::ptr::addr_of_mut!(a_m1).cast(),
                        std::ptr::addr_of_mut!(a_m2).cast(),
                        std::ptr::addr_of_mut!(a_dst).cast(),
                        std::ptr::addr_of_mut!(a_tw).cast(),
                        std::ptr::addr_of_mut!(a_th).cast(),
                        std::ptr::addr_of_mut!(a_xoff).cast(),
                        std::ptr::addr_of_mut!(a_yoff).cast(),
                        std::ptr::addr_of_mut!(a_dh).cast(),
                        std::ptr::addr_of_mut!(a_offs).cast(),
                        std::ptr::addr_of_mut!(a_taps).cast(),
                        std::ptr::addr_of_mut!(a_lut).cast(),
                    ];
                    let func = if params.f16 { self.funcs.pil_v_f16 } else { self.funcs.pil_v_f32 };
                    let grid = (
                        params.target_w.div_ceil(32).max(1),
                        params.target_h.div_ceil(8).max(1),
                        1,
                    );
                    cuda_driver::launch_kernel(func, grid, (32, 8, 1), stream, &mut args)?;
                } else {
                    let (base_ptr, base_w, base_h, base_ch, use_map, x_off, y_off) = if plan.width_changed {
                        (inter_ptr, params.target_w, img.height, 3u32, 0i32, 0i32, plan.top as i32)
                    } else {
                        (
                            src_ptr,
                            img.width,
                            img.height,
                            ch as u32,
                            1i32,
                            plan.left as i32,
                            plan.top as i32,
                        )
                    };
                    let (mm0, mm1, mm2) = if use_map != 0 { (map[0], map[1], map[2]) } else { (0, 0, 0) };
                    let mut a_base = base_ptr;
                    let mut a_base_w = base_w as i32;
                    let mut a_base_h = base_h as i32;
                    let mut a_base_ch = base_ch as i32;
                    let mut a_use_map = use_map;
                    let mut a_m0 = mm0;
                    let mut a_m1 = mm1;
                    let mut a_m2 = mm2;
                    let mut a_dst = dst_ptr;
                    let mut a_tw = params.target_w as i32;
                    let mut a_th = params.target_h as i32;
                    let mut a_xoff = x_off;
                    let mut a_yoff = y_off;
                    let mut a_lut = self.lut.ptr as *mut c_void;
                    let mut args: [*mut c_void; 14] = [
                        std::ptr::addr_of_mut!(a_base).cast(),
                        std::ptr::addr_of_mut!(a_base_w).cast(),
                        std::ptr::addr_of_mut!(a_base_h).cast(),
                        std::ptr::addr_of_mut!(a_base_ch).cast(),
                        std::ptr::addr_of_mut!(a_use_map).cast(),
                        std::ptr::addr_of_mut!(a_m0).cast(),
                        std::ptr::addr_of_mut!(a_m1).cast(),
                        std::ptr::addr_of_mut!(a_m2).cast(),
                        std::ptr::addr_of_mut!(a_dst).cast(),
                        std::ptr::addr_of_mut!(a_tw).cast(),
                        std::ptr::addr_of_mut!(a_th).cast(),
                        std::ptr::addr_of_mut!(a_xoff).cast(),
                        std::ptr::addr_of_mut!(a_yoff).cast(),
                        std::ptr::addr_of_mut!(a_lut).cast(),
                    ];
                    let func = if params.f16 { self.funcs.pil_crop_f16 } else { self.funcs.pil_crop_f32 };
                    let grid = (
                        params.target_w.div_ceil(32).max(1),
                        params.target_h.div_ceil(8).max(1),
                        1,
                    );
                    cuda_driver::launch_kernel(func, grid, (32, 8, 1), stream, &mut args)?;
                }
            }
            Ok(())
        }

        fn src_ptr_at(&self, off: usize, len: usize) -> Option<*mut c_void> {
            let end = off.checked_add(len)?;
            if end > self.src.cap || self.src.ptr == 0 {
                return None;
            }
            Some((self.src.ptr + off as u64) as *mut c_void)
        }
    }

    /// Append `plan` to the flat plan buffer uploaded to the device. Each tap is stored as two
    /// i64 slots (`off as i64`, `w as i64`); the kernels read them as `PlanTap { off, w: i32 }`
    /// (little-endian low half of the second slot, high half zero since weights are >= 0).
    fn append_plan(data: &mut Vec<i64>, plan: &PilPlan) -> PlanRef {
        let offs = data.len();
        for &o in &plan.offsets {
            data.push(o as i64);
        }
        let taps = data.len();
        for t in &plan.taps {
            data.push(t.off as i64);
            data.push(t.w as i64);
        }
        PlanRef { offs, taps }
    }
}

/// GPU-vs-CPU conformance for the fused preprocessing kernels. These tests drive the CUDA
/// kernels directly (no ONNX Runtime session or model package needed) and are skipped when no
/// CUDA device/driver is available. Tolerance contract:
/// - letterbox: sample positions are computed in f64 on both sides; the GPU applies the
///   bilinear weights in f32 versus f64 on the CPU and normalizes through the host-uploaded
///   `/255` table, so a sample landing within f32 rounding error of a `.5` quantization boundary
///   may round to the adjacent `u8` step; each output element is within `1/255` (plus one FP16
///   ulp when the output is rounded to FP16) of the CPU result.
/// - classification: PIL resize/center-crop fixed-point taps are computed identically on the
///   host and applied with exact integer arithmetic on the GPU, so results are bit-identical.
#[cfg(all(test, windows))]
mod tests {
    use super::*;
    use crate::geom::{self, ImageRef};
    use crate::manifest::{ColorFormat, Task};
    use crate::runtime::cuda_driver;

    const CAP: usize = 64 * 1024 * 1024;

    struct Case {
        w: u32,
        h: u32,
        src_color: ColorFormat,
        dst_color: ColorFormat,
        target_w: u32,
        target_h: u32,
        seed: u64,
    }

    fn available() -> Option<CudaPreprocessor> {
        match CudaPreprocessor::new(0, CAP) {
            Ok(pre) => Some(pre),
            Err(e) => {
                eprintln!("skipping CUDA preprocessing conformance test: {e}");
                None
            }
        }
    }

    fn make_pixels(w: u32, h: u32, color: ColorFormat, seed: u64) -> Vec<u8> {
        let n = w as usize * h as usize * color.channels();
        (0..n).map(|i| ((i as u64 * 37 + seed * 53 + 11) % 256) as u8).collect()
    }

    fn preprocess_gpu(pre: &mut CudaPreprocessor, images: &[CudaImage<'_>], params: &CudaPreprocessParams) -> Vec<u8> {
        let elem = if params.f16 { 2 } else { 4 };
        let bytes = images.len() * 3 * params.target_h as usize * params.target_w as usize * elem;
        let ptr = cuda_driver::mem_alloc(bytes).expect("cuMemAlloc");
        let ready = pre.preprocess(images, params, ptr as *mut c_void, bytes);
        if !ready {
            cuda_driver::mem_free(ptr);
            let reason = pre.inner.disabled_reason.clone();
            assert!(pre.is_available(), "CUDA preprocessing failed: {reason:?}");
            panic!("CUDA preprocessing declined an applicable request");
        }
        let mut host = vec![0u8; bytes];
        cuda_driver::memcpy_dtoh(host.as_mut_ptr().cast(), ptr, bytes).expect("cuMemcpyDtoH");
        cuda_driver::mem_free(ptr);
        host
    }

    fn cpu_f32(case: &Case, pixels: &[u8], task: Task) -> Vec<f32> {
        let mut buf = vec![0f32; 3 * case.target_w as usize * case.target_h as usize];
        let src = ImageRef::new(case.w, case.h, case.src_color, pixels);
        geom::preprocess_for_profile_into(src, case.target_w, case.target_h, case.dst_color, task, None, &mut buf)
            .expect("CPU preprocessing");
        buf
    }

    fn cpu_f16_bits(case: &Case, pixels: &[u8], task: Task) -> Vec<u16> {
        let mut buf = vec![half::f16::from_f32(0.0); 3 * case.target_w as usize * case.target_h as usize];
        let src = ImageRef::new(case.w, case.h, case.src_color, pixels);
        geom::preprocess_for_profile_into(src, case.target_w, case.target_h, case.dst_color, task, None, &mut buf)
            .expect("CPU preprocessing");
        buf.iter().map(|v| v.to_bits()).collect()
    }

    fn raw_f32(raw: &[u8]) -> Vec<f32> {
        raw.as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    }

    fn raw_u32_bits(raw: &[u8]) -> Vec<u32> {
        raw.as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect()
    }

    fn raw_f16_bits(raw: &[u8]) -> Vec<u16> {
        raw.as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes(*c))
            .collect()
    }

    fn raw_f32_from_f16(raw: &[u8]) -> Vec<f32> {
        raw_f16_bits(raw)
            .into_iter()
            .map(|b| half::f16::from_bits(b).to_f32())
            .collect()
    }

    fn letterbox_cases() -> Vec<Case> {
        let mut cases = Vec::new();
        let combos = [
            (ColorFormat::Rgb, ColorFormat::Bgr),
            (ColorFormat::Bgr, ColorFormat::Rgb),
            (ColorFormat::Rgb, ColorFormat::Rgb),
            (ColorFormat::Gray, ColorFormat::Rgb),
            (ColorFormat::Gray, ColorFormat::Bgr),
        ];
        let sizes = [(13u32, 7u32), (7, 13), (16, 16), (1, 1), (33, 21), (2, 3)];
        for (i, &(src_color, dst_color)) in combos.iter().enumerate() {
            for &(w, h) in &sizes {
                cases.push(Case { w, h, src_color, dst_color, target_w: 24, target_h: 20, seed: (i * 7) as u64 });
            }
        }
        cases
    }

    fn classification_cases() -> Vec<Case> {
        let mut cases = Vec::new();
        let combos = [
            (ColorFormat::Rgb, ColorFormat::Bgr),
            (ColorFormat::Bgr, ColorFormat::Rgb),
            (ColorFormat::Gray, ColorFormat::Bgr),
        ];
        let sizes = [
            (13u32, 7u32),
            (7, 13),
            (16, 16),
            (33, 21),
            (8, 16),   // width changes only
            (16, 8),   // height changes only
            (40, 30),  // center crop both axes
            (1, 1),
        ];
        for (i, &(src_color, dst_color)) in combos.iter().enumerate() {
            for &(w, h) in &sizes {
                cases.push(Case { w, h, src_color, dst_color, target_w: 16, target_h: 16, seed: (i * 11) as u64 });
            }
        }
        // Non-square target: plain resize without center crop.
        for &(w, h, src_color, dst_color) in &[
            (13u32, 7u32, ColorFormat::Rgb, ColorFormat::Bgr),
            (32, 24, ColorFormat::Gray, ColorFormat::Rgb),
            (24, 20, ColorFormat::Bgr, ColorFormat::Rgb),
            // Single-axis changes against a non-square target: height only (vertical pass reads
            // the source with the channel map) and width only (horizontal pass + crop kernel).
            (24, 30, ColorFormat::Rgb, ColorFormat::Bgr),
            (24, 30, ColorFormat::Gray, ColorFormat::Rgb),
            (30, 20, ColorFormat::Rgb, ColorFormat::Bgr),
            (30, 20, ColorFormat::Gray, ColorFormat::Bgr),
            (30, 20, ColorFormat::Bgr, ColorFormat::Rgb),
        ] {
            cases.push(Case { w, h, src_color, dst_color, target_w: 24, target_h: 20, seed: 99 });
        }
        cases
    }

    /// Alternating 0/255 byte pattern: maximizes the bilinear difference between f32 and f64
    /// sample positions on extreme downscales.
    fn alternating_pixels(w: u32, h: u32, color: ColorFormat) -> Vec<u8> {
        let n = w as usize * h as usize * color.channels();
        (0..n).map(|i| if i % 2 == 0 { 0 } else { 255 }).collect()
    }

    #[test]
    fn letterbox_gpu_matches_cpu_within_one_step() {
        let Some(mut pre) = available() else { return };
        for case in letterbox_cases() {
            let pixels = make_pixels(case.w, case.h, case.src_color, case.seed);
            let image = CudaImage { width: case.w, height: case.h, color: case.src_color, pixels: &pixels };
            for f16 in [false, true] {
                let params = CudaPreprocessParams {
                    target_w: case.target_w,
                    target_h: case.target_h,
                    dst_color: case.dst_color,
                    task: Task::Detection,
                    f16,
                };
                let raw = preprocess_gpu(&mut pre, std::slice::from_ref(&image), &params);
                let (gpu, cpu): (Vec<f32>, Vec<f32>) = if f16 {
                    let cpu_f16 = cpu_f16_bits(&case, &pixels, Task::Detection);
                    let cpu = cpu_f16.iter().map(|&b| half::f16::from_bits(b).to_f32()).collect();
                    (raw_f32_from_f16(&raw), cpu)
                } else {
                    (raw_f32(&raw), cpu_f32(&case, &pixels, Task::Detection))
                };
                assert_eq!(gpu.len(), cpu.len(), "element count for {}x{}", case.w, case.h);
                // 1 u8 step (1/255) plus FP16 rounding of that step.
                let tol = 1.0 / 255.0 + if f16 { 1.0 / 1024.0 } else { 1e-6 };
                for (i, (&g, &c)) in gpu.iter().zip(&cpu).enumerate() {
                    assert!(
                        (g - c).abs() <= tol,
                        "letterbox {}x{} ({} -> {}) target {}x{} f16={f16}: element {i} GPU {g} vs CPU {c} exceeds {tol}",
                        case.w,
                        case.h,
                        case.src_color.as_str(),
                        case.dst_color.as_str(),
                        case.target_w,
                        case.target_h
                    );
                }
            }
        }
    }

    #[test]
    fn letterbox_large_downscale_keeps_one_step_tolerance() {
        // A 65536-pixel source axis downscaled to 1000: a f32 sample scale drifts by ~5.6e-3 px,
        // enough for the alternating 0/255 pattern to differ by two u8 steps; the f64 scale only
        // leaves f32 interpolation rounding (at most one u8 step).
        let Some(mut pre) = available() else { return };
        let cases = [
            Case { w: 65536, h: 1, src_color: ColorFormat::Rgb, dst_color: ColorFormat::Bgr, target_w: 1000, target_h: 1, seed: 5 },
            Case { w: 1, h: 65536, src_color: ColorFormat::Rgb, dst_color: ColorFormat::Bgr, target_w: 1, target_h: 1000, seed: 5 },
        ];
        for case in cases {
            let pixels = alternating_pixels(case.w, case.h, case.src_color);
            let image = CudaImage { width: case.w, height: case.h, color: case.src_color, pixels: &pixels };
            for f16 in [false, true] {
                let params = CudaPreprocessParams {
                    target_w: case.target_w,
                    target_h: case.target_h,
                    dst_color: case.dst_color,
                    task: Task::Detection,
                    f16,
                };
                let raw = preprocess_gpu(&mut pre, std::slice::from_ref(&image), &params);
                let (gpu, cpu): (Vec<f32>, Vec<f32>) = if f16 {
                    let cpu_f16 = cpu_f16_bits(&case, &pixels, Task::Detection);
                    let cpu = cpu_f16.iter().map(|&b| half::f16::from_bits(b).to_f32()).collect();
                    (raw_f32_from_f16(&raw), cpu)
                } else {
                    (raw_f32(&raw), cpu_f32(&case, &pixels, Task::Detection))
                };
                let tol = 1.0 / 255.0 + if f16 { 1.0 / 1024.0 } else { 1e-6 };
                for (i, (&g, &c)) in gpu.iter().zip(&cpu).enumerate() {
                    assert!(
                        (g - c).abs() <= tol,
                        "large letterbox {}x{} -> {}x{} f16={f16}: element {i} GPU {g} vs CPU {c} exceeds {tol}",
                        case.w,
                        case.h,
                        case.target_w,
                        case.target_h
                    );
                }
            }
        }
    }

    #[test]
    fn classification_gpu_matches_cpu_bit_exact() {
        let Some(mut pre) = available() else { return };
        for case in classification_cases() {
            let pixels = make_pixels(case.w, case.h, case.src_color, case.seed);
            let image = CudaImage { width: case.w, height: case.h, color: case.src_color, pixels: &pixels };
            for f16 in [false, true] {
                let params = CudaPreprocessParams {
                    target_w: case.target_w,
                    target_h: case.target_h,
                    dst_color: case.dst_color,
                    task: Task::Classification,
                    f16,
                };
                let raw = preprocess_gpu(&mut pre, std::slice::from_ref(&image), &params);
                let (gpu, cpu): (Vec<u32>, Vec<u32>) = if f16 {
                    let gpu = raw_f16_bits(&raw).into_iter().map(u32::from).collect();
                    let cpu = cpu_f16_bits(&case, &pixels, Task::Classification)
                        .into_iter()
                        .map(u32::from)
                        .collect();
                    (gpu, cpu)
                } else {
                    let cpu: Vec<u32> = cpu_f32(&case, &pixels, Task::Classification)
                        .iter()
                        .map(|v| v.to_bits())
                        .collect();
                    (raw_u32_bits(&raw), cpu)
                };
                assert_eq!(gpu.len(), cpu.len(), "element count for {}x{}", case.w, case.h);
                assert_eq!(
                    gpu, cpu,
                    "classification {}x{} ({} -> {}) target {}x{} f16={f16}: bit-exact mismatch",
                    case.w,
                    case.h,
                    case.src_color.as_str(),
                    case.dst_color.as_str(),
                    case.target_w,
                    case.target_h
                );
            }
        }
    }

    #[test]
    fn batched_items_fill_consecutive_slots() {
        let Some(mut pre) = available() else { return };
        let specs = [
            Case { w: 13, h: 7, src_color: ColorFormat::Rgb, dst_color: ColorFormat::Bgr, target_w: 16, target_h: 16, seed: 1 },
            Case { w: 9, h: 11, src_color: ColorFormat::Gray, dst_color: ColorFormat::Rgb, target_w: 16, target_h: 16, seed: 2 },
        ];
        let buffers: Vec<Vec<u8>> = specs
            .iter()
            .map(|c| make_pixels(c.w, c.h, c.src_color, c.seed))
            .collect();
        let images: Vec<CudaImage<'_>> = specs
            .iter()
            .zip(&buffers)
            .map(|(c, pixels)| CudaImage { width: c.w, height: c.h, color: c.src_color, pixels })
            .collect();
        for task in [Task::Detection, Task::Classification] {
            for f16 in [false, true] {
                let params = CudaPreprocessParams { target_w: 16, target_h: 16, dst_color: ColorFormat::Bgr, task, f16 };
                let raw = preprocess_gpu(&mut pre, &images, &params);
                let slot_elems = 3 * 16 * 16;
                let slot_bytes = slot_elems * if f16 { 2 } else { 4 };
                for (i, (case, pixels)) in specs.iter().zip(&buffers).enumerate() {
                    let slot = &raw[i * slot_bytes..(i + 1) * slot_bytes];
                    let ok = if f16 {
                        raw_f16_bits(slot) == cpu_f16_bits(case, pixels, task)
                    } else {
                        raw_u32_bits(slot)
                            == cpu_f32(case, pixels, task).iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                    };
                    assert!(ok, "slot {i} mismatch for task {task:?} f16={f16}");
                }
            }
        }
    }

    #[test]
    fn declined_requests_fall_back_without_disabling() {
        // A request over the device scratch cap is declined for the CPU path and leaves the
        // preprocessor usable for later requests.
        let Ok(mut tiny) = CudaPreprocessor::new(0, 16) else { return };
        let pixels = make_pixels(8, 8, ColorFormat::Rgb, 3);
        let image = CudaImage { width: 8, height: 8, color: ColorFormat::Rgb, pixels: &pixels };
        let params = CudaPreprocessParams {
            target_w: 16,
            target_h: 16,
            dst_color: ColorFormat::Rgb,
            task: Task::Detection,
            f16: false,
        };
        let bytes = 3 * 16 * 16 * 4;
        let ptr = cuda_driver::mem_alloc(bytes).expect("cuMemAlloc");
        assert!(!tiny.preprocess(std::slice::from_ref(&image), &params, ptr as *mut c_void, bytes));
        assert!(tiny.is_available());
        let Some(mut pre) = available() else {
            cuda_driver::mem_free(ptr);
            return;
        };
        // Color reduction is validated by the CPU path (exact error and item index).
        let params = CudaPreprocessParams { dst_color: ColorFormat::Gray, ..params };
        assert!(!pre.preprocess(std::slice::from_ref(&image), &params, ptr as *mut c_void, bytes));
        assert!(pre.is_available());
        // Zero-sized images are rejected by the CPU path as well.
        let params = CudaPreprocessParams { dst_color: ColorFormat::Rgb, ..params };
        let empty: [u8; 0] = [];
        let zero = CudaImage { width: 0, height: 8, color: ColorFormat::Rgb, pixels: &empty };
        assert!(!pre.preprocess(std::slice::from_ref(&zero), &params, ptr as *mut c_void, bytes));
        assert!(pre.is_available());
        cuda_driver::mem_free(ptr);
    }
}
