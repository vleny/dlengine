// Fused GPU preprocessing kernels for dlengine.
//
// Compiled offline to PTX and embedded into the binary; the driver JIT-compiles the PTX for
// the installed GPU. No CUDA toolkit or NVRTC is required at build time or at runtime.
//
// Regenerate (developer machine with clang; see README "GPU 预处理"):
//   clang -x cuda --cuda-device-only -nocudalib -nocudainc --cuda-gpu-arch=sm_60 -O3 -S \
//         -o src/cuda/preprocess.ptx src/cuda/preprocess.cu
//
// Arithmetic mirrors src/geom.rs:
// - letterbox: OpenCV half-pixel bilinear. Sample coordinates are computed in f64 from the
//   host-precomputed axis scales (the CPU sample tables use f64 as well), the bilinear weights
//   are applied in f32 and the u8 rounding is half away from zero. The result equals the CPU
//   path except where the f32 interpolation rounds across a `.5` quantization boundary, which
//   can only shift an element by one u8 step (1/255). Normalization looks up a 256-entry f32
//   table (`q as f32 / 255.0`) uploaded by the host, bit-identical to the CPU division.
// - classification: two-pass PIL fixed-point (1<<22 weights, 1<<21 rounding bias). The host
//   computes the same sample plans; the kernel accumulates in i32 (weights are non-negative and
//   the worst-case sum at the 65536-pixel input limit stays below 2^31, so it yields the same
//   bits as the CPU's i64 accumulation).

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#else
// clang CUDA mode without CUDA headers.
#define __global__ __attribute__((global))
#define __device__ __attribute__((device))
#define __host__ __attribute__((host))
#define __forceinline__ __inline__ __attribute__((always_inline))
#include <__clang_cuda_builtin_vars.h>
#endif

__device__ __forceinline__ unsigned short f32_to_f16(float v) {
	unsigned short h;
	asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(v));
	return h;
}

template <typename OutT> __device__ __forceinline__ OutT store_value(float v);
template <> __device__ __forceinline__ float store_value<float>(float v) { return v; }
template <> __device__ __forceinline__ unsigned short store_value<unsigned short>(float v) { return f32_to_f16(v); }

// Round v (in [0, 255]) to the nearest integer, half away from zero, then look up v / 255.
// `norm_lut` holds the 256 CPU-identical `q as f32 / 255.0` values.
__device__ __forceinline__ float quantize_normalize(float v, const float* __restrict__ norm_lut) {
	if (v <= 0.0f) return 0.0f;
	if (v >= 255.0f) return 1.0f;
	int fl = (int)v;
	float frac = v - (float)fl;
	int q = fl + (frac >= 0.5f ? 1 : 0);
	if (q > 255) q = 255;
	return norm_lut[q];
}

template <typename OutT>
__device__ __forceinline__ void letterbox_impl(
	const unsigned char* __restrict__ src,
	OutT* __restrict__ dst,
	int src_w, int src_h, int src_ch,
	int m0, int m1, int m2,
	int dst_w, int dst_h,
	int content_w, int content_h, int left, int top,
	double scale_x, double scale_y,
	const float* __restrict__ norm_lut
) {
	int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
	int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
	if (x >= dst_w || y >= dst_h) return;
	int hw = dst_w * dst_h;
	int di = y * dst_w + x;
	float r, g, b;
	int rx = x - left;
	int ry = y - top;
	if (rx < 0 || ry < 0 || rx >= content_w || ry >= content_h) {
		float pad = norm_lut[114];
		r = pad; g = pad; b = pad;
	} else {
		// Sample position in f64 (same as the CPU tables); only the weights and the bilinear
		// mix are evaluated in f32.
		double fx = ((double)rx + 0.5) * scale_x - 0.5;
		double fy = ((double)ry + 0.5) * scale_y - 0.5;
		double max_x = (double)(src_w - 1);
		double max_y = (double)(src_h - 1);
		if (fx < 0.0) fx = 0.0;
		if (fx > max_x) fx = max_x;
		if (fy < 0.0) fy = 0.0;
		if (fy > max_y) fy = max_y;
		int x0 = (int)fx;
		int y0 = (int)fy;
		int x1 = x0 + 1 < src_w ? x0 + 1 : src_w - 1;
		int y1 = y0 + 1 < src_h ? y0 + 1 : src_h - 1;
		float dx = (float)(fx - (double)x0);
		float dy = (float)(fy - (double)y0);
		float omx = 1.0f - dx;
		float omy = 1.0f - dy;
		const unsigned char* row0 = src + (unsigned long long)y0 * (unsigned long long)src_w * (unsigned long long)src_ch;
		const unsigned char* row1 = src + (unsigned long long)y1 * (unsigned long long)src_w * (unsigned long long)src_ch;
		int o00 = x0 * src_ch;
		int o10 = x1 * src_ch;
		float top_r = (float)row0[o00 + m0] * omx + (float)row0[o10 + m0] * dx;
		float bot_r = (float)row1[o00 + m0] * omx + (float)row1[o10 + m0] * dx;
		r = quantize_normalize(top_r * omy + bot_r * dy, norm_lut);
		float top_g = (float)row0[o00 + m1] * omx + (float)row0[o10 + m1] * dx;
		float bot_g = (float)row1[o00 + m1] * omx + (float)row1[o10 + m1] * dx;
		g = quantize_normalize(top_g * omy + bot_g * dy, norm_lut);
		float top_b = (float)row0[o00 + m2] * omx + (float)row0[o10 + m2] * dx;
		float bot_b = (float)row1[o00 + m2] * omx + (float)row1[o10 + m2] * dx;
		b = quantize_normalize(top_b * omy + bot_b * dy, norm_lut);
	}
	dst[di] = store_value<OutT>(r);
	dst[hw + di] = store_value<OutT>(g);
	dst[2 * hw + di] = store_value<OutT>(b);
}

#define DEFINE_LETTERBOX(NAME, OUT) \
	extern "C" __global__ void NAME( \
		const unsigned char* __restrict__ src, OUT* __restrict__ dst, \
		int src_w, int src_h, int src_ch, int m0, int m1, int m2, \
		int dst_w, int dst_h, int content_w, int content_h, int left, int top, \
		double scale_x, double scale_y, const float* __restrict__ norm_lut) { \
		letterbox_impl<OUT>(src, dst, src_w, src_h, src_ch, m0, m1, m2, dst_w, dst_h, \
			content_w, content_h, left, top, scale_x, scale_y, norm_lut); \
	}

DEFINE_LETTERBOX(letterbox_f32, float)
DEFINE_LETTERBOX(letterbox_f16, unsigned short)

// Layout of one interleaved (offset, weight) tap in `taps`: the host stores two i64 slots per
// tap, the first is the byte offset and the low 32 bits of the second hold the non-negative
// i32 fixed-point weight (the high 32 bits are zero). Reading it as this struct lets the
// compiler use 32-bit loads and arithmetic instead of emulated 64-bit operations.
struct PlanTap {
	long long off;
	int w;
	int pad;
};
static_assert(sizeof(PlanTap) == 16, "PlanTap must match the host's two-i64 tap layout");

__device__ __forceinline__ unsigned char clip8(int s) {
	int v = s >> 22;
	if (v < 0) v = 0;
	if (v > 255) v = 255;
	return (unsigned char)v;
}

// Horizontal pass of the two-pass PIL resize, producing the crop columns in dst_color.
// `taps` stores interleaved (offset, weight) pairs as i64; `offs` holds tap start indices.
extern "C" __global__ void pil_h(
	const unsigned char* __restrict__ src,
	unsigned char* __restrict__ inter,
	int src_w, int src_h, int src_ch,
	int m0, int m1, int m2,
	int dst_w_resized, int left, int target_w,
	const long long* __restrict__ offs,
	const long long* __restrict__ taps
) {
	int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
	int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
	if (x >= target_w || y >= src_h) return;
	unsigned char* out = inter + ((unsigned long long)y * (unsigned long long)target_w + (unsigned long long)x) * 3;
	int xi = left + x;
	if (xi >= dst_w_resized) {
		out[0] = 0; out[1] = 0; out[2] = 0;
		return;
	}
	const unsigned char* row = src + (unsigned long long)y * (unsigned long long)src_w * (unsigned long long)src_ch;
	const PlanTap* __restrict__ pt = (const PlanTap*)taps;
	int s0 = 1 << 21;
	int s1 = 1 << 21;
	int s2 = 1 << 21;
	long long start = offs[xi];
	long long end = offs[xi + 1];
	for (long long t = start; t < end; ++t) {
		long long off = pt[t].off;
		int w = pt[t].w;
		s0 += (int)row[off + m0] * w;
		s1 += (int)row[off + m1] * w;
		s2 += (int)row[off + m2] * w;
	}
	out[0] = clip8(s0);
	out[1] = clip8(s1);
	out[2] = clip8(s2);
}

template <typename OutT>
__device__ __forceinline__ void pil_v_impl(
	const unsigned char* __restrict__ base,
	int base_w, int base_ch, int use_map,
	int m0, int m1, int m2,
	OutT* __restrict__ dst,
	int target_w, int target_h, int x_off, int y_off, int dst_h_resized,
	const long long* __restrict__ offs,
	const long long* __restrict__ taps,
	const float* __restrict__ norm_lut
) {
	int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
	int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
	if (x >= target_w || y >= target_h) return;
	int hw = target_w * target_h;
	int di = y * target_w + x;
	int xs = x_off + x;
	int sy = y_off + y;
	if (xs >= base_w || sy >= dst_h_resized) {
		OutT zero = store_value<OutT>(0.0f);
		dst[di] = zero;
		dst[hw + di] = zero;
		dst[2 * hw + di] = zero;
		return;
	}
	int sc0 = use_map ? m0 : 0;
	int sc1 = use_map ? m1 : 1;
	int sc2 = use_map ? m2 : 2;
	const unsigned char* col = base + (unsigned long long)xs * (unsigned long long)base_ch;
	const PlanTap* __restrict__ pt = (const PlanTap*)taps;
	int s0 = 1 << 21;
	int s1 = 1 << 21;
	int s2 = 1 << 21;
	long long start = offs[sy];
	long long end = offs[sy + 1];
	for (long long t = start; t < end; ++t) {
		long long off = pt[t].off;
		int w = pt[t].w;
		const unsigned char* p = col + off;
		s0 += (int)p[sc0] * w;
		s1 += (int)p[sc1] * w;
		s2 += (int)p[sc2] * w;
	}
	dst[di] = store_value<OutT>(norm_lut[clip8(s0)]);
	dst[hw + di] = store_value<OutT>(norm_lut[clip8(s1)]);
	dst[2 * hw + di] = store_value<OutT>(norm_lut[clip8(s2)]);
}

#define DEFINE_PIL_V(NAME, OUT) \
	extern "C" __global__ void NAME( \
		const unsigned char* __restrict__ base, int base_w, int base_ch, int use_map, \
		int m0, int m1, int m2, OUT* __restrict__ dst, \
		int target_w, int target_h, int x_off, int y_off, int dst_h_resized, \
		const long long* __restrict__ offs, const long long* __restrict__ taps, \
		const float* __restrict__ norm_lut) { \
		pil_v_impl<OUT>(base, base_w, base_ch, use_map, m0, m1, m2, dst, target_w, target_h, \
			x_off, y_off, dst_h_resized, offs, taps, norm_lut); \
	}

DEFINE_PIL_V(pil_v_f32, float)
DEFINE_PIL_V(pil_v_f16, unsigned short)

template <typename OutT>
__device__ __forceinline__ void pil_crop_impl(
	const unsigned char* __restrict__ base,
	int base_w, int base_h, int base_ch, int use_map,
	int m0, int m1, int m2,
	OutT* __restrict__ dst,
	int target_w, int target_h, int x_off, int y_off,
	const float* __restrict__ norm_lut
) {
	int x = (int)(blockIdx.x * blockDim.x + threadIdx.x);
	int y = (int)(blockIdx.y * blockDim.y + threadIdx.y);
	if (x >= target_w || y >= target_h) return;
	int hw = target_w * target_h;
	int di = y * target_w + x;
	int xs = x_off + x;
	int ys = y_off + y;
	if (xs >= base_w || ys >= base_h) {
		OutT zero = store_value<OutT>(0.0f);
		dst[di] = zero;
		dst[hw + di] = zero;
		dst[2 * hw + di] = zero;
		return;
	}
	int sc0 = use_map ? m0 : 0;
	int sc1 = use_map ? m1 : 1;
	int sc2 = use_map ? m2 : 2;
	const unsigned char* p = base + (((unsigned long long)ys * (unsigned long long)base_w + (unsigned long long)xs) * (unsigned long long)base_ch);
	dst[di] = store_value<OutT>(norm_lut[p[sc0]]);
	dst[hw + di] = store_value<OutT>(norm_lut[p[sc1]]);
	dst[2 * hw + di] = store_value<OutT>(norm_lut[p[sc2]]);
}

#define DEFINE_PIL_CROP(NAME, OUT) \
	extern "C" __global__ void NAME( \
		const unsigned char* __restrict__ base, int base_w, int base_h, int base_ch, int use_map, \
		int m0, int m1, int m2, OUT* __restrict__ dst, \
		int target_w, int target_h, int x_off, int y_off, const float* __restrict__ norm_lut) { \
		pil_crop_impl<OUT>(base, base_w, base_h, base_ch, use_map, m0, m1, m2, dst, target_w, \
			target_h, x_off, y_off, norm_lut); \
	}

DEFINE_PIL_CROP(pil_crop_f32, float)
DEFINE_PIL_CROP(pil_crop_f16, unsigned short)
