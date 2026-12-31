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
// - letterbox: OpenCV half-pixel bilinear (f32 weights), u8 rounding half away from zero,
//   then /255 so the output equals the CPU path except for rare 1-LSB rounding differences
//   caused by f32 vs f64 weights.
// - classification: two-pass PIL fixed-point (1<<22 weights, 1<<21 rounding bias, i64 sums),
//   which is bit-identical to the CPU path.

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

__device__ __forceinline__ float normalized_byte(int q) {
	float f = (float)q;
	float out;
	// Correctly rounded division matches Rust's `q as f32 / 255.0` bit for bit.
	asm("div.rn.f32 %0, %1, 0f437F0000;" : "=f"(out) : "f"(f));
	return out;
}

template <typename OutT> __device__ __forceinline__ OutT store_value(float v);
template <> __device__ __forceinline__ float store_value<float>(float v) { return v; }
template <> __device__ __forceinline__ unsigned short store_value<unsigned short>(float v) { return f32_to_f16(v); }

// Round v (in [0, 255]) to the nearest integer, half away from zero, then normalize by /255.
__device__ __forceinline__ float quantize_normalize(float v) {
	if (v <= 0.0f) return 0.0f;
	if (v >= 255.0f) return 1.0f;
	int fl = (int)v;
	float frac = v - (float)fl;
	int q = fl + (frac >= 0.5f ? 1 : 0);
	if (q > 255) q = 255;
	return normalized_byte(q);
}

template <typename OutT>
__device__ __forceinline__ void letterbox_impl(
	const unsigned char* __restrict__ src,
	OutT* __restrict__ dst,
	int src_w, int src_h, int src_ch,
	int m0, int m1, int m2,
	int dst_w, int dst_h,
	int content_w, int content_h, int left, int top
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
		float pad = normalized_byte(114);
		r = pad; g = pad; b = pad;
	} else {
		float fx = ((float)rx + 0.5f) * ((float)src_w / (float)content_w) - 0.5f;
		float fy = ((float)ry + 0.5f) * ((float)src_h / (float)content_h) - 0.5f;
		float max_x = (float)(src_w - 1);
		float max_y = (float)(src_h - 1);
		if (fx < 0.0f) fx = 0.0f;
		if (fx > max_x) fx = max_x;
		if (fy < 0.0f) fy = 0.0f;
		if (fy > max_y) fy = max_y;
		int x0 = (int)fx;
		int y0 = (int)fy;
		int x1 = x0 + 1 < src_w ? x0 + 1 : src_w - 1;
		int y1 = y0 + 1 < src_h ? y0 + 1 : src_h - 1;
		float dx = fx - (float)x0;
		float dy = fy - (float)y0;
		float omx = 1.0f - dx;
		float omy = 1.0f - dy;
		const unsigned char* row0 = src + (unsigned long long)y0 * (unsigned long long)src_w * (unsigned long long)src_ch;
		const unsigned char* row1 = src + (unsigned long long)y1 * (unsigned long long)src_w * (unsigned long long)src_ch;
		int o00 = x0 * src_ch;
		int o10 = x1 * src_ch;
		float top_r = (float)row0[o00 + m0] * omx + (float)row0[o10 + m0] * dx;
		float bot_r = (float)row1[o00 + m0] * omx + (float)row1[o10 + m0] * dx;
		r = quantize_normalize(top_r * omy + bot_r * dy);
		float top_g = (float)row0[o00 + m1] * omx + (float)row0[o10 + m1] * dx;
		float bot_g = (float)row1[o00 + m1] * omx + (float)row1[o10 + m1] * dx;
		g = quantize_normalize(top_g * omy + bot_g * dy);
		float top_b = (float)row0[o00 + m2] * omx + (float)row0[o10 + m2] * dx;
		float bot_b = (float)row1[o00 + m2] * omx + (float)row1[o10 + m2] * dx;
		b = quantize_normalize(top_b * omy + bot_b * dy);
	}
	dst[di] = store_value<OutT>(r);
	dst[hw + di] = store_value<OutT>(g);
	dst[2 * hw + di] = store_value<OutT>(b);
}

#define DEFINE_LETTERBOX(NAME, OUT) \
	extern "C" __global__ void NAME( \
		const unsigned char* __restrict__ src, OUT* __restrict__ dst, \
		int src_w, int src_h, int src_ch, int m0, int m1, int m2, \
		int dst_w, int dst_h, int content_w, int content_h, int left, int top) { \
		letterbox_impl<OUT>(src, dst, src_w, src_h, src_ch, m0, m1, m2, dst_w, dst_h, content_w, content_h, left, top); \
	}

DEFINE_LETTERBOX(letterbox_f32, float)
DEFINE_LETTERBOX(letterbox_f16, unsigned short)

__device__ __forceinline__ unsigned char clip8(long long s) {
	long long v = s >> 22;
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
	long long s0 = 1LL << 21;
	long long s1 = 1LL << 21;
	long long s2 = 1LL << 21;
	long long start = offs[xi];
	long long end = offs[xi + 1];
	for (long long t = start; t < end; ++t) {
		long long off = taps[2 * t];
		long long w = taps[2 * t + 1];
		s0 += (long long)row[off + m0] * w;
		s1 += (long long)row[off + m1] * w;
		s2 += (long long)row[off + m2] * w;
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
	const long long* __restrict__ taps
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
	long long s0 = 1LL << 21;
	long long s1 = 1LL << 21;
	long long s2 = 1LL << 21;
	long long start = offs[sy];
	long long end = offs[sy + 1];
	for (long long t = start; t < end; ++t) {
		long long off = taps[2 * t];
		long long w = taps[2 * t + 1];
		const unsigned char* p = col + off;
		s0 += (long long)p[sc0] * w;
		s1 += (long long)p[sc1] * w;
		s2 += (long long)p[sc2] * w;
	}
	dst[di] = store_value<OutT>(normalized_byte((int)clip8(s0)));
	dst[hw + di] = store_value<OutT>(normalized_byte((int)clip8(s1)));
	dst[2 * hw + di] = store_value<OutT>(normalized_byte((int)clip8(s2)));
}

#define DEFINE_PIL_V(NAME, OUT) \
	extern "C" __global__ void NAME( \
		const unsigned char* __restrict__ base, int base_w, int base_ch, int use_map, \
		int m0, int m1, int m2, OUT* __restrict__ dst, \
		int target_w, int target_h, int x_off, int y_off, int dst_h_resized, \
		const long long* __restrict__ offs, const long long* __restrict__ taps) { \
		pil_v_impl<OUT>(base, base_w, base_ch, use_map, m0, m1, m2, dst, target_w, target_h, x_off, y_off, dst_h_resized, offs, taps); \
	}

DEFINE_PIL_V(pil_v_f32, float)
DEFINE_PIL_V(pil_v_f16, unsigned short)

template <typename OutT>
__device__ __forceinline__ void pil_crop_impl(
	const unsigned char* __restrict__ base,
	int base_w, int base_h, int base_ch, int use_map,
	int m0, int m1, int m2,
	OutT* __restrict__ dst,
	int target_w, int target_h, int x_off, int y_off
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
	dst[di] = store_value<OutT>(normalized_byte((int)p[sc0]));
	dst[hw + di] = store_value<OutT>(normalized_byte((int)p[sc1]));
	dst[2 * hw + di] = store_value<OutT>(normalized_byte((int)p[sc2]));
}

#define DEFINE_PIL_CROP(NAME, OUT) \
	extern "C" __global__ void NAME( \
		const unsigned char* __restrict__ base, int base_w, int base_h, int base_ch, int use_map, \
		int m0, int m1, int m2, OUT* __restrict__ dst, \
		int target_w, int target_h, int x_off, int y_off) { \
		pil_crop_impl<OUT>(base, base_w, base_h, base_ch, use_map, m0, m1, m2, dst, target_w, target_h, x_off, y_off); \
	}

DEFINE_PIL_CROP(pil_crop_f32, float)
DEFINE_PIL_CROP(pil_crop_f16, unsigned short)
