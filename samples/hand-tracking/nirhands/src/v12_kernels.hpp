// Small dense kernels for the native V12 heads (v12_heads.cpp): packed GEMMs for nn.Linear and vectorised
// exp / log / erf. AArch64 NEON with a portable scalar fallback.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace nirhands::v12 {

enum class Act { None, Relu, Gelu };

// GEMM precision. F32: fp32 weights, activations and accumulation. F16: fp16 weights and activations, fp16 FMA
// in blocks of 32 k-steps flushed into fp32 accumulators (AArch64 FEAT_FP16; F32 elsewhere).
enum class Precision { F32, F16 };

// nn.Linear (y = x W^T + b) packed for the GEMM: 16-column panels, k-major inside a panel.
struct Linear {
    int in = 0, out = 0;
    std::vector<float> bias;        // empty: no bias
    std::vector<float> w32;         // [panels][in][16]
    std::vector<uint16_t> w16;      // same layout, IEEE half (F16 only)
    Precision prec = Precision::F32;
    void pack(const float* weight, const float* b, int out_features, int in_features, Precision p);
    int panels() const { return (out + 15) / 16; }
};

// y[m, 0:out] (row stride ldy) = (accumulate ? y : 0) + act(x[m, 0:in] (row stride ldx) W^T + b).
// scratch: at least m * in halves (F16 path).
void linear(const Linear& L, const float* x, int m, int ldx, float* y, int ldy, Act act, bool accumulate,
            uint16_t* scratch);

// Elementwise, in place.
void gelu_inplace(float* x, size_t n);
void exp_inplace(float* x, size_t n);
float erf_approx(float x);
// out[i] = exp(x[i] - shift); returns the sum.
float exp_shift_sum(const float* x, float shift, float* out, size_t n);
// Returns sum_i exp(x[i] - shift); *dot = sum_i exp(x[i] - shift) * (x[i] - shift). Nothing is stored.
float exp_sum_dot(const float* x, float shift, size_t n, float* dot);
// sum_i p[i] * log(p[i] + eps)
float plogp_sum(const float* p, float eps, size_t n);
// z[i] = x[i] * t (z may alias x when t == 1); returns max z.
float scale_max(const float* x, float t, float* z, size_t n);
void scale_inplace(float* x, float s, size_t n);
// Peaks of an [h][w] map under a (2r+1)^2 max filter (z >= max_pool(z), -inf padding), top-k by (value desc,
// index asc) as ONNX Runtime TopK. Returns the number found (<= k); vals/idx sorted. rowmax: h*w scratch.
int nms_topk(const float* z, int h, int w, int r, int k, float* vals, int* idx, float* rowmax);

}  // namespace nirhands::v12
