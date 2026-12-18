#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

// Exact FP32 error function (Abramowitz & Stegun 7.1.26, max abs err <= 1.5e-7)
static inline float audio_erf_f32(float x) {
    float sign = (x < 0.0f) ? -1.0f : 1.0f;
    float a = fabs(x);
    if (a >= 6.0f) return sign;
    float t = 1.0f / (1.0f + 0.3275911f * a);
    float poly = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t
                   - 0.284496736f) * t + 0.254829592f) * t;
    float y = 1.0f - poly * exp(-a * a);
    return sign * y;
}

static inline float audio_gelu_f32(float x) {
    if (x < -10.0f) return 0.0f;
    if (x > 10.0f) return x;
    return 0.5f * x * (1.0f + audio_erf_f32(x * 0.7071067811865475244f));
}

// =============================================================================
// 1. Metal 4.1 NAX BF16 Linear + Bias (+ optional GELU / Residual Add)
//    Handles patch_embedder.proj, mlp.fc1, mlp.fc2, and final proj(2048->8192)
// =============================================================================
struct AudioLinearParams {
    int32_t M;
    int32_t N;
    int32_t K;
    uint32_t flags; // bit0: has_bias, bit1: apply_gelu, bit2: add_residual
};

// Dispatch: threadgroups = (ceil(N/64), ceil(M/64), 1), threads = (simdWidth * 4, 1, 1)
kernel void audio_linear_bias_bf16(
    device bfloat* A              [[buffer(0)]], // [M, K]
    device bfloat* W              [[buffer(1)]], // [N, K]
    device bfloat* C              [[buffer(2)]], // [M, N]
    device const bfloat* bias     [[buffer(3)]], // [N]
    device const bfloat* residual [[buffer(4)]], // [M, N]
    constant AudioLinearParams& p [[buffer(5)]],
    uint2 tgid                    [[threadgroup_position_in_grid]]
) {
    constexpr auto desc = matmul2d_descriptor(
        64, 64, static_cast<int>(dynamic_extent),
        false, true, false
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tW = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(W, dextents<int32_t, 2>(p.K, p.N));

    int32_t m_off = (int32_t)(tgid.y * 64);
    int32_t n_off = (int32_t)(tgid.x * 64);
    auto mA = tA.slice(0, m_off);
    auto mW = tW.slice(0, n_off);

    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mW), float>();
    op.run(mA, mW, cT);

    const bool has_bias = (p.flags & 1u) != 0u;
    const bool do_gelu  = (p.flags & 2u) != 0u;
    const bool do_res   = (p.flags & 4u) != 0u;

    #pragma unroll
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n_off + idx[0];
            int32_t row = m_off + idx[1];
            if (row < p.M && col < p.N) {
                float val = cT[i];
                if (has_bias) {
                    val += (float)bias[col];
                }
                if (do_gelu) {
                    val = audio_gelu_f32((float)(bfloat)val);
                }
                if (do_res) {
                    val = (float)residual[(size_t)row * (size_t)p.N + (size_t)col] + (float)(bfloat)val;
                }
                C[(size_t)row * (size_t)p.N + (size_t)col] = (bfloat)val;
            }
        }
    }
}

// =============================================================================
// 2. RMSNorm with learned weight (eps=1e-6, FP32 accumulation -> BF16)
// =============================================================================
struct AudioRmsParams {
    int32_t L;
    int32_t D;
    float eps;
};

// Dispatch: threadgroups = (L, 1, 1), threadsPerThreadgroup = (256, 1, 1)
kernel void audio_rms_norm_bf16(
    device const bfloat* x     [[buffer(0)]],
    device const bfloat* w     [[buffer(1)]],
    device bfloat* y           [[buffer(2)]],
    constant AudioRmsParams& p [[buffer(3)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint tid                   [[thread_position_in_threadgroup]],
    uint simd_lane             [[thread_index_in_simdgroup]],
    uint simd_id               [[simdgroup_index_in_threadgroup]]
) {
    int32_t row = (int32_t)tgid;
    if (row >= p.L) return;

    device const bfloat* x_row = x + (size_t)row * (size_t)p.D;
    device bfloat* y_row = y + (size_t)row * (size_t)p.D;

    float sum_sq = 0.0f;
    for (int32_t d = (int32_t)tid; d < p.D; d += 256) {
        float v = (float)x_row[d];
        sum_sq += v * v;
    }
    sum_sq = simd_sum(sum_sq);

    threadgroup float smem[9];
    if (simd_lane == 0) smem[simd_id] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_id == 0) {
        float tot = simd_sum((simd_lane < 8) ? smem[simd_lane] : 0.0f);
        if (simd_lane == 0) smem[8] = rsqrt(tot / (float)p.D + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = smem[8];

    for (int32_t d = (int32_t)tid; d < p.D; d += 256) {
        y_row[d] = (bfloat)((float)x_row[d] * inv_rms * (float)w[d]);
    }
}

// =============================================================================
// 3. Depthwise Causal Conv1d (kernel_size=7, left_pad=6, with bias)
//    Weight layout: [C, 1, 7] == [C, 7] contiguous in BF16.
//    Each thread computes T_TILE=16 consecutive time steps for one channel c
//    using a 7-register sliding window for coalesced channel reads and 16x weight reuse.
// =============================================================================
struct AudioConvParams {
    int32_t L;
    int32_t C;
};

// Dispatch:
//   gx = ceil(C / 256), gy = ceil(L / 16), gz = 1
//   threadsPerThreadgroup = (256, 1, 1)
kernel void audio_causal_dwconv1d_bf16(
    device const bfloat* x      [[buffer(0)]], // [L, C]
    device const bfloat* w      [[buffer(1)]], // [C, 7] (raw safetensors [C, 1, 7])
    device const bfloat* b      [[buffer(2)]], // [C]
    device bfloat* y            [[buffer(3)]], // [L, C]
    constant AudioConvParams& p [[buffer(4)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]]
) {
    constexpr int32_t T_TILE = 16;
    int32_t c = (int32_t)(tgid.x * 256) + (int32_t)tid;
    int32_t t0 = (int32_t)(tgid.y * T_TILE);
    if (c >= p.C || t0 >= p.L) return;

    device const bfloat* wc = w + (size_t)c * 7;
    float w0 = (float)wc[0];
    float w1 = (float)wc[1];
    float w2 = (float)wc[2];
    float w3 = (float)wc[3];
    float w4 = (float)wc[4];
    float w5 = (float)wc[5];
    float w6 = (float)wc[6];
    float bias = (float)b[c];

    // Preload 6 left-context taps: t0 - 6 .. t0 - 1 (zero-padded when < 0)
    float s0 = (t0 >= 6) ? (float)x[(size_t)(t0 - 6) * (size_t)p.C + (size_t)c] : 0.0f;
    float s1 = (t0 >= 5) ? (float)x[(size_t)(t0 - 5) * (size_t)p.C + (size_t)c] : 0.0f;
    float s2 = (t0 >= 4) ? (float)x[(size_t)(t0 - 4) * (size_t)p.C + (size_t)c] : 0.0f;
    float s3 = (t0 >= 3) ? (float)x[(size_t)(t0 - 3) * (size_t)p.C + (size_t)c] : 0.0f;
    float s4 = (t0 >= 2) ? (float)x[(size_t)(t0 - 2) * (size_t)p.C + (size_t)c] : 0.0f;
    float s5 = (t0 >= 1) ? (float)x[(size_t)(t0 - 1) * (size_t)p.C + (size_t)c] : 0.0f;

    int32_t t_end = min(t0 + T_TILE, p.L);
    for (int32_t t = t0; t < t_end; t++) {
        float s6 = (float)x[(size_t)t * (size_t)p.C + (size_t)c];
        float acc = bias
                  + s0 * w0 + s1 * w1 + s2 * w2 + s3 * w3
                  + s4 * w4 + s5 * w5 + s6 * w6;
        y[(size_t)t * (size_t)p.C + (size_t)c] = (bfloat)acc;
        s0 = s1; s1 = s2; s2 = s3; s3 = s4; s4 = s5; s5 = s6;
    }
}

// =============================================================================
// 4. Standalone exact FP32 GELU & Residual Add (BF16)
// =============================================================================
struct AudioElemParams {
    uint64_t count;
};

kernel void audio_gelu_bf16(
    device const bfloat* src     [[buffer(0)]],
    device bfloat* dst           [[buffer(1)]],
    constant AudioElemParams& p  [[buffer(2)]],
    uint tid                     [[thread_position_in_grid]]
) {
    uint64_t idx = (uint64_t)tid;
    if (idx >= p.count) return;
    dst[idx] = (bfloat)audio_gelu_f32((float)src[idx]);
}

kernel void audio_residual_add_bf16(
    device const bfloat* a       [[buffer(0)]],
    device const bfloat* b       [[buffer(1)]],
    device bfloat* out           [[buffer(2)]],
    constant AudioElemParams& p  [[buffer(3)]],
    uint tid                     [[thread_position_in_grid]]
) {
    uint64_t idx = (uint64_t)tid;
    if (idx >= p.count) return;
    out[idx] = (bfloat)((float)a[idx] + (float)b[idx]);
}
