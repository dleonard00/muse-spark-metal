#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

// Exact FP32 error function (Abramowitz & Stegun 7.1.26, max abs err <= 1.5e-7)
static inline float erf_f32(float x) {
    float sign = (x < 0.0f) ? -1.0f : 1.0f;
    float a = fabs(x);
    if (a >= 6.0f) return sign;
    float t = 1.0f / (1.0f + 0.3275911f * a);
    float poly = (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t
                   - 0.284496736f) * t + 0.254829592f) * t;
    float y = 1.0f - poly * exp(-a * a);
    return sign * y;
}

// Exact FP32 erf-based GELU matching PyTorch / MLX nn.gelu
static inline float gelu_f32(float x) {
    if (x < -10.0f) return 0.0f;
    if (x > 10.0f) return x;
    return 0.5f * x * (1.0f + erf_f32(x * 0.7071067811865475244f));
}

// Matches vision.py:_linspace(..., dtype=bfloat16)
static inline float linspace_bf16_val(int32_t idx, int32_t steps) {
    float start_f = -1.0f + 1.0f / (float)steps;
    if (steps <= 1) {
        return (float)(bfloat)start_f;
    }
    float start = (float)(bfloat)start_f;
    float end = (float)(bfloat)(1.0f - 1.0f / (float)steps);
    float step = (end - start) / (float)(steps - 1);
    float v = (idx < steps / 2)
        ? (start + step * (float)idx)
        : (end - step * (float)(steps - 1 - idx));
    return (float)(bfloat)v;
}

// =============================================================================
// 1. Bilinear Position Embedding + Add (exact vision.py:57-86, ij=false legacy)
// =============================================================================
struct VisionPosEmbParams {
    int32_t grid_h;
    int32_t grid_w;
    int32_t table_size; // 32
    int32_t dim;        // 1536
    uint32_t use_ij;    // 0 = legacy transposed grid (Muse Spark default)
};

// Grid: threads = (dim, grid_h * grid_w, 1)
kernel void vision_add_pos_emb(
    device bfloat* h             [[buffer(0)]], // [N, dim] in-place add
    device const bfloat* table   [[buffer(1)]], // [table_size * table_size, dim]
    constant VisionPosEmbParams& p [[buffer(2)]],
    uint2 gid                    [[thread_position_in_grid]]
) {
    int32_t d = (int32_t)gid.x;
    int32_t t = (int32_t)gid.y;
    int32_t N = p.grid_h * p.grid_w;
    if (d >= p.dim || t >= N) return;

    float x, y;
    if (p.use_ij != 0u) {
        x = linspace_bf16_val(t % p.grid_w, p.grid_w);
        y = linspace_bf16_val(t / p.grid_w, p.grid_h);
    } else {
        // Legacy grid (vision.py:70): transposed unless square
        x = linspace_bf16_val(t % p.grid_h, p.grid_h);
        y = linspace_bf16_val(t / p.grid_h, p.grid_w);
    }

    float sz = (float)p.table_size;
    float ix = ((x + 1.0f) * sz - 1.0f) * 0.5f;
    float iy = ((y + 1.0f) * sz - 1.0f) * 0.5f;
    float x0f = floor(ix);
    float y0f = floor(iy);
    int32_t x0 = (int32_t)x0f;
    int32_t y0 = (int32_t)y0f;

    float wx0 = x0f + 1.0f - ix;
    float wx1 = ix - x0f;
    float wy0 = y0f + 1.0f - iy;
    float wy1 = iy - y0f;

    float acc = 0.0f;
    int32_t ts = p.table_size;
    int32_t dim = p.dim;

    if (x0 >= 0 && x0 < ts && y0 >= 0 && y0 < ts) {
        acc += (wx0 * wy0) * (float)table[(y0 * ts + x0) * dim + d];
    }
    if ((x0 + 1) >= 0 && (x0 + 1) < ts && y0 >= 0 && y0 < ts) {
        acc += (wx1 * wy0) * (float)table[(y0 * ts + (x0 + 1)) * dim + d];
    }
    if (x0 >= 0 && x0 < ts && (y0 + 1) >= 0 && (y0 + 1) < ts) {
        acc += (wx0 * wy1) * (float)table[((y0 + 1) * ts + x0) * dim + d];
    }
    if ((x0 + 1) >= 0 && (x0 + 1) < ts && (y0 + 1) >= 0 && (y0 + 1) < ts) {
        acc += (wx1 * wy1) * (float)table[((y0 + 1) * ts + (x0 + 1)) * dim + d];
    }

    // Match vision.py:86 (out.astype(dtype)) + vision.py:304 (h + pos_emb)
    bfloat pe = (bfloat)acc;
    h[t * dim + d] = (bfloat)((float)h[t * dim + d] + (float)pe);
}

// =============================================================================
// 2. PreciseLayerNorm (FP32 two-pass mean/var, rounded once to BF16)
// =============================================================================
struct VisionLNParams {
    int32_t N;
    int32_t D;
    float eps;
};

// Dispatch: threadgroups = (N, 1, 1), threadsPerThreadgroup = (256, 1, 1)
kernel void vision_layer_norm(
    device const bfloat* x     [[buffer(0)]],
    device const bfloat* w     [[buffer(1)]],
    device const bfloat* b     [[buffer(2)]],
    device bfloat* y           [[buffer(3)]],
    constant VisionLNParams& p [[buffer(4)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint tid                   [[thread_position_in_threadgroup]],
    uint simd_lane             [[thread_index_in_simdgroup]],
    uint simd_id               [[simdgroup_index_in_threadgroup]]
) {
    int32_t row = (int32_t)tgid;
    if (row >= p.N) return;

    device const bfloat* x_row = x + (size_t)row * (size_t)p.D;
    device bfloat* y_row = y + (size_t)row * (size_t)p.D;

    threadgroup float smem_sum[9];
    threadgroup float smem_var[9];

    // Fast single-read register-cached path for D == 1536 (6 elements per thread)
    if (p.D == 1536) {
        float vals[6];
        float s = 0.0f;
        #pragma unroll
        for (int i = 0; i < 6; i++) {
            float v = (float)x_row[tid + i * 256];
            vals[i] = v;
            s += v;
        }
        s = simd_sum(s);
        if (simd_lane == 0) smem_sum[simd_id] = s;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id == 0) {
            float total = simd_sum((simd_lane < 8) ? smem_sum[simd_lane] : 0.0f);
            if (simd_lane == 0) smem_sum[8] = total / 1536.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float mean = smem_sum[8];

        float vs = 0.0f;
        #pragma unroll
        for (int i = 0; i < 6; i++) {
            float d = vals[i] - mean;
            vals[i] = d;
            vs += d * d;
        }
        vs = simd_sum(vs);
        if (simd_lane == 0) smem_var[simd_id] = vs;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id == 0) {
            float vtot = simd_sum((simd_lane < 8) ? smem_var[simd_lane] : 0.0f);
            if (simd_lane == 0) smem_var[8] = rsqrt(vtot / 1536.0f + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float inv_std = smem_var[8];

        #pragma unroll
        for (int i = 0; i < 6; i++) {
            uint idx = tid + i * 256;
            float out_v = vals[i] * inv_std * (float)w[idx] + (float)b[idx];
            y_row[idx] = (bfloat)out_v;
        }
        return;
    }

    // General D path
    float s = 0.0f;
    for (int32_t d = (int32_t)tid; d < p.D; d += 256) {
        s += (float)x_row[d];
    }
    s = simd_sum(s);
    if (simd_lane == 0) smem_sum[simd_id] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0) {
        float tot = simd_sum((simd_lane < 8) ? smem_sum[simd_lane] : 0.0f);
        if (simd_lane == 0) smem_sum[8] = tot / (float)p.D;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = smem_sum[8];

    float vs = 0.0f;
    for (int32_t d = (int32_t)tid; d < p.D; d += 256) {
        float diff = (float)x_row[d] - mean;
        vs += diff * diff;
    }
    vs = simd_sum(vs);
    if (simd_lane == 0) smem_var[simd_id] = vs;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0) {
        float vtot = simd_sum((simd_lane < 8) ? smem_var[simd_lane] : 0.0f);
        if (simd_lane == 0) smem_var[8] = rsqrt(vtot / (float)p.D + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_std = smem_var[8];

    for (int32_t d = (int32_t)tid; d < p.D; d += 256) {
        float out_v = ((float)x_row[d] - mean) * inv_std * (float)w[d] + (float)b[d];
        y_row[d] = (bfloat)out_v;
    }
}

// =============================================================================
// 3. Metal 4.1 NAX BF16 Linear + fused optional Bias / GELU / Residual Add
//    C[row, out_col_offset + col] = epilogue(A[row, :] @ W[col, :]^T)
// =============================================================================
struct VisionLinearParams {
    int32_t M;
    int32_t N;
    int32_t K;
    uint32_t flags;         // bit0: has_bias, bit1: apply_gelu, bit2: add_residual
    int32_t out_stride;     // row stride of C (usually N)
    int32_t out_col_offset; // column offset in C (usually 0)
};

// Dispatch: threadgroups = (ceil(N/64), ceil(M/64), 1), threads = (simdWidth * 4, 1, 1)
kernel void vision_linear_bias_bf16(
    device bfloat* A              [[buffer(0)]], // [M, K]
    device bfloat* W              [[buffer(1)]], // [N, K]
    device bfloat* C              [[buffer(2)]], // [M, out_stride]
    device const bfloat* bias     [[buffer(3)]], // [N] (valid ptr even if unused)
    device const bfloat* residual [[buffer(4)]], // [M, N] (valid ptr even if unused)
    constant VisionLinearParams& p [[buffer(5)]],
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
                    // Match _precise_gelu(linear(x)): linear rounds to BF16 before FP32 GELU
                    val = gelu_f32((float)(bfloat)val);
                }
                if (do_res) {
                    val = (float)residual[(size_t)row * (size_t)p.N + (size_t)col] + (float)(bfloat)val;
                }
                C[(size_t)row * (size_t)p.out_stride + (size_t)(p.out_col_offset + col)] = (bfloat)val;
            }
        }
    }
}

// =============================================================================
// 4. Axial 2D RoPE on Q and K (width then height, positions 1..W and 1..H)
//    Supports both interleaved (2p, 2p+1) and raw HF split-half (p, p + hd/2)
// =============================================================================
struct VisionRopeParams {
    int32_t grid_h;
    int32_t grid_w;
    int32_t num_heads;       // 16
    int32_t head_dim;        // 96
    int32_t q_row_stride;    // 1536 (separate) or 4608 (fused QKV)
    int32_t k_row_stride;    // 1536 (separate) or 4608 (fused QKV)
    float theta;             // 10000.0
    uint32_t interleaved;    // 1 = (2p, 2p+1), 0 = HF (p, p + head_dim/2)
};

// Dispatch: threads = (num_heads * (head_dim / 2), grid_h * grid_w, 1)
kernel void vision_rope2d(
    device bfloat* Q              [[buffer(0)]],
    device bfloat* K              [[buffer(1)]],
    constant VisionRopeParams& p  [[buffer(2)]],
    uint2 gid                     [[thread_position_in_grid]]
) {
    int32_t half_hd = p.head_dim / 2;
    int32_t quarter_hd = p.head_dim / 4;
    int32_t total_pairs = p.num_heads * half_hd;
    int32_t N = p.grid_h * p.grid_w;

    int32_t pair_global = (int32_t)gid.x;
    int32_t tok = (int32_t)gid.y;
    if (pair_global >= total_pairs || tok >= N) return;

    int32_t h = pair_global / half_hd;
    int32_t pair = pair_global % half_hd;

    int32_t row = tok / p.grid_w;
    int32_t col = tok % p.grid_w;

    float pos, freq_idx;
    if (pair < quarter_hd) {
        pos = (float)(col + 1); // width first, 1-indexed
        freq_idx = (float)pair;
    } else {
        pos = (float)(row + 1); // height second, 1-indexed
        freq_idx = (float)(pair - quarter_hd);
    }

    float inv_freq = exp(-log(p.theta) * (4.0f * freq_idx / (float)p.head_dim));
    float angle = pos * inv_freq;
    float c = cos(angle);
    float s = sin(angle);

    int32_t i1, i2;
    if (p.interleaved != 0u) {
        i1 = h * p.head_dim + 2 * pair;
        i2 = i1 + 1;
    } else {
        i1 = h * p.head_dim + pair;
        i2 = i1 + half_hd;
    }

    size_t q_base = (size_t)tok * (size_t)p.q_row_stride;
    float q1 = (float)Q[q_base + (size_t)i1];
    float q2 = (float)Q[q_base + (size_t)i2];
    Q[q_base + (size_t)i1] = (bfloat)(q1 * c - q2 * s);
    Q[q_base + (size_t)i2] = (bfloat)(q2 * c + q1 * s);

    size_t k_base = (size_t)tok * (size_t)p.k_row_stride;
    float k1 = (float)K[k_base + (size_t)i1];
    float k2 = (float)K[k_base + (size_t)i2];
    K[k_base + (size_t)i1] = (bfloat)(k1 * c - k2 * s);
    K[k_base + (size_t)i2] = (bfloat)(k2 * c + k1 * s);
}

// =============================================================================
// 5. Metal 4.1 NAX FlashAttention Tiled SDPA (head_dim=96) — Full or 32x32 Window
//    Uses mpp::tensor_ops::matmul2d (BQ=32, BK=32, HD=96, 4 simdgroups = 128 threads)
//    Zero cross-tile leakage, exact FP32 online softmax + FP32 O accumulation
// =============================================================================
struct VisionSdpaParams {
    int32_t grid_h;
    int32_t grid_w;
    int32_t num_heads;      // 16
    int32_t head_dim;       // 96
    int32_t window_size;    // 0 = full attention, 32 = 32x32 window tiles
    int32_t num_tile_c;     // 1 for full, ceil(grid_w / window_size) for window
    int32_t q_row_stride;   // 1536 or 4608
    int32_t k_row_stride;   // 1536 or 4608
    int32_t v_row_stride;   // 1536 or 4608
    int32_t o_row_stride;   // 1536
    float scale;            // 1.0f / sqrt(96.0f)
};

// Dispatch:
//   BQ = 32 queries per threadgroup (4 simdgroups = 128 threads)
//   gx = ceil(max_tile_queries / 32), gy = num_heads (16), gz = num_tiles
//   threadsPerThreadgroup = (128, 1, 1)
kernel void vision_sdpa_window_or_full(
    device const bfloat* Q        [[buffer(0)]],
    device const bfloat* K        [[buffer(1)]],
    device const bfloat* V        [[buffer(2)]],
    device bfloat* O              [[buffer(3)]],
    constant VisionSdpaParams& p  [[buffer(4)]],
    uint3 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint simd_lane                [[thread_index_in_simdgroup]],
    uint simd_id                  [[simdgroup_index_in_threadgroup]]
) {
    constexpr int32_t BQ = 32;
    constexpr int32_t BK = 32;
    constexpr int32_t HD = 96;

    int32_t head = (int32_t)tgid.y;
    int32_t tile_idx = (int32_t)tgid.z;

    int32_t r_start, r_end, c_start, c_end;
    if (p.window_size <= 0) {
        r_start = 0;
        r_end = p.grid_h;
        c_start = 0;
        c_end = p.grid_w;
    } else {
        int32_t tr = tile_idx / p.num_tile_c;
        int32_t tc = tile_idx % p.num_tile_c;
        r_start = tr * p.window_size;
        r_end = min(r_start + p.window_size, p.grid_h);
        c_start = tc * p.window_size;
        c_end = min(c_start + p.window_size, p.grid_w);
    }

    int32_t tile_h = r_end - r_start;
    int32_t tile_w = c_end - c_start;
    int32_t tile_len = tile_h * tile_w;

    int32_t q_base = (int32_t)tgid.x * BQ;
    if (q_base >= tile_len) return;
    int32_t q_valid_count = min(BQ, tile_len - q_base);

    // 18.4 KiB total threadgroup memory (2x occupancy vs 30.4 KiB; O stays in NAX registers!)
    threadgroup bfloat Q_smem[BQ * HD];
    threadgroup bfloat KV_smem[BK * HD];
    threadgroup float  S_smem[BQ * BK];
    threadgroup bfloat P_smem[BQ * BK];
    threadgroup float  row_m[BQ];
    threadgroup float  row_l[BQ];
    threadgroup float  row_alpha[BQ];

    // Load BQ x 96 Q tile into threadgroup memory & init softmax state
    for (int32_t elem = (int32_t)tid; elem < BQ * HD; elem += 128) {
        int32_t r = elem / HD;
        int32_t d = elem % HD;
        if (r < q_valid_count) {
            int32_t q_local = q_base + r;
            int32_t qr = r_start + (q_local / tile_w);
            int32_t qc = c_start + (q_local % tile_w);
            int32_t q_global = qr * p.grid_w + qc;
            Q_smem[elem] = Q[(size_t)q_global * (size_t)p.q_row_stride + (size_t)(head * HD + d)];
        } else {
            Q_smem[elem] = (bfloat)0.0f;
        }
    }
    if (tid < (uint)BQ) {
        row_m[tid] = -3.402823466e+38f;
        row_l[tid] = 0.0f;
        row_alpha[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr auto desc_qk = matmul2d_descriptor(
        BQ, BK, HD, false, true, false,
        matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;

    constexpr auto desc_pv = matmul2d_descriptor(
        BQ, HD, BK, false, false, false,
        matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto tQ  = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(Q_smem,  dextents<int32_t, 2>(HD, BQ));
    auto tK  = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(KV_smem, dextents<int32_t, 2>(HD, BK));
    auto tS  = tensor<threadgroup float,  dextents<int32_t, 2>, tensor_inline>(S_smem,  dextents<int32_t, 2>(BK, BQ));
    auto tP  = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(P_smem,  dextents<int32_t, 2>(BK, BQ));
    auto tV  = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(KV_smem, dextents<int32_t, 2>(HD, BK));

    auto cO = op_pv.get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    #pragma unroll
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) cO[i] = 0.0f;
    }

    for (int32_t kb = 0; kb < tile_len; kb += BK) {
        int32_t bk_valid = min(BK, tile_len - kb);

        // 1. Load K tile into KV_smem [BK, HD]
        for (int32_t elem = (int32_t)tid; elem < BK * HD; elem += 128) {
            int32_t j = elem / HD;
            int32_t d = elem % HD;
            if (j < bk_valid) {
                int32_t k_local = kb + j;
                int32_t kr = r_start + (k_local / tile_w);
                int32_t kc = c_start + (k_local % tile_w);
                int32_t k_global = kr * p.grid_w + kc;
                KV_smem[elem] = K[(size_t)k_global * (size_t)p.k_row_stride + (size_t)(head * HD + d)];
            } else {
                KV_smem[elem] = (bfloat)0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. NAX S = Q @ K^T -> S_smem [32, 32] FP32
        op_qk.run(tQ, tK, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Online FP32 softmax across 32 columns in parallel (4 simdgroups x 8 rows each)
        #pragma unroll
        for (int32_t rr = 0; rr < 8; rr++) {
            int32_t r = (int32_t)simd_id * 8 + rr;
            float sc = ((int32_t)simd_lane < bk_valid)
                ? (S_smem[r * BK + (int32_t)simd_lane] * p.scale)
                : -3.402823466e+38f;
            float m_block = simd_max(sc);
            float m_old = row_m[r];
            float m_new = (kb == 0) ? m_block : max(m_old, m_block);
            float alpha = (kb == 0) ? 0.0f : exp(m_old - m_new);
            float p_val = ((int32_t)simd_lane < bk_valid) ? exp(sc - m_new) : 0.0f;
            float l_block = simd_sum(p_val);
            P_smem[r * BK + (int32_t)simd_lane] = (bfloat)p_val;
            if (simd_lane == 0) {
                row_m[r] = m_new;
                row_l[r] = row_l[r] * alpha + l_block;
                row_alpha[r] = alpha;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Load V tile into KV_smem [BK, HD] & rescale register accumulator cO in place
        for (int32_t elem = (int32_t)tid; elem < BK * HD; elem += 128) {
            int32_t j = elem / HD;
            int32_t d = elem % HD;
            if (j < bk_valid) {
                int32_t k_local = kb + j;
                int32_t kr = r_start + (k_local / tile_w);
                int32_t kc = c_start + (k_local % tile_w);
                int32_t k_global = kr * p.grid_w + kc;
                KV_smem[elem] = V[(size_t)k_global * (size_t)p.v_row_stride + (size_t)(head * HD + d)];
            } else {
                KV_smem[elem] = (bfloat)0.0f;
            }
        }
        if (kb > 0) {
            #pragma unroll
            for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
                if (cO.is_valid_element(i)) {
                    auto idx = cO.get_multidimensional_index(i);
                    cO[i] *= row_alpha[idx[1]];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5. NAX cO += P_smem @ V_smem ([32, 32] x [32, 96] -> [32, 96] FP32 registers)
        op_pv.run(tP, tV, cO);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Normalize by row_l and write BF16 output directly from registers
    #pragma unroll
    for (uint16_t i = 0; i < cO.get_capacity(); ++i) {
        if (cO.is_valid_element(i)) {
            auto idx = cO.get_multidimensional_index(i);
            int32_t d = idx[0];
            int32_t r = idx[1];
            if (r < q_valid_count && d < HD) {
                int32_t q_local = q_base + r;
                int32_t qr = r_start + (q_local / tile_w);
                int32_t qc = c_start + (q_local % tile_w);
                int32_t q_global = qr * p.grid_w + qc;
                O[(size_t)q_global * (size_t)p.o_row_stride + (size_t)(head * HD + d)] =
                    (bfloat)(cO[i] / row_l[r]);
            }
        }
    }
}

// =============================================================================
// 6. 2x2 Pixel Shuffle Downsample (exact vision.py:32-42)
//    (h_blocks, 2, w_blocks, 2, D) -> transpose(0,2,4,1,3) -> (N/4, D*4)
// =============================================================================
struct VisionShuffleParams {
    int32_t grid_h;
    int32_t grid_w;
    int32_t D; // 1536
};

// Dispatch: threads = (D * 4, (grid_h / 2) * (grid_w / 2), 1)
kernel void vision_pixel_shuffle_2x2(
    device const bfloat* src        [[buffer(0)]],
    device bfloat* dst              [[buffer(1)]],
    constant VisionShuffleParams& p [[buffer(2)]],
    uint2 gid                       [[thread_position_in_grid]]
) {
    int32_t out_f = (int32_t)gid.x;
    int32_t tok = (int32_t)gid.y;
    int32_t out_dim = p.D * 4;
    int32_t h_blocks = p.grid_h / 2;
    int32_t w_blocks = p.grid_w / 2;
    if (out_f >= out_dim || tok >= h_blocks * w_blocks) return;

    int32_t hb = tok / w_blocks;
    int32_t wb = tok % w_blocks;

    // Features order: channel, then row (dr), then col (dc)
    int32_t ch = out_f >> 2;
    int32_t dr = (out_f >> 1) & 1;
    int32_t dc = out_f & 1;

    int32_t r = hb * 2 + dr;
    int32_t c = wb * 2 + dc;
    dst[(size_t)tok * (size_t)out_dim + (size_t)out_f] =
        src[(size_t)(r * p.grid_w + c) * (size_t)p.D + (size_t)ch];
}

// =============================================================================
// 7. Standalone exact FP32 erf-based GELU (BF16)
// =============================================================================
struct VisionElemParams {
    uint64_t count;
};

kernel void vision_gelu_bf16(
    device const bfloat* src      [[buffer(0)]],
    device bfloat* dst            [[buffer(1)]],
    constant VisionElemParams& p  [[buffer(2)]],
    uint tid                      [[thread_position_in_grid]]
) {
    uint64_t idx = (uint64_t)tid;
    if (idx >= p.count) return;
    dst[idx] = (bfloat)gelu_f32((float)src[idx]);
}

// =============================================================================
// 8. WeightlessRMSNorm (perception_emb_norm, eps=1e-5, BF16)
// =============================================================================
struct WeightlessRmsParams {
    int32_t N;
    int32_t D;
    float eps;
};

// Dispatch: threadgroups = (N, 1, 1), threadsPerThreadgroup = (256, 1, 1)
kernel void weightless_rms_norm_bf16(
    device const bfloat* x           [[buffer(0)]],
    device bfloat* y                 [[buffer(1)]],
    constant WeightlessRmsParams& p  [[buffer(2)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_position_in_threadgroup]],
    uint simd_lane                   [[thread_index_in_simdgroup]],
    uint simd_id                     [[simdgroup_index_in_threadgroup]]
) {
    int32_t row = (int32_t)tgid;
    if (row >= p.N) return;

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
        y_row[d] = (bfloat)((float)x_row[d] * inv_rms);
    }
}


// =============================================================================
// Phase 7 Lever P7-L9: 128x64 sg4 NAX Vision Linear + fused Bias / GELU / Residual
// Dispatch: threadgroups = (ceil(N/64), ceil(M/128), 1), threads = (simdWidth * 4, 1, 1)
// =============================================================================
kernel void vision_linear_bias_bf16_v2(
    device bfloat* A              [[buffer(0)]],
    device bfloat* W              [[buffer(1)]],
    device bfloat* C              [[buffer(2)]],
    device const bfloat* bias     [[buffer(3)]],
    device const bfloat* residual [[buffer(4)]],
    constant VisionLinearParams& p [[buffer(5)]],
    uint2 tgid                    [[threadgroup_position_in_grid]]
) {
    constexpr auto desc = matmul2d_descriptor(
        128, 64, static_cast<int>(dynamic_extent),
        false, true, false
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tW = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(W, dextents<int32_t, 2>(p.K, p.N));

    int32_t m_off = (int32_t)(tgid.y * 128);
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
                if (has_bias) val += (float)bias[col];
                if (do_gelu) val = gelu_f32((float)(bfloat)val);
                if (do_res) val = (float)residual[(size_t)row * (size_t)p.N + (size_t)col] + (float)(bfloat)val;
                C[(size_t)row * (size_t)p.out_stride + (size_t)(p.out_col_offset + col)] = (bfloat)val;
            }
        }
    }
}
