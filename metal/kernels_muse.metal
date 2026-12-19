#include "common.metal"

// ============================================================================
// kernels_muse.metal — Exact Ports of Muse Spark Custom Ops & FlashDecoding
// ============================================================================
// P6-L8: Dual-compiled with -ffast-math (default) and -fno-fast-math
// (-DMUSE_PRECISE_MATH -> *_precise symbol suffix) for zero-reassociation,
// strict IEEE-754 reductions & divisions selectable via --precise-norms.
#ifdef MUSE_PRECISE_MATH
#define MK(fn) fn##_precise
#else
#define MK(fn) fn
#endif

struct EmbedNormParams {
    uint32_t B;
    uint32_t D;           // 8192
    float rms_eps;        // 1e-5
    float pre_eps;        // 1e-5
    uint32_t do_pre_norm; // 1 = also emit layer0 attn_in BF16
    uint32_t _pad;
};

struct QkNormRopeParams {
    uint32_t B;
    uint32_t HQ;          // 64 per rank
    uint32_t HK;          // 8 per rank
    uint32_t D;           // 64
    uint32_t pos_offset;  // current KV offset before storing these B tokens
    uint32_t kv_capacity; // ring capacity for SWA (e.g. 2048/4096) or max_seq for full
    uint32_t use_rope;    // 1 = SWA RoPE, 0 = NoPE
    uint32_t is_sliding;  // 1 = modulo ring slot, 0 = linear slot
    uint32_t kv_mode;     // 0 = BF16, 1 = FP8, 2 = Q4
    float eps;            // 1e-5
    float query_scale;    // 5.4730064863875
    float log2_base;      // log2(500000.0)
};

struct FlashDecodeParams {
    uint32_t B;
    uint32_t HQ;              // 64 per rank
    uint32_t HK;              // 8 per rank
    uint32_t D;               // 64
    uint32_t pos_offset;      // KV offset of token b=0 (q_pos = pos_offset + b)
    uint32_t window_size;     // 2048 for SWA
    uint32_t kv_capacity;     // physical KV stride per head
    uint32_t is_sliding;      // 1 = SWA window + ring modulo
    uint32_t kv_mode;         // 0 = BF16, 1 = FP8, 2 = Q4
    uint32_t num_splits;      // Split-K factor (>= 1)
    uint32_t gate_row_stride; // 2*(HQ+HK)*D when reading gate in-place from qkvg, or HQ*D
    uint32_t gate_col_offset; // (HQ+2*HK)*D when in-place from qkvg, or 0
    float attn_scale;         // 1 / sqrt(64) = 0.125
    float rms_eps;            // 1e-5
};

struct NormAddNormParams {
    uint32_t B;
    uint32_t D;          // 8192
    float post_eps;      // 1e-8
    float pre_eps;       // 1e-5
    uint32_t flags;      // bit 0 = POST_SCALE (InputScaleRMSNorm), bit 1 = HAS_NEXT_NORM
    uint32_t _pad;
};

struct RouterGemvParams {
    uint32_t B;
    uint32_t E;          // 256
    uint32_t K;          // 8192
    uint32_t _pad;
};

struct ExpertRoutingParams {
    uint32_t B;
    uint32_t E;          // 256
    uint32_t top_k;      // 8
    float multiplier;    // 0.17677669529663687
    float eps;           // 1e-15
    float route_scale;   // 1.0
};

struct PostExpertCombineParams {
    uint32_t B;
    uint32_t K;          // top_k = 8
    uint32_t D;          // 4096
    float eps;           // 1e-8
};

struct RmsNormParams {
    uint32_t B;
    uint32_t D;
    float eps;
    uint32_t _pad;
};

// ----------------------------------------------------------------------------
// 1. embed_tokens_norm:
// Looks up embed_tokens[token_id] BF16, applies weightless RMSNorm (eps=1e-5)
// matching language.py `embed()` -> FP32 stream h_out, plus optional layer0
// input_layernorm -> BF16 attn_in.
// Dispatch: grid = (B, 1, 1), tg = (1024, 1, 1)
// ----------------------------------------------------------------------------
kernel void MK(embed_tokens_norm)(
    device const uint32_t* token_ids [[buffer(0)]],
    device const bfloat* embed_table [[buffer(1)]],
    device const bfloat* pre_norm_w  [[buffer(2)]],
    device float* h_out              [[buffer(3)]],
    device bfloat* attn_in           [[buffer(4)]],
    constant EmbedNormParams& p      [[buffer(5)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_position_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    if (tgid >= p.B) return;

    constexpr int TG = 1024;
    constexpr int R_MAX = 16; // up to D = 16384
    threadgroup float buf[2][32];

    uint tok = token_ids[tgid];
    device const bfloat* src = embed_table + (uint64_t)tok * (uint64_t)p.D;
    uint64_t out_base = (uint64_t)tgid * (uint64_t)p.D;

    float v[R_MAX];
    float sum_sq = 0.0f;
    int r_cnt = (int)((p.D + TG - 1u) / TG);
    for (int i = 0; i < r_cnt; ++i) {
        uint d = tid + (uint)i * TG;
        float val = (d < p.D) ? (float)src[d] : 0.0f;
        v[i] = val;
        sum_sq += val * val;
    }

    float rstd = metal::precise::rsqrt(block_sum_once<TG>(sum_sq, buf[0], lane, sg) / (float)p.D + p.rms_eps);

    float sum_sq2 = 0.0f;
    for (int i = 0; i < r_cnt; ++i) {
        uint d = tid + (uint)i * TG;
        float h = 0.0f;
        if (d < p.D) {
            // embed() returns BF16 from mx.fast.rms_norm, then casts to FP32 stream
            h = (float)(bfloat)(v[i] * rstd);
            h_out[out_base + d] = h;
        }
        v[i] = h;
        sum_sq2 += h * h;
    }

    if (p.do_pre_norm != 0u) {
        float rstd2 = metal::precise::rsqrt(block_sum_once<TG>(sum_sq2, buf[1], lane, sg) / (float)p.D + p.pre_eps);
        for (int i = 0; i < r_cnt; ++i) {
            uint d = tid + (uint)i * TG;
            if (d < p.D) {
                attn_in[out_base + d] = (bfloat)(v[i] * rstd2 * (float)pre_norm_w[d]);
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 2. qk_norm_rope_kv_store:
// Splits fused qkvg [B, 2*(HQ+HK)*D], applies head-wise RMSNorm + Q scale +
// optional traditional interleaved RoPE, writes Q [B, HQ, D] BF16, and stores
// K & V directly into head-major KV cache [HK, kv_capacity, D] (BF16/FP8/Q4).
// Dispatch: grid = (ceil(B * (HQ + 2*HK) / 8), 1, 1), tg = (256, 1, 1) [8 SGs]
// ----------------------------------------------------------------------------
kernel void MK(qk_norm_rope_kv_store)(
    device const bfloat* qkvg     [[buffer(0)]],
    device bfloat* q_out          [[buffer(1)]],
    device uchar* k_cache         [[buffer(2)]],
    device uchar* v_cache         [[buffer(3)]],
    device half2* k_scales        [[buffer(4)]],
    device half2* v_scales        [[buffer(5)]],
    constant QkNormRopeParams& p  [[buffer(6)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint heads_per_tok = p.HQ + 2u * p.HK;
    uint row = tgid * 8u + sg;
    if (row >= p.B * heads_per_tok) return;

    uint n = row / heads_per_tok;
    uint h = row - n * heads_per_tok;
    uint row_stride = 2u * (p.HQ + p.HK) * p.D;
    device const bfloat* x = qkvg + (uint64_t)n * (uint64_t)row_stride + (uint64_t)h * (uint64_t)p.D;

    uint pos = p.pos_offset + n;
    uint slot = (p.is_sliding != 0u) ? (pos % p.kv_capacity) : pos;

    // V heads: store directly to v_cache (no norm, no RoPE)
    if (h >= p.HQ + p.HK) {
        uint vh = h - (p.HQ + p.HK);
        uint64_t head_slot = (uint64_t)vh * (uint64_t)p.kv_capacity + (uint64_t)slot;
        float v0 = (lane < p.D) ? (float)x[lane] : 0.0f;
        float v1 = (lane + 32u < p.D) ? (float)x[lane + 32u] : 0.0f;
        store_kv_head_d64(v_cache, v_scales, head_slot, p.kv_mode, lane, v0, v1);
        return;
    }

    // Q and K heads: RMSNorm (+ Q scale + optional traditional interleaved RoPE)
    // D = 64 -> 2 elements per lane: lane and lane + 32
    float v0 = (lane < p.D) ? (float)x[lane] : 0.0f;
    float v1 = (lane + 32u < p.D) ? (float)x[lane + 32u] : 0.0f;
    float sum_sq = v0 * v0 + v1 * v1;
    float rstd = metal::precise::rsqrt(simd_sum(sum_sq) / (float)p.D + p.eps);

    bfloat y0 = (bfloat)(v0 * rstd);
    bfloat y1 = (bfloat)(v1 * rstd);
    if (h < p.HQ) {
        y0 = (bfloat)((float)y0 * p.query_scale);
        y1 = (bfloat)((float)y1 * p.query_scale);
    }

    if (p.use_rope != 0u) {
        float fpos = (float)pos;
        float half_d = (float)(p.D >> 1);

        // Element 0: d = lane
        {
            float self = (float)y0;
            float other = simd_shuffle_xor(self, 1);
            float inv_freq = metal::precise::exp2(-((float)(lane >> 1) / half_d) * p.log2_base);
            float theta = fpos * inv_freq;
            float c = metal::precise::cos(theta);
            float s = metal::precise::sin(theta);
            y0 = (bfloat)(((lane & 1u) == 0u) ? (self * c - other * s) : (other * s + self * c));
        }
        // Element 1: d = lane + 32
        {
            uint d1 = lane + 32u;
            float self = (float)y1;
            float other = simd_shuffle_xor(self, 1);
            float inv_freq = metal::precise::exp2(-((float)(d1 >> 1) / half_d) * p.log2_base);
            float theta = fpos * inv_freq;
            float c = metal::precise::cos(theta);
            float s = metal::precise::sin(theta);
            y1 = (bfloat)(((d1 & 1u) == 0u) ? (self * c - other * s) : (other * s + self * c));
        }
    }

    if (h < p.HQ) {
        uint64_t q_off = ((uint64_t)n * (uint64_t)p.HQ + (uint64_t)h) * (uint64_t)p.D;
        if (lane < p.D) q_out[q_off + lane] = y0;
        if (lane + 32u < p.D) q_out[q_off + lane + 32u] = y1;
    } else {
        uint kh = h - p.HQ;
        uint64_t head_slot = (uint64_t)kh * (uint64_t)p.kv_capacity + (uint64_t)slot;
        store_kv_head_d64(k_cache, k_scales, head_slot, p.kv_mode, lane, (float)y0, (float)y1);
    }
}

// ----------------------------------------------------------------------------
// 3a. flash_decode_gqa_gate (single-pass decode + fused rms_norm_sigmoid_gate)
// Each TG owns 1 KV head + all GQA Q heads (e.g. 8 Q heads per KV head),
// cooperatively loading 8 KV tokens at a time into 4 KiB TG SRAM.
// Dispatch: grid = (HK, B, 1), tg = (256, 1, 1) [8 SIMD groups]
// ----------------------------------------------------------------------------
kernel void MK(flash_decode_gqa_gate)(
    device const bfloat* Q        [[buffer(0)]],
    device const uchar* k_cache   [[buffer(1)]],
    device const uchar* v_cache   [[buffer(2)]],
    device const half2* k_scales  [[buffer(3)]],
    device const half2* v_scales  [[buffer(4)]],
    device const bfloat* gate_buf [[buffer(5)]],
    device bfloat* out            [[buffer(6)]],
    constant FlashDecodeParams& p [[buffer(7)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint kh = tgid.x;
    uint b  = tgid.y;
    if (kh >= p.HK || b >= p.B) return;

    uint gqa = p.HQ / p.HK;
    uint q_pos = p.pos_offset + b;
    uint p_start = (p.is_sliding != 0u && q_pos + 1u > p.window_size) ? (q_pos + 1u - p.window_size) : 0u;
    uint p_end = q_pos + 1u;

    threadgroup float sm_k[8][64];
    threadgroup float sm_v[8][64];

    for (uint g_base = 0u; g_base < gqa; g_base += 8u) {
        uint g = g_base + sg;
        bool active_q = (g < gqa);
        uint qh = kh * gqa + g;

        float q0 = 0.0f, q1 = 0.0f;
        if (active_q) {
            uint64_t q_off = ((uint64_t)b * (uint64_t)p.HQ + (uint64_t)qh) * 64ull;
            q0 = (float)Q[q_off + lane] * p.attn_scale;
            q1 = (float)Q[q_off + lane + 32u] * p.attn_scale;
        }

        float m_i = -INFINITY;
        float l_i = 0.0f;
        float o0 = 0.0f, o1 = 0.0f;

        for (uint kp = p_start; kp < p_end; kp += 8u) {
            uint tile_cnt = min(8u, p_end - kp);
            if (sg < tile_cnt) {
                uint pos_t = kp + sg;
                uint slot = (p.is_sliding != 0u) ? (pos_t % p.kv_capacity) : pos_t;
                uint64_t hs = (uint64_t)kh * (uint64_t)p.kv_capacity + (uint64_t)slot;
                float k0, k1, v0, v1;
                load_kv_head_d64(k_cache, k_scales, hs, p.kv_mode, lane, k0, k1);
                load_kv_head_d64(v_cache, v_scales, hs, p.kv_mode, lane, v0, v1);
                sm_k[sg][lane]       = k0;
                sm_k[sg][lane + 32u] = k1;
                sm_v[sg][lane]       = v0;
                sm_v[sg][lane + 32u] = v1;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (active_q) {
                for (uint t = 0u; t < tile_cnt; ++t) {
                    float dot = simd_sum(q0 * sm_k[t][lane] + q1 * sm_k[t][lane + 32u]);
                    float m_new = max(m_i, dot);
                    float alpha = (m_i > -INFINITY) ? metal::precise::exp(m_i - m_new) : 0.0f;
                    float pw = metal::precise::exp(dot - m_new);
                    l_i = l_i * alpha + pw;
                    o0 = o0 * alpha + pw * sm_v[t][lane];
                    o1 = o1 * alpha + pw * sm_v[t][lane + 32u];
                    m_i = m_new;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (active_q) {
            float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
            o0 *= inv_l;
            o1 *= inv_l;

            // Fused rms_norm_sigmoid_gate (fp32 math, one BF16 rounding)
            float rstd = metal::precise::rsqrt(simd_sum(o0 * o0 + o1 * o1) * (1.0f / 64.0f) + p.rms_eps);
            uint64_t g_off = (uint64_t)b * (uint64_t)p.gate_row_stride + (uint64_t)p.gate_col_offset + (uint64_t)qh * 64ull;
            float sig0 = sigmoid_f32((float)gate_buf[g_off + lane]);
            float sig1 = sigmoid_f32((float)gate_buf[g_off + lane + 32u]);

            uint64_t out_off = ((uint64_t)b * (uint64_t)p.HQ + (uint64_t)qh) * 64ull;
            out[out_off + lane]       = (bfloat)(o0 * rstd * sig0);
            out[out_off + lane + 32u] = (bfloat)(o1 * rstd * sig1);
        }
    }
}

// ----------------------------------------------------------------------------
// 3b. flash_decode_splitk (Stage 1 of Split-K FlashDecoding for long contexts)
// partial_o: [B, num_splits, HQ, 64] float
// partial_ml: [B, num_splits, HQ] float2 (m_i, l_i)
// Dispatch: grid = (num_splits, HK, B), tg = (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void MK(flash_decode_splitk)(
    device const bfloat* Q        [[buffer(0)]],
    device const uchar* k_cache   [[buffer(1)]],
    device const uchar* v_cache   [[buffer(2)]],
    device const half2* k_scales  [[buffer(3)]],
    device const half2* v_scales  [[buffer(4)]],
    device float* partial_o       [[buffer(5)]],
    device float2* partial_ml     [[buffer(6)]],
    constant FlashDecodeParams& p [[buffer(7)]],
    uint3 tgid                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint sp = tgid.x;
    uint kh = tgid.y;
    uint b  = tgid.z;
    if (sp >= p.num_splits || kh >= p.HK || b >= p.B) return;

    uint gqa = p.HQ / p.HK;
    uint q_pos = p.pos_offset + b;
    uint p_start = (p.is_sliding != 0u && q_pos + 1u > p.window_size) ? (q_pos + 1u - p.window_size) : 0u;
    uint p_end = q_pos + 1u;
    uint total_len = p_end - p_start;

    uint chunk = (total_len + p.num_splits - 1u) / p.num_splits;
    uint sp_start = p_start + min(sp * chunk, total_len);
    uint sp_end   = p_start + min((sp + 1u) * chunk, total_len);

    threadgroup float sm_k[8][64];
    threadgroup float sm_v[8][64];

    for (uint g_base = 0u; g_base < gqa; g_base += 8u) {
        uint g = g_base + sg;
        bool active_q = (g < gqa);
        uint qh = kh * gqa + g;

        float q0 = 0.0f, q1 = 0.0f;
        if (active_q) {
            uint64_t q_off = ((uint64_t)b * (uint64_t)p.HQ + (uint64_t)qh) * 64ull;
            q0 = (float)Q[q_off + lane] * p.attn_scale;
            q1 = (float)Q[q_off + lane + 32u] * p.attn_scale;
        }

        float m_i = -INFINITY;
        float l_i = 0.0f;
        float o0 = 0.0f, o1 = 0.0f;

        for (uint kp = sp_start; kp < sp_end; kp += 8u) {
            uint tile_cnt = min(8u, sp_end - kp);
            if (sg < tile_cnt) {
                uint pos_t = kp + sg;
                uint slot = (p.is_sliding != 0u) ? (pos_t % p.kv_capacity) : pos_t;
                uint64_t hs = (uint64_t)kh * (uint64_t)p.kv_capacity + (uint64_t)slot;
                float k0, k1, v0, v1;
                load_kv_head_d64(k_cache, k_scales, hs, p.kv_mode, lane, k0, k1);
                load_kv_head_d64(v_cache, v_scales, hs, p.kv_mode, lane, v0, v1);
                sm_k[sg][lane]       = k0;
                sm_k[sg][lane + 32u] = k1;
                sm_v[sg][lane]       = v0;
                sm_v[sg][lane + 32u] = v1;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (active_q) {
                for (uint t = 0u; t < tile_cnt; ++t) {
                    float dot = simd_sum(q0 * sm_k[t][lane] + q1 * sm_k[t][lane + 32u]);
                    float m_new = max(m_i, dot);
                    float alpha = (m_i > -INFINITY) ? metal::precise::exp(m_i - m_new) : 0.0f;
                    float pw = metal::precise::exp(dot - m_new);
                    l_i = l_i * alpha + pw;
                    o0 = o0 * alpha + pw * sm_v[t][lane];
                    o1 = o1 * alpha + pw * sm_v[t][lane + 32u];
                    m_i = m_new;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (active_q) {
            uint64_t idx = ((uint64_t)b * (uint64_t)p.num_splits + (uint64_t)sp) * (uint64_t)p.HQ + (uint64_t)qh;
            float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
            partial_o[idx * 64ull + lane]       = o0 * inv_l;
            partial_o[idx * 64ull + lane + 32u] = o1 * inv_l;
            if (lane == 0u) {
                partial_ml[idx] = float2(m_i, l_i);
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 3c. flash_decode_reduce_gate (Stage 2 of Split-K + fused rms_norm_sigmoid_gate)
// Dispatch: grid = (ceil(B * HQ / 8), 1, 1), tg = (256, 1, 1) [1 SG per (b, qh)]
// ----------------------------------------------------------------------------
kernel void MK(flash_decode_reduce_gate)(
    device const float* partial_o  [[buffer(0)]],
    device const float2* partial_ml [[buffer(1)]],
    device const bfloat* gate_buf  [[buffer(2)]],
    device bfloat* out             [[buffer(3)]],
    constant FlashDecodeParams& p  [[buffer(4)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint row = tgid * 8u + sg;
    if (row >= p.B * p.HQ) return;

    uint b  = row / p.HQ;
    uint qh = row - b * p.HQ;

    float m_max = -INFINITY;
    for (uint sp = 0u; sp < p.num_splits; ++sp) {
        uint64_t idx = ((uint64_t)b * (uint64_t)p.num_splits + (uint64_t)sp) * (uint64_t)p.HQ + (uint64_t)qh;
        float2 ml = partial_ml[idx];
        if (ml.y > 0.0f) {
            m_max = max(m_max, ml.x);
        }
    }

    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f;
    for (uint sp = 0u; sp < p.num_splits; ++sp) {
        uint64_t idx = ((uint64_t)b * (uint64_t)p.num_splits + (uint64_t)sp) * (uint64_t)p.HQ + (uint64_t)qh;
        float2 ml = partial_ml[idx];
        if (ml.y > 0.0f) {
            float w = ml.y * metal::precise::exp(ml.x - m_max);
            l_sum += w;
            o0 = fma(w, partial_o[idx * 64ull + lane], o0);
            o1 = fma(w, partial_o[idx * 64ull + lane + 32u], o1);
        }
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    o0 *= inv_l;
    o1 *= inv_l;

    float rstd = metal::precise::rsqrt(simd_sum(o0 * o0 + o1 * o1) * (1.0f / 64.0f) + p.rms_eps);
    uint64_t g_off = (uint64_t)b * (uint64_t)p.gate_row_stride + (uint64_t)p.gate_col_offset + (uint64_t)qh * 64ull;
    float sig0 = sigmoid_f32((float)gate_buf[g_off + lane]);
    float sig1 = sigmoid_f32((float)gate_buf[g_off + lane + 32u]);

    uint64_t out_off = ((uint64_t)b * (uint64_t)p.HQ + (uint64_t)qh) * 64ull;
    out[out_off + lane]       = (bfloat)(o0 * rstd * sig0);
    out[out_off + lane + 32u] = (bfloat)(o1 * rstd * sig1);
}

// ----------------------------------------------------------------------------
// 4. norm_add_norm: Exact port of mlx_vlm/kernels/norm_add_norm.py (vectorized float4/bfloat4)
// Dispatch: grid = (B, 1, 1), tg = (1024, 1, 1)
// ----------------------------------------------------------------------------
kernel void MK(norm_add_norm)(
    device const bfloat* branch [[buffer(0)]],
    device const float* stream  [[buffer(1)]],
    device const float* alpha   [[buffer(2)]],
    device const float* beta    [[buffer(3)]],
    device const bfloat* post_w [[buffer(4)]],
    device const bfloat* pre_w  [[buffer(5)]],
    device float* new_stream    [[buffer(6)]],
    device bfloat* normed       [[buffer(7)]],
    constant NormAddNormParams& p [[buffer(8)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint tid                    [[thread_position_in_threadgroup]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    if (tgid >= p.B) return;

    constexpr int TG = 1024;
    threadgroup float buf[2][32];

    bool post_scale = (p.flags & 1u) != 0u;
    bool has_next   = (p.flags & 2u) != 0u;
    uint64_t base = (uint64_t)tgid * (uint64_t)p.D;

    // Fast vectorized float4/bfloat4 path (D == 8192 -> 2 vec4s/thread, 4x fewer mem ops!)
    if ((p.D & 3u) == 0u && p.D <= 16384u) {
        constexpr int V_MAX = 4;
        uint n4 = p.D >> 2;
        int v_cnt = (int)((n4 + TG - 1u) / TG);

        device const ushort4* br4  = (device const ushort4*)(branch + base);
        device const float4*  st4  = (device const float4*)(stream + base);
        device const float4*  al4  = (device const float4*)alpha;
        device const float4*  be4  = (device const float4*)beta;
        device const ushort4* pow4 = (device const ushort4*)post_w;
        device const ushort4* prw4 = (device const ushort4*)pre_w;
        device float4*        ns4  = (device float4*)(new_stream + base);
        device ushort4*       nm4  = (device ushort4*)(normed + base);

        float4 v[V_MAX], st[V_MAX], al[V_MAX], be[V_MAX], pw[V_MAX];
        float sum_sq = 0.0f;

        for (int i = 0; i < v_cnt; ++i) {
            uint d4 = tid + (uint)i * TG;
            v[i] = float4(0.0f); st[i] = float4(0.0f); al[i] = float4(0.0f); be[i] = float4(0.0f); pw[i] = float4(0.0f);
            if (d4 < n4) {
                v[i]  = float4(as_type<bfloat4>(br4[d4]));
                st[i] = st4[d4];
                al[i] = al4[d4];
                be[i] = be4[d4];
                if (has_next) pw[i] = float4(as_type<bfloat4>(prw4[d4]));
                if (post_scale) {
                    float4 w = float4(as_type<bfloat4>(pow4[d4]));
                    v[i] = float4(bfloat4(w * v[i]));
                }
            }
            sum_sq += dot(v[i], v[i]);
        }

        float rstd = metal::precise::rsqrt(block_sum_once<TG>(sum_sq, buf[0], lane, sg) / (float)p.D + p.post_eps);

        float sum_sq2 = 0.0f;
        for (int i = 0; i < v_cnt; ++i) {
            uint d4 = tid + (uint)i * TG;
            float4 s = float4(0.0f);
            if (d4 < n4) {
                float4 n = float4(bfloat4(v[i] * rstd));
#ifdef MUSE_PRECISE_MATH
                s = al[i] * st[i] + be[i] * n;
#else
                s = fma(be[i], n, al[i] * st[i]);
#endif
                ns4[d4] = s;
            }
            v[i] = s;
            sum_sq2 += dot(s, s);
        }

        if (has_next) {
            float rstd2 = metal::precise::rsqrt(block_sum_once<TG>(sum_sq2, buf[1], lane, sg) / (float)p.D + p.pre_eps);
            for (int i = 0; i < v_cnt; ++i) {
                uint d4 = tid + (uint)i * TG;
                if (d4 < n4) {
                    nm4[d4] = as_type<ushort4>(bfloat4(v[i] * rstd2 * pw[i]));
                }
            }
        }
        return;
    }

    constexpr int R_MAX = 16;
    int r_cnt = (int)((p.D + TG - 1u) / TG);
    float v[R_MAX], st[R_MAX], al[R_MAX], be[R_MAX], pw[R_MAX];
    float sum_sq = 0.0f;
    for (int i = 0; i < r_cnt; ++i) {
        uint d = tid + (uint)i * TG;
        v[i] = st[i] = al[i] = be[i] = pw[i] = 0.0f;
        if (d < p.D) {
            v[i]  = (float)branch[base + d];
            st[i] = stream[base + d];
            al[i] = alpha[d];
            be[i] = beta[d];
            if (has_next) pw[i] = (float)pre_w[d];
            if (post_scale) {
                float w = (float)post_w[d];
                v[i] = (float)(bfloat)(w * v[i]);
            }
        }
        sum_sq += v[i] * v[i];
    }
    float rstd = metal::precise::rsqrt(block_sum_once<TG>(sum_sq, buf[0], lane, sg) / (float)p.D + p.post_eps);
    float sum_sq2 = 0.0f;
    for (int i = 0; i < r_cnt; ++i) {
        uint d = tid + (uint)i * TG;
        float s = 0.0f;
        if (d < p.D) {
            float n = (float)(bfloat)(v[i] * rstd);
            s = al[i] * st[i] + be[i] * n;
            new_stream[base + d] = s;
        }
        v[i] = s;
        sum_sq2 += s * s;
    }
    if (has_next) {
        float rstd2 = metal::precise::rsqrt(block_sum_once<TG>(sum_sq2, buf[1], lane, sg) / (float)p.D + p.pre_eps);
        for (int i = 0; i < r_cnt; ++i) {
            uint d = tid + (uint)i * TG;
            if (d < p.D) {
                normed[base + d] = (bfloat)(v[i] * rstd2 * pw[i]);
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 5a-b1. router_gemv_f32_b1: High-occupancy B==1 Split-K router GEMV
// 1 row per TG (256 TGs across 80 GPU cores instead of 64 TGs!) with 4 SGs splitting K.
// Dispatch: grid = (E, B, 1), tg = (128, 1, 1) — bit-identical across B=1..8!
// ----------------------------------------------------------------------------
kernel void MK(router_gemv_f32_b1)(
    device const bfloat* X       [[buffer(0)]],
    device const float* gate_w   [[buffer(1)]],
    device float* logits         [[buffer(2)]],
    constant RouterGemvParams& p [[buffer(3)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    uint row = tgid.x;
    uint b   = tgid.y;
    if (row >= p.E || b >= p.B) return;

    device const float* w_row = gate_w + (uint64_t)row * (uint64_t)p.K;
    device const bfloat* x_row = X + (uint64_t)b * (uint64_t)p.K;
    float4 acc0 = float4(0.0f);
    float4 acc1 = float4(0.0f);

    uint k_main = p.K & ~1023u;
    for (uint k = sg * 256u + lane * 8u; k < k_main; k += 1024u) {
        float4 w0 = *(device const float4*)(w_row + k);
        float4 w1 = *(device const float4*)(w_row + k + 4u);
        ulong2 xr = *(device const ulong2*)(x_row + k);
        acc0 = fma(w0, float4(as_type<bfloat4>(xr.x)), acc0);
        acc1 = fma(w1, float4(as_type<bfloat4>(xr.y)), acc1);
    }
    float4 s4 = acc0 + acc1;
    float acc = (s4.x + s4.y) + (s4.z + s4.w);
    uint tid = sg * 32u + lane;
    for (uint k = k_main + tid; k < p.K; k += 128u) {
        acc = fma(w_row[k], (float)x_row[k], acc);
    }

    float sg_sum = simd_sum(acc);
    threadgroup float sm[4];
    if (lane == 0u) sm[sg] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        logits[(uint64_t)b * (uint64_t)p.E + row] = (sm[0] + sm[1]) + (sm[2] + sm[3]);
    }
}

// ----------------------------------------------------------------------------
// 5a. router_gemv_f32: Phase 13 Lever P13-L1 scalar-hoisted striped 4-SG Split-K
// logits[B, E] = f32(X[B, K]) @ gate_w[E, K]^T (100% exact FP32 math!)
// Dispatch: grid = (E, ceil(B/8), 1), tg = (128, 1, 1)
// ----------------------------------------------------------------------------
kernel void MK(router_gemv_f32)(
    device const bfloat* X     [[buffer(0)]],
    device const float* gate_w [[buffer(1)]],
    device float* logits       [[buffer(2)]],
    constant RouterGemvParams& p [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    if (tgid.x >= p.E) return;
    uint row = stripe_tile_id(tgid.x, p.E);

    uint b0 = tgid.y * 8u;
    if (b0 >= p.B) return;
    uint b_cnt = min(8u, p.B - b0);

    uint64_t K64 = (uint64_t)p.K;
    uint64_t E64 = (uint64_t)p.E;
    device const float* w_row = gate_w + (uint64_t)row * K64;
    threadgroup float sm[8][4];

    if ((p.K & 1023u) == 0u && b_cnt == 8u) {
        device const bfloat* x0 = X + (uint64_t)(b0 + 0u) * K64;
        device const bfloat* x1 = X + (uint64_t)(b0 + 1u) * K64;
        device const bfloat* x2 = X + (uint64_t)(b0 + 2u) * K64;
        device const bfloat* x3 = X + (uint64_t)(b0 + 3u) * K64;
        device const bfloat* x4 = X + (uint64_t)(b0 + 4u) * K64;
        device const bfloat* x5 = X + (uint64_t)(b0 + 5u) * K64;
        device const bfloat* x6 = X + (uint64_t)(b0 + 6u) * K64;
        device const bfloat* x7 = X + (uint64_t)(b0 + 7u) * K64;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        for (uint k = sg * 256u + lane * 8u; k < p.K; k += 1024u) {
            float4 w0 = *(device const float4*)(w_row + k);
            float4 w1 = *(device const float4*)(w_row + k + 4u);
            { ulong2 xr = *(device const ulong2*)(x0 + k); a0 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); }
            { ulong2 xr = *(device const ulong2*)(x1 + k); a1 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); }
            { ulong2 xr = *(device const ulong2*)(x2 + k); a2 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); }
            { ulong2 xr = *(device const ulong2*)(x3 + k); a3 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); }
            { ulong2 xr = *(device const ulong2*)(x4 + k); a4 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); }
            { ulong2 xr = *(device const ulong2*)(x5 + k); a5 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); }
            { ulong2 xr = *(device const ulong2*)(x6 + k); a6 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); }
            { ulong2 xr = *(device const ulong2*)(x7 + k); a7 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); }
        }
        float r0 = simd_sum(a0), r1 = simd_sum(a1), r2 = simd_sum(a2), r3 = simd_sum(a3);
        float r4 = simd_sum(a4), r5 = simd_sum(a5), r6 = simd_sum(a6), r7 = simd_sum(a7);
        if (lane == 0u) {
            sm[0][sg] = r0; sm[1][sg] = r1; sm[2][sg] = r2; sm[3][sg] = r3;
            sm[4][sg] = r4; sm[5][sg] = r5; sm[6][sg] = r6; sm[7][sg] = r7;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && lane < 8u) {
            logits[(uint64_t)(b0 + lane) * E64 + row] = (sm[lane][0] + sm[lane][1]) + (sm[lane][2] + sm[lane][3]);
        }
        return;
    }

    if ((p.K & 1023u) == 0u && b_cnt <= 4u) {
        device const bfloat* x0 = X + (uint64_t)(b0 + 0u) * K64;
        device const bfloat* x1 = X + (uint64_t)(b0 + min(1u, b_cnt - 1u)) * K64;
        device const bfloat* x2 = X + (uint64_t)(b0 + min(2u, b_cnt - 1u)) * K64;
        device const bfloat* x3 = X + (uint64_t)(b0 + min(3u, b_cnt - 1u)) * K64;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint k = sg * 256u + lane * 8u; k < p.K; k += 1024u) {
            float4 w0 = *(device const float4*)(w_row + k);
            float4 w1 = *(device const float4*)(w_row + k + 4u);
            { ulong2 xr = *(device const ulong2*)(x0 + k); a0 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); }
            if (b_cnt > 1u) { ulong2 xr = *(device const ulong2*)(x1 + k); a1 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); }
            if (b_cnt > 2u) { ulong2 xr = *(device const ulong2*)(x2 + k); a2 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); }
            if (b_cnt > 3u) { ulong2 xr = *(device const ulong2*)(x3 + k); a3 += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y))); }
        }
        float r0 = simd_sum(a0), r1 = simd_sum(a1), r2 = simd_sum(a2), r3 = simd_sum(a3);
        if (lane == 0u) {
            sm[0][sg] = r0; sm[1][sg] = r1; sm[2][sg] = r2; sm[3][sg] = r3;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && lane < b_cnt) {
            logits[(uint64_t)(b0 + lane) * E64 + row] = (sm[lane][0] + sm[lane][1]) + (sm[lane][2] + sm[lane][3]);
        }
        return;
    }

    float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
    uint k_main = p.K & ~1023u;
    for (uint k = sg * 256u + lane * 8u; k < k_main; k += 1024u) {
        float4 w0 = *(device const float4*)(w_row + k);
        float4 w1 = *(device const float4*)(w_row + k + 4u);
        for (uint b = 0u; b < b_cnt; ++b) {
            ulong2 xr = *(device const ulong2*)(X + (uint64_t)(b0 + b) * K64 + k);
            acc[b] += dot(w0, float4(as_type<bfloat4>(xr.x))) + dot(w1, float4(as_type<bfloat4>(xr.y)));
        }
    }
    uint tid = sg * 32u + lane;
    for (uint k = k_main + tid; k < p.K; k += 128u) {
        float w = w_row[k];
        for (uint b = 0u; b < b_cnt; ++b) {
            acc[b] = fma(w, (float)X[(uint64_t)(b0 + b) * K64 + k], acc[b]);
        }
    }
    for (uint b = 0u; b < b_cnt; ++b) {
        float r = simd_sum(acc[b]);
        if (lane == 0u) sm[b][sg] = r;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < b_cnt) {
        logits[(uint64_t)(b0 + lane) * E64 + row] = (sm[lane][0] + sm[lane][1]) + (sm[lane][2] + sm[lane][3]);
    }
}

// ----------------------------------------------------------------------------
// 5b. expert_routing: Exact port of mlx_vlm/kernels/expert_routing.py
// Stable sigmoid of logits*multiplier, + bias, lowest-index tie-break top-K,
// weights = w / (sum + eps) * route_scale.
// Dispatch: grid = (ceil(B / 8), 1, 1), tg = (256, 1, 1) [1 SG per token]
// ----------------------------------------------------------------------------
kernel void MK(expert_routing)(
    device const float* logits      [[buffer(0)]],
    device const float* bias        [[buffer(1)]],
    device uint32_t* inds           [[buffer(2)]],
    device float* weights           [[buffer(3)]],
    constant ExpertRoutingParams& p [[buffer(4)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint token = tgid * 8u + sg;
    if (token >= p.B) return;

    constexpr int R_MAX = 16; // up to E = 512
    constexpr int K_MAX = 16;
    int R = (int)((p.E + 31u) >> 5);
    device const float* row = logits + (uint64_t)token * (uint64_t)p.E;

    float score[R_MAX];
    float biased[R_MAX];
    for (int i = 0; i < R; ++i) {
        uint e = lane + 32u * (uint)i;
        score[i] = 0.0f;
        biased[i] = -INFINITY;
        if (e < p.E) {
            float x = row[e] * p.multiplier;
            score[i] = stable_sigmoid_f32(x);
            biased[i] = score[i] + bias[e];
        }
    }

    float w[K_MAX];
    for (uint k = 0u; k < p.top_k; ++k) {
        float best = -INFINITY;
        int best_e = (int)p.E;
        for (int i = 0; i < R; ++i) {
            int e = (int)(lane + 32u * (uint)i);
            if (biased[i] > best || (biased[i] == best && e < best_e)) {
                best = biased[i];
                best_e = e;
            }
        }
        float top = simd_max(best);
        int winner = simd_min((best == top) ? best_e : (int)p.E);
        float s = 0.0f;
        for (int i = 0; i < R; ++i) {
            if ((int)(lane + 32u * (uint)i) == winner) {
                s = score[i];
                biased[i] = -INFINITY;
            }
        }
        w[k] = simd_sum(s);
        if (lane == 0u) {
            inds[(uint64_t)token * (uint64_t)p.top_k + k] = (uint32_t)winner;
        }
    }

    float total = 0.0f;
    for (uint k = 0u; k < p.top_k; ++k) {
        total = w[k] + total;
    }
    if (lane == 0u) {
        for (uint k = 0u; k < p.top_k; ++k) {
            weights[(uint64_t)token * (uint64_t)p.top_k + k] = w[k] / (total + p.eps) * p.route_scale;
        }
    }
}

// ----------------------------------------------------------------------------
// 6. post_expert_norm_combine: Exact port of post_expert_norm_combine.py
// InputScaleRMSNorm(eps=1e-8) per expert + weighted sum across TOP_K -> BF16
// Dispatch: grid = (B, 1, 1), tg = (1024, 1, 1)
// ----------------------------------------------------------------------------
kernel void MK(post_expert_norm_combine)(
    device const bfloat* experts         [[buffer(0)]],
    device const float* weights          [[buffer(1)]],
    device const bfloat* norm_w          [[buffer(2)]],
    device bfloat* out                   [[buffer(3)]],
    constant PostExpertCombineParams& p  [[buffer(4)]],
    uint tgid                            [[threadgroup_position_in_grid]],
    uint tid                             [[thread_position_in_threadgroup]],
    uint sg                              [[simdgroup_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]]
) {
    if (tgid >= p.B) return;

    constexpr int TG = 1024;
    constexpr int SG = 32;
    constexpr int K_MAX = 16;
    constexpr int R_MAX = 8; // supports D up to 8192 (Muse MoE D=4096 -> R=4)

    threadgroup float buf[K_MAX * SG];

    // Fast vectorized bfloat4 path (D == 4096 -> 1 single ushort4 load per thread per expert!)
    if ((p.D & 3u) == 0u && p.D <= 4096u) {
        uint n4 = p.D >> 2;
        device const ushort4* nw4 = (device const ushort4*)norm_w;
        float4 wv = (tid < n4) ? float4(as_type<bfloat4>(nw4[tid])) : float4(0.0f);

        float sum_sq[K_MAX];
        for (uint k = 0u; k < p.K; ++k) {
            uint64_t base4 = ((uint64_t)tgid * (uint64_t)p.K + (uint64_t)k) * (uint64_t)n4;
            device const ushort4* exp4 = (device const ushort4*)experts + base4;
            float4 v = (tid < n4) ? (float4(as_type<bfloat4>(exp4[tid])) * wv) : float4(0.0f);
            sum_sq[k] = simd_sum(dot(v, v));
        }

        if (lane == 0u) {
            for (uint k = 0u; k < p.K; ++k) buf[k * SG + sg] = sum_sq[k];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0u; k < p.K; ++k) sum_sq[k] = simd_sum(buf[k * SG + lane]);

        float4 acc = float4(0.0f);
        for (uint k = 0u; k < p.K; ++k) {
            float inv = metal::precise::rsqrt(sum_sq[k] / (float)p.D + p.eps);
            float ew = (float)(bfloat)weights[(uint64_t)tgid * (uint64_t)p.K + k];
            uint64_t base4 = ((uint64_t)tgid * (uint64_t)p.K + (uint64_t)k) * (uint64_t)n4;
            device const ushort4* exp4 = (device const ushort4*)experts + base4;
            if (tid < n4) {
                float4 v = float4(as_type<bfloat4>(exp4[tid])) * wv;
#ifdef MUSE_PRECISE_MATH
                acc = float4(bfloat4(acc + (v * inv) * ew));
#else
                acc = float4(bfloat4(acc + v * (inv * ew)));
#endif
            }
        }
        if (tid < n4) {
            device ushort4* out4 = (device ushort4*)out + (uint64_t)tgid * (uint64_t)n4;
            out4[tid] = as_type<ushort4>(bfloat4(acc));
        }
        return;
    }

    int r_cnt = (int)((p.D + TG - 1u) / TG);

    float w[R_MAX];
    for (int i = 0; i < r_cnt; ++i) {
        uint d = tid + (uint)i * TG;
        w[i] = (d < p.D) ? (float)norm_w[d] : 0.0f;
    }

    float sum_sq[K_MAX];
    for (uint k = 0u; k < p.K; ++k) {
        uint64_t base = ((uint64_t)tgid * (uint64_t)p.K + (uint64_t)k) * (uint64_t)p.D;
        float sq = 0.0f;
        for (int i = 0; i < r_cnt; ++i) {
            uint d = tid + (uint)i * TG;
            float xv = (d < p.D) ? (float)experts[base + d] : 0.0f;
            float v = xv * w[i];
            sq += v * v;
        }
        sum_sq[k] = simd_sum(sq);
    }

    if (lane == 0u) {
        for (uint k = 0u; k < p.K; ++k) {
            buf[k * SG + sg] = sum_sq[k];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k = 0u; k < p.K; ++k) {
        sum_sq[k] = simd_sum(buf[k * SG + lane]);
    }

    float acc[R_MAX];
    for (int i = 0; i < r_cnt; ++i) acc[i] = 0.0f;

    for (uint k = 0u; k < p.K; ++k) {
        float inv = metal::precise::rsqrt(sum_sq[k] / (float)p.D + p.eps);
        float ew = (float)(bfloat)weights[(uint64_t)tgid * (uint64_t)p.K + k];
        uint64_t base = ((uint64_t)tgid * (uint64_t)p.K + (uint64_t)k) * (uint64_t)p.D;
        for (int i = 0; i < r_cnt; ++i) {
            uint d = tid + (uint)i * TG;
            if (d < p.D) {
                float v = (float)experts[base + d] * w[i];
                acc[i] = (float)(bfloat)(acc[i] + v * inv * ew);
            }
        }
    }

    uint64_t out_base = (uint64_t)tgid * (uint64_t)p.D;
    for (int i = 0; i < r_cnt; ++i) {
        uint d = tid + (uint)i * TG;
        if (d < p.D) {
            out[out_base + d] = (bfloat)acc[i];
        }
    }
}

// ----------------------------------------------------------------------------
// 7a. rms_norm_bf16: BF16 -> BF16 RMSNorm (pre_expert_norm [4096], etc.)
// Dispatch: grid = (B, 1, 1), tg = (1024, 1, 1)
// ----------------------------------------------------------------------------
kernel void MK(rms_norm_bf16)(
    device const bfloat* x   [[buffer(0)]],
    device const bfloat* w   [[buffer(1)]],
    device bfloat* out       [[buffer(2)]],
    constant RmsNormParams& p [[buffer(3)]],
    uint tgid                [[threadgroup_position_in_grid]],
    uint tid                 [[thread_position_in_threadgroup]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    if (tgid >= p.B) return;

    constexpr int TG = 1024;
    constexpr int R_MAX = 16;
    threadgroup float buf[32];

    uint64_t base = (uint64_t)tgid * (uint64_t)p.D;
    int r_cnt = (int)((p.D + TG - 1u) / TG);

    float v[R_MAX];
    float sum_sq = 0.0f;
    for (int i = 0; i < r_cnt; ++i) {
        uint d = tid + (uint)i * TG;
        float val = (d < p.D) ? (float)x[base + d] : 0.0f;
        v[i] = val;
        sum_sq += val * val;
    }

    float rstd = metal::precise::rsqrt(block_sum_once<TG>(sum_sq, buf, lane, sg) / (float)p.D + p.eps);
    for (int i = 0; i < r_cnt; ++i) {
        uint d = tid + (uint)i * TG;
        if (d < p.D) {
            out[base + d] = (bfloat)(v[i] * rstd * (float)w[d]);
        }
    }
}

// ----------------------------------------------------------------------------
// 7b. rms_norm_f32_to_bf16: FP32 stream -> BF16 RMSNorm (final model.norm [8192])
// Dispatch: grid = (B, 1, 1), tg = (1024, 1, 1)
// ----------------------------------------------------------------------------
kernel void MK(rms_norm_f32_to_bf16)(
    device const float* x    [[buffer(0)]],
    device const bfloat* w   [[buffer(1)]],
    device bfloat* out       [[buffer(2)]],
    constant RmsNormParams& p [[buffer(3)]],
    uint tgid                [[threadgroup_position_in_grid]],
    uint tid                 [[thread_position_in_threadgroup]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    if (tgid >= p.B) return;

    constexpr int TG = 1024;
    constexpr int R_MAX = 16;
    threadgroup float buf[32];

    uint64_t base = (uint64_t)tgid * (uint64_t)p.D;
    int r_cnt = (int)((p.D + TG - 1u) / TG);

    float v[R_MAX];
    float sum_sq = 0.0f;
    for (int i = 0; i < r_cnt; ++i) {
        uint d = tid + (uint)i * TG;
        float val = (d < p.D) ? x[base + d] : 0.0f;
        v[i] = val;
        sum_sq += val * val;
    }

    float rstd = metal::precise::rsqrt(block_sum_once<TG>(sum_sq, buf, lane, sg) / (float)p.D + p.eps);
    for (int i = 0; i < r_cnt; ++i) {
        uint d = tid + (uint)i * TG;
        if (d < p.D) {
            out[base + d] = (bfloat)(v[i] * rstd * (float)w[d]);
        }
    }
}


// ============================================================================
// Phase 6B-1 Levers P6-L9 & P6-L10a: Paged 64-tok Global KV & Batched Multi-Slot Kernels
// (Compiled in both default and -fno-fast-math *_precise variants!)
// ============================================================================

struct QkNormRopePagedParams {
    uint32_t B;
    uint32_t HQ;
    uint32_t HK;
    uint32_t D;
    uint32_t pos_offset;       // used when batched_pos == 0
    uint32_t kv_capacity;      // swa_capacity for SWA layers
    uint32_t use_rope;         // 1 = SWA RoPE, 0 = NoPE
    uint32_t is_sliding;       // 1 = per-slot SWA ring, 0 = 64-tok paged global
    uint32_t kv_mode;          // 0 = BF16, 1 = FP8, 2 = Q4
    uint32_t max_pages_per_seq;
    uint32_t single_slot_id;   // used when batched_pos == 0
    uint32_t batched_pos;      // 1 = read seq_slots[n] & seq_pos[n]
    float eps;
    float query_scale;
    float log2_base;
    uint32_t _pad;
};

struct FlashDecodePagedParams {
    uint32_t B;
    uint32_t HQ;
    uint32_t HK;
    uint32_t D;
    uint32_t pos_offset;       // used when batched_pos == 0
    uint32_t window_size;
    uint32_t kv_capacity;      // swa_capacity for SWA layers
    uint32_t is_sliding;       // 1 = per-slot SWA ring, 0 = 64-tok paged global
    uint32_t kv_mode;
    uint32_t num_splits;
    uint32_t gate_row_stride;
    uint32_t gate_col_offset;
    uint32_t max_pages_per_seq;
    uint32_t single_slot_id;   // used when batched_pos == 0
    uint32_t batched_pos;      // 1 = read seq_slots[b] & seq_pos[b]
    uint32_t _pad;
    float attn_scale;
    float rms_eps;
};

kernel void MK(qk_norm_rope_kv_store_paged)(
    device const bfloat* qkvg          [[buffer(0)]],
    device bfloat* q_out               [[buffer(1)]],
    device uchar* k_cache              [[buffer(2)]],
    device uchar* v_cache              [[buffer(3)]],
    device half2* k_scales             [[buffer(4)]],
    device half2* v_scales             [[buffer(5)]],
    device const uint32_t* page_table  [[buffer(6)]],
    device const uint32_t* seq_slots   [[buffer(7)]],
    device const uint32_t* seq_pos     [[buffer(8)]],
    constant QkNormRopePagedParams& p  [[buffer(9)]],
    uint tgid                          [[threadgroup_position_in_grid]],
    uint sg                            [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]
) {
    uint heads_per_tok = p.HQ + 2u * p.HK;
    uint row = tgid * 8u + sg;
    if (row >= p.B * heads_per_tok) return;

    uint n = row / heads_per_tok;
    uint h = row - n * heads_per_tok;
    uint row_stride = 2u * (p.HQ + p.HK) * p.D;
    device const bfloat* x = qkvg + (uint64_t)n * (uint64_t)row_stride + (uint64_t)h * (uint64_t)p.D;

    uint pos = (p.batched_pos != 0u) ? seq_pos[n] : (p.pos_offset + n);
    uint slot_id = (p.batched_pos != 0u) ? seq_slots[n] : p.single_slot_id;

    if (h >= p.HQ + p.HK) {
        uint vh = h - (p.HQ + p.HK);
        uint64_t hs = paged_kv_head_slot(page_table, slot_id, pos, vh, p.HK, p.kv_capacity, p.is_sliding, p.max_pages_per_seq);
        float v0 = (lane < p.D) ? (float)x[lane] : 0.0f;
        float v1 = (lane + 32u < p.D) ? (float)x[lane + 32u] : 0.0f;
        store_kv_head_d64(v_cache, v_scales, hs, p.kv_mode, lane, v0, v1);
        return;
    }

    float v0 = (lane < p.D) ? (float)x[lane] : 0.0f;
    float v1 = (lane + 32u < p.D) ? (float)x[lane + 32u] : 0.0f;
    float sum_sq = v0 * v0 + v1 * v1;
    float rstd = metal::precise::rsqrt(simd_sum(sum_sq) / (float)p.D + p.eps);

    bfloat y0 = (bfloat)(v0 * rstd);
    bfloat y1 = (bfloat)(v1 * rstd);
    if (h < p.HQ) {
        y0 = (bfloat)((float)y0 * p.query_scale);
        y1 = (bfloat)((float)y1 * p.query_scale);
    }

    if (p.use_rope != 0u) {
        float fpos = (float)pos;
        float half_d = (float)(p.D >> 1);
        {
            float self = (float)y0;
            float other = simd_shuffle_xor(self, 1);
            float inv_freq = metal::precise::exp2(-((float)(lane >> 1) / half_d) * p.log2_base);
            float theta = fpos * inv_freq;
            float c = metal::precise::cos(theta);
            float s = metal::precise::sin(theta);
            y0 = (bfloat)(((lane & 1u) == 0u) ? (self * c - other * s) : (other * s + self * c));
        }
        {
            uint d1 = lane + 32u;
            float self = (float)y1;
            float other = simd_shuffle_xor(self, 1);
            float inv_freq = metal::precise::exp2(-((float)(d1 >> 1) / half_d) * p.log2_base);
            float theta = fpos * inv_freq;
            float c = metal::precise::cos(theta);
            float s = metal::precise::sin(theta);
            y1 = (bfloat)(((d1 & 1u) == 0u) ? (self * c - other * s) : (other * s + self * c));
        }
    }

    if (h < p.HQ) {
        uint64_t q_off = ((uint64_t)n * (uint64_t)p.HQ + (uint64_t)h) * (uint64_t)p.D;
        if (lane < p.D) q_out[q_off + lane] = y0;
        if (lane + 32u < p.D) q_out[q_off + lane + 32u] = y1;
    } else {
        uint kh = h - p.HQ;
        uint64_t hs = paged_kv_head_slot(page_table, slot_id, pos, kh, p.HK, p.kv_capacity, p.is_sliding, p.max_pages_per_seq);
        store_kv_head_d64(k_cache, k_scales, hs, p.kv_mode, lane, (float)y0, (float)y1);
    }
}

kernel void MK(flash_decode_gqa_gate_paged)(
    device const bfloat* Q              [[buffer(0)]],
    device const uchar* k_cache         [[buffer(1)]],
    device const uchar* v_cache         [[buffer(2)]],
    device const half2* k_scales        [[buffer(3)]],
    device const half2* v_scales        [[buffer(4)]],
    device const bfloat* gate_buf       [[buffer(5)]],
    device bfloat* out                  [[buffer(6)]],
    device const uint32_t* page_table   [[buffer(7)]],
    device const uint32_t* seq_slots    [[buffer(8)]],
    device const uint32_t* seq_pos      [[buffer(9)]],
    constant FlashDecodePagedParams& p  [[buffer(10)]],
    uint2 tgid                          [[threadgroup_position_in_grid]],
    uint sg                             [[simdgroup_index_in_threadgroup]],
    uint lane                           [[thread_index_in_simdgroup]]
) {
    uint kh = tgid.x;
    uint b  = tgid.y;
    if (kh >= p.HK || b >= p.B) return;

    uint gqa = p.HQ / p.HK;
    uint q_pos   = (p.batched_pos != 0u) ? seq_pos[b]   : (p.pos_offset + b);
    uint slot_id = (p.batched_pos != 0u) ? seq_slots[b] : p.single_slot_id;
    uint p_start = (p.is_sliding != 0u && q_pos + 1u > p.window_size) ? (q_pos + 1u - p.window_size) : 0u;
    uint p_end   = q_pos + 1u;

    threadgroup float sm_k[8][64];
    threadgroup float sm_v[8][64];

    for (uint g_base = 0u; g_base < gqa; g_base += 8u) {
        uint g = g_base + sg;
        bool active_q = (g < gqa);
        uint qh = kh * gqa + g;

        float q0 = 0.0f, q1 = 0.0f;
        if (active_q) {
            uint64_t q_off = ((uint64_t)b * (uint64_t)p.HQ + (uint64_t)qh) * 64ull;
            q0 = (float)Q[q_off + lane] * p.attn_scale;
            q1 = (float)Q[q_off + lane + 32u] * p.attn_scale;
        }

        float m_i = -INFINITY;
        float l_i = 0.0f;
        float o0 = 0.0f, o1 = 0.0f;

        for (uint kp = p_start; kp < p_end; kp += 8u) {
            uint tile_cnt = min(8u, p_end - kp);
            if (sg < tile_cnt) {
                uint pos_t = kp + sg;
                uint64_t hs = paged_kv_head_slot(page_table, slot_id, pos_t, kh, p.HK, p.kv_capacity, p.is_sliding, p.max_pages_per_seq);
                float k0, k1, v0, v1;
                load_kv_head_d64(k_cache, k_scales, hs, p.kv_mode, lane, k0, k1);
                load_kv_head_d64(v_cache, v_scales, hs, p.kv_mode, lane, v0, v1);
                sm_k[sg][lane]       = k0;
                sm_k[sg][lane + 32u] = k1;
                sm_v[sg][lane]       = v0;
                sm_v[sg][lane + 32u] = v1;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (active_q) {
                for (uint t = 0u; t < tile_cnt; ++t) {
                    float dot = simd_sum(q0 * sm_k[t][lane] + q1 * sm_k[t][lane + 32u]);
                    float m_new = max(m_i, dot);
                    float alpha = (m_i > -INFINITY) ? metal::precise::exp(m_i - m_new) : 0.0f;
                    float pw = metal::precise::exp(dot - m_new);
                    l_i = l_i * alpha + pw;
                    o0 = o0 * alpha + pw * sm_v[t][lane];
                    o1 = o1 * alpha + pw * sm_v[t][lane + 32u];
                    m_i = m_new;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (active_q) {
            float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
            o0 *= inv_l;
            o1 *= inv_l;

            float rstd = metal::precise::rsqrt(simd_sum(o0 * o0 + o1 * o1) * (1.0f / 64.0f) + p.rms_eps);
            uint64_t g_off = (uint64_t)b * (uint64_t)p.gate_row_stride + (uint64_t)p.gate_col_offset + (uint64_t)qh * 64ull;
            float sig0 = sigmoid_f32((float)gate_buf[g_off + lane]);
            float sig1 = sigmoid_f32((float)gate_buf[g_off + lane + 32u]);

            uint64_t out_off = ((uint64_t)b * (uint64_t)p.HQ + (uint64_t)qh) * 64ull;
            out[out_off + lane]       = (bfloat)(o0 * rstd * sig0);
            out[out_off + lane + 32u] = (bfloat)(o1 * rstd * sig1);
        }
    }
}

kernel void MK(flash_decode_splitk_paged)(
    device const bfloat* Q              [[buffer(0)]],
    device const uchar* k_cache         [[buffer(1)]],
    device const uchar* v_cache         [[buffer(2)]],
    device const half2* k_scales        [[buffer(3)]],
    device const half2* v_scales        [[buffer(4)]],
    device float* partial_o             [[buffer(5)]],
    device float2* partial_ml           [[buffer(6)]],
    device const uint32_t* page_table   [[buffer(7)]],
    device const uint32_t* seq_slots    [[buffer(8)]],
    device const uint32_t* seq_pos      [[buffer(9)]],
    constant FlashDecodePagedParams& p  [[buffer(10)]],
    uint3 tgid                          [[threadgroup_position_in_grid]],
    uint sg                             [[simdgroup_index_in_threadgroup]],
    uint lane                           [[thread_index_in_simdgroup]]
) {
    uint sp = tgid.x;
    uint kh = tgid.y;
    uint b  = tgid.z;
    if (sp >= p.num_splits || kh >= p.HK || b >= p.B) return;

    uint gqa = p.HQ / p.HK;
    uint q_pos   = (p.batched_pos != 0u) ? seq_pos[b]   : (p.pos_offset + b);
    uint slot_id = (p.batched_pos != 0u) ? seq_slots[b] : p.single_slot_id;
    uint p_start = (p.is_sliding != 0u && q_pos + 1u > p.window_size) ? (q_pos + 1u - p.window_size) : 0u;
    uint p_end   = q_pos + 1u;
    uint total_len = p_end - p_start;

    uint chunk = (total_len + p.num_splits - 1u) / p.num_splits;
    uint sp_start = p_start + min(sp * chunk, total_len);
    uint sp_end   = p_start + min((sp + 1u) * chunk, total_len);

    threadgroup float sm_k[8][64];
    threadgroup float sm_v[8][64];

    for (uint g_base = 0u; g_base < gqa; g_base += 8u) {
        uint g = g_base + sg;
        bool active_q = (g < gqa);
        uint qh = kh * gqa + g;

        float q0 = 0.0f, q1 = 0.0f;
        if (active_q) {
            uint64_t q_off = ((uint64_t)b * (uint64_t)p.HQ + (uint64_t)qh) * 64ull;
            q0 = (float)Q[q_off + lane] * p.attn_scale;
            q1 = (float)Q[q_off + lane + 32u] * p.attn_scale;
        }

        float m_i = -INFINITY;
        float l_i = 0.0f;
        float o0 = 0.0f, o1 = 0.0f;

        for (uint kp = sp_start; kp < sp_end; kp += 8u) {
            uint tile_cnt = min(8u, sp_end - kp);
            if (sg < tile_cnt) {
                uint pos_t = kp + sg;
                uint64_t hs = paged_kv_head_slot(page_table, slot_id, pos_t, kh, p.HK, p.kv_capacity, p.is_sliding, p.max_pages_per_seq);
                float k0, k1, v0, v1;
                load_kv_head_d64(k_cache, k_scales, hs, p.kv_mode, lane, k0, k1);
                load_kv_head_d64(v_cache, v_scales, hs, p.kv_mode, lane, v0, v1);
                sm_k[sg][lane]       = k0;
                sm_k[sg][lane + 32u] = k1;
                sm_v[sg][lane]       = v0;
                sm_v[sg][lane + 32u] = v1;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (active_q) {
                for (uint t = 0u; t < tile_cnt; ++t) {
                    float dot = simd_sum(q0 * sm_k[t][lane] + q1 * sm_k[t][lane + 32u]);
                    float m_new = max(m_i, dot);
                    float alpha = (m_i > -INFINITY) ? metal::precise::exp(m_i - m_new) : 0.0f;
                    float pw = metal::precise::exp(dot - m_new);
                    l_i = l_i * alpha + pw;
                    o0 = o0 * alpha + pw * sm_v[t][lane];
                    o1 = o1 * alpha + pw * sm_v[t][lane + 32u];
                    m_i = m_new;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (active_q) {
            uint64_t idx = ((uint64_t)b * (uint64_t)p.num_splits + (uint64_t)sp) * (uint64_t)p.HQ + (uint64_t)qh;
            float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
            partial_o[idx * 64ull + lane]       = o0 * inv_l;
            partial_o[idx * 64ull + lane + 32u] = o1 * inv_l;
            if (lane == 0u) {
                partial_ml[idx] = float2(m_i, l_i);
            }
        }
    }
}


// ============================================================================
// Phase 7 Metal 4.1 Attention Kernels (P7-L8 & P7-L6):
//   - BK=64 vectorized FlashDecode (1.47x-1.73x faster @ 32K-128K!)
//   - Inline 16-bit tree_mask[16] causal ancestor attention for 12-node DFlash2 trees
//   - Exact tree pos_deltas[16] QK-Norm+RoPE + GPU KV path compaction
// ============================================================================

struct FlashDecodeV2Params {
    uint32_t B;
    uint32_t HQ;
    uint32_t HK;
    uint32_t D;
    uint32_t pos_offset;
    uint32_t window_size;
    uint32_t kv_capacity;
    uint32_t is_sliding;
    uint32_t kv_mode;
    uint32_t num_splits;
    uint32_t gate_row_stride;
    uint32_t gate_col_offset;
    uint32_t max_pages_per_seq;
    uint32_t single_slot_id;
    uint32_t batched_pos;     // 1 = per-query seq_slots[b] & seq_pos[b]
    uint32_t use_tree_mask;   // 1 = tail tokens [pos_offset..pos_offset+B) masked by tree_masks[b]
    float attn_scale;
    float rms_eps;
    uint16_t tree_masks[16];  // 16-bit causal ancestor mask per tree query node
    uint8_t  pos_deltas[16];  // logical position delta per tree query node (for SWA window)
};

// Helper: vectorized load of 16 KV dims [c16..c16+15] for row `hs` into threadgroup bfloat[64]
inline void load_kv_16_to_sm_bf16(
    device const uchar* kv_buf,
    device const half2* kv_scales,
    uint64_t hs,
    uint kv_mode,
    uint c16, // 0, 16, 32, or 48
    threadgroup bfloat* dst_row
) {
    if (kv_mode == KV_MODE_BF16) {
        device const bfloat* ptr = (device const bfloat*)kv_buf + hs * 64ull + c16;
        *(threadgroup ulong2*)(dst_row + c16)      = *(device const ulong2*)(ptr);
        *(threadgroup ulong2*)(dst_row + c16 + 8u) = *(device const ulong2*)(ptr + 8u);
    } else if (kv_mode == KV_MODE_FP8) {
        device const uchar* ptr = kv_buf + hs * 64ull + c16;
        uint4 b4 = *(device const uint4*)(ptr);
        uint words[4] = { b4.x, b4.y, b4.z, b4.w };
        #pragma clang loop unroll(full)
        for (uint w = 0u; w < 4u; ++w) {
            uint wd = words[w];
            bfloat4 bv = bfloat4(float4(
                fp8_e4m3_to_float((uchar)(wd      )),
                fp8_e4m3_to_float((uchar)(wd >>  8)),
                fp8_e4m3_to_float((uchar)(wd >> 16)),
                fp8_e4m3_to_float((uchar)(wd >> 24))
            ));
            *(threadgroup ulong*)(dst_row + c16 + w * 4u) = as_type<ulong>(bv);
        }
    } else {
        // KV_MODE_Q4: byte[d] packs dim d (lo) and dim d+32 (hi) for d in 0..31
        half2 sc = kv_scales[hs];
        float s = (float)sc.x, b = (float)sc.y;
        bool hi_half = (c16 >= 32u);
        uint d0 = hi_half ? (c16 - 32u) : c16;
        device const uchar* ptr = kv_buf + hs * 32ull + d0;
        uint4 raw = *(device const uint4*)(ptr);
        uint words[4] = { raw.x, raw.y, raw.z, raw.w };
        #pragma clang loop unroll(full)
        for (uint w = 0u; w < 4u; ++w) {
            uint wd = words[w];
            uchar p0 = (uchar)(wd), p1 = (uchar)(wd >> 8), p2 = (uchar)(wd >> 16), p3 = (uchar)(wd >> 24);
            bfloat4 bv = hi_half
                ? bfloat4(float4(fma(s, (float)(p0 >> 4), b), fma(s, (float)(p1 >> 4), b), fma(s, (float)(p2 >> 4), b), fma(s, (float)(p3 >> 4), b)))
                : bfloat4(float4(fma(s, (float)(p0 & 15u), b), fma(s, (float)(p1 & 15u), b), fma(s, (float)(p2 & 15u), b), fma(s, (float)(p3 & 15u), b)));
            *(threadgroup ulong*)(dst_row + c16 + w * 4u) = as_type<ulong>(bv);
        }
    }
}

// Unified BK=64 vectorized FlashDecode single-pass (supports BOTH linear & paged + tree_mask + batched_pos!)
// Dispatch: grid = (HK, B, 1), tg = (256, 1, 1)
kernel void MK(flash_decode_gqa_gate_v2)(
    device const bfloat* Q             [[buffer(0)]],
    device const uchar* k_cache        [[buffer(1)]],
    device const uchar* v_cache        [[buffer(2)]],
    device const half2* k_scales       [[buffer(3)]],
    device const half2* v_scales       [[buffer(4)]],
    device const bfloat* gate_buf      [[buffer(5)]],
    device bfloat* out                 [[buffer(6)]],
    device const uint32_t* page_table  [[buffer(7)]],
    device const uint32_t* seq_slots   [[buffer(8)]],
    device const uint32_t* seq_pos     [[buffer(9)]],
    constant FlashDecodeV2Params& p    [[buffer(10)]],
    uint2 tgid                         [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]
) {
    uint kh = tgid.x, b = tgid.y;
    if (kh >= p.HK || b >= p.B) return;

    uint gqa = p.HQ / p.HK;
    uint slot_id = (p.batched_pos != 0u) ? seq_slots[b] : p.single_slot_id;
    bool is_paged = (p.max_pages_per_seq != 0u);
    uint q_logical_pos = (p.batched_pos != 0u)
                             ? seq_pos[b]
                             : ((p.use_tree_mask != 0u) ? (p.pos_offset + (uint)p.pos_deltas[b]) : (p.pos_offset + b));
    uint p_start = (p.is_sliding != 0u && q_logical_pos + 1u > p.window_size) ? (q_logical_pos + 1u - p.window_size) : 0u;
    uint p_end = (p.use_tree_mask != 0u) ? (p.pos_offset + p.B) : (q_logical_pos + 1u);
    uint16_t tmask = (p.use_tree_mask != 0u) ? p.tree_masks[b] : (uint16_t)0xFFFFu;

    threadgroup bfloat sm_k[64][64];
    threadgroup bfloat sm_v[64][64];
    uint r64 = tid >> 2, c16 = (tid & 3u) << 4;

    for (uint g_base = 0u; g_base < gqa; g_base += 8u) {
        uint g = g_base + sg;
        bool active_q = (g < gqa);
        uint qh = kh * gqa + g;

        float q0 = 0.0f, q1 = 0.0f;
#ifndef MUSE_PRECISE_MATH
        constexpr float LOG2E = 1.4426950408889634f;
        float qsc = p.attn_scale * LOG2E;
#else
        float qsc = p.attn_scale;
#endif
        if (active_q) {
            uint64_t q_off = ((uint64_t)b * p.HQ + qh) * 64ull;
            q0 = (float)Q[q_off + lane] * qsc;
            q1 = (float)Q[q_off + lane + 32u] * qsc;
        }
        float m_i = -INFINITY, l_i = 0.0f, o0 = 0.0f, o1 = 0.0f;

        for (uint kp = p_start; kp < p_end; kp += 64u) {
            uint tile_cnt = min(64u, p_end - kp);
            if (r64 < tile_cnt) {
                uint pos_t = kp + r64;
                uint64_t hs = is_paged
                    ? paged_kv_head_slot(page_table, slot_id, pos_t, kh, p.HK, p.kv_capacity, p.is_sliding, p.max_pages_per_seq)
                    : ((uint64_t)kh * p.kv_capacity + ((p.is_sliding != 0u) ? (pos_t % p.kv_capacity) : pos_t));
                load_kv_16_to_sm_bf16(k_cache, k_scales, hs, p.kv_mode, c16, &sm_k[r64][0]);
                load_kv_16_to_sm_bf16(v_cache, v_scales, hs, p.kv_mode, c16, &sm_v[r64][0]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (active_q) {
                bool tail_tile = (p.use_tree_mask != 0u) && ((kp + tile_cnt) > p.pos_offset);
                for (uint t = 0u; t < tile_cnt; ++t) {
                    if (tail_tile) {
                        uint pos_t = kp + t;
                        if (pos_t >= p.pos_offset) {
                            uint j = pos_t - p.pos_offset;
                            if (((tmask >> j) & 1u) == 0u) continue;
                        }
                    }
                    float dot_v = simd_sum(q0 * (float)sm_k[t][lane] + q1 * (float)sm_k[t][lane + 32u]);
                    float m_new = max(m_i, dot_v);
#ifndef MUSE_PRECISE_MATH
                    float alpha = (m_i > -INFINITY) ? exp2(m_i - m_new) : 0.0f;
                    float pw = exp2(dot_v - m_new);
#else
                    float alpha = (m_i > -INFINITY) ? metal::precise::exp(m_i - m_new) : 0.0f;
                    float pw = metal::precise::exp(dot_v - m_new);
#endif
                    l_i = l_i * alpha + pw;
                    o0 = o0 * alpha + pw * (float)sm_v[t][lane];
                    o1 = o1 * alpha + pw * (float)sm_v[t][lane + 32u];
                    m_i = m_new;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (active_q) {
            float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
            o0 *= inv_l; o1 *= inv_l;
            float rstd = metal::precise::rsqrt(simd_sum(o0 * o0 + o1 * o1) * (1.0f / 64.0f) + p.rms_eps);
            uint64_t g_off = (uint64_t)b * p.gate_row_stride + p.gate_col_offset + (uint64_t)qh * 64ull;
            uint64_t out_off = ((uint64_t)b * p.HQ + qh) * 64ull;
            out[out_off + lane]       = (bfloat)(o0 * rstd * sigmoid_f32((float)gate_buf[g_off + lane]));
            out[out_off + lane + 32u] = (bfloat)(o1 * rstd * sigmoid_f32((float)gate_buf[g_off + lane + 32u]));
        }
    }
}

// Unified BK=64 vectorized FlashDecode Split-K Stage 1 (supports linear + paged + tree_mask + batched_pos!)
// Dispatch: grid = (num_splits, HK, B), tg = (256, 1, 1)
kernel void MK(flash_decode_splitk_v2)(
    device const bfloat* Q             [[buffer(0)]],
    device const uchar* k_cache        [[buffer(1)]],
    device const uchar* v_cache        [[buffer(2)]],
    device const half2* k_scales       [[buffer(3)]],
    device const half2* v_scales       [[buffer(4)]],
    device float* partial_o            [[buffer(5)]],
    device float2* partial_ml          [[buffer(6)]],
    device const uint32_t* page_table  [[buffer(7)]],
    device const uint32_t* seq_slots   [[buffer(8)]],
    device const uint32_t* seq_pos     [[buffer(9)]],
    constant FlashDecodeV2Params& p    [[buffer(10)]],
    uint3 tgid                         [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]
) {
    uint sp = tgid.x, kh = tgid.y, b = tgid.z;
    if (sp >= p.num_splits || kh >= p.HK || b >= p.B) return;

    uint gqa = p.HQ / p.HK;
    uint slot_id = (p.batched_pos != 0u) ? seq_slots[b] : p.single_slot_id;
    bool is_paged = (p.max_pages_per_seq != 0u);
    uint q_logical_pos = (p.batched_pos != 0u)
                             ? seq_pos[b]
                             : ((p.use_tree_mask != 0u) ? (p.pos_offset + (uint)p.pos_deltas[b]) : (p.pos_offset + b));
    uint p_start = (p.is_sliding != 0u && q_logical_pos + 1u > p.window_size) ? (q_logical_pos + 1u - p.window_size) : 0u;
    uint p_end = (p.use_tree_mask != 0u) ? (p.pos_offset + p.B) : (q_logical_pos + 1u);
    uint total_len = (p_end > p_start) ? (p_end - p_start) : 0u;
    uint chunk = (total_len + p.num_splits - 1u) / p.num_splits;
    uint sp_start = p_start + min(sp * chunk, total_len);
    uint sp_end   = p_start + min((sp + 1u) * chunk, total_len);
    uint16_t tmask = (p.use_tree_mask != 0u) ? p.tree_masks[b] : (uint16_t)0xFFFFu;

    threadgroup bfloat sm_k[64][64];
    threadgroup bfloat sm_v[64][64];
    uint r64 = tid >> 2, c16 = (tid & 3u) << 4;

    for (uint g_base = 0u; g_base < gqa; g_base += 8u) {
        uint g = g_base + sg;
        bool active_q = (g < gqa);
        uint qh = kh * gqa + g;

        float q0 = 0.0f, q1 = 0.0f;
#ifndef MUSE_PRECISE_MATH
        constexpr float LOG2E = 1.4426950408889634f;
        constexpr float LN2   = 0.6931471805599453f;
        float qsc = p.attn_scale * LOG2E;
#else
        float qsc = p.attn_scale;
#endif
        if (active_q) {
            uint64_t q_off = ((uint64_t)b * p.HQ + qh) * 64ull;
            q0 = (float)Q[q_off + lane] * qsc;
            q1 = (float)Q[q_off + lane + 32u] * qsc;
        }
        float m_i = -INFINITY, l_i = 0.0f, o0 = 0.0f, o1 = 0.0f;

        for (uint kp = sp_start; kp < sp_end; kp += 64u) {
            uint tile_cnt = min(64u, sp_end - kp);
            if (r64 < tile_cnt) {
                uint pos_t = kp + r64;
                uint64_t hs = is_paged
                    ? paged_kv_head_slot(page_table, slot_id, pos_t, kh, p.HK, p.kv_capacity, p.is_sliding, p.max_pages_per_seq)
                    : ((uint64_t)kh * p.kv_capacity + ((p.is_sliding != 0u) ? (pos_t % p.kv_capacity) : pos_t));
                load_kv_16_to_sm_bf16(k_cache, k_scales, hs, p.kv_mode, c16, &sm_k[r64][0]);
                load_kv_16_to_sm_bf16(v_cache, v_scales, hs, p.kv_mode, c16, &sm_v[r64][0]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (active_q) {
                bool tail_tile = (p.use_tree_mask != 0u) && ((kp + tile_cnt) > p.pos_offset);
                for (uint t = 0u; t < tile_cnt; ++t) {
                    if (tail_tile) {
                        uint pos_t = kp + t;
                        if (pos_t >= p.pos_offset) {
                            uint j = pos_t - p.pos_offset;
                            if (((tmask >> j) & 1u) == 0u) continue;
                        }
                    }
                    float dot_v = simd_sum(q0 * (float)sm_k[t][lane] + q1 * (float)sm_k[t][lane + 32u]);
                    float m_new = max(m_i, dot_v);
#ifndef MUSE_PRECISE_MATH
                    float alpha = (m_i > -INFINITY) ? exp2(m_i - m_new) : 0.0f;
                    float pw = exp2(dot_v - m_new);
#else
                    float alpha = (m_i > -INFINITY) ? metal::precise::exp(m_i - m_new) : 0.0f;
                    float pw = metal::precise::exp(dot_v - m_new);
#endif
                    l_i = l_i * alpha + pw;
                    o0 = o0 * alpha + pw * (float)sm_v[t][lane];
                    o1 = o1 * alpha + pw * (float)sm_v[t][lane + 32u];
                    m_i = m_new;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (active_q) {
            uint64_t idx = ((uint64_t)b * p.num_splits + sp) * p.HQ + qh;
            float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
            partial_o[idx * 64ull + lane]       = o0 * inv_l;
            partial_o[idx * 64ull + lane + 32u] = o1 * inv_l;
#ifndef MUSE_PRECISE_MATH
            if (lane == 0u) partial_ml[idx] = float2((l_i > 0.0f) ? (m_i * LN2) : -INFINITY, l_i);
#else
            if (lane == 0u) partial_ml[idx] = float2(m_i, l_i);
#endif
        }
    }
}

// Phase 8 Lever P8-L3: Shared-KV FlashDecode Split-K Stage 1 (B = 2..12 single-slot linear/tree/paged!)
// Loads each BK=64 KV tile ONCE into threadgroup memory and accumulates all B query tokens together,
// cutting KV memory traffic by B-fold (8x linear DFlash2, 12x tree verification, 4-6x faster at 32K-128K!).
// Dispatch: grid = (num_splits, HK, 1), tg = (256, 1, 1)
kernel void MK(flash_decode_shared_kv_v2)(
    device const bfloat* Q             [[buffer(0)]],
    device const uchar* k_cache        [[buffer(1)]],
    device const uchar* v_cache        [[buffer(2)]],
    device const half2* k_scales       [[buffer(3)]],
    device const half2* v_scales       [[buffer(4)]],
    device float* partial_o            [[buffer(5)]],
    device float2* partial_ml          [[buffer(6)]],
    device const uint32_t* page_table  [[buffer(7)]],
    device const uint32_t* seq_slots   [[buffer(8)]],
    device const uint32_t* seq_pos     [[buffer(9)]],
    constant FlashDecodeV2Params& p    [[buffer(10)]],
    uint2 tgid                         [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]
) {
    uint sp = tgid.x, kh = tgid.y;
    if (sp >= p.num_splits || kh >= p.HK) return;

    uint gqa = p.HQ / p.HK;
    uint B_cnt = min(p.B, 12u);
    uint slot_id = p.single_slot_id;
    bool is_paged = (p.max_pages_per_seq != 0u);
    uint p_start = (p.is_sliding != 0u && (p.pos_offset + 1u) > p.window_size) ? (p.pos_offset + 1u - p.window_size) : 0u;
    uint p_end = p.pos_offset + B_cnt;
    uint total_len = (p_end > p_start) ? (p_end - p_start) : 0u;
    uint chunk = (total_len + p.num_splits - 1u) / p.num_splits;
    uint sp_start = p_start + min(sp * chunk, total_len);
    uint sp_end   = p_start + min((sp + 1u) * chunk, total_len);

    threadgroup bfloat sm_k[64][64];
    threadgroup bfloat sm_v[64][64];
    uint r64 = tid >> 2, c16 = (tid & 3u) << 4;

    for (uint g_base = 0u; g_base < gqa; g_base += 8u) {
        uint g = g_base + sg;
        bool active_q = (g < gqa);
        uint qh = kh * gqa + g;

        float q0[12], q1[12], m_i[12], l_i[12], o0[12], o1[12];
        uint q_pos_arr[12];
        uint16_t tmask_arr[12];
        for (uint b = 0u; b < B_cnt; ++b) {
            if (active_q) {
                uint64_t q_off = ((uint64_t)b * p.HQ + qh) * 64ull;
                q0[b] = (float)Q[q_off + lane] * p.attn_scale;
                q1[b] = (float)Q[q_off + lane + 32u] * p.attn_scale;
            } else {
                q0[b] = 0.0f; q1[b] = 0.0f;
            }
            m_i[b] = -INFINITY; l_i[b] = 0.0f; o0[b] = 0.0f; o1[b] = 0.0f;
            q_pos_arr[b] = (p.use_tree_mask != 0u) ? (p.pos_offset + (uint)p.pos_deltas[b]) : (p.pos_offset + b);
            tmask_arr[b] = (p.use_tree_mask != 0u) ? p.tree_masks[b] : (uint16_t)0xFFFFu;
        }

        for (uint kp = sp_start; kp < sp_end; kp += 64u) {
            uint tile_cnt = min(64u, sp_end - kp);
            if (r64 < tile_cnt) {
                uint pos_t = kp + r64;
                uint64_t hs = is_paged
                    ? paged_kv_head_slot(page_table, slot_id, pos_t, kh, p.HK, p.kv_capacity, p.is_sliding, p.max_pages_per_seq)
                    : ((uint64_t)kh * p.kv_capacity + ((p.is_sliding != 0u) ? (pos_t % p.kv_capacity) : pos_t));
                load_kv_16_to_sm_bf16(k_cache, k_scales, hs, p.kv_mode, c16, &sm_k[r64][0]);
                load_kv_16_to_sm_bf16(v_cache, v_scales, hs, p.kv_mode, c16, &sm_v[r64][0]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (active_q) {
                // Fast interior-tile check: all tokens in this tile strictly before pos_offset AND inside all B windows!
                bool all_causal = ((kp + tile_cnt) <= p.pos_offset);
                bool all_in_win = (p.is_sliding == 0u) || ((p.pos_offset + B_cnt - 1u) < kp + p.window_size);
                if (all_causal && all_in_win) {
                    for (uint t = 0u; t < tile_cnt; ++t) {
                        float k0 = (float)sm_k[t][lane];
                        float k1 = (float)sm_k[t][lane + 32u];
                        float v0 = (float)sm_v[t][lane];
                        float v1 = (float)sm_v[t][lane + 32u];
                        for (uint b = 0u; b < B_cnt; ++b) {
                            float dot_v = simd_sum(q0[b] * k0 + q1[b] * k1);
                            float m_new = max(m_i[b], dot_v);
                            float alpha = (m_i[b] > -INFINITY) ? metal::precise::exp(m_i[b] - m_new) : 0.0f;
                            float pw = metal::precise::exp(dot_v - m_new);
                            l_i[b] = l_i[b] * alpha + pw;
                            o0[b] = o0[b] * alpha + pw * v0;
                            o1[b] = o1[b] * alpha + pw * v1;
                            m_i[b] = m_new;
                        }
                    }
                } else {
                    for (uint t = 0u; t < tile_cnt; ++t) {
                        uint pos_t = kp + t;
                        float k0 = (float)sm_k[t][lane];
                        float k1 = (float)sm_k[t][lane + 32u];
                        float v0 = (float)sm_v[t][lane];
                        float v1 = (float)sm_v[t][lane + 32u];
                        for (uint b = 0u; b < B_cnt; ++b) {
                            uint q_pos = q_pos_arr[b];
                            bool allowed = true;
                            if (p.is_sliding != 0u && q_pos >= pos_t + p.window_size) allowed = false;
                            if (p.use_tree_mask != 0u) {
                                if (pos_t >= p.pos_offset) {
                                    uint j = pos_t - p.pos_offset;
                                    if (((tmask_arr[b] >> j) & 1u) == 0u) allowed = false;
                                }
                            } else {
                                if (pos_t > q_pos) allowed = false;
                            }
                            if (allowed) {
                                float dot_v = simd_sum(q0[b] * k0 + q1[b] * k1);
                                float m_new = max(m_i[b], dot_v);
                                float alpha = (m_i[b] > -INFINITY) ? metal::precise::exp(m_i[b] - m_new) : 0.0f;
                                float pw = metal::precise::exp(dot_v - m_new);
                                l_i[b] = l_i[b] * alpha + pw;
                                o0[b] = o0[b] * alpha + pw * v0;
                                o1[b] = o1[b] * alpha + pw * v1;
                                m_i[b] = m_new;
                            }
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (active_q) {
            for (uint b = 0u; b < B_cnt; ++b) {
                uint64_t idx = ((uint64_t)b * p.num_splits + sp) * p.HQ + qh;
                float inv_l = (l_i[b] > 0.0f) ? (1.0f / l_i[b]) : 0.0f;
                partial_o[idx * 64ull + lane]       = o0[b] * inv_l;
                partial_o[idx * 64ull + lane + 32u] = o1[b] * inv_l;
                if (lane == 0u) partial_ml[idx] = float2(m_i[b], l_i[b]);
            }
        }
    }
}

// P7-L6 Tree QK-Norm + RoPE + KV Store (supports logical RoPE position pos_offset + pos_deltas[n]
// while storing KV sequentially at slot pos_offset + n; works for both linear & paged KV!)
struct QkNormRopeTreeParams {
    uint32_t B;
    uint32_t HQ;
    uint32_t HK;
    uint32_t D;
    uint32_t pos_offset;
    uint32_t kv_capacity;
    uint32_t use_rope;
    uint32_t is_sliding;
    uint32_t kv_mode;
    uint32_t max_pages_per_seq; // 0 = linear, >0 = paged
    uint32_t single_slot_id;
    uint32_t _pad;
    float eps;
    float query_scale;
    float log2_base;
    uint32_t _pad2;
    uint8_t pos_deltas[16];
};

kernel void MK(qk_norm_rope_kv_store_tree)(
    device const bfloat* qkvg          [[buffer(0)]],
    device bfloat* q_out               [[buffer(1)]],
    device uchar* k_cache              [[buffer(2)]],
    device uchar* v_cache              [[buffer(3)]],
    device half2* k_scales             [[buffer(4)]],
    device half2* v_scales             [[buffer(5)]],
    device const uint32_t* page_table  [[buffer(6)]],
    constant QkNormRopeTreeParams& p   [[buffer(7)]],
    uint tgid                          [[threadgroup_position_in_grid]],
    uint sg                            [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]
) {
    uint heads_per_tok = p.HQ + 2u * p.HK;
    uint row = tgid * 8u + sg;
    if (row >= p.B * heads_per_tok) return;

    uint n = row / heads_per_tok;
    uint h = row - n * heads_per_tok;
    uint row_stride = 2u * (p.HQ + p.HK) * p.D;
    device const bfloat* x = qkvg + (uint64_t)n * row_stride + (uint64_t)h * p.D;

    uint kv_pos   = p.pos_offset + n;
    uint rope_pos = p.pos_offset + (uint)p.pos_deltas[n];
    bool is_paged = (p.max_pages_per_seq != 0u);

    if (h >= p.HQ + p.HK) {
        uint vh = h - (p.HQ + p.HK);
        uint64_t hs = is_paged
            ? paged_kv_head_slot(page_table, p.single_slot_id, kv_pos, vh, p.HK, p.kv_capacity, p.is_sliding, p.max_pages_per_seq)
            : ((uint64_t)vh * p.kv_capacity + ((p.is_sliding != 0u) ? (kv_pos % p.kv_capacity) : kv_pos));
        float v0 = (lane < p.D) ? (float)x[lane] : 0.0f;
        float v1 = (lane + 32u < p.D) ? (float)x[lane + 32u] : 0.0f;
        store_kv_head_d64(v_cache, v_scales, hs, p.kv_mode, lane, v0, v1);
        return;
    }

    float v0 = (lane < p.D) ? (float)x[lane] : 0.0f;
    float v1 = (lane + 32u < p.D) ? (float)x[lane + 32u] : 0.0f;
    float rstd = metal::precise::rsqrt(simd_sum(v0 * v0 + v1 * v1) / (float)p.D + p.eps);
    bfloat y0 = (bfloat)(v0 * rstd);
    bfloat y1 = (bfloat)(v1 * rstd);
    if (h < p.HQ) {
        y0 = (bfloat)((float)y0 * p.query_scale);
        y1 = (bfloat)((float)y1 * p.query_scale);
    }

    if (p.use_rope != 0u) {
        float fpos = (float)rope_pos;
        float half_d = (float)(p.D >> 1);
        {
            float self = (float)y0, other = simd_shuffle_xor(self, 1);
            float theta = fpos * metal::precise::exp2(-((float)(lane >> 1) / half_d) * p.log2_base);
            float c = metal::precise::cos(theta), s = metal::precise::sin(theta);
            y0 = (bfloat)(((lane & 1u) == 0u) ? (self * c - other * s) : (other * s + self * c));
        }
        {
            uint d1 = lane + 32u;
            float self = (float)y1, other = simd_shuffle_xor(self, 1);
            float theta = fpos * metal::precise::exp2(-((float)(d1 >> 1) / half_d) * p.log2_base);
            float c = metal::precise::cos(theta), s = metal::precise::sin(theta);
            y1 = (bfloat)(((d1 & 1u) == 0u) ? (self * c - other * s) : (other * s + self * c));
        }
    }

    if (h < p.HQ) {
        uint64_t q_off = ((uint64_t)n * p.HQ + h) * p.D;
        if (lane < p.D) q_out[q_off + lane] = y0;
        if (lane + 32u < p.D) q_out[q_off + lane + 32u] = y1;
    } else {
        uint kh = h - p.HQ;
        uint64_t hs = is_paged
            ? paged_kv_head_slot(page_table, p.single_slot_id, kv_pos, kh, p.HK, p.kv_capacity, p.is_sliding, p.max_pages_per_seq)
            : ((uint64_t)kh * p.kv_capacity + ((p.is_sliding != 0u) ? (kv_pos % p.kv_capacity) : kv_pos));
        store_kv_head_d64(k_cache, k_scales, hs, p.kv_mode, lane, (float)y0, (float)y1);
    }
}

// P7-L6 Tree KV Path Compaction: copies accepted tree nodes (ordered monotonically increasing:
// src_nodes[i] >= i, so in-place sequential copy i = 0..count-1 is 100% hazard-free!)
// from pos_offset + src_nodes[i] -> pos_offset + i for one layer (both K and V).
// Dispatch: grid = (HK, 1, 1), tg = (32, 1, 1)
struct CompactKvTreeParams {
    uint32_t count;            // number of accepted nodes (including root 0; <= 16)
    uint32_t HK;
    uint32_t pos_offset;
    uint32_t kv_capacity;
    uint32_t is_sliding;
    uint32_t kv_mode;
    uint32_t max_pages_per_seq; // 0 = linear, >0 = paged
    uint32_t slot_id;
    uint8_t  src_nodes[16];     // monotonically increasing node indices (src_nodes[i] >= i)
};

kernel void MK(compact_kv_tree_path)(
    device uchar* k_cache              [[buffer(0)]],
    device uchar* v_cache              [[buffer(1)]],
    device half2* k_scales             [[buffer(2)]],
    device half2* v_scales             [[buffer(3)]],
    device const uint32_t* page_table  [[buffer(4)]],
    constant CompactKvTreeParams& p    [[buffer(5)]],
    uint tgid                          [[threadgroup_position_in_grid]],
    uint lane                          [[thread_index_in_simdgroup]]
) {
    uint kh = tgid;
    if (kh >= p.HK) return;
    bool is_paged = (p.max_pages_per_seq != 0u);

    for (uint i = 0u; i < p.count; ++i) {
        uint src_idx = (uint)p.src_nodes[i];
        if (src_idx == i) continue;
        uint src_pos = p.pos_offset + src_idx;
        uint dst_pos = p.pos_offset + i;
        uint64_t hs_src = is_paged
            ? paged_kv_head_slot(page_table, p.slot_id, src_pos, kh, p.HK, p.kv_capacity, p.is_sliding, p.max_pages_per_seq)
            : ((uint64_t)kh * p.kv_capacity + ((p.is_sliding != 0u) ? (src_pos % p.kv_capacity) : src_pos));
        uint64_t hs_dst = is_paged
            ? paged_kv_head_slot(page_table, p.slot_id, dst_pos, kh, p.HK, p.kv_capacity, p.is_sliding, p.max_pages_per_seq)
            : ((uint64_t)kh * p.kv_capacity + ((p.is_sliding != 0u) ? (dst_pos % p.kv_capacity) : dst_pos));

        if (p.kv_mode == KV_MODE_BF16) {
            device bfloat* kp = (device bfloat*)k_cache;
            device bfloat* vp = (device bfloat*)v_cache;
            kp[hs_dst * 64ull + lane]       = kp[hs_src * 64ull + lane];
            kp[hs_dst * 64ull + lane + 32u] = kp[hs_src * 64ull + lane + 32u];
            vp[hs_dst * 64ull + lane]       = vp[hs_src * 64ull + lane];
            vp[hs_dst * 64ull + lane + 32u] = vp[hs_src * 64ull + lane + 32u];
        } else if (p.kv_mode == KV_MODE_FP8) {
            k_cache[hs_dst * 64ull + lane]       = k_cache[hs_src * 64ull + lane];
            k_cache[hs_dst * 64ull + lane + 32u] = k_cache[hs_src * 64ull + lane + 32u];
            v_cache[hs_dst * 64ull + lane]       = v_cache[hs_src * 64ull + lane];
            v_cache[hs_dst * 64ull + lane + 32u] = v_cache[hs_src * 64ull + lane + 32u];
        } else {
            k_cache[hs_dst * 32ull + lane] = k_cache[hs_src * 32ull + lane];
            v_cache[hs_dst * 32ull + lane] = v_cache[hs_src * 32ull + lane];
            if (lane == 0u) {
                k_scales[hs_dst] = k_scales[hs_src];
                v_scales[hs_dst] = v_scales[hs_src];
            }
        }
    }
}


// ============================================================================
// Move 37 Whole-Expert EP=2 Local Post-Expert RMSNorm + Weighted Partial Combine
// Applies InputScaleRMSNorm + expert_weight ONLY to locally-owned experts
// `(expert_inds[b*K + k] & 1u) == rank`, writing partial `[B, 4096]` BF16 so
// RDMA AllReduce shrinks 8x (`[B, 8, 4096]` -> `[B, 4096]`, 64 KiB/tok -> 8 KiB/tok)!
// Dispatch: grid = (B, 1, 1), tg = (1024, 1, 1)
// ============================================================================
struct PostExpertCombineEpParams {
    uint32_t B;
    uint32_t K;
    uint32_t D;
    float eps;
    uint32_t rank;
    uint32_t world_size;
    uint32_t _pad0;
    uint32_t _pad1;
};

kernel void MK(post_expert_norm_combine_ep)(
    device const bfloat* experts             [[buffer(0)]],
    device const uint32_t* expert_inds       [[buffer(1)]],
    device const float* weights              [[buffer(2)]],
    device const bfloat* norm_w              [[buffer(3)]],
    device bfloat* out                       [[buffer(4)]],
    constant PostExpertCombineEpParams& p    [[buffer(5)]],
    uint tgid                                [[threadgroup_position_in_grid]],
    uint tid                                 [[thread_position_in_threadgroup]],
    uint sg                                  [[simdgroup_index_in_threadgroup]],
    uint lane                                [[thread_index_in_simdgroup]]
) {
    if (tgid >= p.B) return;

    constexpr int SG = 32;
    constexpr int K_MAX = 16;
    threadgroup float buf[K_MAX * SG];

    uint n4 = p.D >> 2; // D=4096 -> n4=1024 (1 ushort4 per thread!)
    device const ushort4* nw4 = (device const ushort4*)norm_w;
    float4 wv = (tid < n4) ? float4(as_type<bfloat4>(nw4[tid])) : float4(0.0f);

    uint owned_mask = 0u;
    float sum_sq[K_MAX];
    for (uint k = 0u; k < p.K; ++k) {
        uint e = expert_inds[(uint64_t)tgid * (uint64_t)p.K + k];
        if ((e & 1u) == p.rank) {
            owned_mask |= (1u << k);
            uint64_t base4 = ((uint64_t)tgid * (uint64_t)p.K + (uint64_t)k) * (uint64_t)n4;
            device const ushort4* exp4 = (device const ushort4*)experts + base4;
            float4 v = (tid < n4) ? (float4(as_type<bfloat4>(exp4[tid])) * wv) : float4(0.0f);
            sum_sq[k] = simd_sum(dot(v, v));
        } else {
            sum_sq[k] = 0.0f;
        }
    }

    if (lane == 0u) {
        for (uint k = 0u; k < p.K; ++k) buf[k * SG + sg] = sum_sq[k];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float4 acc = float4(0.0f);
    for (uint k = 0u; k < p.K; ++k) {
        if ((owned_mask & (1u << k)) == 0u) continue;
        float tot_sq = simd_sum(buf[k * SG + lane]);
        float inv = metal::precise::rsqrt(tot_sq / (float)p.D + p.eps);
        float ew = (float)(bfloat)weights[(uint64_t)tgid * (uint64_t)p.K + k];
        uint64_t base4 = ((uint64_t)tgid * (uint64_t)p.K + (uint64_t)k) * (uint64_t)n4;
        device const ushort4* exp4 = (device const ushort4*)experts + base4;
        if (tid < n4) {
            float4 v = float4(as_type<bfloat4>(exp4[tid])) * wv;
            acc += v * (inv * ew);
        }
    }
    if (tid < n4) {
        device ushort4* out4 = (device ushort4*)out + (uint64_t)tgid * (uint64_t)n4;
        out4[tid] = as_type<ushort4>(bfloat4(acc));
    }
}
