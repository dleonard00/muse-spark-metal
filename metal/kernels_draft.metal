#include "common.metal"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace mpp::tensor_ops;

// ============================================================================
// kernels_draft.metal — Metal 4.1 Speculative Drafting Kernels (L5-L6)
// Supports both Muse-Spark-Open-DFlash2 (Qwen3 + GroupedDynamicCausalConv +
// CandidateSelector) and Muse-Spark-Open-DSpark (Muse Spark 5L + VanillaMarkov)
// ============================================================================

struct TapCopyParams {
    uint32_t B;
    uint32_t D;
    uint32_t num_slots;
    uint32_t slot_idx;
};

struct DraftEmbedParams {
    uint32_t B;
    uint32_t D;
    uint32_t _p0;
    uint32_t _p1;
};

struct DraftConvParams {
    uint32_t B;
    uint32_t H;
    uint32_t block_size;
    uint32_t group_size;
    uint32_t num_groups;
    uint32_t side;      // 0 = prepare, 1 = finish
    uint32_t has_norm;  // finish_add_norm: 1 = also write RMSNorm(new_res, w)
    float eps;
};

struct DraftRmsAddParams {
    uint32_t B;
    uint32_t D;
    uint32_t has_res;   // 1 = new_res = res + x, 0 = new_res = x
    float eps;
};

struct DraftQkRopeParams {
    uint32_t B;
    uint32_t HQ;
    uint32_t HK;
    uint32_t D;           // 128 for DFlash2, 64 for DSpark
    uint32_t pos_offset;
    uint32_t kv_capacity;
    uint32_t mode;        // 0 = ctx K/V write to ring cache, 1 = block Q+K in-place
    float eps;
    float query_scale;    // 1.0 for DFlash2, QK_SCALE_FACTOR (5.4730065) for DSpark
    float log2_base;      // log2(500000.0)
    uint32_t _p0;
    uint32_t _p1;
};

struct DraftAttnParams {
    uint32_t B;           // draft block length (8 for DFlash2, 7 for DSpark)
    uint32_t HQ;          // 32 for DFlash2, 64 for DSpark (per rank)
    uint32_t HK;          // 4 for DFlash2, 8 for DSpark (per rank)
    uint32_t D;           // 128 for DFlash2, 64 for DSpark
    uint32_t ctx_len;     // number of verified target ctx tokens in draft KV cache
    uint32_t window_size; // 2048
    uint32_t kv_capacity; // ring buffer physical capacity
    uint32_t is_causal;   // 0 for DFlash2, 1 for DSpark
    float attn_scale;     // 1/sqrt(D)
    float rms_eps;        // 1e-5 (for DSpark o_gate fused norm)
    uint32_t _p0;
    uint32_t _p1;
};

struct DraftSwigluParams {
    uint32_t total_elems; // B * N_local
    uint32_t _p0;
    uint32_t _p1;
    uint32_t _p2;
};

struct DraftMarkovParams {
    uint32_t V_local;     // 101024
    uint32_t rank;        // 512
    float output_multiplier; // 0.17677669529663687 (applied after base_logits + markov_bias!)
    float softcap;        // 20.0 (<= 0 disables)
};

// ----------------------------------------------------------------------------
// 1. copy_f32_to_bf16_concat_slot:
// Zero-sync in-CB target hidden-state tap:
// h_f32 [B, D] FP32 -> tap_buf [B, num_slots, D] BF16 at slot `slot_idx`.
// Dispatch: grid = (ceil(B * (D/4) / 256), 1, 1), tg = (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void copy_f32_to_bf16_concat_slot(
    device const float4* h_f32    [[buffer(0)]],
    device ushort4* tap_buf       [[buffer(1)]],
    constant TapCopyParams& p     [[buffer(2)]],
    uint gid                      [[thread_position_in_grid]]
) {
    uint d4 = p.D >> 2;
    uint total = p.B * d4;
    if (gid >= total) return;
    uint b = gid / d4;
    uint c = gid - b * d4;
    uint64_t dst_idx = ((uint64_t)b * (uint64_t)p.num_slots + (uint64_t)p.slot_idx) * (uint64_t)d4 + (uint64_t)c;
    tap_buf[dst_idx] = as_type<ushort4>(bfloat4(h_f32[gid]));
}

// ----------------------------------------------------------------------------
// 2. draft_embed_raw_bf16:
// Raw embedding lookup without RMSNorm (exact DFlash2 target.embed_tokens(ids)).
// Dispatch: grid = (B, 1, 1), tg = (1024, 1, 1)
// ----------------------------------------------------------------------------
kernel void draft_embed_raw_bf16(
    device const uint32_t* token_ids [[buffer(0)]],
    device const ushort4* embed_tbl  [[buffer(1)]],
    device ushort4* out              [[buffer(2)]],
    constant DraftEmbedParams& p     [[buffer(3)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    if (tgid >= p.B) return;
    uint d4 = p.D >> 2;
    uint tok = token_ids[tgid];
    uint64_t src_base = (uint64_t)tok * (uint64_t)d4;
    uint64_t dst_base = (uint64_t)tgid * (uint64_t)d4;
    for (uint c = tid; c < d4; c += 1024u) {
        out[dst_base + c] = embed_tbl[src_base + c];
    }
}

// ----------------------------------------------------------------------------
// 2b. draft_embed_raw_f32_pre_norm:
// Exact DSpark raw embedding -> FP32 residual stream + Layer 0 pre_qkv_proj_norm(bf16).
// Dispatch: grid = (B, 1, 1), tg = (1024, 1, 1)
// ----------------------------------------------------------------------------
kernel void draft_embed_raw_f32_pre_norm(
    device const uint32_t* token_ids [[buffer(0)]],
    device const bfloat* embed_tbl   [[buffer(1)]],
    device const bfloat* norm_w      [[buffer(2)]],
    device float* stream_out         [[buffer(3)]],
    device bfloat* normed_out        [[buffer(4)]],
    constant DraftRmsAddParams& p    [[buffer(5)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    if (tgid >= p.B) return;
    constexpr int TG = 1024;
    constexpr int R_MAX = 16;
    threadgroup float buf[32];

    uint tok = token_ids[tgid];
    uint64_t src_base = (uint64_t)tok * (uint64_t)p.D;
    uint64_t dst_base = (uint64_t)tgid * (uint64_t)p.D;
    int r_cnt = (int)((p.D + TG - 1u) / TG);
    float v[R_MAX];
    float sum_sq = 0.0f;

    for (int i = 0; i < r_cnt; ++i) {
        uint d = tid + (uint)i * TG;
        float val = 0.0f;
        if (d < p.D) {
            val = (float)embed_tbl[src_base + d];
            stream_out[dst_base + d] = val;
        }
        v[i] = val;
        sum_sq += val * val;
    }

    float rstd = metal::precise::rsqrt(block_sum_once<TG>(sum_sq, buf, lane, sg) / (float)p.D + p.eps);
    for (int i = 0; i < r_cnt; ++i) {
        uint d = tid + (uint)i * TG;
        if (d < p.D) {
            normed_out[dst_base + d] = (bfloat)(v[i] * rstd * (float)norm_w[d]);
        }
    }
}

// ----------------------------------------------------------------------------
// 3a. draft_grouped_conv_prepare:
// Exact port of SGLang DFlashGroupedConv._grouped_conv(..., side=0).
// proj layout: [B, 2 (side), 2 (tap), num_groups] BF16
// base_kernel layout: [2 (side), 2 (tap), H] BF16
// Dispatch: grid = (B, 1, 1), tg = (1024, 1, 1)
// ----------------------------------------------------------------------------
kernel void draft_grouped_conv_prepare(
    device const bfloat* x           [[buffer(0)]],
    device const bfloat* proj        [[buffer(1)]],
    device const bfloat* base_kernel [[buffer(2)]],
    device bfloat* out               [[buffer(3)]],
    constant DraftConvParams& p      [[buffer(4)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    uint pos_in_blk = b % p.block_size;
    uint64_t x_cur_off = (uint64_t)b * (uint64_t)p.H;
    uint64_t x_prv_off = (pos_in_blk > 0u) ? ((uint64_t)(b - 1u) * (uint64_t)p.H) : 0ull;
    uint64_t p_tap0_off = (((uint64_t)b * 2ull + (uint64_t)p.side) * 2ull + 0ull) * (uint64_t)p.num_groups;
    uint64_t p_tap1_off = (((uint64_t)b * 2ull + (uint64_t)p.side) * 2ull + 1ull) * (uint64_t)p.num_groups;
    uint64_t bk0_off = ((uint64_t)p.side * 2ull + 0ull) * (uint64_t)p.H;
    uint64_t bk1_off = ((uint64_t)p.side * 2ull + 1ull) * (uint64_t)p.H;

    for (uint d = tid; d < p.H; d += 1024u) {
        uint g = d / p.group_size;
        float c0 = (float)base_kernel[bk0_off + d] + (float)proj[p_tap0_off + g];
        float v = c0 * (float)x[x_cur_off + d];
        if (pos_in_blk > 0u) {
            float c1 = (float)base_kernel[bk1_off + d] + (float)proj[p_tap1_off + g];
            v = fma(c1, (float)x[x_prv_off + d], v);
        }
        out[x_cur_off + d] = (bfloat)v;
    }
}

// ----------------------------------------------------------------------------
// 3b. draft_grouped_conv_finish_add_norm:
// Exact port of SGLang DFlashGroupedConv.finish_add_norm (side=1 + res add + 1-centered RMSNorm).
// Dispatch: grid = (B, 1, 1), tg = (1024, 1, 1)
// ----------------------------------------------------------------------------
kernel void draft_grouped_conv_finish_add_norm(
    device const bfloat* x           [[buffer(0)]],
    device const bfloat* proj        [[buffer(1)]],
    device const bfloat* base_kernel [[buffer(2)]],
    device const bfloat* res_in      [[buffer(3)]],
    device const bfloat* norm_w      [[buffer(4)]],
    device bfloat* res_out           [[buffer(5)]],
    device bfloat* normed_out        [[buffer(6)]],
    constant DraftConvParams& p      [[buffer(7)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;

    constexpr int TG = 1024;
    constexpr int R_MAX = 16;
    threadgroup float buf[32];

    uint pos_in_blk = b % p.block_size;
    uint64_t row_off = (uint64_t)b * (uint64_t)p.H;
    uint64_t prv_off = (pos_in_blk > 0u) ? ((uint64_t)(b - 1u) * (uint64_t)p.H) : 0ull;
    uint64_t p_tap0_off = (((uint64_t)b * 2ull + 1ull) * 2ull + 0ull) * (uint64_t)p.num_groups;
    uint64_t p_tap1_off = (((uint64_t)b * 2ull + 1ull) * 2ull + 1ull) * (uint64_t)p.num_groups;
    uint64_t bk0_off = (1ull * 2ull + 0ull) * (uint64_t)p.H;
    uint64_t bk1_off = (1ull * 2ull + 1ull) * (uint64_t)p.H;

    int r_cnt = (int)((p.H + TG - 1u) / TG);
    float r_vals[R_MAX];
    float sum_sq = 0.0f;

    for (int i = 0; i < r_cnt; ++i) {
        uint d = tid + (uint)i * TG;
        float val = 0.0f;
        if (d < p.H) {
            uint g = d / p.group_size;
            float c0 = (float)base_kernel[bk0_off + d] + (float)proj[p_tap0_off + g];
            float cv = c0 * (float)x[row_off + d];
            if (pos_in_blk > 0u) {
                float c1 = (float)base_kernel[bk1_off + d] + (float)proj[p_tap1_off + g];
                cv = fma(c1, (float)x[prv_off + d], cv);
            }
            float cv_bf = (float)(bfloat)cv;
            val = (float)res_in[row_off + d] + cv_bf;
            bfloat res_bf = (bfloat)val;
            res_out[row_off + d] = res_bf;
            val = (float)res_bf;
        }
        r_vals[i] = val;
        sum_sq += val * val;
    }

    if (p.has_norm != 0u) {
        float rstd = metal::precise::rsqrt(block_sum_once<TG>(sum_sq, buf, lane, sg) / (float)p.H + p.eps);
        for (int i = 0; i < r_cnt; ++i) {
            uint d = tid + (uint)i * TG;
            if (d < p.H) {
                normed_out[row_off + d] = (bfloat)(r_vals[i] * rstd * (float)norm_w[d]);
            }
        }
    }
}

// ----------------------------------------------------------------------------
// 4. draft_rms_norm_add_bf16:
// Qwen3 / DFlash2 1-centered fused residual add + RMSNorm.
// Dispatch: grid = (B, 1, 1), tg = (1024, 1, 1)
// ----------------------------------------------------------------------------
kernel void draft_rms_norm_add_bf16(
    device const bfloat* x         [[buffer(0)]],
    device const bfloat* res_in    [[buffer(1)]],
    device const bfloat* norm_w    [[buffer(2)]],
    device bfloat* res_out         [[buffer(3)]],
    device bfloat* normed_out      [[buffer(4)]],
    constant DraftRmsAddParams& p  [[buffer(5)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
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
        float val = 0.0f;
        if (d < p.D) {
            val = (float)x[base + d];
            if (p.has_res != 0u) {
                val += (float)res_in[base + d];
            }
            bfloat rbf = (bfloat)val;
            res_out[base + d] = rbf;
            val = (float)rbf;
        }
        v[i] = val;
        sum_sq += val * val;
    }

    float rstd = metal::precise::rsqrt(block_sum_once<TG>(sum_sq, buf, lane, sg) / (float)p.D + p.eps);
    for (int i = 0; i < r_cnt; ++i) {
        uint d = tid + (uint)i * TG;
        if (d < p.D) {
            normed_out[base + d] = (bfloat)(v[i] * rstd * (float)norm_w[d]);
        }
    }
}

// ----------------------------------------------------------------------------
// 5. draft_qwen3_qk_norm_rope_d128:
// DFlash2 Qwen3 head_dim=128 per-head RMSNorm (1-centered) + NeoX split-half RoPE.
//   mode == 0: ctx K/V write into ring cache (q_buf unused, k_in/v_in -> k_cache/v_cache)
//   mode == 1: block Q & K in-place norm+RoPE (k_cache/v_cache unused)
// Dispatch: grid = (ceil(total_heads / 8), 1, 1), tg = (256, 1, 1) [1 SG per head]
// ----------------------------------------------------------------------------
kernel void draft_qwen3_qk_norm_rope_d128(
    device bfloat* q_buf           [[buffer(0)]],
    device bfloat* k_buf           [[buffer(1)]],
    device const bfloat* v_in      [[buffer(2)]],
    device const bfloat* q_norm_w  [[buffer(3)]],
    device const bfloat* k_norm_w  [[buffer(4)]],
    device bfloat* k_cache         [[buffer(5)]],
    device bfloat* v_cache         [[buffer(6)]],
    constant DraftQkRopeParams& p  [[buffer(7)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint idx = tgid * 8u + sg;
    uint heads_per_tok = (p.mode == 0u) ? (2u * p.HK) : (p.HQ + p.HK);
    if (idx >= p.B * heads_per_tok) return;

    uint b = idx / heads_per_tok;
    uint h = idx - b * heads_per_tok;
    uint pos = p.pos_offset + b;

    // NeoX split-half RoPE frequencies for D=128: pairs (i, i+64) for i in 0..63
    // Lane handles i0 = lane (0..31) and i1 = lane + 32 (32..63)
    uint i0 = lane;
    uint i1 = lane + 32u;
    float f0 = (float)pos * metal::precise::exp2(-p.log2_base * ((float)(2u * i0) / 128.0f));
    float f1 = (float)pos * metal::precise::exp2(-p.log2_base * ((float)(2u * i1) / 128.0f));
    float c0 = metal::precise::cos(f0), s0 = metal::precise::sin(f0);
    float c1 = metal::precise::cos(f1), s1 = metal::precise::sin(f1);

    if (p.mode == 0u) {
        // Ctx KV write to ring cache
        uint slot = pos % p.kv_capacity;
        if (h < p.HK) {
            // K head: k_norm + NeoX RoPE -> k_cache[h, slot, 128]
            uint64_t src_off = ((uint64_t)b * (uint64_t)p.HK + (uint64_t)h) * 128ull;
            float x0 = (float)k_buf[src_off + i0];
            float x1 = (float)k_buf[src_off + i1];
            float x2 = (float)k_buf[src_off + i0 + 64u];
            float x3 = (float)k_buf[src_off + i1 + 64u];
            float ss = simd_sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
            float rstd = metal::precise::rsqrt(ss * (1.0f / 128.0f) + p.eps);
            x0 = (float)(bfloat)(x0 * rstd * (float)k_norm_w[i0]);
            x1 = (float)(bfloat)(x1 * rstd * (float)k_norm_w[i1]);
            x2 = (float)(bfloat)(x2 * rstd * (float)k_norm_w[i0 + 64u]);
            x3 = (float)(bfloat)(x3 * rstd * (float)k_norm_w[i1 + 64u]);

            float r0 = x0 * c0 - x2 * s0;
            float r2 = x2 * c0 + x0 * s0;
            float r1 = x1 * c1 - x3 * s1;
            float r3 = x3 * c1 + x1 * s1;

            uint64_t dst_off = ((uint64_t)h * (uint64_t)p.kv_capacity + (uint64_t)slot) * 128ull;
            k_cache[dst_off + i0]       = (bfloat)r0;
            k_cache[dst_off + i1]       = (bfloat)r1;
            k_cache[dst_off + i0 + 64u] = (bfloat)r2;
            k_cache[dst_off + i1 + 64u] = (bfloat)r3;
        } else {
            // V head: copy directly to v_cache[kh, slot, 128]
            uint kh = h - p.HK;
            uint64_t src_off = ((uint64_t)b * (uint64_t)p.HK + (uint64_t)kh) * 128ull;
            uint64_t dst_off = ((uint64_t)kh * (uint64_t)p.kv_capacity + (uint64_t)slot) * 128ull;
            v_cache[dst_off + i0]       = v_in[src_off + i0];
            v_cache[dst_off + i1]       = v_in[src_off + i1];
            v_cache[dst_off + i0 + 64u] = v_in[src_off + i0 + 64u];
            v_cache[dst_off + i1 + 64u] = v_in[src_off + i1 + 64u];
        }
    } else {
        // Block Q & K in-place norm + NeoX RoPE
        bool is_q = (h < p.HQ);
        uint head_idx = is_q ? h : (h - p.HQ);
        uint num_h = is_q ? p.HQ : p.HK;
        device bfloat* ptr = (is_q ? q_buf : k_buf) + ((uint64_t)b * (uint64_t)num_h + (uint64_t)head_idx) * 128ull;
        device const bfloat* nw = is_q ? q_norm_w : k_norm_w;

        float x0 = (float)ptr[i0];
        float x1 = (float)ptr[i1];
        float x2 = (float)ptr[i0 + 64u];
        float x3 = (float)ptr[i1 + 64u];
        float ss = simd_sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3);
        float rstd = metal::precise::rsqrt(ss * (1.0f / 128.0f) + p.eps);
        x0 = (float)(bfloat)(x0 * rstd * (float)nw[i0]);
        x1 = (float)(bfloat)(x1 * rstd * (float)nw[i1]);
        x2 = (float)(bfloat)(x2 * rstd * (float)nw[i0 + 64u]);
        x3 = (float)(bfloat)(x3 * rstd * (float)nw[i1 + 64u]);

        ptr[i0]       = (bfloat)(x0 * c0 - x2 * s0);
        ptr[i1]       = (bfloat)(x1 * c1 - x3 * s1);
        ptr[i0 + 64u] = (bfloat)(x2 * c0 + x0 * s0);
        ptr[i1 + 64u] = (bfloat)(x3 * c1 + x1 * s1);
    }
}

// ----------------------------------------------------------------------------
// 6. draft_qwen3_attn_d128:
// Non-causal GQA FlashAttention for DFlash2 (HQ=32, HK=4, D=128) over:
//   - cached ctx SWA-2048 ring KV [p_min .. ctx_len - 1]
//   - plus in-block (k_blk, v_blk)[0 .. B - 1] (never written to cache!)
// 8 SGs split K in parallel and reduce in threadgroup memory (1 kernel!).
// Dispatch: grid = (HQ, B, 1), tg = (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void draft_qwen3_attn_d128(
    device const bfloat* Q        [[buffer(0)]],
    device const bfloat* k_cache  [[buffer(1)]],
    device const bfloat* v_cache  [[buffer(2)]],
    device const bfloat* k_blk    [[buffer(3)]],
    device const bfloat* v_blk    [[buffer(4)]],
    device bfloat* out            [[buffer(5)]],
    constant DraftAttnParams& p   [[buffer(6)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint qh = tgid.x;
    uint b  = tgid.y;
    if (qh >= p.HQ || b >= p.B) return;

    uint gqa = p.HQ / p.HK;
    uint kh = qh / gqa;

    constexpr float LOG2E = 1.4426950408889634f;
    float qscale = p.attn_scale * LOG2E;
    uint64_t q_off = ((uint64_t)b * (uint64_t)p.HQ + (uint64_t)qh) * 128ull;
    float q0 = (float)Q[q_off + lane]       * qscale;
    float q1 = (float)Q[q_off + lane + 32u] * qscale;
    float q2 = (float)Q[q_off + lane + 64u] * qscale;
    float q3 = (float)Q[q_off + lane + 96u] * qscale;

    // Sliding window over ctx [p_min .. ctx_len) + all B in-block tokens
    uint q_pos = p.ctx_len + b;
    uint p_min = (q_pos + 1u > p.window_size) ? (q_pos + 1u - p.window_size) : 0u;
    if (p_min > p.ctx_len) p_min = p.ctx_len;
    uint ctx_cnt = p.ctx_len - p_min;
    uint blk_cnt = (p.is_causal != 0u) ? (b + 1u) : p.B;
    uint total_k = ctx_cnt + blk_cnt;

    uint chunk = (total_k + 7u) >> 3;
    uint k_start = min(sg * chunk, total_k);
    uint k_end   = min((sg + 1u) * chunk, total_k);

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (uint ki = k_start; ki < k_end; ++ki) {
        device const bfloat* kp;
        device const bfloat* vp;
        if (ki < ctx_cnt) {
            uint pos_k = p_min + ki;
            uint slot = pos_k % p.kv_capacity;
            uint64_t off = ((uint64_t)kh * (uint64_t)p.kv_capacity + (uint64_t)slot) * 128ull;
            kp = k_cache + off;
            vp = v_cache + off;
        } else {
            uint jb = ki - ctx_cnt;
            uint64_t off = ((uint64_t)jb * (uint64_t)p.HK + (uint64_t)kh) * 128ull;
            kp = k_blk + off;
            vp = v_blk + off;
        }
        float dot = simd_sum(
            q0 * (float)kp[lane] + q1 * (float)kp[lane + 32u] +
            q2 * (float)kp[lane + 64u] + q3 * (float)kp[lane + 96u]
        );
        float m_new = max(m_i, dot);
        float alpha = (m_i > -INFINITY) ? exp2(m_i - m_new) : 0.0f;
        float pw = exp2(dot - m_new);
        l_i = l_i * alpha + pw;
        o0 = o0 * alpha + pw * (float)vp[lane];
        o1 = o1 * alpha + pw * (float)vp[lane + 32u];
        o2 = o2 * alpha + pw * (float)vp[lane + 64u];
        o3 = o3 * alpha + pw * (float)vp[lane + 96u];
        m_i = m_new;
    }

    threadgroup float sm_o[8][128];
    threadgroup float2 sm_ml[8];
    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    sm_o[sg][lane]       = o0 * inv_l;
    sm_o[sg][lane + 32u] = o1 * inv_l;
    sm_o[sg][lane + 64u] = o2 * inv_l;
    sm_o[sg][lane + 96u] = o3 * inv_l;
    if (lane == 0u) sm_ml[sg] = float2(m_i, l_i);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float m_max = -INFINITY;
        for (uint s = 0u; s < 8u; ++s) {
            if (sm_ml[s].y > 0.0f) m_max = max(m_max, sm_ml[s].x);
        }
        float l_sum = 0.0f;
        float fo0 = 0.0f, fo1 = 0.0f, fo2 = 0.0f, fo3 = 0.0f;
        for (uint s = 0u; s < 8u; ++s) {
            float2 ml = sm_ml[s];
            if (ml.y > 0.0f) {
                float w = ml.y * exp2(ml.x - m_max);
                l_sum += w;
                fo0 = fma(w, sm_o[s][lane],       fo0);
                fo1 = fma(w, sm_o[s][lane + 32u], fo1);
                fo2 = fma(w, sm_o[s][lane + 64u], fo2);
                fo3 = fma(w, sm_o[s][lane + 96u], fo3);
            }
        }
        float finv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        out[q_off + lane]       = (bfloat)(fo0 * finv);
        out[q_off + lane + 32u] = (bfloat)(fo1 * finv);
        out[q_off + lane + 64u] = (bfloat)(fo2 * finv);
        out[q_off + lane + 96u] = (bfloat)(fo3 * finv);
    }
}

// ----------------------------------------------------------------------------
// 7. draft_swiglu_bf16: Dense SwiGLU out[i] = silu(gate[i]) * up[i]
// Dispatch: grid = (ceil(total_elems / 256), 1, 1), tg = (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void draft_swiglu_bf16(
    device const bfloat* gate       [[buffer(0)]],
    device const bfloat* up         [[buffer(1)]],
    device bfloat* out              [[buffer(2)]],
    constant DraftSwigluParams& p   [[buffer(3)]],
    uint gid                        [[thread_position_in_grid]]
) {
    if (gid >= p.total_elems) return;
    float g = (float)gate[gid];
    float u = (float)up[gid];
    out[gid] = (bfloat)(silu_f32(g) * u);
}

// ----------------------------------------------------------------------------
// 8. draft_dspark_qk_norm_rope_d64:
// DSpark Muse-Spark-style QK-Norm (no weight, Q * query_scale) + traditional RoPE (D=64).
//   mode == 0: ctx K/V write into ring cache
//   mode == 1: block Q & K in-place
// Dispatch: grid = (ceil(total_heads / 8), 1, 1), tg = (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void draft_dspark_qk_norm_rope_d64(
    device bfloat* q_buf           [[buffer(0)]],
    device bfloat* k_buf           [[buffer(1)]],
    device const bfloat* v_in      [[buffer(2)]],
    device bfloat* k_cache         [[buffer(3)]],
    device bfloat* v_cache         [[buffer(4)]],
    constant DraftQkRopeParams& p  [[buffer(5)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint idx = tgid * 8u + sg;
    uint heads_per_tok = (p.mode == 0u) ? (2u * p.HK) : (p.HQ + p.HK);
    if (idx >= p.B * heads_per_tok) return;

    uint b = idx / heads_per_tok;
    uint h = idx - b * heads_per_tok;
    uint pos = p.pos_offset + b;

    // Traditional interleaved RoPE: pair (2*lane, 2*lane + 1)
    float freq = (float)pos * metal::precise::exp2(-p.log2_base * ((float)(2u * lane) / 64.0f));
    float c = metal::precise::cos(freq);
    float s = metal::precise::sin(freq);

    if (p.mode == 0u) {
        uint slot = pos % p.kv_capacity;
        if (h < p.HK) {
            uint64_t src_off = ((uint64_t)b * (uint64_t)p.HK + (uint64_t)h) * 64ull;
            float x0 = (float)k_buf[src_off + 2u * lane];
            float x1 = (float)k_buf[src_off + 2u * lane + 1u];
            float rstd = metal::precise::rsqrt(simd_sum(x0 * x0 + x1 * x1) * (1.0f / 64.0f) + p.eps);
            float n0 = (float)(bfloat)(x0 * rstd);
            float n1 = (float)(bfloat)(x1 * rstd);
            uint64_t dst_off = ((uint64_t)h * (uint64_t)p.kv_capacity + (uint64_t)slot) * 64ull;
            k_cache[dst_off + 2u * lane]      = (bfloat)(n0 * c - n1 * s);
            k_cache[dst_off + 2u * lane + 1u] = (bfloat)(n1 * c + n0 * s);
        } else {
            uint kh = h - p.HK;
            uint64_t src_off = ((uint64_t)b * (uint64_t)p.HK + (uint64_t)kh) * 64ull;
            uint64_t dst_off = ((uint64_t)kh * (uint64_t)p.kv_capacity + (uint64_t)slot) * 64ull;
            v_cache[dst_off + lane]       = v_in[src_off + lane];
            v_cache[dst_off + lane + 32u] = v_in[src_off + lane + 32u];
        }
    } else {
        bool is_q = (h < p.HQ);
        uint head_idx = is_q ? h : (h - p.HQ);
        uint num_h = is_q ? p.HQ : p.HK;
        device bfloat* ptr = (is_q ? q_buf : k_buf) + ((uint64_t)b * (uint64_t)num_h + (uint64_t)head_idx) * 64ull;
        float x0 = (float)ptr[2u * lane];
        float x1 = (float)ptr[2u * lane + 1u];
        float rstd = metal::precise::rsqrt(simd_sum(x0 * x0 + x1 * x1) * (1.0f / 64.0f) + p.eps);
        float mult = is_q ? (rstd * p.query_scale) : rstd;
        float n0 = (float)(bfloat)(x0 * mult);
        float n1 = (float)(bfloat)(x1 * mult);
        ptr[2u * lane]      = (bfloat)(n0 * c - n1 * s);
        ptr[2u * lane + 1u] = (bfloat)(n1 * c + n0 * s);
    }
}

// ----------------------------------------------------------------------------
// 9. draft_dspark_attn_d64_gate:
// Causal GQA attention for DSpark (HQ=64, HK=8, D=64) + fused rms_norm_sigmoid_gate!
// Dispatch: grid = (HQ, B, 1), tg = (256, 1, 1)
// ----------------------------------------------------------------------------
kernel void draft_dspark_attn_d64_gate(
    device const bfloat* Q        [[buffer(0)]],
    device const bfloat* k_cache  [[buffer(1)]],
    device const bfloat* v_cache  [[buffer(2)]],
    device const bfloat* k_blk    [[buffer(3)]],
    device const bfloat* v_blk    [[buffer(4)]],
    device const bfloat* gate_buf [[buffer(5)]],
    device bfloat* out            [[buffer(6)]],
    constant DraftAttnParams& p   [[buffer(7)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint qh = tgid.x;
    uint b  = tgid.y;
    if (qh >= p.HQ || b >= p.B) return;

    uint gqa = p.HQ / p.HK;
    uint kh = qh / gqa;

    uint64_t q_off = ((uint64_t)b * (uint64_t)p.HQ + (uint64_t)qh) * 64ull;
    float q0 = (float)Q[q_off + lane]       * p.attn_scale;
    float q1 = (float)Q[q_off + lane + 32u] * p.attn_scale;

    uint q_pos = p.ctx_len + b;
    uint p_min = (q_pos + 1u > p.window_size) ? (q_pos + 1u - p.window_size) : 0u;
    if (p_min > p.ctx_len) p_min = p.ctx_len;
    uint ctx_cnt = p.ctx_len - p_min;
    uint blk_cnt = (p.is_causal != 0u) ? (b + 1u) : p.B;
    uint total_k = ctx_cnt + blk_cnt;

    uint chunk = (total_k + 7u) >> 3;
    uint k_start = min(sg * chunk, total_k);
    uint k_end   = min((sg + 1u) * chunk, total_k);

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float o0 = 0.0f, o1 = 0.0f;

    for (uint ki = k_start; ki < k_end; ++ki) {
        device const bfloat* kp;
        device const bfloat* vp;
        if (ki < ctx_cnt) {
            uint pos_k = p_min + ki;
            uint slot = pos_k % p.kv_capacity;
            uint64_t off = ((uint64_t)kh * (uint64_t)p.kv_capacity + (uint64_t)slot) * 64ull;
            kp = k_cache + off;
            vp = v_cache + off;
        } else {
            uint jb = ki - ctx_cnt;
            uint64_t off = ((uint64_t)jb * (uint64_t)p.HK + (uint64_t)kh) * 64ull;
            kp = k_blk + off;
            vp = v_blk + off;
        }
        float dot = simd_sum(q0 * (float)kp[lane] + q1 * (float)kp[lane + 32u]);
        float m_new = max(m_i, dot);
        float alpha = (m_i > -INFINITY) ? metal::precise::exp(m_i - m_new) : 0.0f;
        float pw = metal::precise::exp(dot - m_new);
        l_i = l_i * alpha + pw;
        o0 = o0 * alpha + pw * (float)vp[lane];
        o1 = o1 * alpha + pw * (float)vp[lane + 32u];
        m_i = m_new;
    }

    threadgroup float sm_o[8][64];
    threadgroup float2 sm_ml[8];
    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    sm_o[sg][lane]       = o0 * inv_l;
    sm_o[sg][lane + 32u] = o1 * inv_l;
    if (lane == 0u) sm_ml[sg] = float2(m_i, l_i);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float m_max = -INFINITY;
        for (uint s = 0u; s < 8u; ++s) {
            if (sm_ml[s].y > 0.0f) m_max = max(m_max, sm_ml[s].x);
        }
        float l_sum = 0.0f;
        float fo0 = 0.0f, fo1 = 0.0f;
        for (uint s = 0u; s < 8u; ++s) {
            float2 ml = sm_ml[s];
            if (ml.y > 0.0f) {
                float w = ml.y * metal::precise::exp(ml.x - m_max);
                l_sum += w;
                fo0 = fma(w, sm_o[s][lane],       fo0);
                fo1 = fma(w, sm_o[s][lane + 32u], fo1);
            }
        }
        float finv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        fo0 *= finv;
        fo1 *= finv;

        float rstd = metal::precise::rsqrt(simd_sum(fo0 * fo0 + fo1 * fo1) * (1.0f / 64.0f) + p.rms_eps);
        float sig0 = sigmoid_f32((float)gate_buf[q_off + lane]);
        float sig1 = sigmoid_f32((float)gate_buf[q_off + lane + 32u]);
        out[q_off + lane]       = (bfloat)(fo0 * rstd * sig0);
        out[q_off + lane + 32u] = (bfloat)(fo1 * rstd * sig1);
    }
}

// ----------------------------------------------------------------------------
// 10. draft_markov_bias_add:
// DSpark VanillaMarkov step: out_logits[v] = softcap(base_logits[v] + dot(w2[v], m_vec), cap)
// V_local = 101024, rank = 512 -> 32 lanes x 16 elems/lane = 1 loop step (~0.11 ms)!
// Dispatch: grid = (ceil(V_local / 4), 1, 1), tg = (128, 1, 1)
// ----------------------------------------------------------------------------
kernel void draft_markov_bias_add(
    device const float* base_logits [[buffer(0)]],
    device const bfloat* m_vec      [[buffer(1)]],
    device const bfloat* w2_local   [[buffer(2)]],
    device float* out_logits        [[buffer(3)]],
    constant DraftMarkovParams& p   [[buffer(4)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint row = tgid * 4u + sg;
    if (row >= p.V_local) return;

    device const bfloat* w_row = w2_local + (uint64_t)row * (uint64_t)p.rank;
    float acc = 0.0f;
    uint k_vec = p.rank & ~7u;
    for (uint k = lane * 8u; k < k_vec; k += 256u) {
        float wv[8], mv[8];
        unpack_bf16x8(*(device const ulong2*)(w_row + k), wv);
        unpack_bf16x8(*(device const ulong2*)(m_vec + k), mv);
        acc += fma(wv[0], mv[0], fma(wv[1], mv[1], fma(wv[2], mv[2], wv[3] * mv[3])))
             + fma(wv[4], mv[4], fma(wv[5], mv[5], fma(wv[6], mv[6], wv[7] * mv[7])));
    }
    for (uint k = k_vec + lane; k < p.rank; k += 32u) {
        acc = fma((float)w_row[k], (float)m_vec[k], acc);
    }
    float bias = simd_sum(acc);
    if (lane == 0u) {
        out_logits[row] = softcap_f32((base_logits[row] + bias) * p.output_multiplier, p.softcap);
    }
}


// ============================================================================
// Phase 7 DFlash2 Fused & Draft-Cache Kernels (P7-L3, P7-L6, P7-L7):
//   - draft_split_qkv_qk_norm_rope_d128: fused unpack [Q; K; V] + QK-Norm + NeoX RoPE
//   - draft_swiglu_fused_bf16: fused SwiGLU on interleaved [B, 2*N] Gate+Up output
//   - draft_scatter_stacked_ctx_kv_d128: scatter 1-GEMM 5-layer [K; V] ctx output
//   - draft_kv_copy_page: save/restore 64-tok page between draft SWA ring & RadixDraftCache pool
// ============================================================================

struct DraftFusedSwigluParams {
    uint32_t B;
    uint32_t N; // inter_local (14336)
    uint32_t _p0;
    uint32_t _p1;
};

struct DraftStackedCtxParams {
    uint32_t B;
    uint32_t HK;           // 4
    uint32_t num_layers;   // 5
    uint32_t pos_offset;
    uint32_t kv_capacity;  // 2560
    float eps;
    float log2_base;
    uint32_t _pad;
};

struct DraftKvPageCopyParams {
    uint32_t HK;           // 4
    uint32_t ring_cap;     // 2560
    uint32_t ring_pos;     // logical start pos of 64-tok block (multiple of 64)
    uint32_t draft_page_id;
    uint32_t direction;    // 0 = ring -> pool (save), 1 = pool -> ring (restore)
    uint32_t _p0;
    uint32_t _p1;
    uint32_t _p2;
};

// Fused unpack of qkv_packed [B, (HQ + 2*HK) * 128] -> q_out [B, HQ, 128] + k_out [B, HK, 128] + v_out [B, HK, 128]
// with QK-Norm + NeoX RoPE in ONE single kernel launch!
// Dispatch: grid = (ceil(B * (HQ + 2*HK) / 8), 1, 1), tg = (256, 1, 1)
kernel void draft_split_qkv_qk_norm_rope_d128(
    device const bfloat* qkv_packed [[buffer(0)]],
    device bfloat* q_out            [[buffer(1)]],
    device bfloat* k_out            [[buffer(2)]],
    device bfloat* v_out            [[buffer(3)]],
    device const bfloat* q_norm_w   [[buffer(4)]],
    device const bfloat* k_norm_w   [[buffer(5)]],
    constant DraftQkRopeParams& p   [[buffer(6)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint heads_per_tok = p.HQ + 2u * p.HK;
    uint idx = tgid * 8u + sg;
    if (idx >= p.B * heads_per_tok) return;

    uint b = idx / heads_per_tok;
    uint h = idx - b * heads_per_tok;
    uint row_stride = heads_per_tok * 128u;
    device const bfloat* src = qkv_packed + (uint64_t)b * row_stride + (uint64_t)h * 128ull;

    uint i0 = lane, i1 = lane + 32u;
    if (h >= p.HQ + p.HK) {
        uint vh = h - (p.HQ + p.HK);
        device bfloat* dst = v_out + ((uint64_t)b * p.HK + vh) * 128ull;
        dst[i0]       = src[i0];
        dst[i1]       = src[i1];
        dst[i0 + 64u] = src[i0 + 64u];
        dst[i1 + 64u] = src[i1 + 64u];
        return;
    }

    uint pos = p.pos_offset + b;
    float f0 = (float)pos * metal::precise::exp2(-p.log2_base * ((float)(2u * i0) / 128.0f));
    float f1 = (float)pos * metal::precise::exp2(-p.log2_base * ((float)(2u * i1) / 128.0f));
    float c0 = metal::precise::cos(f0), s0 = metal::precise::sin(f0);
    float c1 = metal::precise::cos(f1), s1 = metal::precise::sin(f1);

    bool is_q = (h < p.HQ);
    device const bfloat* nw = is_q ? q_norm_w : k_norm_w;
    float x0 = (float)src[i0], x1 = (float)src[i1], x2 = (float)src[i0 + 64u], x3 = (float)src[i1 + 64u];
    float rstd = metal::precise::rsqrt(simd_sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3) * (1.0f / 128.0f) + p.eps);
    x0 = (float)(bfloat)(x0 * rstd * (float)nw[i0]);
    x1 = (float)(bfloat)(x1 * rstd * (float)nw[i1]);
    x2 = (float)(bfloat)(x2 * rstd * (float)nw[i0 + 64u]);
    x3 = (float)(bfloat)(x3 * rstd * (float)nw[i1 + 64u]);

    device bfloat* dst = is_q
        ? (q_out + ((uint64_t)b * p.HQ + h) * 128ull)
        : (k_out + ((uint64_t)b * p.HK + (h - p.HQ)) * 128ull);
    dst[i0]       = (bfloat)(x0 * c0 - x2 * s0);
    dst[i1]       = (bfloat)(x1 * c1 - x3 * s1);
    dst[i0 + 64u] = (bfloat)(x2 * c0 + x0 * s0);
    dst[i1 + 64u] = (bfloat)(x3 * c1 + x1 * s1);
}

// Fused SwiGLU on row-concatenated gate_up [B, 2*N] -> out [B, N]
// Dispatch: grid = (ceil(B * N / 256), 1, 1), tg = (256, 1, 1)
kernel void draft_swiglu_fused_bf16(
    device const bfloat* gate_up      [[buffer(0)]],
    device bfloat* out                [[buffer(1)]],
    constant DraftFusedSwigluParams& p [[buffer(2)]],
    uint gid                          [[thread_position_in_grid]]
) {
    uint total = p.B * p.N;
    if (gid >= total) return;
    uint b = gid / p.N;
    uint d = gid - b * p.N;
    uint64_t row = (uint64_t)b * (2ull * (uint64_t)p.N);
    float g = (float)gate_up[row + d];
    float u = (float)gate_up[row + (uint64_t)p.N + d];
    out[gid] = (bfloat)(silu_f32(g) * u);
}

// Scatter stacked 5-layer [B, 5 * 2 * HK * 128] context KV output for ONE layer `l` into k_cache/v_cache
// Dispatch: grid = (ceil(B * 2 * HK / 8), 1, 1), tg = (256, 1, 1)
kernel void draft_scatter_stacked_ctx_kv_layer_d128(
    device const bfloat* stacked_kv   [[buffer(0)]], // [B, num_layers * 2 * HK * 128]
    device const bfloat* k_norm_w     [[buffer(1)]],
    device bfloat* k_cache            [[buffer(2)]],
    device bfloat* v_cache            [[buffer(3)]],
    constant DraftStackedCtxParams& p [[buffer(4)]], // _pad holds layer_idx!
    uint tgid                         [[threadgroup_position_in_grid]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    uint heads_per_tok = 2u * p.HK;
    uint idx = tgid * 8u + sg;
    if (idx >= p.B * heads_per_tok) return;

    uint b = idx / heads_per_tok;
    uint h = idx - b * heads_per_tok;
    uint layer_idx = p._pad;
    uint row_stride = p.num_layers * 2u * p.HK * 128u;
    uint layer_col_off = layer_idx * 2u * p.HK * 128u;
    device const bfloat* src = stacked_kv + (uint64_t)b * row_stride + layer_col_off + (uint64_t)h * 128ull;

    uint pos = p.pos_offset + b;
    uint slot = pos % p.kv_capacity;
    uint i0 = lane, i1 = lane + 32u;

    if (h < p.HK) {
        float x0 = (float)src[i0], x1 = (float)src[i1], x2 = (float)src[i0 + 64u], x3 = (float)src[i1 + 64u];
        float rstd = metal::precise::rsqrt(simd_sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3) * (1.0f / 128.0f) + p.eps);
        x0 = (float)(bfloat)(x0 * rstd * (float)k_norm_w[i0]);
        x1 = (float)(bfloat)(x1 * rstd * (float)k_norm_w[i1]);
        x2 = (float)(bfloat)(x2 * rstd * (float)k_norm_w[i0 + 64u]);
        x3 = (float)(bfloat)(x3 * rstd * (float)k_norm_w[i1 + 64u]);

        float f0 = (float)pos * metal::precise::exp2(-p.log2_base * ((float)(2u * i0) / 128.0f));
        float f1 = (float)pos * metal::precise::exp2(-p.log2_base * ((float)(2u * i1) / 128.0f));
        float c0 = metal::precise::cos(f0), s0 = metal::precise::sin(f0);
        float c1 = metal::precise::cos(f1), s1 = metal::precise::sin(f1);

        uint64_t dst_off = ((uint64_t)h * p.kv_capacity + slot) * 128ull;
        k_cache[dst_off + i0]       = (bfloat)(x0 * c0 - x2 * s0);
        k_cache[dst_off + i1]       = (bfloat)(x1 * c1 - x3 * s1);
        k_cache[dst_off + i0 + 64u] = (bfloat)(x2 * c0 + x0 * s0);
        k_cache[dst_off + i1 + 64u] = (bfloat)(x3 * c1 + x1 * s1);
    } else {
        uint kh = h - p.HK;
        uint64_t dst_off = ((uint64_t)kh * p.kv_capacity + slot) * 128ull;
        v_cache[dst_off + i0]       = src[i0];
        v_cache[dst_off + i1]       = src[i1];
        v_cache[dst_off + i0 + 64u] = src[i0 + 64u];
        v_cache[dst_off + i1 + 64u] = src[i1 + 64u];
    }
}

// P7-L7: Copy a 64-tok DFlash2 KV page [HK=4, 64, 128] between a layer's SWA ring and RadixDraftCache pool
// Dispatch: grid = (HK, 1, 1), tg = (256, 1, 1)  [4 threads/token x 64 tokens = 256 threads]
kernel void draft_kv_copy_page(
    device bfloat* ring_k               [[buffer(0)]], // [HK, ring_cap, 128]
    device bfloat* ring_v               [[buffer(1)]], // [HK, ring_cap, 128]
    device bfloat* pool_k               [[buffer(2)]], // [num_pages, HK, 64, 128]
    device bfloat* pool_v               [[buffer(3)]], // [num_pages, HK, 64, 128]
    constant DraftKvPageCopyParams& p   [[buffer(4)]],
    uint tgid                           [[threadgroup_position_in_grid]],
    uint tid                            [[thread_index_in_threadgroup]]
) {
    uint kh = tgid;
    if (kh >= p.HK) return;
    uint tok = tid >> 2;         // 0..63
    uint col = (tid & 3u) << 5;  // 0, 32, 64, 96 (32 bfloats = 4 x ulong2)
    uint slot = (p.ring_pos + tok) % p.ring_cap;

    uint64_t r_off = ((uint64_t)kh * p.ring_cap + slot) * 128ull + col;
    uint64_t p_off = (((uint64_t)p.draft_page_id * p.HK + kh) * 64ull + tok) * 128ull + col;

    if (p.direction == 0u) {
        // Save: ring -> pool
        *(device ulong2*)(pool_k + p_off)        = *(device const ulong2*)(ring_k + r_off);
        *(device ulong2*)(pool_k + p_off + 8u)   = *(device const ulong2*)(ring_k + r_off + 8u);
        *(device ulong2*)(pool_k + p_off + 16u)  = *(device const ulong2*)(ring_k + r_off + 16u);
        *(device ulong2*)(pool_k + p_off + 24u)  = *(device const ulong2*)(ring_k + r_off + 24u);
        *(device ulong2*)(pool_v + p_off)        = *(device const ulong2*)(ring_v + r_off);
        *(device ulong2*)(pool_v + p_off + 8u)   = *(device const ulong2*)(ring_v + r_off + 8u);
        *(device ulong2*)(pool_v + p_off + 16u)  = *(device const ulong2*)(ring_v + r_off + 16u);
        *(device ulong2*)(pool_v + p_off + 24u)  = *(device const ulong2*)(ring_v + r_off + 24u);
    } else {
        // Restore: pool -> ring
        *(device ulong2*)(ring_k + r_off)        = *(device const ulong2*)(pool_k + p_off);
        *(device ulong2*)(ring_k + r_off + 8u)   = *(device const ulong2*)(pool_k + p_off + 8u);
        *(device ulong2*)(ring_k + r_off + 16u)  = *(device const ulong2*)(pool_k + p_off + 16u);
        *(device ulong2*)(ring_k + r_off + 24u)  = *(device const ulong2*)(pool_k + p_off + 24u);
        *(device ulong2*)(ring_v + r_off)        = *(device const ulong2*)(pool_v + p_off);
        *(device ulong2*)(ring_v + r_off + 8u)   = *(device const ulong2*)(pool_v + p_off + 8u);
        *(device ulong2*)(ring_v + r_off + 16u)  = *(device const ulong2*)(pool_v + p_off + 16u);
        *(device ulong2*)(ring_v + r_off + 24u)  = *(device const ulong2*)(pool_v + p_off + 24u);
    }
}

// ============================================================================
// Phase 8 Lever P8-L1: Batched Multi-Slot DFlash2 Kernels (up to 4 slots x 8 = 32 tok!)
// ============================================================================

struct DraftBatchedQkRopeParams {
    uint32_t num_blocks;   // 1..4 active slots
    uint32_t block_size;   // 8
    uint32_t HQ;           // 32
    uint32_t HK;           // 4
    float eps;
    float log2_base;
    uint32_t _p0;
    uint32_t _p1;
    uint32_t ctx_lens[4];
};

struct DraftBatchedAttnParams {
    uint32_t num_blocks;   // 1..4 active slots
    uint32_t block_size;   // 8
    uint32_t HQ;           // 32
    uint32_t HK;           // 4
    uint32_t window_size;  // 2048
    uint32_t kv_capacity;  // 2560
    float attn_scale;
    uint32_t _p0;
    uint32_t slot_ids[4];
    uint32_t ctx_lens[4];
};

struct DraftGatherPredParams {
    uint32_t num_blocks;   // 1..4
    uint32_t block_size;   // 8
    uint32_t K;            // 1..7 prediction rows per block (indices 1..K)
    uint32_t H;            // 8192
};

struct DraftBatchedScatterCtxParams {
    uint32_t B;            // total rows to scatter (1..32)
    uint32_t HK;           // 4
    uint32_t num_layers;   // 5
    uint32_t kv_capacity;  // 2560
    uint32_t layer_idx;    // 0..4
    float eps;
    float log2_base;
    uint32_t _p0;
    uint32_t row_slots[32];
    uint32_t row_pos[32];
};

struct DraftGatherTapParams {
    uint32_t B;            // total rows to gather (1..32)
    uint32_t row_elems;    // NUM_TAP_LAYERS * H = 40960
    uint32_t _p0;
    uint32_t _p1;
    uint32_t src_rows[32];
};

// Batched unpack [B, (HQ + 2*HK)*128] + QK-Norm + per-slot NeoX RoPE
// Dispatch: grid = (ceil(num_blocks * block_size * (HQ + 2*HK) / 8), 1, 1), tg = (256, 1, 1)
kernel void draft_split_qkv_qk_norm_rope_d128_batched(
    device const bfloat* qkv_packed      [[buffer(0)]],
    device bfloat* q_out                 [[buffer(1)]],
    device bfloat* k_out                 [[buffer(2)]],
    device bfloat* v_out                 [[buffer(3)]],
    device const bfloat* q_norm_w        [[buffer(4)]],
    device const bfloat* k_norm_w        [[buffer(5)]],
    constant DraftBatchedQkRopeParams& p [[buffer(6)]],
    uint tgid                            [[threadgroup_position_in_grid]],
    uint sg                              [[simdgroup_index_in_threadgroup]],
    uint lane                            [[thread_index_in_simdgroup]]
) {
    uint B_total = p.num_blocks * p.block_size;
    uint heads_per_tok = p.HQ + 2u * p.HK;
    uint idx = tgid * 8u + sg;
    if (idx >= B_total * heads_per_tok) return;

    uint b = idx / heads_per_tok;
    uint h = idx - b * heads_per_tok;
    uint row_stride = heads_per_tok * 128u;
    device const bfloat* src = qkv_packed + (uint64_t)b * row_stride + (uint64_t)h * 128ull;

    uint i0 = lane, i1 = lane + 32u;
    if (h >= p.HQ + p.HK) {
        uint vh = h - (p.HQ + p.HK);
        device bfloat* dst = v_out + ((uint64_t)b * p.HK + vh) * 128ull;
        dst[i0]       = src[i0];
        dst[i1]       = src[i1];
        dst[i0 + 64u] = src[i0 + 64u];
        dst[i1 + 64u] = src[i1 + 64u];
        return;
    }

    uint blk = b / p.block_size;
    uint pos_in_blk = b - blk * p.block_size;
    uint pos = p.ctx_lens[blk] + pos_in_blk;
    float f0 = (float)pos * metal::precise::exp2(-p.log2_base * ((float)(2u * i0) / 128.0f));
    float f1 = (float)pos * metal::precise::exp2(-p.log2_base * ((float)(2u * i1) / 128.0f));
    float c0 = metal::precise::cos(f0), s0 = metal::precise::sin(f0);
    float c1 = metal::precise::cos(f1), s1 = metal::precise::sin(f1);

    bool is_q = (h < p.HQ);
    device const bfloat* nw = is_q ? q_norm_w : k_norm_w;
    float x0 = (float)src[i0], x1 = (float)src[i1], x2 = (float)src[i0 + 64u], x3 = (float)src[i1 + 64u];
    float rstd = metal::precise::rsqrt(simd_sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3) * (1.0f / 128.0f) + p.eps);
    x0 = (float)(bfloat)(x0 * rstd * (float)nw[i0]);
    x1 = (float)(bfloat)(x1 * rstd * (float)nw[i1]);
    x2 = (float)(bfloat)(x2 * rstd * (float)nw[i0 + 64u]);
    x3 = (float)(bfloat)(x3 * rstd * (float)nw[i1 + 64u]);

    device bfloat* dst = is_q
        ? (q_out + ((uint64_t)b * p.HQ + h) * 128ull)
        : (k_out + ((uint64_t)b * p.HK + (h - p.HQ)) * 128ull);
    dst[i0]       = (bfloat)(x0 * c0 - x2 * s0);
    dst[i1]       = (bfloat)(x1 * c1 - x3 * s1);
    dst[i0 + 64u] = (bfloat)(x2 * c0 + x0 * s0);
    dst[i1 + 64u] = (bfloat)(x3 * c1 + x1 * s1);
}

// Batched non-causal DFlash2 GQA attention across up to 4 concurrent slots in ONE kernel launch!
// Dispatch: grid = (HQ, num_blocks * block_size, 1), tg = (256, 1, 1)
kernel void draft_qwen3_attn_d128_batched(
    device const bfloat* Q             [[buffer(0)]],
    device const bfloat* k_cache_base  [[buffer(1)]], // [num_slots, HK, kv_capacity, 128]
    device const bfloat* v_cache_base  [[buffer(2)]],
    device const bfloat* k_blk         [[buffer(3)]], // [num_blocks * block_size, HK, 128]
    device const bfloat* v_blk         [[buffer(4)]],
    device bfloat* out                 [[buffer(5)]],
    constant DraftBatchedAttnParams& p [[buffer(6)]],
    uint2 tgid                         [[threadgroup_position_in_grid]],
    uint sg                            [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]
) {
    uint qh = tgid.x;
    uint b  = tgid.y;
    uint B_total = p.num_blocks * p.block_size;
    if (qh >= p.HQ || b >= B_total) return;

    uint blk = b / p.block_size;
    uint b_in = b - blk * p.block_size;
    uint slot_id = p.slot_ids[blk];
    uint ctx_len = p.ctx_lens[blk];

    uint gqa = p.HQ / p.HK;
    uint kh = qh / gqa;
    uint64_t slot_elems = (uint64_t)p.HK * (uint64_t)p.kv_capacity * 128ull;
    device const bfloat* k_cache = k_cache_base + (uint64_t)slot_id * slot_elems;
    device const bfloat* v_cache = v_cache_base + (uint64_t)slot_id * slot_elems;

    constexpr float LOG2E = 1.4426950408889634f;
    float qscale = p.attn_scale * LOG2E;
    uint64_t q_off = ((uint64_t)b * (uint64_t)p.HQ + (uint64_t)qh) * 128ull;
    float q0 = (float)Q[q_off + lane]       * qscale;
    float q1 = (float)Q[q_off + lane + 32u] * qscale;
    float q2 = (float)Q[q_off + lane + 64u] * qscale;
    float q3 = (float)Q[q_off + lane + 96u] * qscale;

    uint q_pos = ctx_len + b_in;
    uint p_min = (q_pos + 1u > p.window_size) ? (q_pos + 1u - p.window_size) : 0u;
    if (p_min > ctx_len) p_min = ctx_len;
    uint ctx_cnt = ctx_len - p_min;
    uint total_k = ctx_cnt + p.block_size;

    uint chunk = (total_k + 7u) >> 3;
    uint k_start = min(sg * chunk, total_k);
    uint k_end   = min((sg + 1u) * chunk, total_k);

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    uint blk_tok_base = blk * p.block_size;
    for (uint ki = k_start; ki < k_end; ++ki) {
        device const bfloat* kp;
        device const bfloat* vp;
        if (ki < ctx_cnt) {
            uint pos_k = p_min + ki;
            uint slot = pos_k % p.kv_capacity;
            uint64_t off = ((uint64_t)kh * (uint64_t)p.kv_capacity + (uint64_t)slot) * 128ull;
            kp = k_cache + off;
            vp = v_cache + off;
        } else {
            uint jb = blk_tok_base + (ki - ctx_cnt);
            uint64_t off = ((uint64_t)jb * (uint64_t)p.HK + (uint64_t)kh) * 128ull;
            kp = k_blk + off;
            vp = v_blk + off;
        }
        float dot = simd_sum(
            q0 * (float)kp[lane] + q1 * (float)kp[lane + 32u] +
            q2 * (float)kp[lane + 64u] + q3 * (float)kp[lane + 96u]
        );
        float m_new = max(m_i, dot);
        float alpha = (m_i > -INFINITY) ? exp2(m_i - m_new) : 0.0f;
        float pw = exp2(dot - m_new);
        l_i = l_i * alpha + pw;
        o0 = o0 * alpha + pw * (float)vp[lane];
        o1 = o1 * alpha + pw * (float)vp[lane + 32u];
        o2 = o2 * alpha + pw * (float)vp[lane + 64u];
        o3 = o3 * alpha + pw * (float)vp[lane + 96u];
        m_i = m_new;
    }

    threadgroup float sm_o[8][128];
    threadgroup float2 sm_ml[8];
    float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    sm_o[sg][lane]       = o0 * inv_l;
    sm_o[sg][lane + 32u] = o1 * inv_l;
    sm_o[sg][lane + 64u] = o2 * inv_l;
    sm_o[sg][lane + 96u] = o3 * inv_l;
    if (lane == 0u) sm_ml[sg] = float2(m_i, l_i);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float m_max = -INFINITY;
        for (uint s = 0u; s < 8u; ++s) {
            if (sm_ml[s].y > 0.0f) m_max = max(m_max, sm_ml[s].x);
        }
        float l_sum = 0.0f;
        float fo0 = 0.0f, fo1 = 0.0f, fo2 = 0.0f, fo3 = 0.0f;
        for (uint s = 0u; s < 8u; ++s) {
            float2 ml = sm_ml[s];
            if (ml.y > 0.0f) {
                float w = ml.y * exp2(ml.x - m_max);
                l_sum += w;
                fo0 = fma(w, sm_o[s][lane],       fo0);
                fo1 = fma(w, sm_o[s][lane + 32u], fo1);
                fo2 = fma(w, sm_o[s][lane + 64u], fo2);
                fo3 = fma(w, sm_o[s][lane + 96u], fo3);
            }
        }
        float finv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        out[q_off + lane]       = (bfloat)(fo0 * finv);
        out[q_off + lane + 32u] = (bfloat)(fo1 * finv);
        out[q_off + lane + 64u] = (bfloat)(fo2 * finv);
        out[q_off + lane + 96u] = (bfloat)(fo3 * finv);
    }
}

// Gather prediction rows [blk * block_size + (1..K)] from norm_buf -> contiguous [num_blocks * K, H]
// Dispatch: grid = (num_blocks * K, 1, 1), tg = (1024, 1, 1)
kernel void draft_gather_pred_rows_bf16(
    device const ushort4* src          [[buffer(0)]],
    device ushort4* dst                [[buffer(1)]],
    constant DraftGatherPredParams& p  [[buffer(2)]],
    uint tgid                          [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]]
) {
    uint total_rows = p.num_blocks * p.K;
    if (tgid >= total_rows) return;
    uint blk = tgid / p.K;
    uint k_idx = tgid - blk * p.K;
    uint src_row = blk * p.block_size + 1u + k_idx;
    uint h4 = p.H >> 2;
    uint64_t sb = (uint64_t)src_row * h4;
    uint64_t db = (uint64_t)tgid * h4;
    for (uint c = tid; c < h4; c += 1024u) {
        dst[db + c] = src[sb + c];
    }
}

// Gather non-contiguous verified tap rows into contiguous [B, 40960] for 1-pass batched ingest!
// Dispatch: grid = (B, 1, 1), tg = (1024, 1, 1)
kernel void draft_gather_tap_rows_bf16(
    device const ushort4* src         [[buffer(0)]],
    device ushort4* dst               [[buffer(1)]],
    constant DraftGatherTapParams& p  [[buffer(2)]],
    uint tgid                         [[threadgroup_position_in_grid]],
    uint tid                          [[thread_index_in_threadgroup]]
) {
    if (tgid >= p.B) return;
    uint src_row = p.src_rows[tgid];
    uint e4 = p.row_elems >> 2;
    uint64_t sb = (uint64_t)src_row * e4;
    uint64_t db = (uint64_t)tgid * e4;
    for (uint c = tid; c < e4; c += 1024u) {
        dst[db + c] = src[sb + c];
    }
}

// Batched scatter stacked 5-layer [B, 5 * 2 * HK * 128] context KV output for ONE layer into per-row slots/positions!
// Dispatch: grid = (ceil(B * 2 * HK / 8), 1, 1), tg = (256, 1, 1)
kernel void draft_scatter_stacked_ctx_kv_layer_d128_batched(
    device const bfloat* stacked_kv          [[buffer(0)]],
    device const bfloat* k_norm_w            [[buffer(1)]],
    device bfloat* k_cache_base              [[buffer(2)]],
    device bfloat* v_cache_base              [[buffer(3)]],
    constant DraftBatchedScatterCtxParams& p [[buffer(4)]],
    uint tgid                                [[threadgroup_position_in_grid]],
    uint sg                                  [[simdgroup_index_in_threadgroup]],
    uint lane                                [[thread_index_in_simdgroup]]
) {
    uint heads_per_tok = 2u * p.HK;
    uint idx = tgid * 8u + sg;
    if (idx >= p.B * heads_per_tok) return;

    uint b = idx / heads_per_tok;
    uint h = idx - b * heads_per_tok;
    uint row_stride = p.num_layers * 2u * p.HK * 128u;
    uint layer_col_off = p.layer_idx * 2u * p.HK * 128u;
    device const bfloat* src = stacked_kv + (uint64_t)b * row_stride + layer_col_off + (uint64_t)h * 128ull;

    uint slot_id = p.row_slots[b];
    uint pos = p.row_pos[b];
    uint ring_pos = pos % p.kv_capacity;
    uint64_t slot_elems = (uint64_t)p.HK * (uint64_t)p.kv_capacity * 128ull;
    device bfloat* k_cache = k_cache_base + (uint64_t)slot_id * slot_elems;
    device bfloat* v_cache = v_cache_base + (uint64_t)slot_id * slot_elems;

    uint i0 = lane, i1 = lane + 32u;
    if (h < p.HK) {
        float x0 = (float)src[i0], x1 = (float)src[i1], x2 = (float)src[i0 + 64u], x3 = (float)src[i1 + 64u];
        float rstd = metal::precise::rsqrt(simd_sum(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3) * (1.0f / 128.0f) + p.eps);
        x0 = (float)(bfloat)(x0 * rstd * (float)k_norm_w[i0]);
        x1 = (float)(bfloat)(x1 * rstd * (float)k_norm_w[i1]);
        x2 = (float)(bfloat)(x2 * rstd * (float)k_norm_w[i0 + 64u]);
        x3 = (float)(bfloat)(x3 * rstd * (float)k_norm_w[i1 + 64u]);

        float f0 = (float)pos * metal::precise::exp2(-p.log2_base * ((float)(2u * i0) / 128.0f));
        float f1 = (float)pos * metal::precise::exp2(-p.log2_base * ((float)(2u * i1) / 128.0f));
        float c0 = metal::precise::cos(f0), s0 = metal::precise::sin(f0);
        float c1 = metal::precise::cos(f1), s1 = metal::precise::sin(f1);

        uint64_t dst_off = ((uint64_t)h * p.kv_capacity + ring_pos) * 128ull;
        k_cache[dst_off + i0]       = (bfloat)(x0 * c0 - x2 * s0);
        k_cache[dst_off + i1]       = (bfloat)(x1 * c1 - x3 * s1);
        k_cache[dst_off + i0 + 64u] = (bfloat)(x2 * c0 + x0 * s0);
        k_cache[dst_off + i1 + 64u] = (bfloat)(x3 * c1 + x1 * s1);
    } else {
        uint kh = h - p.HK;
        uint64_t dst_off = ((uint64_t)kh * p.kv_capacity + ring_pos) * 128ull;
        v_cache[dst_off + i0]       = src[i0];
        v_cache[dst_off + i1]       = src[i1];
        v_cache[dst_off + i0 + 64u] = src[i0 + 64u];
        v_cache[dst_off + i1 + 64u] = src[i1 + 64u];
    }
}


// ============================================================================
// Phase 17 Lever P17-L2a: NAX Tensor-Core DFlash2 GQA Attention (single & batched)
// Packs BQ=16 (2 tokens x 8 GQA heads) per KV head into 16x32x128 Q@K^T + 16x64x32 P@V
// NAX tiles (22.2 KiB TG SRAM), reading K/V ONCE per 16 queries instead of 16x scalar!
// Verified: 2.40x faster on c1 (B=8, splits=16), 3.02x faster on c4 (B=32, splits=8), 6.1e-5 max err!
// ============================================================================

struct DraftAttnNaxParams {
    uint32_t B;
    uint32_t HQ;
    uint32_t HK;
    uint32_t D;
    uint32_t ctx_len;
    uint32_t window_size;
    uint32_t kv_capacity;
    uint32_t num_splits;
    float attn_scale;
    uint32_t _p0;
    uint32_t _p1;
    uint32_t _p2;
};

// Single-slot NAX split-K DFlash2 attention (grid = (HK, ceil(B/2), num_splits), tg = (128, 1, 1))
kernel void draft_qwen3_attn_d128_nax_splitk(
    device const bfloat* Q          [[buffer(0)]],
    device const bfloat* k_cache    [[buffer(1)]],
    device const bfloat* v_cache    [[buffer(2)]],
    device const bfloat* k_blk      [[buffer(3)]],
    device const bfloat* v_blk      [[buffer(4)]],
    device float* partial_o         [[buffer(5)]],
    device float2* partial_ml       [[buffer(6)]],
    constant DraftAttnNaxParams& p  [[buffer(7)]],
    uint3 tgid                      [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint kh = tgid.x;
    uint b_base = tgid.y * 2u;
    uint split = tgid.z;
    if (kh >= p.HK || b_base >= p.B) return;

    uint gqa = p.HQ / p.HK;
    uint q_cnt = min(2u, p.B - b_base) * gqa;

    uint q_pos_min = p.ctx_len + b_base;
    uint p_min0 = (q_pos_min + 1u > p.window_size) ? (q_pos_min + 1u - p.window_size) : 0u;
    if (p_min0 > p.ctx_len) p_min0 = p.ctx_len;
    uint ctx_cnt0 = p.ctx_len - p_min0;
    uint total_k = ctx_cnt0 + p.B;

    uint chunk = (total_k + p.num_splits - 1u) / p.num_splits;
    uint k_start = min(split * chunk, total_k);
    uint k_end   = min((split + 1u) * chunk, total_k);

    if (k_start >= k_end) {
        for (uint r = tid; r < q_cnt; r += 128u) {
            uint b = b_base + (r / gqa);
            uint qh = kh * gqa + (r % gqa);
            uint64_t idx = ((uint64_t)split * p.B + b) * p.HQ + qh;
            partial_ml[idx] = float2(-INFINITY, 0.0f);
        }
        return;
    }

    threadgroup bfloat smQ[16][128];
    threadgroup bfloat smKV[32][128];
    threadgroup float  smS[16][32];
    threadgroup bfloat smP[16][32];
    threadgroup float smO[16][128];
    threadgroup float sm_m[16];
    threadgroup float sm_l[16];

    uint qr = tid >> 3;
    uint qc = (tid & 7u) << 4;
    if (qr < q_cnt) {
        uint b = b_base + (qr / gqa);
        uint qh = kh * gqa + (qr % gqa);
        device const bfloat* qp = Q + ((uint64_t)b * p.HQ + qh) * 128ull + qc;
        *(threadgroup ulong2*)&smQ[qr][qc]      = *(device const ulong2*)(qp);
        *(threadgroup ulong2*)&smQ[qr][qc + 8u] = *(device const ulong2*)(qp + 8u);
    } else {
        *(threadgroup ulong2*)&smQ[qr][qc]      = ulong2(0ull);
        *(threadgroup ulong2*)&smQ[qr][qc + 8u] = ulong2(0ull);
    }
    for (uint j = 0u; j < 16u; ++j) smO[qr][qc + j] = 0.0f;
    if (tid < 16u) { sm_m[tid] = -1e38f; sm_l[tid] = 0.0f; }

    constexpr auto desc_qk = matmul2d_descriptor(16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv = matmul2d_descriptor(16, 64, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto tQ  = tensor<threadgroup bfloat, extents<int32_t, 128, 16>, tensor_inline>(&smQ[0][0], extents<int32_t, 128, 16>());
    auto tKV = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(&smKV[0][0], extents<int32_t, 128, 32>());
    auto tS  = tensor<threadgroup float,  extents<int32_t, 32, 16>,  tensor_inline>(&smS[0][0], extents<int32_t, 32, 16>());
    auto tP  = tensor<threadgroup bfloat, extents<int32_t, 32, 16>,  tensor_inline>(&smP[0][0], extents<int32_t, 32, 16>());
    auto tO  = tensor<threadgroup float,  extents<int32_t, 128, 16>, tensor_inline>(&smO[0][0], extents<int32_t, 128, 16>());

    constexpr float LOG2E = 1.4426950408889634f;
    float qscale = p.attn_scale * LOG2E;

    uint kvr = tid >> 2;
    uint kvc = (tid & 3u) << 5;
    uint64_t kh_base = (uint64_t)kh * (uint64_t)p.kv_capacity;

    for (uint kp = k_start; kp < k_end; kp += 32u) {
        uint tile_cnt = min(32u, k_end - kp);
        if (kvr < tile_cnt) {
            uint ki = kp + kvr;
            device const bfloat* kptr;
            if (ki < ctx_cnt0) {
                uint slot = (p_min0 + ki) % p.kv_capacity;
                kptr = k_cache + (kh_base + (uint64_t)slot) * 128ull + kvc;
            } else {
                uint jb = ki - ctx_cnt0;
                kptr = k_blk + ((uint64_t)jb * p.HK + kh) * 128ull + kvc;
            }
            *(threadgroup ulong2*)&smKV[kvr][kvc]       = *(device const ulong2*)(kptr);
            *(threadgroup ulong2*)&smKV[kvr][kvc + 8u]  = *(device const ulong2*)(kptr + 8u);
            *(threadgroup ulong2*)&smKV[kvr][kvc + 16u] = *(device const ulong2*)(kptr + 16u);
            *(threadgroup ulong2*)&smKV[kvr][kvc + 24u] = *(device const ulong2*)(kptr + 24u);
        } else {
            *(threadgroup ulong2*)&smKV[kvr][kvc]       = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[kvr][kvc + 8u]  = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[kvr][kvc + 16u] = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[kvr][kvc + 24u] = ulong2(0ull);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_qk.run(tQ, tKV, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool need_win_mask = (kp < p.B);
        for (uint i = 0u; i < 4u; ++i) {
            uint r = sg * 4u + i;
            if (r < q_cnt) {
                bool valid = (lane < tile_cnt);
                if (need_win_mask && valid) {
                    uint b = b_base + (r / gqa);
                    uint q_pos = p.ctx_len + b;
                    uint p_min_b = (q_pos + 1u > p.window_size) ? (q_pos + 1u - p.window_size) : 0u;
                    if (p_min_b > p.ctx_len) p_min_b = p.ctx_len;
                    uint ki = kp + lane;
                    if (ki < ctx_cnt0 && (p_min0 + ki) < p_min_b) valid = false;
                }
                float s = valid ? (smS[r][lane] * qscale) : -1e38f;
                float row_max = simd_max(s);
                float m_old = sm_m[r];
                float m_new = max(m_old, row_max);
                float alpha = (m_old > -1e30f && m_new > -1e30f) ? exp2(m_old - m_new) : 0.0f;
                float pv = (valid && m_new > -1e30f) ? exp2(s - m_new) : 0.0f;
                float row_l = simd_sum(pv);
                smP[r][lane] = (bfloat)pv;
                smO[r][lane]       *= alpha;
                smO[r][lane + 32u] *= alpha;
                smO[r][lane + 64u] *= alpha;
                smO[r][lane + 96u] *= alpha;
                if (lane == 0u) { sm_l[r] = sm_l[r] * alpha + row_l; sm_m[r] = m_new; }
            } else {
                smP[r][lane] = (bfloat)0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (kvr < tile_cnt) {
            uint ki = kp + kvr;
            device const bfloat* vptr;
            if (ki < ctx_cnt0) {
                uint slot = (p_min0 + ki) % p.kv_capacity;
                vptr = v_cache + (kh_base + (uint64_t)slot) * 128ull + kvc;
            } else {
                uint jb = ki - ctx_cnt0;
                vptr = v_blk + ((uint64_t)jb * p.HK + kh) * 128ull + kvc;
            }
            *(threadgroup ulong2*)&smKV[kvr][kvc]       = *(device const ulong2*)(vptr);
            *(threadgroup ulong2*)&smKV[kvr][kvc + 8u]  = *(device const ulong2*)(vptr + 8u);
            *(threadgroup ulong2*)&smKV[kvr][kvc + 16u] = *(device const ulong2*)(vptr + 16u);
            *(threadgroup ulong2*)&smKV[kvr][kvc + 24u] = *(device const ulong2*)(vptr + 24u);
        } else {
            *(threadgroup ulong2*)&smKV[kvr][kvc]       = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[kvr][kvc + 8u]  = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[kvr][kvc + 16u] = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[kvr][kvc + 24u] = ulong2(0ull);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tV0 = tKV.slice(0, 0);
        auto tV1 = tKV.slice(64, 0);
        auto tO0 = tO.slice(0, 0);
        auto tO1 = tO.slice(64, 0);
        op_pv.run(tP, tV0, tO0);
        op_pv.run(tP, tV1, tO1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0u; i < 4u; ++i) {
        uint r = sg * 4u + i;
        if (r < q_cnt) {
            uint b = b_base + (r / gqa);
            uint qh = kh * gqa + (r % gqa);
            uint64_t idx = ((uint64_t)split * p.B + b) * p.HQ + qh;
            float l_val = sm_l[r];
            float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
            device float* dst = partial_o + idx * 128ull;
            dst[lane]       = smO[r][lane]       * inv_l;
            dst[lane + 32u] = smO[r][lane + 32u] * inv_l;
            dst[lane + 64u] = smO[r][lane + 64u] * inv_l;
            dst[lane + 96u] = smO[r][lane + 96u] * inv_l;
            if (lane == 0u) partial_ml[idx] = float2(sm_m[r], l_val);
        }
    }
}

// Batched multi-slot NAX split-K DFlash2 attention (p._p0 holds num_splits!)
// Grid: (HK, num_blocks * ceil(block_size/2), num_splits), tg = (128, 1, 1)
kernel void draft_qwen3_attn_d128_batched_nax_splitk(
    device const bfloat* Q             [[buffer(0)]],
    device const bfloat* k_cache_base  [[buffer(1)]],
    device const bfloat* v_cache_base  [[buffer(2)]],
    device const bfloat* k_blk         [[buffer(3)]],
    device const bfloat* v_blk         [[buffer(4)]],
    device float* partial_o            [[buffer(5)]],
    device float2* partial_ml          [[buffer(6)]],
    constant DraftBatchedAttnParams& p [[buffer(7)]],
    uint3 tgid                         [[threadgroup_position_in_grid]],
    uint tid                           [[thread_index_in_threadgroup]],
    uint sg                            [[simdgroup_index_in_threadgroup]],
    uint lane                          [[thread_index_in_simdgroup]]
) {
    uint kh = tgid.x;
    uint tiles_per_blk = (p.block_size + 1u) >> 1;
    uint blk = tgid.y / tiles_per_blk;
    uint b_in_base = (tgid.y - blk * tiles_per_blk) * 2u;
    uint split = tgid.z;
    if (kh >= p.HK || blk >= p.num_blocks || b_in_base >= p.block_size) return;

    uint num_splits = p._p0;
    uint B_total = p.num_blocks * p.block_size;
    uint blk_tok_base = blk * p.block_size;
    uint b_base = blk_tok_base + b_in_base;
    uint gqa = p.HQ / p.HK;
    uint q_cnt = min(2u, p.block_size - b_in_base) * gqa;

    uint slot_id = p.slot_ids[blk];
    uint ctx_len = p.ctx_lens[blk];
    uint64_t slot_elems = (uint64_t)p.HK * (uint64_t)p.kv_capacity * 128ull;
    device const bfloat* k_cache = k_cache_base + (uint64_t)slot_id * slot_elems;
    device const bfloat* v_cache = v_cache_base + (uint64_t)slot_id * slot_elems;

    uint q_pos_min = ctx_len + b_in_base;
    uint p_min0 = (q_pos_min + 1u > p.window_size) ? (q_pos_min + 1u - p.window_size) : 0u;
    if (p_min0 > ctx_len) p_min0 = ctx_len;
    uint ctx_cnt0 = ctx_len - p_min0;
    uint total_k = ctx_cnt0 + p.block_size;

    uint chunk = (total_k + num_splits - 1u) / num_splits;
    uint k_start = min(split * chunk, total_k);
    uint k_end   = min((split + 1u) * chunk, total_k);

    if (k_start >= k_end) {
        for (uint r = tid; r < q_cnt; r += 128u) {
            uint b = b_base + (r / gqa);
            uint qh = kh * gqa + (r % gqa);
            uint64_t idx = ((uint64_t)split * B_total + b) * p.HQ + qh;
            partial_ml[idx] = float2(-INFINITY, 0.0f);
        }
        return;
    }

    threadgroup bfloat smQ[16][128];
    threadgroup bfloat smKV[32][128];
    threadgroup float  smS[16][32];
    threadgroup bfloat smP[16][32];
    threadgroup float smO[16][128];
    threadgroup float sm_m[16];
    threadgroup float sm_l[16];

    uint qr = tid >> 3;
    uint qc = (tid & 7u) << 4;
    if (qr < q_cnt) {
        uint b = b_base + (qr / gqa);
        uint qh = kh * gqa + (qr % gqa);
        device const bfloat* qp = Q + ((uint64_t)b * p.HQ + qh) * 128ull + qc;
        *(threadgroup ulong2*)&smQ[qr][qc]      = *(device const ulong2*)(qp);
        *(threadgroup ulong2*)&smQ[qr][qc + 8u] = *(device const ulong2*)(qp + 8u);
    } else {
        *(threadgroup ulong2*)&smQ[qr][qc]      = ulong2(0ull);
        *(threadgroup ulong2*)&smQ[qr][qc + 8u] = ulong2(0ull);
    }
    for (uint j = 0u; j < 16u; ++j) smO[qr][qc + j] = 0.0f;
    if (tid < 16u) { sm_m[tid] = -1e38f; sm_l[tid] = 0.0f; }

    constexpr auto desc_qk = matmul2d_descriptor(16, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto desc_pv = matmul2d_descriptor(16, 64, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<4>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<4>> op_pv;

    auto tQ  = tensor<threadgroup bfloat, extents<int32_t, 128, 16>, tensor_inline>(&smQ[0][0], extents<int32_t, 128, 16>());
    auto tKV = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(&smKV[0][0], extents<int32_t, 128, 32>());
    auto tS  = tensor<threadgroup float,  extents<int32_t, 32, 16>,  tensor_inline>(&smS[0][0], extents<int32_t, 32, 16>());
    auto tP  = tensor<threadgroup bfloat, extents<int32_t, 32, 16>,  tensor_inline>(&smP[0][0], extents<int32_t, 32, 16>());
    auto tO  = tensor<threadgroup float,  extents<int32_t, 128, 16>, tensor_inline>(&smO[0][0], extents<int32_t, 128, 16>());

    constexpr float LOG2E = 1.4426950408889634f;
    float qscale = p.attn_scale * LOG2E;

    uint kvr = tid >> 2;
    uint kvc = (tid & 3u) << 5;
    uint64_t kh_base = (uint64_t)kh * (uint64_t)p.kv_capacity;

    for (uint kp = k_start; kp < k_end; kp += 32u) {
        uint tile_cnt = min(32u, k_end - kp);
        if (kvr < tile_cnt) {
            uint ki = kp + kvr;
            device const bfloat* kptr;
            if (ki < ctx_cnt0) {
                uint slot = (p_min0 + ki) % p.kv_capacity;
                kptr = k_cache + (kh_base + (uint64_t)slot) * 128ull + kvc;
            } else {
                uint jb = blk_tok_base + (ki - ctx_cnt0);
                kptr = k_blk + ((uint64_t)jb * p.HK + kh) * 128ull + kvc;
            }
            *(threadgroup ulong2*)&smKV[kvr][kvc]       = *(device const ulong2*)(kptr);
            *(threadgroup ulong2*)&smKV[kvr][kvc + 8u]  = *(device const ulong2*)(kptr + 8u);
            *(threadgroup ulong2*)&smKV[kvr][kvc + 16u] = *(device const ulong2*)(kptr + 16u);
            *(threadgroup ulong2*)&smKV[kvr][kvc + 24u] = *(device const ulong2*)(kptr + 24u);
        } else {
            *(threadgroup ulong2*)&smKV[kvr][kvc]       = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[kvr][kvc + 8u]  = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[kvr][kvc + 16u] = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[kvr][kvc + 24u] = ulong2(0ull);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        op_qk.run(tQ, tKV, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool need_win_mask = (kp < p.block_size);
        for (uint i = 0u; i < 4u; ++i) {
            uint r = sg * 4u + i;
            if (r < q_cnt) {
                bool valid = (lane < tile_cnt);
                if (need_win_mask && valid) {
                    uint b_in = b_in_base + (r / gqa);
                    uint q_pos = ctx_len + b_in;
                    uint p_min_b = (q_pos + 1u > p.window_size) ? (q_pos + 1u - p.window_size) : 0u;
                    if (p_min_b > ctx_len) p_min_b = ctx_len;
                    uint ki = kp + lane;
                    if (ki < ctx_cnt0 && (p_min0 + ki) < p_min_b) valid = false;
                }
                float s = valid ? (smS[r][lane] * qscale) : -1e38f;
                float row_max = simd_max(s);
                float m_old = sm_m[r];
                float m_new = max(m_old, row_max);
                float alpha = (m_old > -1e30f && m_new > -1e30f) ? exp2(m_old - m_new) : 0.0f;
                float pv = (valid && m_new > -1e30f) ? exp2(s - m_new) : 0.0f;
                float row_l = simd_sum(pv);
                smP[r][lane] = (bfloat)pv;
                smO[r][lane]       *= alpha;
                smO[r][lane + 32u] *= alpha;
                smO[r][lane + 64u] *= alpha;
                smO[r][lane + 96u] *= alpha;
                if (lane == 0u) { sm_l[r] = sm_l[r] * alpha + row_l; sm_m[r] = m_new; }
            } else {
                smP[r][lane] = (bfloat)0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (kvr < tile_cnt) {
            uint ki = kp + kvr;
            device const bfloat* vptr;
            if (ki < ctx_cnt0) {
                uint slot = (p_min0 + ki) % p.kv_capacity;
                vptr = v_cache + (kh_base + (uint64_t)slot) * 128ull + kvc;
            } else {
                uint jb = blk_tok_base + (ki - ctx_cnt0);
                vptr = v_blk + ((uint64_t)jb * p.HK + kh) * 128ull + kvc;
            }
            *(threadgroup ulong2*)&smKV[kvr][kvc]       = *(device const ulong2*)(vptr);
            *(threadgroup ulong2*)&smKV[kvr][kvc + 8u]  = *(device const ulong2*)(vptr + 8u);
            *(threadgroup ulong2*)&smKV[kvr][kvc + 16u] = *(device const ulong2*)(vptr + 16u);
            *(threadgroup ulong2*)&smKV[kvr][kvc + 24u] = *(device const ulong2*)(vptr + 24u);
        } else {
            *(threadgroup ulong2*)&smKV[kvr][kvc]       = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[kvr][kvc + 8u]  = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[kvr][kvc + 16u] = ulong2(0ull);
            *(threadgroup ulong2*)&smKV[kvr][kvc + 24u] = ulong2(0ull);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto tV0 = tKV.slice(0, 0);
        auto tV1 = tKV.slice(64, 0);
        auto tO0 = tO.slice(0, 0);
        auto tO1 = tO.slice(64, 0);
        op_pv.run(tP, tV0, tO0);
        op_pv.run(tP, tV1, tO1);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint i = 0u; i < 4u; ++i) {
        uint r = sg * 4u + i;
        if (r < q_cnt) {
            uint b = b_base + (r / gqa);
            uint qh = kh * gqa + (r % gqa);
            uint64_t idx = ((uint64_t)split * B_total + b) * p.HQ + qh;
            float l_val = sm_l[r];
            float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
            device float* dst = partial_o + idx * 128ull;
            dst[lane]       = smO[r][lane]       * inv_l;
            dst[lane + 32u] = smO[r][lane + 32u] * inv_l;
            dst[lane + 64u] = smO[r][lane + 64u] * inv_l;
            dst[lane + 96u] = smO[r][lane + 96u] * inv_l;
            if (lane == 0u) partial_ml[idx] = float2(sm_m[r], l_val);
        }
    }
}

// Shared split-K reduce -> out[B, HQ, 128] bf16 (grid = (HQ, B, 1), tg = (32, 1, 1))
kernel void draft_qwen3_attn_d128_nax_reduce(
    device const float* partial_o   [[buffer(0)]],
    device const float2* partial_ml [[buffer(1)]],
    device bfloat* out              [[buffer(2)]],
    constant DraftAttnNaxParams& p  [[buffer(3)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint qh = tgid.x;
    uint b  = tgid.y;
    if (qh >= p.HQ || b >= p.B) return;

    float m_max = -INFINITY;
    for (uint s = 0u; s < p.num_splits; ++s) {
        float2 ml = partial_ml[((uint64_t)s * p.B + b) * p.HQ + qh];
        if (ml.y > 0.0f) m_max = max(m_max, ml.x);
    }
    float l_sum = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (uint s = 0u; s < p.num_splits; ++s) {
        uint64_t idx = ((uint64_t)s * p.B + b) * p.HQ + qh;
        float2 ml = partial_ml[idx];
        if (ml.y > 0.0f) {
            float w = ml.y * exp2(ml.x - m_max);
            l_sum += w;
            device const float* po = partial_o + idx * 128ull;
            o0 = fma(w, po[lane],       o0);
            o1 = fma(w, po[lane + 32u], o1);
            o2 = fma(w, po[lane + 64u], o2);
            o3 = fma(w, po[lane + 96u], o3);
        }
    }
    float finv = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    uint64_t q_off = ((uint64_t)b * p.HQ + qh) * 128ull;
    out[q_off + lane]       = (bfloat)(o0 * finv);
    out[q_off + lane + 32u] = (bfloat)(o1 * finv);
    out[q_off + lane + 64u] = (bfloat)(o2 * finv);
    out[q_off + lane + 96u] = (bfloat)(o3 * finv);
}
