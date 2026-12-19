const std = @import("std");
pub const metal = @import("metal.zig");
pub const constants = @import("constants.zig");
pub const tiger = @import("tiger.zig");

// ============================================================================
// Parameter structs matching Metal shader layouts (extern struct = C ABI)
// ============================================================================

pub const GemvParams = extern struct {
    M: u32,
    N: u32,
    K: u32,
    group_size: u32 = 0, // FP8: 0=per-row, >0=group; NVFP4: bit0=per-row scale2
};

pub const MoeParams = extern struct {
    M: u32,
    N: u32,
    K: u32,
    top_k: u32 = constants.TOP_K,
    group_size: u32 = 0,
    _pad: u32 = 0,
};

pub const LmHeadParams = extern struct {
    M: u32,
    V_local: u32,
    K: u32,
    group_size: u32 = 0,
    output_multiplier: f32 = constants.OUTPUT_MULTIPLIER,
    softcap: f32 = constants.FINAL_LOGIT_SOFTCAP,
};

pub const TopKParams = extern struct {
    M: u32,
    V_local: u32,
    vocab_offset: u32,
    k_out: u32 = 64,
};

pub const TopKEntry = extern struct {
    logit: f32,
    token_id: u32,
};

pub const LocalTopKOutput = extern struct {
    max_logit: f32,
    sum_exp: f32,
    count: u32,
    _pad: u32,
    entries: [64]TopKEntry,
};

pub const EmbedNormParams = extern struct {
    B: u32,
    D: u32 = constants.HIDDEN_SIZE,
    rms_eps: f32 = constants.RMS_NORM_EPS,
    pre_eps: f32 = constants.RMS_NORM_EPS,
    do_pre_norm: u32 = 1,
    _pad: u32 = 0,
};

pub const QkNormRopeParams = extern struct {
    B: u32,
    HQ: u32,
    HK: u32,
    D: u32 = constants.HEAD_DIM,
    pos_offset: u32,
    kv_capacity: u32,
    use_rope: u32,
    is_sliding: u32,
    kv_mode: u32,
    eps: f32 = constants.RMS_NORM_EPS,
    query_scale: f32 = constants.QK_SCALE_FACTOR,
    log2_base: f32 = @as(f32, @floatCast(@log2(@as(f64, constants.ROPE_THETA)))),
};

pub const FlashDecodeParams = extern struct {
    B: u32,
    HQ: u32,
    HK: u32,
    D: u32 = constants.HEAD_DIM,
    pos_offset: u32,
    window_size: u32 = constants.SLIDING_WINDOW,
    kv_capacity: u32,
    is_sliding: u32,
    kv_mode: u32,
    num_splits: u32 = 1,
    gate_row_stride: u32,
    gate_col_offset: u32,
    attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(constants.HEAD_DIM))),
    rms_eps: f32 = constants.RMS_NORM_EPS,
};

pub const NormAddNormParams = extern struct {
    B: u32,
    D: u32 = constants.HIDDEN_SIZE,
    post_eps: f32 = constants.POST_NORM_EPS,
    pre_eps: f32 = constants.RMS_NORM_EPS,
    flags: u32 = 0, // bit 0 = POST_SCALE, bit 1 = HAS_NEXT_NORM
    _pad: u32 = 0,
};

pub const RouterGemvParams = extern struct {
    B: u32,
    E: u32 = constants.NUM_EXPERTS,
    K: u32 = constants.HIDDEN_SIZE,
    _pad: u32 = 0,
};

pub const ExpertRoutingParams = extern struct {
    B: u32,
    E: u32 = constants.NUM_EXPERTS,
    top_k: u32 = constants.TOP_K,
    multiplier: f32 = constants.OUTPUT_MULTIPLIER,
    eps: f32 = constants.ROUTER_SCORE_EPS,
    route_scale: f32 = constants.ROUTED_SCALING_FACTOR,
};

pub const PostExpertCombineParams = extern struct {
    B: u32,
    K: u32 = constants.TOP_K,
    D: u32 = constants.MOE_HIDDEN_SIZE,
    eps: f32 = constants.POST_NORM_EPS,
};

pub const RmsNormParams = extern struct {
    B: u32,
    D: u32,
    eps: f32 = constants.RMS_NORM_EPS,
    _pad: u32 = 0,
};

pub const GemmNaxParams = extern struct {
    M: i32,
    N: i32,
    K: i32,
    _pad: i32 = 0,
};

pub const CastParams = extern struct {
    total_elems: u32,
    _p0: u32 = 0,
    _p1: u32 = 0,
    _p2: u32 = 0,
};

pub const FlashPrefillParams = extern struct {
    B: u32,
    HQ: u32,
    HK: u32,
    D: u32 = constants.HEAD_DIM,
    pos_offset: u32,
    window_size: u32 = constants.SLIDING_WINDOW,
    kv_capacity: u32,
    is_sliding: u32,
    kv_mode: u32,
    gate_row_stride: u32,
    gate_col_offset: u32,
    attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(constants.HEAD_DIM))),
    rms_eps: f32 = constants.RMS_NORM_EPS,
    _pad: u32 = 0,
};

pub const QkNormRopePagedParams = extern struct {
    B: u32,
    HQ: u32,
    HK: u32,
    D: u32 = constants.HEAD_DIM,
    pos_offset: u32 = 0,
    kv_capacity: u32,
    use_rope: u32,
    is_sliding: u32,
    kv_mode: u32,
    max_pages_per_seq: u32,
    single_slot_id: u32 = 0,
    batched_pos: u32 = 0,
    eps: f32 = constants.RMS_NORM_EPS,
    query_scale: f32 = constants.QK_SCALE_FACTOR,
    log2_base: f32 = @as(f32, @floatCast(@log2(@as(f64, constants.ROPE_THETA)))),
    _pad: u32 = 0,
};

pub const FlashDecodePagedParams = extern struct {
    B: u32,
    HQ: u32,
    HK: u32,
    D: u32 = constants.HEAD_DIM,
    pos_offset: u32 = 0,
    window_size: u32 = constants.SLIDING_WINDOW,
    kv_capacity: u32,
    is_sliding: u32,
    kv_mode: u32,
    num_splits: u32 = 1,
    gate_row_stride: u32,
    gate_col_offset: u32,
    max_pages_per_seq: u32,
    single_slot_id: u32 = 0,
    batched_pos: u32 = 0,
    _pad: u32 = 0,
    attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(constants.HEAD_DIM))),
    rms_eps: f32 = constants.RMS_NORM_EPS,
};

pub const FlashPrefillPagedParams = extern struct {
    B: u32,
    HQ: u32,
    HK: u32,
    D: u32 = constants.HEAD_DIM,
    pos_offset: u32,
    window_size: u32 = constants.SLIDING_WINDOW,
    kv_capacity: u32,
    is_sliding: u32,
    kv_mode: u32,
    gate_row_stride: u32,
    gate_col_offset: u32,
    max_pages_per_seq: u32,
    slot_id: u32 = 0,
    _pad: u32 = 0,
    attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(constants.HEAD_DIM))),
    rms_eps: f32 = constants.RMS_NORM_EPS,
};

pub const MoeBucketParams = extern struct {
    total_routes: u32,
    num_experts: u32 = constants.NUM_EXPERTS,
};

pub const MoeBucketCompactParams = extern struct {
    total_routes: u32,
    num_experts: u32 = constants.NUM_EXPERTS,
    grid_x_gu: u32,
    grid_x_dn: u32,
};

pub const MOE_COMPACT_FLAG: u32 = 0x8000_0000;

pub const MoePrefillParams = extern struct {
    B: u32,
    N: u32,
    K: u32,
    top_k: u32 = constants.TOP_K,
    num_experts: u32 = constants.NUM_EXPERTS,
    group_size: u32 = 0,
};

pub const FlashDecodeV2Params = extern struct {
    B: u32,
    HQ: u32,
    HK: u32,
    D: u32 = constants.HEAD_DIM,
    pos_offset: u32 = 0,
    window_size: u32 = constants.SLIDING_WINDOW,
    kv_capacity: u32,
    is_sliding: u32,
    kv_mode: u32,
    num_splits: u32 = 1,
    gate_row_stride: u32,
    gate_col_offset: u32,
    max_pages_per_seq: u32 = 0, // 0 = linear, >0 = paged
    single_slot_id: u32 = 0,
    batched_pos: u32 = 0,
    use_tree_mask: u32 = 0,
    attn_scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(constants.HEAD_DIM))),
    rms_eps: f32 = constants.RMS_NORM_EPS,
    tree_masks: [16]u16 = @splat(0xFFFF),
    pos_deltas: [16]u8 = .{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 },
};

pub const QkNormRopeTreeParams = extern struct {
    B: u32,
    HQ: u32,
    HK: u32,
    D: u32 = constants.HEAD_DIM,
    pos_offset: u32,
    kv_capacity: u32,
    use_rope: u32,
    is_sliding: u32,
    kv_mode: u32,
    max_pages_per_seq: u32 = 0,
    single_slot_id: u32 = 0,
    _pad: u32 = 0,
    eps: f32 = constants.RMS_NORM_EPS,
    query_scale: f32 = constants.QK_SCALE_FACTOR,
    log2_base: f32 = @as(f32, @floatCast(@log2(@as(f64, constants.ROPE_THETA)))),
    _pad2: u32 = 0,
    pos_deltas: [16]u8 = .{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 },
};

pub const CompactKvTreeParams = extern struct {
    count: u32,
    HK: u32,
    pos_offset: u32,
    kv_capacity: u32,
    is_sliding: u32,
    kv_mode: u32,
    max_pages_per_seq: u32 = 0,
    slot_id: u32 = 0,
    src_nodes: [16]u8 = .{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 },
};

pub inline fn kvModeToU32(mode: constants.KvMode) u32 {
    return switch (mode) {
        .bf16 => 0,
        .fp8 => 1,
        .q4 => 2,
    };
}

inline fn ceilDiv(a: u32, b: u32) u32 {
    return (a + b - 1) / b;
}

// ============================================================================
// KernelSet — All Metal 4.1 Language Pipelines + Reusable ArgTable & Dispatch
// ============================================================================

pub const KernelSet = struct {
    // Decode GEMV / MoE / LM Head
    gemv_bf16: metal.Pipeline,
    gemv_fp8: metal.Pipeline,
    gemv_nvfp4: metal.Pipeline,
    gemv_bf16_b1: metal.Pipeline,
    gemv_fp8_b1: metal.Pipeline,
    gemv_nvfp4_b1: metal.Pipeline,
    gemv_bf16_mb: metal.Pipeline,
    gemv_fp8_mb: metal.Pipeline,
    gemv_nvfp4_mb: metal.Pipeline,
    moe_gate_up_swiglu_nvfp4: metal.Pipeline,
    moe_down_nvfp4: metal.Pipeline,
    moe_gate_up_swiglu_nvfp4_v2: metal.Pipeline,
    moe_down_nvfp4_v2: metal.Pipeline,
    moe_gate_up_swiglu_bf16: metal.Pipeline,
    moe_down_bf16: metal.Pipeline,
    moe_gate_up_swiglu_fp8: metal.Pipeline,
    moe_down_fp8: metal.Pipeline,
    moe_verify_gate_up_swiglu_nvfp4: metal.Pipeline,
    moe_verify_down_nvfp4: metal.Pipeline,
    moe_verify_gate_up_swiglu_bf16: metal.Pipeline,
    moe_verify_down_bf16: metal.Pipeline,
    lm_head_sharded_bf16: metal.Pipeline,
    lm_head_sharded_fp8: metal.Pipeline,
    lm_head_sharded_nvfp4: metal.Pipeline,
    lm_head_sharded_bf16_b1: metal.Pipeline,
    lm_head_sharded_fp8_b1: metal.Pipeline,
    lm_head_sharded_nvfp4_b1: metal.Pipeline,
    topk_reduce_local: metal.Pipeline,

    // Muse Spark fused ops & FlashDecoding
    embed_tokens_norm: metal.Pipeline,
    qk_norm_rope_kv_store: metal.Pipeline,
    qk_norm_rope_kv_store_paged: metal.Pipeline,
    flash_decode_gqa_gate: metal.Pipeline,
    flash_decode_gqa_gate_paged: metal.Pipeline,
    flash_decode_splitk: metal.Pipeline,
    flash_decode_splitk_paged: metal.Pipeline,
    flash_decode_reduce_gate: metal.Pipeline,
    norm_add_norm: metal.Pipeline,
    router_gemv_f32: metal.Pipeline,
    router_gemv_f32_b1: metal.Pipeline,
    expert_routing: metal.Pipeline,
    post_expert_norm_combine: metal.Pipeline,
    rms_norm_bf16: metal.Pipeline,
    rms_norm_f32_to_bf16: metal.Pipeline,

    // Prefill NAX GEMM, FlashPrefill & Batched MoE
    gemm_bf16_nax: metal.Pipeline,
    gemm_bf16_to_f32_nax: metal.Pipeline,
    bf16_to_fp16_vec: metal.Pipeline,
    gemm_bf16_nax_small: metal.Pipeline,
    gemm_fp8_nax_small: metal.Pipeline,
    gemm_bf16_nax_v2: metal.Pipeline,
    gemm_fp8_nax: metal.Pipeline,
    gemm_nvfp4_nax: metal.Pipeline,
    flash_prefill_gqa_gate: metal.Pipeline,
    flash_prefill_gqa_gate_v2: metal.Pipeline,
    flash_prefill_gqa_gate_paged: metal.Pipeline,
    moe_build_expert_buckets: metal.Pipeline,
    moe_build_expert_buckets_compact: metal.Pipeline,
    moe_prefill_gate_up_swiglu_nvfp4: metal.Pipeline,
    moe_prefill_gate_up_swiglu_nvfp4_v2: metal.Pipeline,
    moe_prefill_down_nvfp4: metal.Pipeline,
    moe_prefill_gate_up_swiglu_bf16: metal.Pipeline,
    moe_prefill_down_bf16: metal.Pipeline,
    moe_prefill_gate_up_swiglu_fp8: metal.Pipeline,
    moe_prefill_down_fp8: metal.Pipeline,

    // Phase 7 Metal 4.1 Kernels (P7-L1, P7-L2, P7-L3, P7-L5, P7-L6, P7-L8)
    gemv_bf16_v3: metal.Pipeline,
    gemv_fp8_v3: metal.Pipeline,
    lm_head_sharded_bf16_v3: metal.Pipeline,
    lm_head_sharded_fp8_v3: metal.Pipeline,
    moe_verify_gate_up_swiglu_nvfp4_v3: metal.Pipeline,
    moe_verify_down_nvfp4_v3: metal.Pipeline,
    moe_verify_gate_up_swiglu_bf16_v3: metal.Pipeline,
    moe_verify_down_bf16_v3: metal.Pipeline,
    moe_gate_up_swiglu_nvfp4_fused: metal.Pipeline,
    moe_verify_gate_up_swiglu_nvfp4_fused: metal.Pipeline,
    moe_gate_up_swiglu_bf16_fused: metal.Pipeline,
    moe_verify_gate_up_swiglu_bf16_fused: metal.Pipeline,
    moe_prefill_gate_up_swiglu_nvfp4_bm64: metal.Pipeline,
    moe_prefill_down_nvfp4_bm64: metal.Pipeline,
    moe_prefill_gate_up_swiglu_nvfp4_fused: metal.Pipeline,
    moe_prefill_gate_up_swiglu_nvfp4_bm64_fused: metal.Pipeline,
    moe_prefill_gate_up_swiglu_bf16_fused: metal.Pipeline,
    flash_decode_gqa_gate_v2: metal.Pipeline,
    flash_decode_splitk_v2: metal.Pipeline,
    flash_decode_shared_kv_v2: metal.Pipeline,
    qk_norm_rope_kv_store_tree: metal.Pipeline,
    compact_kv_tree_path: metal.Pipeline,
    // Phase 8 NAX lm_head pipelines (P8-L2)
    lm_head_sharded_bf16_nax: metal.Pipeline,
    lm_head_sharded_bf16_nax32: metal.Pipeline,
    lm_head_sharded_fp8_nax: metal.Pipeline,
    lm_head_sharded_fp8_nax32: metal.Pipeline,
    // Phase 11 Lever P11-L2: UltraFusion dual-die GPU first-touch page striper
    gpu_first_touch_pages: metal.Pipeline,
    // Phase 12 Lever P12-L1: High-occupancy striped small-batch BF16 NAX (M=9..63)
    gemm_bf16_nax_16x32: metal.Pipeline,
    gemm_bf16_nax_32x32: metal.Pipeline,
    gemm_fp8_nax_32x32: metal.Pipeline,
    gemm_nvfp4_nax_32x64: metal.Pipeline,
    lm_head_sharded_nvfp4_nax16: metal.Pipeline,
    lm_head_sharded_nvfp4_nax32: metal.Pipeline,
    router_gemm_f32_nax: metal.Pipeline,
    flash_decode_nax_splitk: metal.Pipeline,
    // Phase 14 Lever P14-L4: Split-K=2 NAX (M=9..32 on N<=5120, K>=8192)
    gemm_bf16_nax_16x32_sk2: metal.Pipeline,
    gemm_bf16_nax_32x32_sk2: metal.Pipeline,
    reduce_sk2_f32_to_bf16: metal.Pipeline,
    // Phase 18+: Split-K=4 BF16 NAX (ALL 4 dense projections) + zero-spill M=8 2R GEMV
    gemm_bf16_nax_16x64_sk4: metal.Pipeline,
    gemm_bf16_nax_32x64_sk4: metal.Pipeline,
    reduce_sk4_f32_to_bf16: metal.Pipeline,
    gemv_bf16_m8_2r: metal.Pipeline,
    gemv_nvfp4_m8_2r_h: metal.Pipeline,
    // Phase 15 Lever P15-L1/L2: Flat tile-parallel MoE prefill + 5-bar FlashPrefill v3 + 2-SG NVFP4 NAX 16x32
    moe_build_work_tiles: metal.Pipeline,
    moe_prefill_gate_up_swiglu_nvfp4_bm64_flat: metal.Pipeline,
    moe_prefill_down_nvfp4_bm64_flat: metal.Pipeline,
    flash_prefill_gqa_gate_v3: metal.Pipeline,
    flash_prefill_gqa_gate_paged_v3: metal.Pipeline,
    gemm_nvfp4_nax_16x32: metal.Pipeline,
    gemm_nvfp4_nax_32x32: metal.Pipeline,
    // Move 37 R2: Direct-Gather BM=128 Ws[64*136] 8-SG NVFP4 & BF16 MoE + BQ=64 BK=64 Direct-KV FlashPrefill v4
    moe_build_work_tiles_128: metal.Pipeline,
    moe_prefill_gate_up_swiglu_nvfp4_seg128: metal.Pipeline,
    moe_prefill_down_nvfp4_seg128: metal.Pipeline,
    moe_prefill_gate_up_swiglu_bf16_seg128: metal.Pipeline,
    moe_prefill_down_bf16_seg128: metal.Pipeline,
    flash_prefill_gqa_gate_v4: metal.Pipeline,
    flash_prefill_gqa_gate_paged_v4: metal.Pipeline,
    // Move 37 Whole-Expert EP=2 (8x less MoE RDMA + 2x fewer active experts/Mac + contiguous SSD loads!)
    moe_build_expert_buckets_ep: metal.Pipeline,
    moe_build_expert_buckets_ep_compact: metal.Pipeline,
    post_expert_norm_combine_ep: metal.Pipeline,

    // Metal 4 argument table ring (4 disjoint slots matching CMD_RING=4 for race-free submitAsync!)
    at_ring: [4]metal.ArgTable,
    at_idx: usize = 0,
    at: metal.ArgTable,
    nax_simd_width: u32,

    pub fn rotateArgTable(self: *KernelSet) void {
        self.at_idx = (self.at_idx + 1) & 3;
        self.at = self.at_ring[self.at_idx];
    }

    pub fn init(ctx: *metal.Context) !KernelSet {
        return initWithOptions(ctx, false);
    }

    pub fn initWithOptions(ctx: *metal.Context, precise_norms: bool) !KernelSet {
        var at_ring: [4]metal.ArgTable = undefined;
        var at_built: usize = 0;
        errdefer for (0..at_built) |i| at_ring[i].deinit();
        for (0..4) |i| {
            at_ring[i] = try ctx.argTable(16);
            at_built += 1;
        }
        const at = at_ring[0];

        const p_gemv_bf16 = try ctx.pipeline("gemv_bf16");
        errdefer p_gemv_bf16.deinit();
        const p_gemv_fp8 = try ctx.pipeline("gemv_fp8");
        errdefer p_gemv_fp8.deinit();
        const p_gemv_nvfp4 = try ctx.pipeline("gemv_nvfp4");
        errdefer p_gemv_nvfp4.deinit();
        const p_gemv_bf16_b1 = try ctx.pipeline("gemv_bf16_b1");
        errdefer p_gemv_bf16_b1.deinit();
        const p_gemv_fp8_b1 = try ctx.pipeline("gemv_fp8_b1");
        errdefer p_gemv_fp8_b1.deinit();
        const p_gemv_nvfp4_b1 = try ctx.pipeline("gemv_nvfp4_b1");
        errdefer p_gemv_nvfp4_b1.deinit();
        const p_gemv_bf16_mb = try ctx.pipeline("gemv_bf16_mb");
        errdefer p_gemv_bf16_mb.deinit();
        const p_gemv_fp8_mb = try ctx.pipeline("gemv_fp8_mb");
        errdefer p_gemv_fp8_mb.deinit();
        const p_gemv_nvfp4_mb = try ctx.pipeline("gemv_nvfp4_mb");
        errdefer p_gemv_nvfp4_mb.deinit();
        const p_moe_gu_nvfp4 = try ctx.pipeline("moe_gate_up_swiglu_nvfp4");
        errdefer p_moe_gu_nvfp4.deinit();
        const p_moe_d_nvfp4 = try ctx.pipeline("moe_down_nvfp4");
        errdefer p_moe_d_nvfp4.deinit();
        const p_moe_gu_nvfp4_v2 = try ctx.pipeline("moe_gate_up_swiglu_nvfp4_v2");
        errdefer p_moe_gu_nvfp4_v2.deinit();
        const p_moe_d_nvfp4_v2 = try ctx.pipeline("moe_down_nvfp4_v2");
        errdefer p_moe_d_nvfp4_v2.deinit();
        const p_moe_gu_bf16 = try ctx.pipeline("moe_gate_up_swiglu_bf16");
        errdefer p_moe_gu_bf16.deinit();
        const p_moe_d_bf16 = try ctx.pipeline("moe_down_bf16");
        errdefer p_moe_d_bf16.deinit();
        const p_moe_gu_fp8 = try ctx.pipeline("moe_gate_up_swiglu_fp8");
        errdefer p_moe_gu_fp8.deinit();
        const p_moe_d_fp8 = try ctx.pipeline("moe_down_fp8");
        errdefer p_moe_d_fp8.deinit();
        const p_mv_gu_nvfp4 = try ctx.pipeline("moe_verify_gate_up_swiglu_nvfp4");
        errdefer p_mv_gu_nvfp4.deinit();
        const p_mv_d_nvfp4 = try ctx.pipeline("moe_verify_down_nvfp4");
        errdefer p_mv_d_nvfp4.deinit();
        const p_mv_gu_bf16 = try ctx.pipeline("moe_verify_gate_up_swiglu_bf16");
        errdefer p_mv_gu_bf16.deinit();
        const p_mv_d_bf16 = try ctx.pipeline("moe_verify_down_bf16");
        errdefer p_mv_d_bf16.deinit();
        const p_lm_bf16 = try ctx.pipeline("lm_head_sharded_bf16");
        errdefer p_lm_bf16.deinit();
        const p_lm_fp8 = try ctx.pipeline("lm_head_sharded_fp8");
        errdefer p_lm_fp8.deinit();
        const p_lm_nvfp4 = try ctx.pipeline("lm_head_sharded_nvfp4");
        errdefer p_lm_nvfp4.deinit();
        const p_lm_bf16_b1 = try ctx.pipeline("lm_head_sharded_bf16_b1");
        errdefer p_lm_bf16_b1.deinit();
        const p_lm_fp8_b1 = try ctx.pipeline("lm_head_sharded_fp8_b1");
        errdefer p_lm_fp8_b1.deinit();
        const p_lm_nvfp4_b1 = try ctx.pipeline("lm_head_sharded_nvfp4_b1");
        errdefer p_lm_nvfp4_b1.deinit();
        const p_topk = try ctx.pipeline("topk_reduce_local");
        errdefer p_topk.deinit();

        const p_embed = try ctx.pipeline(if (precise_norms) "embed_tokens_norm_precise" else "embed_tokens_norm");
        errdefer p_embed.deinit();
        const p_qk = try ctx.pipeline(if (precise_norms) "qk_norm_rope_kv_store_precise" else "qk_norm_rope_kv_store");
        errdefer p_qk.deinit();
        const p_qk_paged = try ctx.pipeline(if (precise_norms) "qk_norm_rope_kv_store_paged_precise" else "qk_norm_rope_kv_store_paged");
        errdefer p_qk_paged.deinit();
        const p_fd_single = try ctx.pipeline(if (precise_norms) "flash_decode_gqa_gate_precise" else "flash_decode_gqa_gate");
        errdefer p_fd_single.deinit();
        const p_fd_single_paged = try ctx.pipeline(if (precise_norms) "flash_decode_gqa_gate_paged_precise" else "flash_decode_gqa_gate_paged");
        errdefer p_fd_single_paged.deinit();
        const p_fd_splitk = try ctx.pipeline(if (precise_norms) "flash_decode_splitk_precise" else "flash_decode_splitk");
        errdefer p_fd_splitk.deinit();
        const p_fd_splitk_paged = try ctx.pipeline(if (precise_norms) "flash_decode_splitk_paged_precise" else "flash_decode_splitk_paged");
        errdefer p_fd_splitk_paged.deinit();
        const p_fd_reduce = try ctx.pipeline(if (precise_norms) "flash_decode_reduce_gate_precise" else "flash_decode_reduce_gate");
        errdefer p_fd_reduce.deinit();
        const p_nan = try ctx.pipeline(if (precise_norms) "norm_add_norm_precise" else "norm_add_norm");
        errdefer p_nan.deinit();
        const p_router = try ctx.pipeline(if (precise_norms) "router_gemv_f32_precise" else "router_gemv_f32");
        errdefer p_router.deinit();
        const p_router_b1 = try ctx.pipeline(if (precise_norms) "router_gemv_f32_b1_precise" else "router_gemv_f32_b1");
        errdefer p_router_b1.deinit();
        const p_routing = try ctx.pipeline(if (precise_norms) "expert_routing_precise" else "expert_routing");
        errdefer p_routing.deinit();
        const p_post_exp = try ctx.pipeline(if (precise_norms) "post_expert_norm_combine_precise" else "post_expert_norm_combine");
        errdefer p_post_exp.deinit();
        const p_rms_bf16 = try ctx.pipeline(if (precise_norms) "rms_norm_bf16_precise" else "rms_norm_bf16");
        errdefer p_rms_bf16.deinit();
        const p_rms_f32 = try ctx.pipeline(if (precise_norms) "rms_norm_f32_to_bf16_precise" else "rms_norm_f32_to_bf16");
        errdefer p_rms_f32.deinit();

        const p_gemm_bf16 = try ctx.pipeline("gemm_bf16_nax");
        errdefer p_gemm_bf16.deinit();
        const p_gemm_f32 = try ctx.pipeline("gemm_bf16_to_f32_nax");
        errdefer p_gemm_f32.deinit();
        const p_bf16_to_fp16 = try ctx.pipeline("bf16_to_fp16_vec");
        errdefer p_bf16_to_fp16.deinit();
        const p_gemm_bf16_small = try ctx.pipeline("gemm_bf16_nax_small");
        errdefer p_gemm_bf16_small.deinit();
        const p_gemm_fp8_small = try ctx.pipeline("gemm_fp8_nax_small");
        errdefer p_gemm_fp8_small.deinit();
        const p_gemm_bf16_v2 = try ctx.pipeline("gemm_bf16_nax_v2");
        errdefer p_gemm_bf16_v2.deinit();
        const p_gemm_fp8 = try ctx.pipeline("gemm_fp8_nax");
        errdefer p_gemm_fp8.deinit();
        const p_gemm_nvfp4 = try ctx.pipeline("gemm_nvfp4_nax");
        errdefer p_gemm_nvfp4.deinit();
        const p_fp = try ctx.pipeline("flash_prefill_gqa_gate");
        errdefer p_fp.deinit();
        const p_fp_v2 = try ctx.pipeline("flash_prefill_gqa_gate_v2");
        errdefer p_fp_v2.deinit();
        const p_fp_paged = try ctx.pipeline("flash_prefill_gqa_gate_paged");
        errdefer p_fp_paged.deinit();
        const p_buckets = try ctx.pipeline("moe_build_expert_buckets");
        errdefer p_buckets.deinit();
        const p_buckets_compact = try ctx.pipeline("moe_build_expert_buckets_compact");
        errdefer p_buckets_compact.deinit();
        const p_mp_gu_nvfp4 = try ctx.pipeline("moe_prefill_gate_up_swiglu_nvfp4");
        errdefer p_mp_gu_nvfp4.deinit();
        const p_mp_gu_nvfp4_v2 = try ctx.pipeline("moe_prefill_gate_up_swiglu_nvfp4_v2");
        errdefer p_mp_gu_nvfp4_v2.deinit();
        const p_mp_d_nvfp4 = try ctx.pipeline("moe_prefill_down_nvfp4");
        errdefer p_mp_d_nvfp4.deinit();
        const p_mp_gu_bf16 = try ctx.pipeline("moe_prefill_gate_up_swiglu_bf16");
        errdefer p_mp_gu_bf16.deinit();
        const p_mp_d_bf16 = try ctx.pipeline("moe_prefill_down_bf16");
        errdefer p_mp_d_bf16.deinit();
        const p_mp_gu_fp8 = try ctx.pipeline("moe_prefill_gate_up_swiglu_fp8");
        errdefer p_mp_gu_fp8.deinit();
        const p_mp_d_fp8 = try ctx.pipeline("moe_prefill_down_fp8");
        errdefer p_mp_d_fp8.deinit();

        const p_gemv_bf16_v3 = try ctx.pipeline("gemv_bf16_v3");
        errdefer p_gemv_bf16_v3.deinit();
        const p_gemv_fp8_v3 = try ctx.pipeline("gemv_fp8_v3");
        errdefer p_gemv_fp8_v3.deinit();
        const p_lm_bf16_v3 = try ctx.pipeline("lm_head_sharded_bf16_v3");
        errdefer p_lm_bf16_v3.deinit();
        const p_lm_fp8_v3 = try ctx.pipeline("lm_head_sharded_fp8_v3");
        errdefer p_lm_fp8_v3.deinit();
        const p_mv_gu_nvfp4_v3 = try ctx.pipeline("moe_verify_gate_up_swiglu_nvfp4_v3");
        errdefer p_mv_gu_nvfp4_v3.deinit();
        const p_mv_d_nvfp4_v3 = try ctx.pipeline("moe_verify_down_nvfp4_v3");
        errdefer p_mv_d_nvfp4_v3.deinit();
        const p_mv_gu_bf16_v3 = try ctx.pipeline("moe_verify_gate_up_swiglu_bf16_v3");
        errdefer p_mv_gu_bf16_v3.deinit();
        const p_mv_d_bf16_v3 = try ctx.pipeline("moe_verify_down_bf16_v3");
        errdefer p_mv_d_bf16_v3.deinit();
        const p_moe_gu_nvfp4_f = try ctx.pipeline("moe_gate_up_swiglu_nvfp4_fused");
        errdefer p_moe_gu_nvfp4_f.deinit();
        const p_mv_gu_nvfp4_f = try ctx.pipeline("moe_verify_gate_up_swiglu_nvfp4_fused");
        errdefer p_mv_gu_nvfp4_f.deinit();
        const p_moe_gu_bf16_f = try ctx.pipeline("moe_gate_up_swiglu_bf16_fused");
        errdefer p_moe_gu_bf16_f.deinit();
        const p_mv_gu_bf16_f = try ctx.pipeline("moe_verify_gate_up_swiglu_bf16_fused");
        errdefer p_mv_gu_bf16_f.deinit();
        const p_mp_gu_nvfp4_bm64 = try ctx.pipeline("moe_prefill_gate_up_swiglu_nvfp4_bm64");
        errdefer p_mp_gu_nvfp4_bm64.deinit();
        const p_mp_d_nvfp4_bm64 = try ctx.pipeline("moe_prefill_down_nvfp4_bm64");
        errdefer p_mp_d_nvfp4_bm64.deinit();
        const p_mp_gu_nvfp4_f = try ctx.pipeline("moe_prefill_gate_up_swiglu_nvfp4_fused");
        errdefer p_mp_gu_nvfp4_f.deinit();
        const p_mp_gu_nvfp4_bm64_f = try ctx.pipeline("moe_prefill_gate_up_swiglu_nvfp4_bm64_fused");
        errdefer p_mp_gu_nvfp4_bm64_f.deinit();
        const p_mp_gu_bf16_f = try ctx.pipeline("moe_prefill_gate_up_swiglu_bf16_fused");
        errdefer p_mp_gu_bf16_f.deinit();
        const p_fd_v2 = try ctx.pipeline(if (precise_norms) "flash_decode_gqa_gate_v2_precise" else "flash_decode_gqa_gate_v2");
        errdefer p_fd_v2.deinit();
        const p_fd_splitk_v2 = try ctx.pipeline(if (precise_norms) "flash_decode_splitk_v2_precise" else "flash_decode_splitk_v2");
        errdefer p_fd_splitk_v2.deinit();
        const p_fd_shared_v2 = try ctx.pipeline(if (precise_norms) "flash_decode_shared_kv_v2_precise" else "flash_decode_shared_kv_v2");
        errdefer p_fd_shared_v2.deinit();
        const p_qk_tree = try ctx.pipeline(if (precise_norms) "qk_norm_rope_kv_store_tree_precise" else "qk_norm_rope_kv_store_tree");
        errdefer p_qk_tree.deinit();
        const p_compact_kv = try ctx.pipeline(if (precise_norms) "compact_kv_tree_path_precise" else "compact_kv_tree_path");
        errdefer p_compact_kv.deinit();
        const p_lm_bf16_nax = try ctx.pipeline("lm_head_sharded_bf16_nax");
        errdefer p_lm_bf16_nax.deinit();
        const p_lm_bf16_nax32 = try ctx.pipeline("lm_head_sharded_bf16_nax32");
        errdefer p_lm_bf16_nax32.deinit();
        const p_lm_fp8_nax = try ctx.pipeline("lm_head_sharded_fp8_nax");
        errdefer p_lm_fp8_nax.deinit();
        const p_lm_fp8_nax32 = try ctx.pipeline("lm_head_sharded_fp8_nax32");
        errdefer p_lm_fp8_nax32.deinit();
        const p_first_touch = try ctx.pipeline("gpu_first_touch_pages");
        errdefer p_first_touch.deinit();
        const p_bf16_16x32 = try ctx.pipeline("gemm_bf16_nax_16x32");
        errdefer p_bf16_16x32.deinit();
        const p_bf16_32x32 = try ctx.pipeline("gemm_bf16_nax_32x32");
        errdefer p_bf16_32x32.deinit();
        const p_fp8_32x32 = try ctx.pipeline("gemm_fp8_nax_32x32");
        errdefer p_fp8_32x32.deinit();
        const p_nvfp4_32x64 = try ctx.pipeline("gemm_nvfp4_nax_32x64");
        errdefer p_nvfp4_32x64.deinit();
        const p_lm_nvfp4_nax16 = try ctx.pipeline("lm_head_sharded_nvfp4_nax16");
        errdefer p_lm_nvfp4_nax16.deinit();
        const p_lm_nvfp4_nax32 = try ctx.pipeline("lm_head_sharded_nvfp4_nax32");
        errdefer p_lm_nvfp4_nax32.deinit();
        const p_router_nax = try ctx.pipeline("router_gemm_f32_nax");
        errdefer p_router_nax.deinit();
        const p_fd_nax = try ctx.pipeline("flash_decode_nax_splitk");
        errdefer p_fd_nax.deinit();
        const p_bf16_16x32_sk2 = try ctx.pipeline("gemm_bf16_nax_16x32_sk2");
        errdefer p_bf16_16x32_sk2.deinit();
        const p_bf16_32x32_sk2 = try ctx.pipeline("gemm_bf16_nax_32x32_sk2");
        errdefer p_bf16_32x32_sk2.deinit();
        const p_red_sk2 = try ctx.pipeline("reduce_sk2_f32_to_bf16");
        errdefer p_red_sk2.deinit();
        const p_bf16_16x64_sk4 = try ctx.pipeline("gemm_bf16_nax_16x64_sk4");
        errdefer p_bf16_16x64_sk4.deinit();
        const p_bf16_32x64_sk4 = try ctx.pipeline("gemm_bf16_nax_32x64_sk4");
        errdefer p_bf16_32x64_sk4.deinit();
        const p_red_sk4 = try ctx.pipeline("reduce_sk4_f32_to_bf16");
        errdefer p_red_sk4.deinit();
        const p_gemv_bf16_m8_2r = try ctx.pipeline("gemv_bf16_m8_2r");
        errdefer p_gemv_bf16_m8_2r.deinit();
        const p_gemv_nvfp4_m8_2r_h = try ctx.pipeline("gemv_nvfp4_m8_2r_h");
        errdefer p_gemv_nvfp4_m8_2r_h.deinit();
        const p_wt = try ctx.pipeline("moe_build_work_tiles");
        errdefer p_wt.deinit();
        const p_mp_gu_flat = try ctx.pipeline("moe_prefill_gate_up_swiglu_nvfp4_bm64_flat");
        errdefer p_mp_gu_flat.deinit();
        const p_mp_dn_flat = try ctx.pipeline("moe_prefill_down_nvfp4_bm64_flat");
        errdefer p_mp_dn_flat.deinit();
        const p_fp_v3 = try ctx.pipeline("flash_prefill_gqa_gate_v3");
        errdefer p_fp_v3.deinit();
        const p_fp_pg_v3 = try ctx.pipeline("flash_prefill_gqa_gate_paged_v3");
        errdefer p_fp_pg_v3.deinit();
        const p_nvfp4_16x32 = try ctx.pipeline("gemm_nvfp4_nax_16x32");
        errdefer p_nvfp4_16x32.deinit();
        const p_nvfp4_32x32 = try ctx.pipeline("gemm_nvfp4_nax_32x32");
        errdefer p_nvfp4_32x32.deinit();
        const p_wt128 = try ctx.pipeline("moe_build_work_tiles_128");
        errdefer p_wt128.deinit();
        const p_mp_gu_nv_s128 = try ctx.pipeline("moe_prefill_gate_up_swiglu_nvfp4_seg128");
        errdefer p_mp_gu_nv_s128.deinit();
        const p_mp_dn_nv_s128 = try ctx.pipeline("moe_prefill_down_nvfp4_seg128");
        errdefer p_mp_dn_nv_s128.deinit();
        const p_mp_gu_bf_s128 = try ctx.pipeline("moe_prefill_gate_up_swiglu_bf16_seg128");
        errdefer p_mp_gu_bf_s128.deinit();
        const p_mp_dn_bf_s128 = try ctx.pipeline("moe_prefill_down_bf16_seg128");
        errdefer p_mp_dn_bf_s128.deinit();
        const p_fp_v4 = try ctx.pipeline("flash_prefill_gqa_gate_v4");
        errdefer p_fp_v4.deinit();
        const p_fp_pg_v4 = try ctx.pipeline("flash_prefill_gqa_gate_paged_v4");
        errdefer p_fp_pg_v4.deinit();
        const p_mb_ep = try ctx.pipeline("moe_build_expert_buckets_ep");
        const p_mb_ep_c = try ctx.pipeline("moe_build_expert_buckets_ep_compact");
        errdefer p_mb_ep.deinit();
        const p_post_ep = try ctx.pipeline("post_expert_norm_combine_ep");
        errdefer p_post_ep.deinit();

        const sw = p_gemm_bf16.simdWidth();

        return .{
            .gemv_bf16 = p_gemv_bf16,
            .gemv_fp8 = p_gemv_fp8,
            .gemv_nvfp4 = p_gemv_nvfp4,
            .gemv_bf16_b1 = p_gemv_bf16_b1,
            .gemv_fp8_b1 = p_gemv_fp8_b1,
            .gemv_nvfp4_b1 = p_gemv_nvfp4_b1,
            .gemv_bf16_mb = p_gemv_bf16_mb,
            .gemv_fp8_mb = p_gemv_fp8_mb,
            .gemv_nvfp4_mb = p_gemv_nvfp4_mb,
            .moe_gate_up_swiglu_nvfp4 = p_moe_gu_nvfp4,
            .moe_down_nvfp4 = p_moe_d_nvfp4,
            .moe_gate_up_swiglu_nvfp4_v2 = p_moe_gu_nvfp4_v2,
            .moe_down_nvfp4_v2 = p_moe_d_nvfp4_v2,
            .moe_gate_up_swiglu_bf16 = p_moe_gu_bf16,
            .moe_down_bf16 = p_moe_d_bf16,
            .moe_gate_up_swiglu_fp8 = p_moe_gu_fp8,
            .moe_down_fp8 = p_moe_d_fp8,
            .moe_verify_gate_up_swiglu_nvfp4 = p_mv_gu_nvfp4,
            .moe_verify_down_nvfp4 = p_mv_d_nvfp4,
            .moe_verify_gate_up_swiglu_bf16 = p_mv_gu_bf16,
            .moe_verify_down_bf16 = p_mv_d_bf16,
            .lm_head_sharded_bf16 = p_lm_bf16,
            .lm_head_sharded_fp8 = p_lm_fp8,
            .lm_head_sharded_nvfp4 = p_lm_nvfp4,
            .lm_head_sharded_bf16_b1 = p_lm_bf16_b1,
            .lm_head_sharded_fp8_b1 = p_lm_fp8_b1,
            .lm_head_sharded_nvfp4_b1 = p_lm_nvfp4_b1,
            .topk_reduce_local = p_topk,
            .embed_tokens_norm = p_embed,
            .qk_norm_rope_kv_store = p_qk,
            .qk_norm_rope_kv_store_paged = p_qk_paged,
            .flash_decode_gqa_gate = p_fd_single,
            .flash_decode_gqa_gate_paged = p_fd_single_paged,
            .flash_decode_splitk = p_fd_splitk,
            .flash_decode_splitk_paged = p_fd_splitk_paged,
            .flash_decode_reduce_gate = p_fd_reduce,
            .norm_add_norm = p_nan,
            .router_gemv_f32 = p_router,
            .router_gemv_f32_b1 = p_router_b1,
            .expert_routing = p_routing,
            .post_expert_norm_combine = p_post_exp,
            .rms_norm_bf16 = p_rms_bf16,
            .rms_norm_f32_to_bf16 = p_rms_f32,
            .gemm_bf16_nax = p_gemm_bf16,
            .gemm_bf16_to_f32_nax = p_gemm_f32,
            .bf16_to_fp16_vec = p_bf16_to_fp16,
            .gemm_bf16_nax_small = p_gemm_bf16_small,
            .gemm_fp8_nax_small = p_gemm_fp8_small,
            .gemm_bf16_nax_v2 = p_gemm_bf16_v2,
            .gemm_fp8_nax = p_gemm_fp8,
            .gemm_nvfp4_nax = p_gemm_nvfp4,
            .flash_prefill_gqa_gate = p_fp,
            .flash_prefill_gqa_gate_v2 = p_fp_v2,
            .flash_prefill_gqa_gate_paged = p_fp_paged,
            .moe_build_expert_buckets = p_buckets,
            .moe_build_expert_buckets_compact = p_buckets_compact,
            .moe_prefill_gate_up_swiglu_nvfp4 = p_mp_gu_nvfp4,
            .moe_prefill_gate_up_swiglu_nvfp4_v2 = p_mp_gu_nvfp4_v2,
            .moe_prefill_down_nvfp4 = p_mp_d_nvfp4,
            .moe_prefill_gate_up_swiglu_bf16 = p_mp_gu_bf16,
            .moe_prefill_down_bf16 = p_mp_d_bf16,
            .moe_prefill_gate_up_swiglu_fp8 = p_mp_gu_fp8,
            .moe_prefill_down_fp8 = p_mp_d_fp8,
            .gemv_bf16_v3 = p_gemv_bf16_v3,
            .gemv_fp8_v3 = p_gemv_fp8_v3,
            .lm_head_sharded_bf16_v3 = p_lm_bf16_v3,
            .lm_head_sharded_fp8_v3 = p_lm_fp8_v3,
            .moe_verify_gate_up_swiglu_nvfp4_v3 = p_mv_gu_nvfp4_v3,
            .moe_verify_down_nvfp4_v3 = p_mv_d_nvfp4_v3,
            .moe_verify_gate_up_swiglu_bf16_v3 = p_mv_gu_bf16_v3,
            .moe_verify_down_bf16_v3 = p_mv_d_bf16_v3,
            .moe_gate_up_swiglu_nvfp4_fused = p_moe_gu_nvfp4_f,
            .moe_verify_gate_up_swiglu_nvfp4_fused = p_mv_gu_nvfp4_f,
            .moe_gate_up_swiglu_bf16_fused = p_moe_gu_bf16_f,
            .moe_verify_gate_up_swiglu_bf16_fused = p_mv_gu_bf16_f,
            .moe_prefill_gate_up_swiglu_nvfp4_bm64 = p_mp_gu_nvfp4_bm64,
            .moe_prefill_down_nvfp4_bm64 = p_mp_d_nvfp4_bm64,
            .moe_prefill_gate_up_swiglu_nvfp4_fused = p_mp_gu_nvfp4_f,
            .moe_prefill_gate_up_swiglu_nvfp4_bm64_fused = p_mp_gu_nvfp4_bm64_f,
            .moe_prefill_gate_up_swiglu_bf16_fused = p_mp_gu_bf16_f,
            .flash_decode_gqa_gate_v2 = p_fd_v2,
            .flash_decode_splitk_v2 = p_fd_splitk_v2,
            .flash_decode_shared_kv_v2 = p_fd_shared_v2,
            .qk_norm_rope_kv_store_tree = p_qk_tree,
            .compact_kv_tree_path = p_compact_kv,
            .lm_head_sharded_bf16_nax = p_lm_bf16_nax,
            .lm_head_sharded_bf16_nax32 = p_lm_bf16_nax32,
            .lm_head_sharded_fp8_nax = p_lm_fp8_nax,
            .lm_head_sharded_fp8_nax32 = p_lm_fp8_nax32,
            .gpu_first_touch_pages = p_first_touch,
            .gemm_bf16_nax_16x32 = p_bf16_16x32,
            .gemm_bf16_nax_32x32 = p_bf16_32x32,
            .gemm_fp8_nax_32x32 = p_fp8_32x32,
            .gemm_nvfp4_nax_32x64 = p_nvfp4_32x64,
            .lm_head_sharded_nvfp4_nax16 = p_lm_nvfp4_nax16,
            .lm_head_sharded_nvfp4_nax32 = p_lm_nvfp4_nax32,
            .router_gemm_f32_nax = p_router_nax,
            .flash_decode_nax_splitk = p_fd_nax,
            .gemm_bf16_nax_16x32_sk2 = p_bf16_16x32_sk2,
            .gemm_bf16_nax_32x32_sk2 = p_bf16_32x32_sk2,
            .reduce_sk2_f32_to_bf16 = p_red_sk2,
            .gemm_bf16_nax_16x64_sk4 = p_bf16_16x64_sk4,
            .gemm_bf16_nax_32x64_sk4 = p_bf16_32x64_sk4,
            .reduce_sk4_f32_to_bf16 = p_red_sk4,
            .gemv_bf16_m8_2r = p_gemv_bf16_m8_2r,
            .gemv_nvfp4_m8_2r_h = p_gemv_nvfp4_m8_2r_h,
            .moe_build_work_tiles = p_wt,
            .moe_prefill_gate_up_swiglu_nvfp4_bm64_flat = p_mp_gu_flat,
            .moe_prefill_down_nvfp4_bm64_flat = p_mp_dn_flat,
            .flash_prefill_gqa_gate_v3 = p_fp_v3,
            .flash_prefill_gqa_gate_paged_v3 = p_fp_pg_v3,
            .gemm_nvfp4_nax_16x32 = p_nvfp4_16x32,
            .gemm_nvfp4_nax_32x32 = p_nvfp4_32x32,
            .moe_build_work_tiles_128 = p_wt128,
            .moe_prefill_gate_up_swiglu_nvfp4_seg128 = p_mp_gu_nv_s128,
            .moe_prefill_down_nvfp4_seg128 = p_mp_dn_nv_s128,
            .moe_prefill_gate_up_swiglu_bf16_seg128 = p_mp_gu_bf_s128,
            .moe_prefill_down_bf16_seg128 = p_mp_dn_bf_s128,
            .flash_prefill_gqa_gate_v4 = p_fp_v4,
            .flash_prefill_gqa_gate_paged_v4 = p_fp_pg_v4,
            .moe_build_expert_buckets_ep = p_mb_ep,
            .moe_build_expert_buckets_ep_compact = p_mb_ep_c,
            .post_expert_norm_combine_ep = p_post_ep,
            .at_ring = at_ring,
            .at_idx = 0,
            .at = at,
            .nax_simd_width = sw,
        };
    }

    pub fn deinit(self: *KernelSet) void {
        self.gemv_bf16.deinit();
        self.gemv_fp8.deinit();
        self.gemv_nvfp4.deinit();
        self.gemv_bf16_b1.deinit();
        self.gemv_fp8_b1.deinit();
        self.gemv_nvfp4_b1.deinit();
        self.gemv_bf16_mb.deinit();
        self.gemv_fp8_mb.deinit();
        self.gemv_nvfp4_mb.deinit();
        self.moe_gate_up_swiglu_nvfp4.deinit();
        self.moe_down_nvfp4.deinit();
        self.moe_gate_up_swiglu_nvfp4_v2.deinit();
        self.moe_down_nvfp4_v2.deinit();
        self.moe_gate_up_swiglu_bf16.deinit();
        self.moe_down_bf16.deinit();
        self.moe_gate_up_swiglu_fp8.deinit();
        self.moe_down_fp8.deinit();
        self.moe_verify_gate_up_swiglu_nvfp4.deinit();
        self.moe_verify_down_nvfp4.deinit();
        self.moe_verify_gate_up_swiglu_bf16.deinit();
        self.moe_verify_down_bf16.deinit();
        self.lm_head_sharded_bf16.deinit();
        self.lm_head_sharded_fp8.deinit();
        self.lm_head_sharded_nvfp4.deinit();
        self.lm_head_sharded_bf16_b1.deinit();
        self.lm_head_sharded_fp8_b1.deinit();
        self.lm_head_sharded_nvfp4_b1.deinit();
        self.topk_reduce_local.deinit();
        self.embed_tokens_norm.deinit();
        self.qk_norm_rope_kv_store.deinit();
        self.qk_norm_rope_kv_store_paged.deinit();
        self.flash_decode_gqa_gate.deinit();
        self.flash_decode_gqa_gate_paged.deinit();
        self.flash_decode_splitk.deinit();
        self.flash_decode_splitk_paged.deinit();
        self.flash_decode_reduce_gate.deinit();
        self.norm_add_norm.deinit();
        self.router_gemv_f32.deinit();
        self.router_gemv_f32_b1.deinit();
        self.expert_routing.deinit();
        self.post_expert_norm_combine.deinit();
        self.rms_norm_bf16.deinit();
        self.rms_norm_f32_to_bf16.deinit();
        self.gemm_bf16_nax.deinit();
        self.gemm_bf16_to_f32_nax.deinit();
        self.bf16_to_fp16_vec.deinit();
        self.gemm_bf16_nax_small.deinit();
        self.gemm_fp8_nax_small.deinit();
        self.gemm_bf16_nax_v2.deinit();
        self.gemm_fp8_nax.deinit();
        self.gemm_nvfp4_nax.deinit();
        self.flash_prefill_gqa_gate.deinit();
        self.flash_prefill_gqa_gate_v2.deinit();
        self.flash_prefill_gqa_gate_paged.deinit();
        self.moe_build_expert_buckets.deinit();
        self.moe_build_expert_buckets_compact.deinit();
        self.moe_prefill_gate_up_swiglu_nvfp4.deinit();
        self.moe_prefill_gate_up_swiglu_nvfp4_v2.deinit();
        self.moe_prefill_down_nvfp4.deinit();
        self.moe_prefill_gate_up_swiglu_bf16.deinit();
        self.moe_prefill_down_bf16.deinit();
        self.moe_prefill_gate_up_swiglu_fp8.deinit();
        self.moe_prefill_down_fp8.deinit();
        self.gemv_bf16_v3.deinit();
        self.gemv_fp8_v3.deinit();
        self.lm_head_sharded_bf16_v3.deinit();
        self.lm_head_sharded_fp8_v3.deinit();
        self.moe_verify_gate_up_swiglu_nvfp4_v3.deinit();
        self.moe_verify_down_nvfp4_v3.deinit();
        self.moe_verify_gate_up_swiglu_bf16_v3.deinit();
        self.moe_verify_down_bf16_v3.deinit();
        self.moe_gate_up_swiglu_nvfp4_fused.deinit();
        self.moe_verify_gate_up_swiglu_nvfp4_fused.deinit();
        self.moe_gate_up_swiglu_bf16_fused.deinit();
        self.moe_verify_gate_up_swiglu_bf16_fused.deinit();
        self.moe_prefill_gate_up_swiglu_nvfp4_bm64.deinit();
        self.moe_prefill_down_nvfp4_bm64.deinit();
        self.moe_prefill_gate_up_swiglu_nvfp4_fused.deinit();
        self.moe_prefill_gate_up_swiglu_nvfp4_bm64_fused.deinit();
        self.moe_prefill_gate_up_swiglu_bf16_fused.deinit();
        self.flash_decode_gqa_gate_v2.deinit();
        self.flash_decode_splitk_v2.deinit();
        self.flash_decode_shared_kv_v2.deinit();
        self.qk_norm_rope_kv_store_tree.deinit();
        self.compact_kv_tree_path.deinit();
        self.lm_head_sharded_bf16_nax.deinit();
        self.lm_head_sharded_bf16_nax32.deinit();
        self.lm_head_sharded_fp8_nax.deinit();
        self.lm_head_sharded_fp8_nax32.deinit();
        self.gpu_first_touch_pages.deinit();
        self.gemm_bf16_nax_16x32.deinit();
        self.gemm_bf16_nax_32x32.deinit();
        self.gemm_fp8_nax_32x32.deinit();
        self.gemm_nvfp4_nax_32x64.deinit();
        self.lm_head_sharded_nvfp4_nax16.deinit();
        self.lm_head_sharded_nvfp4_nax32.deinit();
        self.router_gemm_f32_nax.deinit();
        self.flash_decode_nax_splitk.deinit();
        self.gemm_bf16_nax_16x32_sk2.deinit();
        self.gemm_bf16_nax_32x32_sk2.deinit();
        self.reduce_sk2_f32_to_bf16.deinit();
        self.gemm_bf16_nax_16x64_sk4.deinit();
        self.gemm_bf16_nax_32x64_sk4.deinit();
        self.reduce_sk4_f32_to_bf16.deinit();
        self.gemv_bf16_m8_2r.deinit();
        self.gemv_nvfp4_m8_2r_h.deinit();
        self.moe_build_work_tiles.deinit();
        self.moe_prefill_gate_up_swiglu_nvfp4_bm64_flat.deinit();
        self.moe_prefill_down_nvfp4_bm64_flat.deinit();
        self.flash_prefill_gqa_gate_v3.deinit();
        self.flash_prefill_gqa_gate_paged_v3.deinit();
        self.gemm_nvfp4_nax_16x32.deinit();
        self.gemm_nvfp4_nax_32x32.deinit();
        self.moe_build_work_tiles_128.deinit();
        self.moe_prefill_gate_up_swiglu_nvfp4_seg128.deinit();
        self.moe_prefill_down_nvfp4_seg128.deinit();
        self.moe_prefill_gate_up_swiglu_bf16_seg128.deinit();
        self.moe_prefill_down_bf16_seg128.deinit();
        self.flash_prefill_gqa_gate_v4.deinit();
        self.flash_prefill_gqa_gate_paged_v4.deinit();
        self.moe_build_expert_buckets_ep.deinit();
        self.moe_build_expert_buckets_ep_compact.deinit();
        self.post_expert_norm_combine_ep.deinit();
        for (self.at_ring) |at_slot| at_slot.deinit();
    }

    pub const FirstTouchParams = extern struct {
        num_u64: u64,
        num_pages: u32,
        num_tgs: u32,
    };

    pub fn dispatchFirstTouchPages(self: *const KernelSet, ctx: *metal.Context, slab_addr: u64, slab_bytes: usize) void {
        if (slab_bytes < 8) return;
        const num_u64: u64 = @intCast(slab_bytes / 8);
        const num_pages: u32 = @intCast((slab_bytes + 16383) / 16384);
        const num_tgs: u32 = ceilDiv(num_pages, 256);
        const params = FirstTouchParams{
            .num_u64 = num_u64,
            .num_pages = num_pages,
            .num_tgs = num_tgs,
        };
        const p_addr = ctx.pushConstants(FirstTouchParams, &params);
        self.at.setAddr(0, slab_addr);
        self.at.setAddr(1, p_addr);
        ctx.setPipeline(self.gpu_first_touch_pages);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(num_tgs, 1, 1, 256, 1, 1);
    }

    // ------------------------------------------------------------------------
    // Decode GEMV / Linear projections
    // ------------------------------------------------------------------------

    pub fn dispatchGemvBf16(
        self: *const KernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        w_addr: u64,
        y_addr: u64,
        M: u32,
        N: u32,
        K: u32,
    ) void {
        tiger.assertAlways(M > 0 and N > 0 and K > 0, "gemv_bf16 positive dims");
        const params = GemvParams{ .M = M, .N = N, .K = K };
        const p_addr = ctx.pushConstants(GemvParams, &params);
        self.at.setAddr(0, x_addr);
        self.at.setAddr(1, w_addr);
        self.at.setAddr(2, y_addr);
        self.at.setAddr(3, p_addr);
        ctx.setPipeline(self.gemv_bf16);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(N, 4), ceilDiv(M, 8), 1, 128, 1, 1);
    }

    pub fn dispatchGemvFp8(
        self: *const KernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        w_addr: u64,
        scales_addr: u64,
        y_addr: u64,
        M: u32,
        N: u32,
        K: u32,
        group_size: u32,
    ) void {
        tiger.assertAlways(M > 0 and N > 0 and K > 0, "gemv_fp8 positive dims");
        const params = GemvParams{ .M = M, .N = N, .K = K, .group_size = group_size };
        const p_addr = ctx.pushConstants(GemvParams, &params);
        self.at.setAddr(0, x_addr);
        self.at.setAddr(1, w_addr);
        self.at.setAddr(2, scales_addr);
        self.at.setAddr(3, y_addr);
        self.at.setAddr(4, p_addr);
        ctx.setPipeline(self.gemv_fp8);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(N, 4), ceilDiv(M, 8), 1, 128, 1, 1);
    }

    pub fn dispatchGemvNvfp4(
        self: *const KernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        w_addr: u64,
        scales_addr: u64,
        scale2_addr: u64,
        y_addr: u64,
        M: u32,
        N: u32,
        K: u32,
        per_row_scale2: bool,
    ) void {
        tiger.assertAlways(M > 0 and N > 0 and K > 0 and (K % 16 == 0), "gemv_nvfp4 valid dims");
        const params = GemvParams{ .M = M, .N = N, .K = K, .group_size = if (per_row_scale2) 1 else 0 };
        const p_addr = ctx.pushConstants(GemvParams, &params);
        self.at.setAddr(0, x_addr);
        self.at.setAddr(1, w_addr);
        self.at.setAddr(2, scales_addr);
        self.at.setAddr(3, scale2_addr);
        self.at.setAddr(4, y_addr);
        self.at.setAddr(5, p_addr);
        ctx.setPipeline(self.gemv_nvfp4);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(N, 4), ceilDiv(M, 8), 1, 128, 1, 1);
    }

    pub fn dispatchGemvBf16B1(
        self: *const KernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        w_addr: u64,
        y_addr: u64,
        N: u32,
        K: u32,
    ) void {
        tiger.assertAlways(N > 0 and K > 0, "gemv_bf16_b1 positive dims");
        const params = GemvParams{ .M = 1, .N = N, .K = K };
        const p_addr = ctx.pushConstants(GemvParams, &params);
        self.at.setAddr(0, x_addr);
        self.at.setAddr(1, w_addr);
        self.at.setAddr(2, y_addr);
        self.at.setAddr(3, p_addr);
        ctx.setPipeline(self.gemv_bf16_b1);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(N, 16), 1, 1, 128, 1, 1);
    }

    pub fn dispatchGemvFp8B1(
        self: *const KernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        w_addr: u64,
        scales_addr: u64,
        y_addr: u64,
        N: u32,
        K: u32,
        group_size: u32,
    ) void {
        tiger.assertAlways(N > 0 and K > 0, "gemv_fp8_b1 positive dims");
        const params = GemvParams{ .M = 1, .N = N, .K = K, .group_size = group_size };
        const p_addr = ctx.pushConstants(GemvParams, &params);
        self.at.setAddr(0, x_addr);
        self.at.setAddr(1, w_addr);
        self.at.setAddr(2, scales_addr);
        self.at.setAddr(3, y_addr);
        self.at.setAddr(4, p_addr);
        ctx.setPipeline(self.gemv_fp8_b1);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(N, 16), 1, 1, 128, 1, 1);
    }

    pub fn dispatchGemvNvfp4B1(
        self: *const KernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        w_addr: u64,
        scales_addr: u64,
        scale2_addr: u64,
        y_addr: u64,
        N: u32,
        K: u32,
        per_row_scale2: bool,
    ) void {
        tiger.assertAlways(N > 0 and K > 0 and (K % 16 == 0), "gemv_nvfp4_b1 valid dims");
        const params = GemvParams{ .M = 1, .N = N, .K = K, .group_size = if (per_row_scale2) 1 else 0 };
        const p_addr = ctx.pushConstants(GemvParams, &params);
        self.at.setAddr(0, x_addr);
        self.at.setAddr(1, w_addr);
        self.at.setAddr(2, scales_addr);
        self.at.setAddr(3, scale2_addr);
        self.at.setAddr(4, y_addr);
        self.at.setAddr(5, p_addr);
        ctx.setPipeline(self.gemv_nvfp4_b1);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(N, 4), 1, 1, 128, 1, 1);
    }

    pub fn dispatchGemvBf16Mb(
        self: *const KernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        w_addr: u64,
        y_addr: u64,
        M: u32,
        N: u32,
        K: u32,
    ) void {
        tiger.assertAlways(M > 0 and N > 0 and K > 0, "gemv_bf16_mb positive dims");
        const params = GemvParams{ .M = M, .N = N, .K = K };
        const p_addr = ctx.pushConstants(GemvParams, &params);
        self.at.setAddr(0, x_addr);
        self.at.setAddr(1, w_addr);
        self.at.setAddr(2, y_addr);
        self.at.setAddr(3, p_addr);
        if (M == 8 and (K & 7) == 0) {
            ctx.setPipeline(self.gemv_bf16_m8_2r);
            ctx.setArgTable(self.at);
            ctx.dispatchTg(ceilDiv(N, 4), 1, 1, 64, 1, 1);
            return;
        }
        ctx.setPipeline(self.gemv_bf16_mb);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(N, 4), ceilDiv(M, 8), 1, 128, 1, 1);
    }

    pub fn dispatchGemvFp8Mb(
        self: *const KernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        w_addr: u64,
        scales_addr: u64,
        y_addr: u64,
        M: u32,
        N: u32,
        K: u32,
        group_size: u32,
    ) void {
        tiger.assertAlways(M > 0 and N > 0 and K > 0, "gemv_fp8_mb positive dims");
        const params = GemvParams{ .M = M, .N = N, .K = K, .group_size = group_size };
        const p_addr = ctx.pushConstants(GemvParams, &params);
        self.at.setAddr(0, x_addr);
        self.at.setAddr(1, w_addr);
        self.at.setAddr(2, scales_addr);
        self.at.setAddr(3, y_addr);
        self.at.setAddr(4, p_addr);
        ctx.setPipeline(self.gemv_fp8_mb);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(N, 4), ceilDiv(M, 8), 1, 128, 1, 1);
    }

    pub fn dispatchGemvNvfp4Mb(
        self: *const KernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        w_addr: u64,
        scales_addr: u64,
        scale2_addr: u64,
        y_addr: u64,
        M: u32,
        N: u32,
        K: u32,
        per_row_scale2: bool,
    ) void {
        tiger.assertAlways(M > 0 and N > 0 and K > 0 and (K % 16 == 0), "gemv_nvfp4_mb valid dims");
        const params = GemvParams{ .M = M, .N = N, .K = K, .group_size = if (per_row_scale2) 1 else 0 };
        const p_addr = ctx.pushConstants(GemvParams, &params);
        self.at.setAddr(0, x_addr);
        self.at.setAddr(1, w_addr);
        self.at.setAddr(2, scales_addr);
        self.at.setAddr(3, scale2_addr);
        self.at.setAddr(4, y_addr);
        self.at.setAddr(5, p_addr);
        ctx.setPipeline(self.gemv_nvfp4_mb);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(N, 4), ceilDiv(M, 8), 1, 128, 1, 1);
    }

    pub fn dispatchGemvNvfp4M8Draft(
        self: *const KernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        w_addr: u64,
        scales_addr: u64,
        scale2_addr: u64,
        y_addr: u64,
        N: u32,
        K: u32,
        per_row_scale2: bool,
    ) void {
        tiger.assertAlways(N > 0 and K > 0 and (K % 16 == 0), "gemv_nvfp4_m8_2r_h valid dims");
        const params = GemvParams{ .M = 8, .N = N, .K = K, .group_size = if (per_row_scale2) 1 else 0 };
        const p_addr = ctx.pushConstants(GemvParams, &params);
        self.at.setAddr(0, x_addr);
        self.at.setAddr(1, w_addr);
        self.at.setAddr(2, scales_addr);
        self.at.setAddr(3, scale2_addr);
        self.at.setAddr(4, y_addr);
        self.at.setAddr(5, p_addr);
        ctx.setPipeline(self.gemv_nvfp4_m8_2r_h);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(N, 4), 1, 1, 64, 1, 1);
    }

    // ------------------------------------------------------------------------
    // Decode MoE (NVFP4 / BF16 / FP8)
    // ------------------------------------------------------------------------

    pub fn dispatchMoeGateUpSwigluNvfp4(
        self: *const KernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        inds_addr: u64,
        gate_w_addr: u64,
        gate_scales_addr: u64,
        gate_scale2_addr: u64,
        up_w_addr: u64,
        up_scales_addr: u64,
        up_scale2_addr: u64,
        mid_addr: u64,
        M: u32,
        N: u32,
        K: u32,
        top_k: u32,
    ) void {
        tiger.assertAlways(M > 0 and N > 0 and K > 0 and (K % 16 == 0) and top_k > 0, "moe_gu_nvfp4 dims");
        const params = MoeParams{ .M = M, .N = N, .K = K, .top_k = top_k };
        const p_addr = ctx.pushConstants(MoeParams, &params);
        self.at.setAddr(0, x_addr);
        self.at.setAddr(1, inds_addr);
        self.at.setAddr(2, gate_w_addr);
        self.at.setAddr(3, gate_scales_addr);
        self.at.setAddr(4, gate_scale2_addr);
        self.at.setAddr(5, up_w_addr);
        self.at.setAddr(6, up_scales_addr);
        self.at.setAddr(7, up_scale2_addr);
        self.at.setAddr(8, mid_addr);
        self.at.setAddr(9, p_addr);
        ctx.setPipeline(self.moe_gate_up_swiglu_nvfp4);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(N, 4), M * top_k, 1, 128, 1, 1);
    }

    pub fn dispatchMoeDownNvfp4(
        self: *const KernelSet,
        ctx: *metal.Context,
        mid_addr: u64,
        inds_addr: u64,
        down_w_addr: u64,
        down_scales_addr: u64,
        down_scale2_addr: u64,
        out_addr: u64,
        M: u32,
        N: u32,
        K: u32,
        top_k: u32,
    ) void {
        tiger.assertAlways(M > 0 and N > 0 and K > 0 and (K % 16 == 0) and top_k > 0, "moe_down_nvfp4 dims");
        const params = MoeParams{ .M = M, .N = N, .K = K, .top_k = top_k };
        const p_addr = ctx.pushConstants(MoeParams, &params);
        self.at.setAddr(0, mid_addr);
        self.at.setAddr(1, inds_addr);
        self.at.setAddr(2, down_w_addr);
        self.at.setAddr(3, down_scales_addr);
        self.at.setAddr(4, down_scale2_addr);
        self.at.setAddr(5, out_addr);
        self.at.setAddr(6, p_addr);
        ctx.setPipeline(self.moe_down_nvfp4);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(N, 4), M * top_k, 1, 128, 1, 1);
    }

    pub fn dispatchMoeGateUpSwigluNvfp4V2(
        self: *const KernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        inds_addr: u64,
        gate_w_addr: u64,
        gate_scales_addr: u64,
        gate_scale2_addr: u64,
        up_w_addr: u64,
        up_scales_addr: u64,
        up_scale2_addr: u64,
        mid_addr: u64,
        M: u32,
        N: u32,
        K: u32,
        top_k: u32,
    ) void {
        tiger.assertAlways(M > 0 and N > 0 and K > 0 and (K % 16 == 0) and top_k > 0, "moe_gu_nvfp4_v2 dims");
        const params = MoeParams{ .M = M, .N = N, .K = K, .top_k = top_k };
        const p_addr = ctx.pushConstants(MoeParams, &params);
        self.at.setAddr(0, x_addr);
        self.at.setAddr(1, inds_addr);
        self.at.setAddr(2, gate_w_addr);
        self.at.setAddr(3, gate_scales_addr);
        self.at.setAddr(4, gate_scale2_addr);
        self.at.setAddr(5, up_w_addr);
        self.at.setAddr(6, up_scales_addr);
        self.at.setAddr(7, up_scale2_addr);
        self.at.setAddr(8, mid_addr);
        self.at.setAddr(9, p_addr);
        ctx.setPipeline(self.moe_gate_up_swiglu_nvfp4_v2);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(N, 4), M * top_k, 1, 128, 1, 1);
    }

    pub fn dispatchMoeDownNvfp4V2(
        self: *const KernelSet,
        ctx: *metal.Context,
        mid_addr: u64,
        inds_addr: u64,
        down_w_addr: u64,
        down_scales_addr: u64,
        down_scale2_addr: u64,
        out_addr: u64,
        M: u32,
        N: u32,
        K: u32,
        top_k: u32,
    ) void {
        tiger.assertAlways(M > 0 and N > 0 and K > 0 and (K % 16 == 0) and top_k > 0, "moe_down_nvfp4_v2 dims");
        const params = MoeParams{ .M = M, .N = N, .K = K, .top_k = top_k };
        const p_addr = ctx.pushConstants(MoeParams, &params);
        self.at.setAddr(0, mid_addr);
        self.at.setAddr(1, inds_addr);
        self.at.setAddr(2, down_w_addr);
        self.at.setAddr(3, down_scales_addr);
        self.at.setAddr(4, down_scale2_addr);
        self.at.setAddr(5, out_addr);
        self.at.setAddr(6, p_addr);
        ctx.setPipeline(self.moe_down_nvfp4_v2);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(N, 4), M * top_k, 1, 128, 1, 1);
    }

    pub fn dispatchMoeGateUpSwigluBf16(
        self: *const KernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        inds_addr: u64,
        gate_w_addr: u64,
        up_w_addr: u64,
        mid_addr: u64,
        M: u32,
        N: u32,
        K: u32,
        top_k: u32,
    ) void {
        const params = MoeParams{ .M = M, .N = N, .K = K, .top_k = top_k };
        const p_addr = ctx.pushConstants(MoeParams, &params);
        self.at.setAddr(0, x_addr);
        self.at.setAddr(1, inds_addr);
        self.at.setAddr(2, gate_w_addr);
        self.at.setAddr(3, up_w_addr);
        self.at.setAddr(4, mid_addr);
        self.at.setAddr(5, p_addr);
        ctx.setPipeline(self.moe_gate_up_swiglu_bf16);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(N, 4), M * top_k, 1, 128, 1, 1);
    }

    pub fn dispatchMoeDownBf16(
        self: *const KernelSet,
        ctx: *metal.Context,
        mid_addr: u64,
        inds_addr: u64,
        down_w_addr: u64,
        out_addr: u64,
        M: u32,
        N: u32,
        K: u32,
        top_k: u32,
    ) void {
        const params = MoeParams{ .M = M, .N = N, .K = K, .top_k = top_k };
        const p_addr = ctx.pushConstants(MoeParams, &params);
        self.at.setAddr(0, mid_addr);
        self.at.setAddr(1, inds_addr);
        self.at.setAddr(2, down_w_addr);
        self.at.setAddr(3, out_addr);
        self.at.setAddr(4, p_addr);
        ctx.setPipeline(self.moe_down_bf16);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(N, 4), M * top_k, 1, 128, 1, 1);
    }

    pub fn dispatchMoeGateUpSwigluFp8(
        self: *const KernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        inds_addr: u64,
        gate_w_addr: u64,
        gate_scales_addr: u64,
        up_w_addr: u64,
        up_scales_addr: u64,
        mid_addr: u64,
        M: u32,
        N: u32,
        K: u32,
        top_k: u32,
        group_size: u32,
    ) void {
        const params = MoeParams{ .M = M, .N = N, .K = K, .top_k = top_k, .group_size = group_size };
        const p_addr = ctx.pushConstants(MoeParams, &params);
        self.at.setAddr(0, x_addr);
        self.at.setAddr(1, inds_addr);
        self.at.setAddr(2, gate_w_addr);
        self.at.setAddr(3, gate_scales_addr);
        self.at.setAddr(4, up_w_addr);
        self.at.setAddr(5, up_scales_addr);
        self.at.setAddr(6, mid_addr);
        self.at.setAddr(7, p_addr);
        ctx.setPipeline(self.moe_gate_up_swiglu_fp8);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(N, 4), M * top_k, 1, 128, 1, 1);
    }

    pub fn dispatchMoeDownFp8(
        self: *const KernelSet,
        ctx: *metal.Context,
        mid_addr: u64,
        inds_addr: u64,
        down_w_addr: u64,
        down_scales_addr: u64,
        out_addr: u64,
        M: u32,
        N: u32,
        K: u32,
        top_k: u32,
        group_size: u32,
    ) void {
        const params = MoeParams{ .M = M, .N = N, .K = K, .top_k = top_k, .group_size = group_size };
        const p_addr = ctx.pushConstants(MoeParams, &params);
        self.at.setAddr(0, mid_addr);
        self.at.setAddr(1, inds_addr);
        self.at.setAddr(2, down_w_addr);
        self.at.setAddr(3, down_scales_addr);
        self.at.setAddr(4, out_addr);
        self.at.setAddr(5, p_addr);
        ctx.setPipeline(self.moe_down_fp8);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(N, 4), M * top_k, 1, 128, 1, 1);
    }

    pub fn dispatchMoeVerifyGateUpSwigluNvfp4(
        self: *const KernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        offsets_addr: u64,
        sorted_routes_addr: u64,
        gate_w_addr: u64,
        gate_scales_addr: u64,
        gate_scale2_addr: u64,
        up_w_addr: u64,
        up_scales_addr: u64,
        up_scale2_addr: u64,
        mid_addr: u64,
        params: MoePrefillParams,
    ) void {
        const p_addr = ctx.pushConstants(MoePrefillParams, &params);
        self.at.setAddr(0, x_addr);
        self.at.setAddr(1, offsets_addr);
        self.at.setAddr(2, sorted_routes_addr);
        self.at.setAddr(3, gate_w_addr);
        self.at.setAddr(4, gate_scales_addr);
        self.at.setAddr(5, gate_scale2_addr);
        self.at.setAddr(6, up_w_addr);
        self.at.setAddr(7, up_scales_addr);
        self.at.setAddr(8, up_scale2_addr);
        self.at.setAddr(9, mid_addr);
        self.at.setAddr(10, p_addr);
        ctx.setPipeline(self.moe_verify_gate_up_swiglu_nvfp4);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(params.N, 4), params.num_experts, 1, 128, 1, 1);
    }

    pub fn dispatchMoeVerifyDownNvfp4(
        self: *const KernelSet,
        ctx: *metal.Context,
        mid_addr: u64,
        offsets_addr: u64,
        sorted_routes_addr: u64,
        down_w_addr: u64,
        down_scales_addr: u64,
        down_scale2_addr: u64,
        out_addr: u64,
        params: MoePrefillParams,
    ) void {
        const p_addr = ctx.pushConstants(MoePrefillParams, &params);
        self.at.setAddr(0, mid_addr);
        self.at.setAddr(1, offsets_addr);
        self.at.setAddr(2, sorted_routes_addr);
        self.at.setAddr(3, down_w_addr);
        self.at.setAddr(4, down_scales_addr);
        self.at.setAddr(5, down_scale2_addr);
        self.at.setAddr(6, out_addr);
        self.at.setAddr(7, p_addr);
        ctx.setPipeline(self.moe_verify_down_nvfp4);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(params.N, 4), params.num_experts, 1, 128, 1, 1);
    }

    pub fn dispatchMoeVerifyGateUpSwigluBf16(
        self: *const KernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        offsets_addr: u64,
        sorted_routes_addr: u64,
        gate_w_addr: u64,
        up_w_addr: u64,
        mid_addr: u64,
        params: MoePrefillParams,
    ) void {
        const p_addr = ctx.pushConstants(MoePrefillParams, &params);
        self.at.setAddr(0, x_addr);
        self.at.setAddr(1, offsets_addr);
        self.at.setAddr(2, sorted_routes_addr);
        self.at.setAddr(3, gate_w_addr);
        self.at.setAddr(4, up_w_addr);
        self.at.setAddr(5, mid_addr);
        self.at.setAddr(6, p_addr);
        ctx.setPipeline(self.moe_verify_gate_up_swiglu_bf16);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(params.N, 4), params.num_experts, 1, 128, 1, 1);
    }

    pub fn dispatchMoeVerifyDownBf16(
        self: *const KernelSet,
        ctx: *metal.Context,
        mid_addr: u64,
        offsets_addr: u64,
        sorted_routes_addr: u64,
        down_w_addr: u64,
        out_addr: u64,
        params: MoePrefillParams,
    ) void {
        const p_addr = ctx.pushConstants(MoePrefillParams, &params);
        self.at.setAddr(0, mid_addr);
        self.at.setAddr(1, offsets_addr);
        self.at.setAddr(2, sorted_routes_addr);
        self.at.setAddr(3, down_w_addr);
        self.at.setAddr(4, out_addr);
        self.at.setAddr(5, p_addr);
        ctx.setPipeline(self.moe_verify_down_bf16);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(params.N, 4), params.num_experts, 1, 128, 1, 1);
    }

    // ------------------------------------------------------------------------
    // Sharded LM Head + Local Top-64 Reduction
    // ------------------------------------------------------------------------

    pub fn dispatchLmHeadBf16(
        self: *const KernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        w_addr: u64,
        logits_addr: u64,
        params: LmHeadParams,
    ) void {
        const p_addr = ctx.pushConstants(LmHeadParams, &params);
        self.at.setAddr(0, x_addr);
        self.at.setAddr(1, w_addr);
        self.at.setAddr(2, logits_addr);
        self.at.setAddr(3, p_addr);
        ctx.setPipeline(self.lm_head_sharded_bf16);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(params.V_local, 4), ceilDiv(params.M, 8), 1, 128, 1, 1);
    }

    pub fn dispatchLmHeadFp8(
        self: *const KernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        w_addr: u64,
        scales_addr: u64,
        logits_addr: u64,
        params: LmHeadParams,
    ) void {
        const p_addr = ctx.pushConstants(LmHeadParams, &params);
        self.at.setAddr(0, x_addr);
        self.at.setAddr(1, w_addr);
        self.at.setAddr(2, scales_addr);
        self.at.setAddr(3, logits_addr);
        self.at.setAddr(4, p_addr);
        ctx.setPipeline(self.lm_head_sharded_fp8);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(params.V_local, 4), ceilDiv(params.M, 8), 1, 128, 1, 1);
    }

    pub fn dispatchLmHeadNvfp4(
        self: *const KernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        w_addr: u64,
        scales_addr: u64,
        scale2_addr: u64,
        logits_addr: u64,
        params: LmHeadParams,
    ) void {
        const p_addr = ctx.pushConstants(LmHeadParams, &params);
        self.at.setAddr(0, x_addr);
        self.at.setAddr(1, w_addr);
        self.at.setAddr(2, scales_addr);
        self.at.setAddr(3, scale2_addr);
        self.at.setAddr(4, logits_addr);
        self.at.setAddr(5, p_addr);
        ctx.setPipeline(self.lm_head_sharded_nvfp4);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(params.V_local, 4), ceilDiv(params.M, 8), 1, 128, 1, 1);
    }

    pub fn dispatchLmHeadBf16B1(
        self: *const KernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        w_addr: u64,
        logits_addr: u64,
        params: LmHeadParams,
    ) void {
        const p_addr = ctx.pushConstants(LmHeadParams, &params);
        self.at.setAddr(0, x_addr);
        self.at.setAddr(1, w_addr);
        self.at.setAddr(2, logits_addr);
        self.at.setAddr(3, p_addr);
        ctx.setPipeline(self.lm_head_sharded_bf16_b1);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(params.V_local, 16), 1, 1, 128, 1, 1);
    }

    pub fn dispatchLmHeadFp8B1(
        self: *const KernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        w_addr: u64,
        scales_addr: u64,
        logits_addr: u64,
        params: LmHeadParams,
    ) void {
        const p_addr = ctx.pushConstants(LmHeadParams, &params);
        self.at.setAddr(0, x_addr);
        self.at.setAddr(1, w_addr);
        self.at.setAddr(2, scales_addr);
        self.at.setAddr(3, logits_addr);
        self.at.setAddr(4, p_addr);
        ctx.setPipeline(self.lm_head_sharded_fp8_b1);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(params.V_local, 16), 1, 1, 128, 1, 1);
    }

    pub fn dispatchLmHeadNvfp4B1(
        self: *const KernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        w_addr: u64,
        scales_addr: u64,
        scale2_addr: u64,
        logits_addr: u64,
        params: LmHeadParams,
    ) void {
        const p_addr = ctx.pushConstants(LmHeadParams, &params);
        self.at.setAddr(0, x_addr);
        self.at.setAddr(1, w_addr);
        self.at.setAddr(2, scales_addr);
        self.at.setAddr(3, scale2_addr);
        self.at.setAddr(4, logits_addr);
        self.at.setAddr(5, p_addr);
        ctx.setPipeline(self.lm_head_sharded_nvfp4_b1);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(params.V_local, 4), 1, 1, 128, 1, 1);
    }

    pub fn dispatchTopKReduceLocal(
        self: *const KernelSet,
        ctx: *metal.Context,
        logits_addr: u64,
        out_addr: u64,
        params: TopKParams,
    ) void {
        tiger.assertAlways(params.M > 0 and params.V_local > 0 and (params.k_out & 0x7FFFFFFF) <= 64, "topk params");
        const p_addr = ctx.pushConstants(TopKParams, &params);
        self.at.setAddr(0, logits_addr);
        self.at.setAddr(1, out_addr);
        self.at.setAddr(2, p_addr);
        ctx.setPipeline(self.topk_reduce_local);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(params.M, 1, 1, 1024, 1, 1);
    }

    // ------------------------------------------------------------------------
    // Muse Spark Fused Ops & Attention
    // ------------------------------------------------------------------------

    pub fn dispatchEmbedTokensNorm(
        self: *const KernelSet,
        ctx: *metal.Context,
        token_ids_addr: u64,
        embed_table_addr: u64,
        pre_norm_w_addr: u64,
        h_out_addr: u64,
        attn_in_addr: u64,
        params: EmbedNormParams,
    ) void {
        const p_addr = ctx.pushConstants(EmbedNormParams, &params);
        self.at.setAddr(0, token_ids_addr);
        self.at.setAddr(1, embed_table_addr);
        self.at.setAddr(2, pre_norm_w_addr);
        self.at.setAddr(3, h_out_addr);
        self.at.setAddr(4, attn_in_addr);
        self.at.setAddr(5, p_addr);
        ctx.setPipeline(self.embed_tokens_norm);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(params.B, 1, 1, 1024, 1, 1);
    }

    pub fn dispatchQkNormRopeKvStore(
        self: *const KernelSet,
        ctx: *metal.Context,
        qkvg_addr: u64,
        q_out_addr: u64,
        k_cache_addr: u64,
        v_cache_addr: u64,
        k_scales_addr: u64,
        v_scales_addr: u64,
        params: QkNormRopeParams,
    ) void {
        const p_addr = ctx.pushConstants(QkNormRopeParams, &params);
        self.at.setAddr(0, qkvg_addr);
        self.at.setAddr(1, q_out_addr);
        self.at.setAddr(2, k_cache_addr);
        self.at.setAddr(3, v_cache_addr);
        self.at.setAddr(4, k_scales_addr);
        self.at.setAddr(5, v_scales_addr);
        self.at.setAddr(6, p_addr);
        ctx.setPipeline(self.qk_norm_rope_kv_store);
        ctx.setArgTable(self.at);
        const total_heads = params.B * (params.HQ + 2 * params.HK);
        ctx.dispatchTg(ceilDiv(total_heads, 8), 1, 1, 256, 1, 1);
    }

    pub fn dispatchFlashDecodeGqaGate(
        self: *const KernelSet,
        ctx: *metal.Context,
        q_addr: u64,
        k_cache_addr: u64,
        v_cache_addr: u64,
        k_scales_addr: u64,
        v_scales_addr: u64,
        gate_addr: u64,
        out_addr: u64,
        partial_o_addr: u64,
        partial_ml_addr: u64,
        params: FlashDecodeParams,
    ) void {
        tiger.assertAlways(params.B > 0 and params.HQ > 0 and params.HK > 0 and (params.HQ % params.HK == 0), "flash_decode dims");
        const p_addr = ctx.pushConstants(FlashDecodeParams, &params);
        if (params.num_splits <= 1) {
            self.at.setAddr(0, q_addr);
            self.at.setAddr(1, k_cache_addr);
            self.at.setAddr(2, v_cache_addr);
            self.at.setAddr(3, k_scales_addr);
            self.at.setAddr(4, v_scales_addr);
            self.at.setAddr(5, gate_addr);
            self.at.setAddr(6, out_addr);
            self.at.setAddr(7, p_addr);
            ctx.setPipeline(self.flash_decode_gqa_gate);
            ctx.setArgTable(self.at);
            ctx.dispatchTg(params.HK, params.B, 1, 256, 1, 1);
        } else {
            self.at.setAddr(0, q_addr);
            self.at.setAddr(1, k_cache_addr);
            self.at.setAddr(2, v_cache_addr);
            self.at.setAddr(3, k_scales_addr);
            self.at.setAddr(4, v_scales_addr);
            self.at.setAddr(5, partial_o_addr);
            self.at.setAddr(6, partial_ml_addr);
            self.at.setAddr(7, p_addr);
            ctx.setPipeline(self.flash_decode_splitk);
            ctx.setArgTable(self.at);
            ctx.dispatchTg(params.num_splits, params.HK, params.B, 256, 1, 1);

            ctx.barrier();

            self.at.setAddr(0, partial_o_addr);
            self.at.setAddr(1, partial_ml_addr);
            self.at.setAddr(2, gate_addr);
            self.at.setAddr(3, out_addr);
            self.at.setAddr(4, p_addr);
            ctx.setPipeline(self.flash_decode_reduce_gate);
            ctx.setArgTable(self.at);
            ctx.dispatchTg(ceilDiv(params.B * params.HQ, 8), 1, 1, 256, 1, 1);
        }
    }

    pub fn dispatchQkNormRopeKvStorePaged(
        self: *const KernelSet,
        ctx: *metal.Context,
        qkvg_addr: u64,
        q_out_addr: u64,
        k_cache_addr: u64,
        v_cache_addr: u64,
        k_scales_addr: u64,
        v_scales_addr: u64,
        page_table_addr: u64,
        seq_slots_addr: u64,
        seq_pos_addr: u64,
        params: QkNormRopePagedParams,
    ) void {
        const p_addr = ctx.pushConstants(QkNormRopePagedParams, &params);
        self.at.setAddr(0, qkvg_addr);
        self.at.setAddr(1, q_out_addr);
        self.at.setAddr(2, k_cache_addr);
        self.at.setAddr(3, v_cache_addr);
        self.at.setAddr(4, k_scales_addr);
        self.at.setAddr(5, v_scales_addr);
        self.at.setAddr(6, page_table_addr);
        self.at.setAddr(7, seq_slots_addr);
        self.at.setAddr(8, seq_pos_addr);
        self.at.setAddr(9, p_addr);
        ctx.setPipeline(self.qk_norm_rope_kv_store_paged);
        ctx.setArgTable(self.at);
        const total_heads = params.B * (params.HQ + 2 * params.HK);
        ctx.dispatchTg(ceilDiv(total_heads, 8), 1, 1, 256, 1, 1);
    }

    pub fn dispatchFlashDecodeGqaGatePaged(
        self: *const KernelSet,
        ctx: *metal.Context,
        q_addr: u64,
        k_cache_addr: u64,
        v_cache_addr: u64,
        k_scales_addr: u64,
        v_scales_addr: u64,
        gate_addr: u64,
        out_addr: u64,
        partial_o_addr: u64,
        partial_ml_addr: u64,
        page_table_addr: u64,
        seq_slots_addr: u64,
        seq_pos_addr: u64,
        params: FlashDecodePagedParams,
    ) void {
        tiger.assertAlways(params.B > 0 and params.HQ > 0 and params.HK > 0 and (params.HQ % params.HK == 0), "flash_decode_paged dims");
        const p_addr = ctx.pushConstants(FlashDecodePagedParams, &params);
        if (params.num_splits <= 1) {
            self.at.setAddr(0, q_addr);
            self.at.setAddr(1, k_cache_addr);
            self.at.setAddr(2, v_cache_addr);
            self.at.setAddr(3, k_scales_addr);
            self.at.setAddr(4, v_scales_addr);
            self.at.setAddr(5, gate_addr);
            self.at.setAddr(6, out_addr);
            self.at.setAddr(7, page_table_addr);
            self.at.setAddr(8, seq_slots_addr);
            self.at.setAddr(9, seq_pos_addr);
            self.at.setAddr(10, p_addr);
            ctx.setPipeline(self.flash_decode_gqa_gate_paged);
            ctx.setArgTable(self.at);
            ctx.dispatchTg(params.HK, params.B, 1, 256, 1, 1);
        } else {
            self.at.setAddr(0, q_addr);
            self.at.setAddr(1, k_cache_addr);
            self.at.setAddr(2, v_cache_addr);
            self.at.setAddr(3, k_scales_addr);
            self.at.setAddr(4, v_scales_addr);
            self.at.setAddr(5, partial_o_addr);
            self.at.setAddr(6, partial_ml_addr);
            self.at.setAddr(7, page_table_addr);
            self.at.setAddr(8, seq_slots_addr);
            self.at.setAddr(9, seq_pos_addr);
            self.at.setAddr(10, p_addr);
            ctx.setPipeline(self.flash_decode_splitk_paged);
            ctx.setArgTable(self.at);
            ctx.dispatchTg(params.num_splits, params.HK, params.B, 256, 1, 1);

            ctx.barrier();

            const red_params = FlashDecodeParams{
                .B = params.B,
                .HQ = params.HQ,
                .HK = params.HK,
                .D = params.D,
                .pos_offset = params.pos_offset,
                .window_size = params.window_size,
                .kv_capacity = params.kv_capacity,
                .is_sliding = params.is_sliding,
                .kv_mode = params.kv_mode,
                .num_splits = params.num_splits,
                .gate_row_stride = params.gate_row_stride,
                .gate_col_offset = params.gate_col_offset,
                .attn_scale = params.attn_scale,
                .rms_eps = params.rms_eps,
            };
            const red_p_addr = ctx.pushConstants(FlashDecodeParams, &red_params);
            self.at.setAddr(0, partial_o_addr);
            self.at.setAddr(1, partial_ml_addr);
            self.at.setAddr(2, gate_addr);
            self.at.setAddr(3, out_addr);
            self.at.setAddr(4, red_p_addr);
            ctx.setPipeline(self.flash_decode_reduce_gate);
            ctx.setArgTable(self.at);
            ctx.dispatchTg(ceilDiv(params.B * params.HQ, 8), 1, 1, 256, 1, 1);
        }
    }

    pub fn dispatchFlashPrefillGqaGatePaged(
        self: *const KernelSet,
        ctx: *metal.Context,
        q_addr: u64,
        k_cache_addr: u64,
        v_cache_addr: u64,
        k_scales_addr: u64,
        v_scales_addr: u64,
        gate_addr: u64,
        out_addr: u64,
        page_table_addr: u64,
        params: FlashPrefillPagedParams,
    ) void {
        tiger.assertAlways(params.B > 0 and params.HQ > 0 and params.HK > 0 and (params.HQ % params.HK == 0), "flash_prefill_paged dims");
        const p_addr = ctx.pushConstants(FlashPrefillPagedParams, &params);
        self.at.setAddr(0, q_addr);
        self.at.setAddr(1, k_cache_addr);
        self.at.setAddr(2, v_cache_addr);
        self.at.setAddr(3, k_scales_addr);
        self.at.setAddr(4, v_scales_addr);
        self.at.setAddr(5, gate_addr);
        self.at.setAddr(6, out_addr);
        self.at.setAddr(7, page_table_addr);
        self.at.setAddr(8, p_addr);
        ctx.setPipeline(self.flash_prefill_gqa_gate_paged);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(params.B, 64), params.HQ, 1, self.nax_simd_width * 4, 1, 1);
    }

    pub fn dispatchFlashPrefillGqaGatePagedV3(
        self: *const KernelSet,
        ctx: *metal.Context,
        q_addr: u64,
        k_cache_addr: u64,
        v_cache_addr: u64,
        k_scales_addr: u64,
        v_scales_addr: u64,
        gate_addr: u64,
        out_addr: u64,
        page_table_addr: u64,
        params: FlashPrefillPagedParams,
    ) void {
        tiger.assertAlways(params.B > 0 and params.HQ > 0 and params.HK > 0 and (params.HQ % params.HK == 0), "flash_prefill_paged_v3 dims");
        const p_addr = ctx.pushConstants(FlashPrefillPagedParams, &params);
        self.at.setAddr(0, q_addr);
        self.at.setAddr(1, k_cache_addr);
        self.at.setAddr(2, v_cache_addr);
        self.at.setAddr(3, k_scales_addr);
        self.at.setAddr(4, v_scales_addr);
        self.at.setAddr(5, gate_addr);
        self.at.setAddr(6, out_addr);
        self.at.setAddr(7, page_table_addr);
        self.at.setAddr(8, p_addr);
        ctx.setPipeline(self.flash_prefill_gqa_gate_paged_v3);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(params.B, 32), params.HQ, 1, self.nax_simd_width * 4, 1, 1);
    }

    pub fn dispatchFlashPrefillGqaGateV4(
        self: *const KernelSet,
        ctx: *metal.Context,
        q_addr: u64,
        k_cache_addr: u64,
        v_cache_addr: u64,
        k_scales_addr: u64,
        v_scales_addr: u64,
        gate_addr: u64,
        out_addr: u64,
        params: FlashPrefillParams,
    ) void {
        tiger.assertAlways(params.B > 0 and params.HQ > 0 and params.HK > 0 and (params.HQ % params.HK == 0), "flash_prefill_v4 dims");
        const p_addr = ctx.pushConstants(FlashPrefillParams, &params);
        self.at.setAddr(0, q_addr);
        self.at.setAddr(1, k_cache_addr);
        self.at.setAddr(2, v_cache_addr);
        self.at.setAddr(3, k_scales_addr);
        self.at.setAddr(4, v_scales_addr);
        self.at.setAddr(5, gate_addr);
        self.at.setAddr(6, out_addr);
        self.at.setAddr(7, p_addr);
        ctx.setPipeline(self.flash_prefill_gqa_gate_v4);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(params.B, 64), params.HQ, 1, self.nax_simd_width * 8, 1, 1);
    }

    pub fn dispatchFlashPrefillGqaGatePagedV4(
        self: *const KernelSet,
        ctx: *metal.Context,
        q_addr: u64,
        k_cache_addr: u64,
        v_cache_addr: u64,
        k_scales_addr: u64,
        v_scales_addr: u64,
        gate_addr: u64,
        out_addr: u64,
        page_table_addr: u64,
        params: FlashPrefillPagedParams,
    ) void {
        tiger.assertAlways(params.B > 0 and params.HQ > 0 and params.HK > 0 and (params.HQ % params.HK == 0), "flash_prefill_paged_v4 dims");
        const p_addr = ctx.pushConstants(FlashPrefillPagedParams, &params);
        self.at.setAddr(0, q_addr);
        self.at.setAddr(1, k_cache_addr);
        self.at.setAddr(2, v_cache_addr);
        self.at.setAddr(3, k_scales_addr);
        self.at.setAddr(4, v_scales_addr);
        self.at.setAddr(5, gate_addr);
        self.at.setAddr(6, out_addr);
        self.at.setAddr(7, page_table_addr);
        self.at.setAddr(8, p_addr);
        ctx.setPipeline(self.flash_prefill_gqa_gate_paged_v4);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(params.B, 64), params.HQ, 1, self.nax_simd_width * 8, 1, 1);
    }

    pub fn dispatchNormAddNorm(
        self: *const KernelSet,
        ctx: *metal.Context,
        branch_addr: u64,
        stream_addr: u64,
        alpha_addr: u64,
        beta_addr: u64,
        post_w_addr: u64,
        pre_w_addr: u64,
        new_stream_addr: u64,
        normed_addr: u64,
        params: NormAddNormParams,
    ) void {
        const p_addr = ctx.pushConstants(NormAddNormParams, &params);
        self.at.setAddr(0, branch_addr);
        self.at.setAddr(1, stream_addr);
        self.at.setAddr(2, alpha_addr);
        self.at.setAddr(3, beta_addr);
        self.at.setAddr(4, post_w_addr);
        self.at.setAddr(5, pre_w_addr);
        self.at.setAddr(6, new_stream_addr);
        self.at.setAddr(7, normed_addr);
        self.at.setAddr(8, p_addr);
        ctx.setPipeline(self.norm_add_norm);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(params.B, 1, 1, 1024, 1, 1);
    }

    pub fn dispatchRouterGemvF32(
        self: *const KernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        gate_w_addr: u64,
        logits_addr: u64,
        B: u32,
        E: u32,
        K: u32,
    ) void {
        const params = RouterGemvParams{ .B = B, .E = E, .K = K };
        const p_addr = ctx.pushConstants(RouterGemvParams, &params);
        self.at.setAddr(0, x_addr);
        self.at.setAddr(1, gate_w_addr);
        self.at.setAddr(2, logits_addr);
        self.at.setAddr(3, p_addr);
        if (B == 1) {
            ctx.setPipeline(self.router_gemv_f32_b1);
            ctx.setArgTable(self.at);
            ctx.dispatchTg(E, 1, 1, 128, 1, 1);
        } else if (B <= 32) {
            ctx.setPipeline(self.router_gemv_f32);
            ctx.setArgTable(self.at);
            ctx.dispatchTg(E, ceilDiv(B, 8), 1, 128, 1, 1);
        } else {
            ctx.setPipeline(self.router_gemm_f32_nax);
            ctx.setArgTable(self.at);
            ctx.dispatchTg(ceilDiv(E, 32), ceilDiv(B, 64), 1, self.nax_simd_width * 4, 1, 1);
        }
    }

    pub fn dispatchExpertRouting(
        self: *const KernelSet,
        ctx: *metal.Context,
        logits_addr: u64,
        bias_addr: u64,
        inds_addr: u64,
        weights_addr: u64,
        params: ExpertRoutingParams,
    ) void {
        const p_addr = ctx.pushConstants(ExpertRoutingParams, &params);
        self.at.setAddr(0, logits_addr);
        self.at.setAddr(1, bias_addr);
        self.at.setAddr(2, inds_addr);
        self.at.setAddr(3, weights_addr);
        self.at.setAddr(4, p_addr);
        ctx.setPipeline(self.expert_routing);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(params.B, 8), 1, 1, 256, 1, 1);
    }

    pub fn dispatchPostExpertNormCombine(
        self: *const KernelSet,
        ctx: *metal.Context,
        experts_addr: u64,
        weights_addr: u64,
        norm_w_addr: u64,
        out_addr: u64,
        params: PostExpertCombineParams,
    ) void {
        const p_addr = ctx.pushConstants(PostExpertCombineParams, &params);
        self.at.setAddr(0, experts_addr);
        self.at.setAddr(1, weights_addr);
        self.at.setAddr(2, norm_w_addr);
        self.at.setAddr(3, out_addr);
        self.at.setAddr(4, p_addr);
        ctx.setPipeline(self.post_expert_norm_combine);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(params.B, 1, 1, 1024, 1, 1);
    }

    pub fn dispatchRmsNormBf16(
        self: *const KernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        w_addr: u64,
        out_addr: u64,
        B: u32,
        D: u32,
        eps: f32,
    ) void {
        const params = RmsNormParams{ .B = B, .D = D, .eps = eps };
        const p_addr = ctx.pushConstants(RmsNormParams, &params);
        self.at.setAddr(0, x_addr);
        self.at.setAddr(1, w_addr);
        self.at.setAddr(2, out_addr);
        self.at.setAddr(3, p_addr);
        ctx.setPipeline(self.rms_norm_bf16);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(B, 1, 1, 1024, 1, 1);
    }

    pub fn dispatchRmsNormF32ToBf16(
        self: *const KernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        w_addr: u64,
        out_addr: u64,
        B: u32,
        D: u32,
        eps: f32,
    ) void {
        const params = RmsNormParams{ .B = B, .D = D, .eps = eps };
        const p_addr = ctx.pushConstants(RmsNormParams, &params);
        self.at.setAddr(0, x_addr);
        self.at.setAddr(1, w_addr);
        self.at.setAddr(2, out_addr);
        self.at.setAddr(3, p_addr);
        ctx.setPipeline(self.rms_norm_f32_to_bf16);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(B, 1, 1, 1024, 1, 1);
    }

    // ------------------------------------------------------------------------
    // Prefill NAX GEMM, FlashPrefill & Batched MoE
    // ------------------------------------------------------------------------

    pub fn dispatchGemmBf16Nax(
        self: *const KernelSet,
        ctx: *metal.Context,
        a_addr: u64,
        b_addr: u64,
        c_addr: u64,
        M: u32,
        N: u32,
        K: u32,
    ) void {
        tiger.assertAlways(M > 0 and N > 0 and K > 0, "gemm_bf16_nax dims");
        const params = GemmNaxParams{ .M = @intCast(M), .N = @intCast(N), .K = @intCast(K) };
        const p_addr = ctx.pushConstants(GemmNaxParams, &params);
        self.at.setAddr(0, a_addr);
        self.at.setAddr(1, b_addr);
        self.at.setAddr(2, c_addr);
        self.at.setAddr(3, p_addr);
        ctx.setPipeline(self.gemm_bf16_nax);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(N, 64), ceilDiv(M, 64), 1, self.nax_simd_width * 4, 1, 1);
    }

    pub fn dispatchGemmBf16ToF32Nax(
        self: *const KernelSet,
        ctx: *metal.Context,
        a_addr: u64,
        b_addr: u64,
        c_addr: u64,
        M: u32,
        N: u32,
        K: u32,
    ) void {
        tiger.assertAlways(M > 0 and N > 0 and K > 0, "gemm_bf16_to_f32_nax dims");
        const params = GemmNaxParams{ .M = @intCast(M), .N = @intCast(N), .K = @intCast(K) };
        const p_addr = ctx.pushConstants(GemmNaxParams, &params);
        self.at.setAddr(0, a_addr);
        self.at.setAddr(1, b_addr);
        self.at.setAddr(2, c_addr);
        self.at.setAddr(3, p_addr);
        ctx.setPipeline(self.gemm_bf16_to_f32_nax);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(N, 64), ceilDiv(M, 64), 1, self.nax_simd_width * 4, 1, 1);
    }

    pub fn dispatchBf16ToFp16(
        self: *const KernelSet,
        ctx: *metal.Context,
        src_addr: u64,
        dst_addr: u64,
        total_elems: u32,
    ) void {
        tiger.assertAlways(total_elems > 0, "bf16_to_fp16 positive elems");
        const params = CastParams{ .total_elems = total_elems };
        const p_addr = ctx.pushConstants(CastParams, &params);
        self.at.setAddr(0, src_addr);
        self.at.setAddr(1, dst_addr);
        self.at.setAddr(2, p_addr);
        ctx.setPipeline(self.bf16_to_fp16_vec);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(total_elems, 256 * 8), 1, 1, 256, 1, 1);
    }

    pub fn dispatchGemmBf16NaxSmall(
        self: *const KernelSet,
        ctx: *metal.Context,
        a_addr: u64,
        b_addr: u64,
        c_addr: u64,
        M: u32,
        N: u32,
        K: u32,
    ) void {
        tiger.assertAlways(M > 0 and N > 0 and K > 0, "gemm_bf16_nax_small dims");
        const params = GemmNaxParams{ .M = @intCast(M), .N = @intCast(N), .K = @intCast(K) };
        const p_addr = ctx.pushConstants(GemmNaxParams, &params);
        self.at.setAddr(0, a_addr);
        self.at.setAddr(1, b_addr);
        self.at.setAddr(2, c_addr);
        self.at.setAddr(3, p_addr);
        ctx.setPipeline(self.gemm_bf16_nax_small);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(N, 64), ceilDiv(M, 16), 1, self.nax_simd_width * 4, 1, 1);
    }

    pub fn dispatchGemmBf16Nax16x32Sk2(
        self: *const KernelSet,
        ctx: *metal.Context,
        a_addr: u64,
        b_addr: u64,
        partials_addr: u64,
        c_addr: u64,
        M: u32,
        N: u32,
        K: u32,
    ) void {
        tiger.assertAlways(M > 0 and N > 0 and K > 0 and (K % 2 == 0), "gemm_bf16_nax_16x32_sk2 dims");
        const params = GemmNaxParams{ .M = @intCast(M), .N = @intCast(N), .K = @intCast(K) };
        const p_addr = ctx.pushConstants(GemmNaxParams, &params);
        self.at.setAddr(0, a_addr);
        self.at.setAddr(1, b_addr);
        self.at.setAddr(2, partials_addr);
        self.at.setAddr(3, p_addr);
        ctx.setPipeline(self.gemm_bf16_nax_16x32_sk2);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(N, 32), ceilDiv(M, 16), 2, self.nax_simd_width * 2, 1, 1);
        ctx.barrier();
        self.at.setAddr(0, partials_addr);
        self.at.setAddr(1, c_addr);
        self.at.setAddr(2, p_addr);
        ctx.setPipeline(self.reduce_sk2_f32_to_bf16);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(M * N, 1024), 1, 1, 256, 1, 1);
    }

    pub fn dispatchGemmBf16Nax32x32Sk2(
        self: *const KernelSet,
        ctx: *metal.Context,
        a_addr: u64,
        b_addr: u64,
        partials_addr: u64,
        c_addr: u64,
        M: u32,
        N: u32,
        K: u32,
    ) void {
        tiger.assertAlways(M > 0 and N > 0 and K > 0 and (K % 2 == 0), "gemm_bf16_nax_32x32_sk2 dims");
        const params = GemmNaxParams{ .M = @intCast(M), .N = @intCast(N), .K = @intCast(K) };
        const p_addr = ctx.pushConstants(GemmNaxParams, &params);
        self.at.setAddr(0, a_addr);
        self.at.setAddr(1, b_addr);
        self.at.setAddr(2, partials_addr);
        self.at.setAddr(3, p_addr);
        ctx.setPipeline(self.gemm_bf16_nax_32x32_sk2);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(N, 32), ceilDiv(M, 32), 2, self.nax_simd_width * 4, 1, 1);
        ctx.barrier();
        self.at.setAddr(0, partials_addr);
        self.at.setAddr(1, c_addr);
        self.at.setAddr(2, p_addr);
        ctx.setPipeline(self.reduce_sk2_f32_to_bf16);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(M * N, 1024), 1, 1, 256, 1, 1);
    }

    pub fn dispatchGemmBf16Nax16x64Sk4(
        self: *const KernelSet,
        ctx: *metal.Context,
        a_addr: u64,
        b_addr: u64,
        partials_addr: u64,
        c_addr: u64,
        M: u32,
        N: u32,
        K: u32,
    ) void {
        tiger.assertAlways(M > 0 and N > 0 and K > 0 and (K % 4 == 0), "gemm_bf16_nax_16x64_sk4 dims");
        const params = GemmNaxParams{ .M = @intCast(M), .N = @intCast(N), .K = @intCast(K) };
        const p_addr = ctx.pushConstants(GemmNaxParams, &params);
        self.at.setAddr(0, a_addr);
        self.at.setAddr(1, b_addr);
        self.at.setAddr(2, partials_addr);
        self.at.setAddr(3, p_addr);
        ctx.setPipeline(self.gemm_bf16_nax_16x64_sk4);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(N, 64), ceilDiv(M, 16), 4, self.nax_simd_width * 4, 1, 1);
        ctx.barrier();
        self.at.setAddr(0, partials_addr);
        self.at.setAddr(1, c_addr);
        self.at.setAddr(2, p_addr);
        ctx.setPipeline(self.reduce_sk4_f32_to_bf16);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(M * N, 1024), 1, 1, 256, 1, 1);
    }

    pub fn dispatchGemmBf16Nax32x64Sk4(
        self: *const KernelSet,
        ctx: *metal.Context,
        a_addr: u64,
        b_addr: u64,
        partials_addr: u64,
        c_addr: u64,
        M: u32,
        N: u32,
        K: u32,
    ) void {
        tiger.assertAlways(M > 0 and N > 0 and K > 0 and (K % 4 == 0), "gemm_bf16_nax_32x64_sk4 dims");
        const params = GemmNaxParams{ .M = @intCast(M), .N = @intCast(N), .K = @intCast(K) };
        const p_addr = ctx.pushConstants(GemmNaxParams, &params);
        self.at.setAddr(0, a_addr);
        self.at.setAddr(1, b_addr);
        self.at.setAddr(2, partials_addr);
        self.at.setAddr(3, p_addr);
        ctx.setPipeline(self.gemm_bf16_nax_32x64_sk4);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(N, 64), ceilDiv(M, 32), 4, self.nax_simd_width * 4, 1, 1);
        ctx.barrier();
        self.at.setAddr(0, partials_addr);
        self.at.setAddr(1, c_addr);
        self.at.setAddr(2, p_addr);
        ctx.setPipeline(self.reduce_sk4_f32_to_bf16);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(M * N, 1024), 1, 1, 256, 1, 1);
    }

    pub fn dispatchGemmBf16Nax16x32(
        self: *const KernelSet,
        ctx: *metal.Context,
        a_addr: u64,
        b_addr: u64,
        c_addr: u64,
        M: u32,
        N: u32,
        K: u32,
    ) void {
        tiger.assertAlways(M > 0 and N > 0 and K > 0, "gemm_bf16_nax_16x32 dims");
        const params = GemmNaxParams{ .M = @intCast(M), .N = @intCast(N), .K = @intCast(K) };
        const p_addr = ctx.pushConstants(GemmNaxParams, &params);
        self.at.setAddr(0, a_addr);
        self.at.setAddr(1, b_addr);
        self.at.setAddr(2, c_addr);
        self.at.setAddr(3, p_addr);
        ctx.setPipeline(self.gemm_bf16_nax_16x32);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(N, 32), ceilDiv(M, 16), 1, self.nax_simd_width * 2, 1, 1);
    }

    pub fn dispatchGemmBf16Nax32x32(
        self: *const KernelSet,
        ctx: *metal.Context,
        a_addr: u64,
        b_addr: u64,
        c_addr: u64,
        M: u32,
        N: u32,
        K: u32,
    ) void {
        tiger.assertAlways(M > 0 and N > 0 and K > 0, "gemm_bf16_nax_32x32 dims");
        const params = GemmNaxParams{ .M = @intCast(M), .N = @intCast(N), .K = @intCast(K) };
        const p_addr = ctx.pushConstants(GemmNaxParams, &params);
        self.at.setAddr(0, a_addr);
        self.at.setAddr(1, b_addr);
        self.at.setAddr(2, c_addr);
        self.at.setAddr(3, p_addr);
        ctx.setPipeline(self.gemm_bf16_nax_32x32);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(N, 32), ceilDiv(M, 32), 1, self.nax_simd_width * 4, 1, 1);
    }

    /// Dispatches gemm_fp8_nax_small reading pre-converted FP16 activations (zero cast/barrier race for shared-X Q/K/V, gate/up!)
    pub fn dispatchGemmFp8NaxSmallFp16In(
        self: *const KernelSet,
        ctx: *metal.Context,
        a_fp16_addr: u64,
        b_fp8_addr: u64,
        scales_addr: u64,
        c_bf16_addr: u64,
        M: u32,
        N: u32,
        K: u32,
    ) void {
        tiger.assertAlways(M > 0 and N > 0 and K > 0, "gemm_fp8_nax_small dims");
        const params = GemmNaxParams{ .M = @intCast(M), .N = @intCast(N), .K = @intCast(K) };
        const p_addr = ctx.pushConstants(GemmNaxParams, &params);
        self.at.setAddr(0, a_fp16_addr);
        self.at.setAddr(1, b_fp8_addr);
        self.at.setAddr(2, scales_addr);
        self.at.setAddr(3, c_bf16_addr);
        self.at.setAddr(4, p_addr);
        ctx.setPipeline(self.gemm_fp8_nax_small);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(N, 64), ceilDiv(M, 16), 1, self.nax_simd_width * 4, 1, 1);
    }

    /// Dispatches bf16_to_fp16_vec + barrier + gemm_fp8_nax_small (per-row scale)
    pub fn dispatchGemmFp8NaxSmall(
        self: *const KernelSet,
        ctx: *metal.Context,
        a_bf16_addr: u64,
        a_fp16_scratch_addr: u64,
        b_fp8_addr: u64,
        scales_addr: u64,
        c_bf16_addr: u64,
        M: u32,
        N: u32,
        K: u32,
    ) void {
        tiger.assertAlways(M > 0 and N > 0 and K > 0, "gemm_fp8_nax_small dims");
        self.dispatchBf16ToFp16(ctx, a_bf16_addr, a_fp16_scratch_addr, M * K);
        ctx.barrier();
        self.dispatchGemmFp8NaxSmallFp16In(ctx, a_fp16_scratch_addr, b_fp8_addr, scales_addr, c_bf16_addr, M, N, K);
    }

    pub fn dispatchGemmFp8Nax32x32Fp16In(
        self: *const KernelSet,
        ctx: *metal.Context,
        a_fp16_addr: u64,
        b_fp8_addr: u64,
        scales_addr: u64,
        c_bf16_addr: u64,
        M: u32,
        N: u32,
        K: u32,
    ) void {
        tiger.assertAlways(M > 0 and N > 0 and K > 0, "gemm_fp8_nax_32x32 dims");
        const params = GemmNaxParams{ .M = @intCast(M), .N = @intCast(N), .K = @intCast(K) };
        const p_addr = ctx.pushConstants(GemmNaxParams, &params);
        self.at.setAddr(0, a_fp16_addr);
        self.at.setAddr(1, b_fp8_addr);
        self.at.setAddr(2, scales_addr);
        self.at.setAddr(3, c_bf16_addr);
        self.at.setAddr(4, p_addr);
        ctx.setPipeline(self.gemm_fp8_nax_32x32);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(N, 32), ceilDiv(M, 32), 1, self.nax_simd_width * 4, 1, 1);
    }

    pub fn dispatchGemmFp8Nax32x32(
        self: *const KernelSet,
        ctx: *metal.Context,
        a_bf16_addr: u64,
        a_fp16_scratch_addr: u64,
        b_fp8_addr: u64,
        scales_addr: u64,
        c_bf16_addr: u64,
        M: u32,
        N: u32,
        K: u32,
    ) void {
        tiger.assertAlways(M > 0 and N > 0 and K > 0, "gemm_fp8_nax_32x32 dims");
        self.dispatchBf16ToFp16(ctx, a_bf16_addr, a_fp16_scratch_addr, M * K);
        ctx.barrier();
        self.dispatchGemmFp8Nax32x32Fp16In(ctx, a_fp16_scratch_addr, b_fp8_addr, scales_addr, c_bf16_addr, M, N, K);
    }

    pub const FlashDecodeNaxParams = extern struct {
        B: u32,
        HQ: u32,
        HK: u32,
        D: u32 = constants.HEAD_DIM,
        pos_offset: u32,
        window_size: u32 = constants.SLIDING_WINDOW,
        kv_capacity: u32,
        is_sliding: u32,
        kv_mode: u32,
        num_splits: u32,
        max_pages_per_seq: u32,
        batched_pos: u32,
        use_tree_mask: u32,
        num_groups: u32,
        attn_scale: f32 = 0.125,
        _pad: u32 = 0,
        tree_masks: [16]u16 = @splat(0xFFFF),
        pos_deltas: [16]u8 = .{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 },
        grp_slot: [32]u8 = @splat(0),
        grp_tok_start: [32]u8 = @splat(0),
        grp_tok_cnt: [32]u8 = @splat(0),
    };

    pub fn dispatchFlashDecodeNax(
        self: *const KernelSet,
        ctx: *metal.Context,
        q_addr: u64,
        k_cache_addr: u64,
        v_cache_addr: u64,
        k_scales_addr: u64,
        v_scales_addr: u64,
        gate_addr: u64,
        out_addr: u64,
        partial_o_addr: u64,
        partial_ml_addr: u64,
        page_table_addr: u64,
        seq_pos_addr: u64,
        params: FlashDecodeNaxParams,
        gate_row_stride: u32,
        gate_col_offset: u32,
    ) void {
        tiger.assertAlways(params.B > 0 and params.num_splits > 0 and params.num_groups > 0, "flash_decode_nax dims");
        const p_addr = ctx.pushConstants(FlashDecodeNaxParams, &params);
        self.at.setAddr(0, q_addr);
        self.at.setAddr(1, k_cache_addr);
        self.at.setAddr(2, v_cache_addr);
        self.at.setAddr(3, k_scales_addr);
        self.at.setAddr(4, v_scales_addr);
        self.at.setAddr(5, partial_o_addr);
        self.at.setAddr(6, partial_ml_addr);
        self.at.setAddr(7, page_table_addr);
        self.at.setAddr(8, seq_pos_addr);
        self.at.setAddr(9, p_addr);
        ctx.setPipeline(self.flash_decode_nax_splitk);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(params.num_splits, params.HK, params.num_groups, self.nax_simd_width * 4, 1, 1);

        ctx.barrier();

        const red_params = FlashDecodeParams{
            .B = params.B,
            .HQ = params.HQ,
            .HK = params.HK,
            .D = params.D,
            .pos_offset = params.pos_offset,
            .kv_capacity = params.kv_capacity,
            .is_sliding = params.is_sliding,
            .kv_mode = params.kv_mode,
            .num_splits = params.num_splits,
            .gate_row_stride = gate_row_stride,
            .gate_col_offset = gate_col_offset,
        };
        const rp_addr = ctx.pushConstants(FlashDecodeParams, &red_params);
        self.at.setAddr(0, partial_o_addr);
        self.at.setAddr(1, partial_ml_addr);
        self.at.setAddr(2, gate_addr);
        self.at.setAddr(3, out_addr);
        self.at.setAddr(4, rp_addr);
        ctx.setPipeline(self.flash_decode_reduce_gate);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(params.B * params.HQ, 8), 1, 1, 256, 1, 1);
    }

    pub fn dispatchGemmBf16NaxV2(
        self: *const KernelSet,
        ctx: *metal.Context,
        a_addr: u64,
        b_addr: u64,
        c_addr: u64,
        M: u32,
        N: u32,
        K: u32,
    ) void {
        tiger.assertAlways(M > 0 and N > 0 and K > 0, "gemm_bf16_nax_v2 dims");
        const params = GemmNaxParams{ .M = @intCast(M), .N = @intCast(N), .K = @intCast(K) };
        const p_addr = ctx.pushConstants(GemmNaxParams, &params);
        self.at.setAddr(0, a_addr);
        self.at.setAddr(1, b_addr);
        self.at.setAddr(2, c_addr);
        self.at.setAddr(3, p_addr);
        ctx.setPipeline(self.gemm_bf16_nax_v2);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(N, 64), ceilDiv(M, 128), 1, self.nax_simd_width * 4, 1, 1);
    }

    /// Dispatches gemm_fp8_nax reading pre-converted FP16 activations (zero cast/barrier race for shared-X projections!)
    pub fn dispatchGemmFp8NaxFp16In(
        self: *const KernelSet,
        ctx: *metal.Context,
        a_fp16_addr: u64,
        b_fp8_addr: u64,
        scales_addr: u64,
        c_bf16_addr: u64,
        M: u32,
        N: u32,
        K: u32,
    ) void {
        tiger.assertAlways(M > 0 and N > 0 and K > 0, "gemm_fp8_nax dims");
        const params = GemmNaxParams{ .M = @intCast(M), .N = @intCast(N), .K = @intCast(K) };
        const p_addr = ctx.pushConstants(GemmNaxParams, &params);
        self.at.setAddr(0, a_fp16_addr);
        self.at.setAddr(1, b_fp8_addr);
        self.at.setAddr(2, scales_addr);
        self.at.setAddr(3, c_bf16_addr);
        self.at.setAddr(4, p_addr);
        ctx.setPipeline(self.gemm_fp8_nax);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(N, 64), ceilDiv(M, 128), 1, self.nax_simd_width * 4, 1, 1);
    }

    pub fn dispatchGemmFp8Nax(
        self: *const KernelSet,
        ctx: *metal.Context,
        a_bf16_addr: u64,
        a_fp16_scratch_addr: u64,
        b_fp8_addr: u64,
        scales_addr: u64,
        c_bf16_addr: u64,
        M: u32,
        N: u32,
        K: u32,
    ) void {
        tiger.assertAlways(M > 0 and N > 0 and K > 0, "gemm_fp8_nax dims");
        self.dispatchBf16ToFp16(ctx, a_bf16_addr, a_fp16_scratch_addr, M * K);
        ctx.barrier();
        self.dispatchGemmFp8NaxFp16In(ctx, a_fp16_scratch_addr, b_fp8_addr, scales_addr, c_bf16_addr, M, N, K);
    }

    pub fn dispatchGemmNvfp4Nax(
        self: *const KernelSet,
        ctx: *metal.Context,
        a_bf16_addr: u64,
        w_addr: u64,
        scales_addr: u64,
        scale2_addr: u64,
        c_bf16_addr: u64,
        M: u32,
        N: u32,
        K: u32,
        per_row_scale2: bool,
    ) void {
        tiger.assertAlways(M > 0 and N > 0 and K > 0 and (K % 16 == 0), "gemm_nvfp4_nax dims");
        const params = GemmNaxParams{ .M = @intCast(M), .N = @intCast(N), .K = @intCast(K), ._pad = if (per_row_scale2) 1 else 0 };
        const p_addr = ctx.pushConstants(GemmNaxParams, &params);
        self.at.setAddr(0, a_bf16_addr);
        self.at.setAddr(1, w_addr);
        self.at.setAddr(2, scales_addr);
        self.at.setAddr(3, scale2_addr);
        self.at.setAddr(4, c_bf16_addr);
        self.at.setAddr(5, p_addr);
        ctx.setPipeline(self.gemm_nvfp4_nax);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(N, 64), ceilDiv(M, 128), 1, self.nax_simd_width * 4, 1, 1);
    }

    pub fn dispatchGemmNvfp4Nax32x64(
        self: *const KernelSet,
        ctx: *metal.Context,
        a_bf16_addr: u64,
        w_addr: u64,
        scales_addr: u64,
        scale2_addr: u64,
        c_bf16_addr: u64,
        M: u32,
        N: u32,
        K: u32,
        per_row_scale2: bool,
    ) void {
        tiger.assertAlways(M > 0 and N > 0 and K > 0 and (K % 16 == 0), "gemm_nvfp4_nax_32x64 dims");
        const params = GemmNaxParams{ .M = @intCast(M), .N = @intCast(N), .K = @intCast(K), ._pad = if (per_row_scale2) 1 else 0 };
        const p_addr = ctx.pushConstants(GemmNaxParams, &params);
        self.at.setAddr(0, a_bf16_addr);
        self.at.setAddr(1, w_addr);
        self.at.setAddr(2, scales_addr);
        self.at.setAddr(3, scale2_addr);
        self.at.setAddr(4, c_bf16_addr);
        self.at.setAddr(5, p_addr);
        ctx.setPipeline(self.gemm_nvfp4_nax_32x64);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(N, 64), ceilDiv(M, 32), 1, self.nax_simd_width * 4, 1, 1);
    }

    pub fn dispatchGemmNvfp4Nax16x32(
        self: *const KernelSet,
        ctx: *metal.Context,
        a_bf16_addr: u64,
        w_addr: u64,
        scales_addr: u64,
        scale2_addr: u64,
        c_bf16_addr: u64,
        M: u32,
        N: u32,
        K: u32,
        per_row_scale2: bool,
    ) void {
        tiger.assertAlways(M > 0 and N > 0 and K > 0 and (K % 16 == 0), "gemm_nvfp4_nax_16x32 dims");
        const params = GemmNaxParams{ .M = @intCast(M), .N = @intCast(N), .K = @intCast(K), ._pad = if (per_row_scale2) 1 else 0 };
        const p_addr = ctx.pushConstants(GemmNaxParams, &params);
        self.at.setAddr(0, a_bf16_addr);
        self.at.setAddr(1, w_addr);
        self.at.setAddr(2, scales_addr);
        self.at.setAddr(3, scale2_addr);
        self.at.setAddr(4, c_bf16_addr);
        self.at.setAddr(5, p_addr);
        ctx.setPipeline(self.gemm_nvfp4_nax_16x32);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(N, 32), ceilDiv(M, 16), 1, self.nax_simd_width * 2, 1, 1);
    }

    pub fn dispatchGemmNvfp4Nax32x32(
        self: *const KernelSet,
        ctx: *metal.Context,
        a_bf16_addr: u64,
        w_addr: u64,
        scales_addr: u64,
        scale2_addr: u64,
        c_bf16_addr: u64,
        M: u32,
        N: u32,
        K: u32,
        per_row_scale2: bool,
    ) void {
        tiger.assertAlways(M > 0 and N > 0 and K > 0 and (K % 16 == 0), "gemm_nvfp4_nax_32x32 dims");
        const params = GemmNaxParams{ .M = @intCast(M), .N = @intCast(N), .K = @intCast(K), ._pad = if (per_row_scale2) 1 else 0 };
        const p_addr = ctx.pushConstants(GemmNaxParams, &params);
        self.at.setAddr(0, a_bf16_addr);
        self.at.setAddr(1, w_addr);
        self.at.setAddr(2, scales_addr);
        self.at.setAddr(3, scale2_addr);
        self.at.setAddr(4, c_bf16_addr);
        self.at.setAddr(5, p_addr);
        ctx.setPipeline(self.gemm_nvfp4_nax_32x32);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(N, 32), ceilDiv(M, 32), 1, self.nax_simd_width * 4, 1, 1);
    }

    pub fn dispatchLmHeadNvfp4Nax16(
        self: *const KernelSet,
        ctx: *metal.Context,
        x_bf16_addr: u64,
        w_addr: u64,
        scales_addr: u64,
        scale2_addr: u64,
        logits_addr: u64,
        params: LmHeadParams,
        per_row_scale2: bool,
    ) void {
        var nax_p = params;
        nax_p.group_size = if (per_row_scale2) 1 else 0;
        const p_addr = ctx.pushConstants(LmHeadParams, &nax_p);
        self.at.setAddr(0, x_bf16_addr);
        self.at.setAddr(1, w_addr);
        self.at.setAddr(2, scales_addr);
        self.at.setAddr(3, scale2_addr);
        self.at.setAddr(4, logits_addr);
        self.at.setAddr(5, p_addr);
        ctx.setPipeline(self.lm_head_sharded_nvfp4_nax16);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(params.V_local, 32), ceilDiv(params.M, 16), 1, self.nax_simd_width * 2, 1, 1);
    }

    pub fn dispatchLmHeadNvfp4Nax32(
        self: *const KernelSet,
        ctx: *metal.Context,
        x_bf16_addr: u64,
        w_addr: u64,
        scales_addr: u64,
        scale2_addr: u64,
        logits_addr: u64,
        params: LmHeadParams,
        per_row_scale2: bool,
    ) void {
        var nax_p = params;
        nax_p.group_size = if (per_row_scale2) 1 else 0;
        const p_addr = ctx.pushConstants(LmHeadParams, &nax_p);
        self.at.setAddr(0, x_bf16_addr);
        self.at.setAddr(1, w_addr);
        self.at.setAddr(2, scales_addr);
        self.at.setAddr(3, scale2_addr);
        self.at.setAddr(4, logits_addr);
        self.at.setAddr(5, p_addr);
        ctx.setPipeline(self.lm_head_sharded_nvfp4_nax32);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(params.V_local, 32), ceilDiv(params.M, 32), 1, self.nax_simd_width * 4, 1, 1);
    }

    pub fn dispatchMoePrefillGateUpSwigluNvfp4V2(
        self: *const KernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        expert_offs_addr: u64,
        sorted_rts_addr: u64,
        gate_w_addr: u64,
        gate_scales_addr: u64,
        gate_scale2_addr: u64,
        up_w_addr: u64,
        up_scales_addr: u64,
        up_scale2_addr: u64,
        mid_addr: u64,
        params: MoePrefillParams,
    ) void {
        const p_addr = ctx.pushConstants(MoePrefillParams, &params);
        self.at.setAddr(0, x_addr);
        self.at.setAddr(1, expert_offs_addr);
        self.at.setAddr(2, sorted_rts_addr);
        self.at.setAddr(3, gate_w_addr);
        self.at.setAddr(4, gate_scales_addr);
        self.at.setAddr(5, gate_scale2_addr);
        self.at.setAddr(6, up_w_addr);
        self.at.setAddr(7, up_scales_addr);
        self.at.setAddr(8, up_scale2_addr);
        self.at.setAddr(9, mid_addr);
        self.at.setAddr(10, p_addr);
        ctx.setPipeline(self.moe_prefill_gate_up_swiglu_nvfp4_v2);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(params.N, 64), params.num_experts, 1, self.nax_simd_width * 4, 1, 1);
    }

    pub fn dispatchMoePrefillGateUpSwigluNvfp4V2Indirect(
        self: *const KernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        expert_offs_addr: u64,
        sorted_rts_addr: u64,
        gate_w_addr: u64,
        gate_scales_addr: u64,
        gate_scale2_addr: u64,
        up_w_addr: u64,
        up_scales_addr: u64,
        up_scale2_addr: u64,
        mid_addr: u64,
        indirect_addr: u64,
        params_in: MoePrefillParams,
    ) void {
        var params = params_in;
        params.group_size |= MOE_COMPACT_FLAG;
        const p_addr = ctx.pushConstants(MoePrefillParams, &params);
        self.at.setAddr(0, x_addr);
        self.at.setAddr(1, expert_offs_addr);
        self.at.setAddr(2, sorted_rts_addr);
        self.at.setAddr(3, gate_w_addr);
        self.at.setAddr(4, gate_scales_addr);
        self.at.setAddr(5, gate_scale2_addr);
        self.at.setAddr(6, up_w_addr);
        self.at.setAddr(7, up_scales_addr);
        self.at.setAddr(8, up_scale2_addr);
        self.at.setAddr(9, mid_addr);
        self.at.setAddr(10, p_addr);
        ctx.setPipeline(self.moe_prefill_gate_up_swiglu_nvfp4_v2);
        ctx.setArgTable(self.at);
        ctx.dispatchTgIndirect(indirect_addr, self.nax_simd_width * 4, 1, 1);
    }

    pub fn dispatchFlashPrefillGqaGate(
        self: *const KernelSet,
        ctx: *metal.Context,
        q_addr: u64,
        k_cache_addr: u64,
        v_cache_addr: u64,
        k_scales_addr: u64,
        v_scales_addr: u64,
        gate_addr: u64,
        out_addr: u64,
        params: FlashPrefillParams,
    ) void {
        tiger.assertAlways(params.B > 0 and params.HQ > 0 and params.HK > 0 and (params.HQ % params.HK == 0), "flash_prefill dims");
        const p_addr = ctx.pushConstants(FlashPrefillParams, &params);
        self.at.setAddr(0, q_addr);
        self.at.setAddr(1, k_cache_addr);
        self.at.setAddr(2, v_cache_addr);
        self.at.setAddr(3, k_scales_addr);
        self.at.setAddr(4, v_scales_addr);
        self.at.setAddr(5, gate_addr);
        self.at.setAddr(6, out_addr);
        self.at.setAddr(7, p_addr);
        ctx.setPipeline(self.flash_prefill_gqa_gate);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(params.B, 32), params.HQ, 1, self.nax_simd_width * 4, 1, 1);
    }

    pub fn dispatchFlashPrefillGqaGateV2(
        self: *const KernelSet,
        ctx: *metal.Context,
        q_addr: u64,
        k_cache_addr: u64,
        v_cache_addr: u64,
        k_scales_addr: u64,
        v_scales_addr: u64,
        gate_addr: u64,
        out_addr: u64,
        params: FlashPrefillParams,
    ) void {
        tiger.assertAlways(params.B > 0 and params.HQ > 0 and params.HK > 0 and (params.HQ % params.HK == 0), "flash_prefill_v2 dims");
        const p_addr = ctx.pushConstants(FlashPrefillParams, &params);
        self.at.setAddr(0, q_addr);
        self.at.setAddr(1, k_cache_addr);
        self.at.setAddr(2, v_cache_addr);
        self.at.setAddr(3, k_scales_addr);
        self.at.setAddr(4, v_scales_addr);
        self.at.setAddr(5, gate_addr);
        self.at.setAddr(6, out_addr);
        self.at.setAddr(7, p_addr);
        ctx.setPipeline(self.flash_prefill_gqa_gate_v2);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(params.B, 64), params.HQ, 1, self.nax_simd_width * 4, 1, 1);
    }

    pub fn dispatchFlashPrefillGqaGateV3(
        self: *const KernelSet,
        ctx: *metal.Context,
        q_addr: u64,
        k_cache_addr: u64,
        v_cache_addr: u64,
        k_scales_addr: u64,
        v_scales_addr: u64,
        gate_addr: u64,
        out_addr: u64,
        params: FlashPrefillParams,
    ) void {
        tiger.assertAlways(params.B > 0 and params.HQ > 0 and params.HK > 0 and (params.HQ % params.HK == 0), "flash_prefill_v3 dims");
        const p_addr = ctx.pushConstants(FlashPrefillParams, &params);
        self.at.setAddr(0, q_addr);
        self.at.setAddr(1, k_cache_addr);
        self.at.setAddr(2, v_cache_addr);
        self.at.setAddr(3, k_scales_addr);
        self.at.setAddr(4, v_scales_addr);
        self.at.setAddr(5, gate_addr);
        self.at.setAddr(6, out_addr);
        self.at.setAddr(7, p_addr);
        ctx.setPipeline(self.flash_prefill_gqa_gate_v3);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(params.B, 32), params.HQ, 1, self.nax_simd_width * 4, 1, 1);
    }

    pub fn dispatchMoeBuildWorkTiles(
        self: *const KernelSet,
        ctx: *metal.Context,
        expert_offsets_addr: u64,
        work_tiles_addr: u64,
        total_routes: u32,
        num_experts: u32,
    ) void {
        tiger.assertAlways(num_experts > 0 and num_experts <= 256, "moe_build_work_tiles num_experts <= 256");
        const params = MoeBucketParams{ .total_routes = total_routes, .num_experts = num_experts };
        const p_addr = ctx.pushConstants(MoeBucketParams, &params);
        self.at.setAddr(0, expert_offsets_addr);
        self.at.setAddr(1, work_tiles_addr);
        self.at.setAddr(2, p_addr);
        ctx.setPipeline(self.moe_build_work_tiles);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(1, 1, 1, 256, 1, 1);
    }

    pub fn dispatchMoeBuildBuckets(
        self: *const KernelSet,
        ctx: *metal.Context,
        inds_addr: u64,
        expert_offsets_addr: u64,
        sorted_routes_addr: u64,
        total_routes: u32,
        num_experts: u32,
    ) void {
        tiger.assertAlways(num_experts > 0 and num_experts <= 256, "moe_build_buckets num_experts <= 256");
        const params = MoeBucketParams{ .total_routes = total_routes, .num_experts = num_experts };
        const p_addr = ctx.pushConstants(MoeBucketParams, &params);
        self.at.setAddr(0, inds_addr);
        self.at.setAddr(1, expert_offsets_addr);
        self.at.setAddr(2, sorted_routes_addr);
        self.at.setAddr(3, p_addr);
        ctx.setPipeline(self.moe_build_expert_buckets);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(1, 1, 1, 256, 1, 1);
    }

    pub fn dispatchMoeBuildBucketsCompact(
        self: *const KernelSet,
        ctx: *metal.Context,
        inds_addr: u64,
        expert_offsets_addr: u64,
        sorted_routes_addr: u64,
        indirect_args_addr: u64,
        total_routes: u32,
        num_experts: u32,
        grid_x_gu: u32,
        grid_x_dn: u32,
    ) void {
        tiger.assertAlways(num_experts > 0 and num_experts <= 256, "moe_build_buckets_compact num_experts <= 256");
        const params = MoeBucketCompactParams{
            .total_routes = total_routes,
            .num_experts = num_experts,
            .grid_x_gu = grid_x_gu,
            .grid_x_dn = grid_x_dn,
        };
        const p_addr = ctx.pushConstants(MoeBucketCompactParams, &params);
        self.at.setAddr(0, inds_addr);
        self.at.setAddr(1, expert_offsets_addr);
        self.at.setAddr(2, sorted_routes_addr);
        self.at.setAddr(3, indirect_args_addr);
        self.at.setAddr(4, p_addr);
        ctx.setPipeline(self.moe_build_expert_buckets_compact);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(1, 1, 1, 256, 1, 1);
    }

    pub fn dispatchMoeVerifyGateUpSwigluNvfp4Indirect(
        self: *const KernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        offsets_addr: u64,
        sorted_routes_addr: u64,
        gate_w_addr: u64,
        gate_scales_addr: u64,
        gate_scale2_addr: u64,
        up_w_addr: u64,
        up_scales_addr: u64,
        up_scale2_addr: u64,
        mid_addr: u64,
        indirect_addr: u64,
        params_in: MoePrefillParams,
    ) void {
        var params = params_in;
        params.group_size |= MOE_COMPACT_FLAG;
        const p_addr = ctx.pushConstants(MoePrefillParams, &params);
        self.at.setAddr(0, x_addr);
        self.at.setAddr(1, offsets_addr);
        self.at.setAddr(2, sorted_routes_addr);
        self.at.setAddr(3, gate_w_addr);
        self.at.setAddr(4, gate_scales_addr);
        self.at.setAddr(5, gate_scale2_addr);
        self.at.setAddr(6, up_w_addr);
        self.at.setAddr(7, up_scales_addr);
        self.at.setAddr(8, up_scale2_addr);
        self.at.setAddr(9, mid_addr);
        self.at.setAddr(10, p_addr);
        ctx.setPipeline(self.moe_verify_gate_up_swiglu_nvfp4);
        ctx.setArgTable(self.at);
        ctx.dispatchTgIndirect(indirect_addr, 128, 1, 1);
    }

    pub fn dispatchMoeVerifyDownNvfp4Indirect(
        self: *const KernelSet,
        ctx: *metal.Context,
        mid_addr: u64,
        offsets_addr: u64,
        sorted_routes_addr: u64,
        down_w_addr: u64,
        down_scales_addr: u64,
        down_scale2_addr: u64,
        out_addr: u64,
        indirect_addr: u64,
        params_in: MoePrefillParams,
    ) void {
        var params = params_in;
        params.group_size |= MOE_COMPACT_FLAG;
        const p_addr = ctx.pushConstants(MoePrefillParams, &params);
        self.at.setAddr(0, mid_addr);
        self.at.setAddr(1, offsets_addr);
        self.at.setAddr(2, sorted_routes_addr);
        self.at.setAddr(3, down_w_addr);
        self.at.setAddr(4, down_scales_addr);
        self.at.setAddr(5, down_scale2_addr);
        self.at.setAddr(6, out_addr);
        self.at.setAddr(7, p_addr);
        ctx.setPipeline(self.moe_verify_down_nvfp4);
        ctx.setArgTable(self.at);
        ctx.dispatchTgIndirect(indirect_addr, 128, 1, 1);
    }

    pub fn dispatchMoeVerifyGateUpSwigluBf16Indirect(
        self: *const KernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        offsets_addr: u64,
        sorted_routes_addr: u64,
        gate_w_addr: u64,
        up_w_addr: u64,
        mid_addr: u64,
        indirect_addr: u64,
        params_in: MoePrefillParams,
    ) void {
        var params = params_in;
        params.group_size |= MOE_COMPACT_FLAG;
        const p_addr = ctx.pushConstants(MoePrefillParams, &params);
        self.at.setAddr(0, x_addr);
        self.at.setAddr(1, offsets_addr);
        self.at.setAddr(2, sorted_routes_addr);
        self.at.setAddr(3, gate_w_addr);
        self.at.setAddr(4, up_w_addr);
        self.at.setAddr(5, mid_addr);
        self.at.setAddr(6, p_addr);
        ctx.setPipeline(self.moe_verify_gate_up_swiglu_bf16);
        ctx.setArgTable(self.at);
        ctx.dispatchTgIndirect(indirect_addr, 128, 1, 1);
    }

    pub fn dispatchMoeVerifyDownBf16Indirect(
        self: *const KernelSet,
        ctx: *metal.Context,
        mid_addr: u64,
        offsets_addr: u64,
        sorted_routes_addr: u64,
        down_w_addr: u64,
        out_addr: u64,
        indirect_addr: u64,
        params_in: MoePrefillParams,
    ) void {
        var params = params_in;
        params.group_size |= MOE_COMPACT_FLAG;
        const p_addr = ctx.pushConstants(MoePrefillParams, &params);
        self.at.setAddr(0, mid_addr);
        self.at.setAddr(1, offsets_addr);
        self.at.setAddr(2, sorted_routes_addr);
        self.at.setAddr(3, down_w_addr);
        self.at.setAddr(4, out_addr);
        self.at.setAddr(5, p_addr);
        ctx.setPipeline(self.moe_verify_down_bf16);
        ctx.setArgTable(self.at);
        ctx.dispatchTgIndirect(indirect_addr, 128, 1, 1);
    }

    pub fn dispatchMoePrefillGateUpSwigluNvfp4Indirect(
        self: *const KernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        expert_offs_addr: u64,
        sorted_rts_addr: u64,
        gate_w_addr: u64,
        gate_scales_addr: u64,
        gate_scale2_addr: u64,
        up_w_addr: u64,
        up_scales_addr: u64,
        up_scale2_addr: u64,
        mid_addr: u64,
        indirect_addr: u64,
        params_in: MoePrefillParams,
    ) void {
        var params = params_in;
        params.group_size |= MOE_COMPACT_FLAG;
        const p_addr = ctx.pushConstants(MoePrefillParams, &params);
        self.at.setAddr(0, x_addr);
        self.at.setAddr(1, expert_offs_addr);
        self.at.setAddr(2, sorted_rts_addr);
        self.at.setAddr(3, gate_w_addr);
        self.at.setAddr(4, gate_scales_addr);
        self.at.setAddr(5, gate_scale2_addr);
        self.at.setAddr(6, up_w_addr);
        self.at.setAddr(7, up_scales_addr);
        self.at.setAddr(8, up_scale2_addr);
        self.at.setAddr(9, mid_addr);
        self.at.setAddr(10, p_addr);
        ctx.setPipeline(self.moe_prefill_gate_up_swiglu_nvfp4);
        ctx.setArgTable(self.at);
        ctx.dispatchTgIndirect(indirect_addr, self.nax_simd_width * 4, 1, 1);
    }

    pub fn dispatchMoePrefillDownNvfp4Indirect(
        self: *const KernelSet,
        ctx: *metal.Context,
        mid_addr: u64,
        expert_offs_addr: u64,
        sorted_rts_addr: u64,
        down_w_addr: u64,
        down_scales_addr: u64,
        down_scale2_addr: u64,
        out_addr: u64,
        indirect_addr: u64,
        params_in: MoePrefillParams,
    ) void {
        var params = params_in;
        params.group_size |= MOE_COMPACT_FLAG;
        const p_addr = ctx.pushConstants(MoePrefillParams, &params);
        self.at.setAddr(0, mid_addr);
        self.at.setAddr(1, expert_offs_addr);
        self.at.setAddr(2, sorted_rts_addr);
        self.at.setAddr(3, down_w_addr);
        self.at.setAddr(4, down_scales_addr);
        self.at.setAddr(5, down_scale2_addr);
        self.at.setAddr(6, out_addr);
        self.at.setAddr(7, p_addr);
        ctx.setPipeline(self.moe_prefill_down_nvfp4);
        ctx.setArgTable(self.at);
        ctx.dispatchTgIndirect(indirect_addr, self.nax_simd_width * 4, 1, 1);
    }

    pub fn dispatchMoePrefillGateUpSwigluBf16Indirect(
        self: *const KernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        expert_offs_addr: u64,
        sorted_rts_addr: u64,
        gate_w_addr: u64,
        up_w_addr: u64,
        mid_addr: u64,
        indirect_addr: u64,
        params_in: MoePrefillParams,
    ) void {
        var params = params_in;
        params.group_size |= MOE_COMPACT_FLAG;
        const p_addr = ctx.pushConstants(MoePrefillParams, &params);
        self.at.setAddr(0, x_addr);
        self.at.setAddr(1, expert_offs_addr);
        self.at.setAddr(2, sorted_rts_addr);
        self.at.setAddr(3, gate_w_addr);
        self.at.setAddr(4, up_w_addr);
        self.at.setAddr(5, mid_addr);
        self.at.setAddr(6, p_addr);
        ctx.setPipeline(self.moe_prefill_gate_up_swiglu_bf16);
        ctx.setArgTable(self.at);
        ctx.dispatchTgIndirect(indirect_addr, self.nax_simd_width * 4, 1, 1);
    }

    pub fn dispatchMoePrefillDownBf16Indirect(
        self: *const KernelSet,
        ctx: *metal.Context,
        mid_addr: u64,
        expert_offs_addr: u64,
        sorted_rts_addr: u64,
        down_w_addr: u64,
        out_addr: u64,
        indirect_addr: u64,
        params_in: MoePrefillParams,
    ) void {
        var params = params_in;
        params.group_size |= MOE_COMPACT_FLAG;
        const p_addr = ctx.pushConstants(MoePrefillParams, &params);
        self.at.setAddr(0, mid_addr);
        self.at.setAddr(1, expert_offs_addr);
        self.at.setAddr(2, sorted_rts_addr);
        self.at.setAddr(3, down_w_addr);
        self.at.setAddr(4, out_addr);
        self.at.setAddr(5, p_addr);
        ctx.setPipeline(self.moe_prefill_down_bf16);
        ctx.setArgTable(self.at);
        ctx.dispatchTgIndirect(indirect_addr, self.nax_simd_width * 4, 1, 1);
    }

    pub fn dispatchMoePrefillGateUpSwigluFp8Indirect(
        self: *const KernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        expert_offs_addr: u64,
        sorted_rts_addr: u64,
        gate_w_addr: u64,
        gate_scales_addr: u64,
        up_w_addr: u64,
        up_scales_addr: u64,
        mid_addr: u64,
        indirect_addr: u64,
        params_in: MoePrefillParams,
    ) void {
        var params = params_in;
        params.group_size |= MOE_COMPACT_FLAG;
        const p_addr = ctx.pushConstants(MoePrefillParams, &params);
        self.at.setAddr(0, x_addr);
        self.at.setAddr(1, expert_offs_addr);
        self.at.setAddr(2, sorted_rts_addr);
        self.at.setAddr(3, gate_w_addr);
        self.at.setAddr(4, gate_scales_addr);
        self.at.setAddr(5, up_w_addr);
        self.at.setAddr(6, up_scales_addr);
        self.at.setAddr(7, mid_addr);
        self.at.setAddr(8, p_addr);
        ctx.setPipeline(self.moe_prefill_gate_up_swiglu_fp8);
        ctx.setArgTable(self.at);
        ctx.dispatchTgIndirect(indirect_addr, 128, 1, 1);
    }

    pub fn dispatchMoePrefillDownFp8Indirect(
        self: *const KernelSet,
        ctx: *metal.Context,
        mid_addr: u64,
        expert_offs_addr: u64,
        sorted_rts_addr: u64,
        down_w_addr: u64,
        down_scales_addr: u64,
        out_addr: u64,
        indirect_addr: u64,
        params_in: MoePrefillParams,
    ) void {
        var params = params_in;
        params.group_size |= MOE_COMPACT_FLAG;
        const p_addr = ctx.pushConstants(MoePrefillParams, &params);
        self.at.setAddr(0, mid_addr);
        self.at.setAddr(1, expert_offs_addr);
        self.at.setAddr(2, sorted_rts_addr);
        self.at.setAddr(3, down_w_addr);
        self.at.setAddr(4, down_scales_addr);
        self.at.setAddr(5, out_addr);
        self.at.setAddr(6, p_addr);
        ctx.setPipeline(self.moe_prefill_down_fp8);
        ctx.setArgTable(self.at);
        ctx.dispatchTgIndirect(indirect_addr, 128, 1, 1);
    }

    pub fn dispatchMoePrefillGateUpSwigluNvfp4(
        self: *const KernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        expert_offs_addr: u64,
        sorted_rts_addr: u64,
        gate_w_addr: u64,
        gate_scales_addr: u64,
        gate_scale2_addr: u64,
        up_w_addr: u64,
        up_scales_addr: u64,
        up_scale2_addr: u64,
        mid_addr: u64,
        params: MoePrefillParams,
    ) void {
        const p_addr = ctx.pushConstants(MoePrefillParams, &params);
        self.at.setAddr(0, x_addr);
        self.at.setAddr(1, expert_offs_addr);
        self.at.setAddr(2, sorted_rts_addr);
        self.at.setAddr(3, gate_w_addr);
        self.at.setAddr(4, gate_scales_addr);
        self.at.setAddr(5, gate_scale2_addr);
        self.at.setAddr(6, up_w_addr);
        self.at.setAddr(7, up_scales_addr);
        self.at.setAddr(8, up_scale2_addr);
        self.at.setAddr(9, mid_addr);
        self.at.setAddr(10, p_addr);
        ctx.setPipeline(self.moe_prefill_gate_up_swiglu_nvfp4);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(params.N, 64), params.num_experts, 1, self.nax_simd_width * 4, 1, 1);
    }

    pub fn dispatchMoePrefillDownNvfp4(
        self: *const KernelSet,
        ctx: *metal.Context,
        mid_addr: u64,
        expert_offs_addr: u64,
        sorted_rts_addr: u64,
        down_w_addr: u64,
        down_scales_addr: u64,
        down_scale2_addr: u64,
        out_addr: u64,
        params: MoePrefillParams,
    ) void {
        const p_addr = ctx.pushConstants(MoePrefillParams, &params);
        self.at.setAddr(0, mid_addr);
        self.at.setAddr(1, expert_offs_addr);
        self.at.setAddr(2, sorted_rts_addr);
        self.at.setAddr(3, down_w_addr);
        self.at.setAddr(4, down_scales_addr);
        self.at.setAddr(5, down_scale2_addr);
        self.at.setAddr(6, out_addr);
        self.at.setAddr(7, p_addr);
        ctx.setPipeline(self.moe_prefill_down_nvfp4);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(params.N, 64), params.num_experts, 1, self.nax_simd_width * 4, 1, 1);
    }

    pub fn dispatchMoePrefillGateUpSwigluBf16(
        self: *const KernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        expert_offs_addr: u64,
        sorted_rts_addr: u64,
        gate_w_addr: u64,
        up_w_addr: u64,
        mid_addr: u64,
        params: MoePrefillParams,
    ) void {
        const p_addr = ctx.pushConstants(MoePrefillParams, &params);
        self.at.setAddr(0, x_addr);
        self.at.setAddr(1, expert_offs_addr);
        self.at.setAddr(2, sorted_rts_addr);
        self.at.setAddr(3, gate_w_addr);
        self.at.setAddr(4, up_w_addr);
        self.at.setAddr(5, mid_addr);
        self.at.setAddr(6, p_addr);
        ctx.setPipeline(self.moe_prefill_gate_up_swiglu_bf16);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(params.N, 64), params.num_experts, 1, self.nax_simd_width * 4, 1, 1);
    }

    pub fn dispatchMoePrefillDownBf16(
        self: *const KernelSet,
        ctx: *metal.Context,
        mid_addr: u64,
        expert_offs_addr: u64,
        sorted_rts_addr: u64,
        down_w_addr: u64,
        out_addr: u64,
        params: MoePrefillParams,
    ) void {
        const p_addr = ctx.pushConstants(MoePrefillParams, &params);
        self.at.setAddr(0, mid_addr);
        self.at.setAddr(1, expert_offs_addr);
        self.at.setAddr(2, sorted_rts_addr);
        self.at.setAddr(3, down_w_addr);
        self.at.setAddr(4, out_addr);
        self.at.setAddr(5, p_addr);
        ctx.setPipeline(self.moe_prefill_down_bf16);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(params.N, 64), params.num_experts, 1, self.nax_simd_width * 4, 1, 1);
    }

    pub fn dispatchMoePrefillGateUpSwigluFp8(
        self: *const KernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        expert_offs_addr: u64,
        sorted_rts_addr: u64,
        gate_w_addr: u64,
        gate_scales_addr: u64,
        up_w_addr: u64,
        up_scales_addr: u64,
        mid_addr: u64,
        params: MoePrefillParams,
    ) void {
        const p_addr = ctx.pushConstants(MoePrefillParams, &params);
        self.at.setAddr(0, x_addr);
        self.at.setAddr(1, expert_offs_addr);
        self.at.setAddr(2, sorted_rts_addr);
        self.at.setAddr(3, gate_w_addr);
        self.at.setAddr(4, gate_scales_addr);
        self.at.setAddr(5, up_w_addr);
        self.at.setAddr(6, up_scales_addr);
        self.at.setAddr(7, mid_addr);
        self.at.setAddr(8, p_addr);
        ctx.setPipeline(self.moe_prefill_gate_up_swiglu_fp8);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(params.N, 4), params.num_experts, 1, 128, 1, 1);
    }

    pub fn dispatchMoePrefillDownFp8(
        self: *const KernelSet,
        ctx: *metal.Context,
        mid_addr: u64,
        expert_offs_addr: u64,
        sorted_rts_addr: u64,
        down_w_addr: u64,
        down_scales_addr: u64,
        out_addr: u64,
        params: MoePrefillParams,
    ) void {
        const p_addr = ctx.pushConstants(MoePrefillParams, &params);
        self.at.setAddr(0, mid_addr);
        self.at.setAddr(1, expert_offs_addr);
        self.at.setAddr(2, sorted_rts_addr);
        self.at.setAddr(3, down_w_addr);
        self.at.setAddr(4, down_scales_addr);
        self.at.setAddr(5, out_addr);
        self.at.setAddr(6, p_addr);
        ctx.setPipeline(self.moe_prefill_down_fp8);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(params.N, 4), params.num_experts, 1, 128, 1, 1);
    }

    // ------------------------------------------------------------------------
    // Phase 7 Metal 4.1 Dispatch Helpers (P7-L1, P7-L2, P7-L3, P7-L5, P7-L6, P7-L8)
    // ------------------------------------------------------------------------

    pub fn dispatchGemvBf16V3(self: *const KernelSet, ctx: *metal.Context, x_addr: u64, w_addr: u64, y_addr: u64, N: u32, K: u32) void {
        tiger.assertAlways(N > 0 and K > 0, "gemv_bf16_v3 positive dims");
        const params = GemvParams{ .M = 1, .N = N, .K = K };
        const p_addr = ctx.pushConstants(GemvParams, &params);
        self.at.setAddr(0, x_addr);
        self.at.setAddr(1, w_addr);
        self.at.setAddr(2, y_addr);
        self.at.setAddr(3, p_addr);
        ctx.setPipeline(self.gemv_bf16_v3);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(N, 8), 1, 1, 64, 1, 1);
    }

    pub fn dispatchGemvFp8V3(self: *const KernelSet, ctx: *metal.Context, x_addr: u64, w_addr: u64, scales_addr: u64, y_addr: u64, N: u32, K: u32, group_size: u32) void {
        tiger.assertAlways(N > 0 and K > 0, "gemv_fp8_v3 positive dims");
        const params = GemvParams{ .M = 1, .N = N, .K = K, .group_size = group_size };
        const p_addr = ctx.pushConstants(GemvParams, &params);
        self.at.setAddr(0, x_addr);
        self.at.setAddr(1, w_addr);
        self.at.setAddr(2, scales_addr);
        self.at.setAddr(3, y_addr);
        self.at.setAddr(4, p_addr);
        ctx.setPipeline(self.gemv_fp8_v3);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(N, 8), 1, 1, 64, 1, 1);
    }

    pub fn dispatchLmHeadBf16V3(self: *const KernelSet, ctx: *metal.Context, x_addr: u64, w_addr: u64, logits_addr: u64, params: LmHeadParams) void {
        const p_addr = ctx.pushConstants(LmHeadParams, &params);
        self.at.setAddr(0, x_addr);
        self.at.setAddr(1, w_addr);
        self.at.setAddr(2, logits_addr);
        self.at.setAddr(3, p_addr);
        ctx.setPipeline(self.lm_head_sharded_bf16_v3);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(params.V_local, 8), 1, 1, 64, 1, 1);
    }

    pub fn dispatchLmHeadFp8V3(self: *const KernelSet, ctx: *metal.Context, x_addr: u64, w_addr: u64, scales_addr: u64, logits_addr: u64, params: LmHeadParams) void {
        const p_addr = ctx.pushConstants(LmHeadParams, &params);
        self.at.setAddr(0, x_addr);
        self.at.setAddr(1, w_addr);
        self.at.setAddr(2, scales_addr);
        self.at.setAddr(3, logits_addr);
        self.at.setAddr(4, p_addr);
        ctx.setPipeline(self.lm_head_sharded_fp8_v3);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(params.V_local, 8), 1, 1, 64, 1, 1);
    }

    // P7-L2: Multi-row grouped MoE Verify v3 (tg=64, 2Rx4T GU grid=ceil(N/4), 4Rx2T DN grid=ceil(N/8))
    pub fn dispatchMoeVerifyGateUpSwigluNvfp4V3(self: *const KernelSet, ctx: *metal.Context, x_addr: u64, offsets_addr: u64, sorted_routes_addr: u64, gate_w_addr: u64, gate_scales_addr: u64, gate_scale2_addr: u64, up_w_addr: u64, up_scales_addr: u64, up_scale2_addr: u64, mid_addr: u64, indirect_addr: ?u64, params_in: MoePrefillParams) void {
        var params = params_in;
        if (indirect_addr != null) params.group_size |= MOE_COMPACT_FLAG;
        const p_addr = ctx.pushConstants(MoePrefillParams, &params);
        self.at.setAddr(0, x_addr);
        self.at.setAddr(1, offsets_addr);
        self.at.setAddr(2, sorted_routes_addr);
        self.at.setAddr(3, gate_w_addr);
        self.at.setAddr(4, gate_scales_addr);
        self.at.setAddr(5, gate_scale2_addr);
        self.at.setAddr(6, up_w_addr);
        self.at.setAddr(7, up_scales_addr);
        self.at.setAddr(8, up_scale2_addr);
        self.at.setAddr(9, mid_addr);
        self.at.setAddr(10, p_addr);
        ctx.setPipeline(self.moe_verify_gate_up_swiglu_nvfp4_v3);
        ctx.setArgTable(self.at);
        if (indirect_addr) |ind| ctx.dispatchTgIndirect(ind, 64, 1, 1) else ctx.dispatchTg(ceilDiv(params.N, 4), params.num_experts, 1, 64, 1, 1);
    }

    pub fn dispatchMoeVerifyDownNvfp4V3(self: *const KernelSet, ctx: *metal.Context, mid_addr: u64, offsets_addr: u64, sorted_routes_addr: u64, down_w_addr: u64, down_scales_addr: u64, down_scale2_addr: u64, out_addr: u64, indirect_addr: ?u64, params_in: MoePrefillParams) void {
        var params = params_in;
        if (indirect_addr != null) params.group_size |= MOE_COMPACT_FLAG;
        const p_addr = ctx.pushConstants(MoePrefillParams, &params);
        self.at.setAddr(0, mid_addr);
        self.at.setAddr(1, offsets_addr);
        self.at.setAddr(2, sorted_routes_addr);
        self.at.setAddr(3, down_w_addr);
        self.at.setAddr(4, down_scales_addr);
        self.at.setAddr(5, down_scale2_addr);
        self.at.setAddr(6, out_addr);
        self.at.setAddr(7, p_addr);
        ctx.setPipeline(self.moe_verify_down_nvfp4_v3);
        ctx.setArgTable(self.at);
        if (indirect_addr) |ind| ctx.dispatchTgIndirect(ind, 64, 1, 1) else ctx.dispatchTg(ceilDiv(params.N, 8), params.num_experts, 1, 64, 1, 1);
    }

    pub fn dispatchMoeVerifyGateUpSwigluBf16V3(self: *const KernelSet, ctx: *metal.Context, x_addr: u64, offsets_addr: u64, sorted_routes_addr: u64, gate_w_addr: u64, up_w_addr: u64, mid_addr: u64, indirect_addr: ?u64, params_in: MoePrefillParams) void {
        var params = params_in;
        if (indirect_addr != null) params.group_size |= MOE_COMPACT_FLAG;
        const p_addr = ctx.pushConstants(MoePrefillParams, &params);
        self.at.setAddr(0, x_addr);
        self.at.setAddr(1, offsets_addr);
        self.at.setAddr(2, sorted_routes_addr);
        self.at.setAddr(3, gate_w_addr);
        self.at.setAddr(4, up_w_addr);
        self.at.setAddr(5, mid_addr);
        self.at.setAddr(6, p_addr);
        ctx.setPipeline(self.moe_verify_gate_up_swiglu_bf16_v3);
        ctx.setArgTable(self.at);
        if (indirect_addr) |ind| ctx.dispatchTgIndirect(ind, 64, 1, 1) else ctx.dispatchTg(ceilDiv(params.N, 4), params.num_experts, 1, 64, 1, 1);
    }

    pub fn dispatchMoeVerifyDownBf16V3(self: *const KernelSet, ctx: *metal.Context, mid_addr: u64, offsets_addr: u64, sorted_routes_addr: u64, down_w_addr: u64, out_addr: u64, indirect_addr: ?u64, params_in: MoePrefillParams) void {
        var params = params_in;
        if (indirect_addr != null) params.group_size |= MOE_COMPACT_FLAG;
        const p_addr = ctx.pushConstants(MoePrefillParams, &params);
        self.at.setAddr(0, mid_addr);
        self.at.setAddr(1, offsets_addr);
        self.at.setAddr(2, sorted_routes_addr);
        self.at.setAddr(3, down_w_addr);
        self.at.setAddr(4, out_addr);
        self.at.setAddr(5, p_addr);
        ctx.setPipeline(self.moe_verify_down_bf16_v3);
        ctx.setArgTable(self.at);
        if (indirect_addr) |ind| ctx.dispatchTgIndirect(ind, 64, 1, 1) else ctx.dispatchTg(ceilDiv(params.N, 8), params.num_experts, 1, 64, 1, 1);
    }

    // P7-L3: Co-located [gate; up] + interleaved uchar2 scales + float2 scale2
    pub fn dispatchMoeGateUpSwigluNvfp4Fused(self: *const KernelSet, ctx: *metal.Context, x_addr: u64, inds_addr: u64, gate_up_w_addr: u64, gate_up_sc_addr: u64, gate_up_s2_addr: u64, mid_addr: u64, M: u32, N: u32, K: u32, top_k: u32) void {
        const params = MoeParams{ .M = M, .N = N, .K = K, .top_k = top_k };
        const p_addr = ctx.pushConstants(MoeParams, &params);
        self.at.setAddr(0, x_addr);
        self.at.setAddr(1, inds_addr);
        self.at.setAddr(2, gate_up_w_addr);
        self.at.setAddr(3, gate_up_sc_addr);
        self.at.setAddr(4, gate_up_s2_addr);
        self.at.setAddr(5, mid_addr);
        self.at.setAddr(6, p_addr);
        ctx.setPipeline(self.moe_gate_up_swiglu_nvfp4_fused);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(N, 4), M * top_k, 1, 128, 1, 1);
    }

    pub fn dispatchMoeVerifyGateUpSwigluNvfp4Fused(self: *const KernelSet, ctx: *metal.Context, x_addr: u64, offsets_addr: u64, sorted_routes_addr: u64, gate_up_w_addr: u64, gate_up_sc_addr: u64, gate_up_s2_addr: u64, mid_addr: u64, indirect_addr: ?u64, params_in: MoePrefillParams) void {
        var params = params_in;
        if (indirect_addr != null) params.group_size |= MOE_COMPACT_FLAG;
        const p_addr = ctx.pushConstants(MoePrefillParams, &params);
        self.at.setAddr(0, x_addr);
        self.at.setAddr(1, offsets_addr);
        self.at.setAddr(2, sorted_routes_addr);
        self.at.setAddr(3, gate_up_w_addr);
        self.at.setAddr(4, gate_up_sc_addr);
        self.at.setAddr(5, gate_up_s2_addr);
        self.at.setAddr(6, mid_addr);
        self.at.setAddr(7, p_addr);
        ctx.setPipeline(self.moe_verify_gate_up_swiglu_nvfp4_fused);
        ctx.setArgTable(self.at);
        if (indirect_addr) |ind| ctx.dispatchTgIndirect(ind, 64, 1, 1) else ctx.dispatchTg(ceilDiv(params.N, 4), params.num_experts, 1, 64, 1, 1);
    }

    pub fn dispatchMoeGateUpSwigluBf16Fused(self: *const KernelSet, ctx: *metal.Context, x_addr: u64, inds_addr: u64, gate_up_w_addr: u64, mid_addr: u64, M: u32, N: u32, K: u32, top_k: u32) void {
        const params = MoeParams{ .M = M, .N = N, .K = K, .top_k = top_k };
        const p_addr = ctx.pushConstants(MoeParams, &params);
        self.at.setAddr(0, x_addr);
        self.at.setAddr(1, inds_addr);
        self.at.setAddr(2, gate_up_w_addr);
        self.at.setAddr(3, mid_addr);
        self.at.setAddr(4, p_addr);
        ctx.setPipeline(self.moe_gate_up_swiglu_bf16_fused);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(N, 4), M * top_k, 1, 128, 1, 1);
    }

    pub fn dispatchMoeVerifyGateUpSwigluBf16Fused(self: *const KernelSet, ctx: *metal.Context, x_addr: u64, offsets_addr: u64, sorted_routes_addr: u64, gate_up_w_addr: u64, mid_addr: u64, indirect_addr: ?u64, params_in: MoePrefillParams) void {
        var params = params_in;
        if (indirect_addr != null) params.group_size |= MOE_COMPACT_FLAG;
        const p_addr = ctx.pushConstants(MoePrefillParams, &params);
        self.at.setAddr(0, x_addr);
        self.at.setAddr(1, offsets_addr);
        self.at.setAddr(2, sorted_routes_addr);
        self.at.setAddr(3, gate_up_w_addr);
        self.at.setAddr(4, mid_addr);
        self.at.setAddr(5, p_addr);
        ctx.setPipeline(self.moe_verify_gate_up_swiglu_bf16_fused);
        ctx.setArgTable(self.at);
        if (indirect_addr) |ind| ctx.dispatchTgIndirect(ind, 64, 1, 1) else ctx.dispatchTg(ceilDiv(params.N, 4), params.num_experts, 1, 64, 1, 1);
    }

    // P7-L5 & P7-L3 Prefill BM=64 & Fused MoE Prefill
    pub fn dispatchMoePrefillGateUpSwigluNvfp4Bm64(self: *const KernelSet, ctx: *metal.Context, x_addr: u64, expert_offs_addr: u64, sorted_rts_addr: u64, gate_w_addr: u64, gate_scales_addr: u64, gate_scale2_addr: u64, up_w_addr: u64, up_scales_addr: u64, up_scale2_addr: u64, mid_addr: u64, indirect_addr: ?u64, params_in: MoePrefillParams) void {
        var params = params_in;
        if (indirect_addr != null) params.group_size |= MOE_COMPACT_FLAG;
        const p_addr = ctx.pushConstants(MoePrefillParams, &params);
        self.at.setAddr(0, x_addr);
        self.at.setAddr(1, expert_offs_addr);
        self.at.setAddr(2, sorted_rts_addr);
        self.at.setAddr(3, gate_w_addr);
        self.at.setAddr(4, gate_scales_addr);
        self.at.setAddr(5, gate_scale2_addr);
        self.at.setAddr(6, up_w_addr);
        self.at.setAddr(7, up_scales_addr);
        self.at.setAddr(8, up_scale2_addr);
        self.at.setAddr(9, mid_addr);
        self.at.setAddr(10, p_addr);
        ctx.setPipeline(self.moe_prefill_gate_up_swiglu_nvfp4_bm64);
        ctx.setArgTable(self.at);
        if (indirect_addr) |ind| ctx.dispatchTgIndirect(ind, self.nax_simd_width * 8, 1, 1) else ctx.dispatchTg(ceilDiv(params.N, 64), params.num_experts, 1, self.nax_simd_width * 8, 1, 1);
    }

    pub fn dispatchMoePrefillDownNvfp4Bm64(self: *const KernelSet, ctx: *metal.Context, mid_addr: u64, expert_offs_addr: u64, sorted_rts_addr: u64, down_w_addr: u64, down_scales_addr: u64, down_scale2_addr: u64, out_addr: u64, indirect_addr: ?u64, params_in: MoePrefillParams) void {
        var params = params_in;
        if (indirect_addr != null) params.group_size |= MOE_COMPACT_FLAG;
        const p_addr = ctx.pushConstants(MoePrefillParams, &params);
        self.at.setAddr(0, mid_addr);
        self.at.setAddr(1, expert_offs_addr);
        self.at.setAddr(2, sorted_rts_addr);
        self.at.setAddr(3, down_w_addr);
        self.at.setAddr(4, down_scales_addr);
        self.at.setAddr(5, down_scale2_addr);
        self.at.setAddr(6, out_addr);
        self.at.setAddr(7, p_addr);
        ctx.setPipeline(self.moe_prefill_down_nvfp4_bm64);
        ctx.setArgTable(self.at);
        if (indirect_addr) |ind| ctx.dispatchTgIndirect(ind, self.nax_simd_width * 8, 1, 1) else ctx.dispatchTg(ceilDiv(params.N, 64), params.num_experts, 1, self.nax_simd_width * 8, 1, 1);
    }

    pub fn dispatchMoePrefillGateUpSwigluNvfp4Fused(self: *const KernelSet, ctx: *metal.Context, x_addr: u64, expert_offs_addr: u64, sorted_rts_addr: u64, gate_up_w_addr: u64, gate_up_sc_addr: u64, gate_up_s2_addr: u64, mid_addr: u64, use_bm64: bool, indirect_addr: ?u64, params_in: MoePrefillParams) void {
        var params = params_in;
        if (indirect_addr != null) params.group_size |= MOE_COMPACT_FLAG;
        const p_addr = ctx.pushConstants(MoePrefillParams, &params);
        self.at.setAddr(0, x_addr);
        self.at.setAddr(1, expert_offs_addr);
        self.at.setAddr(2, sorted_rts_addr);
        self.at.setAddr(3, gate_up_w_addr);
        self.at.setAddr(4, gate_up_sc_addr);
        self.at.setAddr(5, gate_up_s2_addr);
        self.at.setAddr(6, mid_addr);
        self.at.setAddr(7, p_addr);
        ctx.setPipeline(if (use_bm64) self.moe_prefill_gate_up_swiglu_nvfp4_bm64_fused else self.moe_prefill_gate_up_swiglu_nvfp4_fused);
        ctx.setArgTable(self.at);
        const tx = self.nax_simd_width * (if (use_bm64) @as(u32, 8) else @as(u32, 4));
        if (indirect_addr) |ind| ctx.dispatchTgIndirect(ind, tx, 1, 1) else ctx.dispatchTg(ceilDiv(params.N, 64), params.num_experts, 1, tx, 1, 1);
    }

    pub fn dispatchMoePrefillGateUpSwigluNvfp4Bm64Flat(
        self: *const KernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        expert_offs_addr: u64,
        sorted_rts_addr: u64,
        gate_up_w_addr: u64,
        gate_up_sc_addr: u64,
        gate_up_s2_addr: u64,
        mid_addr: u64,
        work_tiles_addr: u64,
        max_tiles: u32,
        params: MoePrefillParams,
    ) void {
        const p_addr = ctx.pushConstants(MoePrefillParams, &params);
        self.at.setAddr(0, x_addr);
        self.at.setAddr(1, expert_offs_addr);
        self.at.setAddr(2, sorted_rts_addr);
        self.at.setAddr(3, gate_up_w_addr);
        self.at.setAddr(4, gate_up_sc_addr);
        self.at.setAddr(5, gate_up_s2_addr);
        self.at.setAddr(6, mid_addr);
        self.at.setAddr(7, work_tiles_addr);
        self.at.setAddr(8, p_addr);
        ctx.setPipeline(self.moe_prefill_gate_up_swiglu_nvfp4_bm64_flat);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(params.N, 64), max_tiles, 1, self.nax_simd_width * 8, 1, 1);
    }

    pub fn dispatchMoePrefillDownNvfp4Bm64Flat(
        self: *const KernelSet,
        ctx: *metal.Context,
        mid_addr: u64,
        expert_offs_addr: u64,
        sorted_rts_addr: u64,
        down_w_addr: u64,
        down_scales_addr: u64,
        down_scale2_addr: u64,
        out_addr: u64,
        work_tiles_addr: u64,
        max_tiles: u32,
        params: MoePrefillParams,
    ) void {
        const p_addr = ctx.pushConstants(MoePrefillParams, &params);
        self.at.setAddr(0, mid_addr);
        self.at.setAddr(1, expert_offs_addr);
        self.at.setAddr(2, sorted_rts_addr);
        self.at.setAddr(3, down_w_addr);
        self.at.setAddr(4, down_scales_addr);
        self.at.setAddr(5, down_scale2_addr);
        self.at.setAddr(6, out_addr);
        self.at.setAddr(7, work_tiles_addr);
        self.at.setAddr(8, p_addr);
        ctx.setPipeline(self.moe_prefill_down_nvfp4_bm64_flat);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(params.N, 64), max_tiles, 1, self.nax_simd_width * 8, 1, 1);
    }

    pub fn dispatchMoeBuildWorkTiles128(
        self: *const KernelSet,
        ctx: *metal.Context,
        expert_offs_addr: u64,
        work_tiles_addr: u64,
        total_routes: u32,
        num_experts: u32,
    ) void {
        tiger.assertAlways(num_experts > 0 and num_experts <= 256, "moe_build_work_tiles_128 num_experts <= 256");
        const p = MoeBucketParams{ .total_routes = total_routes, .num_experts = num_experts };
        const p_addr = ctx.pushConstants(MoeBucketParams, &p);
        self.at.setAddr(0, expert_offs_addr);
        self.at.setAddr(1, work_tiles_addr);
        self.at.setAddr(2, p_addr);
        ctx.setPipeline(self.moe_build_work_tiles_128);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(1, 1, 1, 256, 1, 1);
    }

    pub fn dispatchMoePrefillGateUpSwigluNvfp4Seg128(
        self: *const KernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        expert_offs_addr: u64,
        sorted_rts_addr: u64,
        gate_up_w_addr: u64,
        gate_up_sc_addr: u64,
        gate_up_s2_addr: u64,
        mid_sorted_addr: u64,
        work_tiles_addr: u64,
        max_tiles: u32,
        params: MoePrefillParams,
    ) void {
        const p_addr = ctx.pushConstants(MoePrefillParams, &params);
        self.at.setAddr(0, x_addr);
        self.at.setAddr(1, expert_offs_addr);
        self.at.setAddr(2, sorted_rts_addr);
        self.at.setAddr(3, gate_up_w_addr);
        self.at.setAddr(4, gate_up_sc_addr);
        self.at.setAddr(5, gate_up_s2_addr);
        self.at.setAddr(6, mid_sorted_addr);
        self.at.setAddr(7, work_tiles_addr);
        self.at.setAddr(8, p_addr);
        ctx.setPipeline(self.moe_prefill_gate_up_swiglu_nvfp4_seg128);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(params.N, 32), max_tiles, 1, self.nax_simd_width * 8, 1, 1);
    }

    pub fn dispatchMoePrefillDownNvfp4Seg128(
        self: *const KernelSet,
        ctx: *metal.Context,
        mid_sorted_addr: u64,
        expert_offs_addr: u64,
        sorted_rts_addr: u64,
        down_w_addr: u64,
        down_scales_addr: u64,
        down_scale2_addr: u64,
        out_addr: u64,
        work_tiles_addr: u64,
        max_tiles: u32,
        params: MoePrefillParams,
    ) void {
        const p_addr = ctx.pushConstants(MoePrefillParams, &params);
        self.at.setAddr(0, mid_sorted_addr);
        self.at.setAddr(1, expert_offs_addr);
        self.at.setAddr(2, sorted_rts_addr);
        self.at.setAddr(3, down_w_addr);
        self.at.setAddr(4, down_scales_addr);
        self.at.setAddr(5, down_scale2_addr);
        self.at.setAddr(6, out_addr);
        self.at.setAddr(7, work_tiles_addr);
        self.at.setAddr(8, p_addr);
        ctx.setPipeline(self.moe_prefill_down_nvfp4_seg128);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(params.N, 64), max_tiles, 1, self.nax_simd_width * 8, 1, 1);
    }

    pub fn dispatchMoePrefillGateUpSwigluBf16Seg128(
        self: *const KernelSet,
        ctx: *metal.Context,
        x_addr: u64,
        expert_offs_addr: u64,
        sorted_rts_addr: u64,
        gate_up_w_addr: u64,
        mid_sorted_addr: u64,
        work_tiles_addr: u64,
        max_tiles: u32,
        params: MoePrefillParams,
    ) void {
        const p_addr = ctx.pushConstants(MoePrefillParams, &params);
        self.at.setAddr(0, x_addr);
        self.at.setAddr(1, expert_offs_addr);
        self.at.setAddr(2, sorted_rts_addr);
        self.at.setAddr(3, gate_up_w_addr);
        self.at.setAddr(4, mid_sorted_addr);
        self.at.setAddr(5, work_tiles_addr);
        self.at.setAddr(6, p_addr);
        ctx.setPipeline(self.moe_prefill_gate_up_swiglu_bf16_seg128);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(params.N, 32), max_tiles, 1, self.nax_simd_width * 8, 1, 1);
    }

    pub fn dispatchMoePrefillDownBf16Seg128(
        self: *const KernelSet,
        ctx: *metal.Context,
        mid_sorted_addr: u64,
        expert_offs_addr: u64,
        sorted_rts_addr: u64,
        down_w_addr: u64,
        out_addr: u64,
        work_tiles_addr: u64,
        max_tiles: u32,
        params: MoePrefillParams,
    ) void {
        const p_addr = ctx.pushConstants(MoePrefillParams, &params);
        self.at.setAddr(0, mid_sorted_addr);
        self.at.setAddr(1, expert_offs_addr);
        self.at.setAddr(2, sorted_rts_addr);
        self.at.setAddr(3, down_w_addr);
        self.at.setAddr(4, out_addr);
        self.at.setAddr(5, work_tiles_addr);
        self.at.setAddr(6, p_addr);
        ctx.setPipeline(self.moe_prefill_down_bf16_seg128);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(params.N, 64), max_tiles, 1, self.nax_simd_width * 8, 1, 1);
    }

    pub const MoeBucketEpParams = extern struct {
        total_routes: u32,
        num_local_experts: u32,
        rank: u32,
        world_size: u32 = 2,
    };

    pub const PostExpertCombineEpParams = extern struct {
        B: u32,
        K: u32 = constants.TOP_K,
        D: u32 = constants.MOE_HIDDEN_SIZE,
        eps: f32 = constants.RMS_NORM_EPS,
        rank: u32,
        world_size: u32 = 2,
        _pad0: u32 = 0,
        _pad1: u32 = 0,
    };

    pub fn dispatchMoeBuildBucketsEp(
        self: *const KernelSet,
        ctx: *metal.Context,
        inds_addr: u64,
        offsets_addr: u64,
        sorted_routes_addr: u64,
        total_routes: u32,
        num_local_experts: u32,
        rank: u32,
    ) void {
        tiger.assertAlways(num_local_experts > 0 and num_local_experts <= 256, "moe_build_buckets_ep num_local_experts <= 256");
        const p = MoeBucketEpParams{
            .total_routes = total_routes,
            .num_local_experts = num_local_experts,
            .rank = rank,
            .world_size = 2,
        };
        const p_addr = ctx.pushConstants(MoeBucketEpParams, &p);
        self.at.setAddr(0, inds_addr);
        self.at.setAddr(1, offsets_addr);
        self.at.setAddr(2, sorted_routes_addr);
        self.at.setAddr(3, p_addr);
        ctx.setPipeline(self.moe_build_expert_buckets_ep);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(1, 1, 1, 256, 1, 1);
    }

    pub const MoeBucketEpCompactParams = extern struct {
        total_routes: u32,
        num_local_experts: u32,
        grid_x_gu: u32,
        grid_x_dn: u32,
        rank: u32,
        world_size: u32 = 2,
        _pad0: u32 = 0,
        _pad1: u32 = 0,
    };

    pub fn dispatchMoeBuildBucketsEpCompact(
        self: *const KernelSet,
        ctx: *metal.Context,
        inds_addr: u64,
        offsets_addr: u64,
        sorted_routes_addr: u64,
        indirect_args_addr: u64,
        total_routes: u32,
        num_local_experts: u32,
        grid_x_gu: u32,
        grid_x_dn: u32,
        rank: u32,
    ) void {
        tiger.assertAlways(num_local_experts > 0 and num_local_experts <= 256, "moe_build_buckets_ep_compact num_local_experts <= 256");
        const p = MoeBucketEpCompactParams{
            .total_routes = total_routes,
            .num_local_experts = num_local_experts,
            .grid_x_gu = grid_x_gu,
            .grid_x_dn = grid_x_dn,
            .rank = rank,
            .world_size = 2,
        };
        const p_addr = ctx.pushConstants(MoeBucketEpCompactParams, &p);
        self.at.setAddr(0, inds_addr);
        self.at.setAddr(1, offsets_addr);
        self.at.setAddr(2, sorted_routes_addr);
        self.at.setAddr(3, indirect_args_addr);
        self.at.setAddr(4, p_addr);
        ctx.setPipeline(self.moe_build_expert_buckets_ep_compact);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(1, 1, 1, 256, 1, 1);
    }

    pub fn dispatchPostExpertNormCombineEp(
        self: *const KernelSet,
        ctx: *metal.Context,
        experts_addr: u64,
        expert_inds_addr: u64,
        weights_addr: u64,
        norm_w_addr: u64,
        out_addr: u64,
        params: PostExpertCombineEpParams,
    ) void {
        tiger.assertAlways(params.B > 0 and params.K > 0 and params.D > 0, "post_expert_norm_combine_ep positive dims");
        const p_addr = ctx.pushConstants(PostExpertCombineEpParams, &params);
        self.at.setAddr(0, experts_addr);
        self.at.setAddr(1, expert_inds_addr);
        self.at.setAddr(2, weights_addr);
        self.at.setAddr(3, norm_w_addr);
        self.at.setAddr(4, out_addr);
        self.at.setAddr(5, p_addr);
        ctx.setPipeline(self.post_expert_norm_combine_ep);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(params.B, 1, 1, 1024, 1, 1);
    }

    pub fn dispatchMoePrefillGateUpSwigluBf16Fused(self: *const KernelSet, ctx: *metal.Context, x_addr: u64, expert_offs_addr: u64, sorted_rts_addr: u64, gate_up_w_addr: u64, mid_addr: u64, indirect_addr: ?u64, params_in: MoePrefillParams) void {
        var params = params_in;
        if (indirect_addr != null) params.group_size |= MOE_COMPACT_FLAG;
        const p_addr = ctx.pushConstants(MoePrefillParams, &params);
        self.at.setAddr(0, x_addr);
        self.at.setAddr(1, expert_offs_addr);
        self.at.setAddr(2, sorted_rts_addr);
        self.at.setAddr(3, gate_up_w_addr);
        self.at.setAddr(4, mid_addr);
        self.at.setAddr(5, p_addr);
        ctx.setPipeline(self.moe_prefill_gate_up_swiglu_bf16_fused);
        ctx.setArgTable(self.at);
        if (indirect_addr) |ind| ctx.dispatchTgIndirect(ind, self.nax_simd_width * 4, 1, 1) else ctx.dispatchTg(ceilDiv(params.N, 64), params.num_experts, 1, self.nax_simd_width * 4, 1, 1);
    }

    // P7-L8 & P7-L6: Unified BK=64 vectorized FlashDecode v2 + Tree QK-Norm/RoPE + Tree KV Compaction
    pub fn dispatchLmHeadBf16Nax(self: *const KernelSet, ctx: *metal.Context, x_addr: u64, w_addr: u64, logits_addr: u64, params: LmHeadParams) void {
        const use32 = params.M > 16;
        const p_addr = ctx.pushConstants(LmHeadParams, &params);
        self.at.setAddr(0, x_addr);
        self.at.setAddr(1, w_addr);
        self.at.setAddr(2, logits_addr);
        self.at.setAddr(3, p_addr);
        ctx.setPipeline(if (use32) self.lm_head_sharded_bf16_nax32 else self.lm_head_sharded_bf16_nax);
        ctx.setArgTable(self.at);
        if (use32) {
            ctx.dispatchTg(ceilDiv(params.V_local, 64), ceilDiv(params.M, 32), 1, self.nax_simd_width * 4, 1, 1);
        } else {
            ctx.dispatchTg(ceilDiv(params.V_local, 32), ceilDiv(params.M, 16), 1, self.nax_simd_width * 2, 1, 1);
        }
    }

    pub fn dispatchLmHeadFp8Nax(self: *const KernelSet, ctx: *metal.Context, x_bf16_addr: u64, x_fp16_addr: u64, w_addr: u64, sc_addr: u64, logits_addr: u64, params: LmHeadParams) void {
        self.dispatchBf16ToFp16(ctx, x_bf16_addr, x_fp16_addr, params.M * params.K);
        ctx.barrier();
        const use32 = params.M > 16;
        const p_addr = ctx.pushConstants(LmHeadParams, &params);
        self.at.setAddr(0, x_fp16_addr);
        self.at.setAddr(1, w_addr);
        self.at.setAddr(2, sc_addr);
        self.at.setAddr(3, logits_addr);
        self.at.setAddr(4, p_addr);
        ctx.setPipeline(if (use32) self.lm_head_sharded_fp8_nax32 else self.lm_head_sharded_fp8_nax);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(ceilDiv(params.V_local, 64), if (use32) ceilDiv(params.M, 32) else ceilDiv(params.M, 16), 1, self.nax_simd_width * 4, 1, 1);
    }

    pub fn dispatchFlashDecodeV2(self: *const KernelSet, ctx: *metal.Context, q_addr: u64, k_cache_addr: u64, v_cache_addr: u64, k_scales_addr: u64, v_scales_addr: u64, gate_addr: u64, out_addr: u64, partial_o_addr: u64, partial_ml_addr: u64, page_table_addr: u64, seq_slots_addr: u64, seq_pos_addr: u64, params: FlashDecodeV2Params) void {
        self.dispatchFlashDecodeV2Ex(ctx, q_addr, k_cache_addr, v_cache_addr, k_scales_addr, v_scales_addr, gate_addr, out_addr, partial_o_addr, partial_ml_addr, page_table_addr, seq_slots_addr, seq_pos_addr, params, false);
    }

    pub fn dispatchFlashDecodeV2Ex(self: *const KernelSet, ctx: *metal.Context, q_addr: u64, k_cache_addr: u64, v_cache_addr: u64, k_scales_addr: u64, v_scales_addr: u64, gate_addr: u64, out_addr: u64, partial_o_addr: u64, partial_ml_addr: u64, page_table_addr: u64, seq_slots_addr: u64, seq_pos_addr: u64, params: FlashDecodeV2Params, use_shared_kv: bool) void {
        tiger.assertAlways(params.B > 0 and params.HQ > 0 and params.HK > 0 and (params.HQ % params.HK == 0), "flash_decode_v2 dims");
        const p_addr = ctx.pushConstants(FlashDecodeV2Params, &params);
        if (params.num_splits <= 1) {
            self.at.setAddr(0, q_addr);
            self.at.setAddr(1, k_cache_addr);
            self.at.setAddr(2, v_cache_addr);
            self.at.setAddr(3, k_scales_addr);
            self.at.setAddr(4, v_scales_addr);
            self.at.setAddr(5, gate_addr);
            self.at.setAddr(6, out_addr);
            self.at.setAddr(7, page_table_addr);
            self.at.setAddr(8, seq_slots_addr);
            self.at.setAddr(9, seq_pos_addr);
            self.at.setAddr(10, p_addr);
            ctx.setPipeline(self.flash_decode_gqa_gate_v2);
            ctx.setArgTable(self.at);
            ctx.dispatchTg(params.HK, params.B, 1, 256, 1, 1);
        } else {
            self.at.setAddr(0, q_addr);
            self.at.setAddr(1, k_cache_addr);
            self.at.setAddr(2, v_cache_addr);
            self.at.setAddr(3, k_scales_addr);
            self.at.setAddr(4, v_scales_addr);
            self.at.setAddr(5, partial_o_addr);
            self.at.setAddr(6, partial_ml_addr);
            self.at.setAddr(7, page_table_addr);
            self.at.setAddr(8, seq_slots_addr);
            self.at.setAddr(9, seq_pos_addr);
            self.at.setAddr(10, p_addr);
            if (use_shared_kv and params.batched_pos == 0 and params.B >= 2 and params.B <= 12) {
                ctx.setPipeline(self.flash_decode_shared_kv_v2);
                ctx.setArgTable(self.at);
                ctx.dispatchTg(params.num_splits, params.HK, 1, 256, 1, 1);
            } else {
                ctx.setPipeline(self.flash_decode_splitk_v2);
                ctx.setArgTable(self.at);
                ctx.dispatchTg(params.num_splits, params.HK, params.B, 256, 1, 1);
            }

            ctx.barrier();

            const red_params = FlashDecodeParams{
                .B = params.B,
                .HQ = params.HQ,
                .HK = params.HK,
                .D = params.D,
                .pos_offset = params.pos_offset,
                .window_size = params.window_size,
                .kv_capacity = params.kv_capacity,
                .is_sliding = params.is_sliding,
                .kv_mode = params.kv_mode,
                .num_splits = params.num_splits,
                .gate_row_stride = params.gate_row_stride,
                .gate_col_offset = params.gate_col_offset,
                .attn_scale = params.attn_scale,
                .rms_eps = params.rms_eps,
            };
            const red_p_addr = ctx.pushConstants(FlashDecodeParams, &red_params);
            self.at.setAddr(0, partial_o_addr);
            self.at.setAddr(1, partial_ml_addr);
            self.at.setAddr(2, gate_addr);
            self.at.setAddr(3, out_addr);
            self.at.setAddr(4, red_p_addr);
            ctx.setPipeline(self.flash_decode_reduce_gate);
            ctx.setArgTable(self.at);
            ctx.dispatchTg(ceilDiv(params.B * params.HQ, 8), 1, 1, 256, 1, 1);
        }
    }

    pub fn dispatchQkNormRopeKvStoreTree(self: *const KernelSet, ctx: *metal.Context, qkvg_addr: u64, q_out_addr: u64, k_cache_addr: u64, v_cache_addr: u64, k_scales_addr: u64, v_scales_addr: u64, page_table_addr: u64, params: QkNormRopeTreeParams) void {
        const p_addr = ctx.pushConstants(QkNormRopeTreeParams, &params);
        self.at.setAddr(0, qkvg_addr);
        self.at.setAddr(1, q_out_addr);
        self.at.setAddr(2, k_cache_addr);
        self.at.setAddr(3, v_cache_addr);
        self.at.setAddr(4, k_scales_addr);
        self.at.setAddr(5, v_scales_addr);
        self.at.setAddr(6, page_table_addr);
        self.at.setAddr(7, p_addr);
        ctx.setPipeline(self.qk_norm_rope_kv_store_tree);
        ctx.setArgTable(self.at);
        const total_heads = params.B * (params.HQ + 2 * params.HK);
        ctx.dispatchTg(ceilDiv(total_heads, 8), 1, 1, 256, 1, 1);
    }

    pub fn dispatchCompactKvTreePath(self: *const KernelSet, ctx: *metal.Context, k_cache_addr: u64, v_cache_addr: u64, k_scales_addr: u64, v_scales_addr: u64, page_table_addr: u64, params: CompactKvTreeParams) void {
        if (params.count <= 1) return;
        const p_addr = ctx.pushConstants(CompactKvTreeParams, &params);
        self.at.setAddr(0, k_cache_addr);
        self.at.setAddr(1, v_cache_addr);
        self.at.setAddr(2, k_scales_addr);
        self.at.setAddr(3, v_scales_addr);
        self.at.setAddr(4, page_table_addr);
        self.at.setAddr(5, p_addr);
        ctx.setPipeline(self.compact_kv_tree_path);
        ctx.setArgTable(self.at);
        ctx.dispatchTg(params.HK, 1, 1, 32, 1, 1);
    }
};

test "kernel param struct sizes match Metal ABI" {
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(GemvParams));
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(MoeParams));
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(LmHeadParams));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(TopKParams));
    try std.testing.expectEqual(@as(usize, 528), @sizeOf(LocalTopKOutput));
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(EmbedNormParams));
    try std.testing.expectEqual(@as(usize, 48), @sizeOf(QkNormRopeParams));
    try std.testing.expectEqual(@as(usize, 56), @sizeOf(FlashDecodeParams));
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(NormAddNormParams));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(RouterGemvParams));
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(ExpertRoutingParams));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(PostExpertCombineParams));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(RmsNormParams));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(GemmNaxParams));
    try std.testing.expectEqual(@as(usize, 56), @sizeOf(FlashPrefillParams));
    try std.testing.expectEqual(@as(usize, 64), @sizeOf(QkNormRopePagedParams));
    try std.testing.expectEqual(@as(usize, 72), @sizeOf(FlashDecodePagedParams));
    try std.testing.expectEqual(@as(usize, 64), @sizeOf(FlashPrefillPagedParams));
    try std.testing.expectEqual(@as(usize, 8), @sizeOf(MoeBucketParams));
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(MoePrefillParams));
}

test "moe_verify_nvfp4 and moe_verify_bf16 bit-exact vs moe_decode on B=8" {
    var ctx = try metal.Context.init("zig-out/bin/muse_spark.metallib");
    defer ctx.deinit();
    var ks = try KernelSet.init(&ctx);
    defer ks.deinit();

    const B: u32 = 8;
    const K: u32 = 4096;
    const E: u32 = 256; // exact Muse Spark E=256 (tests all 8 SIMD groups in moe_build_expert_buckets!)
    const TOP_K: u32 = 8;

    const x_buf = try ctx.allocBuf(B * K * 2);
    defer ctx.freeBuf(x_buf);
    const inds_buf = try ctx.allocBuf(B * TOP_K * 4);
    defer ctx.freeBuf(inds_buf);
    const offs_buf = try ctx.allocBuf((E + 1) * 4);
    defer ctx.freeBuf(offs_buf);
    const srts_buf = try ctx.allocBuf(B * TOP_K * 4);
    defer ctx.freeBuf(srts_buf);

    // Test BF16 L0/L61 experts (smaller N=256, K=512 to stay fast) + NVFP4 L1-60 experts (full E=256, N=256, K=2048)
    const test_N: u32 = 256;
    const test_K: u32 = 2048;
    const gw_buf = try ctx.allocBuf(@as(usize, E) * test_N * (test_K / 2));
    defer ctx.freeBuf(gw_buf);
    const gs_buf = try ctx.allocBuf(@as(usize, E) * test_N * (test_K / 16));
    defer ctx.freeBuf(gs_buf);
    const gs2_buf = try ctx.allocBuf(E * 4);
    defer ctx.freeBuf(gs2_buf);
    const uw_buf = try ctx.allocBuf(@as(usize, E) * test_N * (test_K / 2));
    defer ctx.freeBuf(uw_buf);
    const us_buf = try ctx.allocBuf(@as(usize, E) * test_N * (test_K / 16));
    defer ctx.freeBuf(us_buf);
    const us2_buf = try ctx.allocBuf(E * 4);
    defer ctx.freeBuf(us2_buf);

    const bf_N: u32 = 128;
    const bf_K: u32 = 256;
    const bfgw_buf = try ctx.allocBuf(@as(usize, E) * bf_N * bf_K * 2);
    defer ctx.freeBuf(bfgw_buf);
    const bfuw_buf = try ctx.allocBuf(@as(usize, E) * bf_N * bf_K * 2);
    defer ctx.freeBuf(bfuw_buf);
    const bfdw_buf = try ctx.allocBuf(@as(usize, E) * bf_K * bf_N * 2);
    defer ctx.freeBuf(bfdw_buf);

    const mid_ref = try ctx.allocBuf(B * TOP_K * test_N * 2);
    defer ctx.freeBuf(mid_ref);
    const mid_ver = try ctx.allocBuf(B * TOP_K * test_N * 2);
    defer ctx.freeBuf(mid_ver);
    const out_ref = try ctx.allocBuf(B * TOP_K * test_K * 2);
    defer ctx.freeBuf(out_ref);
    const out_ver = try ctx.allocBuf(B * TOP_K * test_K * 2);
    defer ctx.freeBuf(out_ver);
    try ctx.commitResidency();

    var state: u64 = 0x123456789ABCDEF0;
    const nextByte = struct {
        fn f(s: *u64) u8 {
            s.* = s.* *% 6364136223846793005 +% 1442695040888963407;
            return @intCast((s.* >> 56) & 0xFF);
        }
    }.f;

    const x_u16 = x_buf.slice(u16);
    for (x_u16, 0..) |*v, i| {
        const sign: u16 = if ((i & 1) == 0) 0 else 0x8000;
        v.* = sign | @as(u16, 0x3E00 + @as(u16, nextByte(&state) & 0xFF));
    }
    const inds = inds_buf.slice(u32);
    for (0..B) |t| {
        inds[t * TOP_K + 0] = 0;
        inds[t * TOP_K + 1] = 255; // last expert in SG 7!
        inds[t * TOP_K + 2] = 127; // boundary of SG 3!
        inds[t * TOP_K + 3] = 128; // start of SG 4!
        for (4..TOP_K) |k| inds[t * TOP_K + k] = @intCast((t * 37 + k * 53) % E);
    }
    for (gw_buf.contents()[0..gw_buf.size()]) |*b| b.* = nextByte(&state);
    for (uw_buf.contents()[0..uw_buf.size()]) |*b| b.* = nextByte(&state);
    for (gs_buf.contents()[0..gs_buf.size()]) |*b| b.* = 0x30 | (nextByte(&state) & 0x1F);
    for (us_buf.contents()[0..us_buf.size()]) |*b| b.* = 0x30 | (nextByte(&state) & 0x1F);
    for (gs2_buf.slice(f32)[0..E], 0..) |*v, i| v.* = 0.25 + @as(f32, @floatFromInt(i % 17)) * 0.03;
    for (us2_buf.slice(f32)[0..E], 0..) |*v, i| v.* = 0.20 + @as(f32, @floatFromInt(i % 19)) * 0.02;
    for (bfgw_buf.slice(u16), 0..) |*v, i| v.* = (if ((i & 1) == 0) @as(u16, 0) else 0x8000) | @as(u16, 0x3D00 + @as(u16, nextByte(&state) & 0xFF));
    for (bfuw_buf.slice(u16), 0..) |*v, i| v.* = (if ((i & 1) == 0) @as(u16, 0) else 0x8000) | @as(u16, 0x3D00 + @as(u16, nextByte(&state) & 0xFF));
    for (bfdw_buf.slice(u16), 0..) |*v, i| v.* = (if ((i & 1) == 0) @as(u16, 0) else 0x8000) | @as(u16, 0x3D00 + @as(u16, nextByte(&state) & 0xFF));

    // 1. Test NVFP4 at E=256
    try ctx.cmdBegin();
    try ctx.encBegin();
    ks.dispatchMoeGateUpSwigluNvfp4(&ctx, x_buf.gpuAddr(), inds_buf.gpuAddr(), gw_buf.gpuAddr(), gs_buf.gpuAddr(), gs2_buf.gpuAddr(), uw_buf.gpuAddr(), us_buf.gpuAddr(), us2_buf.gpuAddr(), mid_ref.gpuAddr(), B, test_N, test_K, TOP_K);
    ctx.barrier();
    ks.dispatchMoeDownNvfp4(&ctx, mid_ref.gpuAddr(), inds_buf.gpuAddr(), gw_buf.gpuAddr(), gs_buf.gpuAddr(), gs2_buf.gpuAddr(), out_ref.gpuAddr(), B, test_K, test_N, TOP_K);
    ctx.barrier();
    ks.dispatchMoeBuildBuckets(&ctx, inds_buf.gpuAddr(), offs_buf.gpuAddr(), srts_buf.gpuAddr(), B * TOP_K, E);
    ctx.barrier();
    ks.dispatchMoeVerifyGateUpSwigluNvfp4(&ctx, x_buf.gpuAddr(), offs_buf.gpuAddr(), srts_buf.gpuAddr(), gw_buf.gpuAddr(), gs_buf.gpuAddr(), gs2_buf.gpuAddr(), uw_buf.gpuAddr(), us_buf.gpuAddr(), us2_buf.gpuAddr(), mid_ver.gpuAddr(), .{ .B = B, .N = test_N, .K = test_K, .top_k = TOP_K, .num_experts = E });
    ctx.barrier();
    ks.dispatchMoeVerifyDownNvfp4(&ctx, mid_ver.gpuAddr(), offs_buf.gpuAddr(), srts_buf.gpuAddr(), gw_buf.gpuAddr(), gs_buf.gpuAddr(), gs2_buf.gpuAddr(), out_ver.gpuAddr(), .{ .B = B, .N = test_K, .K = test_N, .top_k = TOP_K, .num_experts = E });
    ctx.encEnd();
    try ctx.submitAndWaitFast();

    var mid_diffs: usize = 0;
    for (mid_ref.slice(u16), mid_ver.slice(u16)) |a, b| {
        if (a != b) mid_diffs += 1;
    }
    var out_diffs: usize = 0;
    for (out_ref.slice(u16), out_ver.slice(u16)) |a, b| {
        if (a != b) out_diffs += 1;
    }
    if (mid_diffs > 0 or out_diffs > 0) {
        std.debug.print("moe_verify NVFP4 E=256 diff: mid={d} out={d}\n", .{ mid_diffs, out_diffs });
    }
    try std.testing.expectEqual(@as(usize, 0), mid_diffs);
    try std.testing.expectEqual(@as(usize, 0), out_diffs);

    // 2. Test BF16 at E=256
    try ctx.cmdBegin();
    try ctx.encBegin();
    ks.dispatchMoeGateUpSwigluBf16(&ctx, x_buf.gpuAddr(), inds_buf.gpuAddr(), bfgw_buf.gpuAddr(), bfuw_buf.gpuAddr(), mid_ref.gpuAddr(), B, bf_N, bf_K, TOP_K);
    ctx.barrier();
    ks.dispatchMoeDownBf16(&ctx, mid_ref.gpuAddr(), inds_buf.gpuAddr(), bfdw_buf.gpuAddr(), out_ref.gpuAddr(), B, bf_K, bf_N, TOP_K);
    ctx.barrier();
    ks.dispatchMoeVerifyGateUpSwigluBf16(&ctx, x_buf.gpuAddr(), offs_buf.gpuAddr(), srts_buf.gpuAddr(), bfgw_buf.gpuAddr(), bfuw_buf.gpuAddr(), mid_ver.gpuAddr(), .{ .B = B, .N = bf_N, .K = bf_K, .top_k = TOP_K, .num_experts = E });
    ctx.barrier();
    ks.dispatchMoeVerifyDownBf16(&ctx, mid_ver.gpuAddr(), offs_buf.gpuAddr(), srts_buf.gpuAddr(), bfdw_buf.gpuAddr(), out_ver.gpuAddr(), .{ .B = B, .N = bf_K, .K = bf_N, .top_k = TOP_K, .num_experts = E });
    ctx.encEnd();
    try ctx.submitAndWaitFast();

    var bf_mid_diffs: usize = 0;
    for (mid_ref.slice(u16)[0 .. B * TOP_K * bf_N], mid_ver.slice(u16)[0 .. B * TOP_K * bf_N]) |a, b| {
        if (a != b) bf_mid_diffs += 1;
    }
    var bf_out_diffs: usize = 0;
    for (out_ref.slice(u16)[0 .. B * TOP_K * bf_K], out_ver.slice(u16)[0 .. B * TOP_K * bf_K]) |a, b| {
        if (a != b) bf_out_diffs += 1;
    }
    if (bf_mid_diffs > 0 or bf_out_diffs > 0) {
        std.debug.print("moe_verify BF16 E=256 diff: mid={d} out={d}\n", .{ bf_mid_diffs, bf_out_diffs });
    }
    try std.testing.expectEqual(@as(usize, 0), bf_mid_diffs);
    try std.testing.expectEqual(@as(usize, 0), bf_out_diffs);
}

test "P6-L1 gemv_*_b1 and lm_head_sharded_*_b1 GPU parity (aligned & odd shapes)" {
    var ctx = try metal.Context.init("zig-out/bin/muse_spark.metallib");
    defer ctx.deinit();
    var ks = try KernelSet.init(&ctx);
    defer ks.deinit();

    var state: u64 = 0xCAFEBABE12345678;
    const nextByte = struct {
        fn f(s: *u64) u8 {
            s.* = s.* *% 6364136223846793005 +% 1442695040888963407;
            return @intCast((s.* >> 56) & 0xFF);
        }
    }.f;
    const bf16ToF32 = struct {
        fn f(b: u16) f32 {
            return @bitCast(@as(u32, b) << 16);
        }
    }.f;

    const shapes = [_][2]u32{
        .{ 256, 2048 }, // aligned multiple of 1024 (hits smX fast path)
        .{ 37, 1344 }, // non-multiple of 16 N, remainder > 0 after 1024 K
        .{ 19, 135 }, // odd N and odd K (hits scalar tail for bf16/fp8)
    };

    for (shapes) |sh| {
        const N = sh[0];
        const K = sh[1];

        const x_buf = try ctx.allocBuf(K * 2);
        defer ctx.freeBuf(x_buf);
        const w_bf16 = try ctx.allocBuf(@as(usize, N) * K * 2);
        defer ctx.freeBuf(w_bf16);
        const w_fp8 = try ctx.allocBuf(@as(usize, N) * K);
        defer ctx.freeBuf(w_fp8);
        const sc_fp8 = try ctx.allocBuf(@as(usize, N) * 4);
        defer ctx.freeBuf(sc_fp8);
        const y_ref = try ctx.allocBuf(N * 2);
        defer ctx.freeBuf(y_ref);
        const y_b1 = try ctx.allocBuf(N * 2);
        defer ctx.freeBuf(y_b1);
        const l_ref = try ctx.allocBuf(N * 4);
        defer ctx.freeBuf(l_ref);
        const l_b1 = try ctx.allocBuf(N * 4);
        defer ctx.freeBuf(l_b1);
        try ctx.commitResidency();

        for (x_buf.slice(u16), 0..) |*v, i| {
            v.* = (if ((i & 1) == 0) @as(u16, 0) else 0x8000) | @as(u16, 0x3D80 + @as(u16, nextByte(&state) & 0x7F));
        }
        for (w_bf16.slice(u16), 0..) |*v, i| {
            v.* = (if ((i & 1) == 0) @as(u16, 0) else 0x8000) | @as(u16, 0x3D00 + @as(u16, nextByte(&state) & 0x7F));
        }
        for (w_fp8.contents()[0..w_fp8.size()]) |*b| {
            // Valid E4M3FN non-NaN values
            const raw = nextByte(&state);
            b.* = (raw & 0x80) | ((raw & 0x7F) % 0x7E);
        }
        for (sc_fp8.slice(f32)[0..N], 0..) |*v, i| {
            v.* = 0.02 + @as(f32, @floatFromInt(i % 13)) * 0.005;
        }

        const lm_p = LmHeadParams{
            .M = 1,
            .V_local = N,
            .K = K,
            .group_size = 0,
            .output_multiplier = constants.OUTPUT_MULTIPLIER,
            .softcap = constants.FINAL_LOGIT_SOFTCAP,
        };
        const fp8ToF32 = struct {
            fn f(b: u8) f32 {
                const s: u32 = @as(u32, b & 0x80) << 24;
                const mag: u32 = b & 0x7F;
                const e: u32 = mag >> 3;
                const m: u32 = mag & 0x7;
                if (e == 0) {
                    const sub: f32 = @as(f32, @floatFromInt(m)) * (1.0 / 512.0);
                    return @bitCast(s | @as(u32, @bitCast(sub)));
                }
                return @bitCast(s | ((e + 120) << 23) | (m << 20));
            }
        }.f;

        // BF16 GEMV + LM head (compare against exact CPU FP64 + baseline GPU when K%8==0)
        try ctx.cmdBegin();
        try ctx.encBegin();
        if ((K % 8) == 0) {
            ks.dispatchGemvBf16(&ctx, x_buf.gpuAddr(), w_bf16.gpuAddr(), y_ref.gpuAddr(), 1, N, K);
            ks.dispatchLmHeadBf16(&ctx, x_buf.gpuAddr(), w_bf16.gpuAddr(), l_ref.gpuAddr(), lm_p);
        }
        ks.dispatchGemvBf16B1(&ctx, x_buf.gpuAddr(), w_bf16.gpuAddr(), y_b1.gpuAddr(), N, K);
        ks.dispatchLmHeadBf16B1(&ctx, x_buf.gpuAddr(), w_bf16.gpuAddr(), l_b1.gpuAddr(), lm_p);
        ctx.encEnd();
        try ctx.submitAndWaitFast();

        for (0..N) |i| {
            var cpu_acc: f64 = 0.0;
            for (0..K) |k| {
                cpu_acc += @as(f64, bf16ToF32(x_buf.slice(u16)[k])) * @as(f64, bf16ToF32(w_bf16.slice(u16)[i * K + k]));
            }
            const cpu_y: f32 = @floatCast(cpu_acc);
            const cpu_l: f32 = @floatCast(std.math.tanh(@as(f64, std.math.clamp(cpu_y * lm_p.output_multiplier / lm_p.softcap, -20.0, 20.0))) * lm_p.softcap);
            const yb = bf16ToF32(y_b1.slice(u16)[i]);
            const tol_y = @max(@as(f32, 1e-2), @abs(cpu_y) * 0.01);
            if (@abs(cpu_y - yb) > tol_y) {
                std.debug.print("BF16 GEMV CPU mismatch N={d} K={d} i={d}: cpu={d} b1={d}\n", .{ N, K, i, cpu_y, yb });
                return error.TestExpectedEqual;
            }
            const lb = l_b1.slice(f32)[i];
            const tol_l = @max(@as(f32, 1e-3), @abs(cpu_l) * 1e-4);
            if (@abs(cpu_l - lb) > tol_l) {
                std.debug.print("BF16 LM CPU mismatch N={d} K={d} i={d}: cpu={d} b1={d}\n", .{ N, K, i, cpu_l, lb });
                return error.TestExpectedEqual;
            }
            if ((K % 8) == 0) {
                const yr = bf16ToF32(y_ref.slice(u16)[i]);
                if (@abs(yr - yb) > tol_y) {
                    std.debug.print("BF16 GEMV ref mismatch N={d} K={d} i={d}: ref={d} b1={d}\n", .{ N, K, i, yr, yb });
                    return error.TestExpectedEqual;
                }
                const lr = l_ref.slice(f32)[i];
                if (@abs(lr - lb) > tol_l) {
                    std.debug.print("BF16 LM ref mismatch N={d} K={d} i={d}: ref={d} b1={d}\n", .{ N, K, i, lr, lb });
                    return error.TestExpectedEqual;
                }
            }
        }

        // FP8 GEMV + LM head (per-row scale; CPU FP64 + baseline GPU when K%16==0)
        try ctx.cmdBegin();
        try ctx.encBegin();
        if ((K % 16) == 0) {
            ks.dispatchGemvFp8(&ctx, x_buf.gpuAddr(), w_fp8.gpuAddr(), sc_fp8.gpuAddr(), y_ref.gpuAddr(), 1, N, K, 0);
            ks.dispatchLmHeadFp8(&ctx, x_buf.gpuAddr(), w_fp8.gpuAddr(), sc_fp8.gpuAddr(), l_ref.gpuAddr(), lm_p);
        }
        ks.dispatchGemvFp8B1(&ctx, x_buf.gpuAddr(), w_fp8.gpuAddr(), sc_fp8.gpuAddr(), y_b1.gpuAddr(), N, K, 0);
        ks.dispatchLmHeadFp8B1(&ctx, x_buf.gpuAddr(), w_fp8.gpuAddr(), sc_fp8.gpuAddr(), l_b1.gpuAddr(), lm_p);
        ctx.encEnd();
        try ctx.submitAndWaitFast();

        for (0..N) |i| {
            var cpu_acc: f64 = 0.0;
            for (0..K) |k| {
                cpu_acc += @as(f64, bf16ToF32(x_buf.slice(u16)[k])) * @as(f64, fp8ToF32(w_fp8.contents()[i * K + k]));
            }
            const cpu_y: f32 = @floatCast(cpu_acc * @as(f64, sc_fp8.slice(f32)[i]));
            const cpu_l: f32 = @floatCast(std.math.tanh(@as(f64, std.math.clamp(cpu_y * lm_p.output_multiplier / lm_p.softcap, -20.0, 20.0))) * lm_p.softcap);
            const yb = bf16ToF32(y_b1.slice(u16)[i]);
            const tol_y = @max(@as(f32, 1e-2), @abs(cpu_y) * 0.01);
            if (@abs(cpu_y - yb) > tol_y) {
                std.debug.print("FP8 GEMV CPU mismatch N={d} K={d} i={d}: cpu={d} b1={d}\n", .{ N, K, i, cpu_y, yb });
                return error.TestExpectedEqual;
            }
            const lb = l_b1.slice(f32)[i];
            const tol_l = @max(@as(f32, 1e-3), @abs(cpu_l) * 1e-4);
            if (@abs(cpu_l - lb) > tol_l) {
                std.debug.print("FP8 LM CPU mismatch N={d} K={d} i={d}: cpu={d} b1={d}\n", .{ N, K, i, cpu_l, lb });
                return error.TestExpectedEqual;
            }
            if ((K % 16) == 0) {
                const yr = bf16ToF32(y_ref.slice(u16)[i]);
                if (@abs(yr - yb) > tol_y) {
                    std.debug.print("FP8 GEMV ref mismatch N={d} K={d} i={d}: ref={d} b1={d}\n", .{ N, K, i, yr, yb });
                    return error.TestExpectedEqual;
                }
                const lr = l_ref.slice(f32)[i];
                if (@abs(lr - lb) > tol_l) {
                    std.debug.print("FP8 LM ref mismatch N={d} K={d} i={d}: ref={d} b1={d}\n", .{ N, K, i, lr, lb });
                    return error.TestExpectedEqual;
                }
            }
        }

        // NVFP4 GEMV + LM head (when K % 16 == 0)
        if ((K % 16) == 0) {
            const w_nv = try ctx.allocBuf(@as(usize, N) * (K / 2));
            defer ctx.freeBuf(w_nv);
            const s_nv = try ctx.allocBuf(@as(usize, N) * (K / 16));
            defer ctx.freeBuf(s_nv);
            const s2_nv = try ctx.allocBuf(N * 4);
            defer ctx.freeBuf(s2_nv);
            try ctx.commitResidency();

            for (w_nv.contents()[0..w_nv.size()]) |*b| b.* = nextByte(&state);
            for (s_nv.contents()[0..s_nv.size()]) |*b| b.* = 0x30 | (nextByte(&state) & 0x1F);
            for (s2_nv.slice(f32)[0..N], 0..) |*v, i| v.* = 0.05 + @as(f32, @floatFromInt(i % 7)) * 0.01;

            try ctx.cmdBegin();
            try ctx.encBegin();
            ks.dispatchGemvNvfp4(&ctx, x_buf.gpuAddr(), w_nv.gpuAddr(), s_nv.gpuAddr(), s2_nv.gpuAddr(), y_ref.gpuAddr(), 1, N, K, false);
            ks.dispatchGemvNvfp4B1(&ctx, x_buf.gpuAddr(), w_nv.gpuAddr(), s_nv.gpuAddr(), s2_nv.gpuAddr(), y_b1.gpuAddr(), N, K, false);
            ks.dispatchLmHeadNvfp4(&ctx, x_buf.gpuAddr(), w_nv.gpuAddr(), s_nv.gpuAddr(), s2_nv.gpuAddr(), l_ref.gpuAddr(), lm_p);
            ks.dispatchLmHeadNvfp4B1(&ctx, x_buf.gpuAddr(), w_nv.gpuAddr(), s_nv.gpuAddr(), s2_nv.gpuAddr(), l_b1.gpuAddr(), lm_p);
            ctx.encEnd();
            try ctx.submitAndWaitFast();

            for (0..N) |i| {
                const yr = bf16ToF32(y_ref.slice(u16)[i]);
                const yb = bf16ToF32(y_b1.slice(u16)[i]);
                const tol_y = @max(@as(f32, 1e-2), @abs(yr) * 0.01);
                if (@abs(yr - yb) > tol_y) {
                    std.debug.print("NVFP4 GEMV mismatch N={d} K={d} i={d}: ref={d} b1={d}\n", .{ N, K, i, yr, yb });
                    return error.TestExpectedEqual;
                }
                const lr = l_ref.slice(f32)[i];
                const lb = l_b1.slice(f32)[i];
                const tol_l = @max(@as(f32, 1e-3), @abs(lr) * 1e-4);
                if (@abs(lr - lb) > tol_l) {
                    std.debug.print("NVFP4 LM mismatch N={d} K={d} i={d}: ref={d} b1={d}\n", .{ N, K, i, lr, lb });
                    return error.TestExpectedEqual;
                }
            }
        }
    }
}

test "P6-L2 moe_nvfp4_v2, gemv_*_mb, and gemm_{bf16,fp8}_nax_small GPU parity" {
    var ctx = try metal.Context.init("zig-out/bin/muse_spark.metallib");
    defer ctx.deinit();
    var ks = try KernelSet.init(&ctx);
    defer ks.deinit();

    var state: u64 = 0xDEADBEEF87654321;
    const nextByte = struct {
        fn f(s: *u64) u8 {
            s.* = s.* *% 6364136223846793005 +% 1442695040888963407;
            return @intCast((s.* >> 56) & 0xFF);
        }
    }.f;
    const bf16ToF32 = struct {
        fn f(b: u16) f32 {
            return @bitCast(@as(u32, b) << 16);
        }
    }.f;

    // 1. MoE NVFP4 v2 (B=1, E=16, N=133, K=1280 to exercise both smX main + remainder!)
    {
        const B: u32 = 1;
        const E: u32 = 16;
        const TOP_K: u32 = 8;
        const N: u32 = 133;
        const K: u32 = 1280;

        const x_buf = try ctx.allocBuf(B * K * 2);
        defer ctx.freeBuf(x_buf);
        const inds_buf = try ctx.allocBuf(B * TOP_K * 4);
        defer ctx.freeBuf(inds_buf);
        const gw = try ctx.allocBuf(@as(usize, E) * N * (K / 2));
        defer ctx.freeBuf(gw);
        const gs = try ctx.allocBuf(@as(usize, E) * N * (K / 16));
        defer ctx.freeBuf(gs);
        const gs2 = try ctx.allocBuf(E * 4);
        defer ctx.freeBuf(gs2);
        const uw = try ctx.allocBuf(@as(usize, E) * N * (K / 2));
        defer ctx.freeBuf(uw);
        const us = try ctx.allocBuf(@as(usize, E) * N * (K / 16));
        defer ctx.freeBuf(us);
        const us2 = try ctx.allocBuf(E * 4);
        defer ctx.freeBuf(us2);
        // Down projection uses N_down = 133, K_down = 1280 (re-use gw/gs/gs2 with mid_down [TOP_K, 1280])
        const mid_ref = try ctx.allocBuf(B * TOP_K * N * 2);
        defer ctx.freeBuf(mid_ref);
        const mid_v2 = try ctx.allocBuf(B * TOP_K * N * 2);
        defer ctx.freeBuf(mid_v2);
        const out_ref = try ctx.allocBuf(B * TOP_K * N * 2);
        defer ctx.freeBuf(out_ref);
        const out_v2 = try ctx.allocBuf(B * TOP_K * N * 2);
        defer ctx.freeBuf(out_v2);
        const mid_in = try ctx.allocBuf(B * TOP_K * K * 2);
        defer ctx.freeBuf(mid_in);
        try ctx.commitResidency();

        for (x_buf.slice(u16), 0..) |*v, i| v.* = (if ((i & 1) == 0) @as(u16, 0) else 0x8000) | @as(u16, 0x3D80 + @as(u16, nextByte(&state) & 0x7F));
        for (mid_in.slice(u16), 0..) |*v, i| v.* = (if ((i & 1) == 0) @as(u16, 0) else 0x8000) | @as(u16, 0x3D80 + @as(u16, nextByte(&state) & 0x7F));
        for (0..TOP_K) |k| inds_buf.slice(u32)[k] = @intCast((k * 3 + 1) % E);
        for (gw.contents()[0..gw.size()]) |*b| b.* = nextByte(&state);
        for (uw.contents()[0..uw.size()]) |*b| b.* = nextByte(&state);
        for (gs.contents()[0..gs.size()]) |*b| b.* = 0x30 | (nextByte(&state) & 0x1F);
        for (us.contents()[0..us.size()]) |*b| b.* = 0x30 | (nextByte(&state) & 0x1F);
        for (gs2.slice(f32)[0..E], 0..) |*v, i| v.* = 0.1 + @as(f32, @floatFromInt(i)) * 0.01;
        for (us2.slice(f32)[0..E], 0..) |*v, i| v.* = 0.15 + @as(f32, @floatFromInt(i)) * 0.01;

        try ctx.cmdBegin();
        try ctx.encBegin();
        ks.dispatchMoeGateUpSwigluNvfp4(&ctx, x_buf.gpuAddr(), inds_buf.gpuAddr(), gw.gpuAddr(), gs.gpuAddr(), gs2.gpuAddr(), uw.gpuAddr(), us.gpuAddr(), us2.gpuAddr(), mid_ref.gpuAddr(), B, N, K, TOP_K);
        ks.dispatchMoeGateUpSwigluNvfp4V2(&ctx, x_buf.gpuAddr(), inds_buf.gpuAddr(), gw.gpuAddr(), gs.gpuAddr(), gs2.gpuAddr(), uw.gpuAddr(), us.gpuAddr(), us2.gpuAddr(), mid_v2.gpuAddr(), B, N, K, TOP_K);
        ks.dispatchMoeDownNvfp4(&ctx, mid_in.gpuAddr(), inds_buf.gpuAddr(), gw.gpuAddr(), gs.gpuAddr(), gs2.gpuAddr(), out_ref.gpuAddr(), B, N, K, TOP_K);
        ks.dispatchMoeDownNvfp4V2(&ctx, mid_in.gpuAddr(), inds_buf.gpuAddr(), gw.gpuAddr(), gs.gpuAddr(), gs2.gpuAddr(), out_v2.gpuAddr(), B, N, K, TOP_K);
        ctx.encEnd();
        try ctx.submitAndWaitFast();

        for (mid_ref.slice(u16), mid_v2.slice(u16)) |a, b| try std.testing.expectEqual(a, b);
        for (out_ref.slice(u16), out_v2.slice(u16)) |a, b| try std.testing.expectEqual(a, b);
    }

    // 2. B=2..8 GEMV MB & Small NAX (BF16 + HW FP8 E4M3 + NVFP4) across aligned & edge shapes
    const cases = [_][3]u32{
        .{ 8, 128, 1024 },
        .{ 7, 73, 256 },
        .{ 4, 192, 512 },
        .{ 2, 65, 256 },
    };
    for (cases) |c| {
        const M = c[0];
        const N = c[1];
        const K = c[2];

        const x_buf = try ctx.allocBuf(@as(usize, M) * K * 2);
        defer ctx.freeBuf(x_buf);
        const x_fp16 = try ctx.allocBuf(@as(usize, M) * K * 2);
        defer ctx.freeBuf(x_fp16);
        const w_bf16 = try ctx.allocBuf(@as(usize, N) * K * 2);
        defer ctx.freeBuf(w_bf16);
        const w_fp8 = try ctx.allocBuf(@as(usize, N) * K);
        defer ctx.freeBuf(w_fp8);
        const sc_fp8 = try ctx.allocBuf(@as(usize, N) * 4);
        defer ctx.freeBuf(sc_fp8);
        const w_nv = try ctx.allocBuf(@as(usize, N) * (K / 2));
        defer ctx.freeBuf(w_nv);
        const s_nv = try ctx.allocBuf(@as(usize, N) * (K / 16));
        defer ctx.freeBuf(s_nv);
        const s2_nv = try ctx.allocBuf(4);
        defer ctx.freeBuf(s2_nv);
        const y_ref = try ctx.allocBuf(@as(usize, M) * N * 2);
        defer ctx.freeBuf(y_ref);
        const y_mb = try ctx.allocBuf(@as(usize, M) * N * 2);
        defer ctx.freeBuf(y_mb);
        const y_nax = try ctx.allocBuf(@as(usize, M) * N * 2);
        defer ctx.freeBuf(y_nax);
        try ctx.commitResidency();

        for (x_buf.slice(u16), 0..) |*v, i| v.* = (if ((i & 1) == 0) @as(u16, 0) else 0x8000) | @as(u16, 0x3D80 + @as(u16, nextByte(&state) & 0x7F));
        for (w_bf16.slice(u16), 0..) |*v, i| v.* = (if ((i & 1) == 0) @as(u16, 0) else 0x8000) | @as(u16, 0x3D00 + @as(u16, nextByte(&state) & 0x7F));
        for (w_fp8.contents()[0..w_fp8.size()]) |*b| {
            // Keep E4M3 exponents moderate (0x20..0x47 -> ~0.125..4.0) to avoid huge cancellations
            const raw = nextByte(&state);
            b.* = (raw & 0x80) | @as(u8, 0x20 + (raw & 0x27));
        }
        for (sc_fp8.slice(f32)[0..N], 0..) |*v, i| v.* = 0.05 + @as(f32, @floatFromInt(i % 11)) * 0.01;
        for (w_nv.contents()[0..w_nv.size()]) |*b| b.* = nextByte(&state);
        for (s_nv.contents()[0..s_nv.size()]) |*b| b.* = 0x30 | (nextByte(&state) & 0x1F);
        s2_nv.slice(f32)[0] = 0.125;

        // BF16: ref vs mb vs nax_small
        try ctx.cmdBegin();
        try ctx.encBegin();
        ks.dispatchGemvBf16(&ctx, x_buf.gpuAddr(), w_bf16.gpuAddr(), y_ref.gpuAddr(), M, N, K);
        ks.dispatchGemvBf16Mb(&ctx, x_buf.gpuAddr(), w_bf16.gpuAddr(), y_mb.gpuAddr(), M, N, K);
        ks.dispatchGemmBf16NaxSmall(&ctx, x_buf.gpuAddr(), w_bf16.gpuAddr(), y_nax.gpuAddr(), M, N, K);
        ctx.encEnd();
        try ctx.submitAndWaitFast();

        for (0..M * N) |i| {
            const yr = bf16ToF32(y_ref.slice(u16)[i]);
            const ym = bf16ToF32(y_mb.slice(u16)[i]);
            const yn = bf16ToF32(y_nax.slice(u16)[i]);
            const tol = @max(@as(f32, 2e-2), @abs(yr) * 0.02);
            try std.testing.expect(@abs(yr - ym) <= tol);
            try std.testing.expect(@abs(yr - yn) <= tol);
        }

        // FP8: ref vs mb vs hw nax_small
        try ctx.cmdBegin();
        try ctx.encBegin();
        ks.dispatchGemvFp8(&ctx, x_buf.gpuAddr(), w_fp8.gpuAddr(), sc_fp8.gpuAddr(), y_ref.gpuAddr(), M, N, K, 0);
        ks.dispatchGemvFp8Mb(&ctx, x_buf.gpuAddr(), w_fp8.gpuAddr(), sc_fp8.gpuAddr(), y_mb.gpuAddr(), M, N, K, 0);
        ks.dispatchGemmFp8NaxSmall(&ctx, x_buf.gpuAddr(), x_fp16.gpuAddr(), w_fp8.gpuAddr(), sc_fp8.gpuAddr(), y_nax.gpuAddr(), M, N, K);
        ctx.encEnd();
        try ctx.submitAndWaitFast();

        for (0..M * N) |i| {
            const yr = bf16ToF32(y_ref.slice(u16)[i]);
            const ym = bf16ToF32(y_mb.slice(u16)[i]);
            const yn = bf16ToF32(y_nax.slice(u16)[i]);
            const tol = @max(@as(f32, 3e-2), @abs(yr) * 0.02);
            if (@abs(yr - ym) > tol or @abs(yr - yn) > tol) {
                std.debug.print("FP8 MB/NAX mismatch M={d} N={d} K={d} i={d}: ref={d} mb={d} nax={d}\n", .{ M, N, K, i, yr, ym, yn });
                return error.TestExpectedEqual;
            }
        }

        // NVFP4: ref vs mb
        try ctx.cmdBegin();
        try ctx.encBegin();
        ks.dispatchGemvNvfp4(&ctx, x_buf.gpuAddr(), w_nv.gpuAddr(), s_nv.gpuAddr(), s2_nv.gpuAddr(), y_ref.gpuAddr(), M, N, K, false);
        ks.dispatchGemvNvfp4Mb(&ctx, x_buf.gpuAddr(), w_nv.gpuAddr(), s_nv.gpuAddr(), s2_nv.gpuAddr(), y_mb.gpuAddr(), M, N, K, false);
        ctx.encEnd();
        try ctx.submitAndWaitFast();

        for (0..M * N) |i| {
            const yr = bf16ToF32(y_ref.slice(u16)[i]);
            const ym = bf16ToF32(y_mb.slice(u16)[i]);
            const tol = @max(@as(f32, 3e-2), @abs(yr) * 0.02);
            try std.testing.expect(@abs(yr - ym) <= tol);
        }
    }
}

test "P6-L3 active-expert compaction + indirect dispatch bit-exact on E=256 B=8 & B=64" {
    var ctx = try metal.Context.init("zig-out/bin/muse_spark.metallib");
    defer ctx.deinit();
    var ks = try KernelSet.init(&ctx);
    defer ks.deinit();

    var state: u64 = 0x9988776655443322;
    const nextByte = struct {
        fn f(s: *u64) u8 {
            s.* = s.* *% 6364136223846793005 +% 1442695040888963407;
            return @intCast((s.* >> 56) & 0xFF);
        }
    }.f;

    const E: u32 = 256;
    const TOP_K: u32 = 8;
    const N: u32 = 128;
    const K: u32 = 256;

    const gw_nv = try ctx.allocBuf(@as(usize, E) * N * (K / 2));
    defer ctx.freeBuf(gw_nv);
    const gs_nv = try ctx.allocBuf(@as(usize, E) * N * (K / 16));
    defer ctx.freeBuf(gs_nv);
    const gs2_nv = try ctx.allocBuf(E * 4);
    defer ctx.freeBuf(gs2_nv);
    const uw_nv = try ctx.allocBuf(@as(usize, E) * N * (K / 2));
    defer ctx.freeBuf(uw_nv);
    const us_nv = try ctx.allocBuf(@as(usize, E) * N * (K / 16));
    defer ctx.freeBuf(us_nv);
    const us2_nv = try ctx.allocBuf(E * 4);
    defer ctx.freeBuf(us2_nv);
    const dw_nv = try ctx.allocBuf(@as(usize, E) * K * (N / 2));
    defer ctx.freeBuf(dw_nv);
    const ds_nv = try ctx.allocBuf(@as(usize, E) * K * (N / 16));
    defer ctx.freeBuf(ds_nv);
    const ds2_nv = try ctx.allocBuf(E * 4);
    defer ctx.freeBuf(ds2_nv);

    const gw_bf = try ctx.allocBuf(@as(usize, E) * N * K * 2);
    defer ctx.freeBuf(gw_bf);
    const uw_bf = try ctx.allocBuf(@as(usize, E) * N * K * 2);
    defer ctx.freeBuf(uw_bf);
    const dw_bf = try ctx.allocBuf(@as(usize, E) * K * N * 2);
    defer ctx.freeBuf(dw_bf);

    const gw_fp8 = try ctx.allocBuf(@as(usize, E) * N * K);
    defer ctx.freeBuf(gw_fp8);
    const gs_fp8 = try ctx.allocBuf(@as(usize, E) * N * 4);
    defer ctx.freeBuf(gs_fp8);
    const uw_fp8 = try ctx.allocBuf(@as(usize, E) * N * K);
    defer ctx.freeBuf(uw_fp8);
    const us_fp8 = try ctx.allocBuf(@as(usize, E) * N * 4);
    defer ctx.freeBuf(us_fp8);
    const dw_fp8 = try ctx.allocBuf(@as(usize, E) * K * N);
    defer ctx.freeBuf(dw_fp8);
    const ds_fp8 = try ctx.allocBuf(@as(usize, E) * K * 4);
    defer ctx.freeBuf(ds_fp8);

    const offs_buf = try ctx.allocBuf((2 * E + 2) * 4);
    defer ctx.freeBuf(offs_buf);
    const indirect_buf = try ctx.allocBuf(32);
    defer ctx.freeBuf(indirect_buf);
    try ctx.commitResidency();

    for (gw_nv.contents()[0..gw_nv.size()]) |*b| b.* = nextByte(&state);
    for (uw_nv.contents()[0..uw_nv.size()]) |*b| b.* = nextByte(&state);
    for (dw_nv.contents()[0..dw_nv.size()]) |*b| b.* = nextByte(&state);
    for (gs_nv.contents()[0..gs_nv.size()]) |*b| b.* = 0x30 | (nextByte(&state) & 0x1F);
    for (us_nv.contents()[0..us_nv.size()]) |*b| b.* = 0x30 | (nextByte(&state) & 0x1F);
    for (ds_nv.contents()[0..ds_nv.size()]) |*b| b.* = 0x30 | (nextByte(&state) & 0x1F);
    for (0..E) |e| {
        gs2_nv.slice(f32)[e] = 0.2 + @as(f32, @floatFromInt(e % 11)) * 0.01;
        us2_nv.slice(f32)[e] = 0.15 + @as(f32, @floatFromInt(e % 13)) * 0.01;
        ds2_nv.slice(f32)[e] = 0.18 + @as(f32, @floatFromInt(e % 7)) * 0.01;
    }
    for (gw_bf.slice(u16), 0..) |*v, i| v.* = (if ((i & 1) == 0) @as(u16, 0) else 0x8000) | @as(u16, 0x3D00 + @as(u16, nextByte(&state) & 0x7F));
    for (uw_bf.slice(u16), 0..) |*v, i| v.* = (if ((i & 1) == 0) @as(u16, 0) else 0x8000) | @as(u16, 0x3D00 + @as(u16, nextByte(&state) & 0x7F));
    for (dw_bf.slice(u16), 0..) |*v, i| v.* = (if ((i & 1) == 0) @as(u16, 0) else 0x8000) | @as(u16, 0x3D00 + @as(u16, nextByte(&state) & 0x7F));
    for (gw_fp8.contents()[0..gw_fp8.size()]) |*b| b.* = (nextByte(&state) & 0x80) | @as(u8, 0x20 + (nextByte(&state) & 0x1F));
    for (uw_fp8.contents()[0..uw_fp8.size()]) |*b| b.* = (nextByte(&state) & 0x80) | @as(u8, 0x20 + (nextByte(&state) & 0x1F));
    for (dw_fp8.contents()[0..dw_fp8.size()]) |*b| b.* = (nextByte(&state) & 0x80) | @as(u8, 0x20 + (nextByte(&state) & 0x1F));
    for (gs_fp8.slice(f32)) |*v| v.* = 0.1;
    for (us_fp8.slice(f32)) |*v| v.* = 0.1;
    for (ds_fp8.slice(f32)) |*v| v.* = 0.1;

    const batches = [_]u32{ 8, 64 };
    for (batches) |B| {
        const x_buf = try ctx.allocBuf(@as(usize, B) * K * 2);
        defer ctx.freeBuf(x_buf);
        const inds_buf = try ctx.allocBuf(@as(usize, B) * TOP_K * 4);
        defer ctx.freeBuf(inds_buf);
        const srts_buf = try ctx.allocBuf(@as(usize, B) * TOP_K * 4);
        defer ctx.freeBuf(srts_buf);
        const mid_ref = try ctx.allocBuf(@as(usize, B) * TOP_K * N * 2);
        defer ctx.freeBuf(mid_ref);
        const mid_ind = try ctx.allocBuf(@as(usize, B) * TOP_K * N * 2);
        defer ctx.freeBuf(mid_ind);
        const out_ref = try ctx.allocBuf(@as(usize, B) * TOP_K * K * 2);
        defer ctx.freeBuf(out_ref);
        const out_ind = try ctx.allocBuf(@as(usize, B) * TOP_K * K * 2);
        defer ctx.freeBuf(out_ind);
        try ctx.commitResidency();

        for (x_buf.slice(u16), 0..) |*v, i| v.* = (if ((i & 1) == 0) @as(u16, 0) else 0x8000) | @as(u16, 0x3D80 + @as(u16, nextByte(&state) & 0x7F));
        var seen: [256]bool = @splat(false);
        for (0..B) |t| {
            // Deliberately sparse across all 8 SIMD groups (includes 0, 31, 32, 127, 128, 255!)
            const base_e = [_]u32{ 0, 31, 32, 127, 128, 255, @intCast((t * 17 + 5) % E), @intCast((t * 29 + 11) % E) };
            for (0..TOP_K) |k| {
                inds_buf.slice(u32)[t * TOP_K + k] = base_e[k];
                seen[base_e[k]] = true;
            }
        }
        var expected_active: u32 = 0;
        for (seen) |s| if (s) {
            expected_active += 1;
        };

        const gu_p = MoePrefillParams{ .B = B, .N = N, .K = K, .top_k = TOP_K, .num_experts = E };
        const dn_p = MoePrefillParams{ .B = B, .N = K, .K = N, .top_k = TOP_K, .num_experts = E };

        // A. moe_verify NVFP4 & BF16 (B=8)
        if (B == 8) {
            try ctx.cmdBegin();
            try ctx.encBegin();
            ks.dispatchMoeBuildBuckets(&ctx, inds_buf.gpuAddr(), offs_buf.gpuAddr(), srts_buf.gpuAddr(), B * TOP_K, E);
            ctx.barrier();
            ks.dispatchMoeVerifyGateUpSwigluNvfp4(&ctx, x_buf.gpuAddr(), offs_buf.gpuAddr(), srts_buf.gpuAddr(), gw_nv.gpuAddr(), gs_nv.gpuAddr(), gs2_nv.gpuAddr(), uw_nv.gpuAddr(), us_nv.gpuAddr(), us2_nv.gpuAddr(), mid_ref.gpuAddr(), gu_p);
            ctx.barrier();
            ks.dispatchMoeVerifyDownNvfp4(&ctx, mid_ref.gpuAddr(), offs_buf.gpuAddr(), srts_buf.gpuAddr(), dw_nv.gpuAddr(), ds_nv.gpuAddr(), ds2_nv.gpuAddr(), out_ref.gpuAddr(), dn_p);
            ctx.barrier();

            ks.dispatchMoeBuildBucketsCompact(&ctx, inds_buf.gpuAddr(), offs_buf.gpuAddr(), srts_buf.gpuAddr(), indirect_buf.gpuAddr(), B * TOP_K, E, ceilDiv(N, 4), ceilDiv(K, 4));
            ctx.barrier();
            ks.dispatchMoeVerifyGateUpSwigluNvfp4Indirect(&ctx, x_buf.gpuAddr(), offs_buf.gpuAddr(), srts_buf.gpuAddr(), gw_nv.gpuAddr(), gs_nv.gpuAddr(), gs2_nv.gpuAddr(), uw_nv.gpuAddr(), us_nv.gpuAddr(), us2_nv.gpuAddr(), mid_ind.gpuAddr(), indirect_buf.gpuAddr(), gu_p);
            ctx.barrier();
            ks.dispatchMoeVerifyDownNvfp4Indirect(&ctx, mid_ind.gpuAddr(), offs_buf.gpuAddr(), srts_buf.gpuAddr(), dw_nv.gpuAddr(), ds_nv.gpuAddr(), ds2_nv.gpuAddr(), out_ind.gpuAddr(), indirect_buf.gpuAddr() + 16, dn_p);
            ctx.encEnd();
            try ctx.submitAndWaitFast();

            try std.testing.expectEqual(expected_active, indirect_buf.slice(u32)[1]);
            try std.testing.expectEqual(expected_active, indirect_buf.slice(u32)[5]);
            for (mid_ref.slice(u16), mid_ind.slice(u16)) |a, b| try std.testing.expectEqual(a, b);
            for (out_ref.slice(u16), out_ind.slice(u16)) |a, b| try std.testing.expectEqual(a, b);

            // BF16 verify indirect
            try ctx.cmdBegin();
            try ctx.encBegin();
            ks.dispatchMoeVerifyGateUpSwigluBf16(&ctx, x_buf.gpuAddr(), offs_buf.gpuAddr(), srts_buf.gpuAddr(), gw_bf.gpuAddr(), uw_bf.gpuAddr(), mid_ref.gpuAddr(), gu_p);
            ctx.barrier();
            ks.dispatchMoeVerifyDownBf16(&ctx, mid_ref.gpuAddr(), offs_buf.gpuAddr(), srts_buf.gpuAddr(), dw_bf.gpuAddr(), out_ref.gpuAddr(), dn_p);
            ctx.barrier();
            ks.dispatchMoeVerifyGateUpSwigluBf16Indirect(&ctx, x_buf.gpuAddr(), offs_buf.gpuAddr(), srts_buf.gpuAddr(), gw_bf.gpuAddr(), uw_bf.gpuAddr(), mid_ind.gpuAddr(), indirect_buf.gpuAddr(), gu_p);
            ctx.barrier();
            ks.dispatchMoeVerifyDownBf16Indirect(&ctx, mid_ind.gpuAddr(), offs_buf.gpuAddr(), srts_buf.gpuAddr(), dw_bf.gpuAddr(), out_ind.gpuAddr(), indirect_buf.gpuAddr() + 16, dn_p);
            ctx.encEnd();
            try ctx.submitAndWaitFast();

            for (mid_ref.slice(u16), mid_ind.slice(u16)) |a, b| try std.testing.expectEqual(a, b);
            for (out_ref.slice(u16), out_ind.slice(u16)) |a, b| try std.testing.expectEqual(a, b);
        }

        // B. moe_prefill NVFP4, BF16, FP8 (both B=8 and B=64)
        try ctx.cmdBegin();
        try ctx.encBegin();
        ks.dispatchMoeBuildBucketsCompact(&ctx, inds_buf.gpuAddr(), offs_buf.gpuAddr(), srts_buf.gpuAddr(), indirect_buf.gpuAddr(), B * TOP_K, E, ceilDiv(N, 64), ceilDiv(K, 64));
        ctx.barrier();
        ks.dispatchMoePrefillGateUpSwigluNvfp4(&ctx, x_buf.gpuAddr(), offs_buf.gpuAddr(), srts_buf.gpuAddr(), gw_nv.gpuAddr(), gs_nv.gpuAddr(), gs2_nv.gpuAddr(), uw_nv.gpuAddr(), us_nv.gpuAddr(), us2_nv.gpuAddr(), mid_ref.gpuAddr(), gu_p);
        ctx.barrier();
        ks.dispatchMoePrefillDownNvfp4(&ctx, mid_ref.gpuAddr(), offs_buf.gpuAddr(), srts_buf.gpuAddr(), dw_nv.gpuAddr(), ds_nv.gpuAddr(), ds2_nv.gpuAddr(), out_ref.gpuAddr(), dn_p);
        ctx.barrier();
        ks.dispatchMoePrefillGateUpSwigluNvfp4Indirect(&ctx, x_buf.gpuAddr(), offs_buf.gpuAddr(), srts_buf.gpuAddr(), gw_nv.gpuAddr(), gs_nv.gpuAddr(), gs2_nv.gpuAddr(), uw_nv.gpuAddr(), us_nv.gpuAddr(), us2_nv.gpuAddr(), mid_ind.gpuAddr(), indirect_buf.gpuAddr(), gu_p);
        ctx.barrier();
        ks.dispatchMoePrefillDownNvfp4Indirect(&ctx, mid_ind.gpuAddr(), offs_buf.gpuAddr(), srts_buf.gpuAddr(), dw_nv.gpuAddr(), ds_nv.gpuAddr(), ds2_nv.gpuAddr(), out_ind.gpuAddr(), indirect_buf.gpuAddr() + 16, dn_p);
        ctx.encEnd();
        try ctx.submitAndWaitFast();

        try std.testing.expectEqual(expected_active, indirect_buf.slice(u32)[1]);
        for (mid_ref.slice(u16), mid_ind.slice(u16)) |a, b| try std.testing.expectEqual(a, b);
        for (out_ref.slice(u16), out_ind.slice(u16)) |a, b| try std.testing.expectEqual(a, b);

        // BF16 prefill indirect
        try ctx.cmdBegin();
        try ctx.encBegin();
        ks.dispatchMoePrefillGateUpSwigluBf16(&ctx, x_buf.gpuAddr(), offs_buf.gpuAddr(), srts_buf.gpuAddr(), gw_bf.gpuAddr(), uw_bf.gpuAddr(), mid_ref.gpuAddr(), gu_p);
        ctx.barrier();
        ks.dispatchMoePrefillDownBf16(&ctx, mid_ref.gpuAddr(), offs_buf.gpuAddr(), srts_buf.gpuAddr(), dw_bf.gpuAddr(), out_ref.gpuAddr(), dn_p);
        ctx.barrier();
        ks.dispatchMoePrefillGateUpSwigluBf16Indirect(&ctx, x_buf.gpuAddr(), offs_buf.gpuAddr(), srts_buf.gpuAddr(), gw_bf.gpuAddr(), uw_bf.gpuAddr(), mid_ind.gpuAddr(), indirect_buf.gpuAddr(), gu_p);
        ctx.barrier();
        ks.dispatchMoePrefillDownBf16Indirect(&ctx, mid_ind.gpuAddr(), offs_buf.gpuAddr(), srts_buf.gpuAddr(), dw_bf.gpuAddr(), out_ind.gpuAddr(), indirect_buf.gpuAddr() + 16, dn_p);
        ctx.encEnd();
        try ctx.submitAndWaitFast();

        for (mid_ref.slice(u16), mid_ind.slice(u16)) |a, b| try std.testing.expectEqual(a, b);
        for (out_ref.slice(u16), out_ind.slice(u16)) |a, b| try std.testing.expectEqual(a, b);

        // FP8 prefill indirect (grid_x = ceilDiv(N, 4))
        try ctx.cmdBegin();
        try ctx.encBegin();
        ks.dispatchMoeBuildBucketsCompact(&ctx, inds_buf.gpuAddr(), offs_buf.gpuAddr(), srts_buf.gpuAddr(), indirect_buf.gpuAddr(), B * TOP_K, E, ceilDiv(N, 4), ceilDiv(K, 4));
        ctx.barrier();
        ks.dispatchMoePrefillGateUpSwigluFp8(&ctx, x_buf.gpuAddr(), offs_buf.gpuAddr(), srts_buf.gpuAddr(), gw_fp8.gpuAddr(), gs_fp8.gpuAddr(), uw_fp8.gpuAddr(), us_fp8.gpuAddr(), mid_ref.gpuAddr(), gu_p);
        ctx.barrier();
        ks.dispatchMoePrefillDownFp8(&ctx, mid_ref.gpuAddr(), offs_buf.gpuAddr(), srts_buf.gpuAddr(), dw_fp8.gpuAddr(), ds_fp8.gpuAddr(), out_ref.gpuAddr(), dn_p);
        ctx.barrier();
        ks.dispatchMoePrefillGateUpSwigluFp8Indirect(&ctx, x_buf.gpuAddr(), offs_buf.gpuAddr(), srts_buf.gpuAddr(), gw_fp8.gpuAddr(), gs_fp8.gpuAddr(), uw_fp8.gpuAddr(), us_fp8.gpuAddr(), mid_ind.gpuAddr(), indirect_buf.gpuAddr(), gu_p);
        ctx.barrier();
        ks.dispatchMoePrefillDownFp8Indirect(&ctx, mid_ind.gpuAddr(), offs_buf.gpuAddr(), srts_buf.gpuAddr(), dw_fp8.gpuAddr(), ds_fp8.gpuAddr(), out_ind.gpuAddr(), indirect_buf.gpuAddr() + 16, dn_p);
        ctx.encEnd();
        try ctx.submitAndWaitFast();

        for (mid_ref.slice(u16), mid_ind.slice(u16)) |a, b| try std.testing.expectEqual(a, b);
        for (out_ref.slice(u16), out_ind.slice(u16)) |a, b| try std.testing.expectEqual(a, b);
    }
}

test "P6-L4 static MTL4ArgumentTable bank parity and clean wrapNoCopy teardown" {
    const page_size: usize = 16384;
    const ext_bytes: usize = 64 * 1024;
    const ext_mem = try std.testing.allocator.alignedAlloc(u8, .fromByteUnits(page_size), ext_bytes);
    defer std.testing.allocator.free(ext_mem);
    @memset(ext_mem, 0);

    var ctx = try metal.Context.init("zig-out/bin/muse_spark.metallib");
    defer ctx.deinit();
    var ks = try KernelSet.init(&ctx);
    defer ks.deinit();

    const N: u32 = 128;
    const K: u32 = 256;
    const x_buf = try ctx.allocBuf(K * 2);
    defer ctx.freeBuf(x_buf);
    const w0_buf = try ctx.allocBuf(@as(usize, N) * K * 2);
    defer ctx.freeBuf(w0_buf);
    const w1_buf = try ctx.allocBuf(@as(usize, N) * K * 2);
    defer ctx.freeBuf(w1_buf);
    const y_dyn0 = try ctx.allocBuf(N * 2);
    defer ctx.freeBuf(y_dyn0);
    const y_dyn1 = try ctx.allocBuf(N * 2);
    defer ctx.freeBuf(y_dyn1);
    const y_sta0 = try ctx.allocBuf(N * 2);
    defer ctx.freeBuf(y_sta0);
    const y_nocopy = try ctx.wrapNoCopy(@ptrCast(ext_mem.ptr), ext_bytes);
    defer ctx.freeBuf(y_nocopy);
    try ctx.commitResidency();

    var state: u64 = 0x1122334455667788;
    for (x_buf.slice(u16), 0..) |*v, i| {
        state = state *% 6364136223846793005 +% 1;
        v.* = (if ((i & 1) == 0) @as(u16, 0) else 0x8000) | @as(u16, 0x3D80 + @as(u16, @intCast((state >> 56) & 0x7F)));
    }
    for (w0_buf.slice(u16), 0..) |*v, i| {
        state = state *% 6364136223846793005 +% 1;
        v.* = (if ((i & 1) == 0) @as(u16, 0) else 0x8000) | @as(u16, 0x3D00 + @as(u16, @intCast((state >> 56) & 0x7F)));
    }
    for (w1_buf.slice(u16), 0..) |*v, i| {
        state = state *% 6364136223846793005 +% 1;
        v.* = (if ((i & 1) == 0) @as(u16, 0) else 0x8000) | @as(u16, 0x3D00 + @as(u16, @intCast((state >> 56) & 0x7F)));
    }

    // Pre-bind two separate static MTL4ArgumentTables (simulating per-layer static bank)
    const at0 = try ctx.argTable(4);
    defer at0.deinit();
    at0.setAddr(0, x_buf.gpuAddr());
    at0.setAddr(1, w0_buf.gpuAddr());
    at0.setAddr(2, y_sta0.gpuAddr());

    const at1 = try ctx.argTable(4);
    defer at1.deinit();
    at1.setAddr(0, x_buf.gpuAddr());
    at1.setAddr(1, w1_buf.gpuAddr());
    at1.setAddr(2, y_nocopy.gpuAddr());

    // Execute both dynamic and static dispatches in the same command buffer
    try ctx.cmdBegin();
    try ctx.encBegin();
    ks.dispatchGemvBf16(&ctx, x_buf.gpuAddr(), w0_buf.gpuAddr(), y_dyn0.gpuAddr(), 1, N, K);
    ks.dispatchGemvBf16(&ctx, x_buf.gpuAddr(), w1_buf.gpuAddr(), y_dyn1.gpuAddr(), 1, N, K);

    const p = GemvParams{ .M = 1, .N = N, .K = K };
    const pa0 = ctx.pushConstants(GemvParams, &p);
    at0.setAddr(3, pa0);
    ctx.setPipeline(ks.gemv_bf16);
    ctx.setArgTable(at0);
    ctx.dispatchTg(ceilDiv(N, 4), 1, 1, 128, 1, 1);

    const pa1 = ctx.pushConstants(GemvParams, &p);
    at1.setAddr(3, pa1);
    ctx.setPipeline(ks.gemv_bf16);
    ctx.setArgTable(at1);
    ctx.dispatchTg(ceilDiv(N, 4), 1, 1, 128, 1, 1);
    ctx.encEnd();
    try ctx.submitAndWaitFast();

    for (y_dyn0.slice(u16), y_sta0.slice(u16)) |a, b| try std.testing.expectEqual(a, b);
    const nocopy_u16: [*]const u16 = @ptrCast(@alignCast(ext_mem.ptr));
    for (0..N) |i| try std.testing.expectEqual(y_dyn1.slice(u16)[i], nocopy_u16[i]);
}

test "P6-L5 gemm_{bf16,fp8,nvfp4}_nax and moe_prefill_nvfp4_v2 GPU parity (aligned & edge shapes)" {
    var ctx = try metal.Context.init("zig-out/bin/muse_spark.metallib");
    defer ctx.deinit();
    var ks = try KernelSet.init(&ctx);
    defer ks.deinit();

    var state: u64 = 0x55AA33CC11EE7799;
    const nextByte = struct {
        fn f(s: *u64) u8 {
            s.* = s.* *% 6364136223846793005 +% 1442695040888963407;
            return @intCast((s.* >> 56) & 0xFF);
        }
    }.f;
    const bf16ToF32 = struct {
        fn f(b: u16) f32 {
            return @bitCast(@as(u32, b) << 16);
        }
    }.f;

    // 1. Dense NAX v2 (BF16 direct-store + boundary fallback, HW FP8 E4M3, Block-16 NVFP4)
    const shapes = [_][3]u32{
        .{ 256, 128, 256 }, // exact interior multiple of 128x64 (tests direct tensor<device bfloat> store!)
        .{ 137, 73, 256 }, // both interior AND boundary edge tiles!
        .{ 33, 64, 144 }, // M < 128, K not multiple of 64 (multiple of 16 for NVFP4)
    };
    for (shapes) |sh| {
        const M = sh[0];
        const N = sh[1];
        const K = sh[2];

        const a_buf = try ctx.allocBuf(@as(usize, M) * K * 2);
        defer ctx.freeBuf(a_buf);
        const a_fp16 = try ctx.allocBuf(@as(usize, M) * K * 2);
        defer ctx.freeBuf(a_fp16);
        const w_bf = try ctx.allocBuf(@as(usize, N) * K * 2);
        defer ctx.freeBuf(w_bf);
        const w_fp8 = try ctx.allocBuf(@as(usize, N) * K);
        defer ctx.freeBuf(w_fp8);
        const sc_fp8 = try ctx.allocBuf(@as(usize, N) * 4);
        defer ctx.freeBuf(sc_fp8);
        const w_nv = try ctx.allocBuf(@as(usize, N) * (K / 2));
        defer ctx.freeBuf(w_nv);
        const s_nv = try ctx.allocBuf(@as(usize, N) * (K / 16));
        defer ctx.freeBuf(s_nv);
        const s2_nv = try ctx.allocBuf(@as(usize, N) * 4);
        defer ctx.freeBuf(s2_nv);
        const c_ref = try ctx.allocBuf(@as(usize, M) * N * 2);
        defer ctx.freeBuf(c_ref);
        const c_v2 = try ctx.allocBuf(@as(usize, M) * N * 2);
        defer ctx.freeBuf(c_v2);
        try ctx.commitResidency();

        for (a_buf.slice(u16), 0..) |*v, i| v.* = (if ((i & 1) == 0) @as(u16, 0) else 0x8000) | @as(u16, 0x3D80 + @as(u16, nextByte(&state) & 0x7F));
        for (w_bf.slice(u16), 0..) |*v, i| v.* = (if ((i & 1) == 0) @as(u16, 0) else 0x8000) | @as(u16, 0x3D00 + @as(u16, nextByte(&state) & 0x7F));
        for (w_fp8.contents()[0..w_fp8.size()]) |*b| {
            const raw = nextByte(&state);
            b.* = (raw & 0x80) | @as(u8, 0x20 + (raw & 0x27));
        }
        for (sc_fp8.slice(f32)[0..N], 0..) |*v, i| v.* = 0.04 + @as(f32, @floatFromInt(i % 9)) * 0.01;
        for (w_nv.contents()[0..w_nv.size()]) |*b| b.* = nextByte(&state);
        for (s_nv.contents()[0..s_nv.size()]) |*b| b.* = 0x30 | (nextByte(&state) & 0x1F);
        for (s2_nv.slice(f32)[0..N], 0..) |*v, i| v.* = 0.08 + @as(f32, @floatFromInt(i % 7)) * 0.01;

        // BF16: gemm_bf16_nax vs gemm_bf16_nax_v2
        try ctx.cmdBegin();
        try ctx.encBegin();
        ks.dispatchGemmBf16Nax(&ctx, a_buf.gpuAddr(), w_bf.gpuAddr(), c_ref.gpuAddr(), M, N, K);
        ks.dispatchGemmBf16NaxV2(&ctx, a_buf.gpuAddr(), w_bf.gpuAddr(), c_v2.gpuAddr(), M, N, K);
        ctx.encEnd();
        try ctx.submitAndWaitFast();
        for (0..M * N) |i| {
            const r = bf16ToF32(c_ref.slice(u16)[i]);
            const v = bf16ToF32(c_v2.slice(u16)[i]);
            const tol = @max(@as(f32, 2e-2), @abs(r) * 0.02);
            if (@abs(r - v) > tol) {
                std.debug.print("BF16 NAX v2 mismatch M={d} N={d} K={d} i={d}: ref={d} v2={d}\n", .{ M, N, K, i, r, v });
                return error.TestExpectedEqual;
            }
        }

        // FP8: gemv_fp8 vs gemm_fp8_nax
        try ctx.cmdBegin();
        try ctx.encBegin();
        ks.dispatchGemvFp8(&ctx, a_buf.gpuAddr(), w_fp8.gpuAddr(), sc_fp8.gpuAddr(), c_ref.gpuAddr(), M, N, K, 0);
        ks.dispatchGemmFp8Nax(&ctx, a_buf.gpuAddr(), a_fp16.gpuAddr(), w_fp8.gpuAddr(), sc_fp8.gpuAddr(), c_v2.gpuAddr(), M, N, K);
        ctx.encEnd();
        try ctx.submitAndWaitFast();
        for (0..M * N) |i| {
            const r = bf16ToF32(c_ref.slice(u16)[i]);
            const v = bf16ToF32(c_v2.slice(u16)[i]);
            const tol = @max(@as(f32, 3e-2), @abs(r) * 0.02);
            if (@abs(r - v) > tol) {
                std.debug.print("FP8 NAX mismatch M={d} N={d} K={d} i={d}: ref={d} v2={d}\n", .{ M, N, K, i, r, v });
                return error.TestExpectedEqual;
            }
        }

        // NVFP4: gemv_nvfp4 vs gemm_nvfp4_nax (both per-tensor and per-row scale2)
        for ([_]bool{ false, true }) |per_row| {
            try ctx.cmdBegin();
            try ctx.encBegin();
            ks.dispatchGemvNvfp4(&ctx, a_buf.gpuAddr(), w_nv.gpuAddr(), s_nv.gpuAddr(), s2_nv.gpuAddr(), c_ref.gpuAddr(), M, N, K, per_row);
            ks.dispatchGemmNvfp4Nax(&ctx, a_buf.gpuAddr(), w_nv.gpuAddr(), s_nv.gpuAddr(), s2_nv.gpuAddr(), c_v2.gpuAddr(), M, N, K, per_row);
            ctx.encEnd();
            try ctx.submitAndWaitFast();
            for (0..M * N) |i| {
                const r = bf16ToF32(c_ref.slice(u16)[i]);
                const v = bf16ToF32(c_v2.slice(u16)[i]);
                const tol = @max(@as(f32, 3e-2), @abs(r) * 0.02);
                if (@abs(r - v) > tol) {
                    std.debug.print("NVFP4 NAX mismatch M={d} N={d} K={d} per_row={} i={d}: ref={d} v2={d}\n", .{ M, N, K, per_row, i, r, v });
                    return error.TestExpectedEqual;
                }
            }
        }
    }

    // 2. 2-Barrier MoE Prefill Gate+Up+SwiGLU NVFP4 v2 bit-exact vs baseline (also with compact indirect!)
    {
        const B: u32 = 40;
        const E: u32 = 32;
        const TOP_K: u32 = 8;
        const N: u32 = 133;
        const K: u32 = 272; // non-multiple of 64!
        const x_buf = try ctx.allocBuf(@as(usize, B) * K * 2);
        defer ctx.freeBuf(x_buf);
        const inds_buf = try ctx.allocBuf(@as(usize, B) * TOP_K * 4);
        defer ctx.freeBuf(inds_buf);
        const offs_buf = try ctx.allocBuf((2 * E + 2) * 4);
        defer ctx.freeBuf(offs_buf);
        const srts_buf = try ctx.allocBuf(@as(usize, B) * TOP_K * 4);
        defer ctx.freeBuf(srts_buf);
        const ind_buf = try ctx.allocBuf(32);
        defer ctx.freeBuf(ind_buf);
        const gw = try ctx.allocBuf(@as(usize, E) * N * (K / 2));
        defer ctx.freeBuf(gw);
        const gs = try ctx.allocBuf(@as(usize, E) * N * (K / 16));
        defer ctx.freeBuf(gs);
        const gs2 = try ctx.allocBuf(E * 4);
        defer ctx.freeBuf(gs2);
        const uw = try ctx.allocBuf(@as(usize, E) * N * (K / 2));
        defer ctx.freeBuf(uw);
        const us = try ctx.allocBuf(@as(usize, E) * N * (K / 16));
        defer ctx.freeBuf(us);
        const us2 = try ctx.allocBuf(E * 4);
        defer ctx.freeBuf(us2);
        const mid_ref = try ctx.allocBuf(@as(usize, B) * TOP_K * N * 2);
        defer ctx.freeBuf(mid_ref);
        const mid_v2 = try ctx.allocBuf(@as(usize, B) * TOP_K * N * 2);
        defer ctx.freeBuf(mid_v2);
        try ctx.commitResidency();

        for (x_buf.slice(u16), 0..) |*v, i| v.* = (if ((i & 1) == 0) @as(u16, 0) else 0x8000) | @as(u16, 0x3D80 + @as(u16, nextByte(&state) & 0x7F));
        for (0..B * TOP_K) |i| inds_buf.slice(u32)[i] = @intCast((i * 7 + 3) % E);
        for (gw.contents()[0..gw.size()]) |*b| b.* = nextByte(&state);
        for (uw.contents()[0..uw.size()]) |*b| b.* = nextByte(&state);
        for (gs.contents()[0..gs.size()]) |*b| b.* = 0x30 | (nextByte(&state) & 0x1F);
        for (us.contents()[0..us.size()]) |*b| b.* = 0x30 | (nextByte(&state) & 0x1F);
        for (0..E) |e| {
            gs2.slice(f32)[e] = 0.2 + @as(f32, @floatFromInt(e)) * 0.01;
            us2.slice(f32)[e] = 0.15 + @as(f32, @floatFromInt(e)) * 0.01;
        }

        const p = MoePrefillParams{ .B = B, .N = N, .K = K, .top_k = TOP_K, .num_experts = E };
        try ctx.cmdBegin();
        try ctx.encBegin();
        ks.dispatchMoeBuildBucketsCompact(&ctx, inds_buf.gpuAddr(), offs_buf.gpuAddr(), srts_buf.gpuAddr(), ind_buf.gpuAddr(), B * TOP_K, E, ceilDiv(N, 64), ceilDiv(K, 64));
        ctx.barrier();
        ks.dispatchMoePrefillGateUpSwigluNvfp4(&ctx, x_buf.gpuAddr(), offs_buf.gpuAddr(), srts_buf.gpuAddr(), gw.gpuAddr(), gs.gpuAddr(), gs2.gpuAddr(), uw.gpuAddr(), us.gpuAddr(), us2.gpuAddr(), mid_ref.gpuAddr(), p);
        ctx.barrier();
        ks.dispatchMoePrefillGateUpSwigluNvfp4V2Indirect(&ctx, x_buf.gpuAddr(), offs_buf.gpuAddr(), srts_buf.gpuAddr(), gw.gpuAddr(), gs.gpuAddr(), gs2.gpuAddr(), uw.gpuAddr(), us.gpuAddr(), us2.gpuAddr(), mid_v2.gpuAddr(), ind_buf.gpuAddr(), p);
        ctx.encEnd();
        try ctx.submitAndWaitFast();

        for (mid_ref.slice(u16), mid_v2.slice(u16)) |a, b| try std.testing.expectEqual(a, b);
    }
}

test "P6-L6 flash_prefill_gqa_gate_v2 (BQ=64, BK=64) parity across bf16/fp8/q4, causal & SWA-2048 ring" {
    var ctx = try metal.Context.init("zig-out/bin/muse_spark.metallib");
    defer ctx.deinit();
    var ks = try KernelSet.init(&ctx);
    defer ks.deinit();

    var state: u64 = 0xAABBCCDDEEFF0011;
    const nextByte = struct {
        fn f(s: *u64) u8 {
            s.* = s.* *% 6364136223846793005 +% 1442695040888963407;
            return @intCast((s.* >> 56) & 0xFF);
        }
    }.f;
    const bf16ToF32 = struct {
        fn f(b: u16) f32 {
            return @bitCast(@as(u32, b) << 16);
        }
    }.f;

    const HQ: u32 = 16;
    const HK: u32 = 2;
    const D: u32 = 64;
    const KV_CAP: u32 = 2560; // tests SWA-2048 ring wrap-around!
    const B: u32 = 73; // tests 1 full BQ=64 tile + 1 partial tail tile (q_cnt=9 <= 32, skips half1!)

    const q_buf = try ctx.allocBuf(@as(usize, B) * HQ * D * 2);
    defer ctx.freeBuf(q_buf);
    const gate_buf = try ctx.allocBuf(@as(usize, B) * HQ * D * 2);
    defer ctx.freeBuf(gate_buf);
    const out_ref = try ctx.allocBuf(@as(usize, B) * HQ * D * 2);
    defer ctx.freeBuf(out_ref);
    const out_v2 = try ctx.allocBuf(@as(usize, B) * HQ * D * 2);
    defer ctx.freeBuf(out_v2);
    const k_buf = try ctx.allocBuf(@as(usize, HK) * KV_CAP * D * 2);
    defer ctx.freeBuf(k_buf);
    const v_buf = try ctx.allocBuf(@as(usize, HK) * KV_CAP * D * 2);
    defer ctx.freeBuf(v_buf);
    const k_sc = try ctx.allocBuf(@as(usize, HK) * KV_CAP * 4);
    defer ctx.freeBuf(k_sc);
    const v_sc = try ctx.allocBuf(@as(usize, HK) * KV_CAP * 4);
    defer ctx.freeBuf(v_sc);
    try ctx.commitResidency();

    for (q_buf.slice(u16), 0..) |*v, i| v.* = (if ((i & 1) == 0) @as(u16, 0) else 0x8000) | @as(u16, 0x3E00 + @as(u16, nextByte(&state) & 0x7F));
    for (gate_buf.slice(u16), 0..) |*v, i| v.* = (if ((i & 1) == 0) @as(u16, 0) else 0x8000) | @as(u16, 0x3D80 + @as(u16, nextByte(&state) & 0xFF));

    const kv_modes = [_]u32{ 0, 1, 2 }; // BF16, FP8, Q4
    const configs = [_]struct { pos: u32, sliding: u32 }{
        .{ .pos = 97, .sliding = 0 }, // Full attention with non-aligned warm prefix pos_offset=97
        .{ .pos = 2520, .sliding = 1 }, // SWA-2048 crossing KV_CAP=2560 ring wrap boundary!
    };

    for (kv_modes) |kv_mode| {
        if (kv_mode == 0) {
            for (k_buf.slice(u16), 0..) |*v, i| v.* = (if ((i & 1) == 0) @as(u16, 0) else 0x8000) | @as(u16, 0x3D80 + @as(u16, nextByte(&state) & 0x7F));
            for (v_buf.slice(u16), 0..) |*v, i| v.* = (if ((i & 1) == 0) @as(u16, 0) else 0x8000) | @as(u16, 0x3D80 + @as(u16, nextByte(&state) & 0x7F));
        } else if (kv_mode == 1) {
            for (k_buf.contents()[0 .. @as(usize, HK) * KV_CAP * D]) |*b| b.* = (nextByte(&state) & 0x80) | @as(u8, 0x20 + (nextByte(&state) & 0x1F));
            for (v_buf.contents()[0 .. @as(usize, HK) * KV_CAP * D]) |*b| b.* = (nextByte(&state) & 0x80) | @as(u8, 0x20 + (nextByte(&state) & 0x1F));
        } else {
            for (k_buf.contents()[0 .. @as(usize, HK) * KV_CAP * (D / 2)]) |*b| b.* = nextByte(&state);
            for (v_buf.contents()[0 .. @as(usize, HK) * KV_CAP * (D / 2)]) |*b| b.* = nextByte(&state);
            // half2(scale=0.125 (0x3000), min=-1.0 (0xBC00))
            for (0..@as(usize, HK) * KV_CAP) |idx| {
                k_sc.slice(u16)[idx * 2 + 0] = 0x3000;
                k_sc.slice(u16)[idx * 2 + 1] = 0xBC00;
                v_sc.slice(u16)[idx * 2 + 0] = 0x3000;
                v_sc.slice(u16)[idx * 2 + 1] = 0xBC00;
            }
        }

        for (configs) |cfg| {
            const p = FlashPrefillParams{
                .B = B,
                .HQ = HQ,
                .HK = HK,
                .D = D,
                .pos_offset = cfg.pos,
                .window_size = 2048,
                .kv_capacity = KV_CAP,
                .is_sliding = cfg.sliding,
                .kv_mode = kv_mode,
                .gate_row_stride = HQ * D,
                .gate_col_offset = 0,
            };

            try ctx.cmdBegin();
            try ctx.encBegin();
            ks.dispatchFlashPrefillGqaGate(&ctx, q_buf.gpuAddr(), k_buf.gpuAddr(), v_buf.gpuAddr(), k_sc.gpuAddr(), v_sc.gpuAddr(), gate_buf.gpuAddr(), out_ref.gpuAddr(), p);
            ks.dispatchFlashPrefillGqaGateV2(&ctx, q_buf.gpuAddr(), k_buf.gpuAddr(), v_buf.gpuAddr(), k_sc.gpuAddr(), v_sc.gpuAddr(), gate_buf.gpuAddr(), out_v2.gpuAddr(), p);
            ctx.encEnd();
            try ctx.submitAndWaitFast();

            var max_diff: f32 = 0.0;
            for (0..@as(usize, B) * HQ * D) |i| {
                const r = bf16ToF32(out_ref.slice(u16)[i]);
                const v = bf16ToF32(out_v2.slice(u16)[i]);
                const d = @abs(r - v);
                if (d > max_diff) max_diff = d;
            }
            if (max_diff > 2.5e-2) {
                std.debug.print("FlashPrefill v2 mismatch kv_mode={d} sliding={d} pos={d}: max_diff={d}\n", .{ kv_mode, cfg.sliding, cfg.pos, max_diff });
                return error.TestExpectedEqual;
            }
        }
    }
}

test "P6-L8 GPU parity: -fno-fast-math precise kernels vs CPU FP64 ground truth" {
    var ctx = try metal.Context.init("zig-out/bin/muse_spark.metallib");
    defer ctx.deinit();

    var ks_fast = try KernelSet.initWithOptions(&ctx, false);
    defer ks_fast.deinit();
    var ks_prec = try KernelSet.initWithOptions(&ctx, true);
    defer ks_prec.deinit();

    var state: u64 = 0x5036_4C38_9911_2233;
    const nextF32 = struct {
        fn f(s: *u64) f32 {
            s.* = s.* *% 6364136223846793005 +% 1442695040888963407;
            const u: u32 = @truncate(s.* >> 40);
            return (@as(f32, @floatFromInt(u)) / 8388608.0) - 1.0;
        }
    }.f;
    const bf16ToF32 = struct {
        fn f(b: u16) f32 {
            return @bitCast(@as(u32, b) << 16);
        }
    }.f;
    const f32ToBf16 = struct {
        fn f(x: f32) u16 {
            const bits: u32 = @bitCast(x);
            const lsb = (bits >> 16) & 1;
            const rounded = bits +% (0x7FFF +% lsb);
            return @truncate(rounded >> 16);
        }
    }.f;

    // 1. norm_add_norm_precise (B=2, D=4096) vs CPU FP64 ground truth
    {
        const B: u32 = 2;
        const D: u32 = 4096;
        const br = try ctx.allocBuf(@as(usize, B) * D * 2);
        defer ctx.freeBuf(br);
        const st = try ctx.allocBuf(@as(usize, B) * D * 4);
        defer ctx.freeBuf(st);
        const al = try ctx.allocBuf(@as(usize, D) * 4);
        defer ctx.freeBuf(al);
        const be = try ctx.allocBuf(@as(usize, D) * 4);
        defer ctx.freeBuf(be);
        const pw = try ctx.allocBuf(@as(usize, D) * 2);
        defer ctx.freeBuf(pw);
        const prw = try ctx.allocBuf(@as(usize, D) * 2);
        defer ctx.freeBuf(prw);
        const ns_p = try ctx.allocBuf(@as(usize, B) * D * 4);
        defer ctx.freeBuf(ns_p);
        const nm_p = try ctx.allocBuf(@as(usize, B) * D * 2);
        defer ctx.freeBuf(nm_p);
        const ns_f = try ctx.allocBuf(@as(usize, B) * D * 4);
        defer ctx.freeBuf(ns_f);
        const nm_f = try ctx.allocBuf(@as(usize, B) * D * 2);
        defer ctx.freeBuf(nm_f);

        for (br.slice(u16)) |*v| v.* = f32ToBf16(nextF32(&state) * 0.5);
        for (st.slice(f32)) |*v| v.* = nextF32(&state) * 2.0;
        for (al.slice(f32)) |*v| v.* = 0.8 + nextF32(&state) * 0.2;
        for (be.slice(f32)) |*v| v.* = 0.2 + nextF32(&state) * 0.1;
        for (pw.slice(u16)) |*v| v.* = f32ToBf16(1.0 + nextF32(&state) * 0.25);
        for (prw.slice(u16)) |*v| v.* = f32ToBf16(1.0 + nextF32(&state) * 0.25);

        const p = NormAddNormParams{ .B = B, .D = D, .post_eps = 1e-8, .pre_eps = 1e-5, .flags = 3 };
        try ctx.cmdBegin();
        try ctx.encBegin();
        ks_prec.dispatchNormAddNorm(&ctx, br.gpuAddr(), st.gpuAddr(), al.gpuAddr(), be.gpuAddr(), pw.gpuAddr(), prw.gpuAddr(), ns_p.gpuAddr(), nm_p.gpuAddr(), p);
        ks_fast.dispatchNormAddNorm(&ctx, br.gpuAddr(), st.gpuAddr(), al.gpuAddr(), be.gpuAddr(), pw.gpuAddr(), prw.gpuAddr(), ns_f.gpuAddr(), nm_f.gpuAddr(), p);
        ctx.encEnd();
        try ctx.submitAndWaitFast();

        var max_stream_err: f64 = 0.0;
        var max_norm_err: f64 = 0.0;
        for (0..B) |b| {
            var sum_sq: f64 = 0.0;
            for (0..D) |d| {
                const idx = b * D + d;
                const v = @as(f64, bf16ToF32(f32ToBf16(bf16ToF32(pw.slice(u16)[d]) * bf16ToF32(br.slice(u16)[idx]))));
                sum_sq += v * v;
            }
            const rstd = 1.0 / @sqrt(sum_sq / @as(f64, D) + 1e-8);
            var sum_sq2: f64 = 0.0;
            var s_cpu: [4096]f64 = undefined;
            for (0..D) |d| {
                const idx = b * D + d;
                const v = @as(f64, bf16ToF32(f32ToBf16(bf16ToF32(pw.slice(u16)[d]) * bf16ToF32(br.slice(u16)[idx]))));
                const n = @as(f64, bf16ToF32(f32ToBf16(@floatCast(v * rstd))));
                const s = @as(f64, al.slice(f32)[d]) * @as(f64, st.slice(f32)[idx]) + @as(f64, be.slice(f32)[d]) * n;
                s_cpu[d] = s;
                sum_sq2 += s * s;
                const err = @abs(@as(f64, ns_p.slice(f32)[idx]) - s);
                if (err > max_stream_err) max_stream_err = err;
            }
            const rstd2 = 1.0 / @sqrt(sum_sq2 / @as(f64, D) + 1e-5);
            for (0..D) |d| {
                const idx = b * D + d;
                const exp_nm = @as(f64, bf16ToF32(f32ToBf16(@floatCast(s_cpu[d] * rstd2 * @as(f64, bf16ToF32(prw.slice(u16)[d]))))));
                const err = @abs(@as(f64, bf16ToF32(nm_p.slice(u16)[idx])) - exp_nm);
                if (err > max_norm_err) max_norm_err = err;
            }
        }
        try std.testing.expect(max_stream_err < 1e-5);
        try std.testing.expect(max_norm_err < 2e-2);
    }

    // 2. post_expert_norm_combine_precise (B=2, K=8, D=4096) vs CPU FP64 ground truth
    {
        const B: u32 = 2;
        const K: u32 = 8;
        const D: u32 = 4096;
        const exps = try ctx.allocBuf(@as(usize, B) * K * D * 2);
        defer ctx.freeBuf(exps);
        const wts = try ctx.allocBuf(@as(usize, B) * K * 4);
        defer ctx.freeBuf(wts);
        const nw = try ctx.allocBuf(@as(usize, D) * 2);
        defer ctx.freeBuf(nw);
        const out_p = try ctx.allocBuf(@as(usize, B) * D * 2);
        defer ctx.freeBuf(out_p);

        for (exps.slice(u16)) |*v| v.* = f32ToBf16(nextF32(&state));
        for (wts.slice(f32)) |*v| v.* = 0.05 + @abs(nextF32(&state)) * 0.2;
        for (nw.slice(u16)) |*v| v.* = f32ToBf16(0.9 + nextF32(&state) * 0.2);

        const p = PostExpertCombineParams{ .B = B, .K = K, .D = D, .eps = 1e-8 };
        try ctx.cmdBegin();
        try ctx.encBegin();
        ks_prec.dispatchPostExpertNormCombine(&ctx, exps.gpuAddr(), wts.gpuAddr(), nw.gpuAddr(), out_p.gpuAddr(), p);
        ctx.encEnd();
        try ctx.submitAndWaitFast();

        var max_err: f64 = 0.0;
        for (0..B) |b| {
            var invs: [8]f64 = undefined;
            for (0..K) |k| {
                var sq: f64 = 0.0;
                for (0..D) |d| {
                    const v = @as(f64, bf16ToF32(exps.slice(u16)[(b * K + k) * D + d])) * @as(f64, bf16ToF32(nw.slice(u16)[d]));
                    sq += v * v;
                }
                invs[k] = 1.0 / @sqrt(sq / @as(f64, D) + 1e-8);
            }
            for (0..D) |d| {
                var acc: f32 = 0.0;
                for (0..K) |k| {
                    const v = bf16ToF32(exps.slice(u16)[(b * K + k) * D + d]) * bf16ToF32(nw.slice(u16)[d]);
                    const ew = bf16ToF32(f32ToBf16(wts.slice(f32)[b * K + k]));
                    const inv_f32: f32 = @floatCast(invs[k]);
                    acc = bf16ToF32(f32ToBf16(acc + (v * inv_f32) * ew));
                }
                const err = @abs(@as(f64, bf16ToF32(out_p.slice(u16)[b * D + d])) - @as(f64, acc));
                if (err > max_err) max_err = err;
            }
        }
        try std.testing.expect(max_err < 2e-2);
    }

    // 3. expert_routing_precise (B=4, E=256, top_k=8) exact tie-break & weight normalization
    {
        const B: u32 = 4;
        const E: u32 = 256;
        const TOPK: u32 = 8;
        const logits = try ctx.allocBuf(@as(usize, B) * E * 4);
        defer ctx.freeBuf(logits);
        const bias = try ctx.allocBuf(@as(usize, E) * 4);
        defer ctx.freeBuf(bias);
        const inds = try ctx.allocBuf(@as(usize, B) * TOPK * 4);
        defer ctx.freeBuf(inds);
        const wts = try ctx.allocBuf(@as(usize, B) * TOPK * 4);
        defer ctx.freeBuf(wts);

        for (logits.slice(f32)) |*v| v.* = nextF32(&state) * 3.0;
        for (bias.slice(f32)) |*v| v.* = nextF32(&state) * 0.05;
        // Inject an exact tie on token 0 between experts 5 and 12 (lowest index 5 must win!)
        logits.slice(f32)[5] = 2.5;
        logits.slice(f32)[12] = 2.5;
        bias.slice(f32)[5] = 1.0;
        bias.slice(f32)[12] = 1.0;

        const p = ExpertRoutingParams{ .B = B, .E = E, .top_k = TOPK };
        try ctx.cmdBegin();
        try ctx.encBegin();
        ks_prec.dispatchExpertRouting(&ctx, logits.gpuAddr(), bias.gpuAddr(), inds.gpuAddr(), wts.gpuAddr(), p);
        ctx.encEnd();
        try ctx.submitAndWaitFast();

        try std.testing.expectEqual(@as(u32, 5), inds.slice(u32)[0]);
        try std.testing.expectEqual(@as(u32, 12), inds.slice(u32)[1]);
        for (0..B) |b| {
            var sum_w: f64 = 0.0;
            for (0..TOPK) |k| sum_w += @as(f64, wts.slice(f32)[b * TOPK + k]);
            try std.testing.expect(@abs(sum_w - 1.0) < 1e-6);
        }
    }
}

test "P6-L9/P6-L10a paged KV & batched B=4 continuous-batching GPU parity (bf16/fp8/q4, scrambled pages, SWA wrap)" {
    var ctx = try metal.Context.init("zig-out/bin/muse_spark.metallib");
    defer ctx.deinit();
    var ks = try KernelSet.init(&ctx);
    defer ks.deinit();

    var state: u64 = 0x5036_4C39_4C31_3041;
    const nextByte = struct {
        fn f(s: *u64) u8 {
            s.* = s.* *% 6364136223846793005 +% 1442695040888963407;
            return @intCast((s.* >> 56) & 0xFF);
        }
    }.f;
    const bf16ToF32 = struct {
        fn f(b: u16) f32 {
            return @bitCast(@as(u32, b) << 16);
        }
    }.f;

    const HQ: u32 = 16;
    const HK: u32 = 2;
    const D: u32 = 64;
    const QKVG_DIM: u32 = 2 * (HQ + HK) * D;
    const GATE_OFF: u32 = (HQ + 2 * HK) * D;
    const NUM_SLOTS: u32 = 4;
    const MAX_PAGES_PER_SEQ: u32 = 8; // up to 512 tokens/slot
    const NUM_PHYS_PAGES: u32 = 32; // physical pool
    const CONTIG_CAP: u32 = 512;
    const SWA_CAP: u32 = 2560;
    const B_PRE: u32 = 135; // > 2 pages (pages 0, 1, 2)

    // Buffers for single-seq prefill + decode parity (contig vs paged scrambled)
    const qkvg_pre = try ctx.allocBuf(@as(usize, B_PRE) * QKVG_DIM * 2);
    defer ctx.freeBuf(qkvg_pre);
    const q_ref = try ctx.allocBuf(@as(usize, B_PRE) * HQ * D * 2);
    defer ctx.freeBuf(q_ref);
    const q_pg = try ctx.allocBuf(@as(usize, B_PRE) * HQ * D * 2);
    defer ctx.freeBuf(q_pg);
    const out_ref = try ctx.allocBuf(@as(usize, B_PRE) * HQ * D * 2);
    defer ctx.freeBuf(out_ref);
    const out_pg = try ctx.allocBuf(@as(usize, B_PRE) * HQ * D * 2);
    defer ctx.freeBuf(out_pg);

    // Contiguous KV (used as reference for each of 4 sequences)
    const k_ref = try ctx.allocBuf(@as(usize, HK) * CONTIG_CAP * D * 2);
    defer ctx.freeBuf(k_ref);
    const v_ref = try ctx.allocBuf(@as(usize, HK) * CONTIG_CAP * D * 2);
    defer ctx.freeBuf(v_ref);
    const ksc_ref = try ctx.allocBuf(@as(usize, HK) * CONTIG_CAP * 4);
    defer ctx.freeBuf(ksc_ref);
    const vsc_ref = try ctx.allocBuf(@as(usize, HK) * CONTIG_CAP * 4);
    defer ctx.freeBuf(vsc_ref);

    // Paged global KV pool: [NUM_PHYS_PAGES, HK, 64, D]
    const k_pg = try ctx.allocBuf(@as(usize, NUM_PHYS_PAGES) * HK * 64 * D * 2);
    defer ctx.freeBuf(k_pg);
    const v_pg = try ctx.allocBuf(@as(usize, NUM_PHYS_PAGES) * HK * 64 * D * 2);
    defer ctx.freeBuf(v_pg);
    const ksc_pg = try ctx.allocBuf(@as(usize, NUM_PHYS_PAGES) * HK * 64 * 4);
    defer ctx.freeBuf(ksc_pg);
    const vsc_pg = try ctx.allocBuf(@as(usize, NUM_PHYS_PAGES) * HK * 64 * 4);
    defer ctx.freeBuf(vsc_pg);

    // Page table + batched seq_slots / seq_pos + Split-K scratch
    const pt_buf = try ctx.allocBuf(@as(usize, NUM_SLOTS) * MAX_PAGES_PER_SEQ * 4);
    defer ctx.freeBuf(pt_buf);
    const slots_buf = try ctx.allocBuf(16 * 4);
    defer ctx.freeBuf(slots_buf);
    const pos_buf = try ctx.allocBuf(16 * 4);
    defer ctx.freeBuf(pos_buf);
    const po_buf = try ctx.allocBuf(@as(usize, 4) * 8 * HQ * D * 4);
    defer ctx.freeBuf(po_buf);
    const pml_buf = try ctx.allocBuf(@as(usize, 4) * 8 * HQ * 8);
    defer ctx.freeBuf(pml_buf);

    for (qkvg_pre.slice(u16), 0..) |*v, i| {
        v.* = (if ((i & 1) == 0) @as(u16, 0) else 0x8000) | @as(u16, 0x3D80 + @as(u16, nextByte(&state) & 0xFF));
    }

    // Scrambled non-contiguous physical page table for all 4 slots (slot 0..3 disjoint pages)
    const pt = pt_buf.slice(u32);
    const scrambled = [_]u32{
        29, 14, 3, 21, 8, 31, 0, 17, // slot 0
        11, 26, 5, 19, 2, 24, 9, 30, // slot 1
        22, 7, 15, 1, 28, 12, 4, 20, // slot 2
        16, 25, 6, 18, 27, 10, 13, 23, // slot 3
    };
    @memcpy(pt[0..scrambled.len], &scrambled);

    // Part A: Prefill + Decode (single-pass & Split-K) across all 3 KV modes on slot 2 with scrambled pages!
    for ([_]u32{ 0, 1, 2 }) |kv_mode| {
        try ctx.cmdBegin();
        try ctx.encBegin();
        ks.dispatchQkNormRopeKvStore(&ctx, qkvg_pre.gpuAddr(), q_ref.gpuAddr(), k_ref.gpuAddr(), v_ref.gpuAddr(), ksc_ref.gpuAddr(), vsc_ref.gpuAddr(), .{
            .B = B_PRE,
            .HQ = HQ,
            .HK = HK,
            .pos_offset = 0,
            .kv_capacity = CONTIG_CAP,
            .use_rope = 0,
            .is_sliding = 0,
            .kv_mode = kv_mode,
        });
        ks.dispatchQkNormRopeKvStorePaged(&ctx, qkvg_pre.gpuAddr(), q_pg.gpuAddr(), k_pg.gpuAddr(), v_pg.gpuAddr(), ksc_pg.gpuAddr(), vsc_pg.gpuAddr(), pt_buf.gpuAddr(), slots_buf.gpuAddr(), pos_buf.gpuAddr(), .{
            .B = B_PRE,
            .HQ = HQ,
            .HK = HK,
            .pos_offset = 0,
            .kv_capacity = CONTIG_CAP,
            .use_rope = 0,
            .is_sliding = 0,
            .kv_mode = kv_mode,
            .max_pages_per_seq = MAX_PAGES_PER_SEQ,
            .single_slot_id = 2,
            .batched_pos = 0,
        });
        ctx.barrier();
        ks.dispatchFlashPrefillGqaGateV2(&ctx, q_ref.gpuAddr(), k_ref.gpuAddr(), v_ref.gpuAddr(), ksc_ref.gpuAddr(), vsc_ref.gpuAddr(), qkvg_pre.gpuAddr(), out_ref.gpuAddr(), .{
            .B = B_PRE,
            .HQ = HQ,
            .HK = HK,
            .pos_offset = 0,
            .kv_capacity = CONTIG_CAP,
            .is_sliding = 0,
            .kv_mode = kv_mode,
            .gate_row_stride = QKVG_DIM,
            .gate_col_offset = GATE_OFF,
        });
        ks.dispatchFlashPrefillGqaGatePaged(&ctx, q_pg.gpuAddr(), k_pg.gpuAddr(), v_pg.gpuAddr(), ksc_pg.gpuAddr(), vsc_pg.gpuAddr(), qkvg_pre.gpuAddr(), out_pg.gpuAddr(), pt_buf.gpuAddr(), .{
            .B = B_PRE,
            .HQ = HQ,
            .HK = HK,
            .pos_offset = 0,
            .kv_capacity = CONTIG_CAP,
            .is_sliding = 0,
            .kv_mode = kv_mode,
            .gate_row_stride = QKVG_DIM,
            .gate_col_offset = GATE_OFF,
            .max_pages_per_seq = MAX_PAGES_PER_SEQ,
            .slot_id = 2,
        });
        ctx.encEnd();
        try ctx.submitAndWaitFast();

        var pre_diffs: usize = 0;
        for (out_ref.slice(u16), out_pg.slice(u16)) |a, b| {
            if (a != b) pre_diffs += 1;
        }
        try std.testing.expectEqual(@as(usize, 0), pre_diffs);
    }

    // Part B: Continuous Batching B=4 decode (batched_pos=1) with 4 distinct lengths & scrambled page tables!
    // Lengths before decode step: slot 0 -> 17, slot 1 -> 135, slot 2 -> 70, slot 3 -> 200
    const slot_lens = [4]u32{ 17, 135, 70, 200 };
    const qkvg_step = try ctx.allocBuf(4 * QKVG_DIM * 2);
    defer ctx.freeBuf(qkvg_step);
    const q_step_pg = try ctx.allocBuf(4 * HQ * D * 2);
    defer ctx.freeBuf(q_step_pg);
    const out_step_pg = try ctx.allocBuf(4 * HQ * D * 2);
    defer ctx.freeBuf(out_step_pg);
    const out_step_splitk = try ctx.allocBuf(4 * HQ * D * 2);
    defer ctx.freeBuf(out_step_splitk);
    const out_step_ref = try ctx.allocBuf(4 * HQ * D * 2);
    defer ctx.freeBuf(out_step_ref);

    const qkvg_seq = try ctx.allocBuf(201 * QKVG_DIM * 2);
    defer ctx.freeBuf(qkvg_seq);

    // Populate each slot's prefix [0..slot_lens[s]) into BOTH paged pool and compute contiguous reference for pos=slot_lens[s]
    for (0..4) |s| {
        const len = slot_lens[s];
        for (qkvg_seq.slice(u16)[0 .. @as(usize, len + 1) * QKVG_DIM], 0..) |*v, i| {
            v.* = (if (((i + s) & 1) == 0) @as(u16, 0) else 0x8000) | @as(u16, 0x3D80 + @as(u16, nextByte(&state) & 0xFF));
        }
        // Save the decode token row (index `len`) into qkvg_step[s]
        @memcpy(
            qkvg_step.slice(u16)[s * QKVG_DIM .. (s + 1) * QKVG_DIM],
            qkvg_seq.slice(u16)[@as(usize, len) * QKVG_DIM .. @as(usize, len + 1) * QKVG_DIM],
        );

        try ctx.cmdBegin();
        try ctx.encBegin();
        // Store prefix [0..len) into paged pool for slot s
        ks.dispatchQkNormRopeKvStorePaged(&ctx, qkvg_seq.gpuAddr(), q_pg.gpuAddr(), k_pg.gpuAddr(), v_pg.gpuAddr(), ksc_pg.gpuAddr(), vsc_pg.gpuAddr(), pt_buf.gpuAddr(), slots_buf.gpuAddr(), pos_buf.gpuAddr(), .{
            .B = len,
            .HQ = HQ,
            .HK = HK,
            .pos_offset = 0,
            .kv_capacity = CONTIG_CAP,
            .use_rope = 0,
            .is_sliding = 0,
            .kv_mode = 0,
            .max_pages_per_seq = MAX_PAGES_PER_SEQ,
            .single_slot_id = @intCast(s),
            .batched_pos = 0,
        });
        // Reference: store full [0..len+1) into contiguous k_ref/v_ref, then decode last token at pos=len
        ks.dispatchQkNormRopeKvStore(&ctx, qkvg_seq.gpuAddr(), q_ref.gpuAddr(), k_ref.gpuAddr(), v_ref.gpuAddr(), ksc_ref.gpuAddr(), vsc_ref.gpuAddr(), .{
            .B = len + 1,
            .HQ = HQ,
            .HK = HK,
            .pos_offset = 0,
            .kv_capacity = CONTIG_CAP,
            .use_rope = 0,
            .is_sliding = 0,
            .kv_mode = 0,
        });
        ctx.barrier();
        const q_last_addr = q_ref.gpuAddr() + @as(u64, len) * HQ * D * 2;
        const g_last_addr = qkvg_seq.gpuAddr() + @as(u64, len) * QKVG_DIM * 2;
        const out_s_addr = out_step_ref.gpuAddr() + @as(u64, s) * HQ * D * 2;
        ks.dispatchFlashDecodeGqaGate(&ctx, q_last_addr, k_ref.gpuAddr(), v_ref.gpuAddr(), ksc_ref.gpuAddr(), vsc_ref.gpuAddr(), g_last_addr, out_s_addr, po_buf.gpuAddr(), pml_buf.gpuAddr(), .{
            .B = 1,
            .HQ = HQ,
            .HK = HK,
            .pos_offset = len,
            .kv_capacity = CONTIG_CAP,
            .is_sliding = 0,
            .kv_mode = 0,
            .num_splits = 1,
            .gate_row_stride = QKVG_DIM,
            .gate_col_offset = GATE_OFF,
        });
        ctx.encEnd();
        try ctx.submitAndWaitFast();
    }

    // Now run ONE batched B=4 decode step across all 4 slots simultaneously!
    slots_buf.slice(u32)[0] = 0;
    slots_buf.slice(u32)[1] = 1;
    slots_buf.slice(u32)[2] = 2;
    slots_buf.slice(u32)[3] = 3;
    @memcpy(pos_buf.slice(u32)[0..4], &slot_lens);

    try ctx.cmdBegin();
    try ctx.encBegin();
    ks.dispatchQkNormRopeKvStorePaged(&ctx, qkvg_step.gpuAddr(), q_step_pg.gpuAddr(), k_pg.gpuAddr(), v_pg.gpuAddr(), ksc_pg.gpuAddr(), vsc_pg.gpuAddr(), pt_buf.gpuAddr(), slots_buf.gpuAddr(), pos_buf.gpuAddr(), .{
        .B = 4,
        .HQ = HQ,
        .HK = HK,
        .pos_offset = 0,
        .kv_capacity = CONTIG_CAP,
        .use_rope = 0,
        .is_sliding = 0,
        .kv_mode = 0,
        .max_pages_per_seq = MAX_PAGES_PER_SEQ,
        .batched_pos = 1,
    });
    ctx.barrier();
    ks.dispatchFlashDecodeGqaGatePaged(&ctx, q_step_pg.gpuAddr(), k_pg.gpuAddr(), v_pg.gpuAddr(), ksc_pg.gpuAddr(), vsc_pg.gpuAddr(), qkvg_step.gpuAddr(), out_step_pg.gpuAddr(), po_buf.gpuAddr(), pml_buf.gpuAddr(), pt_buf.gpuAddr(), slots_buf.gpuAddr(), pos_buf.gpuAddr(), .{
        .B = 4,
        .HQ = HQ,
        .HK = HK,
        .kv_capacity = CONTIG_CAP,
        .is_sliding = 0,
        .kv_mode = 0,
        .num_splits = 1,
        .gate_row_stride = QKVG_DIM,
        .gate_col_offset = GATE_OFF,
        .max_pages_per_seq = MAX_PAGES_PER_SEQ,
        .batched_pos = 1,
    });
    ks.dispatchFlashDecodeGqaGatePaged(&ctx, q_step_pg.gpuAddr(), k_pg.gpuAddr(), v_pg.gpuAddr(), ksc_pg.gpuAddr(), vsc_pg.gpuAddr(), qkvg_step.gpuAddr(), out_step_splitk.gpuAddr(), po_buf.gpuAddr(), pml_buf.gpuAddr(), pt_buf.gpuAddr(), slots_buf.gpuAddr(), pos_buf.gpuAddr(), .{
        .B = 4,
        .HQ = HQ,
        .HK = HK,
        .kv_capacity = CONTIG_CAP,
        .is_sliding = 0,
        .kv_mode = 0,
        .num_splits = 4,
        .gate_row_stride = QKVG_DIM,
        .gate_col_offset = GATE_OFF,
        .max_pages_per_seq = MAX_PAGES_PER_SEQ,
        .batched_pos = 1,
    });
    ctx.encEnd();
    try ctx.submitAndWaitFast();

    // Verify bit-exact parity for single-pass batched decode and <1e-2 parity for Split-K batched decode!
    var bat_diffs: usize = 0;
    var splitk_max_diff: f32 = 0.0;
    for (0..4 * HQ * D) |i| {
        if (out_step_ref.slice(u16)[i] != out_step_pg.slice(u16)[i]) bat_diffs += 1;
        const d = @abs(bf16ToF32(out_step_ref.slice(u16)[i]) - bf16ToF32(out_step_splitk.slice(u16)[i]));
        if (d > splitk_max_diff) splitk_max_diff = d;
    }
    try std.testing.expectEqual(@as(usize, 0), bat_diffs);
    try std.testing.expect(splitk_max_diff < 1e-2);

    // Part C: SWA-2048 per-slot ring wrap-around on slot_id=2 (pos_offset=2520, SWA_CAP=2560, B=73)
    const k_swa_ref = try ctx.allocBuf(@as(usize, HK) * SWA_CAP * D * 2);
    defer ctx.freeBuf(k_swa_ref);
    const v_swa_ref = try ctx.allocBuf(@as(usize, HK) * SWA_CAP * D * 2);
    defer ctx.freeBuf(v_swa_ref);
    const k_swa_multi = try ctx.allocBuf(@as(usize, NUM_SLOTS) * HK * SWA_CAP * D * 2);
    defer ctx.freeBuf(k_swa_multi);
    const v_swa_multi = try ctx.allocBuf(@as(usize, NUM_SLOTS) * HK * SWA_CAP * D * 2);
    defer ctx.freeBuf(v_swa_multi);
    for (k_swa_ref.slice(u16), 0..) |*v, i| v.* = (if ((i & 1) == 0) @as(u16, 0) else 0x8000) | @as(u16, 0x3D80 + @as(u16, nextByte(&state) & 0x7F));
    for (v_swa_ref.slice(u16), 0..) |*v, i| v.* = (if ((i & 1) == 0) @as(u16, 0) else 0x8000) | @as(u16, 0x3D80 + @as(u16, nextByte(&state) & 0x7F));
    // Place identical data into slot 2's slice of k_swa_multi / v_swa_multi
    const slot_elems = @as(usize, HK) * SWA_CAP * D;
    @memcpy(k_swa_multi.slice(u16)[2 * slot_elems .. 3 * slot_elems], k_swa_ref.slice(u16));
    @memcpy(v_swa_multi.slice(u16)[2 * slot_elems .. 3 * slot_elems], v_swa_ref.slice(u16));

    const B_SWA: u32 = 73;
    try ctx.cmdBegin();
    try ctx.encBegin();
    ks.dispatchQkNormRopeKvStore(&ctx, qkvg_pre.gpuAddr(), q_ref.gpuAddr(), k_swa_ref.gpuAddr(), v_swa_ref.gpuAddr(), ksc_ref.gpuAddr(), vsc_ref.gpuAddr(), .{
        .B = B_SWA,
        .HQ = HQ,
        .HK = HK,
        .pos_offset = 2520,
        .kv_capacity = SWA_CAP,
        .use_rope = 1,
        .is_sliding = 1,
        .kv_mode = 0,
    });
    ks.dispatchQkNormRopeKvStorePaged(&ctx, qkvg_pre.gpuAddr(), q_pg.gpuAddr(), k_swa_multi.gpuAddr(), v_swa_multi.gpuAddr(), ksc_pg.gpuAddr(), vsc_pg.gpuAddr(), pt_buf.gpuAddr(), slots_buf.gpuAddr(), pos_buf.gpuAddr(), .{
        .B = B_SWA,
        .HQ = HQ,
        .HK = HK,
        .pos_offset = 2520,
        .kv_capacity = SWA_CAP,
        .use_rope = 1,
        .is_sliding = 1,
        .kv_mode = 0,
        .max_pages_per_seq = MAX_PAGES_PER_SEQ,
        .single_slot_id = 2,
        .batched_pos = 0,
    });
    ctx.barrier();
    ks.dispatchFlashPrefillGqaGateV2(&ctx, q_ref.gpuAddr(), k_swa_ref.gpuAddr(), v_swa_ref.gpuAddr(), ksc_ref.gpuAddr(), vsc_ref.gpuAddr(), qkvg_pre.gpuAddr(), out_ref.gpuAddr(), .{
        .B = B_SWA,
        .HQ = HQ,
        .HK = HK,
        .pos_offset = 2520,
        .kv_capacity = SWA_CAP,
        .is_sliding = 1,
        .kv_mode = 0,
        .gate_row_stride = QKVG_DIM,
        .gate_col_offset = GATE_OFF,
    });
    ks.dispatchFlashPrefillGqaGatePaged(&ctx, q_pg.gpuAddr(), k_swa_multi.gpuAddr(), v_swa_multi.gpuAddr(), ksc_pg.gpuAddr(), vsc_pg.gpuAddr(), qkvg_pre.gpuAddr(), out_pg.gpuAddr(), pt_buf.gpuAddr(), .{
        .B = B_SWA,
        .HQ = HQ,
        .HK = HK,
        .pos_offset = 2520,
        .kv_capacity = SWA_CAP,
        .is_sliding = 1,
        .kv_mode = 0,
        .gate_row_stride = QKVG_DIM,
        .gate_col_offset = GATE_OFF,
        .max_pages_per_seq = MAX_PAGES_PER_SEQ,
        .slot_id = 2,
    });
    ctx.encEnd();
    try ctx.submitAndWaitFast();

    var swa_diffs: usize = 0;
    for (out_ref.slice(u16)[0 .. @as(usize, B_SWA) * HQ * D], out_pg.slice(u16)[0 .. @as(usize, B_SWA) * HQ * D]) |a, b| {
        if (a != b) swa_diffs += 1;
    }
    try std.testing.expectEqual(@as(usize, 0), swa_diffs);
}

test "Adversarial P6-L2/L5/L7: bf16_to_fp16 outlier clamping, shared-X back-to-back FP8 NAX & gemv_nvfp4_mb M=8/4/5 parity" {
    var ctx = try metal.Context.init("zig-out/bin/muse_spark.metallib");
    defer ctx.deinit();
    var ks = try KernelSet.init(&ctx);
    defer ks.deinit();

    const lcgByte = struct {
        fn next(s: *u64) u8 {
            s.* = s.* *% 6364136223846793005 +% 1;
            return @truncate(s.* >> 56);
        }
    }.next;
    const bf16ToF32 = struct {
        fn conv(bits: u16) f32 {
            return @bitCast(@as(u32, bits) << 16);
        }
    }.conv;

    // 1. Bug 7: BF16 outliers (+/- 1e20) multiplied by 0.0 FP8 weights MUST NOT produce NaN or Inf!
    {
        const M: u32 = 8;
        const N: u32 = 64;
        const K: u32 = 64;
        const x_bf = try ctx.allocBuf(@as(usize, M) * K * 2);
        defer ctx.freeBuf(x_bf);
        const x_h = try ctx.allocBuf(@as(usize, M) * K * 2);
        defer ctx.freeBuf(x_h);
        const w_fp8 = try ctx.allocBuf(@as(usize, N) * K);
        defer ctx.freeBuf(w_fp8);
        const w_sc = try ctx.allocBuf(@as(usize, N) * 4);
        defer ctx.freeBuf(w_sc);
        const y_out = try ctx.allocBuf(@as(usize, M) * N * 2);
        defer ctx.freeBuf(y_out);
        try ctx.commitResidency();

        // Fill X with +/- 1e20 BF16 outliers (far beyond FP16 max 65504!)
        const pos_1e20: u16 = @truncate(@as(u32, @bitCast(@as(f32, 1.0e20))) >> 16);
        const neg_1e20: u16 = @truncate(@as(u32, @bitCast(@as(f32, -1.0e20))) >> 16);
        for (x_bf.slice(u16), 0..) |*v, i| {
            v.* = if ((i & 1) == 0) pos_1e20 else neg_1e20;
        }
        // Fill W with exact 0.0 FP8 bytes (unclamped FP16 Inf * 0.0 => NaN!)
        @memset(w_fp8.contents()[0 .. @as(usize, N) * K], 0);
        @memset(w_sc.slice(f32)[0..N], 1.0);

        try ctx.cmdBegin();
        try ctx.encBegin();
        ks.dispatchGemmFp8NaxSmall(&ctx, x_bf.gpuAddr(), x_h.gpuAddr(), w_fp8.gpuAddr(), w_sc.gpuAddr(), y_out.gpuAddr(), M, N, K);
        ctx.encEnd();
        try ctx.submitAndWaitFast();

        for (y_out.slice(u16)) |bits| {
            const fv = bf16ToF32(bits);
            try std.testing.expect(std.math.isFinite(fv));
            try std.testing.expectEqual(@as(f32, 0.0), fv);
        }
    }

    // 2. Bug 1: Shared-X single cast + 3 back-to-back FP8 NAX projections (Q, K, V) in ONE CB vs gemv_fp8!
    {
        const M: u32 = 8;
        const N: u32 = 128;
        const K: u32 = 512;
        const x_bf = try ctx.allocBuf(@as(usize, M) * K * 2);
        defer ctx.freeBuf(x_bf);
        const x_h = try ctx.allocBuf(@as(usize, M) * K * 2);
        defer ctx.freeBuf(x_h);
        var w_fp8: [3]metal.Buffer = undefined;
        var w_sc: [3]metal.Buffer = undefined;
        var y_nax: [3]metal.Buffer = undefined;
        var y_ref: [3]metal.Buffer = undefined;
        for (0..3) |p| {
            w_fp8[p] = try ctx.allocBuf(@as(usize, N) * K);
            w_sc[p] = try ctx.allocBuf(@as(usize, N) * 4);
            y_nax[p] = try ctx.allocBuf(@as(usize, M) * N * 2);
            y_ref[p] = try ctx.allocBuf(@as(usize, M) * N * 2);
        }
        defer for (0..3) |p| {
            ctx.freeBuf(w_fp8[p]);
            ctx.freeBuf(w_sc[p]);
            ctx.freeBuf(y_nax[p]);
            ctx.freeBuf(y_ref[p]);
        };
        try ctx.commitResidency();

        var st: u64 = 0x55AA33CC11223344;
        for (x_bf.slice(u16), 0..) |*v, i| {
            v.* = (if ((i & 1) == 0) @as(u16, 0) else 0x8000) | @as(u16, 0x3D80 + @as(u16, lcgByte(&st) & 0x7F));
        }
        for (0..3) |p| {
            for (w_fp8[p].contents()[0 .. @as(usize, N) * K]) |*b| {
                const raw = lcgByte(&st);
                // Avoid E4M3 NaN (0x7F / 0xFF)
                b.* = if ((raw & 0x7F) == 0x7F) 0x38 else raw & 0xBF;
            }
            for (w_sc[p].slice(f32)[0..N], 0..) |*s, r| {
                s.* = 0.01 * @as(f32, @floatFromInt((r % 7) + 1));
            }
        }

        try ctx.cmdBegin();
        try ctx.encBegin();
        ks.dispatchBf16ToFp16(&ctx, x_bf.gpuAddr(), x_h.gpuAddr(), M * K);
        ctx.barrier();
        for (0..3) |p| {
            ks.dispatchGemmFp8NaxSmallFp16In(&ctx, x_h.gpuAddr(), w_fp8[p].gpuAddr(), w_sc[p].gpuAddr(), y_nax[p].gpuAddr(), M, N, K);
            ks.dispatchGemvFp8(&ctx, x_bf.gpuAddr(), w_fp8[p].gpuAddr(), w_sc[p].gpuAddr(), y_ref[p].gpuAddr(), M, N, K, 0);
        }
        ctx.encEnd();
        try ctx.submitAndWaitFast();

        for (0..3) |p| {
            var max_diff: f32 = 0.0;
            for (y_nax[p].slice(u16), y_ref[p].slice(u16)) |a, b| {
                const d = @abs(bf16ToF32(a) - bf16ToF32(b));
                if (d > max_diff) max_diff = d;
            }
            try std.testing.expect(max_diff < 2e-2);
        }
    }

    // 3. Bug 6: Scalar-register hoisted gemv_nvfp4_mb parity across M=8, M=4, and M=5 (all 3 paths!)
    {
        const N: u32 = 128;
        const K: u32 = 1536; // exercises both k_main and tail loops
        const x_buf = try ctx.allocBuf(8 * @as(usize, K) * 2);
        defer ctx.freeBuf(x_buf);
        const w_buf = try ctx.allocBuf(@as(usize, N) * (K / 2));
        defer ctx.freeBuf(w_buf);
        const sc_buf = try ctx.allocBuf(@as(usize, N) * (K / 16));
        defer ctx.freeBuf(sc_buf);
        const sc2_buf = try ctx.allocBuf(4);
        defer ctx.freeBuf(sc2_buf);
        const y_ref = try ctx.allocBuf(8 * @as(usize, N) * 2);
        defer ctx.freeBuf(y_ref);
        const y_mb = try ctx.allocBuf(8 * @as(usize, N) * 2);
        defer ctx.freeBuf(y_mb);
        try ctx.commitResidency();

        var st: u64 = 0xCAFEBABE12345678;
        for (x_buf.slice(u16), 0..) |*v, i| {
            v.* = (if ((i & 1) == 0) @as(u16, 0) else 0x8000) | @as(u16, 0x3D40 + @as(u16, lcgByte(&st) & 0x7F));
        }
        for (w_buf.contents()[0 .. @as(usize, N) * (K / 2)]) |*b| b.* = lcgByte(&st);
        for (sc_buf.contents()[0 .. @as(usize, N) * (K / 16)]) |*b| b.* = 0x30 | (lcgByte(&st) & 0x0F);
        sc2_buf.slice(f32)[0] = 0.25;

        for ([_]u32{ 8, 4, 5 }) |M| {
            try ctx.cmdBegin();
            try ctx.encBegin();
            ks.dispatchGemvNvfp4(&ctx, x_buf.gpuAddr(), w_buf.gpuAddr(), sc_buf.gpuAddr(), sc2_buf.gpuAddr(), y_ref.gpuAddr(), M, N, K, false);
            ks.dispatchGemvNvfp4Mb(&ctx, x_buf.gpuAddr(), w_buf.gpuAddr(), sc_buf.gpuAddr(), sc2_buf.gpuAddr(), y_mb.gpuAddr(), M, N, K, false);
            ctx.encEnd();
            try ctx.submitAndWaitFast();

            var max_diff: f32 = 0.0;
            for (0..@as(usize, M) * N) |i| {
                const d = @abs(bf16ToF32(y_ref.slice(u16)[i]) - bf16ToF32(y_mb.slice(u16)[i]));
                if (d > max_diff) max_diff = d;
            }
            try std.testing.expect(max_diff < 2e-2);
        }
    }
}

test "Adversarial P6-L6/L9: flash_prefill_gqa_gate_v2 & paged partial has_half1 (B=109) + warm pos_offset=135" {
    var ctx = try metal.Context.init("zig-out/bin/muse_spark.metallib");
    defer ctx.deinit();
    var ks = try KernelSet.init(&ctx);
    defer ks.deinit();

    const HQ: u32 = 16;
    const HK: u32 = 2;
    const D: u32 = 64;
    const QKVG_DIM: u32 = (HQ + 2 * HK + HQ) * D;
    const GATE_OFF: u32 = (HQ + 2 * HK) * D;
    const POS_OFF: u32 = 135; // warm multi-chunk prefix offset crossing page boundary (2 pages + 7 toks!)
    const B: u32 = 109; // 64 + 45 -> partial second half (32 < q_cnt < 64) on tgid.x == 1!
    const TOTAL_LEN: u32 = POS_OFF + B; // 244 tokens (4 pages)
    const CONTIG_CAP: u32 = 256;
    const NUM_PAGES: u32 = 8;
    const MAX_PAGES: u32 = 8;

    const qkvg_all = try ctx.allocBuf(@as(usize, TOTAL_LEN) * QKVG_DIM * 2);
    defer ctx.freeBuf(qkvg_all);
    const q_ref = try ctx.allocBuf(@as(usize, TOTAL_LEN) * HQ * D * 2);
    defer ctx.freeBuf(q_ref);
    const q_pg = try ctx.allocBuf(@as(usize, TOTAL_LEN) * HQ * D * 2);
    defer ctx.freeBuf(q_pg);
    const k_ref = try ctx.allocBuf(@as(usize, HK) * CONTIG_CAP * D * 2);
    defer ctx.freeBuf(k_ref);
    const v_ref = try ctx.allocBuf(@as(usize, HK) * CONTIG_CAP * D * 2);
    defer ctx.freeBuf(v_ref);
    const k_pg = try ctx.allocBuf(@as(usize, NUM_PAGES) * HK * 64 * D * 2);
    defer ctx.freeBuf(k_pg);
    const v_pg = try ctx.allocBuf(@as(usize, NUM_PAGES) * HK * 64 * D * 2);
    defer ctx.freeBuf(v_pg);
    const dummy = try ctx.allocBuf(256);
    defer ctx.freeBuf(dummy);
    const out_base = try ctx.allocBuf(@as(usize, B) * HQ * D * 2);
    defer ctx.freeBuf(out_base);
    const out_v2 = try ctx.allocBuf(@as(usize, B) * HQ * D * 2);
    defer ctx.freeBuf(out_v2);
    const out_pg = try ctx.allocBuf(@as(usize, B) * HQ * D * 2);
    defer ctx.freeBuf(out_pg);
    const pt_buf = try ctx.allocBuf(4 * MAX_PAGES * 4);
    defer ctx.freeBuf(pt_buf);
    const slots_buf = try ctx.allocBuf(16);
    defer ctx.freeBuf(slots_buf);
    const pos_buf = try ctx.allocBuf(16);
    defer ctx.freeBuf(pos_buf);
    try ctx.commitResidency();

    // Scrambled physical pages for slot 1: logical 0..3 -> physical [6, 2, 7, 1]
    @memset(pt_buf.slice(u32)[0 .. 4 * MAX_PAGES], 0);
    pt_buf.slice(u32)[1 * MAX_PAGES + 0] = 6;
    pt_buf.slice(u32)[1 * MAX_PAGES + 1] = 2;
    pt_buf.slice(u32)[1 * MAX_PAGES + 2] = 7;
    pt_buf.slice(u32)[1 * MAX_PAGES + 3] = 1;

    const lcgByte = struct {
        fn next(s: *u64) u8 {
            s.* = s.* *% 6364136223846793005 +% 1;
            return @truncate(s.* >> 56);
        }
    }.next;
    const bf16ToF32 = struct {
        fn conv(bits: u16) f32 {
            return @bitCast(@as(u32, bits) << 16);
        }
    }.conv;
    var st: u64 = 0x11223344AABBCCDD;
    for (qkvg_all.slice(u16), 0..) |*v, i| {
        v.* = (if ((i & 1) == 0) @as(u16, 0) else 0x8000) | @as(u16, 0x3D80 + @as(u16, lcgByte(&st) & 0x7F));
    }

    const qkvg_chunk2 = qkvg_all.gpuAddr() + @as(u64, POS_OFF) * QKVG_DIM * 2;
    const q_ref_chunk2 = q_ref.gpuAddr() + @as(u64, POS_OFF) * HQ * D * 2;
    const q_pg_chunk2 = q_pg.gpuAddr() + @as(u64, POS_OFF) * HQ * D * 2;

    try ctx.cmdBegin();
    try ctx.encBegin();
    // Chunk 1: store [0..POS_OFF) into both contiguous and paged (slot 1)
    ks.dispatchQkNormRopeKvStore(&ctx, qkvg_all.gpuAddr(), q_ref.gpuAddr(), k_ref.gpuAddr(), v_ref.gpuAddr(), dummy.gpuAddr(), dummy.gpuAddr(), .{
        .B = POS_OFF,
        .HQ = HQ,
        .HK = HK,
        .pos_offset = 0,
        .kv_capacity = CONTIG_CAP,
        .use_rope = 0,
        .is_sliding = 0,
        .kv_mode = 0,
    });
    ks.dispatchQkNormRopeKvStorePaged(&ctx, qkvg_all.gpuAddr(), q_pg.gpuAddr(), k_pg.gpuAddr(), v_pg.gpuAddr(), dummy.gpuAddr(), dummy.gpuAddr(), pt_buf.gpuAddr(), slots_buf.gpuAddr(), pos_buf.gpuAddr(), .{
        .B = POS_OFF,
        .HQ = HQ,
        .HK = HK,
        .pos_offset = 0,
        .kv_capacity = CONTIG_CAP,
        .use_rope = 0,
        .is_sliding = 0,
        .kv_mode = 0,
        .max_pages_per_seq = MAX_PAGES,
        .single_slot_id = 1,
        .batched_pos = 0,
    });
    ctx.barrier();
    // Chunk 2: store [POS_OFF..POS_OFF+B) into both contiguous and paged (slot 1)
    ks.dispatchQkNormRopeKvStore(&ctx, qkvg_chunk2, q_ref_chunk2, k_ref.gpuAddr(), v_ref.gpuAddr(), dummy.gpuAddr(), dummy.gpuAddr(), .{
        .B = B,
        .HQ = HQ,
        .HK = HK,
        .pos_offset = POS_OFF,
        .kv_capacity = CONTIG_CAP,
        .use_rope = 0,
        .is_sliding = 0,
        .kv_mode = 0,
    });
    ks.dispatchQkNormRopeKvStorePaged(&ctx, qkvg_chunk2, q_pg_chunk2, k_pg.gpuAddr(), v_pg.gpuAddr(), dummy.gpuAddr(), dummy.gpuAddr(), pt_buf.gpuAddr(), slots_buf.gpuAddr(), pos_buf.gpuAddr(), .{
        .B = B,
        .HQ = HQ,
        .HK = HK,
        .pos_offset = POS_OFF,
        .kv_capacity = CONTIG_CAP,
        .use_rope = 0,
        .is_sliding = 0,
        .kv_mode = 0,
        .max_pages_per_seq = MAX_PAGES,
        .single_slot_id = 1,
        .batched_pos = 0,
    });
    ctx.barrier();
    // Run baseline BQ=32, v2 BQ=64 (partial has_half1), and paged BQ=64 (warm pos_offset=135, partial has_half1)
    ks.dispatchFlashPrefillGqaGate(&ctx, q_ref_chunk2, k_ref.gpuAddr(), v_ref.gpuAddr(), dummy.gpuAddr(), dummy.gpuAddr(), qkvg_chunk2, out_base.gpuAddr(), .{
        .B = B,
        .HQ = HQ,
        .HK = HK,
        .pos_offset = POS_OFF,
        .kv_capacity = CONTIG_CAP,
        .is_sliding = 0,
        .kv_mode = 0,
        .gate_row_stride = QKVG_DIM,
        .gate_col_offset = GATE_OFF,
    });
    ks.dispatchFlashPrefillGqaGateV2(&ctx, q_ref_chunk2, k_ref.gpuAddr(), v_ref.gpuAddr(), dummy.gpuAddr(), dummy.gpuAddr(), qkvg_chunk2, out_v2.gpuAddr(), .{
        .B = B,
        .HQ = HQ,
        .HK = HK,
        .pos_offset = POS_OFF,
        .kv_capacity = CONTIG_CAP,
        .is_sliding = 0,
        .kv_mode = 0,
        .gate_row_stride = QKVG_DIM,
        .gate_col_offset = GATE_OFF,
    });
    ks.dispatchFlashPrefillGqaGatePaged(&ctx, q_pg_chunk2, k_pg.gpuAddr(), v_pg.gpuAddr(), dummy.gpuAddr(), dummy.gpuAddr(), qkvg_chunk2, out_pg.gpuAddr(), pt_buf.gpuAddr(), .{
        .B = B,
        .HQ = HQ,
        .HK = HK,
        .pos_offset = POS_OFF,
        .kv_capacity = CONTIG_CAP,
        .is_sliding = 0,
        .kv_mode = 0,
        .gate_row_stride = QKVG_DIM,
        .gate_col_offset = GATE_OFF,
        .max_pages_per_seq = MAX_PAGES,
        .slot_id = 1,
    });
    ctx.encEnd();
    try ctx.submitAndWaitFast();

    // v2 vs paged MUST be bit-identical; v2 vs baseline BQ=32 MUST match within < 1e-2!
    var pg_diffs: usize = 0;
    var max_base_diff: f32 = 0.0;
    for (0..@as(usize, B) * HQ * D) |i| {
        if (out_v2.slice(u16)[i] != out_pg.slice(u16)[i]) pg_diffs += 1;
        const d = @abs(bf16ToF32(out_v2.slice(u16)[i]) - bf16ToF32(out_base.slice(u16)[i]));
        if (d > max_base_diff) max_base_diff = d;
    }
    try std.testing.expectEqual(@as(usize, 0), pg_diffs);
    try std.testing.expect(max_base_diff < 1e-2);
}

test "Phase 7 GPU parity: P7-L1 v3 GEMV/LMHead, P7-L2 v3 MoE verify, P7-L3 fused MoE, P7-L5 BM=64 prefill, P7-L8/L6 FlashDecodeV2 + tree mask + KV compact" {
    try std.testing.expectEqual(@as(usize, 120), @sizeOf(FlashDecodeV2Params));
    try std.testing.expectEqual(@as(usize, 80), @sizeOf(QkNormRopeTreeParams));
    try std.testing.expectEqual(@as(usize, 48), @sizeOf(CompactKvTreeParams));

    var ctx = try metal.Context.init("zig-out/bin/muse_spark.metallib");
    defer ctx.deinit();
    var ks = try KernelSet.init(&ctx);
    defer ks.deinit();

    const weights_mod = @import("weights.zig");
    var st: u64 = 0x5037_4B45_524E_454C;
    const nextByte = struct {
        fn f(s: *u64) u8 {
            s.* = s.* *% 6364136223846793005 +% 1442695040888963407;
            return @truncate(s.* >> 56);
        }
    }.f;
    const bf16ToF32 = weights_mod.bf16ToF32;

    // 1. P7-L1: gemv_bf16_v3 & lm_head_sharded_bf16_v3 vs baseline
    {
        const N: u32 = 256;
        const K: u32 = 1024;
        const x = try ctx.allocBuf(@as(usize, K) * 2);
        defer ctx.freeBuf(x);
        const w = try ctx.allocBuf(@as(usize, N) * K * 2);
        defer ctx.freeBuf(w);
        const y_ref = try ctx.allocBuf(@as(usize, N) * 2);
        defer ctx.freeBuf(y_ref);
        const y_v3 = try ctx.allocBuf(@as(usize, N) * 2);
        defer ctx.freeBuf(y_v3);
        const l_ref = try ctx.allocBuf(@as(usize, N) * 4);
        defer ctx.freeBuf(l_ref);
        const l_v3 = try ctx.allocBuf(@as(usize, N) * 4);
        defer ctx.freeBuf(l_v3);
        try ctx.commitResidency();

        for (x.slice(u16), 0..) |*v, i| v.* = (if ((i & 1) == 0) @as(u16, 0) else 0x8000) | @as(u16, 0x3D40 + @as(u16, nextByte(&st) & 0x7F));
        for (w.slice(u16), 0..) |*v, i| v.* = (if (((i + 1) & 1) == 0) @as(u16, 0) else 0x8000) | @as(u16, 0x3D00 + @as(u16, nextByte(&st) & 0x7F));

        const lmp = LmHeadParams{ .M = 1, .V_local = N, .K = K };
        try ctx.cmdBegin();
        try ctx.encBegin();
        ks.dispatchGemvBf16(&ctx, x.gpuAddr(), w.gpuAddr(), y_ref.gpuAddr(), 1, N, K);
        ks.dispatchGemvBf16V3(&ctx, x.gpuAddr(), w.gpuAddr(), y_v3.gpuAddr(), N, K);
        ks.dispatchLmHeadBf16(&ctx, x.gpuAddr(), w.gpuAddr(), l_ref.gpuAddr(), lmp);
        ks.dispatchLmHeadBf16V3(&ctx, x.gpuAddr(), w.gpuAddr(), l_v3.gpuAddr(), lmp);
        ctx.encEnd();
        try ctx.submitAndWaitFast();

        for (y_ref.slice(u16), y_v3.slice(u16)) |a, b| try std.testing.expect(@abs(bf16ToF32(a) - bf16ToF32(b)) < 1e-2);
        for (l_ref.slice(f32), l_v3.slice(f32)) |a, b| try std.testing.expect(@abs(a - b) < 1e-3);
    }

    // 2. P7-L2 + P7-L3 + P7-L5: NVFP4 MoE verify_v3, fused decode/verify/prefill, and BM=64 prefill parity!
    {
        const E: u32 = 8;
        const B: u32 = 12;
        const TOPK: u32 = 2;
        const N_GU: u32 = 128;
        const K_GU: u32 = 512;
        const N_DN: u32 = 512;
        const K_DN: u32 = 128;

        const x = try ctx.allocBuf(@as(usize, B) * K_GU * 2);
        defer ctx.freeBuf(x);
        const inds = try ctx.allocBuf(@as(usize, B) * TOPK * 4);
        defer ctx.freeBuf(inds);
        const offs = try ctx.allocBuf((2 * E + 2) * 4);
        defer ctx.freeBuf(offs);
        const srts = try ctx.allocBuf(@as(usize, B) * TOPK * 4);
        defer ctx.freeBuf(srts);
        const ind_args = try ctx.allocBuf(32);
        defer ctx.freeBuf(ind_args);

        const gw = try ctx.allocBuf(@as(usize, E) * N_GU * (K_GU / 2));
        defer ctx.freeBuf(gw);
        const gsc = try ctx.allocBuf(@as(usize, E) * N_GU * (K_GU / 16));
        defer ctx.freeBuf(gsc);
        const gs2 = try ctx.allocBuf(@as(usize, E) * 4);
        defer ctx.freeBuf(gs2);
        const uw = try ctx.allocBuf(@as(usize, E) * N_GU * (K_GU / 2));
        defer ctx.freeBuf(uw);
        const usc = try ctx.allocBuf(@as(usize, E) * N_GU * (K_GU / 16));
        defer ctx.freeBuf(usc);
        const us2 = try ctx.allocBuf(@as(usize, E) * 4);
        defer ctx.freeBuf(us2);

        const gu_w = try ctx.allocBuf(@as(usize, E) * 2 * N_GU * (K_GU / 2));
        defer ctx.freeBuf(gu_w);
        const gu_sc = try ctx.allocBuf(@as(usize, E) * N_GU * (K_GU / 16) * 2);
        defer ctx.freeBuf(gu_sc);
        const gu_s2 = try ctx.allocBuf(@as(usize, E) * 2 * 4);
        defer ctx.freeBuf(gu_s2);

        const dw = try ctx.allocBuf(@as(usize, E) * N_DN * (K_DN / 2));
        defer ctx.freeBuf(dw);
        const dsc = try ctx.allocBuf(@as(usize, E) * N_DN * (K_DN / 16));
        defer ctx.freeBuf(dsc);
        const ds2 = try ctx.allocBuf(@as(usize, E) * 4);
        defer ctx.freeBuf(ds2);

        const mid_ref = try ctx.allocBuf(@as(usize, B) * TOPK * N_GU * 2);
        defer ctx.freeBuf(mid_ref);
        const mid_v3 = try ctx.allocBuf(@as(usize, B) * TOPK * N_GU * 2);
        defer ctx.freeBuf(mid_v3);
        const mid_fus = try ctx.allocBuf(@as(usize, B) * TOPK * N_GU * 2);
        defer ctx.freeBuf(mid_fus);
        const mid_bm64 = try ctx.allocBuf(@as(usize, B) * TOPK * N_GU * 2);
        defer ctx.freeBuf(mid_bm64);
        const mid_bm64_f = try ctx.allocBuf(@as(usize, B) * TOPK * N_GU * 2);
        defer ctx.freeBuf(mid_bm64_f);
        const mid_dec_f = try ctx.allocBuf(@as(usize, B) * TOPK * N_GU * 2);
        defer ctx.freeBuf(mid_dec_f);
        const out_ref = try ctx.allocBuf(@as(usize, B) * TOPK * N_DN * 2);
        defer ctx.freeBuf(out_ref);
        const out_v3 = try ctx.allocBuf(@as(usize, B) * TOPK * N_DN * 2);
        defer ctx.freeBuf(out_v3);
        const out_bm64 = try ctx.allocBuf(@as(usize, B) * TOPK * N_DN * 2);
        defer ctx.freeBuf(out_bm64);
        try ctx.commitResidency();

        for (x.slice(u16), 0..) |*v, i| v.* = (if ((i & 1) == 0) @as(u16, 0) else 0x8000) | @as(u16, 0x3D00 + @as(u16, nextByte(&st) & 0x7F));
        for (inds.slice(u32), 0..) |*e_i, i| e_i.* = @intCast((i * 3 + 1) % E);
        for (gw.contents()[0 .. @as(usize, E) * N_GU * (K_GU / 2)]) |*b| b.* = nextByte(&st);
        for (uw.contents()[0 .. @as(usize, E) * N_GU * (K_GU / 2)]) |*b| b.* = nextByte(&st);
        for (gsc.contents()[0 .. @as(usize, E) * N_GU * (K_GU / 16)]) |*b| b.* = 0x30 | (nextByte(&st) & 0x0F);
        for (usc.contents()[0 .. @as(usize, E) * N_GU * (K_GU / 16)]) |*b| b.* = 0x30 | (nextByte(&st) & 0x0F);
        for (dw.contents()[0 .. @as(usize, E) * N_DN * (K_DN / 2)]) |*b| b.* = nextByte(&st);
        for (dsc.contents()[0 .. @as(usize, E) * N_DN * (K_DN / 16)]) |*b| b.* = 0x30 | (nextByte(&st) & 0x0F);
        for (0..E) |e| {
            gs2.slice(f32)[e] = 0.25;
            us2.slice(f32)[e] = 0.20;
            ds2.slice(f32)[e] = 0.25;
            gu_s2.slice(f32)[2 * e] = 0.25;
            gu_s2.slice(f32)[2 * e + 1] = 0.20;
            const half_bytes: usize = @as(usize, N_GU) * (K_GU / 2);
            @memcpy(gu_w.contents()[e * 2 * half_bytes .. e * 2 * half_bytes + half_bytes], gw.contents()[e * half_bytes .. (e + 1) * half_bytes]);
            @memcpy(gu_w.contents()[e * 2 * half_bytes + half_bytes .. (e + 1) * 2 * half_bytes], uw.contents()[e * half_bytes .. (e + 1) * half_bytes]);
        }
        weights_mod.packInterleavedGateUpScales(gsc.contents()[0 .. @as(usize, E) * N_GU * (K_GU / 16)], usc.contents()[0 .. @as(usize, E) * N_GU * (K_GU / 16)], gu_sc.contents()[0 .. @as(usize, E) * N_GU * (K_GU / 16) * 2]);

        const gu_p = MoePrefillParams{ .B = B, .N = N_GU, .K = K_GU, .top_k = TOPK, .num_experts = E };
        const dn_p = MoePrefillParams{ .B = B, .N = N_DN, .K = K_DN, .top_k = TOPK, .num_experts = E };

        try ctx.cmdBegin();
        try ctx.encBegin();
        ks.dispatchMoeBuildBucketsCompact(&ctx, inds.gpuAddr(), offs.gpuAddr(), srts.gpuAddr(), ind_args.gpuAddr(), B * TOPK, E, ceilDiv(N_GU, 4), ceilDiv(N_DN, 8));
        ctx.barrier();
        ks.dispatchMoeGateUpSwigluNvfp4V2(&ctx, x.gpuAddr(), inds.gpuAddr(), gw.gpuAddr(), gsc.gpuAddr(), gs2.gpuAddr(), uw.gpuAddr(), usc.gpuAddr(), us2.gpuAddr(), mid_ref.gpuAddr(), B, N_GU, K_GU, TOPK);
        ks.dispatchMoeGateUpSwigluNvfp4Fused(&ctx, x.gpuAddr(), inds.gpuAddr(), gu_w.gpuAddr(), gu_sc.gpuAddr(), gu_s2.gpuAddr(), mid_dec_f.gpuAddr(), B, N_GU, K_GU, TOPK);
        ks.dispatchMoeVerifyGateUpSwigluNvfp4V3(&ctx, x.gpuAddr(), offs.gpuAddr(), srts.gpuAddr(), gw.gpuAddr(), gsc.gpuAddr(), gs2.gpuAddr(), uw.gpuAddr(), usc.gpuAddr(), us2.gpuAddr(), mid_v3.gpuAddr(), ind_args.gpuAddr(), gu_p);
        ks.dispatchMoeVerifyGateUpSwigluNvfp4Fused(&ctx, x.gpuAddr(), offs.gpuAddr(), srts.gpuAddr(), gu_w.gpuAddr(), gu_sc.gpuAddr(), gu_s2.gpuAddr(), mid_fus.gpuAddr(), ind_args.gpuAddr(), gu_p);
        ks.dispatchMoePrefillGateUpSwigluNvfp4Bm64(&ctx, x.gpuAddr(), offs.gpuAddr(), srts.gpuAddr(), gw.gpuAddr(), gsc.gpuAddr(), gs2.gpuAddr(), uw.gpuAddr(), usc.gpuAddr(), us2.gpuAddr(), mid_bm64.gpuAddr(), null, gu_p);
        ks.dispatchMoePrefillGateUpSwigluNvfp4Fused(&ctx, x.gpuAddr(), offs.gpuAddr(), srts.gpuAddr(), gu_w.gpuAddr(), gu_sc.gpuAddr(), gu_s2.gpuAddr(), mid_bm64_f.gpuAddr(), true, null, gu_p);
        ctx.barrier();
        ks.dispatchMoeDownNvfp4V2(&ctx, mid_ref.gpuAddr(), inds.gpuAddr(), dw.gpuAddr(), dsc.gpuAddr(), ds2.gpuAddr(), out_ref.gpuAddr(), B, N_DN, K_DN, TOPK);
        ks.dispatchMoeVerifyDownNvfp4V3(&ctx, mid_ref.gpuAddr(), offs.gpuAddr(), srts.gpuAddr(), dw.gpuAddr(), dsc.gpuAddr(), ds2.gpuAddr(), out_v3.gpuAddr(), ind_args.gpuAddr() + 16, dn_p);
        ks.dispatchMoePrefillDownNvfp4Bm64(&ctx, mid_ref.gpuAddr(), offs.gpuAddr(), srts.gpuAddr(), dw.gpuAddr(), dsc.gpuAddr(), ds2.gpuAddr(), out_bm64.gpuAddr(), null, dn_p);
        ctx.encEnd();
        try ctx.submitAndWaitFast();

        for (mid_ref.slice(u16), mid_dec_f.slice(u16), mid_v3.slice(u16), mid_fus.slice(u16), mid_bm64.slice(u16), mid_bm64_f.slice(u16)) |r, df, v3, f, b64, b64f| {
            const rf = bf16ToF32(r);
            try std.testing.expect(@abs(rf - bf16ToF32(df)) < 1e-2);
            try std.testing.expect(@abs(rf - bf16ToF32(v3)) < 1e-2);
            try std.testing.expect(@abs(rf - bf16ToF32(f)) < 1e-2);
            try std.testing.expect(@abs(rf - bf16ToF32(b64)) < 2e-2);
            try std.testing.expect(@abs(rf - bf16ToF32(b64f)) < 2e-2);
        }
        for (out_ref.slice(u16), out_v3.slice(u16), out_bm64.slice(u16)) |r, v3, b64| {
            const rf = bf16ToF32(r);
            try std.testing.expect(@abs(rf - bf16ToF32(v3)) < 1e-2);
            try std.testing.expect(@abs(rf - bf16ToF32(b64)) < 2e-2);
        }
    }

    // 3. P7-L8 & P7-L6: flash_decode_v2 (single + Split-K + tree_mask) & qk_norm_rope_kv_store_tree + compact_kv_tree_path!
    {
        const HQ: u32 = 16;
        const HK: u32 = 2;
        const D: u32 = 64;
        const QKVG_DIM: u32 = 2 * (HQ + HK) * D;
        const GATE_OFF: u32 = (HQ + 2 * HK) * D;
        const PREFIX_LEN: u32 = 130;
        const CAP: u32 = 256;
        // 4-node tree: root=0 (delta 0), child A=1 (parent 0, delta 1), child B=2 (parent 0, delta 1), grandchild B1=3 (parent 2, delta 2)
        // Path 0 -> 2 -> 3 matches linear [prefix, node0, node2, node3] with bit-exact Q/K/V and attention output!
        const qkvg_pre = try ctx.allocBuf(@as(usize, PREFIX_LEN + 4) * QKVG_DIM * 2);
        defer ctx.freeBuf(qkvg_pre);
        const qkvg_lin = try ctx.allocBuf(3 * QKVG_DIM * 2);
        defer ctx.freeBuf(qkvg_lin);
        const q_tree = try ctx.allocBuf(@as(usize, PREFIX_LEN + 4) * HQ * D * 2);
        defer ctx.freeBuf(q_tree);
        const q_lin = try ctx.allocBuf(3 * HQ * D * 2);
        defer ctx.freeBuf(q_lin);
        const k_tree = try ctx.allocBuf(@as(usize, HK) * CAP * D * 2);
        defer ctx.freeBuf(k_tree);
        const v_tree = try ctx.allocBuf(@as(usize, HK) * CAP * D * 2);
        defer ctx.freeBuf(v_tree);
        const k_lin = try ctx.allocBuf(@as(usize, HK) * CAP * D * 2);
        defer ctx.freeBuf(k_lin);
        const v_lin = try ctx.allocBuf(@as(usize, HK) * CAP * D * 2);
        defer ctx.freeBuf(v_lin);
        const out_tree = try ctx.allocBuf(4 * HQ * D * 2);
        defer ctx.freeBuf(out_tree);
        const out_tree_sk = try ctx.allocBuf(4 * HQ * D * 2);
        defer ctx.freeBuf(out_tree_sk);
        const out_lin = try ctx.allocBuf(3 * HQ * D * 2);
        defer ctx.freeBuf(out_lin);
        const po = try ctx.allocBuf(4 * 4 * HQ * D * 4);
        defer ctx.freeBuf(po);
        const pml = try ctx.allocBuf(4 * 4 * HQ * 8);
        defer ctx.freeBuf(pml);
        const dummy = try ctx.allocBuf(256);
        defer ctx.freeBuf(dummy);
        try ctx.commitResidency();

        for (qkvg_pre.slice(u16), 0..) |*v, i| v.* = (if ((i & 1) == 0) @as(u16, 0) else 0x8000) | @as(u16, 0x3D80 + @as(u16, nextByte(&st) & 0x7F));
        // Build linear sequence [node0, node2, node3]
        @memcpy(qkvg_lin.slice(u16)[0..QKVG_DIM], qkvg_pre.slice(u16)[@as(usize, PREFIX_LEN + 0) * QKVG_DIM .. @as(usize, PREFIX_LEN + 1) * QKVG_DIM]);
        @memcpy(qkvg_lin.slice(u16)[QKVG_DIM .. 2 * QKVG_DIM], qkvg_pre.slice(u16)[@as(usize, PREFIX_LEN + 2) * QKVG_DIM .. @as(usize, PREFIX_LEN + 3) * QKVG_DIM]);
        @memcpy(qkvg_lin.slice(u16)[2 * QKVG_DIM .. 3 * QKVG_DIM], qkvg_pre.slice(u16)[@as(usize, PREFIX_LEN + 3) * QKVG_DIM .. @as(usize, PREFIX_LEN + 4) * QKVG_DIM]);

        const qkvg_t_addr = qkvg_pre.gpuAddr() + @as(u64, PREFIX_LEN) * QKVG_DIM * 2;
        const q_t_addr = q_tree.gpuAddr() + @as(u64, PREFIX_LEN) * HQ * D * 2;
        var t_masks: [16]u16 = @splat(0);
        t_masks[0] = 0b0001; // {0}
        t_masks[1] = 0b0011; // {0, 1}
        t_masks[2] = 0b0101; // {0, 2}
        t_masks[3] = 0b1101; // {0, 2, 3}
        var p_deltas: [16]u8 = @splat(0);
        p_deltas[0] = 0;
        p_deltas[1] = 1;
        p_deltas[2] = 1;
        p_deltas[3] = 2;

        try ctx.cmdBegin();
        try ctx.encBegin();
        // Store identical prefix into both caches
        ks.dispatchQkNormRopeKvStore(&ctx, qkvg_pre.gpuAddr(), q_tree.gpuAddr(), k_tree.gpuAddr(), v_tree.gpuAddr(), dummy.gpuAddr(), dummy.gpuAddr(), .{ .B = PREFIX_LEN, .HQ = HQ, .HK = HK, .pos_offset = 0, .kv_capacity = CAP, .use_rope = 1, .is_sliding = 1, .kv_mode = 0 });
        ks.dispatchQkNormRopeKvStore(&ctx, qkvg_pre.gpuAddr(), q_tree.gpuAddr(), k_lin.gpuAddr(), v_lin.gpuAddr(), dummy.gpuAddr(), dummy.gpuAddr(), .{ .B = PREFIX_LEN, .HQ = HQ, .HK = HK, .pos_offset = 0, .kv_capacity = CAP, .use_rope = 1, .is_sliding = 1, .kv_mode = 0 });
        ctx.barrier();
        // Store 4-node tree vs 3-node linear path (0 -> 2 -> 3)
        ks.dispatchQkNormRopeKvStoreTree(&ctx, qkvg_t_addr, q_t_addr, k_tree.gpuAddr(), v_tree.gpuAddr(), dummy.gpuAddr(), dummy.gpuAddr(), dummy.gpuAddr(), .{ .B = 4, .HQ = HQ, .HK = HK, .pos_offset = PREFIX_LEN, .kv_capacity = CAP, .use_rope = 1, .is_sliding = 1, .kv_mode = 0, .pos_deltas = p_deltas });
        ks.dispatchQkNormRopeKvStore(&ctx, qkvg_lin.gpuAddr(), q_lin.gpuAddr(), k_lin.gpuAddr(), v_lin.gpuAddr(), dummy.gpuAddr(), dummy.gpuAddr(), .{ .B = 3, .HQ = HQ, .HK = HK, .pos_offset = PREFIX_LEN, .kv_capacity = CAP, .use_rope = 1, .is_sliding = 1, .kv_mode = 0 });
        ctx.barrier();
        // Run FlashDecodeV2 tree (single-pass & Split-K=4) vs baseline linear FlashDecode
        ks.dispatchFlashDecodeV2(&ctx, q_t_addr, k_tree.gpuAddr(), v_tree.gpuAddr(), dummy.gpuAddr(), dummy.gpuAddr(), qkvg_t_addr, out_tree.gpuAddr(), po.gpuAddr(), pml.gpuAddr(), dummy.gpuAddr(), dummy.gpuAddr(), dummy.gpuAddr(), .{ .B = 4, .HQ = HQ, .HK = HK, .pos_offset = PREFIX_LEN, .kv_capacity = CAP, .is_sliding = 1, .kv_mode = 0, .num_splits = 1, .gate_row_stride = QKVG_DIM, .gate_col_offset = GATE_OFF, .use_tree_mask = 1, .tree_masks = t_masks, .pos_deltas = p_deltas });
        ks.dispatchFlashDecodeV2(&ctx, q_t_addr, k_tree.gpuAddr(), v_tree.gpuAddr(), dummy.gpuAddr(), dummy.gpuAddr(), qkvg_t_addr, out_tree_sk.gpuAddr(), po.gpuAddr(), pml.gpuAddr(), dummy.gpuAddr(), dummy.gpuAddr(), dummy.gpuAddr(), .{ .B = 4, .HQ = HQ, .HK = HK, .pos_offset = PREFIX_LEN, .kv_capacity = CAP, .is_sliding = 1, .kv_mode = 0, .num_splits = 4, .gate_row_stride = QKVG_DIM, .gate_col_offset = GATE_OFF, .use_tree_mask = 1, .tree_masks = t_masks, .pos_deltas = p_deltas });
        ks.dispatchFlashDecodeGqaGate(&ctx, q_lin.gpuAddr(), k_lin.gpuAddr(), v_lin.gpuAddr(), dummy.gpuAddr(), dummy.gpuAddr(), qkvg_lin.gpuAddr(), out_lin.gpuAddr(), po.gpuAddr(), pml.gpuAddr(), .{ .B = 3, .HQ = HQ, .HK = HK, .pos_offset = PREFIX_LEN, .kv_capacity = CAP, .is_sliding = 1, .kv_mode = 0, .num_splits = 1, .gate_row_stride = QKVG_DIM, .gate_col_offset = GATE_OFF });
        ctx.barrier();
        // Compact tree path [0, 2, 3] -> [0, 1, 2] and verify k_tree/v_tree now matches k_lin/v_lin BIT-EXACTLY!
        var src_nodes: [16]u8 = @splat(0);
        src_nodes[0] = 0;
        src_nodes[1] = 2;
        src_nodes[2] = 3;
        ks.dispatchCompactKvTreePath(&ctx, k_tree.gpuAddr(), v_tree.gpuAddr(), dummy.gpuAddr(), dummy.gpuAddr(), dummy.gpuAddr(), .{ .count = 3, .HK = HK, .pos_offset = PREFIX_LEN, .kv_capacity = CAP, .is_sliding = 1, .kv_mode = 0, .src_nodes = src_nodes });
        ctx.encEnd();
        try ctx.submitAndWaitFast();

        // Check attention outputs for path nodes [0, 2, 3] match linear [0, 1, 2]!
        const row_elems = @as(usize, HQ) * D;
        const map_nodes = [3]usize{ 0, 2, 3 };
        for (0..3) |li| {
            const ti = map_nodes[li];
            for (0..row_elems) |d| {
                const ref_v = bf16ToF32(out_lin.slice(u16)[li * row_elems + d]);
                try std.testing.expect(@abs(ref_v - bf16ToF32(out_tree.slice(u16)[ti * row_elems + d])) < 1e-2);
                try std.testing.expect(@abs(ref_v - bf16ToF32(out_tree_sk.slice(u16)[ti * row_elems + d])) < 1e-2);
            }
        }
        // Verify compacted KV slots [PREFIX_LEN .. PREFIX_LEN + 3) are BIT-EXACT to linear KV!
        for (0..HK) |kh| {
            for (0..3) |step| {
                const pos = PREFIX_LEN + step;
                const off = (kh * CAP + pos) * D;
                for (0..D) |d| {
                    try std.testing.expectEqual(k_lin.slice(u16)[off + d], k_tree.slice(u16)[off + d]);
                    try std.testing.expectEqual(v_lin.slice(u16)[off + d], v_tree.slice(u16)[off + d]);
                }
            }
        }
    }

    // 7. Phase 8 P8-L2 & P8-L3 GPU parity: lm_head_sharded_bf16_nax (16x64 & 32x64), lm_head_sharded_fp8_nax,
    //    and flash_decode_shared_kv_v2 (linear & tree-masked Split-K=4)!
    {
        // 7a. lm_head_sharded_bf16_nax (M=8 & M=28) vs scalar lm_head_sharded_bf16
        const V: u32 = 257; // non-multiple of 64 to exercise boundary tiles!
        const K: u32 = 256;
        const MAX_M: u32 = 28;
        const x_b = try ctx.allocBuf(@as(usize, MAX_M) * K * 2);
        defer ctx.freeBuf(x_b);
        const x_h = try ctx.allocBuf(@as(usize, MAX_M) * K * 2);
        defer ctx.freeBuf(x_h);
        const w_b = try ctx.allocBuf(@as(usize, V) * K * 2);
        defer ctx.freeBuf(w_b);
        const w_f8 = try ctx.allocBuf(@as(usize, V) * K);
        defer ctx.freeBuf(w_f8);
        const w_sc = try ctx.allocBuf(@as(usize, V) * 4);
        defer ctx.freeBuf(w_sc);
        const y_ref = try ctx.allocBuf(@as(usize, MAX_M) * V * 4);
        defer ctx.freeBuf(y_ref);
        const y_nax = try ctx.allocBuf(@as(usize, MAX_M) * V * 4);
        defer ctx.freeBuf(y_nax);
        const y_fp8 = try ctx.allocBuf(@as(usize, MAX_M) * V * 4);
        defer ctx.freeBuf(y_fp8);
        try ctx.commitResidency();

        for (x_b.slice(u16), 0..) |*v, i| v.* = (if ((i & 1) == 0) @as(u16, 0) else 0x8000) | @as(u16, 0x3D80 + @as(u16, nextByte(&st) & 0x7F));
        for (w_b.slice(u16), 0..) |*v, i| v.* = (if ((i & 1) == 0) @as(u16, 0) else 0x8000) | @as(u16, 0x3D00 + @as(u16, nextByte(&st) & 0x7F));
        weights_mod.quantizeBf16RowsToFp8(w_b.slice(u16), w_f8.contents()[0 .. @as(usize, V) * K], w_sc.slice(f32)[0..V], V, K);

        for ([_]u32{ 8, 28 }) |M| {
            const lp = LmHeadParams{ .M = M, .V_local = V, .K = K, .output_multiplier = constants.OUTPUT_MULTIPLIER, .softcap = constants.FINAL_LOGIT_SOFTCAP };
            try ctx.cmdBegin();
            try ctx.encBegin();
            ks.dispatchLmHeadBf16(&ctx, x_b.gpuAddr(), w_b.gpuAddr(), y_ref.gpuAddr(), lp);
            ks.dispatchLmHeadBf16Nax(&ctx, x_b.gpuAddr(), w_b.gpuAddr(), y_nax.gpuAddr(), lp);
            ks.dispatchLmHeadFp8Nax(&ctx, x_b.gpuAddr(), x_h.gpuAddr(), w_f8.gpuAddr(), w_sc.gpuAddr(), y_fp8.gpuAddr(), lp);
            ctx.encEnd();
            try ctx.submitAndWaitFast();

            const ref_f = y_ref.slice(f32)[0 .. @as(usize, M) * V];
            const nax_f = y_nax.slice(f32)[0 .. @as(usize, M) * V];
            const fp8_f = y_fp8.slice(f32)[0 .. @as(usize, M) * V];
            var dot_p: f64 = 0.0;
            var na: f64 = 0.0;
            var nb: f64 = 0.0;
            for (0..ref_f.len) |idx| {
                try std.testing.expect(@abs(ref_f[idx] - nax_f[idx]) < 2e-2);
                dot_p += @as(f64, ref_f[idx]) * @as(f64, fp8_f[idx]);
                na += @as(f64, ref_f[idx]) * @as(f64, ref_f[idx]);
                nb += @as(f64, fp8_f[idx]) * @as(f64, fp8_f[idx]);
            }
            try std.testing.expect(dot_p / (@sqrt(na) * @sqrt(nb)) > 0.99);
        }

        // 7b. flash_decode_shared_kv_v2 vs flash_decode_splitk_v2 (linear B=8 & tree B=4, Split-K=4)
        const HQ: u32 = 16;
        const HK: u32 = 2;
        const D: u32 = 64;
        const QKVG_DIM: u32 = 2 * (HQ + HK) * D;
        const GATE_OFF: u32 = (HQ + 2 * HK) * D;
        const PREFIX_LEN: u32 = 192;
        const CAP: u32 = 256;
        const B_T: u32 = 8;

        const qkvg = try ctx.allocBuf(@as(usize, PREFIX_LEN + B_T) * QKVG_DIM * 2);
        defer ctx.freeBuf(qkvg);
        const q_all = try ctx.allocBuf(@as(usize, PREFIX_LEN + B_T) * HQ * D * 2);
        defer ctx.freeBuf(q_all);
        const kc = try ctx.allocBuf(@as(usize, HK) * CAP * D * 2);
        defer ctx.freeBuf(kc);
        const vc = try ctx.allocBuf(@as(usize, HK) * CAP * D * 2);
        defer ctx.freeBuf(vc);
        const o_base = try ctx.allocBuf(@as(usize, B_T) * HQ * D * 2);
        defer ctx.freeBuf(o_base);
        const o_sh = try ctx.allocBuf(@as(usize, B_T) * HQ * D * 2);
        defer ctx.freeBuf(o_sh);
        const po = try ctx.allocBuf(@as(usize, B_T) * 4 * HQ * D * 4);
        defer ctx.freeBuf(po);
        const pml = try ctx.allocBuf(@as(usize, B_T) * 4 * HQ * 8);
        defer ctx.freeBuf(pml);
        const dummy = try ctx.allocBuf(256);
        defer ctx.freeBuf(dummy);
        try ctx.commitResidency();

        for (qkvg.slice(u16), 0..) |*v, i| v.* = (if ((i & 1) == 0) @as(u16, 0) else 0x8000) | @as(u16, 0x3D80 + @as(u16, nextByte(&st) & 0x7F));
        const q_t_addr = q_all.gpuAddr() + @as(u64, PREFIX_LEN) * HQ * D * 2;
        const g_t_addr = qkvg.gpuAddr() + @as(u64, PREFIX_LEN) * QKVG_DIM * 2;

        try ctx.cmdBegin();
        try ctx.encBegin();
        ks.dispatchQkNormRopeKvStore(&ctx, qkvg.gpuAddr(), q_all.gpuAddr(), kc.gpuAddr(), vc.gpuAddr(), dummy.gpuAddr(), dummy.gpuAddr(), .{ .B = PREFIX_LEN + B_T, .HQ = HQ, .HK = HK, .pos_offset = 0, .kv_capacity = CAP, .use_rope = 1, .is_sliding = 1, .kv_mode = 0 });
        ctx.barrier();
        const fdp = FlashDecodeV2Params{ .B = B_T, .HQ = HQ, .HK = HK, .pos_offset = PREFIX_LEN, .kv_capacity = CAP, .is_sliding = 1, .kv_mode = 0, .num_splits = 4, .gate_row_stride = QKVG_DIM, .gate_col_offset = GATE_OFF };
        ks.dispatchFlashDecodeV2Ex(&ctx, q_t_addr, kc.gpuAddr(), vc.gpuAddr(), dummy.gpuAddr(), dummy.gpuAddr(), g_t_addr, o_base.gpuAddr(), po.gpuAddr(), pml.gpuAddr(), dummy.gpuAddr(), dummy.gpuAddr(), dummy.gpuAddr(), fdp, false);
        ctx.barrier();
        ks.dispatchFlashDecodeV2Ex(&ctx, q_t_addr, kc.gpuAddr(), vc.gpuAddr(), dummy.gpuAddr(), dummy.gpuAddr(), g_t_addr, o_sh.gpuAddr(), po.gpuAddr(), pml.gpuAddr(), dummy.gpuAddr(), dummy.gpuAddr(), dummy.gpuAddr(), fdp, true);
        ctx.encEnd();
        try ctx.submitAndWaitFast();

        for (0..@as(usize, B_T) * HQ * D) |i| {
            try std.testing.expect(@abs(bf16ToF32(o_base.slice(u16)[i]) - bf16ToF32(o_sh.slice(u16)[i])) < 1e-2);
        }
    }
}

test "P15-L1/L2 GPU parity: flat tile-parallel MoE prefill, FlashPrefill v3 & paged v3, and 2-SG NVFP4 NAX 16x32" {
    var ctx = try metal.Context.init("zig-out/bin/muse_spark.metallib");
    defer ctx.deinit();
    var ks = try KernelSet.init(&ctx);
    defer ks.deinit();

    const bf16ToF32 = struct {
        fn f(v: u16) f32 {
            return @bitCast(@as(u32, v) << 16);
        }
    }.f;

    // 1. Flat tile-parallel MoE prefill (skewed routing with both cnt<=32 and cnt>64!)
    {
        const B: u32 = 160;
        const E: u32 = 16;
        const K_m: u32 = 128;
        const N_m: u32 = 128;
        const x_b = try ctx.allocBuf(@as(usize, B) * K_m * 2);
        defer ctx.freeBuf(x_b);
        const inds_b = try ctx.allocBuf(@as(usize, B) * 8 * 4);
        defer ctx.freeBuf(inds_b);
        const offs_b = try ctx.allocBuf((E + 2) * 4);
        defer ctx.freeBuf(offs_b);
        const srts_b = try ctx.allocBuf(@as(usize, B) * 8 * 4);
        defer ctx.freeBuf(srts_b);
        const wt_b = try ctx.allocBuf(256 * 8);
        defer ctx.freeBuf(wt_b);
        const gu_w = try ctx.allocBuf(@as(usize, E) * 2 * N_m * (K_m / 2));
        defer ctx.freeBuf(gu_w);
        const gu_sc = try ctx.allocBuf(@as(usize, E) * N_m * (K_m / 16) * 2);
        defer ctx.freeBuf(gu_sc);
        const gu_s2 = try ctx.allocBuf(E * 8);
        defer ctx.freeBuf(gu_s2);
        const mid0 = try ctx.allocBuf(@as(usize, B) * 8 * N_m * 2);
        defer ctx.freeBuf(mid0);
        const mid1 = try ctx.allocBuf(@as(usize, B) * 8 * N_m * 2);
        defer ctx.freeBuf(mid1);
        const dn_w = try ctx.allocBuf(@as(usize, E) * K_m * (N_m / 2));
        defer ctx.freeBuf(dn_w);
        const dn_sc = try ctx.allocBuf(@as(usize, E) * K_m * (N_m / 16));
        defer ctx.freeBuf(dn_sc);
        const dn_s2 = try ctx.allocBuf(E * 4);
        defer ctx.freeBuf(dn_s2);
        const out0 = try ctx.allocBuf(@as(usize, B) * 8 * K_m * 2);
        defer ctx.freeBuf(out0);
        const out1 = try ctx.allocBuf(@as(usize, B) * 8 * K_m * 2);
        defer ctx.freeBuf(out1);
        try ctx.commitResidency();

        var st: u64 = 0x1500_BEEF_1234_5678;
        for (x_b.slice(u16)) |*v| {
            st = st *% 6364136223846793005 +% 1;
            v.* = 0x3C00 | @as(u16, @intCast((st >> 56) & 0x3F));
        }
        for (inds_b.slice(u32), 0..) |*v, idx| {
            // Heavily skewed: expert 0 gets ~200 routes, experts 1..15 get varying 10..90
            v.* = if ((idx % 6) == 0) 0 else @intCast((idx * 7 + 3) % E);
        }
        @memset(gu_w.contents()[0..gu_w.size()], 0x35);
        @memset(gu_sc.contents()[0..gu_sc.size()], 0x38);
        for (gu_s2.slice(f32)) |*v| v.* = 0.25;
        @memset(dn_w.contents()[0..dn_w.size()], 0x24);
        @memset(dn_sc.contents()[0..dn_sc.size()], 0x38);
        for (dn_s2.slice(f32)) |*v| v.* = 0.25;

        const gu_p = MoePrefillParams{ .B = B, .N = N_m, .K = K_m, .top_k = 8, .num_experts = E, .group_size = 16 };
        const dn_p = MoePrefillParams{ .B = B, .N = K_m, .K = N_m, .top_k = 8, .num_experts = E, .group_size = 16 };
        const max_tiles: u32 = E + (B * 8) / 64;

        try ctx.cmdBegin();
        try ctx.encBegin();
        ks.dispatchMoeBuildBuckets(&ctx, inds_b.gpuAddr(), offs_b.gpuAddr(), srts_b.gpuAddr(), B * 8, E);
        ctx.barrier();
        ks.dispatchMoeBuildWorkTiles(&ctx, offs_b.gpuAddr(), wt_b.gpuAddr(), B * 8, E);
        ctx.barrier();
        ks.dispatchMoePrefillGateUpSwigluNvfp4Fused(&ctx, x_b.gpuAddr(), offs_b.gpuAddr(), srts_b.gpuAddr(), gu_w.gpuAddr(), gu_sc.gpuAddr(), gu_s2.gpuAddr(), mid0.gpuAddr(), true, null, gu_p);
        ks.dispatchMoePrefillGateUpSwigluNvfp4Bm64Flat(&ctx, x_b.gpuAddr(), offs_b.gpuAddr(), srts_b.gpuAddr(), gu_w.gpuAddr(), gu_sc.gpuAddr(), gu_s2.gpuAddr(), mid1.gpuAddr(), wt_b.gpuAddr(), max_tiles, gu_p);
        ctx.barrier();
        ks.dispatchMoePrefillDownNvfp4Bm64(&ctx, mid0.gpuAddr(), offs_b.gpuAddr(), srts_b.gpuAddr(), dn_w.gpuAddr(), dn_sc.gpuAddr(), dn_s2.gpuAddr(), out0.gpuAddr(), null, dn_p);
        ks.dispatchMoePrefillDownNvfp4Bm64Flat(&ctx, mid1.gpuAddr(), offs_b.gpuAddr(), srts_b.gpuAddr(), dn_w.gpuAddr(), dn_sc.gpuAddr(), dn_s2.gpuAddr(), out1.gpuAddr(), wt_b.gpuAddr(), max_tiles, dn_p);
        ctx.encEnd();
        try ctx.submitAndWaitFast();

        for (mid0.slice(u16), mid1.slice(u16)) |a, b| try std.testing.expectEqual(a, b);
        for (out0.slice(u16), out1.slice(u16)) |a, b| try std.testing.expectEqual(a, b);
    }

    // 2. FlashPrefill v3 & Paged v3 parity vs v2 (full + SWA, non-multiple-of-64 B=135)
    {
        const HQ: u32 = 16;
        const HK: u32 = 2;
        const D: u32 = 64;
        const B_f: u32 = 135;
        const CAP: u32 = 512;
        const q_b = try ctx.allocBuf(@as(usize, B_f) * HQ * D * 2);
        defer ctx.freeBuf(q_b);
        const k_b = try ctx.allocBuf(@as(usize, HK) * CAP * D * 2);
        defer ctx.freeBuf(k_b);
        const v_b = try ctx.allocBuf(@as(usize, HK) * CAP * D * 2);
        defer ctx.freeBuf(v_b);
        const g_b = try ctx.allocBuf(@as(usize, B_f) * HQ * D * 2);
        defer ctx.freeBuf(g_b);
        const o_v2 = try ctx.allocBuf(@as(usize, B_f) * HQ * D * 2);
        defer ctx.freeBuf(o_v2);
        const o_v3 = try ctx.allocBuf(@as(usize, B_f) * HQ * D * 2);
        defer ctx.freeBuf(o_v3);
        const o_pg3 = try ctx.allocBuf(@as(usize, B_f) * HQ * D * 2);
        defer ctx.freeBuf(o_pg3);
        const pt_b = try ctx.allocBuf(8 * 4);
        defer ctx.freeBuf(pt_b);
        const k_pg = try ctx.allocBuf(@as(usize, 8) * HK * 64 * D * 2);
        defer ctx.freeBuf(k_pg);
        const v_pg = try ctx.allocBuf(@as(usize, 8) * HK * 64 * D * 2);
        defer ctx.freeBuf(v_pg);
        const dummy = try ctx.allocBuf(256);
        defer ctx.freeBuf(dummy);
        try ctx.commitResidency();

        var st: u64 = 0xF1A5_3333_4444_5555;
        for (q_b.slice(u16)) |*v| { st = st *% 6364136223846793005 +% 1; v.* = 0x3C00 | @as(u16, @intCast((st >> 56) & 0x3F)); }
        for (k_b.slice(u16)) |*v| { st = st *% 6364136223846793005 +% 1; v.* = 0x3C00 | @as(u16, @intCast((st >> 56) & 0x3F)); }
        for (v_b.slice(u16)) |*v| { st = st *% 6364136223846793005 +% 1; v.* = 0x3C00 | @as(u16, @intCast((st >> 56) & 0x3F)); }
        for (g_b.slice(u16)) |*v| v.* = 0x3F80;

        // Identity page table 0..7 and copy contiguous KV into paged layout [page, kh, tok, D]
        for (pt_b.slice(u32), 0..) |*p, idx| p.* = @intCast(idx);
        const ks_src = k_b.slice(u16);
        const vs_src = v_b.slice(u16);
        const ks_dst = k_pg.slice(u16);
        const vs_dst = v_pg.slice(u16);
        for (0..HK) |kh| {
            for (0..B_f) |pos| {
                const pg = pos / 64;
                const off = pos % 64;
                const src_i = (kh * CAP + pos) * D;
                const dst_i = ((pg * HK + kh) * 64 + off) * D;
                @memcpy(ks_dst[dst_i .. dst_i + D], ks_src[src_i .. src_i + D]);
                @memcpy(vs_dst[dst_i .. dst_i + D], vs_src[src_i .. src_i + D]);
            }
        }

        try ctx.cmdBegin();
        try ctx.encBegin();
        const fp = FlashPrefillParams{
            .B = B_f, .HQ = HQ, .HK = HK, .pos_offset = 0, .kv_capacity = CAP,
            .is_sliding = 0, .kv_mode = 0, .gate_row_stride = HQ * D, .gate_col_offset = 0,
        };
        const fp_pg = FlashPrefillPagedParams{
            .B = B_f, .HQ = HQ, .HK = HK, .pos_offset = 0, .kv_capacity = CAP,
            .is_sliding = 0, .kv_mode = 0, .gate_row_stride = HQ * D, .gate_col_offset = 0,
            .max_pages_per_seq = 8, .slot_id = 0,
        };
        ks.dispatchFlashPrefillGqaGateV2(&ctx, q_b.gpuAddr(), k_b.gpuAddr(), v_b.gpuAddr(), dummy.gpuAddr(), dummy.gpuAddr(), g_b.gpuAddr(), o_v2.gpuAddr(), fp);
        ks.dispatchFlashPrefillGqaGateV3(&ctx, q_b.gpuAddr(), k_b.gpuAddr(), v_b.gpuAddr(), dummy.gpuAddr(), dummy.gpuAddr(), g_b.gpuAddr(), o_v3.gpuAddr(), fp);
        ks.dispatchFlashPrefillGqaGatePagedV3(&ctx, q_b.gpuAddr(), k_pg.gpuAddr(), v_pg.gpuAddr(), dummy.gpuAddr(), dummy.gpuAddr(), g_b.gpuAddr(), o_pg3.gpuAddr(), pt_b.gpuAddr(), fp_pg);
        ctx.encEnd();
        try ctx.submitAndWaitFast();

        for (o_v2.slice(u16), o_v3.slice(u16), o_pg3.slice(u16)) |a, b, c| {
            try std.testing.expectEqual(a, b);
            try std.testing.expectEqual(a, c);
        }
    }

    // 3. 2-SG NVFP4 NAX 16x32 parity vs gemv_nvfp4_mb at M=13, N=96, K=256
    {
        const M: u32 = 13;
        const N: u32 = 96;
        const K: u32 = 256;
        const x_b = try ctx.allocBuf(@as(usize, M) * K * 2);
        defer ctx.freeBuf(x_b);
        const w_b = try ctx.allocBuf(@as(usize, N) * (K / 2));
        defer ctx.freeBuf(w_b);
        const s_b = try ctx.allocBuf(@as(usize, N) * (K / 16));
        defer ctx.freeBuf(s_b);
        const s2_b = try ctx.allocBuf(N * 4);
        defer ctx.freeBuf(s2_b);
        const y_ref = try ctx.allocBuf(@as(usize, M) * N * 2);
        defer ctx.freeBuf(y_ref);
        const y_nax = try ctx.allocBuf(@as(usize, M) * N * 2);
        defer ctx.freeBuf(y_nax);
        try ctx.commitResidency();

        var st: u64 = 0x1515_9999_AAAA_BBBB;
        for (x_b.slice(u16)) |*v| { st = st *% 6364136223846793005 +% 1; v.* = 0x3C00 | @as(u16, @intCast((st >> 56) & 0x3F)); }
        @memset(w_b.contents()[0..w_b.size()], 0x35);
        @memset(s_b.contents()[0..s_b.size()], 0x38);
        for (s2_b.slice(f32), 0..) |*v, idx| v.* = 0.25 + 0.01 * @as(f32, @floatFromInt(idx % 5));

        try ctx.cmdBegin();
        try ctx.encBegin();
        ks.dispatchGemvNvfp4Mb(&ctx, x_b.gpuAddr(), w_b.gpuAddr(), s_b.gpuAddr(), s2_b.gpuAddr(), y_ref.gpuAddr(), M, N, K, true);
        ks.dispatchGemmNvfp4Nax16x32(&ctx, x_b.gpuAddr(), w_b.gpuAddr(), s_b.gpuAddr(), s2_b.gpuAddr(), y_nax.gpuAddr(), M, N, K, true);
        ctx.encEnd();
        try ctx.submitAndWaitFast();

        for (y_ref.slice(u16), y_nax.slice(u16)) |a, b| {
            try std.testing.expect(@abs(bf16ToF32(a) - bf16ToF32(b)) < 1e-2);
        }
    }
}

test "P16 GPU parity: FP4_PAIR_H + fp8_e4m3_to_half, 4-SG NVFP4 NAX 32x32, 2-SG/4-SG lm_head NAX, and MoE verify v3" {
    var ctx = try metal.Context.init("zig-out/bin/muse_spark.metallib");
    defer ctx.deinit();
    var ks = try KernelSet.init(&ctx);
    defer ks.deinit();

    const bf16ToF32 = struct {
        fn f(v: u16) f32 {
            return @bitCast(@as(u32, v) << 16);
        }
    }.f;

    // Diverse finite FP8 E4M3FN scales: 0, subnormals (0x01..0x07), small/mid/large normals, negative normals/subnormals
    const e4m3_samples = [_]u8{ 0x00, 0x01, 0x03, 0x07, 0x08, 0x10, 0x20, 0x38, 0x3C, 0x44, 0x52, 0x60, 0x81, 0x87, 0xB8, 0xC4 };

    // 1. 4-SG NVFP4 NAX 32x32 parity vs gemv_nvfp4_mb at M=27, N=96, K=256 (per_row_scale2 = true)
    {
        const M: u32 = 27;
        const N: u32 = 96;
        const K: u32 = 256;
        const x_b = try ctx.allocBuf(@as(usize, M) * K * 2);
        defer ctx.freeBuf(x_b);
        const w_b = try ctx.allocBuf(@as(usize, N) * (K / 2));
        defer ctx.freeBuf(w_b);
        const s_b = try ctx.allocBuf(@as(usize, N) * (K / 16));
        defer ctx.freeBuf(s_b);
        const s2_b = try ctx.allocBuf(N * 4);
        defer ctx.freeBuf(s2_b);
        const y_ref = try ctx.allocBuf(@as(usize, M) * N * 2);
        defer ctx.freeBuf(y_ref);
        const y_nax = try ctx.allocBuf(@as(usize, M) * N * 2);
        defer ctx.freeBuf(y_nax);
        try ctx.commitResidency();

        var st: u64 = 0x1601_CAFE_BABE_1234;
        for (x_b.slice(u16)) |*v| {
            st = st *% 6364136223846793005 +% 1;
            const sign: u16 = if ((st & 1) != 0) 0x8000 else 0;
            v.* = sign | 0x3C00 | @as(u16, @intCast((st >> 56) & 0x7F));
        }
        for (w_b.contents()[0..w_b.size()], 0..) |*b, idx| b.* = @intCast((idx * 37 + 11) & 0xFF);
        for (s_b.contents()[0..s_b.size()], 0..) |*b, idx| b.* = e4m3_samples[idx % e4m3_samples.len];
        for (s2_b.slice(f32), 0..) |*v, idx| v.* = 0.125 + 0.02 * @as(f32, @floatFromInt(idx % 7));

        try ctx.cmdBegin();
        try ctx.encBegin();
        ks.dispatchGemvNvfp4Mb(&ctx, x_b.gpuAddr(), w_b.gpuAddr(), s_b.gpuAddr(), s2_b.gpuAddr(), y_ref.gpuAddr(), M, N, K, true);
        ks.dispatchGemmNvfp4Nax32x32(&ctx, x_b.gpuAddr(), w_b.gpuAddr(), s_b.gpuAddr(), s2_b.gpuAddr(), y_nax.gpuAddr(), M, N, K, true);
        ctx.encEnd();
        try ctx.submitAndWaitFast();

        for (y_ref.slice(u16), y_nax.slice(u16)) |a, b| {
            const fa = bf16ToF32(a);
            const fb = bf16ToF32(b);
            const tol = @max(@as(f32, 1e-2), @abs(fa) * 2e-2);
            try std.testing.expect(@abs(fa - fb) <= tol);
        }
    }

    // 2. 2-SG lm_head_sharded_nvfp4_nax16 (M=7) & 4-SG lm_head_sharded_nvfp4_nax32 (M=28) parity vs lm_head_sharded_nvfp4
    {
        const V_local: u32 = 96;
        const K: u32 = 256;
        const M_max: u32 = 28;
        const x_b = try ctx.allocBuf(@as(usize, M_max) * K * 2);
        defer ctx.freeBuf(x_b);
        const w_b = try ctx.allocBuf(@as(usize, V_local) * (K / 2));
        defer ctx.freeBuf(w_b);
        const s_b = try ctx.allocBuf(@as(usize, V_local) * (K / 16));
        defer ctx.freeBuf(s_b);
        const s2_b = try ctx.allocBuf(4);
        defer ctx.freeBuf(s2_b);
        const ref16 = try ctx.allocBuf(@as(usize, 7) * V_local * 4);
        defer ctx.freeBuf(ref16);
        const nax16 = try ctx.allocBuf(@as(usize, 7) * V_local * 4);
        defer ctx.freeBuf(nax16);
        const ref32 = try ctx.allocBuf(@as(usize, 28) * V_local * 4);
        defer ctx.freeBuf(ref32);
        const nax32 = try ctx.allocBuf(@as(usize, 28) * V_local * 4);
        defer ctx.freeBuf(nax32);
        try ctx.commitResidency();

        var st: u64 = 0x1602_DEAD_BEEF_4321;
        for (x_b.slice(u16)) |*v| {
            st = st *% 6364136223846793005 +% 1;
            const sign: u16 = if ((st & 1) != 0) 0x8000 else 0;
            v.* = sign | 0x3C00 | @as(u16, @intCast((st >> 56) & 0x3F));
        }
        for (w_b.contents()[0..w_b.size()], 0..) |*b, idx| b.* = @intCast((idx * 53 + 7) & 0xFF);
        for (s_b.contents()[0..s_b.size()], 0..) |*b, idx| b.* = e4m3_samples[(idx + 3) % e4m3_samples.len];
        s2_b.slice(f32)[0] = 0.05;

        const p7 = LmHeadParams{ .M = 7, .V_local = V_local, .K = K, .group_size = 0 };
        const p28 = LmHeadParams{ .M = 28, .V_local = V_local, .K = K, .group_size = 0 };

        try ctx.cmdBegin();
        try ctx.encBegin();
        ks.dispatchLmHeadNvfp4(&ctx, x_b.gpuAddr(), w_b.gpuAddr(), s_b.gpuAddr(), s2_b.gpuAddr(), ref16.gpuAddr(), p7);
        ks.dispatchLmHeadNvfp4Nax16(&ctx, x_b.gpuAddr(), w_b.gpuAddr(), s_b.gpuAddr(), s2_b.gpuAddr(), nax16.gpuAddr(), p7, false);
        ks.dispatchLmHeadNvfp4(&ctx, x_b.gpuAddr(), w_b.gpuAddr(), s_b.gpuAddr(), s2_b.gpuAddr(), ref32.gpuAddr(), p28);
        ks.dispatchLmHeadNvfp4Nax32(&ctx, x_b.gpuAddr(), w_b.gpuAddr(), s_b.gpuAddr(), s2_b.gpuAddr(), nax32.gpuAddr(), p28, false);
        ctx.encEnd();
        try ctx.submitAndWaitFast();

        for (ref16.slice(f32), nax16.slice(f32)) |a, b| {
            const tol = @max(@as(f32, 1e-3), @abs(a) * 1e-2);
            try std.testing.expect(@abs(a - b) <= tol);
        }
        for (ref32.slice(f32), nax32.slice(f32)) |a, b| {
            const tol = @max(@as(f32, 1e-3), @abs(a) * 1e-2);
            try std.testing.expect(@abs(a - b) <= tol);
        }
    }

    // 3. MoE verify v3 (FP4_PAIR_H + fp8_e4m3_to_half) bit-exact parity vs single-token MoE NVFP4 reference
    {
        const B: u32 = 8;
        const E: u32 = 8;
        const K_m: u32 = 128;
        const N_m: u32 = 64;
        const x_b = try ctx.allocBuf(@as(usize, B) * K_m * 2);
        defer ctx.freeBuf(x_b);
        const inds_b = try ctx.allocBuf(@as(usize, B) * 8 * 4);
        defer ctx.freeBuf(inds_b);
        const offs_b = try ctx.allocBuf((E + 2) * 4);
        defer ctx.freeBuf(offs_b);
        const srts_b = try ctx.allocBuf(@as(usize, B) * 8 * 4);
        defer ctx.freeBuf(srts_b);
        const gu_w = try ctx.allocBuf(@as(usize, E) * 2 * N_m * (K_m / 2));
        defer ctx.freeBuf(gu_w);
        const gu_sc = try ctx.allocBuf(@as(usize, E) * N_m * (K_m / 16) * 2);
        defer ctx.freeBuf(gu_sc);
        const gu_s2 = try ctx.allocBuf(E * 8);
        defer ctx.freeBuf(gu_s2);
        const mid_ref = try ctx.allocBuf(@as(usize, B) * 8 * N_m * 2);
        defer ctx.freeBuf(mid_ref);
        const mid_v3 = try ctx.allocBuf(@as(usize, B) * 8 * N_m * 2);
        defer ctx.freeBuf(mid_v3);
        const dn_w = try ctx.allocBuf(@as(usize, E) * K_m * (N_m / 2));
        defer ctx.freeBuf(dn_w);
        const dn_sc = try ctx.allocBuf(@as(usize, E) * K_m * (N_m / 16));
        defer ctx.freeBuf(dn_sc);
        const dn_s2 = try ctx.allocBuf(E * 4);
        defer ctx.freeBuf(dn_s2);
        const out_ref = try ctx.allocBuf(@as(usize, B) * 8 * K_m * 2);
        defer ctx.freeBuf(out_ref);
        const out_v3 = try ctx.allocBuf(@as(usize, B) * 8 * K_m * 2);
        defer ctx.freeBuf(out_v3);
        try ctx.commitResidency();

        var st: u64 = 0x1603_1111_2222_3333;
        for (x_b.slice(u16)) |*v| {
            st = st *% 6364136223846793005 +% 1;
            const sign: u16 = if ((st & 1) != 0) 0x8000 else 0;
            v.* = sign | 0x3C00 | @as(u16, @intCast((st >> 56) & 0x3F));
        }
        for (inds_b.slice(u32), 0..) |*v, idx| v.* = @intCast((idx * 5 + 1) % E);
        for (gu_w.contents()[0..gu_w.size()], 0..) |*b, idx| b.* = @intCast((idx * 29 + 3) & 0xFF);
        for (gu_sc.contents()[0..gu_sc.size()], 0..) |*b, idx| b.* = e4m3_samples[idx % e4m3_samples.len];
        for (gu_s2.slice(f32)) |*v| v.* = 0.25;
        for (dn_w.contents()[0..dn_w.size()], 0..) |*b, idx| b.* = @intCast((idx * 41 + 9) & 0xFF);
        for (dn_sc.contents()[0..dn_sc.size()], 0..) |*b, idx| b.* = e4m3_samples[(idx + 5) % e4m3_samples.len];
        for (dn_s2.slice(f32)) |*v| v.* = 0.25;

        const gu_p = MoePrefillParams{ .B = B, .N = N_m, .K = K_m, .top_k = 8, .num_experts = E, .group_size = 16 };
        const dn_p = MoePrefillParams{ .B = B, .N = K_m, .K = N_m, .top_k = 8, .num_experts = E, .group_size = 16 };

        try ctx.cmdBegin();
        try ctx.encBegin();
        ks.dispatchMoeBuildBuckets(&ctx, inds_b.gpuAddr(), offs_b.gpuAddr(), srts_b.gpuAddr(), B * 8, E);
        ctx.barrier();
        ks.dispatchMoeGateUpSwigluNvfp4Fused(&ctx, x_b.gpuAddr(), inds_b.gpuAddr(), gu_w.gpuAddr(), gu_sc.gpuAddr(), gu_s2.gpuAddr(), mid_ref.gpuAddr(), B, N_m, K_m, 8);
        ks.dispatchMoeVerifyGateUpSwigluNvfp4Fused(&ctx, x_b.gpuAddr(), offs_b.gpuAddr(), srts_b.gpuAddr(), gu_w.gpuAddr(), gu_sc.gpuAddr(), gu_s2.gpuAddr(), mid_v3.gpuAddr(), null, gu_p);
        ctx.barrier();
        ks.dispatchMoeDownNvfp4(&ctx, mid_ref.gpuAddr(), inds_b.gpuAddr(), dn_w.gpuAddr(), dn_sc.gpuAddr(), dn_s2.gpuAddr(), out_ref.gpuAddr(), B, K_m, N_m, 8);
        ks.dispatchMoeVerifyDownNvfp4V3(&ctx, mid_v3.gpuAddr(), offs_b.gpuAddr(), srts_b.gpuAddr(), dn_w.gpuAddr(), dn_sc.gpuAddr(), dn_s2.gpuAddr(), out_v3.gpuAddr(), null, dn_p);
        ctx.encEnd();
        try ctx.submitAndWaitFast();

        for (mid_ref.slice(u16), mid_v3.slice(u16)) |a, b| try std.testing.expectEqual(a, b);
        for (out_ref.slice(u16), out_v3.slice(u16)) |a, b| try std.testing.expectEqual(a, b);
    }
}


test "Move 37 R2 GPU parity: NVFP4 seg128, BF16 seg128, and FlashPrefill v4" {
    var ctx = try metal.Context.init("zig-out/bin/muse_spark.metallib");
    defer ctx.deinit();
    var ks = try KernelSet.init(&ctx);
    defer ks.deinit();

    const bf16ToF32 = struct {
        fn f(v: u16) f32 {
            return @bitCast(@as(u32, v) << 16);
        }
    }.f;
    const e4m3_samples = [_]u8{ 0x20, 0x28, 0x30, 0x34, 0x38, 0x3C, 0x40, 0x44 };

    // 1. NVFP4 seg128 (BM=128 BK=128) parity vs NVFP4 bm64_flat across multi-tile + tail experts
    {
        const B: u32 = 140;
        const E: u32 = 4;
        const K_m: u32 = 256;
        const N_m: u32 = 128;
        const max_tiles_64: u32 = E + (B * 8) / 64 + 2;
        const max_tiles_128: u32 = E + (B * 8 + 127) / 128 + 2;

        const x_b = try ctx.allocBuf(@as(usize, B) * K_m * 2);
        defer ctx.freeBuf(x_b);
        const inds_b = try ctx.allocBuf(@as(usize, B) * 8 * 4);
        defer ctx.freeBuf(inds_b);
        const offs_b = try ctx.allocBuf((E + 2) * 4);
        defer ctx.freeBuf(offs_b);
        const srts_b = try ctx.allocBuf(@as(usize, B) * 8 * 4);
        defer ctx.freeBuf(srts_b);
        const wt64_b = try ctx.allocBuf(@as(usize, max_tiles_64 + 4) * 8);
        defer ctx.freeBuf(wt64_b);
        const wt128_b = try ctx.allocBuf(@as(usize, max_tiles_128 + 4) * 8);
        defer ctx.freeBuf(wt128_b);
        const gu_w = try ctx.allocBuf(@as(usize, E) * 2 * N_m * (K_m / 2));
        defer ctx.freeBuf(gu_w);
        const gu_sc = try ctx.allocBuf(@as(usize, E) * N_m * (K_m / 16) * 2);
        defer ctx.freeBuf(gu_sc);
        const gu_s2 = try ctx.allocBuf(E * 8);
        defer ctx.freeBuf(gu_s2);
        const mid_ref = try ctx.allocBuf(@as(usize, B) * 8 * N_m * 2);
        defer ctx.freeBuf(mid_ref);
        const mid_s128 = try ctx.allocBuf(@as(usize, B) * 8 * N_m * 2);
        defer ctx.freeBuf(mid_s128);
        const dn_w = try ctx.allocBuf(@as(usize, E) * K_m * (N_m / 2));
        defer ctx.freeBuf(dn_w);
        const dn_sc = try ctx.allocBuf(@as(usize, E) * K_m * (N_m / 16));
        defer ctx.freeBuf(dn_sc);
        const dn_s2 = try ctx.allocBuf(E * 4);
        defer ctx.freeBuf(dn_s2);
        const out_ref = try ctx.allocBuf(@as(usize, B) * 8 * K_m * 2);
        defer ctx.freeBuf(out_ref);
        const out_s128 = try ctx.allocBuf(@as(usize, B) * 8 * K_m * 2);
        defer ctx.freeBuf(out_s128);
        try ctx.commitResidency();

        var st: u64 = 0x3702_CAFE_BABE_1234;
        for (x_b.slice(u16)) |*v| {
            st = st *% 6364136223846793005 +% 1;
            const sign: u16 = if ((st & 1) != 0) 0x8000 else 0;
            v.* = sign | 0x3C00 | @as(u16, @intCast((st >> 56) & 0x3F));
        }
        // Skewed expert counts: e=0 gets >256 routes (multi-tile), e=1 ~200, e=2 ~40, e=3 ~11 (<16 live!)
        for (inds_b.slice(u32), 0..) |*v, idx| {
            const m = idx % 100;
            v.* = if (m < 55) 0 else if (m < 88) 1 else if (m < 98) 2 else 3;
        }
        for (gu_w.contents()[0..gu_w.size()], 0..) |*b, idx| b.* = @intCast((idx * 37 + 11) & 0xFF);
        for (gu_sc.contents()[0..gu_sc.size()], 0..) |*b, idx| b.* = e4m3_samples[idx % e4m3_samples.len];
        for (gu_s2.slice(f32)) |*v| v.* = 0.125;
        for (dn_w.contents()[0..dn_w.size()], 0..) |*b, idx| b.* = @intCast((idx * 53 + 7) & 0xFF);
        for (dn_sc.contents()[0..dn_sc.size()], 0..) |*b, idx| b.* = e4m3_samples[(idx + 3) % e4m3_samples.len];
        for (dn_s2.slice(f32)) |*v| v.* = 0.125;

        const gu_p = MoePrefillParams{ .B = B, .N = N_m, .K = K_m, .top_k = 8, .num_experts = E, .group_size = 16 };
        const dn_p = MoePrefillParams{ .B = B, .N = K_m, .K = N_m, .top_k = 8, .num_experts = E, .group_size = 16 };

        try ctx.cmdBegin();
        try ctx.encBegin();
        ks.dispatchMoeBuildBuckets(&ctx, inds_b.gpuAddr(), offs_b.gpuAddr(), srts_b.gpuAddr(), B * 8, E);
        ctx.barrier();
        ks.dispatchMoeBuildWorkTiles(&ctx, offs_b.gpuAddr(), wt64_b.gpuAddr(), B * 8, E);
        ks.dispatchMoeBuildWorkTiles128(&ctx, offs_b.gpuAddr(), wt128_b.gpuAddr(), B * 8, E);
        ctx.barrier();
        ks.dispatchMoePrefillGateUpSwigluNvfp4Bm64Flat(&ctx, x_b.gpuAddr(), offs_b.gpuAddr(), srts_b.gpuAddr(), gu_w.gpuAddr(), gu_sc.gpuAddr(), gu_s2.gpuAddr(), mid_ref.gpuAddr(), wt64_b.gpuAddr(), max_tiles_64, gu_p);
        ks.dispatchMoePrefillGateUpSwigluNvfp4Seg128(&ctx, x_b.gpuAddr(), offs_b.gpuAddr(), srts_b.gpuAddr(), gu_w.gpuAddr(), gu_sc.gpuAddr(), gu_s2.gpuAddr(), mid_s128.gpuAddr(), wt128_b.gpuAddr(), max_tiles_128, gu_p);
        ctx.barrier();
        ks.dispatchMoePrefillDownNvfp4Bm64Flat(&ctx, mid_ref.gpuAddr(), offs_b.gpuAddr(), srts_b.gpuAddr(), dn_w.gpuAddr(), dn_sc.gpuAddr(), dn_s2.gpuAddr(), out_ref.gpuAddr(), wt64_b.gpuAddr(), max_tiles_64, dn_p);
        ks.dispatchMoePrefillDownNvfp4Seg128(&ctx, mid_s128.gpuAddr(), offs_b.gpuAddr(), srts_b.gpuAddr(), dn_w.gpuAddr(), dn_sc.gpuAddr(), dn_s2.gpuAddr(), out_s128.gpuAddr(), wt128_b.gpuAddr(), max_tiles_128, dn_p);
        ctx.encEnd();
        try ctx.submitAndWaitFast();

        var max_diff: f32 = 0.0;
        for (out_ref.slice(u16), out_s128.slice(u16)) |a, b| {
            const d = @abs(bf16ToF32(a) - bf16ToF32(b));
            if (d > max_diff) max_diff = d;
        }
        try std.testing.expect(max_diff <= 1e-2);
    }

    // 2. BF16 seg128 (L0/L61) parity vs BF16 fused reference
    {
        const B: u32 = 96;
        const E: u32 = 4;
        const K_m: u32 = 128;
        const N_m: u32 = 64;
        const max_tiles_128: u32 = E + (B * 8 + 127) / 128 + 2;

        const x_b = try ctx.allocBuf(@as(usize, B) * K_m * 2);
        defer ctx.freeBuf(x_b);
        const inds_b = try ctx.allocBuf(@as(usize, B) * 8 * 4);
        defer ctx.freeBuf(inds_b);
        const offs_b = try ctx.allocBuf((E + 2) * 4);
        defer ctx.freeBuf(offs_b);
        const srts_b = try ctx.allocBuf(@as(usize, B) * 8 * 4);
        defer ctx.freeBuf(srts_b);
        const wt128_b = try ctx.allocBuf(@as(usize, max_tiles_128 + 4) * 8);
        defer ctx.freeBuf(wt128_b);
        const gu_w = try ctx.allocBuf(@as(usize, E) * 2 * N_m * K_m * 2);
        defer ctx.freeBuf(gu_w);
        const mid_ref = try ctx.allocBuf(@as(usize, B) * 8 * N_m * 2);
        defer ctx.freeBuf(mid_ref);
        const mid_s128 = try ctx.allocBuf(@as(usize, B) * 8 * N_m * 2);
        defer ctx.freeBuf(mid_s128);
        const dn_w = try ctx.allocBuf(@as(usize, E) * K_m * N_m * 2);
        defer ctx.freeBuf(dn_w);
        const out_ref = try ctx.allocBuf(@as(usize, B) * 8 * K_m * 2);
        defer ctx.freeBuf(out_ref);
        const out_s128 = try ctx.allocBuf(@as(usize, B) * 8 * K_m * 2);
        defer ctx.freeBuf(out_s128);
        try ctx.commitResidency();

        var st: u64 = 0x3702_BEEF_1111_2222;
        for (x_b.slice(u16)) |*v| {
            st = st *% 6364136223846793005 +% 1;
            const sign: u16 = if ((st & 1) != 0) 0x8000 else 0;
            v.* = sign | 0x3C00 | @as(u16, @intCast((st >> 56) & 0x1F));
        }
        for (inds_b.slice(u32), 0..) |*v, idx| v.* = @intCast((idx * 3 + 1) % E);
        for (gu_w.slice(u16)) |*v| {
            st = st *% 6364136223846793005 +% 1;
            const sign: u16 = if ((st & 1) != 0) 0x8000 else 0;
            v.* = sign | 0x3B00 | @as(u16, @intCast((st >> 56) & 0x1F));
        }
        for (dn_w.slice(u16)) |*v| {
            st = st *% 6364136223846793005 +% 1;
            const sign: u16 = if ((st & 1) != 0) 0x8000 else 0;
            v.* = sign | 0x3B00 | @as(u16, @intCast((st >> 56) & 0x1F));
        }

        const gu_p = MoePrefillParams{ .B = B, .N = N_m, .K = K_m, .top_k = 8, .num_experts = E, .group_size = 16 };
        const dn_p = MoePrefillParams{ .B = B, .N = K_m, .K = N_m, .top_k = 8, .num_experts = E, .group_size = 16 };

        try ctx.cmdBegin();
        try ctx.encBegin();
        ks.dispatchMoeBuildBuckets(&ctx, inds_b.gpuAddr(), offs_b.gpuAddr(), srts_b.gpuAddr(), B * 8, E);
        ctx.barrier();
        ks.dispatchMoeBuildWorkTiles128(&ctx, offs_b.gpuAddr(), wt128_b.gpuAddr(), B * 8, E);
        ctx.barrier();
        ks.dispatchMoePrefillGateUpSwigluBf16Fused(&ctx, x_b.gpuAddr(), offs_b.gpuAddr(), srts_b.gpuAddr(), gu_w.gpuAddr(), mid_ref.gpuAddr(), null, gu_p);
        ks.dispatchMoePrefillGateUpSwigluBf16Seg128(&ctx, x_b.gpuAddr(), offs_b.gpuAddr(), srts_b.gpuAddr(), gu_w.gpuAddr(), mid_s128.gpuAddr(), wt128_b.gpuAddr(), max_tiles_128, gu_p);
        ctx.barrier();
        ks.dispatchMoePrefillDownBf16(&ctx, mid_ref.gpuAddr(), offs_b.gpuAddr(), srts_b.gpuAddr(), dn_w.gpuAddr(), out_ref.gpuAddr(), dn_p);
        ks.dispatchMoePrefillDownBf16Seg128(&ctx, mid_s128.gpuAddr(), offs_b.gpuAddr(), srts_b.gpuAddr(), dn_w.gpuAddr(), out_s128.gpuAddr(), wt128_b.gpuAddr(), max_tiles_128, dn_p);
        ctx.encEnd();
        try ctx.submitAndWaitFast();

        var max_diff: f32 = 0.0;
        for (out_ref.slice(u16), out_s128.slice(u16)) |a, b| {
            const d = @abs(bf16ToF32(a) - bf16ToF32(b));
            if (d > max_diff) max_diff = d;
        }
        try std.testing.expect(max_diff <= 1e-2);
    }

    // 3. FlashPrefill v4 (BQ=64 BK=64 Direct-KV) parity vs v3
    {
        const B: u32 = 192;
        const HQ: u32 = 16;
        const HK: u32 = 2;
        const cap: u32 = 256;
        const q_b = try ctx.allocBuf(@as(usize, B) * HQ * 64 * 2);
        defer ctx.freeBuf(q_b);
        const k_b = try ctx.allocBuf(@as(usize, HK) * cap * 64 * 2);
        defer ctx.freeBuf(k_b);
        const v_b = try ctx.allocBuf(@as(usize, HK) * cap * 64 * 2);
        defer ctx.freeBuf(v_b);
        const g_b = try ctx.allocBuf(@as(usize, B) * HQ * 64 * 2);
        defer ctx.freeBuf(g_b);
        const o_v3 = try ctx.allocBuf(@as(usize, B) * HQ * 64 * 2);
        defer ctx.freeBuf(o_v3);
        const o_v4 = try ctx.allocBuf(@as(usize, B) * HQ * 64 * 2);
        defer ctx.freeBuf(o_v4);
        const dum = try ctx.allocBuf(64);
        defer ctx.freeBuf(dum);
        try ctx.commitResidency();

        var st: u64 = 0x3702_F4F4_9999_AAAA;
        for ([_]metal.Buffer{ q_b, k_b, v_b, g_b }) |buf| {
            for (buf.slice(u16)) |*v| {
                st = st *% 6364136223846793005 +% 1;
                const sign: u16 = if ((st & 1) != 0) 0x8000 else 0;
                v.* = sign | 0x3E00 | @as(u16, @intCast((st >> 56) & 0x3F));
            }
        }
        const fp = FlashPrefillParams{
            .B = B,
            .HQ = HQ,
            .HK = HK,
            .pos_offset = 64,
            .kv_capacity = cap,
            .is_sliding = 0,
            .kv_mode = 0,
            .gate_row_stride = HQ * 64,
            .gate_col_offset = 0,
        };

        try ctx.cmdBegin();
        try ctx.encBegin();
        ks.dispatchFlashPrefillGqaGateV3(&ctx, q_b.gpuAddr(), k_b.gpuAddr(), v_b.gpuAddr(), dum.gpuAddr(), dum.gpuAddr(), g_b.gpuAddr(), o_v3.gpuAddr(), fp);
        ks.dispatchFlashPrefillGqaGateV4(&ctx, q_b.gpuAddr(), k_b.gpuAddr(), v_b.gpuAddr(), dum.gpuAddr(), dum.gpuAddr(), g_b.gpuAddr(), o_v4.gpuAddr(), fp);
        ctx.encEnd();
        try ctx.submitAndWaitFast();

        var max_diff: f32 = 0.0;
        for (o_v3.slice(u16), o_v4.slice(u16)) |a, b| {
            const d = @abs(bf16ToF32(a) - bf16ToF32(b));
            if (d > max_diff) max_diff = d;
        }
        try std.testing.expect(max_diff <= 2e-2);
    }
}
